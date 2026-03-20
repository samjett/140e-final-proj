"""
Train a NanoGPT model on Tenstorrent hardware using ttml.

load data -> open device -> build model -> train -> save checkpoint.
config is defined here but you can use CLI flags to override some
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

# =============================================================================
# CONFIGURATION
# =============================================================================

TRAINING_CONFIG = {
    "project_name": "tt_nanochat",
    "seed": 5489,
    "model_save_interval": 1000,
    "checkpoint_dir": "checkpoints",
    "batch_size": 16,
    "max_steps": 1000, # this should be a lot higher if you're training for real, e.g. 50k
    "learning_rate": 0.0002,
    "weight_decay": 0.01,
    "gradient_accumulation_steps": 4,
    "warmup_steps": 2000,
    "lr_final_frac": 0.0,
    "warmdown_ratio": 0.5,
    "data_path": "data/fineweb_edu.txt",
    "tokenizer_type": "char",
    "max_sequence_length": 256,
    "use_clip_grad_norm": True,
    "clip_grad_norm_max_norm": 1.0,
    "eval_every": 200,
    "log_interval": 10,
}

N_DEVICES = 2  # Supported range: 1..4. Mesh layout is [N_DEVICES, 1].
N_LAYER = 24  # this scales the whole model

MODEL_CONFIG = {
    "n_embd": N_LAYER * 64,
    "n_layer": N_LAYER,
    "n_head": N_LAYER // 2,
}

if not (1 <= N_DEVICES <= 4):
    raise ValueError(f"N_DEVICES must be in [1, 4], got {N_DEVICES}")

# Auto-derived device config from N_DEVICES.
# For N>1 we enable both DDP and TP to satisfy ttml mesh-axis requirements.
DEVICE_CONFIG = {
    "mesh_shape": [N_DEVICES, 1],
    "device_ids": list(range(N_DEVICES)),
    "enable_ddp": N_DEVICES > 1,
    "enable_tp": N_DEVICES > 1,
}

##############################################################
"""THIS IS ESSEENTIAL to get the packages to import properly!!!!!!!!!!"""

def _ensure_tt_env() -> None:
    # Set up tt-metal/ttml paths
    tt_home = os.environ.get("TT_METAL_HOME", os.path.expanduser("~/tt-metal")) # yours may be somewhere else
    os.environ["TT_METAL_HOME"] = tt_home
    tt = Path(tt_home)

    # LD_LIBRARY_PATH for libdevice.so
    lib_dir = tt / "build_Release" / "lib"
    if lib_dir.exists():
        ld = os.environ.get("LD_LIBRARY_PATH", "")
        os.environ["LD_LIBRARY_PATH"] = f"{lib_dir}:{ld}" if ld else str(lib_dir)

    # User site-packages first (for ml_dtypes etc from pip install --user)
    import site
    user_site = getattr(site, "getusersitepackages", lambda: None)()
    if user_site and Path(user_site).exists() and user_site not in sys.path:
        sys.path.append(user_site)

    # Python paths: tt-metal ttnn/ttml must come before pip-installed versions
    # These are inserted at position 0 so they take precedence over user site
    py_dirs = [
        tt / "build_Release",  # ttml with _ttml.so
        tt / "tools",          # tracy
        tt,                    # ttnn (from source, not pip)
        tt / "ttnn",
    ]
    for p in reversed(py_dirs):
        s = str(p)
        if p.exists() and s not in sys.path:
            sys.path.insert(0, s)


_ensure_tt_env()

from data import get_batch, load_text_from_file, prepare_data
from checkpoint import (
    find_latest_checkpoint,
    load_checkpoint,
    load_model_weights,
    prune_old_checkpoints,
    save_checkpoint,
)
# catch if the user isn't running the tt-metal env

try:
    import numpy as np
    import ttnn
    import ttml
    from model.nanogpt import NanoGPTConfig, NanoGPT
except ImportError as e:
    print(f"Import failed: {e}", file=sys.stderr)
    print("Run: source $TT_METAL_HOME/python_env/bin/activate", file=sys.stderr)
    sys.exit(1)


def _causal_mask_ttml(T: int) -> np.ndarray:
    """Causal mask: 1 lower triangle, 0 upper, shape (1,1,T,T)."""
    m = np.tril(np.ones((T, T), dtype=np.float32))
    return m.reshape(1, 1, T, T)


def _get_batch_ttml(
    ids: np.ndarray,
    seq_len: int,
    batch_size: int,
    use_ddp: bool = False,
    rng: np.random.Generator | None = None,
) -> tuple:
    """Prepare a batch as ttml tensors: x [B,1,1,T], y [B,T] uint32.

    Args:
        use_ddp: If True, shard the batch across the device mesh for DDP.
    """
    x_u32, y_u32 = get_batch(ids, seq_len, batch_size, rng=rng)
    if use_ddp:
        device = ttml.autograd.AutoContext.get_instance().get_device()
        mapper = ttml.core.distributed.shard_tensor_to_mesh_mapper(device, 0)
        tt_x = ttml.autograd.Tensor.from_numpy(
            x_u32.reshape(batch_size, 1, 1, seq_len),
            ttnn.Layout.ROW_MAJOR,
            ttnn.DataType.UINT32,
            mapper,
        )
        tt_y = ttml.autograd.Tensor.from_numpy(y_u32, ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32, mapper)
    else:
        tt_x = ttml.autograd.Tensor.from_numpy(
            x_u32.reshape(batch_size, 1, 1, seq_len),
            ttnn.Layout.ROW_MAJOR,
            ttnn.DataType.UINT32,
        )
        tt_y = ttml.autograd.Tensor.from_numpy(y_u32, ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32)
    return tt_x, tt_y


def _evaluate_val_loss(
    model,
    val_ids: np.ndarray,
    seq_len: int,
    batch_size: int,
    loss_fn,
    tt_mask,
    use_ddp: bool = False,
    composer=None,
    num_batches: int = 20,
) -> float | None:
    """Evaluate model on validation data
       returns mean cross-entropy loss

    Args:
        use_ddp: Pass True if running with DDP to shard batches across devices
        composer: Mesh composer for gathering loss values (required for DDP)
    """
    if len(val_ids) <= seq_len:
        return None
    n_possible = len(val_ids) - seq_len
    num_batches = min(num_batches, max(1, n_possible))
    reduce = ttml.ops.ReduceType.MEAN
    val_rng = np.random.default_rng(42)
    model.eval()
    total_loss = 0.0
    try:
        for _ in range(num_batches):
            tt_x, tt_y = _get_batch_ttml(val_ids, seq_len, batch_size, use_ddp, rng=val_rng)
            logits = model(tt_x, tt_mask)
            loss = loss_fn(logits, tt_y, reduce)
            total_loss += loss.to_numpy(composer=composer).mean()
            ttml.autograd.AutoContext.get_instance().reset_graph()
        return total_loss / num_batches
    finally:
        model.train()


def _get_scheduled_lr(
    step: int,
    base_lr: float,
    total_steps: int,
    warmup_steps: int,
    lr_final_frac: float,
    warmdown_ratio: float = 0.5,
) -> float:
    """LR schedule: linear warmup -> constant -> linear warmdown. Is this a pro tip?"""
    if step <= 0:
        return base_lr * (1.0 / max(1, warmup_steps)) if warmup_steps else base_lr
    if warmup_steps > 0 and step <= warmup_steps:
        return base_lr * (step / warmup_steps)
    if lr_final_frac >= 1.0 or total_steps <= warmup_steps:
        return base_lr
    warmdown_start = (1.0 - warmdown_ratio) * total_steps
    if step < warmdown_start:
        return base_lr
    warmdown_steps = total_steps - warmdown_start
    if warmdown_steps <= 0:
        return base_lr
    progress = min(1.0, (step - warmdown_start) / warmdown_steps)
    return base_lr * (1.0 - progress * (1.0 - lr_final_frac))


def _train_loop(
    train_cfg: SimpleNamespace,
    model,
    optim,
    train_ids: np.ndarray,
    val_ids: np.ndarray,
    base_lr: float,
    start_step: int = 0,
    checkpoint_base: str | None = None,
    model_config: dict | None = None,
    training_snapshot: dict | None = None,
    tokenizer_type: str = "char",
    vocab_size: int = 0,
    itos: list | None = None,
    use_ddp: bool = False,
    num_devices: int = 1,
) -> tuple[list[float], list[float]]:
    """Core training loop: forward, backward, optimizer step, periodic eval and checkpoints.

    Args:
        use_ddp: Enable DDP (data-parallel) mode - shards batches across devices.
        num_devices: Number of devices in mesh (for throughput calculation).
    """
    loss_fn = ttml.ops.loss.cross_entropy_loss
    reduce = ttml.ops.ReduceType.MEAN

    causal_mask = _causal_mask_ttml(train_cfg.seq_len)
    tt_mask = ttml.autograd.Tensor.from_numpy(
        causal_mask, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16
    )

    # For DDP, create a composer to gather sharded tensors (loss values, params)
    composer = None
    if use_ddp:
        device = ttml.autograd.AutoContext.get_instance().get_device()
        composer = ttml.core.distributed.concat_mesh_to_tensor_composer(device, 0)

    log_interval = getattr(train_cfg, "log_interval", 10)
    save_interval = getattr(train_cfg, "model_save_interval", 0)
    do_save = checkpoint_base and save_interval > 0 and model_config and training_snapshot

    model.train()
    train_losses: list[float] = []
    val_losses: list[float] = []

    try:
        from tqdm import tqdm
        bar = tqdm(range(start_step + 1, train_cfg.steps + 1))
    except ImportError:
        print("tqdm not found, using range instead")
        bar = range(start_step + 1, train_cfg.steps + 1)

    warmup_steps = getattr(train_cfg, "warmup_steps", 0)
    lr_final_frac = getattr(train_cfg, "lr_final_frac", 1.0)
    warmdown_ratio = getattr(train_cfg, "warmdown_ratio", 0.5)

    for step in bar:
        current_lr = _get_scheduled_lr(
            step, base_lr, train_cfg.steps, warmup_steps, lr_final_frac, warmdown_ratio
        )
        if hasattr(optim, "set_lr"):
            optim.set_lr(current_lr)

        optim.zero_grad()
        accum_loss = 0.0
        for _ in range(train_cfg.gradient_accumulation_steps):
            tt_x, tt_y = _get_batch_ttml(train_ids, train_cfg.seq_len, train_cfg.batch_size, use_ddp)
            logits = model(tt_x, tt_mask)
            loss = loss_fn(logits, tt_y, reduce)
            if train_cfg.gradient_accumulation_steps > 1:
                loss = loss * (1.0 / train_cfg.gradient_accumulation_steps)
            loss.backward(False)
            ttml.autograd.AutoContext.get_instance().reset_graph()
            accum_loss += loss.to_numpy(composer=composer).mean()

        # Synchronize gradients across devices when using DDP
        # major bottleneck?
        if use_ddp:
            ttml.core.distributed.synchronize_gradients(model.parameters())

        if getattr(train_cfg, "use_clip_grad_norm", False):
            ttml.core.clip_grad_norm(
                model.parameters(),
                getattr(train_cfg, "clip_grad_norm_max_norm", 1.0),
                2.0,
                False,
            )
        optim.step()
        train_losses.append(accum_loss)

        if hasattr(bar, "set_postfix"):
            bar.set_postfix({"loss": f"{accum_loss:.4f}"}, refresh=False)

        if step % log_interval == 0 or step == 1:
            print(f"  step {step}: loss={accum_loss:.4f}")

        if step % train_cfg.eval_every == 0:
            val_loss = _evaluate_val_loss(
                model, val_ids, train_cfg.seq_len, train_cfg.batch_size,
                loss_fn, tt_mask, use_ddp, composer
            )
            if val_loss is not None:
                val_losses.append(val_loss)
                print(f"  step {step}: val_loss={val_loss:.4f}")

        if do_save and step % save_interval == 0:
            save_checkpoint(
                f"{checkpoint_base}_step_{step}",
                step,
                model,
                model_config,
                training_snapshot,
                tokenizer_type=tokenizer_type,
                vocab_size=vocab_size,
                itos=itos or [],
                composer=composer if use_ddp else None,
            )
            prune_old_checkpoints(checkpoint_base, keep_last_n=4)

    return train_losses, val_losses


def _round_up_to_tile(value: int, multiple: int = 32) -> int:
    return ((value + multiple - 1) // multiple) * multiple


def normalize_device_config(device_config: dict) -> dict:
    """ACHTUNG!!! This makes sure you don't get stuck cores. 
    Ensures (at least my understanding of) correct config before touching ttml"""
    mesh_shape = list(device_config.get("mesh_shape", [1, 1]))
    if len(mesh_shape) != 2:
        raise ValueError(f"mesh_shape must have 2 dims, got: {mesh_shape}")
    if any(int(x) <= 0 for x in mesh_shape):
        raise ValueError(f"mesh_shape values must be > 0, got: {mesh_shape}")
    mesh_shape = [int(mesh_shape[0]), int(mesh_shape[1])]
    num_devices = mesh_shape[0] * mesh_shape[1]

    device_ids = device_config.get("device_ids") or list(range(num_devices))
    device_ids = [int(d) for d in device_ids]
    if len(device_ids) < num_devices:
        raise ValueError(
            f"device_ids has {len(device_ids)} entries but mesh requires {num_devices}: {device_ids}"
        )
    device_ids = device_ids[:num_devices]

    enable_ddp = bool(device_config.get("enable_ddp", False))
    enable_tp = bool(device_config.get("enable_tp", False))
    if num_devices == 1:
        enable_ddp = False
        enable_tp = False
    else:
        # ttml requires parallelization axes == mesh dims for multi-device mesh.
        axes = int(enable_ddp) + int(enable_tp)
        if axes != len(mesh_shape):
            raise ValueError(
                "Invalid multi-device parallelization config: for mesh_shape "
                f"{mesh_shape}, enable both enable_ddp and enable_tp. "
                f"Current values: enable_ddp={enable_ddp}, enable_tp={enable_tp}."
            )

    return {
        "mesh_shape": mesh_shape,
        "device_ids": device_ids,
        "enable_ddp": enable_ddp,
        "enable_tp": enable_tp,
    }


def open_device_from_config(device_config: dict) -> tuple:
    """Open ttml device (single or mesh) from config.

    Returns:
        (use_ddp, num_devices) - whether DDP is active, and device count.
    """
    cfg = normalize_device_config(device_config)
    mesh_shape = cfg["mesh_shape"]
    device_ids = cfg["device_ids"]
    num_devices = mesh_shape[0] * mesh_shape[1]
    is_multi = num_devices > 1
    print(
        "Device config:",
        f"mesh_shape={mesh_shape}, device_ids={device_ids}, "
        f"enable_ddp={cfg['enable_ddp']}, enable_tp={cfg['enable_tp']}",
    )

    # Enable fabric for multi-device mesh
    if is_multi and getattr(ttml.core.distributed, "enable_fabric", None):
        ttml.core.distributed.enable_fabric(num_devices)

    ctx = ttml.autograd.AutoContext.get_instance()
    if is_multi and device_ids:
        ctx.open_device(mesh_shape, device_ids)
    else:
        ctx.open_device()

    # Initialize parallelism context for multi-device
    if is_multi:
        ctx.initialize_parallelism_context(
            ttml.autograd.DistributedConfig(
                enable_ddp=cfg["enable_ddp"],
                enable_tp=cfg["enable_tp"],
            )
        )

    use_ddp = cfg["enable_ddp"] and is_multi
    return use_ddp, num_devices


def build_train_cfg(training: dict, seq_len: int) -> SimpleNamespace:
    """Build trainer config from training dict."""
    return SimpleNamespace(
        seq_len=seq_len,
        batch_size=int(training.get("batch_size", 64)),
        steps=int(training.get("max_steps", 5000)),
        gradient_accumulation_steps=int(training.get("gradient_accumulation_steps", 1)),
        eval_every=int(training.get("eval_every", 200)),
        log_interval=int(training.get("log_interval", 10)),
        model_save_interval=int(training.get("model_save_interval", 500)),
        warmup_steps=int(training.get("warmup_steps", 0)),
        lr_final_frac=float(training.get("lr_final_frac", 1.0)),
        warmdown_ratio=float(training.get("warmdown_ratio", 0.5)),
        use_clip_grad_norm=bool(training.get("use_clip_grad_norm", False)),
        clip_grad_norm_max_norm=float(training.get("clip_grad_norm_max_norm", 1.0)),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train NanoGPT on Tenstorrent hardware.")
    parser.add_argument("--steps", type=int, default=None,
                        help="Override max_steps from config.")
    parser.add_argument("--checkpoint-dir", type=str, default=None,
                        help="Directory for saving checkpoints.")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from latest checkpoint.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Load config and data only; skip training.")
    args = parser.parse_args()

    # Use inline configs (edit constants at top of file to change)
    training = TRAINING_CONFIG
    device_config = normalize_device_config(DEVICE_CONFIG)
    model_cfg = MODEL_CONFIG

    seq_len = int(training.get("max_sequence_length", 256))
    data_path = training.get("data_path", "data/sample.txt")
    tokenizer_type = training.get("tokenizer_type", "char")

    n_embd = int(model_cfg.get("n_embd", 128))
    n_layer = int(model_cfg.get("n_layer", 2))
    n_head = int(model_cfg.get("n_head", 4))

    # Load data (fail fast if missing)
    print("Loading data...")
    if not Path(data_path).exists():
        print(f"Error: Data file not found: {data_path}", file=sys.stderr)
        sys.exit(1)
    text = load_text_from_file(data_path)

    train_ids, val_ids, vocab_size, decode_fn, itos = prepare_data(
        text, tokenizer_type=tokenizer_type, vocab_pad_to_multiple=32
    )
    vocab_size = _round_up_to_tile(vocab_size, 32)
    print(f"  train tokens: {len(train_ids)}, val tokens: {len(val_ids)}, vocab_size: {vocab_size}")

    # Align seq_len to tile width (required by ttnn embedding_backward)
    TILE_WIDTH = 32
    max_usable_seq = len(train_ids) - 1
    if max_usable_seq < TILE_WIDTH:
        print(f"Error: Not enough train tokens (need at least {TILE_WIDTH + 1}).", file=sys.stderr)
        sys.exit(1)
    if seq_len > max_usable_seq:
        seq_len = max_usable_seq
    seq_len = (seq_len // TILE_WIDTH) * TILE_WIDTH
    print(f"  seq_len: {seq_len}")

    if args.dry_run:
        print("Dry run complete. Config and data loaded successfully.")
        return

    # Open device (returns DDP status and device count)
    use_ddp, num_devices = open_device_from_config(device_config)
    ctx = ttml.autograd.AutoContext.get_instance()
    ctx.set_seed(int(training.get("seed", 5489)))
    np.random.seed(int(training.get("seed", 5489)))

    # Build model
    print(f"Creating NanoGPT model (n_layer={n_layer}, n_embd={n_embd}, n_head={n_head})...")
    nanogpt_config = NanoGPTConfig(
        vocab_size=vocab_size,
        block_size=seq_len,
        n_embd=n_embd,
        n_layer=n_layer,
        n_head=n_head,
        dropout=0.0,
        bias=True,
        positional_embedding_type="trainable",
    )
    model = NanoGPT(nanogpt_config)

    # Checkpoint setup
    checkpoint_dir = args.checkpoint_dir or training.get("checkpoint_dir", "checkpoints")
    project_name = training.get("project_name", "tt_nanochat")
    checkpoint_base = os.path.join(checkpoint_dir, project_name)
    start_step = 0

    if args.resume:
        resume_path = find_latest_checkpoint(checkpoint_base)
        if resume_path:
            model_state, start_step, _, _, _, _, _ = load_checkpoint(resume_path)
            load_model_weights(model, model_state)
            print(f"  Resumed from step {start_step}")
        else:
            print("  No checkpoint found; starting from step 0.")

    # Optimizer
    lr = float(training.get("learning_rate", 0.0003))
    weight_decay = float(training.get("weight_decay", 0.01))
    adamw_cfg = ttml.optimizers.AdamWConfig.make(lr, 0.9, 0.999, 1e-8, weight_decay)
    optim = ttml.optimizers.MorehAdamW(model.parameters(), adamw_cfg)

    # Training config
    train_cfg = build_train_cfg(training, seq_len)
    if args.steps is not None:
        train_cfg.steps = args.steps

    model_config = {
        "n_embd": n_embd,
        "n_layer": n_layer,
        "n_head": n_head,
        "vocab_size": vocab_size,
        "block_size": seq_len,
    }
    training_snapshot = {
        "seq_len": seq_len,
        "data_path": data_path,
        "max_steps": train_cfg.steps,
        "batch_size": train_cfg.batch_size,
        "learning_rate": lr,
        "weight_decay": weight_decay,
    }

    # Train
    print(f"Training for {train_cfg.steps} steps (DDP={use_ddp}, devices={num_devices})...")
    try:
        train_losses, val_losses = _train_loop(
            train_cfg,
            model,
            optim,
            train_ids,
            val_ids,
            base_lr=lr,
            start_step=start_step,
            checkpoint_base=checkpoint_base,
            model_config=model_config,
            training_snapshot=training_snapshot,
            tokenizer_type=tokenizer_type,
            vocab_size=vocab_size,
            itos=itos,
            use_ddp=use_ddp,
            num_devices=num_devices,
        )
    except KeyboardInterrupt:
        print("\nTraining interrupted.")
        train_losses = []
    finally:
        if train_losses:
            print(f"Final loss: {train_losses[-1]:.4f}")
            # For DDP, create composer to gather sharded weights
            final_composer = None
            if use_ddp:
                device = ttml.autograd.AutoContext.get_instance().get_device()
                final_composer = ttml.core.distributed.concat_mesh_to_tensor_composer(device, 0)
            save_checkpoint(
                f"{checkpoint_base}_final",
                train_cfg.steps,
                model,
                model_config,
                training_snapshot,
                tokenizer_type=tokenizer_type,
                vocab_size=vocab_size,
                itos=itos or [],
                composer=final_composer,
            )
            print(f"Saved final checkpoint: {checkpoint_base}_final.pkl")
        print("Training finished.")
        ctx.close_device()


if __name__ == "__main__":
    main()
