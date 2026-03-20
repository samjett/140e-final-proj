#!/usr/bin/env python3
"""
Run the trained model: load a checkpoint and generate text (autoregressive).
Sampling uses temperature + top-k (no repetition penalty).

Example:
  python run_model.py --checkpoint checkpoints/tt_nanochat_final.pkl --prompt "Hello" --max-tokens 100
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import train_ttml  # noqa: F401  # sets up env
from train_ttml import open_device_from_config
from model.nanogpt import NanoGPTConfig, NanoGPT
from checkpoint import find_latest_checkpoint, load_checkpoint, load_model_weights

import numpy as np
import ttnn
import ttml


TILE = 32


def _tile_align(n: int) -> int:
    return max(TILE, (n // TILE) * TILE)


def _causal_mask_np(T: int) -> np.ndarray:
    m = np.tril(np.ones((T, T), dtype=np.float32))
    return m.reshape(1, 1, T, T)


def _sample(logits: np.ndarray, temperature: float, top_k: int) -> int:
    """Temperature + top-k sampling."""
    if temperature <= 0:
        return int(np.argmax(logits))
    if top_k and top_k > 0:
        k = min(top_k, len(logits))
        top_indices = np.argsort(logits)[-k:][::-1]
        top_vals = logits[top_indices] / temperature
        top_vals -= top_vals.max()
        exp = np.exp(top_vals)
        probs = exp / exp.sum()
        return int(top_indices[np.random.choice(k, p=probs)])
    logits = logits / temperature
    logits -= logits.max()
    exp = np.exp(logits)
    probs = exp / exp.sum()
    return int(np.random.choice(len(probs), p=probs))


def _open_device(seed: int):
    """Open SINGLE device for inference, return context. Model small enough for just one
    """
    cfg = {"mesh_shape": [1, 1], "device_ids": [0], "enable_ddp": False, "enable_tp": False}
    open_device_from_config(cfg)  # Returns (use_ddp=False, num_devices=1), but we ignore for inference
    ctx = ttml.autograd.AutoContext.get_instance()
    ctx.set_seed(seed)
    np.random.seed(seed)
    return ctx


def _make_model(model_config: dict, model_state: dict, block_size: int) -> NanoGPT:
    """Create NanoGPT, load checkpoint weights, set eval mode."""
    config = NanoGPTConfig(
        vocab_size=int(model_config.get("vocab_size", 256)),
        block_size=block_size,
        n_embd=int(model_config["n_embd"]),
        n_layer=int(model_config["n_layer"]),
        n_head=int(model_config["n_head"]),
        dropout=0.0,
        bias=True,
        positional_embedding_type="trainable",
    )
    model = NanoGPT(config)
    load_model_weights(model, model_state)
    model.eval()
    return model


def _to_tensor(arr: np.ndarray, layout, dtype) -> ttml.autograd.Tensor:
    return ttml.autograd.Tensor.from_numpy(arr, layout, dtype)


def _token_tensor(ids: list[int], seq_len: int) -> ttml.autograd.Tensor:
    x = np.full((1, 1, 1, seq_len), 0, dtype=np.uint32)
    x[0, 0, 0, : len(ids)] = np.array(ids, dtype=np.uint32)
    return _to_tensor(x, ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32)


def _logits_to_np(logits) -> np.ndarray:
    return logits.to_numpy(ttnn.DataType.FLOAT32)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Load checkpoint and generate text with the trained model."
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to .pkl checkpoint (default: latest in checkpoints/tt_nanochat)",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="The ",
        help="Text prompt to complete (default: 'The ')",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=80,
        help="Max new tokens to generate (default: 80)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.8,
        help="Sampling temperature; 0 = greedy (default: 0.8)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=50,
        help="Top-k sampling; 0 = use full vocab (default: 50)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for sampling (default: 42)",
    )
    args = parser.parse_args()

    # Resolve checkpoint path
    if args.checkpoint and Path(args.checkpoint).exists():
        ckpt_path = args.checkpoint
    else:
        base = args.checkpoint or "checkpoints/tt_nanochat"
        ckpt_path = find_latest_checkpoint(base)
    if not ckpt_path or not Path(ckpt_path).exists():
        print("No checkpoint found. Train first with: python train_ttml.py", file=sys.stderr)
        sys.exit(1)

    print(f"Loading checkpoint: {ckpt_path}")
    model_state, step, model_config, _, tokenizer_type, vocab_size, itos = load_checkpoint(
        ckpt_path
    )
    if tokenizer_type != "char" or not itos:
        print("Only char tokenizer from checkpoint is supported.", file=sys.stderr)
        sys.exit(1)

    stoi = {s: i for i, s in enumerate(itos)}

    def encode(s: str) -> list[int]:
        return [stoi.get(c, 0) for c in s]

    def decode(ids: list[int]) -> str:
        return "".join(itos[i] if 0 <= i < len(itos) else "?" for i in ids)

    block_size = int(model_config.get("block_size", 512))
    print(f"Model block_size={block_size}")

    ctx = _open_device(args.seed)
    model = _make_model(model_config, model_state, block_size)

    ids = encode(args.prompt)
    if not ids:
        ids = [0]
    if len(ids) > block_size:
        ids = ids[-block_size:]
        print(f"Prompt truncated to last {block_size} chars")

    print(f"Prompt ({len(ids)} chars): {repr(decode(ids))}")
    print("---")
    print(decode(ids), end="", flush=True)

    mask_np = _causal_mask_np(block_size)
    gen_start = time.perf_counter()

    for _ in range(args.max_tokens):
        ctx_ids = ids[-block_size:]
        L = len(ctx_ids)
        tt_x = _token_tensor(ctx_ids, block_size)
        tt_mask = _to_tensor(mask_np, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16)

        logits_tt = model(tt_x, tt_mask)
        logits_np = _logits_to_np(logits_tt)
        last_logits = logits_np[0, 0, L - 1, :].astype(np.float64)
        del tt_x, tt_mask, logits_tt

        next_id = _sample(last_logits, args.temperature, args.top_k)
        ids.append(next_id)
        print(decode([next_id]), end="", flush=True)

    gen_elapsed = time.perf_counter() - gen_start
    tok_per_sec = args.max_tokens / gen_elapsed if gen_elapsed > 0 else 0.0
    print(f"\n---\nGenerated {args.max_tokens} tokens in {gen_elapsed:.1f}s ({tok_per_sec:.1f} tok/s)")
    ctx.close_device()


if __name__ == "__main__":
    main()
