"""Checkpoint save/load for tt-nanochat training and inference."""
from __future__ import annotations

import glob
import pickle
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def save_checkpoint(
    path: str,
    step: int,
    model: Any,
    model_config: Dict[str, Any],
    training_snapshot: Dict[str, Any],
    tokenizer_type: str = "char",
    vocab_size: int = 0,
    itos: Optional[List[str]] = None,
    composer: Any = None,
) -> str:
    """Save model state and metadata to pickle.

    For DDP/mesh training, pass composer so sharded tensors are gathered correctly.
    """
    import ttnn

    if not path.endswith(".pkl"):
        path = f"{path}.pkl"
    Path(path).parent.mkdir(parents=True, exist_ok=True)

    model_state: Dict[str, Dict[str, Any]] = {}
    for name, param in model.parameters().items():
        arr = param.tensor.to_numpy(ttnn.DataType.FLOAT32, composer=composer)
        model_state[name] = {"data": arr, "layout": "TILE", "shape": arr.shape}

    payload = {
        "step": step,
        "model_state": model_state,
        "model_config": model_config,
        "training_snapshot": training_snapshot,
        "tokenizer_type": tokenizer_type,
        "vocab_size": vocab_size,
        "itos": itos or [],
    }
    with open(path, "wb") as f:
        pickle.dump(payload, f)
    return path


def load_checkpoint(path: str) -> Tuple[Dict[str, Dict], int, Dict, Dict, str, int, List[str]]:
    """Load checkpoint, returning (model_state, step, model_config, training_snapshot, tokenizer_type, vocab_size, itos)."""
    with open(path, "rb") as f:
        data = pickle.load(f)
    return (
        data["model_state"],
        data.get("step", 0),
        data.get("model_config", {}),
        data.get("training_snapshot", {}),
        data.get("tokenizer_type", "char"),
        data.get("vocab_size", 0),
        data.get("itos", []),
    )


def find_latest_checkpoint(base_path: str) -> Optional[str]:
    """Return path to latest checkpoint matching {base_path}_step_*.pkl or {base_path}_final.pkl."""
    if base_path.endswith(".pkl"):
        base_path = base_path[:-4]
    files = glob.glob(f"{base_path}_step_*.pkl")
    final = f"{base_path}_final.pkl"
    if Path(final).exists():
        files.append(final)
    if not files:
        return None

    def step_key(p: str) -> float:
        if p.endswith("_final.pkl"):
            return float("inf")
        m = re.search(r"_step_(\d+)\.pkl$", p)
        return int(m.group(1)) if m else -1

    return max(files, key=step_key)


def prune_old_checkpoints(base_path: str, keep_last_n: int = 4) -> None:
    """Keep only the most recent keep_last_n step checkpoints; delete older ones."""
    if base_path.endswith(".pkl"):
        base_path = base_path[:-4]
    files = glob.glob(f"{base_path}_step_*.pkl")
    if not files:
        return

    def step_key(p: str) -> int:
        m = re.search(r"_step_(\d+)\.pkl$", p)
        return int(m.group(1)) if m else -1

    for path in sorted(files, key=step_key, reverse=True)[keep_last_n:]:
        try:
            Path(path).unlink()
        except OSError:
            pass


def _normalize_ddp_shape(arr: np.ndarray, target_shape: Optional[Tuple[int, int]] = None) -> np.ndarray:
    """Collapse DDP mesh dims so single-device inference gets (1,1,H,W) weights.

    Checkpoints from multi-device training have shape (mesh0, mesh1, H, W).
    This reshapes to match the target model's expected shape.
    """
    if arr.ndim != 4:
        return arr
    m0, m1, H, W = arr.shape
    if (m0, m1) == (1, 1) or m0 * m1 > 4:
        return arr

    if target_shape:
        t0, t1 = target_shape
        if (H, W) == (t0, t1):
            arr = arr[0, 0]
        elif m0 > 1 and m1 == 1 and (m0 * H, W) == (t0, t1):
            arr = arr.reshape(m0 * H, W)
        elif m1 > 1 and m0 == 1 and (H, m1 * W) == (t0, t1):
            arr = arr.reshape(H, m1 * W)
        else:
            arr = arr[0, 0]
    else:
        if m0 > 1 and m1 == 1:
            arr = arr.reshape(m0 * H, W)
        elif m1 > 1 and m0 == 1:
            arr = arr.reshape(H, m1 * W)
        else:
            arr = arr.reshape(m0 * H, m1 * W)

    arr = np.ascontiguousarray(arr)
    return arr.reshape(1, 1, *arr.shape) if arr.ndim == 2 else arr


def _get_param_shape(param: Any) -> Optional[Tuple[int, ...]]:
    """Extract shape tuple from a ttml parameter, or None on failure."""
    try:
        shp = param.tensor.shape()
        return tuple(int(x) for x in shp) if hasattr(shp, "__len__") else None
    except Exception:
        return None


def load_model_weights(model: Any, model_state: Dict[str, Dict]) -> None:
    """Load saved state into an existing model (in-place).

    Handles DDP-to-single-device shape normalization and truncation for
    smaller inference block_size (e.g. position embeddings).
    """
    import ttnn
    import ttml.autograd

    try:
        import ml_dtypes
        bf16_dtype = ml_dtypes.bfloat16
    except ImportError:
        bf16_dtype = np.float16

    params = model.parameters()
    for name, saved in model_state.items():
        if name not in params:
            continue
        param = params[name]
        arr = np.asarray(saved["data"], dtype=np.float32)

        param_shape = _get_param_shape(param)
        target_2d = (param_shape[-2], param_shape[-1]) if param_shape and len(param_shape) >= 2 else None
        arr = _normalize_ddp_shape(arr, target_shape=target_2d)

        if param_shape and len(param_shape) >= 1:
            nd = min(arr.ndim, len(param_shape))
            if any(arr.shape[i] > param_shape[i] for i in range(nd)):
                sl = tuple(slice(0, param_shape[i]) if arr.shape[i] > param_shape[i] else slice(None) for i in range(nd))
                sl += (slice(None),) * (arr.ndim - nd)
                arr = arr[sl].copy()

        layout = ttnn.Layout.ROW_MAJOR if saved.get("layout") == "ROW_MAJOR" else ttnn.Layout.TILE
        tensor = ttml.autograd.Tensor.from_numpy(arr.astype(bf16_dtype), layout=layout, new_type=ttnn.DataType.BFLOAT16)
        param.tensor.assign(tensor)
