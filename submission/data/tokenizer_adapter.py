"""
Data and tokenizer adapter for tt-nanochat.
Outputs numpy arrays; caller converts to ttnn tensors (ttnn.from_torch(torch.from_numpy(...), device=...)).
No ttml dependency. Optional: plug in nanochat tokenizer when available.
"""

import os
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import numpy as np


# --- Char tokenizer (no external deps; matches common pattern for testing) ---

PAD_TOKEN = "<PAD>"
BEGIN_TOKEN = "<BEG>"
END_TOKEN = "<END>"


class CharTokenizer:
    """Character-level tokenizer from a text corpus. Optional PAD/BEG/END tokens."""

    def __init__(
        self,
        text: str,
        add_padding_token: bool = True,
        add_begin_end_tokens: bool = True,
    ):
        chars = sorted(list(set(text)))
        self.stoi = {}
        self.itos = []

        if add_padding_token:
            self.stoi[PAD_TOKEN] = 0
            self.itos.append(PAD_TOKEN)

        for ch in chars:
            if ch in self.stoi:
                continue
            self.stoi[ch] = len(self.itos)
            self.itos.append(ch)

        if add_begin_end_tokens:
            self.stoi[BEGIN_TOKEN] = len(self.itos)
            self.itos.append(BEGIN_TOKEN)
            self.stoi[END_TOKEN] = len(self.itos)
            self.itos.append(END_TOKEN)

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    def encode(self, s: str) -> list:
        return [self.stoi[c] for c in s]

    def decode(self, ids) -> str:
        return "".join(self.itos[i] for i in ids)


# --- Batch and causal mask (numpy; ttnn conversion in runner) ---


def get_batch(
    split_ids: np.ndarray,
    seq_len: int,
    batch_size: int,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Sample a batch of (input, target) sequences from token ids.
    Input  x[i] = ids[i : i+seq_len],   target y[i] = ids[i+1 : i+seq_len+1].

    Returns:
        x: [batch_size, seq_len] uint32
        y: [batch_size, seq_len] uint32
    """
    n = len(split_ids) - seq_len
    if n <= 0:
        raise ValueError(f"Not enough tokens for seq_len={seq_len}: need > {seq_len}, got {len(split_ids)}")
    if rng is None:
        rng = np.random.default_rng()
    ix = rng.integers(0, n, size=(batch_size,))
    x = np.stack([split_ids[i : i + seq_len] for i in ix], axis=0)
    y = np.stack([split_ids[i + 1 : i + seq_len + 1] for i in ix], axis=0)
    return x.astype(np.uint32), y.astype(np.uint32)


def build_causal_mask(T: int, dtype: type = np.float32) -> np.ndarray:
    """
    Causal attention mask: 0 on and below diagonal, -inf above.
    Shape [1, 1, T, T]. Add to attention scores before softmax.
    """
    mask = np.triu(np.full((T, T), -np.inf, dtype=dtype), k=1)
    return mask.reshape(1, 1, T, T).astype(dtype)


# --- Dataset: lazy sliding window (like tt-train InMemoryTokenDataset) ---


class InMemoryTokenDataset:
    """Lazy token dataset: stores ids once, yields (input, target) sliding windows."""

    def __init__(self, tokens: np.ndarray, seq_length: int):
        self.tokens = tokens
        self.seq_length = seq_length

    def __len__(self) -> int:
        if len(self.tokens) <= self.seq_length:
            return 0
        return len(self.tokens) - self.seq_length

    def __getitem__(self, index: int) -> Tuple[np.ndarray, np.ndarray]:
        return (
            self.tokens[index : index + self.seq_length],
            self.tokens[index + 1 : index + self.seq_length + 1],
        )


# --- Load text and prepare train/val ids ---


def load_text_from_file(path: str) -> str:
    """Load raw text from a file."""
    path = Path(path)
    if not path.is_absolute():
        # Resolve relative to cwd or tt-nanochat root
        base = Path(__file__).resolve().parent.parent
        path = base / path
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return f.read()


def prepare_data(
    text: str,
    tokenizer_type: str = "char",
    train_split: float = 0.9,
    vocab_pad_to_multiple: Optional[int] = 32,
) -> Tuple[np.ndarray, np.ndarray, int, Callable, List[str]]:
    """
    Tokenize text and split into train/val ids.

    Returns:
        train_ids: 1D uint32 array
        val_ids: 1D uint32 array
        vocab_size: int (padded to vocab_pad_to_multiple if given)
        decode_fn: callable(ids) -> str
        itos: index-to-string list for checkpoint (char tokenizer only)
    """
    if tokenizer_type != "char":
        raise ValueError("Only tokenizer_type='char' is implemented; use nanochat BPE when added.")

    tokenizer = CharTokenizer(text)
    ids = np.array(tokenizer.encode(text), dtype=np.uint32)
    n = len(ids)
    n_train = int(n * train_split)
    train_ids = ids[:n_train]
    val_ids = ids[n_train:]

    vocab_size = tokenizer.vocab_size
    if vocab_pad_to_multiple is not None:
        vocab_size = ((vocab_size + vocab_pad_to_multiple - 1) // vocab_pad_to_multiple) * vocab_pad_to_multiple

    def decode_fn(ids):
        return tokenizer.decode(list(ids))

    return train_ids, val_ids, vocab_size, decode_fn, list(tokenizer.itos)


def create_dataset_from_text(
    text: str,
    sequence_length: int,
    tokenizer_type: str = "char",
) -> Tuple[InMemoryTokenDataset, CharTokenizer]:
    """Build InMemoryTokenDataset and tokenizer from text (for compatibility with tt-train style)."""
    tokenizer = CharTokenizer(text)
    tokens = np.array(tokenizer.encode(text), dtype=np.uint32)
    return InMemoryTokenDataset(tokens, sequence_length), tokenizer
