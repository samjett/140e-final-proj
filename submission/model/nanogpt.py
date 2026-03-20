"""
Self-contained NanoGPT model (consolidated from ttml.models.nanogpt).
Uses ttml only as framework (autograd, modules, ops). Checkpoint keys match ttml NanoGPT.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Dict, Literal

import numpy as np
import ml_dtypes

import ttnn
import ttml
from ttml.modules import AbstractModuleBase, Parameter, ModuleList, RunMode, LinearLayer
from ttml.models import RunnerType, WeightTyingType, memory_efficient_runner, KvCache


# -----------------------------------------------------------------------------
# Embedding
# -----------------------------------------------------------------------------


class Embedding(AbstractModuleBase):
    """Embedding layer implemented in Python using ttml operations."""

    def __init__(self, num_embeddings: int, embedding_dim: int) -> None:
        super().__init__()
        weight_shape = (1, 1, num_embeddings, embedding_dim)
        weight_np = np.random.normal(0.0, 0.02, size=weight_shape).astype(
            ml_dtypes.bfloat16
        )
        weight_tensor = ttml.autograd.Tensor.from_numpy(
            weight_np, layout=ttnn.Layout.TILE
        )
        self.weight = Parameter(weight_tensor)

    def forward(self, x: ttml.autograd.Tensor) -> ttml.autograd.Tensor:
        return ttml.ops.embedding.embedding(x, self.weight.tensor)


# -----------------------------------------------------------------------------
# Positional embeddings
# -----------------------------------------------------------------------------


def sin_pos_embedding_np(seq_len: int, d_model: int) -> np.ndarray:
    """Sinusoidal positional embeddings (Attention Is All You Need)."""
    if d_model % 2 != 0:
        raise ValueError(f"d_model must be even, got {d_model}")
    position = np.arange(seq_len)[:, np.newaxis]
    div_term = np.exp(
        np.arange(0, d_model, 2) * (-np.log(10000.0) / d_model)
    )
    pe = np.zeros((seq_len, d_model))
    pe[:, 0::2] = np.sin(position * div_term)
    pe[:, 1::2] = np.cos(position * div_term)
    return pe


class PositionalEmbedding(AbstractModuleBase):
    """Positional embedding (fixed sinusoidal)."""

    def __init__(
        self, sequence_length: int, embedding_dim: int, dropout_prob: float = 0.0
    ) -> None:
        super().__init__()
        self.sequence_length = sequence_length
        self.dropout_prob = dropout_prob
        device = ttml.autograd.AutoContext.get_instance().get_device()
        emb_np = sin_pos_embedding_np(sequence_length, embedding_dim)
        emb_np = emb_np.astype(np.float32)
        emb_np = emb_np.reshape(1, 1, sequence_length, embedding_dim)
        emb = ttnn.Tensor(emb_np, ttnn.float32, device, ttnn.TILE_LAYOUT)
        emb = ttnn.typecast(emb, ttnn.bfloat16)
        self.positional_embedding = emb

    def forward(
        self, input: ttml.autograd.Tensor, start_pos: int = 0
    ) -> ttml.autograd.Tensor:
        if len(input.shape()) != 4:
            raise ValueError(
                f"PositionalEmbedding: input tensor must have 4 dimensions. Got rank {len(input.shape())}"
            )
        seq_len = input.shape()[2]
        if start_pos == 0 and seq_len == self.sequence_length:
            pe = self.positional_embedding
        else:
            if start_pos + seq_len > self.sequence_length:
                raise ValueError(
                    f"PositionalEmbedding: start_pos ({start_pos}) + seq_len ({seq_len}) "
                    f"exceeds sequence_length ({self.sequence_length})"
                )
            pe = ttnn.slice(
                self.positional_embedding,
                [0, 0, start_pos, 0],
                [1, 1, start_pos + seq_len, input.shape()[-1]],
                [1, 1, 1, 1],
            )
        x = ttml.ops.binary.add(input, pe)
        if self.get_run_mode() == RunMode.TRAIN and self.dropout_prob > 0.0:
            x = ttml.ops.dropout.dropout(x, self.dropout_prob)
        return x


class TrainablePositionalEmbedding(AbstractModuleBase):
    """Trainable positional embedding matching C++ TrainablePositionalEmbedding."""

    def __init__(
        self, sequence_length: int, embedding_dim: int, dropout_prob: float = 0.0
    ) -> None:
        super().__init__()
        self.sequence_length = sequence_length
        self.embedding_dim = embedding_dim
        self.dropout_prob = dropout_prob
        weight_shape = (1, 1, sequence_length, embedding_dim)
        weight_np = np.random.normal(0.0, 0.02, size=weight_shape).astype(
            ml_dtypes.bfloat16
        )
        weight_tensor = ttml.autograd.Tensor.from_numpy(
            weight_np, layout=ttnn.Layout.TILE
        )
        self.weight = Parameter(weight_tensor)

    def forward(
        self, x: ttml.autograd.Tensor, start_pos: int = 0
    ) -> ttml.autograd.Tensor:
        if len(x.shape()) != 4:
            raise ValueError(
                f"TrainablePositionalEmbedding: input tensor must have 4 dimensions. Got rank {len(x.shape())}"
            )
        seq_len = x.shape()[-2]
        if start_pos == 0 and seq_len == self.sequence_length:
            out = ttml.ops.binary.add(x, self.weight.tensor)
        else:
            if start_pos + seq_len > self.sequence_length:
                raise ValueError(
                    f"TrainablePositionalEmbedding: start_pos ({start_pos}) + seq_len ({seq_len}) "
                    f"exceeds sequence_length ({self.sequence_length})"
                )
            wpe = self.weight.tensor.get_value()
            pos_slice = ttnn.slice(
                wpe,
                [0, 0, start_pos, 0],
                [1, 1, start_pos + seq_len, self.embedding_dim],
                [1, 1, 1, 1],
            )
            out = ttml.ops.binary.add(x, ttml.autograd.create_tensor(pos_slice))
        if self.get_run_mode() == RunMode.TRAIN and self.dropout_prob > 0.0:
            out = ttml.ops.dropout.dropout(out, self.dropout_prob)
        return out


# -----------------------------------------------------------------------------
# MLP
# -----------------------------------------------------------------------------


class GPTMLP(AbstractModuleBase):
    """GPT-style MLP (feed-forward) layer."""

    def __init__(self, embedding_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        self.dropout_prob = dropout
        self.fc1 = LinearLayer(embedding_dim, embedding_dim * 4, True)
        self.fc2 = LinearLayer(embedding_dim * 4, embedding_dim, True)

    def forward(self, x: ttml.autograd.Tensor) -> ttml.autograd.Tensor:
        x = self.fc1(x)
        x = ttml.ops.unary.gelu(x)
        x = self.fc2(x)
        if self.get_run_mode() == RunMode.TRAIN and self.dropout_prob > 0.0:
            x = ttml.ops.dropout.dropout(x, self.dropout_prob)
        return x


# -----------------------------------------------------------------------------
# Multi-head attention
# -----------------------------------------------------------------------------


class MultiHeadAttention(AbstractModuleBase):
    """Multi-head attention using ttml LinearLayer and ops."""

    def __init__(
        self, embedding_dim: int, num_heads: int, dropout: float = 0.0
    ) -> None:
        super().__init__()
        assert embedding_dim % num_heads == 0, "embedding_dim must be divisible by num_heads"
        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads
        self.dropout_prob = dropout
        self.qkv_linear = LinearLayer(embedding_dim, embedding_dim * 3, True)
        self.out_linear = LinearLayer(embedding_dim, embedding_dim, True)

    def forward(
        self, x: ttml.autograd.Tensor, mask: Optional[ttml.autograd.Tensor] = None
    ) -> ttml.autograd.Tensor:
        qkv = self.qkv_linear(x)
        query, key, value = ttml.ops.multi_head_utils.heads_creation(
            qkv, self.num_heads
        )
        attn_out = ttml.ops.attention.scaled_dot_product_attention(
            query, key, value, mask
        )
        attention_out = ttml.ops.multi_head_utils.heads_fusion(attn_out)
        out = self.out_linear(attention_out)
        if self.get_run_mode() == RunMode.TRAIN and self.dropout_prob > 0.0:
            out = ttml.ops.dropout.dropout(out, self.dropout_prob)
        return out

    def forward_kv(
        self,
        x: ttml.autograd.Tensor,
        mask: ttml.autograd.Tensor,
        kv_cache: KvCache,
        layer_idx: int,
        new_tokens: int,
    ) -> ttml.autograd.Tensor:
        qkv = self.qkv_linear(x)
        query, key, value = ttml.ops.multi_head_utils.heads_creation(
            qkv, self.num_heads
        )
        kv_cache.update(
            layer_idx, key.get_value(), value.get_value(), new_tokens
        )
        k_cache = kv_cache.get_k_cache(layer_idx)
        v_cache = kv_cache.get_v_cache(layer_idx)
        seq_end = mask.shape()[-1]
        token_end = [k_cache.shape[0], k_cache.shape[1], seq_end, k_cache.shape[3]]
        step = [1, 1, 1, 1]
        k_slice = ttnn.slice(k_cache, [0, 0, 0, 0], token_end, step)
        v_slice = ttnn.slice(v_cache, [0, 0, 0, 0], token_end, step)
        k_proc = ttml.autograd.create_tensor(k_slice)
        v_proc = ttml.autograd.create_tensor(v_slice)
        attn_out = ttml.ops.attention.scaled_dot_product_attention(
            query, k_proc, v_proc, mask
        )
        attention_out = ttml.ops.multi_head_utils.heads_fusion(attn_out)
        out = self.out_linear(attention_out)
        if self.get_run_mode() == RunMode.TRAIN and self.dropout_prob > 0.0:
            out = ttml.ops.dropout.dropout(out, self.dropout_prob)
        return out


# -----------------------------------------------------------------------------
# Layer norm and GPT block
# -----------------------------------------------------------------------------


class LayerNorm(AbstractModuleBase):
    """Layer normalization with gamma and beta parameters."""

    def __init__(
        self,
        embedding_dim: int,
        bias: bool = True,
        use_composite_layernorm: bool = False,
    ) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        self.use_composite_layernorm = use_composite_layernorm
        ln_shape = (1, 1, 1, embedding_dim)
        gamma_np = np.ones(ln_shape, dtype=ml_dtypes.bfloat16)
        gamma_tensor = ttml.autograd.Tensor.from_numpy(
            gamma_np, layout=ttnn.Layout.TILE
        )
        self.gamma = Parameter(gamma_tensor)
        if bias:
            beta_np = np.zeros(ln_shape, dtype=ml_dtypes.bfloat16)
            beta_tensor = ttml.autograd.Tensor.from_numpy(
                beta_np, layout=ttnn.Layout.TILE
            )
            self.beta = Parameter(beta_tensor)
        else:
            self.beta = None

    def forward(self, x: ttml.autograd.Tensor) -> ttml.autograd.Tensor:
        if self.use_composite_layernorm:
            layernorm_op = ttml.ops.layernorm.composite_layernorm
        else:
            layernorm_op = ttml.ops.layernorm.layernorm
        return layernorm_op(
            x, self.gamma.tensor, self.beta.tensor if self.beta else None
        )


class GPTBlock(AbstractModuleBase):
    """GPT transformer block with attention and MLP."""

    def __init__(
        self,
        embedding_dim: int,
        num_heads: int,
        dropout: float = 0.0,
        bias: bool = True,
        use_composite_layernorm: bool = False,
    ) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        self.ln1 = LayerNorm(embedding_dim, bias, use_composite_layernorm)
        self.ln2 = LayerNorm(embedding_dim, bias, use_composite_layernorm)
        self.attention = MultiHeadAttention(embedding_dim, num_heads, dropout)
        self.mlp = GPTMLP(embedding_dim, dropout)

    def forward(
        self, x: ttml.autograd.Tensor, mask: Optional[ttml.autograd.Tensor] = None
    ) -> ttml.autograd.Tensor:
        residual = x
        x = self.ln1(x)
        x = self.attention(x, mask)
        x = ttml.ops.binary.add(x, residual)
        residual = x
        x = self.ln2(x)
        x = self.mlp(x)
        x = ttml.ops.binary.add(x, residual)
        return x

    def forward_kv(
        self,
        x: ttml.autograd.Tensor,
        mask: ttml.autograd.Tensor,
        kv_cache: KvCache,
        layer_idx: int,
        new_tokens: int,
    ) -> ttml.autograd.Tensor:
        residual = x
        x = self.ln1(x)
        x = self.attention.forward_kv(x, mask, kv_cache, layer_idx, new_tokens)
        x = ttml.ops.binary.add(x, residual)
        residual = x
        x = self.ln2(x)
        x = self.mlp(x)
        x = ttml.ops.binary.add(x, residual)
        return x


# -----------------------------------------------------------------------------
# Weight init and config
# -----------------------------------------------------------------------------


def initialize_weights_gpt2(parameters: Dict[str, ttml.autograd.Tensor]) -> None:
    """Initialize weights to match C++ initialize_weights_gpt2 (normal 0.02, bias 0)."""
    for name, tensor in parameters.items():
        shape = tensor.shape()
        if "weight" in name:
            weight_np = np.random.normal(0.0, 0.02, size=shape).astype(
                ml_dtypes.bfloat16
            )
            new_tensor = ttml.autograd.Tensor.from_numpy(
                weight_np, layout=ttnn.Layout.TILE
            )
            tensor.assign(new_tensor)
        elif "bias" in name:
            bias_np = np.zeros(shape, dtype=ml_dtypes.bfloat16)
            new_tensor = ttml.autograd.Tensor.from_numpy(
                bias_np, layout=ttnn.Layout.TILE
            )
            tensor.assign(new_tensor)


@dataclass
class NanoGPTExperimentalConfig:
    use_composite_layernorm: bool = False


@dataclass
class NanoGPTConfig:
    """Configuration for NanoGPT model."""

    vocab_size: int = 50304
    block_size: int = 1024
    n_embd: int = 768
    n_layer: int = 12
    n_head: int = 12
    dropout: float = 0.2
    bias: bool = True
    runner_type: RunnerType = RunnerType.Default
    weight_tying: WeightTyingType = WeightTyingType.Disabled
    positional_embedding_type: Literal["trainable", "fixed"] = "trainable"
    experimental: NanoGPTExperimentalConfig = field(
        default_factory=NanoGPTExperimentalConfig
    )


# -----------------------------------------------------------------------------
# NanoGPT
# -----------------------------------------------------------------------------


class NanoGPT(AbstractModuleBase):
    """NanoGPT model; parameter names match ttml NanoGPT for checkpoint compatibility."""

    def __init__(self, config: NanoGPTConfig) -> None:
        super().__init__()
        self.config = config

        self.fc = LinearLayer(config.n_embd, config.vocab_size, False)
        vocab_size_divisible_by_32 = (config.vocab_size + 31) // 32 * 32
        self.tok_emb = Embedding(vocab_size_divisible_by_32, config.n_embd)

        if config.weight_tying == WeightTyingType.Enabled:
            self.tok_emb.weight = self.fc.get_weight()

        if config.positional_embedding_type == "trainable":
            self.pos_emb = TrainablePositionalEmbedding(
                config.block_size, config.n_embd, config.dropout
            )
        elif config.positional_embedding_type == "fixed":
            self.pos_emb = PositionalEmbedding(
                config.block_size, config.n_embd, config.dropout
            )
        else:
            raise ValueError(
                f"Unsupported positional_embedding_type={config.positional_embedding_type!r}; expected 'trainable' or 'fixed'."
            )

        self.blocks = ModuleList(
            [
                GPTBlock(
                    config.n_embd,
                    config.n_head,
                    config.dropout,
                    config.bias,
                    config.experimental.use_composite_layernorm,
                )
                for _ in range(config.n_layer)
            ]
        )

        ln_f_shape = (1, 1, 1, config.n_embd)
        gamma_f_np = np.ones(ln_f_shape, dtype=ml_dtypes.bfloat16)
        gamma_f_tensor = ttml.autograd.Tensor.from_numpy(
            gamma_f_np, layout=ttnn.Layout.TILE
        )
        self.ln_f_gamma = Parameter(gamma_f_tensor)
        if config.bias:
            beta_f_np = np.zeros(ln_f_shape, dtype=ml_dtypes.bfloat16)
            beta_f_tensor = ttml.autograd.Tensor.from_numpy(
                beta_f_np, layout=ttnn.Layout.TILE
            )
            self.ln_f_beta = Parameter(beta_f_tensor)
        else:
            self.ln_f_beta = None

        initialize_weights_gpt2(self.parameters())

    def forward(
        self, idx: ttml.autograd.Tensor, mask: Optional[ttml.autograd.Tensor] = None
    ) -> ttml.autograd.Tensor:
        tok_emb_out = self.tok_emb(idx)
        out = self.pos_emb(tok_emb_out)

        for block in self.blocks:
            if self.config.runner_type == RunnerType.MemoryEfficient:
                out = memory_efficient_runner(block, out, mask)
            elif self.config.runner_type == RunnerType.Default:
                out = block(out, mask)
            else:
                raise ValueError(
                    "Unknown runner type. Supported runner types ['default', 'memory_efficient']"
                )

        if self.config.experimental.use_composite_layernorm:
            layernorm_op = ttml.ops.layernorm.composite_layernorm
        else:
            layernorm_op = ttml.ops.layernorm.layernorm

        out = layernorm_op(
            out,
            self.ln_f_gamma.tensor,
            self.ln_f_beta.tensor if self.ln_f_beta else None,
        )
        logits = self.fc(out)
        return logits

    def forward_kv(
        self,
        idx: ttml.autograd.Tensor,
        mask: ttml.autograd.Tensor,
        kv_cache: KvCache,
        new_tokens: int,
    ) -> ttml.autograd.Tensor:
        tok_emb_out = self.tok_emb(idx)
        start_pos = kv_cache.get_cache_position()
        out = self.pos_emb(tok_emb_out, start_pos=start_pos)
        for i, block in enumerate(self.blocks):
            out = block.forward_kv(out, mask, kv_cache, layer_idx=i, new_tokens=new_tokens)
        if self.config.experimental.use_composite_layernorm:
            layernorm_op = ttml.ops.layernorm.composite_layernorm
        else:
            layernorm_op = ttml.ops.layernorm.layernorm
        out = layernorm_op(
            out,
            self.ln_f_gamma.tensor,
            self.ln_f_beta.tensor if self.ln_f_beta else None,
        )
        logits = self.fc(out)
        return logits


def create_kv_cache_mask(
    query_seq_len: int, cache_position: int
) -> ttml.autograd.Tensor:
    """Build causal mask for KV-cached inference.

    For prefill: query_seq_len = prompt_len, cache_position = 0
    For decode:  query_seq_len = 1, cache_position = tokens_so_far
    """
    TILE = 32
    total_seq = cache_position + query_seq_len
    padded_q = ((query_seq_len + TILE - 1) // TILE) * TILE
    padded_s = ((total_seq + TILE - 1) // TILE) * TILE

    mask = np.zeros((padded_q, padded_s), dtype=np.float32)
    for i in range(query_seq_len):
        for j in range(cache_position + i + 1):
            mask[i, j] = 1.0
    mask = mask.reshape(1, 1, padded_q, padded_s)
    return ttml.autograd.Tensor.from_numpy(
        mask, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16
    )


def create_nanogpt(config: NanoGPTConfig) -> NanoGPT:
    """Factory to create a NanoGPT model."""
    return NanoGPT(config)


__all__ = [
    "Embedding",
    "PositionalEmbedding",
    "TrainablePositionalEmbedding",
    "GPTBlock",
    "GPTMLP",
    "LayerNorm",
    "MultiHeadAttention",
    "NanoGPT",
    "NanoGPTExperimentalConfig",
    "NanoGPTConfig",
    "create_nanogpt",
    "create_kv_cache_mask",
    "initialize_weights_gpt2",
]
