# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""Configuration for :mod:`ezpz.models.llama3.model` (torchtitan-derived)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TransformerModelArgs:
    """Hyperparameters for the Llama 3 :class:`~ezpz.models.llama3.model.Transformer`.

    Field names and defaults mirror torchtitan's Llama 3
    ``TransformerModelArgs`` (Llama 3 8B shape), minus the training-spec
    hooks ezpz does not use.

    Attributes:
        dim: Model (embedding) dimension.
        n_layers: Number of transformer blocks.
        n_heads: Number of query heads.
        n_kv_heads: Number of key/value heads; ``None`` means ``n_heads``.
        vocab_size: Vocabulary size.
        multiple_of: Round the SwiGLU hidden size up to a multiple of this.
        ffn_dim_multiplier: Optional multiplier for the FFN hidden size.
        norm_eps: Epsilon for ``RMSNorm``.
        rope_theta: RoPE base frequency.
        max_seq_len: Maximum sequence length (RoPE table size).
        depth_init: Scale per-layer init std by layer depth when ``True``,
            by total layer count otherwise.
        use_flex_attn: Use ``FlexAttention`` instead of SDPA.
        attn_mask_type: Attention mask type (``"causal"`` or
            ``"block_causal"``).
        eos_id: End-of-sequence token id (used by ``block_causal`` masks).
    """

    dim: int = 4096
    n_layers: int = 32
    n_heads: int = 32
    n_kv_heads: int | None = None
    vocab_size: int = 128256
    multiple_of: int = 256
    ffn_dim_multiplier: float | None = None
    norm_eps: float = 1e-5
    rope_theta: float = 10000
    max_seq_len: int = 2048
    depth_init: bool = True
    use_flex_attn: bool = False
    attn_mask_type: str = "causal"
    eos_id: int = 0
