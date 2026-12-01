"""Regression: `ezpz.models.llama3.model` could not be imported.

It did `from .args import TransformerModelArgs` with no `args` module in the
package, and subclassed an undefined `ModelProtocol` (a torchtitan protocol
whose import was commented out). Any import raised before the module body ran.
"""

from __future__ import annotations

import torch

from ezpz.models.llama3.args import TransformerModelArgs
from ezpz.models.llama3.model import Transformer


def test_llama3_tiny_forward_on_cpu():
    torch.manual_seed(0)
    args = TransformerModelArgs(
        dim=32,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        vocab_size=50,
        multiple_of=16,
        max_seq_len=16,
    )
    model = Transformer(args)
    tokens = torch.randint(0, args.vocab_size, (2, 8))
    logits = model(tokens)
    assert logits.shape == (2, 8, args.vocab_size)
    assert torch.isfinite(logits).all()
