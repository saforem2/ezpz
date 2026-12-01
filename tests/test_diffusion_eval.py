"""Regression: `ezpz.examples.diffusion.test()` crashed on every call.

It used `dist.all_reduce` / `dist.ReduceOp` without importing
`torch.distributed` (only `ezpz.distributed` was imported), and
`F.nll_loss` with `F` bound to `torch.functional` instead of
`torch.nn.functional`. Either was a `NameError` / `AttributeError` the first
time the eval path ran.
"""

from __future__ import annotations

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ezpz.examples import diffusion


def test_diffusion_uses_nn_functional():
    assert diffusion.F is torch.nn.functional


def test_diffusion_test_runs_single_process_on_cpu(monkeypatch):
    monkeypatch.setattr(diffusion.ezpz, "get_torch_device", lambda: "cpu")
    monkeypatch.setattr(diffusion.ezpz, "get_local_rank", lambda: 0)
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 3), nn.LogSoftmax(dim=-1))
    xs = torch.randn(10, 4)
    ys = torch.randint(0, 3, (10,))
    loader = DataLoader(TensorDataset(xs, ys), batch_size=4)

    metrics = diffusion.test(model, loader)

    with torch.no_grad():
        out = model(xs)
        expected_loss = nn.functional.nll_loss(out, ys, reduction="sum") / 10
        expected_acc = 100.0 * (out.argmax(dim=1) == ys).sum() / 10
    assert float(metrics["test_loss"]) == pytest.approx(float(expected_loss), rel=1e-5)
    assert float(metrics["test_acc"]) == pytest.approx(float(expected_acc))
