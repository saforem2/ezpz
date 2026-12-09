"""Tests for :mod:`ezpz.fsdp` (trainable-parameter audit for FSDP2).

Single-process gloo backend; no network, no GPU. The gloo init dance
uses a file-store rendezvous (no network) and is kept minimal -- no
``mp.spawn``, unlike ``tests/test_fsdp_tp_frozen_unit_reshard.py``.
"""

from __future__ import annotations

import sys

import pytest

torch = pytest.importorskip("torch")
import torch.distributed as dist  # noqa: E402
import torch.nn as nn  # noqa: E402

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="gloo rendezvous is POSIX-only here"
)

from ezpz import fsdp as ezpz_fsdp  # noqa: E402
from ezpz.fsdp import assert_trainable_sharded, unmanaged_trainable_params  # noqa: E402


@pytest.fixture(scope="session")
def pg(tmp_path_factory):
    """Single-rank gloo process group backed by a file store (no network)."""
    if dist.is_available() and not dist.is_initialized():
        store = tmp_path_factory.mktemp("gloo") / "store"
        dist.init_process_group(
            backend="gloo",
            init_method=f"file://{store}",
            rank=0,
            world_size=1,
        )
    yield
    # Leave the process group alive for the whole session; destroying
    # and re-creating gloo PGs in one process is a needless flake source.


class _TwoLinear(nn.Module):
    """Two trainable children plus one frozen child (`frozen`)."""

    def __init__(self) -> None:
        super().__init__()
        self.a = nn.Linear(4, 4)
        self.b = nn.Linear(4, 4)
        self.frozen = nn.Linear(4, 4)
        for p in self.frozen.parameters():
            p.requires_grad_(False)

    def forward(self, x):  # pragma: no cover - not exercised
        return self.b(self.a(x)) + self.frozen(x)


def _fully_shard():
    # Canonical home since torch 2.4: torch.distributed.fsdp.fully_shard.
    from torch.distributed.fsdp import fully_shard

    return fully_shard


def _mesh():
    from torch.distributed.device_mesh import init_device_mesh

    return init_device_mesh("cpu", (1,))


def test_fsdp_module_attribute_available():
    # torch >= 2.4 ships torch.distributed.fsdp.FSDPModule; older builds
    # would leave it as None and the audit helpers would raise.
    if ezpz_fsdp.FSDPModule is None:
        pytest.skip(
            "FSDP2 (torch.distributed.fsdp.FSDPModule) unavailable in this torch"
        )
    assert ezpz_fsdp.FSDPModule is not None


def test_nothing_wrapped_all_trainable_unmanaged(pg):
    model = _TwoLinear()
    names = unmanaged_trainable_params(model)
    assert names == sorted(names)
    assert names == [
        "a.bias",
        "a.weight",
        "b.bias",
        "b.weight",
    ]
    with pytest.raises(RuntimeError, match="not managed by any fully_shard"):
        assert_trainable_sharded(model, context="unit-test")


def test_only_a_wrapped_leaves_b_unmanaged(pg):
    fully_shard = _fully_shard()
    model = _TwoLinear()
    mesh = _mesh()
    fully_shard(model.a, mesh=mesh)
    names = unmanaged_trainable_params(model)
    assert names == ["b.bias", "b.weight"]
    with pytest.raises(RuntimeError, match="not managed by any fully_shard"):
        assert_trainable_sharded(model)


def test_both_children_wrapped_is_clean(pg):
    fully_shard = _fully_shard()
    model = _TwoLinear()
    mesh = _mesh()
    fully_shard(model.a, mesh=mesh)
    fully_shard(model.b, mesh=mesh)
    assert unmanaged_trainable_params(model) == []
    assert_trainable_sharded(model)  # raises on failure


def test_root_wrapped_covers_everything(pg):
    fully_shard = _fully_shard()
    model = _TwoLinear()
    mesh = _mesh()
    # Only the root is sharded; children are not individually wrapped.
    fully_shard(model, mesh=mesh)
    assert unmanaged_trainable_params(model) == []
    assert_trainable_sharded(model)  # raises on failure


def test_all_params_frozen_is_empty(pg):
    model = _TwoLinear()
    for p in model.parameters():
        p.requires_grad_(False)
    assert unmanaged_trainable_params(model) == []
    assert_trainable_sharded(model)  # raises on failure


def test_frozen_child_never_reported(pg):
    fully_shard = _fully_shard()
    model = _TwoLinear()
    mesh = _mesh()
    fully_shard(model.a, mesh=mesh)
    names = unmanaged_trainable_params(model)
    assert all(not n.startswith("frozen.") for n in names)
