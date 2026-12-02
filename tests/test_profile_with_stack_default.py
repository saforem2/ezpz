"""Pin ``with_stack`` off by default on every profiler entry point (#275).

On XPU (Aurora), ``with_stack=True`` on deep FSDP2 + TP stacks makes
``key_averages()`` raise ``RecursionError`` in torch's
``profiler_util.py``; raising the recursion limit only converts the crash
into a hang. The CLI already defaulted to off, but the library entry
points (``get_torch_profiler``, ``get_context_manager(profiler_type=
"torch")``) defaulted to on. Every path now defaults to off on every
device, and an explicit ``with_stack=True`` / ``--with-stack`` still wins.

No accelerator is needed: device detection is monkeypatched and
``torch.profiler.profile`` is replaced with a recorder.
"""

from __future__ import annotations

import argparse
from types import SimpleNamespace

import pytest

import ezpz
import ezpz.profile as profile
from ezpz.cli.flags import add_profiling_args

DEVICES = ["xpu", "cuda", "cpu"]


@pytest.fixture(params=DEVICES)
def device(request, monkeypatch):
    """Make ``ezpz.get_torch_device_type()`` report each device in turn."""
    monkeypatch.setattr(
        ezpz, "get_torch_device_type", lambda *a, **k: request.param
    )
    return request.param


@pytest.fixture
def recorded(monkeypatch, tmp_path):
    """Record the kwargs that reach ``torch.profiler.profile``."""
    calls: list[dict] = []

    def fake_profile(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace()

    monkeypatch.setattr(profile, "profile", fake_profile)
    monkeypatch.setattr(ezpz, "get_rank", lambda *a, **k: 0)
    monkeypatch.delenv("PYINSTRUMENT_PROFILER", raising=False)
    return calls


def _parse(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    add_profiling_args(parser)
    return parser.parse_args(argv)


class TestGetTorchProfiler:
    def test_default_off(self, device, recorded):
        profile.get_torch_profiler(rank=0)
        assert recorded[0]["with_stack"] is False

    @pytest.mark.parametrize("explicit", [True, False])
    def test_explicit_wins(self, device, recorded, explicit):
        profile.get_torch_profiler(rank=0, with_stack=explicit)
        assert recorded[0]["with_stack"] is explicit


class TestGetContextManagerTorch:
    def test_default_off(self, device, recorded, tmp_path):
        profile.get_context_manager(
            rank=0, profiler_type="torch", outdir=tmp_path
        )
        assert recorded[0]["with_stack"] is False

    @pytest.mark.parametrize("explicit", [True, False])
    def test_explicit_wins(self, device, recorded, tmp_path, explicit):
        profile.get_context_manager(
            rank=0, profiler_type="torch", outdir=tmp_path, with_stack=explicit
        )
        assert recorded[0]["with_stack"] is explicit


class TestGetProfilingContext:
    def test_default_off(self, device, recorded, tmp_path):
        profile.get_profiling_context(
            "torch",
            wait=1,
            warmup=1,
            active=1,
            repeat=1,
            rank_zero_only=False,
            outdir=tmp_path,
        )
        assert recorded[0]["with_stack"] is False


class TestCliToProfiler:
    """Parsed CLI args -> kwargs reaching ``torch.profiler.profile``."""

    @pytest.mark.parametrize(
        ("argv", "expected"),
        [([], False), (["--with-stack"], True), (["--no-with-stack"], False)],
    )
    def test_flag(self, device, recorded, tmp_path, argv, expected):
        profile.profiling_context_from_args(
            _parse(["--profile", *argv]), outdir=tmp_path
        )
        assert recorded[0]["with_stack"] is expected
