"""`ezpz status` fanout must return at its deadline, not after the slowest host.

The previous version timed out ``as_completed`` but then left the
``ThreadPoolExecutor`` context, which joins every worker -- so one slow host
still held the whole command (review of PR #309).
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
import threading
import time

import pytest

from ezpz.cli.status_cancel_cmd import _gather_with_deadline


def test_returns_at_deadline_and_names_stragglers():
    release = threading.Event()

    def fetch(h):
        if h == "slow":
            release.wait(10)
        return (h, [h], None)

    t0 = time.monotonic()
    results, stragglers = _gather_with_deadline(fetch, ["a", "slow", "b"], 0.3)
    elapsed = time.monotonic() - t0
    release.set()
    assert elapsed < 2.0
    assert results == [("a", ["a"], None), ("b", ["b"], None)]
    assert stragglers == ["slow"]


def test_all_fast_preserves_input_order():
    def fetch(h):
        time.sleep(0.05 if h == "a" else 0)
        return h

    results, stragglers = _gather_with_deadline(fetch, ["a", "b", "c"], 5)
    assert results == ["a", "b", "c"]
    assert stragglers == []


def test_exceptions_propagate():
    def fetch(h):
        raise ValueError(h)

    with pytest.raises(ValueError, match="x"):
        _gather_with_deadline(fetch, ["x"], 5)


def test_straggler_does_not_block_interpreter_exit(tmp_path):
    """A ThreadPoolExecutor worker would be joined at exit; ours must not."""
    script = tmp_path / "probe.py"
    script.write_text(
        textwrap.dedent(
            """
            import time
            from ezpz.cli.status_cancel_cmd import _gather_with_deadline
            res, late = _gather_with_deadline(lambda h: time.sleep(30), ["slow"], 0.2)
            assert late == ["slow"], late
            """
        )
    )
    t0 = time.monotonic()
    proc = subprocess.run(
        [sys.executable, str(script)], capture_output=True, text=True, timeout=25
    )
    assert proc.returncode == 0, proc.stderr
    assert time.monotonic() - t0 < 15
