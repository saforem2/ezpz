"""Copper lifecycle regressions: module passthrough, start timeout, SIGTERM.

Covers fixes found in review of PR #309:

- ``--copper-module`` was validated then dropped, so start/stop always ran
  ``module load copper``.
- ``start_copper`` had no timeout, so a hung launcher blocked forever.
- A launcher that failed part-way left daemons running (stop was skipped).
- SIGTERM (qdel / walltime) bypassed the ``except BaseException`` cleanup.
"""

from __future__ import annotations

import os
import signal
import subprocess
from pathlib import Path

import pytest

import ezpz.copper as copper
from ezpz import launch as launch_mod


class _Ok:
    returncode = 0
    stdout = ""
    stderr = ""


def _cfg(tmp_path: Path, **kw) -> copper.CopperConfig:
    return copper.CopperConfig(
        mount="/tmp/mnt", log_dir=str(tmp_path / "logs"), paths=("/a",), **kw
    )


# ── module passthrough ───────────────────────────────────────────────────


def test_prepare_keeps_custom_module_for_start_and_stop(monkeypatch, tmp_path):
    monkeypatch.setattr(
        copper,
        "_resolve_scripts",
        lambda module: ("/x/launch_copper.sh", "/x/stop_copper.sh"),
    )
    src = tmp_path / "pkg"
    src.mkdir()
    cfg = copper.prepare_copper_config(
        paths=[str(src)],
        environ={"PBS_JOBID": "1.pbs", "USER": "u", "PBS_O_WORKDIR": str(tmp_path)},
        module="copper/1.2",
    )
    assert cfg.module == "copper/1.2"

    calls: list[list[str]] = []
    monkeypatch.setattr(
        copper.subprocess, "run", lambda cmd, **kw: (calls.append(cmd), _Ok())[1]
    )
    copper.start_copper(cfg)
    copper.stop_copper(cfg)
    assert len(calls) == 2
    for argv in calls:
        assert "module load copper/1.2" in argv[-1], argv
        assert "module load copper " not in argv[-1], argv


# ── start timeout ────────────────────────────────────────────────────────


def test_start_copper_times_out_with_actionable_error(monkeypatch, tmp_path):
    seen = {}

    def fake_run(cmd, **kw):
        seen.update(kw)
        raise subprocess.TimeoutExpired(cmd, kw["timeout"])

    monkeypatch.setenv("EZPZ_COPPER_START_TIMEOUT", "7")
    monkeypatch.setattr(copper.subprocess, "run", fake_run)
    with pytest.raises(copper.CopperError, match="EZPZ_COPPER_START_TIMEOUT"):
        copper.start_copper(_cfg(tmp_path))
    assert seen["timeout"] == 7.0


@pytest.mark.parametrize("raw", ["", "abc", "0", "-5"])
def test_start_timeout_falls_back_to_default(monkeypatch, raw):
    monkeypatch.setenv("EZPZ_COPPER_START_TIMEOUT", raw)
    assert copper._start_timeout() == copper.DEFAULT_START_TIMEOUT_S


# ── SIGTERM handler ──────────────────────────────────────────────────────


def test_sigterm_becomes_system_exit_then_restores():
    before = signal.getsignal(signal.SIGTERM)
    if before is not signal.SIG_DFL:
        pytest.skip("test runner already owns SIGTERM")
    restore = launch_mod._sigterm_as_system_exit()
    assert restore is not None
    try:
        with pytest.raises(SystemExit) as exc:
            os.kill(os.getpid(), signal.SIGTERM)
            signal.pause() if hasattr(signal, "pause") else None
        assert exc.value.code == 128 + signal.SIGTERM
    finally:
        restore()
    assert signal.getsignal(signal.SIGTERM) is signal.SIG_DFL


def test_sigterm_handler_leaves_custom_handlers_alone():
    def mine(signum, frame):  # pragma: no cover - never delivered
        pass

    prev = signal.signal(signal.SIGTERM, mine)
    try:
        assert launch_mod._sigterm_as_system_exit() is None
        assert signal.getsignal(signal.SIGTERM) is mine
    finally:
        signal.signal(signal.SIGTERM, prev)


# ── launch() lifecycle ───────────────────────────────────────────────────


@pytest.fixture
def copper_launch(monkeypatch, tmp_path):
    """Drive launch(copper=True) with the scheduler and Copper scripts faked."""
    hostfile = tmp_path / "hostfile"
    hostfile.write_text("node0\n")
    events: list[str] = []
    cfg = _cfg(tmp_path)

    monkeypatch.setattr(launch_mod, "get_active_jobid", lambda: "1.pbs")
    monkeypatch.setattr(launch_mod, "get_nodelist_of_active_job", lambda: ["node0"])
    monkeypatch.setattr(launch_mod, "get_hostfile_of_active_job", lambda: hostfile)
    monkeypatch.setattr(
        launch_mod, "build_executable", lambda **kw: ["mpiexec", "python3", "x.py"]
    )
    monkeypatch.setattr(copper, "prepare_copper_config", lambda **kw: cfg)
    monkeypatch.setattr(copper, "describe_config", lambda c: [])
    monkeypatch.setattr(copper, "start_copper", lambda c: events.append("start") or 0.0)
    monkeypatch.setattr(copper, "stop_copper", lambda c: events.append("stop"))
    monkeypatch.setattr(launch_mod, "_log_json_log_file", lambda _l: None, raising=False)

    def run(runner):
        monkeypatch.setattr(launch_mod, "_run_with_retries", runner)
        return launch_mod.launch(cmd_to_launch="python3 x.py", copper=True)

    return run, events, monkeypatch


def test_launch_success_stops_copper_once(copper_launch):
    run, events, _ = copper_launch
    assert run(lambda cmd, **kw: 0) == 0
    assert events == ["start", "stop"]
    assert signal.getsignal(signal.SIGTERM) is signal.SIG_DFL


def test_launch_stops_copper_when_start_fails(copper_launch):
    run, events, mp = copper_launch

    def failing_start(c):
        events.append("start")
        raise copper.CopperError("launcher died on node 3")

    mp.setattr(copper, "start_copper", failing_start)
    with pytest.raises(copper.CopperError):
        run(lambda cmd, **kw: 0)
    assert events == ["start", "stop"]
    assert signal.getsignal(signal.SIGTERM) is signal.SIG_DFL


def test_launch_stops_copper_on_real_sigterm(copper_launch):
    run, events, _ = copper_launch

    def killed(cmd, **kw):
        # Invoke the installed handler rather than os.kill: on a regression
        # (SIG_DFL still in place) a real SIGTERM would kill the test runner.
        handler = signal.getsignal(signal.SIGTERM)
        assert callable(handler), f"no SIGTERM handler during run: {handler!r}"
        handler(signal.SIGTERM, None)
        raise AssertionError("SIGTERM handler did not raise")

    with pytest.raises(SystemExit) as exc:
        run(killed)
    assert exc.value.code == 128 + signal.SIGTERM
    assert events == ["start", "stop"]
    assert signal.getsignal(signal.SIGTERM) is signal.SIG_DFL
