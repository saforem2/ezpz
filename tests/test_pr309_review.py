"""Regressions from the second review round on PR #309."""

from __future__ import annotations

import os
import signal

import pytest

import ezpz.copper as copper
import ezpz.distributed as dist
from ezpz import launch as launch_mod


# ── SLURM nodelist padding (regressed by the helper dedupe) ──────────────


@pytest.mark.parametrize(
    "spec, expect",
    [
        ("gpu[1-12]", [f"gpu{i}" for i in range(1, 13)]),
        ("node[9-11]", ["node9", "node10", "node11"]),
        ("node[09-11]", ["node09", "node10", "node11"]),
        ("nid[001-003]", ["nid001", "nid002", "nid003"]),
    ],
)
def test_slurm_range_pads_to_lower_endpoint(spec, expect):
    assert dist._expand_slurm_nodelist(spec) == expect


def test_malformed_slurm_range_is_skipped_not_raised():
    assert dist._expand_slurm_nodelist("n[a-c,5]") == ["n5"]


def test_doctor_survives_malformed_nodelist(monkeypatch):
    from ezpz import doctor

    monkeypatch.setattr(doctor.shutil, "which", lambda name: None)
    assert doctor._get_slurm_hosts({"SLURM_NODELIST": "n[x-y],m1"}) == ["m1"]


# ── Copper script pairing / mount root ────────────────────────────────────


def _exe(path):
    path.write_text("#!/bin/sh\n")
    path.chmod(0o755)
    return path


def test_stop_script_comes_from_the_launchers_directory(monkeypatch, tmp_path):
    a = tmp_path / "a"
    b = tmp_path / "b"
    a.mkdir()
    b.mkdir()
    # PATH order would otherwise pick b/stop_copper.sh for a/launch_copper_aurora.sh.
    _exe(a / "launch_copper_aurora.sh")
    _exe(a / "stop_copper_aurora.sh")
    _exe(b / "stop_copper.sh")
    monkeypatch.setenv("PATH", f"{b}{os.pathsep}{a}")
    launch, stop = copper._resolve_scripts("copper")
    assert launch == str(a / "launch_copper_aurora.sh")
    assert stop == str(a / "stop_copper_aurora.sh")


def test_root_mount_is_rejected(monkeypatch, tmp_path):
    monkeypatch.setattr(
        copper, "_resolve_scripts", lambda m: ("/x/launch_copper.sh", "/x/stop_copper.sh")
    )
    src = tmp_path / "pkg"
    src.mkdir()
    with pytest.raises(copper.CopperError, match="root"):
        copper.prepare_copper_config(
            paths=[str(src)],
            mount="/",
            environ={"PBS_JOBID": "1.pbs", "USER": "u", "PBS_O_WORKDIR": str(tmp_path)},
        )


# ── doctor sees `module` as a shell function ──────────────────────────────


def test_doctor_detects_lmod_function_via_env(monkeypatch):
    from ezpz import doctor

    monkeypatch.setattr(doctor.shutil, "which", lambda name: None)
    monkeypatch.setenv("LMOD_CMD", "/usr/share/lmod/lmod/libexec/lmod")
    result = doctor.check_copper()
    assert "`module` is available" in result.message


# ── submit(script=..., launch_args=...) ───────────────────────────────────


def test_submit_rejects_launch_args_for_existing_script(tmp_path, capsys):
    from ezpz.submit import submit

    job = tmp_path / "job.pbs"
    job.write_text("#!/bin/bash\necho hi\n")
    assert submit(script=job, scheduler="PBS", launch_args="--copper", dry_run=True) is None
    assert "launch_args apply only to generated commands" in capsys.readouterr().err


# ── SIGTERM around Copper start/build/stop ────────────────────────────────


@pytest.fixture
def copper_launch(monkeypatch, tmp_path):
    hostfile = tmp_path / "hostfile"
    hostfile.write_text("node0\n")
    events: list[str] = []
    cfg = copper.CopperConfig(mount="/tmp/m", log_dir=str(tmp_path / "l"), paths=("/a",))
    monkeypatch.setattr(launch_mod, "get_active_jobid", lambda: "1.pbs")
    monkeypatch.setattr(launch_mod, "get_nodelist_of_active_job", lambda: ["node0"])
    monkeypatch.setattr(launch_mod, "get_hostfile_of_active_job", lambda: hostfile)
    monkeypatch.setattr(copper, "prepare_copper_config", lambda **kw: cfg)
    monkeypatch.setattr(copper, "describe_config", lambda c: [])
    monkeypatch.setattr(copper, "start_copper", lambda c: events.append("start") or 0.0)
    monkeypatch.setattr(launch_mod, "_log_json_log_file", lambda _l: None, raising=False)
    return events, monkeypatch


def _deliver_sigterm():
    handler = signal.getsignal(signal.SIGTERM)
    assert callable(handler), f"no SIGTERM handler installed: {handler!r}"
    handler(signal.SIGTERM, None)


def test_sigterm_during_build_executable_still_stops_copper(copper_launch):
    events, mp = copper_launch
    mp.setattr(copper, "stop_copper", lambda c: events.append("stop"))

    def build(**kw):
        _deliver_sigterm()

    mp.setattr(launch_mod, "build_executable", build)
    with pytest.raises(SystemExit):
        launch_mod.launch(cmd_to_launch="python3 x.py", copper=True)
    assert events == ["start", "stop"]
    assert signal.getsignal(signal.SIGTERM) is signal.SIG_DFL


def test_sigterm_ignored_while_stopping_and_handler_kept_until_stopped(copper_launch):
    events, mp = copper_launch
    mp.setattr(launch_mod, "build_executable", lambda **kw: ["python3", "x.py"])
    mp.setattr(launch_mod, "_run_with_retries", lambda cmd, **kw: 0)
    seen = {}

    def stop(c):
        # During the stop a new SIGTERM must be ignored, not abort it.
        seen["during_stop"] = signal.getsignal(signal.SIGTERM)
        events.append("stop")

    mp.setattr(copper, "stop_copper", stop)
    assert launch_mod.launch(cmd_to_launch="python3 x.py", copper=True) == 0
    assert seen["during_stop"] is signal.SIG_IGN
    assert events == ["start", "stop"]
    assert signal.getsignal(signal.SIGTERM) is signal.SIG_DFL
