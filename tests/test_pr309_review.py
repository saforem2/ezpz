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


# ── review round 3 ────────────────────────────────────────────────────────


def test_explicit_copper_module_beats_scripts_on_path(monkeypatch, tmp_path):
    a = tmp_path / "onpath"
    a.mkdir()
    _exe(a / "launch_copper.sh")
    _exe(a / "stop_copper.sh")
    monkeypatch.setenv("PATH", str(a))
    via_module = ("/mod/launch_copper.sh", "/mod/stop_copper.sh")
    monkeypatch.setattr(
        copper,
        "_find_via_module",
        lambda module, names: via_module[0] if "launch_copper.sh" in names else via_module[1],
    )
    monkeypatch.setattr(copper, "_paired_stop", lambda launch: None)
    assert copper._resolve_scripts("copper/2.0") == via_module
    # The default module keeps the cheap PATH lookup first.
    assert copper._resolve_scripts(copper.DEFAULT_MODULE)[0] == str(a / "launch_copper.sh")


def test_watchdog_kills_child_when_interrupted(monkeypatch):
    import subprocess
    import sys
    import time

    started = {}
    real_popen = subprocess.Popen

    def popen(*a, **kw):
        p = real_popen(*a, **kw)
        started["p"] = p
        return p

    monkeypatch.setattr(launch_mod.subprocess, "Popen", popen)
    calls = {"n": 0}
    real_sleep = time.sleep

    def sleep(s):
        calls["n"] += 1
        if calls["n"] >= 2:
            raise SystemExit(143)  # what the Copper SIGTERM handler raises
        real_sleep(min(s, 0.2))

    monkeypatch.setattr(launch_mod.time, "sleep", sleep)
    with pytest.raises(SystemExit):
        launch_mod._run_with_watchdog(
            [sys.executable, "-c", "import time; time.sleep(60)"], idle_timeout_s=600
        )
    assert started["p"].poll() is not None, "child left running"


def test_status_json_reports_straggler_on_stderr(monkeypatch):
    from click.testing import CliRunner

    import ezpz.cli.status_cancel_cmd as sc
    from ezpz.cli import main

    from types import SimpleNamespace

    job = SimpleNamespace(
        job_id="1.pbs", state="running", queue="debug", owner="u",
        exit_code=None, raw={"_fanout_host": "polaris"},
    )

    def gather(fn, hosts, deadline):
        hosts = list(hosts)
        # One host answers, another misses the deadline.
        return [("polaris", [job], None)], [h for h in hosts if h != "polaris"][:1]

    monkeypatch.setattr(sc, "_gather_with_deadline", gather)
    monkeypatch.setattr("ezpz.remote.resolve_remote_owner", lambda h: "u")
    res = CliRunner().invoke(main, ["status", "--json"])
    assert res.exit_code == 0, res.output
    assert '"id": "1.pbs"' in res.stdout
    assert "timed out after 90s" in res.stderr, res.stderr
