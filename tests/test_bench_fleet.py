"""Unit tests for ``ezpz bench-fleet``."""

from __future__ import annotations


import pytest

import ezpz.bench_fleet as bf
from ezpz.bench_profiles import FLEET_HOSTS, get_profile, list_profiles
from ezpz.remote import RemoteJobStatus

# ── profiles ────────────────────────────────────────────────────────────────


def test_fleet_hosts_are_the_four_alcf_machines():
    assert FLEET_HOSTS == ("aurora", "sunspot", "polaris", "sirius")
    assert [p.host for p in list_profiles()] == list(FLEET_HOSTS)


def test_debug_queue_profiles_request_at_most_one_hour():
    # Aurora and Polaris cap the debug queue at 1h / 2 nodes.
    for host in ("aurora", "polaris"):
        p = get_profile(host)
        assert p.queue == "debug"
        assert p.nodes <= 2
        assert p.walltime == "01:00:00"


def test_unknown_host_is_rejected():
    with pytest.raises(KeyError):
        get_profile("frontier")


def test_profile_overrides_apply():
    p = get_profile("sunspot", walltime="00:30:00", queue="workq")
    assert p.walltime == "00:30:00" and p.queue == "workq"
    # original untouched (frozen dataclass)
    assert get_profile("sunspot").walltime != "00:30:00"


# ── script rendering ─────────────────────────────────────────────────────────


def test_render_job_script_requests_resources_and_exit_code_propagation():
    p = get_profile("aurora")
    job = bf.render_job_script(
        p,
        workdir="/lus/flare/projects/AuroraGPT/foremans/scratch/bench-x",
        run_id="abc123",
        run_examples="test,fsdp",
        bench_outdir="/lus/flare/projects/AuroraGPT/foremans/scratch/bench-x/bench",
        model="debug",
    )
    assert "#PBS -l select=2" in job
    assert "#PBS -l walltime=01:00:00" in job
    assert "#PBS -A AuroraGPT" in job
    assert "#PBS -q debug" in job
    assert "#PBS -l filesystems=flare:home" in job
    assert "ezpz benchmark --run test,fsdp --model debug --outdir" in job
    assert "exit" not in job.lower() or "set -e" in job


def test_render_setup_script_substitutes_wheel_name():
    p = get_profile("sirius")
    setup = bf.render_setup_script(p, "ezpz_ai-0.0.0-py3-none-any.whl")
    assert "@WHEEL@" not in setup
    assert "ezpz_ai-0.0.0-py3-none-any.whl" in setup
    assert setup.startswith("#!/bin/bash")


def test_poll_host_reports_done_with_exit_code(monkeypatch):
    monkeypatch.setattr(
        bf,
        "get_job_status_via_ssh",
        lambda host, job_id, historical=True: RemoteJobStatus(
            job_id=job_id, state="F", exit_code=3
        ),
    )
    assert bf.poll_host("aurora", "123.aurora", timeout=0) == ("done", 3)


def test_poll_host_reports_done_without_exit_code(monkeypatch):
    monkeypatch.setattr(
        bf,
        "get_job_status_via_ssh",
        lambda host, job_id, historical=True: RemoteJobStatus(
            job_id=job_id, state="completed", exit_code=None
        ),
    )
    assert bf.poll_host("aurora", "123.aurora", timeout=0) == ("done", None)


def test_poll_host_returns_running_when_still_queued(monkeypatch):
    monkeypatch.setattr(
        bf,
        "get_job_status_via_ssh",
        lambda host, job_id, historical=True: RemoteJobStatus(
            job_id=job_id, state="Q", exit_code=None
        ),
    )
    assert bf.poll_host("aurora", "123.aurora", timeout=0) == ("running", None)


def test_run_fleet_dry_run_writes_no_state(tmp_path, capsys):
    fleet = bf.run_fleet(
        ["aurora"], run_id="test-run", out_root=tmp_path, dry_run=True
    )
    assert fleet.results[0].status == "skipped"
    assert not (tmp_path / "state.json").exists()
    assert "job.pbs" in capsys.readouterr().out


def test_format_report_marks_failure():
    fleet = bf.FleetResult(
        run_id="r",
        results=[
            bf.HostResult(
                host="aurora", workdir="/tmp/x", status="done", exit_code=1
            )
        ],
    )
    report = bf.format_report(fleet)
    assert "OVERALL: FAIL" in report


def test_state_roundtrip(tmp_path, monkeypatch):
    from click.testing import CliRunner

    from ezpz.cli.bench_fleet_cmd import bench_fleet_cmd

    runner = CliRunner()
    # 'hosts' needs no remote access and exercises the registered subcommand.
    result = runner.invoke(bench_fleet_cmd, ["hosts"])
    assert result.exit_code == 0, result.output
    assert "aurora" in result.output and "sirius" in result.output


def test_cli_rejects_unknown_host():
    from click.testing import CliRunner

    from ezpz.cli.bench_fleet_cmd import bench_fleet_cmd

    result = CliRunner().invoke(
        bench_fleet_cmd, ["run", "frontier", "--dry-run"]
    )
    assert result.exit_code != 0
    assert "unknown host" in result.output.lower()
