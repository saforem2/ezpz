"""Unit tests for ``ezpz bench-fleet``."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

import ezpz.bench_fleet as bf
from ezpz.cli.bench_fleet_cmd import _normalize_examples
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


def test_all_fleet_profiles_default_to_two_nodes():
    # The benchmark compares hosts, so keep the topology symmetric: a
    # 2-node Sunspot run must not silently get a 1-node Sirius sibling.
    for host in FLEET_HOSTS:
        assert get_profile(host).nodes == 2


def test_polaris_setup_enables_aws_ofi_nccl_strictly():
    # Benchmarks must not silently measure sockets when OFI is unavailable.
    setup = bf.render_setup_script(
        get_profile("polaris"), "ezpz_ai-0.0.0-py3-none-any.whl"
    )
    assert "pathlib.Path(ezpz.__file__)" in setup
    assert 'source "${_ezpz_utils}"' in setup
    assert "ezpz_setup_polaris_nccl --strict" in setup
    assert "installed ezpz wheel has no utils.sh" in setup
    assert "has no ezpz_setup_polaris_nccl" in setup
    assert "AWS OFI" in get_profile("polaris").notes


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
    assert "set -eo pipefail" in job
    # shared/short TMPDIR guard required for torch multiprocessing AF_UNIX paths
    assert 'export TMPDIR="$PWD"' in job
    assert "EZPZ_TMPDIR" in job

    assert "--run test,fsdp" in job


def test_normalize_examples_accepts_commas_and_spaces():
    assert _normalize_examples("test, fsdp") == "test,fsdp"
    assert _normalize_examples("test  fsdp,,") == "test,fsdp"
    assert _normalize_examples(" , ") is None
    assert _normalize_examples(None) is None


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


def test_collect_host_clears_stale_artifacts(tmp_path, monkeypatch):
    dest = tmp_path / "aurora"
    dest.mkdir()
    stale = dest / "fsdp.log"
    stale.write_text("old")
    (dest / "env.json").write_text("{}")

    class _Result:
        returncode = 1
        stdout = ""
        stderr = ""

    monkeypatch.setattr(bf.subprocess, "run", lambda *a, **k: _Result())
    monkeypatch.setattr(bf, "_remote_cat", lambda host, path: "boom")

    res = bf.HostResult(
        host="aurora", workdir="/scratch/bench-x", status="submitted"
    )
    out = bf.collect_host(res, out_root=tmp_path)
    assert not stale.exists()
    assert not (dest / "env.json").exists()
    assert out.status == "failed"


def test_collect_host_flags_missing_timings(tmp_path, monkeypatch):
    """A job that produced no bench/timings.csv must not be reported as done."""

    class _Result:
        def __init__(self):
            self.returncode = 0
            self.stdout = ""
            self.stderr = ""

    monkeypatch.setattr(bf.subprocess, "run", lambda *a, **k: _Result())
    monkeypatch.setattr(bf, "_remote_cat", lambda host, path: "setup exploded")

    res = bf.HostResult(
        host="aurora", workdir="/scratch/bench-x", status="submitted"
    )
    out = bf.collect_host(res, out_root=tmp_path)
    assert out.status == "failed"
    assert "timings.csv" in (out.error or "")
    assert "setup exploded" in (out.error or "")


def test_collect_fleet_accepts_full_run_workdir(tmp_path, monkeypatch):
    """state.json stores the full remote workdir; collect must not re-append it."""
    seen = {}

    def fake_poll(host, job_id, *, timeout=0, interval=30.0):
        return ("done", 0)

    def fake_collect(res, *, out_root):
        seen[res.host] = res.workdir
        res.status = "done"
        res.exit_code = 0
        return res

    monkeypatch.setattr(bf, "poll_host", fake_poll)
    monkeypatch.setattr(bf, "collect_host", fake_collect)

    bf.collect_fleet(
        ["aurora"],
        run_id="bench-x",
        workdir_root={"aurora": "/scratch/bench-bench-x"},
        out_root=tmp_path,
        job_ids={"aurora": "1.aurora"},
    )
    assert seen["aurora"] == "/scratch/bench-bench-x"


def test_collect_fleet_appends_run_suffix_to_parent(tmp_path, monkeypatch):
    seen = {}

    def fake_poll(host, job_id, *, timeout=0, interval=30.0):
        return ("done", 0)

    def fake_collect(res, *, out_root):
        seen[res.host] = res.workdir
        res.status = "done"
        return res

    monkeypatch.setattr(bf, "poll_host", fake_poll)
    monkeypatch.setattr(bf, "collect_host", fake_collect)

    bf.collect_fleet(
        ["aurora"],
        run_id="bench-x",
        workdir_root={"aurora": "/scratch"},
        out_root=tmp_path,
        job_ids={"aurora": "1.aurora"},
    )
    assert seen["aurora"] == "/scratch/bench-bench-x"


def test_run_fleet_persists_state_after_each_submission(tmp_path, monkeypatch):
    """A later-host failure or interrupted wait must not lose job ids."""
    monkeypatch.setattr(bf, "build_wheel", lambda dest: tmp_path / "w.whl")
    monkeypatch.setattr(
        bf,
        "submit_host",
        lambda profile, **kwargs: bf.HostResult(
            host=profile.host,
            workdir=kwargs["workdir"],
            job_id=f"{profile.host}.1",
            status="submitted",
        ),
    )

    seen: list[list[tuple[str, str]]] = []

    def on_submit(fleet):
        seen.append([(r.host, r.job_id) for r in fleet.results])

    bf.run_fleet(
        ["aurora", "sunspot"],
        run_id="bench-t",
        out_root=tmp_path,
        wait=False,
        on_submit=on_submit,
    )
    # Callback fires once per host, growing each time (so state.json written
    # by the CLI callback always carries every submitted id so far).
    assert [len(s) for s in seen] == [1, 2]
    assert seen[-1] == [("aurora", "aurora.1"), ("sunspot", "sunspot.1")]


def test_submit_exits_nonzero_on_unreachable_host(monkeypatch):
    from click.testing import CliRunner

    from ezpz.cli.bench_fleet_cmd import bench_fleet_cmd

    fleet = bf.FleetResult(
        run_id="bench-t",
        results=[
            bf.HostResult(
                host="sirius", workdir="/w", status="unreachable", error="nope"
            )
        ],
    )
    import importlib

    cmd = importlib.import_module("ezpz.cli.bench_fleet_cmd")
    monkeypatch.setattr(cmd.bf, "run_fleet", lambda *a, **k: fleet)
    result = CliRunner().invoke(
        bench_fleet_cmd, ["submit", "--run-id", "bench-t"]
    )
    assert result.exit_code == 1


def test_submit_succeeds_when_all_hosts_submitted(monkeypatch):
    from click.testing import CliRunner

    from ezpz.cli.bench_fleet_cmd import bench_fleet_cmd

    fleet = bf.FleetResult(
        run_id="bench-t",
        results=[
            bf.HostResult(
                host="aurora", workdir="/w", job_id="1.a", status="submitted"
            )
        ],
    )
    import importlib

    cmd = importlib.import_module("ezpz.cli.bench_fleet_cmd")
    monkeypatch.setattr(cmd.bf, "run_fleet", lambda *a, **k: fleet)
    result = CliRunner().invoke(
        bench_fleet_cmd, ["submit", "--run-id", "bench-t"]
    )
    assert result.exit_code == 0


def test_run_no_wait_exits_zero_when_submitted(monkeypatch, tmp_path):
    """`run --no-wait` must match `submit`: accepted jobs are not failures."""
    from click.testing import CliRunner

    import importlib

    cmd = importlib.import_module("ezpz.cli.bench_fleet_cmd")
    fleet = bf.FleetResult(
        run_id="bench-t",
        results=[
            bf.HostResult(
                host="aurora", workdir="/w", job_id="1.a", status="submitted"
            )
        ],
    )
    monkeypatch.setattr(cmd.bf, "run_fleet", lambda *a, **k: fleet)
    result = CliRunner().invoke(
        cmd.bench_fleet_cmd,
        [
            "run",
            "--no-wait",
            "--run-id",
            "bench-t",
            "--out-root",
            str(tmp_path),
        ],
    )
    assert result.exit_code == 0


class _OK:
    returncode = 0
    stdout = ""
    stderr = ""


def test_qsub_retries_only_queue_limit_errors(monkeypatch, tmp_path):
    """A queue-limit rejection is retried; a real qsub error is not."""
    calls = {"n": 0}

    def fake_ssh(host, cmd, *, timeout=120, stdin=None):
        class _R:
            stdout = ""
            stderr = ""
            returncode = 0

        if "qsub job.pbs" in cmd:
            calls["n"] += 1
            if calls["n"] == 1:
                _R.returncode = 1
                _R.stderr = "qsub: would exceed queue generic's per-user limit of jobs in 'Q' state"
            else:
                _R.stdout = "123.aurora"
        return _R()

    sleeps = []
    monkeypatch.setattr(bf, "_ssh", fake_ssh)
    monkeypatch.setattr(bf.subprocess, "run", lambda *a, **k: _OK())
    monkeypatch.setattr(bf.time, "sleep", sleeps.append)
    profile = get_profile("aurora")
    res = bf.submit_host(
        profile,
        wheel=tmp_path / "w.whl",
        workdir="/scratch/bench-t",
        run_id="bench-t",
        run_examples="test",
        qsub_retries=3,
        qsub_retry_interval=0.01,
    )
    assert res.status == "submitted"
    assert res.job_id == "123.aurora"
    assert res.error is None
    assert calls["n"] == 2
    assert sleeps


def test_qsub_does_not_retry_real_failures(monkeypatch, tmp_path):
    calls = {"n": 0}

    def fake_ssh(host, cmd, *, timeout=120, stdin=None):
        class _R:
            returncode = 0
            stdout = ""
            stderr = ""

        if "qsub job.pbs" in cmd:
            calls["n"] += 1
            _R.returncode = 1
            _R.stderr = "qsub: Illegal queue request"
        return _R()

    monkeypatch.setattr(bf, "_ssh", fake_ssh)
    monkeypatch.setattr(bf.subprocess, "run", lambda *a, **k: _OK())
    monkeypatch.setattr(bf.time, "sleep", lambda s: None)
    res = bf.submit_host(
        get_profile("aurora"),
        wheel=tmp_path / "w.whl",
        workdir="/scratch/bench-t",
        run_id="bench-t",
        run_examples="test",
        qsub_retries=5,
        qsub_retry_interval=0.01,
    )
    assert res.status == "failed"
    assert "Illegal queue" in (res.error or "")
    assert calls["n"] == 1


def test_state_preserves_submission_errors_for_collect(tmp_path, monkeypatch):
    """collect must not relabel a host that failed before qsub as pending."""
    from click.testing import CliRunner

    import importlib

    cmd = importlib.import_module("ezpz.cli.bench_fleet_cmd")
    fleet = bf.FleetResult(
        run_id="bench-t",
        results=[
            bf.HostResult(
                host="polaris",
                workdir="/scratch/bench-t",
                status="failed",
                error="qsub: would exceed queue generic's per-user limit",
            )
        ],
    )
    cmd._write_state(tmp_path, "bench-t", fleet)

    monkeypatch.setattr(
        cmd.bf,
        "collect_fleet",
        lambda *a, **k: bf.FleetResult(
            run_id="bench-t",
            results=[
                bf.HostResult(host="polaris", workdir="/scratch/bench-t")
            ],
        ),
    )
    result = CliRunner().invoke(
        cmd.bench_fleet_cmd,
        ["collect", "--out-root", str(tmp_path)],
    )
    assert result.exit_code == 1
    assert "pending" not in result.output
    saved = __import__("json").loads((tmp_path / "state.json").read_text())
    assert saved["hosts"]["polaris"]["status"] == "failed"
    assert "per-user limit" in saved["hosts"]["polaris"]["error"]


def test_state_writer_records_error_field(tmp_path):
    import importlib

    cmd = importlib.import_module("ezpz.cli.bench_fleet_cmd")
    fleet = bf.FleetResult(
        run_id="bench-t",
        results=[
            bf.HostResult(
                host="polaris", workdir="/w", status="failed", error="boom"
            )
        ],
    )
    cmd._write_state(tmp_path, "bench-t", fleet)
    saved = __import__("json").loads((tmp_path / "state.json").read_text())
    assert saved["hosts"]["polaris"]["error"] == "boom"


def test_metrics_report_builds_table(tmp_path):
    host_dir = tmp_path / "aurora" / "metrics" / "test"
    host_dir.mkdir(parents=True)
    (host_dir / "metrics.jsonl").write_text(
        json.dumps(
            {
                "rank": 0,
                "metrics": {
                    "loss": 1.0,
                    "dtf": 0.01,
                    "dtb": 0.02,
                    "tflops": 1.5,
                    "mfu": 0.25,
                },
            }
        )
        + "\n"
    )
    (tmp_path / "aurora" / "timings.csv").write_text(
        "name,exit_code,wall_seconds\ntest,0,12\n"
    )
    md = bf.metrics_report(tmp_path, hosts=["aurora"])
    assert "| Host | Example |" in md
    assert "| aurora | test | 12 | 0.03 | 1.5 | 0.25 | — |" in md


def test_collect_metrics_jsonl_downloads_and_redownloads(
    tmp_path, monkeypatch
):
    host_dir = tmp_path / "aurora"
    host_dir.mkdir()
    (host_dir / "test.log").write_text(
        "Metrics JSONL: /remote/outputs/ezpz.examples.test/run/metrics.jsonl\n"
    )
    res = bf.HostResult(host="aurora", workdir="/scratch/bench-t")
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        dest = Path(cmd[-1])
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text('{"rank":0,"metrics":{"loss":1.0}}\n')

        class R:
            returncode = 0
            stdout = ""
            stderr = ""

        return R()

    monkeypatch.setattr(bf.subprocess, "run", fake_run)
    bf.collect_metrics_jsonl(res, out_root=tmp_path)
    p = tmp_path / "aurora" / "metrics" / "test" / "metrics.jsonl"
    assert p.is_file()
    first = len(calls)
    bf.collect_metrics_jsonl(res, out_root=tmp_path)
    assert len(calls) == first * 2  # re-fetch, not skipped


def _write_metrics(path, entries):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps({"rank": 0, "metrics": m}) for m in entries)
        + "\n"
    )


def test_metrics_report_skips_hosts_without_metrics_dir(tmp_path):
    # `dist` has no metrics dir; a host with metrics but no timings still
    # renders with an em dash for wall time.
    (tmp_path / "dist").mkdir()
    _write_metrics(
        tmp_path / "aurora" / "metrics" / "test" / "metrics.jsonl",
        [{"loss": 1.0, "dtf": 0.01, "dtb": 0.02, "tflops": 1.5, "mfu": 0.25}],
    )
    md = bf.metrics_report(tmp_path)
    assert "| aurora | test | — | 0.03 | 1.5 | 0.25 | — |" in md
    assert "dist" not in md


def test_metrics_report_falls_back_for_unknown_examples(tmp_path):
    """Custom examples still render using the minimal metric map."""
    _write_metrics(
        tmp_path / "aurora" / "metrics" / "custom" / "metrics.jsonl",
        [{"loss": 1.0, "dt": 0.1}],
    )
    md = bf.metrics_report(tmp_path)
    assert "| aurora | custom | — | 0.1 | — | — | — |" in md


def test_metrics_report_handles_missing_metrics_values(tmp_path):
    # Legacy keys must keep working via the alias fallback.
    _write_metrics(
        tmp_path / "polaris" / "metrics" / "hf" / "metrics.jsonl",
        [{"loss": 1.0, "dts": 0.02, "tokens_per_sec": 1200.0}],
    )
    md = bf.metrics_report(tmp_path)
    # No tflops/mfu recorded -> em dashes; throughput rendered.
    assert "| polaris | hf | — | 0.02 | — | — | 1200 |" in md


def test_metrics_report_reads_hf_train_prefixed_keys(tmp_path):
    _write_metrics(
        tmp_path / "polaris" / "metrics" / "hf" / "metrics.jsonl",
        [
            {
                "train/loss": 1.0,
                "train/dt": 0.02,
                "train/tokens_per_sec": 1200.0,
                "train/tflops": 6.7,
                "train/mfu": 2.25,
            }
        ],
    )
    md = bf.metrics_report(tmp_path)
    assert "| polaris | hf | — | 0.02 | 6.7 | 2.25 | 1200 |" in md


def test_collect_metrics_jsonl_dedups_paths_and_skips_missing_logs(
    tmp_path, monkeypatch
):
    host_dir = tmp_path / "aurora"
    host_dir.mkdir()
    remote = "/remote/outputs/ezpz.examples.test/run/metrics.jsonl"
    (host_dir / "test.log").write_text(
        f"Metrics JSONL: {remote}\nMetrics JSONL: {remote}\n"
    )
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        dest = Path(cmd[-1])
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text('{"rank":0,"metrics":{"loss":1.0}}\n')

        class R:
            returncode = 0
            stdout = ""
            stderr = ""

        return R()

    monkeypatch.setattr(bf.subprocess, "run", fake_run)
    bf.collect_metrics_jsonl(
        bf.HostResult(host="aurora", workdir="/scratch/bench-t"),
        out_root=tmp_path,
    )
    assert len(calls) == 1  # duplicate path fetched once


def test_collect_metrics_jsonl_noop_without_log_dir(tmp_path):
    out = bf.collect_metrics_jsonl(
        bf.HostResult(host="sirius", workdir="/scratch/bench-t"),
        out_root=tmp_path,
    )
    assert out == tmp_path / "sirius" / "metrics"
    assert not out.exists()


def test_run_prints_metrics_only_when_collected(tmp_path, monkeypatch):
    from click.testing import CliRunner
    import importlib

    cmd = importlib.import_module("ezpz.cli.bench_fleet_cmd")
    fleet = bf.FleetResult(
        run_id="bench-t",
        results=[
            bf.HostResult(
                host="aurora",
                workdir="/w",
                job_id="1.a",
                status="done",
                exit_code=0,
            )
        ],
    )
    seen = {}

    def fake_metrics(out_root, *, hosts=None):
        seen["hosts"] = hosts
        return "METRICS-TABLE\n"

    monkeypatch.setattr(cmd.bf, "run_fleet", lambda *a, **k: fleet)
    monkeypatch.setattr(cmd.bf, "metrics_report", fake_metrics)
    result = CliRunner().invoke(
        cmd.bench_fleet_cmd,
        ["run", "--run-id", "bench-t", "--out-root", str(tmp_path)],
    )
    assert result.exit_code == 0
    assert "METRICS-TABLE" not in result.output
    assert "hosts" not in seen

    (tmp_path / "aurora" / bf.METRICS_DIR).mkdir(parents=True)
    result = CliRunner().invoke(
        cmd.bench_fleet_cmd,
        ["run", "--run-id", "bench-t", "--out-root", str(tmp_path)],
    )
    assert result.exit_code == 0
    assert "METRICS-TABLE" in result.output
    assert seen["hosts"] == ["aurora"]


def test_metrics_report_reads_train_prefixed_tflops_and_mfu(tmp_path):
    _write_metrics(
        tmp_path / "polaris" / "metrics" / "fsdp_tp" / "metrics.jsonl",
        [
            {
                "train/loss": 1.0,
                "train/dt": 0.01,
                "train/tflops": 50.0,
                "train/mfu": 0.3,
                "train/tps": 75000.0,
                "train/tps_per_gpu": 18750.0,
            }
        ],
    )
    md = bf.metrics_report(tmp_path)
    # fsdp_tp logs both global and per-GPU rates; the table uses global.
    assert "| polaris | fsdp_tp | — | 0.01 | 50 | 0.30 | 7.5e+04 |" in md


def test_metrics_report_tolerates_malformed_jsonl(tmp_path):
    path = tmp_path / "sirius" / "metrics" / "test" / "metrics.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text(
        "not json\n"
        + json.dumps(
            {
                "rank": 0,
                "metrics": {
                    "loss": 1.0,
                    "dtf": 0.01,
                    "dtb": 0.02,
                    "tflops": 1.5,
                    "mfu": 0.25,
                },
            }
        )
        + "\n"
    )
    md = bf.metrics_report(tmp_path)
    assert "| sirius | test | — | 0.03 | 1.5 | 0.25 | — |" in md


def test_perf_value_formats_significant_digits():
    assert bf._perf_value([0.02147]) == "0.02147"
    assert bf._perf_value([1234.0]) == "1234"
    assert bf._perf_value([1.5, 2.5]) == "2"
    assert bf._perf_value([]) == "—"

def test_metrics_report_uses_steady_state_median_and_percent_mfu(tmp_path):
    """Warmup/outliers must not skew the table, and MFU is already percent."""
    metrics = [
        # 10 warmup records with huge values that must be discarded.
        *[
            {"dt": 100.0, "tflops": 1000.0, "mfu": 99.0}
            for _ in range(10)
        ],
        # Steady-state records: one outlier plus two representative values.
        {"dt": 0.03, "tflops": 2.0, "mfu": 0.20},
        {"dt": 0.01, "tflops": 6.0, "mfu": 0.60},
        {"dt": 0.02, "tflops": 4.0, "mfu": 0.40},
    ]
    _write_metrics(
        tmp_path / "aurora" / "metrics" / "custom" / "metrics.jsonl",
        metrics,
    )
    md = bf.metrics_report(tmp_path)
    # dt median([0.03, 0.01, 0.02]) = 0.02; tflops median = 4.0;
    # mfu is already percent, so 0.40 stays 0.40 (not 40.00).
    assert "| aurora | custom | — | 0.02 | 4 | 0.40 | — |" in md


def test_summarize_metric_handles_empty_and_single_records():
    from ezpz.examples.report import _summarize_metric

    assert _summarize_metric([]) is None
    assert _summarize_metric([0.5]) == 0.5
    assert _summarize_metric([100.0, 2.0, 4.0]) == 3.0


def test_metrics_rows_returns_structured_values(tmp_path):
    host_dir = tmp_path / "aurora" / "metrics" / "test"
    host_dir.mkdir(parents=True)
    (host_dir / "metrics.jsonl").write_text(
        json.dumps(
            {
                "rank": 0,
                "metrics": {
                    "loss": 1.0,
                    "dtf": 0.01,
                    "dtb": 0.02,
                    "tflops": 1.5,
                    "mfu": 0.25,
                },
            }
        )
        + "\n"
    )
    (tmp_path / "aurora" / "timings.csv").write_text(
        "name,exit_code,wall_seconds\ntest,0,12\n"
    )
    rows = bf.metrics_rows(tmp_path, hosts=["aurora"])
    assert len(rows) == 1
    row = rows[0]
    assert row.host == "aurora" and row.example == "test"
    assert row.wall_seconds == 12.0
    assert row.dt == pytest.approx(0.03)
    assert row.tflops == pytest.approx(1.5)
    assert row.mfu == pytest.approx(0.25)
    assert row.tokens_per_sec is None


def test_rich_renderers_render_report_and_metrics():
    from rich.console import Console

    from ezpz import bench_fleet_render as render

    fleet = bf.FleetResult(
        run_id="r",
        results=[
            bf.HostResult(
                host="aurora",
                workdir="/w",
                status="done",
                exit_code=0,
                bench_dir="/bench",
                timings_csv="name,exit_code,wall_seconds\ntest,0,12\n",
            )
        ],
    )
    console = Console(file=io.StringIO(), force_terminal=False, width=100)
    console.print(render.format_fleet_report(fleet))
    console.print(
        render.format_metrics(
            [bf.MetricsRow("aurora", "test", 12.0, 0.03, 1.5, 0.25, None)]
        )
    )
    output = console.file.getvalue()
    assert "aurora" in output
    assert "OVERALL: PASS" in output
    assert "timings.csv" in output
    assert "TFLOPS" in output


def test_plain_output_respects_env(monkeypatch):
    from ezpz import bench_fleet_render as render

    class FakeTty:
        def isatty(self):
            return True

    monkeypatch.delenv("EZPZ_NO_RICH", raising=False)
    assert render.plain_output(FakeTty()) is False
    monkeypatch.setenv("EZPZ_NO_RICH", "1")
    assert render.plain_output(FakeTty()) is True


def test_format_report_pending_for_submitted_only_run():
    fleet = bf.FleetResult(
        run_id="r",
        results=[
            bf.HostResult(
                host="aurora",
                workdir="/tmp/x",
                status="submitted",
                job_id="1.a",
            )
        ],
    )
    report = bf.format_report(fleet)
    assert "OVERALL: PENDING" in report
    assert "OVERALL: FAIL" not in report


def test_format_report_verdict_precedence():
    failed = bf.HostResult(host="a", workdir="/x", status="failed", exit_code=1)
    waiting = bf.HostResult(host="b", workdir="/x", status="submitted", job_id="1.b")
    pending = bf.HostResult(host="c", workdir="/x", status="submitted", job_id="1.c")
    assert bf.overall_verdict(bf.FleetResult(run_id="r", results=[failed, waiting])) == "FAIL"
    assert bf.overall_verdict(bf.FleetResult(run_id="r", results=[waiting, pending])) == "PENDING"
    done = bf.HostResult(host="d", workdir="/x", status="done", exit_code=0)
    assert bf.overall_verdict(bf.FleetResult(run_id="r", results=[done, waiting])) == "PENDING"
    assert bf.overall_verdict(bf.FleetResult(run_id="r", results=[done])) == "PASS"


def test_poll_host_reports_status_via_callback(monkeypatch):
    events = []

    class FakeStatus:
        state = "active"
        exit_code = None
        elapsed = "0:01:05"
        queue = "workq"
        nodes = 2

    monkeypatch.setattr(
        bf, "get_job_status_via_ssh", lambda *a, **k: FakeStatus()
    )
    state, code = bf.poll_host(
        "aurora", "1.aurora", timeout=0,
        on_poll=lambda **kw: events.append(kw),
    )
    assert state == "running"
    assert events and events[-1]["state"] == "active"
    assert events[-1]["elapsed"] == "0:01:05"


def test_run_fleet_persists_scheduler_node_count_over_requested(
    monkeypatch, tmp_path, capsys
):
    monkeypatch.setattr(bf, "build_wheel", lambda dest: tmp_path / "w.whl")
    monkeypatch.setattr(
        bf,
        "submit_host",
        lambda profile, **kwargs: bf.HostResult(
            host=profile.host,
            workdir=kwargs["workdir"],
            job_id=f"{profile.host}.1",
            status="submitted",
            nodes=profile.nodes,
        ),
    )

    class FakeStatus:
        state = "F"
        exit_code = 0
        queue = "workq"
        elapsed = "0:01:00"
        nodes = 8

    monkeypatch.setattr(
        bf, "get_job_status_via_ssh", lambda *a, **k: FakeStatus()
    )
    monkeypatch.setattr(bf, "collect_host", lambda res, *, out_root: res)
    monkeypatch.setattr(bf, "collect_metrics_jsonl", lambda res, *, out_root: None)
    monkeypatch.setattr(bf, "fetch_wandb_urls", lambda *a, **k: [])
    monkeypatch.setattr(bf, "fetch_remote_tail", lambda *a, **k: None)
    monkeypatch.setattr(bf.time, "sleep", lambda *_: None)

    fleet = bf.run_fleet(
        ["aurora"],
        run_id="bench-nodes",
        out_root=tmp_path,
        wait=True,
        timeout=10,
        poll_interval=0,
        overrides={"aurora": {"nodes": 2, "workdir_root": str(tmp_path)}},
    )
    # Requested 2, PBS reports 8: the persisted HostResult must carry the
    # scheduler's count, not the requested one.
    assert fleet.results[0].nodes == 8


def test_run_fleet_polls_hosts_interleaved(monkeypatch, tmp_path):
    # Both hosts must be polled in the same round instead of draining one
    # host before ever touching the other.
    calls = []

    monkeypatch.setattr(bf, "build_wheel", lambda dest: tmp_path / "w.whl")
    monkeypatch.setattr(
        bf,
        "submit_host",
        lambda profile, **kwargs: bf.HostResult(
            host=profile.host,
            workdir=kwargs["workdir"],
            job_id=f"{profile.host}.1",
            status="submitted",
        ),
    )

    def fake_poll(host, job_id, *, timeout=0, interval=30.0, on_poll=None):
        calls.append(host)
        if calls.count(host) >= 2:
            return ("done", 0)
        return ("running", None)

    monkeypatch.setattr(bf, "poll_host", fake_poll)
    monkeypatch.setattr(bf, "collect_host", lambda res, *, out_root: res)
    monkeypatch.setattr(bf, "collect_metrics_jsonl", lambda res, *, out_root: None)
    monkeypatch.setattr(bf, "fetch_wandb_urls", lambda *a, **k: [])
    monkeypatch.setattr(bf, "fetch_remote_tail", lambda *a, **k: None)
    monkeypatch.setattr(bf.time, "sleep", lambda *_: None)

    fleet = bf.run_fleet(
        ["sunspot", "sirius"],
        run_id="bench-t",
        out_root=tmp_path,
        wait=True,
        timeout=100,
        poll_interval=0,
    )
    assert [r.status for r in fleet.results] == ["done", "done"]
    # Round 1 polls both hosts before either finishes.
    assert calls[:2] == ["sunspot", "sirius"]


def test_wait_tracker_plain_mode_prints_state_changes(capsys, monkeypatch):
    from ezpz import bench_fleet_render as render

    monkeypatch.setenv("EZPZ_NO_RICH", "1")
    fleet = bf.FleetResult(
        run_id="r",
        results=[
            bf.HostResult(host="aurora", workdir="/w", status="submitted", job_id="1.a"),
        ],
    )
    tracker = render.wait_tracker(fleet.results)
    tracker.start()
    tracker.handle(host="aurora", job_id="1.a", status="poll", state="queued", waited=0)
    tracker.handle(host="aurora", job_id="1.a", status="poll", state="queued", waited=1)
    tracker.handle(host="aurora", job_id="1.a", status="poll", state="active", waited=2)
    fleet.results[0].status = "done"
    fleet.results[0].exit_code = 0
    tracker.finish(fleet)
    out = capsys.readouterr().out
    assert out.count("queued") == 1  # de-duplicated
    assert "active" in out
    assert "done" in out


def test_fetch_remote_tail_parses_name_and_body(monkeypatch):
    class Fake:
        returncode = 0
        stdout = "@@NAME=/scratch/run/bench/fsdp.log\nstep 1 loss=2.3\nstep 2\n"
        stderr = ""

    monkeypatch.setattr(bf, "_ssh", lambda host, cmd, timeout=30: Fake())
    name, body = bf.fetch_remote_tail("aurora", "/scratch/run/bench", lines=2)
    assert name == "fsdp.log"
    assert "step 2" in body


def test_fetch_remote_tail_returns_none_on_failure(monkeypatch):
    class Fail:
        returncode = 4
        stdout = ""
        stderr = "no logs"

    monkeypatch.setattr(bf, "_ssh", lambda host, cmd, timeout=30: Fail())
    assert bf.fetch_remote_tail("aurora", "/nope") is None


def test_fetch_remote_tail_reports_reason_via_on_error(monkeypatch):
    class Fail:
        returncode = 3
        stdout = ""
        stderr = ""

    reasons = []

    def on_error(reason):
        reasons.append(reason)

    monkeypatch.setattr(bf, "_ssh", lambda host, cmd, timeout=30: Fail())
    assert bf.fetch_remote_tail("aurora", "/nope", on_error=on_error) is None
    assert reasons == ["no *.log under /nope yet"]


def test_fetch_remote_tail_reports_ssh_exception_via_on_error(monkeypatch):
    def boom(host, cmd, timeout=30):
        raise OSError("connection refused")

    monkeypatch.setattr(bf, "_ssh", boom)
    reasons = []
    assert (
        bf.fetch_remote_tail("aurora", "/x", on_error=reasons.append) is None
    )
    assert reasons and "connection refused" in reasons[0]


def test_fetch_remote_tail_returns_none_on_timeout(monkeypatch):
    class Boom:
        def __call__(self, *a, **k):
            raise TimeoutError("ssh hung")

    monkeypatch.setattr(bf, "_ssh", Boom())
    assert bf.fetch_remote_tail("aurora", "/nope") is None


def test_wait_tracker_done_status_overrides_stale_pbs_state():
    # PBS `qstat -x -f` reports job_state="E" (exiting) with state=active
    # mapped from "E"; poll_host reports status="done" with exit_code set in
    # the same call. The row must not keep showing "active".
    from ezpz import bench_fleet_render as render

    fleet = bf.FleetResult(
        run_id="r",
        results=[
            bf.HostResult(host="sunspot", workdir="/w", status="submitted", job_id="1.s"),
        ],
    )
    t = render.WaitTracker(fleet.results)
    t.use_rich = False
    t.handle(host="sunspot", job_id="1.s", status="poll", state="active", queue="workq")
    t.handle(host="sunspot", job_id="1.s", status="done", state="active",
             queue="workq", elapsed="00:26:38", exit_code=1)
    assert t._rows["sunspot"]["state"] == "done"


def test_wait_tracker_handle_log_stores_tail():
    from ezpz import bench_fleet_render as render

    fleet = bf.FleetResult(
        run_id="r",
        results=[
            bf.HostResult(host="aurora", workdir="/w", status="submitted", job_id="1.a"),
        ],
    )
    t = render.WaitTracker(fleet.results)
    t.use_rich = False
    t.handle_log(host="aurora", name="test.log", text="a\nb\n")
    assert t._logs["aurora"][0] == "test.log"
    assert "b" in t._logs["aurora"][1]


def test_wait_tracker_handle_log_records_remote_path(capsys):
    import io as _io

    from rich.console import Console

    from ezpz import bench_fleet_render as render

    fleet = bf.FleetResult(
        run_id="r",
        results=[
            bf.HostResult(host="aurora", workdir="/w", status="submitted", job_id="1.a"),
        ],
    )
    remote = "/w/bench/fsdp_tp.log"
    t = render.WaitTracker(fleet.results)
    t.use_rich = False
    t.handle_log(host="aurora", name="fsdp_tp.log", text="iter=1\n", path=remote)
    assert t._logs["aurora"][2] == remote
    out = capsys.readouterr().out
    assert remote in out

    # Rich render: the path line appears between the job table and the log panel.
    t2 = render.WaitTracker(fleet.results)
    t2.handle_log(host="aurora", name="fsdp_tp.log", text="iter=1\n", path=remote)
    console = Console(file=_io.StringIO(), force_terminal=False, width=120)
    console.print(t2._table())
    rendered = console.file.getvalue()
    assert remote in rendered
    assert rendered.index(remote) < rendered.index("iter=1")


def test_parse_wandb_urls_strips_ansi_and_dedups():
    text = (
        "\x1b[36mwandb: 🚀 View run at https://wandb.ai/aurora_gpt/ezpz.examples.fsdp_tp/runs/m83jsrlo\x1b[0m\n"
        "wandb.run=[x](https://wandb.ai/aurora_gpt/ezpz.examples.fsdp_tp/runs/m83jsrlo)\n"
        "see also https://wandb.ai/aurora_gpt/ezpz.examples.test/runs/abc123, please.\n"
    )
    urls = bf.parse_wandb_urls(text)
    assert urls == [
        "https://wandb.ai/aurora_gpt/ezpz.examples.fsdp_tp/runs/m83jsrlo",
        "https://wandb.ai/aurora_gpt/ezpz.examples.test/runs/abc123",
    ]


def test_fetch_wandb_urls_greps_remote_logs(monkeypatch):
    seen = {}

    def fake_ssh(host, cmd, *, timeout=120, stdin=None):
        seen["cmd"] = cmd

        class R:
            returncode = 0
            stdout = (
                "https://wandb.ai/a/b/runs/1\n"
                "https://wandb.ai/a/b/runs/2\n"
            )
            stderr = ""

        return R()

    monkeypatch.setattr(bf, "_ssh", fake_ssh)
    urls = bf.fetch_wandb_urls("sunspot", "/work/bench")
    assert urls == ["https://wandb.ai/a/b/runs/1", "https://wandb.ai/a/b/runs/2"]
    assert "grep" in seen["cmd"] and "/work/bench/*.log" in seen["cmd"]


def test_fetch_wandb_urls_returns_empty_on_failure(monkeypatch):
    monkeypatch.setattr(
        bf,
        "_ssh",
        lambda *a, **k: (_ for _ in ()).throw(TimeoutError("ssh hung")),
    )
    assert bf.fetch_wandb_urls("sunspot", "/work/bench") == []


def test_collect_host_scrapes_wandb_urls_from_downloaded_logs(
    tmp_path, monkeypatch
):
    class _Result:
        def __init__(self):
            self.returncode = 0
            self.stdout = ""
            self.stderr = ""

    def fake_run(cmd, **kwargs):
        dest = Path(cmd[-1])
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "fsdp_tp.log").write_text(
            "wandb: 🚀 View run at https://wandb.ai/aurora_gpt/ezpz.examples.fsdp_tp/runs/m83jsrlo\n"
        )
        return _Result()

    monkeypatch.setattr(bf.subprocess, "run", fake_run)
    monkeypatch.setattr(bf, "_remote_cat", lambda host, path: "")
    monkeypatch.setattr(bf, "fetch_wandb_urls", lambda *a, **k: [])

    res = bf.HostResult(
        host="aurora", workdir="/scratch/bench-x", status="submitted"
    )
    out = bf.collect_host(res, out_root=tmp_path)
    assert out.wandb_urls == [
        "https://wandb.ai/aurora_gpt/ezpz.examples.fsdp_tp/runs/m83jsrlo"
    ]


def test_collect_host_merges_existing_wandb_urls_with_scraped(
    tmp_path, monkeypatch
):
    class _Result:
        returncode = 0
        stdout = ""
        stderr = ""

    def fake_run(cmd, **kwargs):
        dest = Path(cmd[-1])
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "fsdp.log").write_text(
            "wandb: run at https://wandb.ai/aurora_gpt/ezpz/runs/newrun123\n"
        )
        return _Result()

    monkeypatch.setattr(bf.subprocess, "run", fake_run)
    monkeypatch.setattr(bf, "_remote_cat", lambda host, path: "")
    monkeypatch.setattr(bf, "fetch_wandb_urls", lambda *a, **k: [])

    res = bf.HostResult(
        host="aurora",
        workdir="/scratch/bench-x",
        status="submitted",
        wandb_urls=["https://wandb.ai/aurora_gpt/ezpz/runs/oldrun456"],
    )
    out = bf.collect_host(res, out_root=tmp_path)
    assert out.wandb_urls == [
        "https://wandb.ai/aurora_gpt/ezpz/runs/oldrun456",
        "https://wandb.ai/aurora_gpt/ezpz/runs/newrun123",
    ]


def test_format_report_includes_wandb_links():
    fleet = bf.FleetResult(
        run_id="r",
        results=[
            bf.HostResult(
                host="aurora",
                workdir="/w",
                status="done",
                exit_code=0,
                wandb_urls=["https://wandb.ai/a/b/runs/xyz"],
            )
        ],
    )
    report = bf.format_report(fleet)
    assert "https://wandb.ai/a/b/runs/xyz" in report


def test_wait_tracker_shows_nodes_from_result_and_poll(capsys):
    from ezpz import bench_fleet_render as render

    fleet = bf.FleetResult(
        run_id="r",
        results=[
            bf.HostResult(
                host="aurora", workdir="/w", status="submitted", job_id="1.a",
                nodes=2,
            ),
        ],
    )
    t = render.WaitTracker(fleet.results)
    t.use_rich = False
    t.handle(host="aurora", job_id="1.a", status="poll", state="active", nodes=2, waited=0)
    # Without a nodes kwarg (timeout path), the requested count survives.
    t.handle(host="aurora", job_id="1.a", status="poll", state="active", waited=1)
    assert t._rows["aurora"]["nodes"] == 2
    t.finish(fleet)
    out = capsys.readouterr().out
    assert "nodes=2" in out


def test_wait_tracker_handle_wandb_appends_note(capsys):
    from ezpz import bench_fleet_render as render

    fleet = bf.FleetResult(
        run_id="r",
        results=[
            bf.HostResult(
                host="aurora", workdir="/w", status="submitted", job_id="1.a"
            ),
        ],
    )
    t = render.WaitTracker(fleet.results)
    t.use_rich = False
    t.handle_wandb(host="aurora", urls=["https://wandb.ai/a/b/runs/xyz"])
    t.handle_wandb(host="aurora", urls=["https://wandb.ai/a/b/runs/xyz"])
    assert t._rows["aurora"]["wandb"] == ["https://wandb.ai/a/b/runs/xyz"]
    out = capsys.readouterr().out
    assert out.count("https://wandb.ai/a/b/runs/xyz") == 1


def test_wait_tracker_note_cell_links_wandb():
    from ezpz import bench_fleet_render as render

    cell = render._note_cell(
        {"note": "done", "wandb": ["https://wandb.ai/a/b/runs/xyz"]}
    )
    assert "b/xyz" in cell.plain
    assert "done" in cell.plain


def test_xpu_profiles_quiet_oneccl_by_default():
    for host in ("aurora", "sunspot"):
        setup = bf.render_setup_script(get_profile(host), "ezpz_ai-0.0.0-py3-none-any.whl")
        for var, default in (
            ("CCL_LOG_LEVEL", "ERROR"),
            ("ITEX_VERBOSE", "0"),
            ("LOG_LEVEL_ALL", "5"),
            ("TF_CPP_MIN_LOG_LEVEL", "5"),
            ("ITEX_CPP_MIN_LOG_LEVEL", "5"),
        ):
            assert f'export {var}="${{{var}:-{default}}}"' in setup
    # CUDA machines don't run oneCCL; don't impose XPU-specific defaults.
    for host in ("polaris", "sirius"):
        setup = bf.render_setup_script(get_profile(host), "ezpz_ai-0.0.0-py3-none-any.whl")
        assert "CCL_LOG_LEVEL" not in setup
