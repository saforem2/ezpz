"""Tests for ezpz.examples.report teardown-vs-failure rendering (PR #333).

The report classifies a non-zero exit as a post-completion teardown abort
(via ``run_all._classify_nonzero_exit``) when the log contains BOTH a
completion marker (``train_runtime`` / ``Writing model shards``) and a
teardown-abort marker (``terminate called without an active exception``).
Such rows render as ``⚠️ (rc, teardown)`` with a footnote referencing
ezpz#266, keep the raw rc in ``timings.csv``, and are not marked with the
failure glyph.
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

from ezpz.examples.report import generate_report

# Mirrors the shape of the Aurora hf_trainer log from the ezpz#266 incident:
# training ran to completion (HF Trainer prints its final metrics dict
# containing ``train_runtime``), then the process died in distributed
# teardown ("terminate called without an active exception").
TEARDOWN_LOG = """\
***** train metrics *****
  train_runtime            = 123.4567
  train_samples_per_second = 8.0
  train_loss               = 2.3456

terminate called without an active exception
"""

# A mid-training crash: no completion marker, no teardown marker.
CRASH_LOG = """\
Traceback (most recent call last):
  File "train.py", line 42, in <module>
    loss.backward()
RuntimeError: CUDA out of memory.
"""


def _write_bench_dir(tmp_path: Path, rows: list[tuple[str, int]], logs: dict[str, str]) -> Path:
    outdir = tmp_path / "bench"
    outdir.mkdir()
    (outdir / "timings.csv").write_text(
        "name,exit_code,wall_seconds\n"
        + "".join(f"{name},{rc},42\n" for name, rc in rows),
        encoding="utf-8",
    )
    for name, content in logs.items():
        (outdir / f"{name}.log").write_text(content, encoding="utf-8")
    return outdir


def test_teardown_row_renders_warning_not_failure(tmp_path: Path) -> None:
    outdir = _write_bench_dir(
        tmp_path,
        [("hf_trainer", 143)],
        {"hf_trainer": TEARDOWN_LOG},
    )
    report = generate_report(outdir)

    assert "⚠️ (143, teardown)" in report
    assert "❌ (143)" not in report
    # ezpz#266 footnote is emitted exactly once.
    assert report.count("ezpz#266") == 1
    assert "teardown" in report.split("## Results")[1]


def test_teardown_row_keeps_raw_rc_in_timings_csv(tmp_path: Path) -> None:
    outdir = _write_bench_dir(
        tmp_path,
        [("hf_trainer", 143)],
        {"hf_trainer": TEARDOWN_LOG},
    )
    generate_report(outdir)

    with (outdir / "timings.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert rows == [{"name": "hf_trainer", "exit_code": "143", "wall_seconds": "42"}]


def test_plain_failure_renders_failure_glyph_without_footnote(tmp_path: Path) -> None:
    outdir = _write_bench_dir(
        tmp_path,
        [("hf_trainer", 1)],
        {"hf_trainer": CRASH_LOG},
    )
    report = generate_report(outdir)

    assert "❌ (1)" in report
    assert "⚠️ (1, teardown)" not in report
    assert "ezpz#266" not in report


def test_abort_marker_without_completion_marker_is_failure(tmp_path: Path) -> None:
    # Teardown abort signature without any end-of-training evidence:
    # must NOT be reclassified as a pass-with-warning.
    log = "some training output\nterminate called without an active exception\n"
    outdir = _write_bench_dir(tmp_path, [("hf_trainer", 134)], {"hf_trainer": log})
    report = generate_report(outdir)

    assert "❌ (134)" in report
    assert "ezpz#266" not in report


def test_completion_marker_without_abort_marker_is_failure(tmp_path: Path) -> None:
    # Completed training but no teardown-abort marker: exit code is real.
    log = "***** train metrics *****\n  train_runtime = 10.0\n"
    outdir = _write_bench_dir(tmp_path, [("hf_trainer", 1)], {"hf_trainer": log})
    report = generate_report(outdir)

    assert "❌ (1)" in report
    assert "ezpz#266" not in report


def test_zero_exit_row_unaffected_and_no_footnote(tmp_path: Path) -> None:
    outdir = _write_bench_dir(
        tmp_path,
        [("hf_trainer", 0)],
        # Even a log carrying both markers stays a plain pass at rc=0.
        {"hf_trainer": TEARDOWN_LOG},
    )
    report = generate_report(outdir)

    assert "✅" in report
    assert "teardown)" not in report
    assert "ezpz#266" not in report


def test_checkpoint_completion_marker_counts_as_completion(tmp_path: Path) -> None:
    # FSDP-style completion marker instead of the HF Trainer metrics dict.
    log = "Writing model shards: 100%|██████████| 2/2\nterminate called without an active exception\n"
    outdir = _write_bench_dir(tmp_path, [("fsdp_tp", 143)], {"fsdp_tp": log})
    report = generate_report(outdir)

    assert "⚠️ (143, teardown)" in report
    assert report.count("ezpz#266") == 1


def test_mixed_rows_only_teardown_row_gets_warning(tmp_path: Path) -> None:
    outdir = _write_bench_dir(
        tmp_path,
        [("hf_trainer", 143), ("fsdp", 1), ("minimal", 0)],
        {
            "hf_trainer": TEARDOWN_LOG,
            "fsdp": CRASH_LOG,
            "minimal": "done\n",
        },
    )
    report = generate_report(outdir)

    assert "⚠️ (143, teardown)" in report
    assert "❌ (1)" in report
    assert "✅" in report
    # Exactly one row flagged teardown → exactly one footnote.
    assert report.count("ezpz#266") == 1


def test_missing_log_file_is_plain_failure(tmp_path: Path) -> None:
    outdir = _write_bench_dir(tmp_path, [("hf_trainer", 143)], {})
    report = generate_report(outdir)

    assert "❌ (143)" in report
    assert "ezpz#266" not in report


def test_example_metrics_reads_jsonl(tmp_path: Path) -> None:
    from ezpz.examples.report import example_metrics

    out = tmp_path / "bench"
    out.mkdir()
    (out / "timings.csv").write_text(
        "name,exit_code,wall_seconds\ntest,0,60\nfsdp,0,45\n",
        encoding="utf-8",
    )
    run_test = tmp_path / "run_test"
    run_test.mkdir()
    run_fsdp = tmp_path / "run_fsdp"
    run_fsdp.mkdir()
    (out / "test.log").write_text(
        f"Outputs will be saved to {run_test}\n", encoding="utf-8"
    )
    (out / "fsdp.log").write_text(
        f"Outputs will be saved to {run_fsdp}\n", encoding="utf-8"
    )
    test_entries = [
        {
            "rank": 0,
            "metrics": {
                "iter": i,
                "loss": 2.0 / (i + 1),
                "dtf": 0.01,
                "dtb": 0.02,
                "tflops": 1.5,
                "mfu": 0.25,
            },
        }
        for i in range(4)
    ]
    (run_test / "metrics.jsonl").write_text(
        "\n".join(json.dumps(e) for e in test_entries) + "\n",
        encoding="utf-8",
    )
    fsdp_entries = [
        {
            "rank": 0,
            "metrics": {
                "epoch": i + 1,
                "dt": 10.0,
                "dt_per_step": 0.02,
                "train_loss": 1.0,
                "tflops": 2.0,
                "mfu": 0.5,
            },
        }
        for i in range(3)
    ]
    (run_fsdp / "metrics-0.jsonl").write_text(
        "\n".join(json.dumps(e) for e in fsdp_entries) + "\n",
        encoding="utf-8",
    )
    m = example_metrics(out)
    assert m["test"]["steps"] == 4
    assert abs(m["test"]["mean_dt"] - 0.03) < 1e-9
    assert m["test"]["tflops"] == 1.5
    assert m["test"]["mfu"] == 0.25
    # fsdp logs per-epoch `dt`; perf summary must use `dt_per_step`.
    assert m["fsdp"]["mean_dt"] == 0.02
    assert m["fsdp"]["loss"] == 1.0


def test_find_jsonl_prefers_rank_zero_over_newer_rank_file(tmp_path: Path) -> None:
    from ezpz.examples.report import _find_jsonl

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    rank_zero = run_dir / "metrics-0.jsonl"
    rank_zero.write_text(
        json.dumps({"rank": 0, "metrics": {"loss": 1.0}}) + "\n",
        encoding="utf-8",
    )
    rank_13 = run_dir / "metrics-13.jsonl"
    rank_13.write_text(
        json.dumps({"rank": 13, "metrics": {"loss": 999.0}}) + "\n",
        encoding="utf-8",
    )
    # Make the non-zero rank newer: a plain mtime sort would pick it.
    os.utime(rank_zero, (1, 1))
    os.utime(rank_13, (2, 2))

    assert _find_jsonl(run_dir) == rank_zero


def test_find_jsonl_accepts_canonical_single_writer_file(tmp_path: Path) -> None:
    from ezpz.examples.report import _find_jsonl

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    canonical = run_dir / "metrics.jsonl"
    canonical.write_text(
        json.dumps({"rank": 0, "metrics": {"loss": 1.0}}) + "\n",
        encoding="utf-8",
    )
    newer_rank = run_dir / "metrics-7.jsonl"
    newer_rank.write_text(
        json.dumps({"rank": 7, "metrics": {"loss": 9.0}}) + "\n",
        encoding="utf-8",
    )
    os.utime(canonical, (1, 1))
    os.utime(newer_rank, (2, 2))

    assert _find_jsonl(run_dir) == canonical


def test_example_metrics_reads_hf_train_prefixed_keys(tmp_path: Path) -> None:
    from ezpz.examples.report import example_metrics

    out = tmp_path / "bench"
    out.mkdir()
    (out / "timings.csv").write_text(
        "name,exit_code,wall_seconds\nhf,0,68\n", encoding="utf-8"
    )
    run_hf = tmp_path / "run_hf"
    run_hf.mkdir()
    (out / "hf.log").write_text(
        f"Outputs will be saved to {run_hf}\n", encoding="utf-8"
    )
    entries = [
        {
            "rank": 0,
            "metrics": {
                "train/loss": 2.0 / (i + 1),
                "train/dt": 0.01 * (i + 1),
                "train/tokens_per_sec": 1000.0 + 100.0 * i,
                "train/tflops": 6.7,
                "train/mfu": 2.25,
            },
        }
        for i in range(4)
    ]
    (run_hf / "metrics.jsonl").write_text(
        "\n".join(json.dumps(entry) for entry in entries) + "\n",
        encoding="utf-8",
    )

    metrics = example_metrics(out)["hf"]
    assert metrics["steps"] == 4
    assert metrics["loss"] == 0.5
    # Warmup drops the first record, then takes the median.
    assert metrics["mean_dt"] == 0.03
    assert metrics["throughput_tok_s"] == 1200.0
    assert metrics["tflops"] == 6.7
    assert metrics["mfu"] == 2.25
