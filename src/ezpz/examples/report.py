"""report.py — Parse benchmark outputs and produce a markdown report.

Reads the artifacts produced by ``run_all.py`` (or ``run_benchmarks.sh``):

- ``env.json``     — environment metadata
- ``timings.csv``  — per-example wall-clock time and exit code
- ``{name}.log``   — stdout/stderr captured from each example

For each example it locates the JSONL metrics file (by grepping the log for the
"Outputs will be saved to" message), extracts summary statistics, and writes a
combined markdown report to ``{outdir}/report.md``.

Usage::

    python3 -m ezpz.examples.report --outdir outputs/benchmarks/2026-03-16-103000
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import sys
from pathlib import Path
from typing import Any, Optional

from ezpz.cli.help_format import ColorFormatter

# ── Metric key mapping per example ───────────────────────────────────────────
# Each example logs slightly different key names in its history.  We map
# canonical fields to the keys each example actually records.
METRIC_KEYS: dict[str, dict[str, str | tuple[str, ...]]] = {
    "test": {
        "loss": "loss",
        "dt": ("dtf", "dtb"),  # sum of dtf + dtb
    },
    "minimal": {
        "loss": "loss",
        "dt": "dt",
    },
    "fsdp": {
        "loss": "train_loss",
        "dt": "dt",
    },
    "vit": {
        "loss": "train/loss",
        "dt": "train/dt",
    },
    "fsdp_tp": {
        "loss": "train/loss",
        "dt": "train/dt",
        "throughput": "train/tps",
    },
    "hf": {
        "loss": "train/loss",
        "dt": "train/dt",
        "throughput": "train/tokens_per_sec",
    },
    "hf_trainer": {
        "loss": "train/loss",
        "dt": "train/dt",
        "throughput": "train/tokens_per_sec",
    },
    "diffusion": {
        "loss": "train/loss",
        "dt": "train/dt",
    },
}


# Per-step wall time keys used for performance reporting. The report's
# `METRIC_KEYS[...]["dt"]` is tuned for loss-curve context (e.g. fsdp logs
# per-epoch `dt`), whereas performance summaries want per-step time.
PERF_DT_KEYS: dict[str, str | tuple[str, ...]] = {
    "fsdp": "dt_per_step",
}


# Fallback keys for metric names that changed between example versions.
# Values are tried in order; the first one present in the JSONL wins.
METRIC_KEY_ALIASES: dict[str, dict[str, tuple[str | tuple[str, ...], ...]]] = {
    "fsdp_tp": {
        # Global tokens/s across the data-parallel group. Do not use
        # train/tps_per_gpu here: the column is the global rate.
        "throughput": ("train/tps", "tokens_per_sec"),
    },
    "hf": {
        "loss": ("train/loss", "loss"),
        "dt": ("train/dt", "dts"),
        "throughput": ("train/tokens_per_sec", "tokens_per_sec"),
    },
    "hf_trainer": {
        "loss": ("train/loss", "loss"),
        "dt": ("train/dt", "dts"),
        "throughput": ("train/tokens_per_sec", "tokens_per_sec"),
    },
}


# Number of leading metric records to discard for steady-state summaries.
# Long runs drop this many; short runs drop one; a single record is kept.
WARMUP_RECORDS = 10


def _steady_state(
    values: list[float], *, warmup: int = WARMUP_RECORDS
) -> list[float]:
    """Return post-warmup *values* (one warmup record for short runs)."""
    if not values:
        return []
    drop = warmup if len(values) > warmup else (1 if len(values) > 1 else 0)
    return values[drop:]


def _summarize_metric(values: list[float]) -> Optional[float]:
    """Median of post-warmup values (robust to setup and periodic spikes)."""
    steady = _steady_state(values)
    return statistics.median(steady) if steady else None


# Maps example names to their output directory names under outputs/.
_EXAMPLE_OUTPUT_DIRS: dict[str, str] = {
    "test": "ezpz.examples.test",
    "fsdp": "ezpz.examples.fsdp",
    "vit": "ezpz.examples.vit",
    "fsdp_tp": "ezpz.examples.fsdp_tp",
    "diffusion": "ezpz.examples.diffusion",
    "minimal": "ezpz.examples.minimal",
    "hf": "ezpz.hf",
    "hf_trainer": "ezpz.hf_trainer",
}

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[a-zA-Z]")


def _strip_ansi(text: str) -> str:
    """Remove ANSI escape sequences from *text*."""
    return _ANSI_RE.sub("", text)


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _find_outdir_in_log(logfile: Path) -> Optional[Path]:
    """Extract the example output directory from a log file.

    Looks for lines matching ``Outputs will be saved to <path>``.
    Strips ANSI escape codes before matching to handle Rich-formatted output.
    """
    pattern = re.compile(r"Outputs will be saved to\s+(.+)")
    try:
        text = logfile.read_text(errors="replace")
    except OSError:
        return None
    for line in text.splitlines():
        clean = _strip_ansi(line)
        m = pattern.search(clean)
        if m:
            candidate = Path(m.group(1).strip())
            if candidate.is_dir():
                return candidate
    return None


def _example_metrics_dir(outdir: Path, name: str, logfile: Path) -> Optional[Path]:
    """Resolve the directory holding *name*'s metrics JSONL.

    ``bench-fleet collect`` copies metrics into
    ``<outdir>/metrics/<example>/``.  Prefer that local directory when
    present; otherwise fall back to the example's logged output path
    (valid on the machine that ran the benchmark) and then the
    ``outputs/`` search.
    """
    local_metrics = outdir / "metrics" / name
    if local_metrics.is_dir():
        return local_metrics
    from_log = _find_outdir_in_log(logfile)
    if from_log is not None:
        return from_log
    return _find_outdir_by_name(name)


def _find_outdir_by_name(name: str) -> Optional[Path]:
    """Fallback: search ``outputs/`` for the most recent run of *name*."""
    dir_name = _EXAMPLE_OUTPUT_DIRS.get(name)
    if dir_name is None:
        return None
    outputs_dir = Path.cwd() / "outputs" / dir_name
    if not outputs_dir.is_dir():
        return None
    # Pick the most recently modified subdirectory (each run is timestamped).
    subdirs = sorted(
        (d for d in outputs_dir.iterdir() if d.is_dir()),
        key=lambda d: d.stat().st_mtime,
    )
    return subdirs[-1] if subdirs else None


def _find_jsonl(outdir: Path) -> Optional[Path]:
    """Find the rank-0 metrics JSONL file under *outdir*.

    Distributed history writes one file per rank (``metrics-0.jsonl`` ...
    ``metrics-N.jsonl``).  Picking the newest file can select a non-zero
    rank, which then parses to zero entries because ``_parse_jsonl`` keeps
    rank 0 only.  Prefer the canonical ``metrics.jsonl`` (single-writer
    runs) or ``metrics-0.jsonl`` (rank 0's shard), then fall back to the
    newest metrics file for other layouts.
    """
    candidates = list(outdir.rglob("*.jsonl"))
    if not candidates:
        return None
    metrics = [c for c in candidates if c.stem.startswith("metrics")]
    pool = metrics if metrics else candidates

    def _rank(path: Path) -> int | None:
        if path.stem == "metrics":
            return 0
        match = re.fullmatch(r"metrics-(\d+)", path.stem)
        return int(match.group(1)) if match else None

    rank_zero = [path for path in pool if _rank(path) == 0]
    if rank_zero:
        rank_zero.sort(key=lambda p: (p.stat().st_mtime, p.name))
        return rank_zero[-1]
    pool.sort(key=lambda p: p.stat().st_mtime)
    return pool[-1]


def _metric_key_candidates(
    name: str, field: str
) -> tuple[str | tuple[str, ...], ...]:
    """Return the canonical key plus any legacy aliases for *name*/*field*."""
    aliases = METRIC_KEY_ALIASES.get(name, {}).get(field)
    if aliases:
        return aliases
    key_map = METRIC_KEYS.get(name, METRIC_KEYS.get("minimal", {}))
    if field in key_map:
        return (key_map[field],)
    # Loss/dt have a sensible generic fallback; throughput does not.
    if field == "throughput":
        return ()
    return (field,)


def _extract_first_metric(
    entries: list[dict[str, Any]],
    keys: tuple[str | tuple[str, ...], ...],
) -> list[float]:
    """Extract the first non-empty metric among *keys*."""
    for key in keys:
        values = _extract_metric(entries, key)
        if values:
            return values
    return []


def _parse_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL file, returning a list of parsed metric dicts.

    Each line written by ``History._write_jsonl_entry`` has the structure::

        {"timestamp": ..., "rank": ..., "metrics": {...}, "aggregated": {...}}

    We extract the ``metrics`` dict from rank-0 entries only.
    """
    entries: list[dict[str, Any]] = []
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if obj.get("rank", 0) != 0:
                continue
            metrics = obj.get("metrics", obj)
            entries.append(metrics)
    return entries


def _extract_metric(
    entries: list[dict[str, Any]],
    key: str | tuple[str, ...],
) -> list[float]:
    """Pull numeric values for *key* from every entry.

    If *key* is a tuple, the values are summed (e.g. ``dtf + dtb``).
    """
    vals: list[float] = []
    for entry in entries:
        if isinstance(key, tuple):
            parts = [entry.get(k) for k in key]
            if all(p is not None for p in parts):
                vals.append(sum(float(p) for p in parts))  # type: ignore[arg-type]
        else:
            v = entry.get(key)
            if v is not None:
                try:
                    vals.append(float(v))
                except (TypeError, ValueError):
                    pass
    return vals


def _find_wandb_url(logfile: Path) -> Optional[str]:
    """Extract a wandb run URL from a log file."""
    pattern = re.compile(r"https://wandb\.ai/\S+")
    try:
        text = logfile.read_text(errors="replace")
    except OSError:
        return None
    urls = pattern.findall(text)
    # Prefer run-specific URL (contains /runs/)
    for url in urls:
        if "/runs/" in url:
            return url
    return urls[0] if urls else None


def _find_mlflow_url(logfile: Path) -> Optional[str]:
    """Extract an MLflow run URL from a log file."""
    # Match the mlflow banner line: 🔗 View run at https://...
    # Exclude wandb URLs (wandb.ai) to avoid false matches.
    pattern = re.compile(r"View run at\s+(https?://\S+)")
    try:
        text = _strip_ansi(logfile.read_text(errors="replace"))
    except OSError:
        return None
    for m in pattern.finditer(text):
        url = m.group(1)
        if "wandb.ai" not in url:
            return url
    return None


_MD_INLINE_LINK_RE = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_MD_REF_LINK_RE = re.compile(r"\[([^\]]*)\]\[[^\]]*\]")


def _display_len(cell: str) -> int:
    """Return the rendered width of *cell*, collapsing markdown links.

    Handles both inline ``[text](url)`` and reference ``[text][ref]``
    style links.
    """
    text = _MD_INLINE_LINK_RE.sub(lambda m: m.group(1), cell)
    text = _MD_REF_LINK_RE.sub(lambda m: m.group(1), text)
    return len(text)


def _align_table(headers: list[str], rows: list[list[str]]) -> list[str]:
    """Build a markdown table with columns padded to equal widths.

    Column widths are computed from the *raw* string length so the
    source text aligns visually when printed to a terminal.
    """
    ncols = len(headers)
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def _row_line(cells: list[str]) -> str:
        padded = [cells[i].ljust(widths[i]) for i in range(ncols)]
        return "| " + " | ".join(padded) + " |"

    lines = [_row_line(headers)]
    lines.append("|" + "|".join("-" * (w + 2) for w in widths) + "|")
    for row in rows:
        lines.append(_row_line(row))
    return lines


def _fmt(val: Optional[float], precision: int = 4) -> str:
    if val is None:
        return "\u2014"
    return f"{val:.{precision}f}"


def _fmt_time(seconds: int) -> str:
    if seconds < 60:
        return f"{seconds}s"
    m, s = divmod(seconds, 60)
    return f"{m}m{s:02d}s"


def generate_report(outdir: Path) -> str:
    """Build the markdown report string from benchmark artifacts."""
    # ── Load env + timings ───────────────────────────────────────────────
    env_path = outdir / "env.json"
    env: dict[str, Any] = _read_json(env_path) if env_path.exists() else {}

    timings_path = outdir / "timings.csv"
    timings = _read_csv(timings_path) if timings_path.exists() else []

    # ── Environment table ────────────────────────────────────────────────
    gpu_desc = (
        f"{env.get('num_nodes', '?')} \u00d7 {env.get('gpus_per_node', '?')} GPUs"
        f" = {env.get('total_gpus', '?')} total"
    )
    git_desc = f"`{env.get('git_commit', '?')}` (branch: {env.get('git_branch', '?')})"

    env_headers = ["Key", "Value"]
    env_rows = [
        ["Date", env.get("date", "?")],
        ["Git Commit", git_desc],
        ["Job ID", f"{env.get('job_id', '?')} ({env.get('scheduler', '?')})"],
        ["Nodes", gpu_desc],
        ["Python", env.get("python", "?")],
        ["PyTorch", env.get("torch", "?")],
        ["ezpz", env.get("ezpz_version", "?")],
    ]

    lines: list[str] = [
        "# ezpz Benchmark Report",
        "",
        "## Environment",
        "",
        *_align_table(env_headers, env_rows),
        "",
    ]

    # ── Per-example results ──────────────────────────────────────────────
    results_headers = [
        "Example", "Status", "Wall Time", "Steps",
        "Final Loss", "dt (s, steady)", "Throughput (steady)", "W&B", "MLflow",
    ]
    results_rows: list[list[str]] = []
    link_refs: list[str] = []

    for row in timings:
        name = row["name"]
        rc = int(row["exit_code"])
        wall = int(row["wall_seconds"])
        logfile = outdir / f"{name}.log"
        teardown = None
        if rc != 0:
            try:
                from ezpz.examples.run_all import _classify_nonzero_exit
                teardown = _classify_nonzero_exit(logfile, rc)
            except ImportError as exc:
                print(f"warning: teardown classifier unavailable ({exc}); leaving {name} as failure", file=sys.stderr)
                teardown = None
            except Exception as exc:  # classifier bug must not kill the report
                print(f"warning: teardown classifier failed for {name}: {exc}", file=sys.stderr)
                teardown = None
        if rc == 0:
            status = "\u2705"
        elif teardown is not None:
            status = f"\u26a0\ufe0f ({rc}, teardown)"
        else:
            status = f"\u274c ({rc})"
        wall_str = _fmt_time(wall)

        wandb_url = _find_wandb_url(logfile)
        mlflow_url = _find_mlflow_url(logfile)
        # Use short reference-style links: [run_id][run_id]
        # with the full URL as a reference definition at the bottom.
        if wandb_url:
            wb_id = wandb_url.rstrip("/").rsplit("/", 1)[-1]
            wandb_cell = f"[{wb_id}][{wb_id}]"
            link_refs.append(f"[{wb_id}]: {wandb_url}")
        else:
            wandb_cell = "\u2014"
        if mlflow_url:
            ml_id = mlflow_url.rstrip("/").rsplit("/", 1)[-1]
            # Shorten to first 8 chars if it's a UUID
            ml_label = ml_id[:8] if len(ml_id) > 12 else ml_id
            mlflow_cell = f"[{ml_label}][{ml_label}]"
            link_refs.append(f"[{ml_label}]: {mlflow_url}")
        else:
            mlflow_cell = "\u2014"

        # Attempt to locate and parse metrics.  Prefer the local
        # metrics/<example>/ dir written by bench-fleet, then the log path
        # (valid on the machine that ran the benchmark), then outputs/.
        example_outdir = _example_metrics_dir(outdir, name, logfile)
        jsonl_path = _find_jsonl(example_outdir) if example_outdir else None
        entries = _parse_jsonl(jsonl_path) if jsonl_path else []

        # Extract values. PERF_DT_KEYS overrides loss-curve dt (e.g. fsdp
        # logs per-epoch `dt`, while the report wants per-step time).
        losses = _extract_first_metric(
            entries, _metric_key_candidates(name, "loss")
        )
        dt_key = PERF_DT_KEYS.get(name)
        if dt_key is not None:
            dts = _extract_metric(entries, dt_key)
        else:
            dts = _extract_first_metric(
                entries, _metric_key_candidates(name, "dt")
            )
        throughputs = _extract_first_metric(
            entries, _metric_key_candidates(name, "throughput")
        )

        final_loss = _fmt(losses[-1]) if losses else "\u2014"
        steady_dt = _summarize_metric(dts)
        steady_tp = _summarize_metric(throughputs)
        num_steps = str(len(entries)) if entries else "\u2014"
        tp_str = f"{steady_tp:.0f} tok/s" if steady_tp is not None else "\u2014"

        results_rows.append([
            name, status, wall_str, num_steps,
            final_loss, _fmt(steady_dt), tp_str, wandb_cell, mlflow_cell,
        ])

    lines += ["## Results", "", *_align_table(results_headers, results_rows)]
    if any("teardown" in row[1] for row in results_rows):
        lines += [
            "",
            "⚠️ `teardown` = training printed its final metrics, then the process aborted in teardown/post-training work (e.g. eval or distributed shutdown) (see ezpz#266). Exit code was preserved in `timings.csv`; an eval that crashed after training shows up here too.",
        ]

    # ── Per-example log paths ────────────────────────────────────────────
    lines += [
        "",
        "## Log Files",
        "",
    ]
    for row in timings:
        name = row["name"]
        logfile = outdir / f"{name}.log"
        lines.append(f"- **{name}**: `{logfile}`")

    # Append link reference definitions at the bottom
    if link_refs:
        lines.append("")
        lines.extend(link_refs)

    lines.append("")
    return "\n".join(lines)


def example_metrics(outdir: Path) -> dict[str, dict[str, Optional[float]]]:
    """Extract per-example summary metrics from a benchmark output dir.

    Reuses the same JSONL discovery/parsing as :func:`generate_report`, so
    metrics line up with the report rows. ``mean_dt``/``throughput_tok_s``/
    ``tflops``/``mfu`` are steady-state medians (post-warmup), not means
    over every record; the key names are retained for API compatibility.
    """
    timings_path = outdir / "timings.csv"
    timings = _read_csv(timings_path) if timings_path.exists() else []
    out: dict[str, dict[str, Optional[float]]] = {}
    for row in timings:
        name = row["name"]
        logfile = outdir / f"{name}.log"
        example_outdir = _example_metrics_dir(outdir, name, logfile)
        jsonl_path = _find_jsonl(example_outdir) if example_outdir else None
        entries = _parse_jsonl(jsonl_path) if jsonl_path else []
        loss_vals = _extract_first_metric(
            entries, _metric_key_candidates(name, "loss")
        )
        dt_key = PERF_DT_KEYS.get(name)
        if dt_key is not None:
            dt_vals = _extract_metric(entries, dt_key)
        else:
            dt_vals = _extract_first_metric(
                entries, _metric_key_candidates(name, "dt")
            )
        tp_vals = _extract_first_metric(
            entries, _metric_key_candidates(name, "throughput")
        )
        tflops = _extract_metric(entries, "tflops") or _extract_metric(
            entries, "train/tflops"
        )
        mfu = _extract_metric(entries, "mfu") or _extract_metric(
            entries, "train/mfu"
        )
        out[name] = {
            "wall_seconds": float(row.get("wall_seconds", 0) or 0),
            "exit_code": float(row.get("exit_code", 0) or 0),
            "steps": float(len(entries)) if entries else None,
            "loss": loss_vals[-1] if loss_vals else None,
            "mean_dt": _summarize_metric(dt_vals),
            "throughput_tok_s": _summarize_metric(tp_vals),
            "tflops": _summarize_metric(tflops),
            "mfu": _summarize_metric(mfu),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a markdown benchmark report from run artifacts.",
        formatter_class=ColorFormatter,
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        required=True,
        help="Path to the benchmark output directory.",
    )
    args = parser.parse_args()

    if not args.outdir.is_dir():
        parser.error(f"Output directory does not exist: {args.outdir}")

    report = generate_report(args.outdir)

    report_path = args.outdir / "report.md"
    report_path.write_text(report, encoding="utf-8")

    # Also print to stdout so it's visible in the job log
    print(report)
    print(f"\nReport written to {report_path}")


if __name__ == "__main__":
    main()
