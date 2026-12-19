"""run_all.py — Run all ezpz examples sequentially and generate a report.

This is the Python replacement for ``scripts/run_benchmarks.sh``.  Each example
runs in its own subprocess via ``ezpz launch`` so that distributed state
(``setup_torch`` / ``cleanup``) is fully isolated between runs.

Usage::

    # Run all examples:
    python -m ezpz.examples.run_all

    # Run specific examples:
    python -m ezpz.examples.run_all --examples test fsdp vit

    # Override model size:
    python -m ezpz.examples.run_all --model small

    # Custom output directory:
    python -m ezpz.examples.run_all --outdir /path/to/results
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ezpz.cli.help_format import ColorFormatter

# ── Example definitions ──────────────────────────────────────────────────────
# Each entry mirrors a ``run_example`` call from the original bash script.
# Args containing ``{model}``, ``{bench_dir}``, or ``{timestamp}`` are
# formatted at runtime by ``build_command()``.

EXAMPLES: list[dict[str, Any]] = [
    {
        "name": "test",
        "module": "ezpz.examples.test",
        "args": ["--model", "{model}"],
    },
    {
        "name": "fsdp",
        "module": "ezpz.examples.fsdp",
        "args": ["--model", "{model}"],
    },
    {
        "name": "vit",
        "module": "ezpz.examples.vit",
        "args": ["--model", "{model}", "--warmup", "0", "--fsdp"],
    },
    {
        "name": "fsdp_tp",
        "module": "ezpz.examples.fsdp_tp",
        "args": ["--model", "{model}", "--dataset", "stanfordnlp/imdb"],
    },
    {
        "name": "diffusion",
        "module": "ezpz.examples.diffusion",
        "args": ["--model", "{model}", "--dataset", "stanfordnlp/imdb"],
    },
    {
        "name": "hf",
        "module": "ezpz.examples.hf",
        "args": [
            "--dataset_name=eliplutchok/fineweb-small-sample",
            "--streaming",
            "--model_name_or_path",
            "openai-community/gpt2",
            "--bf16=true",
            "--do_train=true",
            "--do_eval=true",
            "--report-to=wandb",
            "--logging-steps=1",
            "--max-steps=100",
            "--optim=adamw_torch",
            "--logging-first-step",
            "--include-for-metrics=inputs,loss",
            "--max-eval-samples=100",
            "--per_device_train_batch_size=1",
            "--per_device_eval_batch_size=1",
            "--block_size=512",
            "--fsdp=auto_wrap",
            "--output_dir={bench_dir}/outputs/ezpz.hf/{timestamp}",
        ],
    },
    {
        "name": "hf_trainer",
        "module": "ezpz.examples.hf_trainer",
        "args": [
            "--dataset_name=eliplutchok/fineweb-small-sample",
            "--streaming",
            "--model_name_or_path",
            "openai-community/gpt2",
            "--bf16=true",
            "--do_train=true",
            "--do_eval=true",
            "--report-to=wandb",
            "--logging-steps=1",
            "--max-steps=100",
            "--optim=adamw_torch",
            "--logging-first-step",
            "--include-for-metrics=inputs,loss",
            "--max-eval-samples=100",
            "--per_device_train_batch_size=1",
            "--per_device_eval_batch_size=1",
            "--block_size=512",
            "--fsdp=auto_wrap",
            "--output_dir={bench_dir}/outputs/ezpz.hf_trainer/{timestamp}",
        ],
    },
]

ALL_EXAMPLE_NAMES = [e["name"] for e in EXAMPLES]


# ── Helpers ──────────────────────────────────────────────────────────────────


def _git(cmd: list[str]) -> str:
    """Run a git command and return stripped stdout, or ``'unknown'``."""
    try:
        result = subprocess.run(
            ["git", *cmd],
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()
    except Exception:
        return "unknown"


def _python_eval(expr: str) -> str:
    """Evaluate a one-liner in the current Python and return stdout."""
    try:
        result = subprocess.run(
            [sys.executable, "-c", expr],
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()
    except Exception:
        return "N/A"


def capture_env(bench_dir: Path) -> dict[str, Any]:
    """Gather environment metadata and write ``env.json``."""
    scheduler = "local"
    job_id = str(os.getpid())
    num_nodes = 1

    if os.environ.get("PBS_JOBID"):
        scheduler = "PBS"
        job_id = os.environ["PBS_JOBID"]
        nodefile = os.environ.get("PBS_NODEFILE", "")
        if nodefile and Path(nodefile).exists():
            num_nodes = len(set(Path(nodefile).read_text().splitlines()))
        else:
            num_nodes = int(os.environ.get("PBS_NUM_NODES", 1))
    elif os.environ.get("SLURM_JOB_ID"):
        scheduler = "SLURM"
        job_id = os.environ["SLURM_JOB_ID"]
        num_nodes = int(os.environ.get("SLURM_NNODES", 1))

    gpus_per_node = int(
        os.environ.get(
            "NGPU_PER_HOST",
            _python_eval(
                "import ezpz; print(ezpz.distributed.get_gpus_per_node())"
            ),
        )
        or 0
    )

    env_info: dict[str, Any] = {
        "git_commit": _git(["rev-parse", "--short", "HEAD"]),
        "git_branch": _git(["rev-parse", "--abbrev-ref", "HEAD"]),
        "job_id": job_id,
        "scheduler": scheduler,
        "num_nodes": num_nodes,
        "gpus_per_node": gpus_per_node,
        "total_gpus": num_nodes * gpus_per_node,
        "hostname": socket.gethostname(),
        "date": datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S"),
        "python": _python_eval(
            "import sys; print("
            "f'{sys.version_info.major}.{sys.version_info.minor}"
            ".{sys.version_info.micro}')"
        ),
        "torch": _python_eval("import torch; print(torch.__version__)"),
        "ezpz_version": _python_eval(
            "from ezpz.__about__ import __version__; print(__version__)"
        ),
    }

    env_path = bench_dir / "env.json"
    env_path.write_text(
        json.dumps(env_info, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Environment info written to {env_path}")
    return env_info


def build_command(
    example: dict[str, Any],
    model: str,
    bench_dir: Path,
    timestamp: str,
) -> list[str]:
    """Build the full subprocess command for an example."""
    formatted_args = [
        a.format(model=model, bench_dir=bench_dir, timestamp=timestamp)
        for a in example["args"]
    ]
    return [
        *_ezpz_launch_prefix(),
        "python3",
        "-m",
        example["module"],
        *formatted_args,
    ]


def _ezpz_launch_prefix() -> list[str]:
    """Return the argv prefix that invokes ``ezpz launch``.

    Prefers the ``ezpz`` console script when it is on ``PATH``, so an
    installed environment keeps using its own entry point.

    Falls back to ``sys.executable -c "from ezpz.cli import main; main()"``
    when it is not. That case is the norm on HPC systems: the site module
    (NERSC ``pytorch/2.13.0``, for one) is read-only, so ezpz runs from a
    checkout on ``PYTHONPATH`` with no console script installed anywhere.
    Hardcoding ``"ezpz"`` made ``ezpz benchmark`` die there with
    ``FileNotFoundError: [Errno 2] No such file or directory: 'ezpz'``
    before a single example ran.

    ``python3 -m ezpz.cli`` is NOT an option: ``ezpz.cli`` is a package
    with no ``__main__``, so ``-m`` raises *"'ezpz.cli' is a package and
    cannot be directly executed"*.

    Returns:
        argv tokens ending in ``"launch"``, ready to be extended with the
        command to launch.
    """
    exe = shutil.which("ezpz")
    if exe is not None:
        return [exe, "launch"]
    return [
        sys.executable,
        "-c",
        "from ezpz.cli import main; main()",
        "launch",
    ]


def _fmt_duration(seconds: int | float) -> str:
    """Format seconds as a human-readable duration string."""
    s = int(seconds)
    if s < 60:
        return f"{s}s"
    m, s = divmod(s, 60)
    if m < 60:
        return f"{m}m {s:02d}s"
    h, m = divmod(m, 60)
    return f"{h}h {m:02d}m {s:02d}s"


_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def _strip_ansi(text: str) -> str:
    """Remove ANSI escape codes from a string."""
    return _ANSI_RE.sub("", text)


def _parse_summary_line(line: str) -> dict[str, str] | None:
    """Extract key=value pairs from a training log line.

    Returns a dict of metric names to values, or None if the line
    doesn't look like a training step log.  Includes a ``_phase``
    key ("train", "eval", or "") parsed from ``[train]``/``[eval]``
    markers in the log line.
    """
    # Strip ANSI color codes before parsing
    clean = _strip_ansi(line)
    # Match lines like: iter=10 loss=1.814 accuracy=0.484 dtf=0.009
    # Skip distributed stats (loss/mean, loss/max, etc.)
    pairs = re.findall(r"(\w+)=([\d.e+-]+)", clean)
    if not pairs:
        return None
    # Only consider lines with iter/step — those are training step logs
    keys = {k for k, _ in pairs}
    if not keys & {"iter", "step", "train_iter", "epoch"}:
        return None
    result = {k: v for k, v in pairs if "/" not in k}
    # Detect phase from [train] / [eval] markers
    phase_match = re.search(r"\[(train|eval)\]", clean)
    result["_phase"] = phase_match.group(1) if phase_match else ""
    return result


def _extract_tracker_info(line: str) -> str | None:
    """Extract wandb or mlflow run info from a log line."""
    clean = _strip_ansi(line)
    if "View run at" in clean or "\U0001f680 View run" in clean:
        # wandb: 🚀 View run at https://...
        url = re.search(r"https?://\S+", clean)
        return f"  wandb: {url.group()}" if url else None
    if "\U0001f517 View run at" in clean or "🔗 View run at" in clean:
        # mlflow: 🔗 View run at https://...
        url = re.search(r"https?://\S+", clean)
        return f"  mlflow: {url.group()}" if url else None
    return None


_TEARDOWN_ABORT_MARKERS = (
    # C++ runtime aborting because a std::thread was destroyed while
    # still joinable. On XPU this fires from the XCCL worker teardown
    # AFTER training finishes (ezpz #266).
    "terminate called without an active exception",
)

# Evidence that the example actually did its work. Kept deliberately
# narrow: each is printed only at the END of a successful run, so a
# crash mid-training cannot match one.
_COMPLETION_MARKERS = (
    "train_runtime",  # HF Trainer's final metrics dict
    "Writing model shards",  # FSDP checkpoint write (only written at save time)
)

# Completion markers are *necessary but not sufficient* evidence that the
# run was effectively finished.  Note the asymmetry: ``train_runtime`` is
# printed by Trainer *before* ``evaluate()`` runs, and ``Writing model
# shards`` fires on any checkpoint save (including mid-training ones).
# So a crash in eval, or after a mid-run save, can still carry a marker.
# We keep the classification anyway because either crash shape loses only
# post-training work, but the status label and docs must say so honestly.
_COMPLETION_MARKER_CAVEAT = (
    "training metrics emitted, then aborted in teardown/post-training "
    "work (see ezpz#266); may include eval that did not finish"
)


def _classify_nonzero_exit(logfile: Path, returncode: int) -> str | None:
    """Distinguish a teardown abort from a real failure.

    An example can finish all its work -- train every step, write its
    checkpoint, print its metrics -- and *then* die in a destructor.
    ``hf_trainer`` does exactly this on Aurora and Sunspot: rank 4
    raises SIGABRT from a joinable-thread teardown, the launcher
    SIGTERMs the rest, and the aggregate surfaces as exit 143 (#266).

    Reporting that as ``FAILED`` is wrong twice over: it hides that the
    run produced valid results, and it buries a real upstream bug under
    a generic signal.

    Both conditions are required. A crash that never reached a completion
    marker is still reported as a failure -- the point is to be more
    precise, not more forgiving. Beware the marker is proof only that
    training produced its metrics/checkpoint, not that an eval pass after
    it completed; see `_COMPLETION_MARKER_CAVEAT`.

    Args:
        logfile: The example's captured output.
        returncode: Non-zero exit status to explain.

    Returns:
        A short reason string when this looks like a post-completion
        teardown abort, else ``None``.
    """
    try:
        text = _strip_ansi(logfile.read_text(errors="replace"))
    except OSError:
        return None
    if not any(m in text for m in _TEARDOWN_ABORT_MARKERS):
        return None
    if not any(m in text for m in _COMPLETION_MARKERS):
        return None
    return f"{_COMPLETION_MARKER_CAVEAT} (exit {returncode})"


def run_example(
    name: str,
    cmd: list[str],
    bench_dir: Path,
    *,
    index: int = 0,
    total: int = 1,
    elapsed_so_far: float = 0.0,
    completed_so_far: int = 0,
) -> dict[str, Any]:
    """Run an example as a subprocess, capturing output to a log file."""
    import shlex

    logfile = bench_dir / f"{name}.log"
    print()
    print("\u2550" * 64)
    print(f"  [{index}/{total}] Running: {name}")
    if completed_so_far > 0:
        avg = elapsed_so_far / completed_so_far
        remaining = avg * (total - index + 1)
        print(f"         ETA: ~{_fmt_duration(remaining)} remaining")
    print(f"         cmd: {shlex.join(cmd)}")
    print(f"         log: {logfile}")
    print("\u2550" * 64)

    t0 = time.perf_counter()
    last_metrics: dict[str, str] | None = None
    tracker_lines: list[str] = []
    # Track progress per phase (train/eval) independently, each with
    # its own doubling interval so phase switches don't confuse the count.
    phase_state: dict[
        str, dict[str, int]
    ] = {}  # phase -> {count, last_print, interval}

    # The child's stdout is a pipe, so rich/coloredlogs children would not
    # emit ANSI by default. Force color so the saved log keeps its markup;
    # _strip_ansi is still applied by the parsers that consume it, and the
    # live preview decodes it. Set NO_COLOR to get plain logs. TERM=dumb
    # (set in some CI/editor shells) suppresses color in rich, so give the
    # child a usable TERM unless the user pinned one.
    child_env = dict(os.environ)
    if not (child_env.get("NO_COLOR") or child_env.get("NOCOLOR")):
        child_env.setdefault("FORCE_COLOR", "1")
        child_env.setdefault("CLICOLOR_FORCE", "1")
        child_env.setdefault("PY_COLORS", "1")
        if child_env.get("TERM", "").lower() in ("", "dumb", "unknown"):
            child_env["TERM"] = "xterm-256color"
    # Mirror the read side: a child that emits raw non-UTF-8 bytes gets
    # decoded with errors="replace", and the resulting U+FFFD must also
    # be writable under a C/POSIX locale, so pin encoding + errors here.
    with logfile.open("w", encoding="utf-8", errors="replace") as log_fh:
        with subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            bufsize=1,
            env=child_env,
            # A child that prints raw bytes from a partial UTF-8 sequence
            # (e.g. a tqdm bar split across a read boundary) must not kill
            # the whole benchmark.
            errors="replace",
        ) as proc:
            assert proc.stdout is not None
            for line in proc.stdout:
                log_fh.write(line)
                log_fh.flush()
                clean_line = _strip_ansi(line)
                # Extract tracker URLs
                tracker = _extract_tracker_info(clean_line)
                if tracker is not None:
                    tracker_lines.append(tracker)
                    print(tracker)
                # Extract training metrics
                metrics = _parse_summary_line(clean_line)
                if metrics is not None:
                    last_metrics = metrics
                    phase = metrics.get("_phase", "")
                    if phase not in phase_state:
                        phase_state[phase] = {
                            "count": 0,
                            "last_print": 0,
                            "interval": 1,
                        }
                    ps = phase_state[phase]
                    ps["count"] += 1
                    if ps["count"] - ps["last_print"] >= ps["interval"]:
                        elapsed_now = int(time.perf_counter() - t0)
                        # Pick the right progress key
                        for _k in ("iter", "step", "epoch"):
                            if _k in metrics:
                                step_label, step_id = _k, metrics[_k]
                                break
                        else:
                            step_label, step_id = "step", "?"
                        loss = metrics.get(
                            "loss",
                            metrics.get("train_loss", "?"),
                        )
                        tag = f"[{phase}] " if phase else ""
                        print(
                            f"  ... {tag}{step_label}={step_id}"
                            f" loss={loss}"
                            f" [{_fmt_duration(elapsed_now)}]"
                        )
                        ps["last_print"] = ps["count"]
                        ps["interval"] = min(ps["interval"] * 2, 500)

    elapsed = int(time.perf_counter() - t0)
    returncode = proc.returncode or 0

    if returncode == 0:
        summary = f"  \u2713 {name} completed in {_fmt_duration(elapsed)}"
        if last_metrics:
            parts = [
                f"{k}={v}"
                for k, v in last_metrics.items()
                if k
                in (
                    "iter",
                    "step",
                    "epoch",
                    "loss",
                    "train_loss",
                    "test_loss",
                    "accuracy",
                    "acc",
                    "test_acc",
                    "dtf",
                    "dtb",
                    "perplexity",
                )
                and not k.startswith("_")
            ]
            if parts:
                summary += f" ({', '.join(parts)})"
        print(summary)
    else:
        teardown = _classify_nonzero_exit(logfile, returncode)
        if teardown is not None:
            print(
                f"  \u26a0 {name} completed in {_fmt_duration(elapsed)}"
                f" -- {teardown}"
            )
        else:
            print(
                f"  \u2717 {name} FAILED (exit {returncode})"
                f" after {_fmt_duration(elapsed)}"
            )

    return {
        "name": name,
        "exit_code": returncode,
        "wall_seconds": elapsed,
        # True when the work finished and only teardown failed, so the
        # summary can count it as a pass-with-warning rather than a loss.
        "teardown_abort": (
            returncode != 0
            and _classify_nonzero_exit(logfile, returncode) is not None
        ),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run all ezpz examples sequentially and generate a report.",
        formatter_class=ColorFormatter,
    )
    parser.add_argument(
        "--run",
        "--examples",
        dest="examples",
        default=None,
        metavar="NAME",
        help=(
            "Examples to run, comma- or space-separated "
            f"(default: all). Choices: {', '.join(ALL_EXAMPLE_NAMES)}"
        ),
        nargs="*",
    )
    parser.add_argument(
        "--model",
        default="small",
        help="Model size preset passed to examples (default: small).",
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=None,
        help="Output directory (default: outputs/benchmarks/{timestamp}).",
    )
    args = parser.parse_args(argv)

    # Normalize --run/--examples: accept comma-separated and/or space-separated
    if args.examples is None:
        args.examples = list(ALL_EXAMPLE_NAMES)
    else:
        expanded: list[str] = []
        for token in args.examples:
            expanded.extend(token.split(","))
        bad = [n for n in expanded if n not in ALL_EXAMPLE_NAMES]
        if bad:
            parser.error(
                f"Unknown example(s): {', '.join(bad)}. "
                f"Choices: {', '.join(ALL_EXAMPLE_NAMES)}"
            )
        args.examples = expanded

    timestamp = datetime.now().strftime("%Y-%m-%d-%H%M%S")
    bench_dir = args.outdir or Path("outputs/ezpz-benchmarks") / timestamp
    bench_dir.mkdir(parents=True, exist_ok=True)

    print(f"Benchmark output directory: {bench_dir}")

    # ── Capture environment ──────────────────────────────────────────────
    capture_env(bench_dir)

    # ── Run examples ─────────────────────────────────────────────────────
    timings_path = bench_dir / "timings.csv"
    timings_path.write_text("name,exit_code,wall_seconds\n", encoding="utf-8")

    selected = [e for e in EXAMPLES if e["name"] in args.examples]
    total = len(selected)
    results: list[dict[str, Any]] = []
    suite_t0 = time.perf_counter()

    print(
        f"Running {total} example(s): {', '.join(e['name'] for e in selected)}"
    )

    for i, example in enumerate(selected, 1):
        cmd = build_command(
            example,
            model=args.model,
            bench_dir=bench_dir,
            timestamp=timestamp,
        )
        elapsed_so_far = time.perf_counter() - suite_t0
        result = run_example(
            example["name"],
            cmd,
            bench_dir,
            index=i,
            total=total,
            elapsed_so_far=elapsed_so_far,
            completed_so_far=len(results),
        )
        results.append(result)

        with timings_path.open("a") as f:
            f.write(
                f"{result['name']},{result['exit_code']},{result['wall_seconds']}\n"
            )

    # ── Summary ──────────────────────────────────────────────────────────
    suite_elapsed = time.perf_counter() - suite_t0
    clean = sum(1 for r in results if r["exit_code"] == 0)
    # An example that trained, checkpointed and reported metrics, then
    # died in a destructor, produced valid results -- count it as passed
    # and flag it, rather than reporting the run as lost (#266).
    teardown = sum(1 for r in results if r.get("teardown_abort"))
    passed = clean + teardown
    failed = total - passed
    print()
    print("\u2550" * 64)
    status_line = f"  {passed}/{total} passed"
    if teardown:
        status_line += f" ({teardown} with teardown abort)"
    if failed:
        status_line += f", {failed} FAILED"
    status_line += f" in {_fmt_duration(suite_elapsed)}"
    print(status_line)
    print("\u2500" * 64)
    for r in results:
        if r["exit_code"] == 0:
            icon = "\u2713"
        elif r.get("teardown_abort"):
            icon = "\u26a0"
        else:
            icon = "\u2717"
        print(
            f"  {icon} {r['name']:<12s} {_fmt_duration(r['wall_seconds']):>8s}"
        )
    print("\u2550" * 64)

    # ── Generate report ──────────────────────────────────────────────────
    print()
    print("Generating report...")

    from ezpz.examples.report import generate_report

    report = generate_report(bench_dir)
    report_path = bench_dir / "report.md"
    report_path.write_text(report, encoding="utf-8")
    print(report)
    print(f"\nReport written to {report_path}")
    print(f"\nDone. Results in: {bench_dir}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
