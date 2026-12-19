"""``ezpz bench-fleet`` — submit the full ``ezpz benchmark`` suite across ALCF.

Builds a wheel from the current checkout, stages it on Aurora, Sunspot,
Polaris and/or Sirius, submits a PBS job per host that runs ``ezpz
benchmark`` there, optionally waits for completion, and fetches the
per-example ``timings.csv`` / ``report.md`` back into
``.bench-fleet/<run-id>/<host>/``.

The whole point is regression testing ezpz itself: the remote job installs
the wheel with ``--no-deps --force-reinstall`` on top of the site stack, so
the exact code in the current tree is what runs on 12-PVC and A100 nodes.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import click

from ezpz.bench_profiles import FLEET_HOSTS
from ezpz import bench_fleet as bf
from ezpz import bench_fleet_render as render


def _emit_fleet_report(fleet) -> None:
    if render.plain_output():
        click.echo("\n" + bf.format_report(fleet))
    else:
        render.print_fleet_report(fleet)


def _emit_metrics(out_root, hosts) -> None:
    if render.plain_output():
        click.echo("\n## Performance metrics\n")
        click.echo(bf.metrics_report(out_root, hosts=hosts), nl=False)
        return
    rows = bf.metrics_rows(out_root, hosts=hosts)
    if not rows:
        click.echo("\n## Performance metrics\n\nno metrics collected")
        return
    click.echo()
    render.print_metrics(rows)

_STATE = "state.json"


def _state_path(out_root: Path) -> Path:
    return out_root / _STATE


def _write_state(out_root: Path, run_id: str, fleet) -> None:
    out_root.mkdir(parents=True, exist_ok=True)
    data = {
        "run_id": run_id,
        "hosts": {
            r.host: {
                "job_id": r.job_id,
                "workdir": r.workdir,
                "status": r.status,
                "exit_code": r.exit_code,
                "error": r.error,
                "wandb_urls": list(getattr(r, "wandb_urls", ()) or ()),
            }
            for r in fleet.results
        },
    }
    _state_path(out_root).write_text(
        json.dumps(data, indent=2) + "\n", encoding="utf-8"
    )


def _read_state(out_root: Path) -> dict:
    return json.loads(_state_path(out_root).read_text(encoding="utf-8"))


def _state_writer(out_root: Path | None):
    """Persist state as soon as each host is submitted (recoverable collect)."""

    def _write(fleet) -> None:
        target = out_root or (Path.cwd() / ".bench-fleet" / fleet.run_id)
        _write_state(target, fleet.run_id, fleet)

    return _write


def _latest_run() -> Path | None:
    base = Path.cwd() / ".bench-fleet"
    if not base.is_dir():
        return None
    runs = sorted(
        (p for p in base.iterdir() if (p / _STATE).is_file()),
        key=lambda p: p.stat().st_mtime,
    )
    return runs[-1] if runs else None


def _validate_run_id(run_id: str | None) -> None:
    if run_id is None:
        return
    try:
        bf.validate_run_id(run_id)
    except ValueError as exc:
        raise click.UsageError(str(exc)) from exc


def _normalize_examples(examples: str | None) -> str | None:
    """Normalize a comma/space-separated example list to ``a,b,c``."""
    if not examples:
        return None
    tokens = [t for t in re.split(r"[\s,]+", examples) if t]
    return ",".join(tokens) if tokens else None


def _resolve_hosts(hosts: tuple[str, ...]) -> list[str]:
    if not hosts:
        return list(FLEET_HOSTS)
    unknown = [h for h in hosts if h.lower() not in FLEET_HOSTS]
    if unknown:
        raise click.UsageError(
            f"unknown host(s) {', '.join(unknown)}; known: {', '.join(FLEET_HOSTS)}"
        )
    return [h.lower() for h in hosts]


def _overrides(
    nodes, queue, account, walltime, filesystems, workdir_root
) -> dict[str, dict] | None:
    common: dict[str, object] = {}
    if nodes is not None:
        common["nodes"] = nodes
    if queue is not None:
        common["queue"] = queue
    if account is not None:
        common["account"] = account
    if walltime is not None:
        common["walltime"] = walltime
    if filesystems is not None:
        common["filesystems"] = filesystems
    if workdir_root is not None:
        common["workdir_root"] = workdir_root
    if not common:
        return None
    return {h: dict(common) for h in FLEET_HOSTS}


@click.group(
    invoke_without_command=True,
    context_settings={"help_option_names": ["-h", "--help"]},
)
@click.pass_context
def bench_fleet_cmd(ctx: click.Context) -> None:
    """Run the full ``ezpz benchmark`` suite across ALCF machines."""
    if ctx.invoked_subcommand is None:
        ctx.invoke(run_cmd)


_common_options = [
    click.argument("hosts", nargs=-1),
    click.option(
        "--examples",
        "examples",
        default=None,
        metavar="NAMES",
        help="Comma/space separated examples for `ezpz benchmark --run` (default: all).",
    ),
    click.option(
        "--out-root",
        type=click.Path(file_okay=False, path_type=Path),
        default=None,
        help="Local dir for logs/state (default: ./.bench-fleet/<run-id>).",
    ),
    click.option(
        "--workdir-root",
        default=None,
        metavar="PATH",
        help="Remote parent for bench dirs on every host (default: per-host scratch).",
    ),
    click.option(
        "--nodes",
        type=int,
        default=None,
        help="Override node count on every host.",
    ),
    click.option(
        "--queue", default=None, help="Override PBS queue on every host."
    ),
    click.option(
        "--account", default=None, help="Override PBS account on every host."
    ),
    click.option(
        "--walltime",
        default=None,
        help="Override walltime (HH:MM:SS) on every host.",
    ),
    click.option(
        "--filesystems",
        default=None,
        help="Override PBS filesystems= on every host.",
    ),
    click.option(
        "--qsub-retries",
        type=int,
        default=20,
        show_default=True,
        help="Retries when PBS rejects qsub for the per-user queued-job "
        "limit (0 disables).",
    ),
    click.option(
        "--qsub-retry-interval",
        type=float,
        default=30.0,
        show_default=True,
        help="Base seconds between qsub queue-limit retries (linear backoff).",
    ),
    click.option(
        "--run-id",
        default=None,
        help="Name for this run (default: timestamp).",
    ),
    click.option(
        "--model",
        default=None,
        metavar="SIZE",
        help="Model size preset passed to `ezpz benchmark --model` "
        "(default: benchmark's own default).",
    ),
]


def _add_common(fn):
    for opt in reversed(_common_options):
        fn = opt(fn)
    return fn


@bench_fleet_cmd.command(name="run")
@_add_common
@click.option(
    "--show-logs/--no-logs",
    "show_logs",
    default=True,
    show_default=True,
    help="While waiting, tail the newest per-example log from each host "
    "and show it under the status table. Disable on slow links.",
)
@click.option(
    "--wait/--no-wait",
    default=True,
    help="Wait for jobs to finish, then collect results (default: wait).",
)
@click.option(
    "--poll-interval",
    type=float,
    default=30.0,
    help="Seconds between qstat polls.",
)
@click.option(
    "--timeout",
    type=float,
    default=7200.0,
    help="Max seconds to wait per host (0 = single check, no waiting; <0 = wait forever).",
)
@click.option(
    "--dry-run",
    is_flag=True,
    help="Print the job scripts without submitting anything.",
)
def run_cmd(
    hosts,
    examples,
    out_root,
    workdir_root,
    nodes,
    queue,
    account,
    walltime,
    filesystems,
    run_id,
    show_logs,
    wait,
    poll_interval,
    timeout,
    dry_run,
    model,
    qsub_retries,
    qsub_retry_interval,
) -> None:
    """Build a wheel, submit the benchmark to each host, collect results."""
    _validate_run_id(run_id)
    host_list = _resolve_hosts(hosts)
    overrides = _overrides(
        nodes, queue, account, walltime, filesystems, workdir_root
    )
    run_examples = _normalize_examples(examples)
    fleet = bf.run_fleet(
        host_list,
        run_id=run_id,
        run_examples=run_examples,
        out_root=out_root,
        overrides=overrides,
        wait=wait,
        poll_interval=poll_interval,
        timeout=timeout,
        dry_run=dry_run,
        model=model,
        on_submit=None if dry_run else _state_writer(out_root),
        show_logs=show_logs,
        qsub_retries=qsub_retries,
        qsub_retry_interval=qsub_retry_interval,
    )
    out_root = out_root or (Path.cwd() / ".bench-fleet" / fleet.run_id)
    fleet_hosts = [r.host for r in fleet.results]
    if not dry_run:
        _write_state(out_root, fleet.run_id, fleet)
    report = bf.format_report(fleet)
    _emit_fleet_report(fleet)
    if not dry_run:
        report_path = out_root / "report.md"
        report_path.write_text(report + "\n", encoding="utf-8")
        click.echo(f"report:  {report_path}")
        state_path = _state_path(out_root)
        click.echo(f"state:   {state_path}")
        click.echo(
            f"collect: ezpz bench-fleet collect --out-root {out_root}"
        )
        if wait and any(
            (out_root / h / bf.METRICS_DIR).is_dir() for h in fleet_hosts
        ):
            _emit_metrics(out_root, fleet_hosts)
    if dry_run:
        return
    if wait:
        if not fleet.ok:
            raise SystemExit(1)
    elif any(r.status in {"failed", "unreachable"} for r in fleet.results):
        raise SystemExit(1)


@bench_fleet_cmd.command(name="submit")
@_add_common
@click.option(
    "--dry-run",
    is_flag=True,
    help="Print the job scripts without submitting anything.",
)
def submit_cmd(
    hosts,
    examples,
    out_root,
    workdir_root,
    nodes,
    queue,
    account,
    walltime,
    filesystems,
    run_id,
    dry_run,
    model,
    qsub_retries,
    qsub_retry_interval,
) -> None:
    """Submit without waiting. Prints job ids; collect with `bench-fleet collect`."""
    _validate_run_id(run_id)
    host_list = _resolve_hosts(hosts)
    overrides = _overrides(
        nodes, queue, account, walltime, filesystems, workdir_root
    )
    run_examples = _normalize_examples(examples)
    fleet = bf.run_fleet(
        host_list,
        run_id=run_id,
        run_examples=run_examples,
        out_root=out_root,
        overrides=overrides,
        wait=False,
        dry_run=dry_run,
        model=model,
        on_submit=None if dry_run else _state_writer(out_root),
        qsub_retries=qsub_retries,
        qsub_retry_interval=qsub_retry_interval,
    )
    out_root = out_root or (Path.cwd() / ".bench-fleet" / fleet.run_id)
    if not dry_run:
        click.echo(f"\nstate: {_state_path(out_root)}")
    if render.plain_output():
        click.echo(fleet.summary())
    else:
        render.print_fleet_report(fleet)
    if not dry_run and any(
        r.status in {"failed", "unreachable"} for r in fleet.results
    ):
        raise SystemExit(1)


@bench_fleet_cmd.command(name="collect")
@click.option(
    "--out-root",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=None,
    help="Run dir containing state.json (default: latest ./.bench-fleet/*).",
)
@click.option(
    "--format",
    "fmt",
    type=click.Choice(["report", "metrics", "both"], case_sensitive=False),
    default="both",
    show_default=True,
    help="What to print: status report, performance metrics, or both.",
)
@click.option(
    "--metrics-out",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Also write the performance table to this file (for docs include).",
)
@click.option(
    "--timeout",
    type=float,
    default=0.0,
    help="Seconds to wait for unfinished jobs (0 = don't wait).",
)
def collect_cmd(out_root, timeout, fmt, metrics_out) -> None:
    """Fetch logs/timings for a previously submitted run and print the report."""
    out_root = out_root or _latest_run()
    if out_root is None:
        raise click.UsageError(
            "no previous run found under ./.bench-fleet; pass --out-root"
        )
    state = _read_state(out_root)
    run_id = state["run_id"]
    hosts = list(state["hosts"])
    job_ids = {
        h: v["job_id"] for h, v in state["hosts"].items() if v.get("job_id")
    }
    workdirs = {h: v["workdir"] for h, v in state["hosts"].items()}
    fleet = bf.collect_fleet(
        hosts,
        run_id=run_id,
        workdir_root=workdirs,
        out_root=out_root,
        job_ids=job_ids,
        poll_timeout=timeout,
    )
    # Hosts that never got a job id keep the submission failure recorded in
    # state.json; without this, collect would relabel them `pending` and
    # blank the report.
    for r in fleet.results:
        prior = state["hosts"].get(r.host) or {}
        if not getattr(r, "wandb_urls", None):
            if prior.get("wandb_urls"):
                r.wandb_urls = list(prior["wandb_urls"])
        if r.job_id:
            continue
        if prior.get("status") in {"failed", "unreachable", "skipped"}:
            r.status = prior["status"]
            r.error = prior.get("error") or r.error
            r.exit_code = prior.get("exit_code")
    _write_state(out_root, run_id, fleet)
    report = bf.format_report(fleet)
    if fmt in {"report", "both"}:
        _emit_fleet_report(fleet)
    (out_root / "report.md").write_text(report + "\n", encoding="utf-8")
    if fmt in {"metrics", "both"}:
        if fmt == "metrics" and render.plain_output():
            click.echo(bf.metrics_report(out_root, hosts=hosts), nl=False)
        else:
            _emit_metrics(out_root, hosts)
        if metrics_out:
            metrics_out.write_text(
                bf.metrics_report(out_root, hosts=hosts), encoding="utf-8"
            )
    if not fleet.ok:
        raise SystemExit(1)


@bench_fleet_cmd.command(name="hosts")
def hosts_cmd() -> None:
    """Show the built-in per-host profiles (queue, account, walltime, notes)."""
    if render.plain_output():
        click.echo(bf.host_table())
    else:
        render.console().print(render.hosts_table())
    click.echo(
        "\nOverride any of these via: ezpz bench-fleet run --queue ... --account ... --nodes N --walltime HH:MM:SS --filesystems ..."
    )
