"""Rich renderers for ``ezpz bench-fleet`` console output.

Plain-text artifacts (``report.md``, ``--metrics-out``) stay unchanged;
these renderers only affect what lands on the terminal. When stdout is not
a TTY, or ``EZPZ_NO_RICH`` is set, callers fall back to the plain-text
renderers so piped output stays greppable.
"""

from __future__ import annotations

import csv
import io
import os
import sys
from pathlib import Path  # noqa: F401  (re-exported for type hints in callers)

from rich import box
from rich.console import Console, Group
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from ezpz import bench_fleet as bf

__all__ = [
    "console",
    "plain_output",
    "format_fleet_report",
    "format_metrics",
    "hosts_table",
    "print_fleet_report",
    "print_metrics",
    "print_progress",
]


def plain_output(stream=None) -> bool:
    """True when rich output should be skipped (piped output or opt-out)."""
    stream = stream if stream is not None else sys.stdout
    if os.environ.get("EZPZ_NO_RICH"):
        return True
    return not getattr(stream, "isatty", lambda: False)()


def console(file=None, **kwargs) -> Console:
    return Console(file=file, highlight=False, **kwargs)


def _num(value: float | None, fmt: str):
    if value is None:
        return Text("—", style="dim")
    return format(value, fmt)


def _status_text(status: str) -> Text:
    style = {
        "done": "green",
        "failed": "red",
        "unreachable": "red",
        "running": "yellow",
        "submitted": "cyan",
        "skipped": "dim",
        "pending": "dim",
    }.get(status, "white")
    return Text(status, style=style)


def _exit_text(code: int | None) -> Text:
    if code is None:
        return Text("—", style="dim")
    return Text(str(code), style="green" if code == 0 else "red")


def _overall(fleet: bf.FleetResult) -> Text:
    verdict = bf.overall_verdict(fleet)
    style = {
        "PASS": "bold green",
        "FAIL": "bold red",
        "PENDING": "bold yellow",
        "DRY RUN": "bold cyan",
    }.get(verdict, "bold")
    label = "PENDING (jobs still running)" if verdict == "PENDING" else verdict
    return Text(f"OVERALL: {label}", style=style)


_EMPTY = Text("")


def _summary_table(fleet: bf.FleetResult) -> Table:
    table = Table(
        title=f"ezpz bench-fleet {fleet.run_id}",
        box=box.SIMPLE_HEAD,
        header_style="bold",
        title_style="bold cyan",
        pad_edge=False,
    )
    table.add_column("host", style="bold")
    table.add_column("status")
    table.add_column("exit", justify="right")
    table.add_column("bench dir", overflow="fold")
    for res in fleet.results:
        table.add_row(
            res.host,
            _status_text(res.status),
            _exit_text(res.exit_code),
            Text(res.bench_dir or "-", overflow="fold"),
        )
    return table


def _timings_table(host: str, timings_csv: str) -> Table:
    table = Table(
        title=f"{host} — timings.csv",
        box=box.SIMPLE_HEAD,
        header_style="bold",
        title_style="bold cyan",
        pad_edge=False,
    )
    table.add_column("example", style="bold")
    table.add_column("exit", justify="right")
    table.add_column("wall (s)", justify="right")
    rows = (
        list(csv.DictReader(io.StringIO(timings_csv.strip())))
        if timings_csv.strip()
        else []
    )
    for row in rows:
        try:
            code: int | None = int(row.get("exit_code") or 0)
        except ValueError:
            code = None
        table.add_row(
            escape(str(row.get("name", "?"))),
            _exit_text(code),
            escape(str(row.get("wall_seconds", ""))),
        )
    return table


def format_fleet_report(fleet: bf.FleetResult) -> Group:
    parts: list = [_summary_table(fleet), _EMPTY]
    for res in fleet.results:
        if res.timings_csv:
            parts.append(_timings_table(res.host, res.timings_csv))
            parts.append(_EMPTY)
        if res.error:
            parts.append(
                Panel(
                    escape(res.error),
                    title=f"{res.host} — error",
                    border_style="red",
                    expand=False,
                )
            )
            parts.append(_EMPTY)
    parts.append(_overall(fleet))
    return Group(*parts)


def print_fleet_report(fleet: bf.FleetResult, *, file=None) -> None:
    console(file=file).print(format_fleet_report(fleet))


def format_metrics(rows: list[bf.MetricsRow]) -> Table:
    table = Table(
        title="Performance metrics",
        box=box.SIMPLE_HEAD,
        header_style="bold",
        title_style="bold cyan",
        pad_edge=False,
    )
    table.add_column("Host", style="bold")
    table.add_column("Example")
    table.add_column("Wall (s)", justify="right")
    table.add_column("dt (s, steady)", justify="right")
    table.add_column("TFLOPS", justify="right")
    table.add_column("MFU (%)", justify="right")
    table.add_column("tok/s", justify="right")
    for row in rows:
        table.add_row(
            row.host,
            row.example,
            _num(row.wall_seconds, "g"),
            _num(row.dt, ".4g"),
            _num(row.tflops, ".4g"),
            _num(row.mfu, ".2f"),
            _num(row.tokens_per_sec, ".4g"),
        )
    return table


def print_metrics(rows: list[bf.MetricsRow], *, file=None) -> None:
    console(file=file).print(format_metrics(rows))


def hosts_table() -> Table:
    from ezpz.bench_profiles import list_profiles

    table = Table(
        title="bench-fleet host profiles",
        box=box.SIMPLE_HEAD,
        header_style="bold",
        title_style="bold cyan",
        pad_edge=False,
    )
    table.add_column("host", style="bold")
    table.add_column("account")
    table.add_column("queue")
    table.add_column("nodes", justify="right")
    table.add_column("walltime")
    table.add_column("filesystems")
    table.add_column("notes", overflow="fold", max_width=60)
    for p in list_profiles():
        table.add_row(
            p.host, p.account, p.queue, str(p.nodes), p.walltime, p.filesystems, p.notes
        )
    return table


def print_progress(host: str, message: str, *, style: str = "cyan", file=None) -> None:
    """One status line for a host; plain when piped."""
    if plain_output(file):
        print(f"[{host}] {message}", flush=True)
        return
    text = Text(f"[{host}] ", style="bold cyan")
    text.append(message, style=style)
    console(file=file).print(text)
