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
from rich.ansi import AnsiDecoder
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
    "wait_tracker",
    "WaitTracker",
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
    table.add_column("nodes", justify="right")
    table.add_column("exit", justify="right")
    table.add_column("bench dir", overflow="fold")
    for res in fleet.results:
        table.add_row(
            res.host,
            _status_text(res.status),
            "—" if res.nodes is None else str(res.nodes),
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


# ── live wait display ────────────────────────────────────────────────────────

import time as _time

from rich.live import Live

_STATE_STYLE = {
    "active": "green",
    "queued": "yellow",
    "held": "red",
    "completed": "green",
    "failed": "red",
    "poll-error": "red",
    "error": "red",
    "done": "green",
    "timeout": "yellow",
}


def _note_cell(row) -> Text:
    """Note column: status text plus any discovered wandb run links."""
    text = Text()
    note = (row.get("note") or "").strip()
    if note:
        text.append(note)
    log_error = (row.get("log_error") or "").strip()
    if log_error:
        if text.plain:
            text.append("\n")
        text.append(log_error, style="yellow")
    for url in row.get("wandb") or []:
        if text.plain:
            text.append("\n")
        run = url.rstrip("/").rsplit("/", 1)[-1]
        project = url.split("/runs/")[0].rsplit("/", 1)[-1]
        text.append(f"{project}/{run}", style=f"link {url} cyan underline")
    if not text.plain:
        return Text("")
    return text


def _fmt_elapsed(seconds: float | None) -> str:
    if seconds is None:
        return "—"
    try:
        total = int(float(seconds))
    except (TypeError, ValueError):
        return str(seconds)
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def _fmt_interval(seconds: float | None) -> str:
    if seconds is None:
        return "few seconds"
    total = float(seconds)
    if total < 1:
        return f"{total*1000:.0f}ms"
    if total == int(total):
        return f"{int(total)}s"
    return f"{total:.1f}s"


class WaitTracker:
    """Render live per-host job state while waiting for PBS jobs.

    On a TTY this is a rich Live table that refreshes on every poll. When
    output is piped (or EZPZ_NO_RICH is set) it prints one line per state
    change instead, so logs stay readable.
    """

    def __init__(self, results, *, file=None, poll_interval: float | None = None):
        self.file = file
        self.poll_interval = poll_interval
        self.use_rich = not plain_output(file)
        self._rows = {
            r.host: {
                "job_id": r.job_id or "-",
                "state": "submitted",
                "queue": None,
                "elapsed": None,
                "note": "",
                "wandb": list(getattr(r, "wandb_urls", ()) or ()),
                "nodes": getattr(r, "nodes", None),
            }
            for r in results
            if r.job_id
        }
        self._last_plain: dict[str, str] = {}
        self._started = _time.monotonic()
        self._live: Live | None = None
        self._logs: dict[str, tuple[str | None, str, str | None]] = {}

    # -- rendering ---------------------------------------------------------
    def _table(self) -> Group:
        table = Table(
            title="waiting for bench-fleet jobs",
            box=box.SIMPLE_HEAD,
            header_style="bold",
            title_style="bold cyan",
            caption=f"poll every {_fmt_interval(self.poll_interval)} · elapsed {_fmt_elapsed(_time.monotonic() - self._started)}",
            caption_style="dim",
            pad_edge=False,
        )
        table.add_column("host", style="bold")
        table.add_column("job")
        table.add_column("state")
        table.add_column("nodes", justify="right")
        table.add_column("queue")
        table.add_column("elapsed", justify="right")
        table.add_column("note", overflow="fold", max_width=60)
        for host, row in self._rows.items():
            state = row["state"]
            style = _STATE_STYLE.get(state, "white")
            table.add_row(
                host,
                row["job_id"].split(".")[0],
                Text(state, style=style),
                "—" if row["nodes"] is None else str(row["nodes"]),
                row["queue"] or "—",
                _fmt_elapsed(row["elapsed"]),
                _note_cell(row),
            )
        parts: list = [table]
        for host, (_, _, path) in self._logs.items():
            if path:
                parts.append(Text(f"log {host}: {path}", style="dim"))
        decoder = AnsiDecoder()
        for host, (name, text, _path) in self._logs.items():
            if not text.strip():
                continue
            title = f"{host} — {name or 'log'}"
            lines = text.rstrip("\n").splitlines()[-6:]
            body = Text()
            for i, line in enumerate(lines):
                if i:
                    body.append("\n")
                # Logs may contain SGR sequences; decode them into styled
                # segments so colors survive instead of printing as text.
                for seg in decoder.decode(line):
                    body.append_text(seg)
            parts.append(Panel(body, title=title, border_style="grey37",
                               title_align="left", padding=(0, 1)))
        return Group(*parts)

    # -- lifecycle ---------------------------------------------------------
    def start(self) -> None:
        if not self._rows:
            return
        if self.use_rich:
            self._live = Live(
                self._table(), console=console(file=self.file),
                refresh_per_second=4, transient=False,
            )
            self._live.start()
        else:
            print("waiting for jobs...", flush=True)

    def handle(self, *, host, job_id=None, status="poll", state=None, elapsed=None,
               queue=None, error=None, waited=0.0, nodes=None, **_ignored) -> None:
        row = self._rows.get(host)
        if row is None:
            return
        if status == "done":
            # PBS keeps reporting "E" (mapped to "active") in the same poll
            # that also carries a terminal exit code; trust the status.
            row["state"] = "done"
        elif state:
            row["state"] = state
        elif status in {"poll-error", "error"}:
            row["state"] = "poll-error"
        elif status == "timeout":
            row["state"] = "still running"
        if queue:
            row["queue"] = queue
        if nodes is not None:
            row["nodes"] = nodes
        if elapsed is not None:
            row["elapsed"] = elapsed
        elif status in {"poll", "done"} and not error:
            # A successful poll clears a stale transport-error note.
            if row["note"] and (row["state"] or "") != "done":
                row["note"] = ""
        if error:
            row["note"] = str(error)[:120]
        elif status == "done":
            row["note"] = "done"
        elif status == "timeout":
            row["note"] = "timed out waiting"
        if self.use_rich:
            if self._live is not None:
                self._live.update(self._table())
            return
        key = f"{row['state']}|{row['note']}"
        if self._last_plain.get(host) != key:
            self._last_plain[host] = key
            note = f" ({row['note']})" if row["note"] else ""
            print(f"[{host}] {row['state']}{note}", flush=True)

    def handle_wandb(self, *, host, urls=None, **_ignored) -> None:
        row = self._rows.get(host)
        if row is None:
            return
        fresh = [u for u in (urls or []) if u not in row["wandb"]]
        if not fresh:
            return
        row["wandb"].extend(fresh)
        if self.use_rich:
            if self._live is not None:
                self._live.update(self._table())
            return
        for url in fresh:
            print(f"[{host}] wandb {url}", flush=True)

    def handle_error(self, *, host, error=None, **_ignored) -> None:
        """Surface (or clear) a background failure for a host.

        Used for log-tail fetch failures, which are otherwise invisible.
        Passing ``error=None`` clears a previously set message.
        """
        row = self._rows.get(host)
        if row is None:
            return
        if error:
            row["log_error"] = str(error)[:120]
        else:
            row.pop("log_error", None)
        if self.use_rich:
            if self._live is not None:
                self._live.update(self._table())
            return
        msg = row.get("log_error")
        key = f"logerr|{msg or ''}"
        if self._last_plain.get(("logerr", host)) == key:
            return
        self._last_plain[("logerr", host)] = key
        print(f"[{host}] {msg or 'logs ok'}", flush=True)

    def handle_log(self, *, host, name=None, text="", path=None, **_ignored) -> None:
        if host not in self._rows:
            return
        self._logs[host] = (name, text or "", path)
        row = self._rows[host]
        if row.get("log_error"):
            row.pop("log_error", None)
        if self.use_rich and self._live is not None:
            self._live.update(self._table())
        elif not self.use_rich:
            # Plain mode: print the latest tail only when it changed since
            # the previous poll (avoids spamming identical lines).
            key = hash((name, text, path))
            if self._last_plain.get(("log", host)) != key:
                self._last_plain[("log", host)] = key
                if text.strip():
                    import re as _re

                    clean = _re.sub(r"\x1b\[[0-9;]*m", "", text)
                    label = path or name or "log"
                    print(f"----- {host}:{label} (tail) -----", flush=True)
                    print("\n".join(clean.rstrip().splitlines()[-6:]), flush=True)

    def finish(self, fleet) -> None:
        by_host = {r.host: r for r in fleet.results}
        for host, row in self._rows.items():
            res = by_host.get(host)
            if res is None:
                continue
            if getattr(res, "nodes", None) is not None:
                row["nodes"] = res.nodes
            if getattr(res, "wandb_urls", None):
                row["wandb"] = list(res.wandb_urls)
            if res.status == "done":
                row["state"] = "done"
                row["note"] = f"exit={res.exit_code}"
            elif res.status in {"failed", "unreachable"}:
                row["state"] = res.status
                row["note"] = (res.error or "")[:120]
            elif res.status == "running":
                row["state"] = "still running"
        if self.use_rich:
            if self._live is not None:
                self._live.update(self._table())
                self._live.stop()
                self._live = None
        else:
            for host, row in self._rows.items():
                nodes = f" nodes={row['nodes']}" if row.get("nodes") is not None else ""
                print(f"[{host}] {row['state']}{nodes} {row['note']}".rstrip(), flush=True)
                # handle_wandb already prints URLs the moment they are known;
                # in plain mode, avoid re-printing the same URLs here.


def wait_tracker(results, *, file=None, poll_interval: float | None = None) -> WaitTracker:
    return WaitTracker(results, file=file, poll_interval=poll_interval)
