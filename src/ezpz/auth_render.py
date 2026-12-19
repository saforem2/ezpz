"""Rich renderers for ``ezpz auth`` console output.

Plain text is kept for piped output (and ``EZPZ_NO_RICH``) so the command
stays greppable; on a TTY the results render as a rich table.
"""

from __future__ import annotations

import os
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ezpz.authcheck import HostStatus

__all__ = ["plain_output", "render_check", "console", "message"]


def plain_output(stream=None) -> bool:
    """True when rich output should be skipped (piped output or opt-out)."""
    stream = stream if stream is not None else sys.stdout
    if os.environ.get("EZPZ_NO_RICH"):
        return True
    return not getattr(stream, "isatty", lambda: False)()


def console(file=None, **kwargs):
    from rich.console import Console

    return Console(file=file, highlight=False, **kwargs)


_LEVEL_STYLE = {
    "info": "cyan",
    "ok": "green",
    "warn": "yellow",
    "error": "bold red",
}


def message(level: str, text: str, *, file=None) -> None:
    """Print a one-line status message, rich-styled on a TTY."""
    tag = {"info": "[INFO]", "ok": "[OK]", "warn": "[WARN]", "error": "[ERROR]"}[level]
    if plain_output(file):
        print(f"{tag} {text}", file=file or sys.stdout)
        return
    from rich.text import Text

    line = Text()
    line.append(tag + " ", style=_LEVEL_STYLE[level])
    line.append(text)
    console(file=file).print(line)


def _status_text(r: "HostStatus"):
    from rich.text import Text

    if r.ok:
        return Text("OK", style="green")
    return Text("ERROR", style="bold red")


def _backend_text(r: "HostStatus"):
    from rich.text import Text

    style = {"ssh": "green", "iri": "cyan", "none": "red"}.get(r.backend, "")
    return Text(r.backend, style=style)


def _cell_ssh(r: "HostStatus") -> str:
    return "ok" if r.ssh_ok else (r.ssh_detail or "failed")


def _cell_iri(r: "HostStatus") -> str:
    return r.iri if r.iri != "unavailable" else "n/a"


def render_check(results: "list[HostStatus]", *, file=None) -> None:
    """Print the check summary as a rich table."""
    from rich import box
    from rich.console import Group
    from rich.table import Table
    from rich.text import Text

    table = Table(
        box=box.SIMPLE_HEAD,
        header_style="bold",
        pad_edge=False,
    )
    table.add_column("host", style="bold")
    table.add_column("status")
    table.add_column("via", justify="center")
    table.add_column("iri", overflow="fold")
    table.add_column("ssh", overflow="fold")

    for r in results:
        ssh = _cell_ssh(r)
        iri = _cell_iri(r)
        ssh_style = "green" if r.ssh_ok else "red"
        iri_style = {"ok": "green", "error": "red", "no-token": "yellow", "unavailable": "dim"}.get(
            r.iri, ""
        )
        table.add_row(
            r.host,
            _status_text(r),
            _backend_text(r),
            Text(iri, style=iri_style),
            Text(ssh, style=ssh_style),
        )

    bad = [r for r in results if not r.ok]
    if bad:
        summary = Text(
            f"{len(bad)}/{len(results)} unreachable: ",
            style="bold red",
        )
        summary.append(", ".join(r.host for r in bad), style="red")
        hint = Text("run `ezpz auth login ", style="dim")
        hint.append("<host>", style="dim italic")
        hint.append("` to authenticate interactively", style="dim")
        console(file=file).print(Group(table, Text(""), summary, hint))
        return
    summary = Text(f"all {len(results)} host(s) reachable", style="bold green")
    console(file=file).print(Group(table, Text(""), summary))
