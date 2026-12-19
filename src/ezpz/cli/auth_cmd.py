"""``ezpz auth``: check or establish remote (SSH/IRI) authentication."""

from __future__ import annotations

import sys

import click

from ezpz import authcheck


def _resolve_hosts(hosts: tuple[str, ...]) -> list[str]:
    if not hosts:
        return authcheck.known_hosts()
    out: list[str] = []
    for h in hosts:
        h = h.strip().lower()
        if h and h not in out:
            out.append(h)
    if not out:
        raise click.BadParameter("at least one non-empty host is required")
    return out


def _timeout_seconds(value: float) -> int:
    seconds = int(value)
    if seconds < 1:
        raise click.BadParameter("--timeout must be at least 1 second")
    return seconds


class AuthGroup(click.Group):
    """Dispatch `ezpz auth <host>` to `login` while keeping subcommands."""

    def resolve_command(self, ctx, args):  # noqa: D102
        try:
            return super().resolve_command(ctx, args)
        except click.UsageError:
            if args and not args[0].startswith("-"):
                cmd = self.get_command(ctx, "login")
                if cmd is not None:
                    return "login", cmd, args
            raise


@click.group(
    "auth",
    cls=AuthGroup,
    context_settings={"help_option_names": ["-h", "--help"]},
    no_args_is_help=True,
)
def auth_cmd() -> None:
    """Check or establish SSH/IRI authentication for remote hosts.

    \b
      ezpz auth check            probe every known host (no prompting)
      ezpz auth check sirius     probe a single host
      ezpz auth login sirius     interactive login (prompts on the terminal)
      ezpz auth sirius           shorthand for `ezpz auth login sirius`
    """


def _header(host: str) -> None:
    from ezpz import auth_render

    if auth_render.plain_output():
        click.echo(f"==> {host}")
        return
    from rich.text import Text

    auth_render.console().print(Text(f"==> {host}", style="bold cyan"))


@auth_cmd.command("check")
@click.argument("hosts", nargs=-1)
@click.option("--timeout", type=float, default=10.0, show_default=True,
              help="Per-host SSH connect timeout in seconds.")
@click.option("--json", "as_json", is_flag=True, help="Emit JSON instead of a table.")
def check_cmd(hosts: tuple[str, ...], timeout: float, as_json: bool) -> None:
    """Probe hosts without prompting. Exit 1 if any host is unreachable."""
    targets = _resolve_hosts(hosts)
    results = authcheck.probe_hosts(targets, timeout=_timeout_seconds(timeout))
    if as_json:
        import json

        click.echo(json.dumps([
            {
                "host": r.host,
                "ok": r.ok,
                "backend": r.backend,
                "ssh": {"ok": r.ssh_ok, "detail": r.ssh_detail},
                "iri": {"status": r.iri, "detail": r.iri_detail},
            }
            for r in results
        ], indent=2))
        sys.exit(0 if all(r.ok for r in results) else 1)

    from ezpz import auth_render

    bad = [r for r in results if not r.ok]
    if auth_render.plain_output():
        width = max(len(r.host) for r in results)
        for r in results:
            ssh = "ok" if r.ssh_ok else (r.ssh_detail or "failed")
            iri = r.iri if r.iri != "unavailable" else "n/a"
            if r.ok:
                click.echo(f"{r.host:<{width}}  OK    via {r.backend:<4} (iri={iri}, ssh={ssh})")
            else:
                click.echo(f"{r.host:<{width}}  ERROR iri={iri} | ssh: {ssh}")
        if bad:
            click.echo("")
            click.echo(
                f"{len(bad)}/{len(results)} unreachable: {', '.join(r.host for r in bad)}"
            )
            click.echo("run `ezpz auth login <host>` to authenticate interactively")
    else:
        auth_render.render_check(results)
    if bad:
        sys.exit(1)


@auth_cmd.command("login")
@click.argument("hosts", nargs=-1, required=True)
@click.option("--timeout", type=float, default=10.0, show_default=True,
              help="Per-host SSH connect timeout in seconds.")
def login_cmd(hosts: tuple[str, ...], timeout: float) -> None:
    """Authenticate to HOSTS interactively (prompts on the terminal)."""
    targets = _resolve_hosts(hosts)
    rc = 0
    for i, host in enumerate(targets):
        if i:
            click.echo("")
        _header(host)
        # Fast path: already authenticated?
        pre = authcheck.probe_host(host, timeout=_timeout_seconds(timeout))
        from ezpz import auth_render

        if pre.ok:
            auth_render.message("ok", f"{host}: already authenticated ({pre.backend})")
            continue
        auth_render.message("info", f"ssh probe failed: {pre.ssh_detail}")
        if pre.iri != "unavailable":
            detail = f": {pre.iri_detail}" if pre.iri_detail else ""
            auth_render.message("info", f"iri: {pre.iri}{detail}")
        if authcheck.login(host, timeout=_timeout_seconds(timeout)) != 0:
            rc = 1
    sys.exit(rc)
