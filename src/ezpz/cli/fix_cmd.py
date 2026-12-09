"""``ezpz fix`` — diagnose-then-repair common environment problems.

Subcommands:

- ``ezpz fix ld-library-path``  Install the lazy UR/UMF/SYCL/UR-adapter preload for the
  active venv (same payload as ``ezpz update torch --fix-ld-library-path``).
- ``ezpz fix mpi``              Remove an Intel MPI (``impi-rt``) that would
  shadow the system MPICH; refuses when other packages depend on it unless
  ``--force`` is given.
- ``ezpz fix all``              Apply every safe fix the doctor finds.

Nothing here mutates a shared/system environment; everything is scoped to
the active virtualenv. Destructive steps require an explicit flag.
"""

from __future__ import annotations

import shutil
import subprocess
import sys

from ezpz.cli._rich import click

import ezpz._envprobe as _envprobe
from ezpz.cli import torch_update

RELOAD_HINT = (
    "Restart any Python processes (and re-activate the venv) to pick this up."
)


@click.group(name="fix")
def fix_cmd() -> None:
    """Fix common environment problems in the active environment."""


# --- ld-library-path ---------------------------------------------------------


@fix_cmd.command("ld-library-path")
@click.option(
    "--uninstall",
    is_flag=True,
    default=False,
    help="Remove the preload instead of installing it.",
)
@click.option("--dry-run", is_flag=True, default=False, help="Show what would change.")
def fix_ld_library_path(uninstall: bool, dry_run: bool) -> None:
    """Install the venv-scoped UR/UMF/SYCL/UR-adapter runtime preload.

    Works around stale oneAPI copies on LD_LIBRARY_PATH by preloading the
    venv's own libumf/libur_loader/libsycl at first torch import.
    """
    if not torch_update.is_isolated_python():
        raise click.ClickException(
            "refusing to modify a non-isolated interpreter; "
            "activate a virtualenv (or conda env) first"
        )
    if uninstall:
        if dry_run:
            status = torch_update.libpath_fix_status()
            if status.get("error"):
                click.echo(f"preload unavailable ({status['error']}); dry run — nothing to remove.")
                return
            if not status["module"] and not status["pth"]:
                click.echo("nothing installed; dry run — nothing to remove.")
                return
            for path in (status["module_path"], status["pth_path"]):
                click.echo(f"would remove {path}")
            return
        removed = torch_update.uninstall_libpath_fix()
        if removed:
            for path in removed:
                click.echo(f"removed {path}")
        else:
            click.echo("nothing installed; nothing to remove.")
        return
    if dry_run:
        for path in torch_update.install_libpath_fix(dry_run=True):
            click.echo(f"would write {path}")
        return
    status = _envprobe.probe_ld_library_path()
    if status.status == "ok" and status.message.startswith("No external"):
        click.echo(f"ok: {status.message}")
        click.echo("Installing anyway (idempotent).")
    written = torch_update.install_libpath_fix()
    for path in written:
        click.echo(f"wrote {path}")
    click.echo(RELOAD_HINT)


# --- mpi ---------------------------------------------------------------------


def _pip_uninstall(package: str, *, python: str) -> subprocess.CompletedProcess[str]:
    if not torch_update.is_isolated_python(python):
        raise click.ClickException(
            f"refusing to uninstall {package} from a non-isolated interpreter ({python}); "
            "activate a virtualenv (or conda env) first"
        )
    uv = shutil.which("uv")
    if uv:
        return subprocess.run(
            [uv, "pip", "uninstall", "--python", python, package],
            capture_output=True,
            text=True,
        )
    return subprocess.run(
        [python, "-m", "pip", "uninstall", "-y", package],
        capture_output=True,
        text=True,
    )


@fix_cmd.command("mpi")
@click.option(
    "--force",
    is_flag=True,
    default=False,
    help=(
        "Uninstall impi-rt even if other packages (e.g. oneccl) depend on it. "
        "Those packages will likely break."
    ),
)
@click.option("--dry-run", is_flag=True, default=False, help="Show what would change.")
def fix_mpi(force: bool, dry_run: bool) -> None:
    """Remove Intel MPI (impi-rt) so it cannot shadow the system MPICH.

    Intel MPI ships libmpi.so.12 with the same SONAME as MPICH. If a venv
    with impi-rt is on a job's library path, PMI/PMIx bootstraps can bind
    to the wrong runtime and hang or abort at MPI_Init.
    """
    if not torch_update.is_isolated_python():
        raise click.ClickException(
            "refusing to modify a non-isolated interpreter; "
            "activate a virtualenv (or conda env) first"
        )
    probe = _envprobe.probe_intel_mpi()
    if probe.status == "ok":
        click.echo(f"ok: {probe.message}")
        return

    details = probe.details or {}
    reverse = list(details.get("reverse_deps") or [])
    version = details.get("version", "unknown")
    click.echo(f"found impi-rt {version}")
    if reverse:
        click.echo(f"  required by: {', '.join(reverse)}")
        if not force:
            raise click.ClickException(
                "refusing to uninstall impi-rt: other packages need it.\n"
                "Inspect with: uv pip show impi-rt\n"
                "If you understand the fallout (oneccl's MPI transport will break), "
                "re-run with --force, or fix the library path instead with "
                "`ezpz fix ld-library-path`."
            )
    if dry_run:
        if reverse:
            click.echo(f"would uninstall impi-rt despite reverse deps: {', '.join(reverse)}")
        else:
            click.echo("would uninstall impi-rt")
        return
    click.echo("$ uv pip uninstall --python <this interpreter> impi-rt")
    proc = _pip_uninstall("impi-rt", python=sys.executable)
    out = (proc.stdout or "") + (proc.stderr or "")
    if out.strip():
        click.echo(out.rstrip())
    if proc.returncode != 0:
        raise click.ClickException(f"uninstall failed (exit {proc.returncode})")
    click.echo(RELOAD_HINT)


# --- all ---------------------------------------------------------------------


@fix_cmd.command("all")
@click.option("--dry-run", is_flag=True, default=False, help="Report without changing anything.")
@click.option(
    "--force",
    is_flag=True,
    default=False,
    help="Also apply fixes that have reverse-dependency implications (implies uninstall of impi-rt).",
)
def fix_all(dry_run: bool, force: bool) -> None:
    """Apply every safe automatic fix the probes can identify."""
    did_something = False

    ctx = click.get_current_context()

    ld = _envprobe.probe_ld_library_path()
    click.echo(f"[ld-library-path] {ld.status}: {ld.message}")
    if ld.status in {"warning", "error"}:
        ctx.invoke(fix_ld_library_path, uninstall=False, dry_run=dry_run)
        did_something = True

    mpi = _envprobe.probe_intel_mpi()
    click.echo(f"[intel-mpi] {mpi.status}: {mpi.message}")
    reverse = (mpi.details or {}).get("reverse_deps") or []
    if mpi.status == "warning":
        if reverse and not force:
            click.echo(
                "  skipped: reverse dependencies present; re-run with --force to uninstall anyway."
            )
        else:
            ctx.invoke(fix_mpi, force=force, dry_run=dry_run)
            did_something = True

    t_check = _envprobe.probe_torch_update()
    click.echo(f"[torch-update] {t_check.status}: {t_check.message}")
    e_check = _envprobe.probe_ezpz_update()
    click.echo(f"[ezpz-update] {e_check.status}: {e_check.message}")

    if not did_something:
        click.echo("nothing to fix.")
