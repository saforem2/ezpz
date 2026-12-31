"""``ezpz update`` — upgrade ezpz and refresh the cached ``utils.sh``.

Deliberately a Python subcommand rather than a shipped ``ezpz_update``
executable. A self-updating script fetched from the network rewrites
itself on a login node you may share, is awkward to pin for
reproducibility, and duplicates what re-running the installer already
does. As a subcommand it is versioned with the package, testable, and
visible in ``git log``.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import ssl
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

from ezpz.cli._rich import click

PYPI_JSON_URL = "https://pypi.org/pypi/ezpz-ai/json"

DEFAULT_UTILS_URL = "https://ezpz.cool/utils.sh"

# Entry points a complete utils.sh must define. Used to detect a
# truncated download, which `bash -n` cannot: a response cut at a
# syntactically complete boundary parses cleanly.
_REQUIRED_FUNCTIONS = (
    "ezpz_setup_env",
    "ezpz_setup_python",
    "ezpz_get_machine_name",
)


def _share_dir() -> Path:
    return Path(
        os.environ.get("EZPZ_SHARE_DIR", Path.home() / ".local/share/ezpz")
    )


def _in_batch_job() -> bool:
    """True when running inside a PBS or SLURM allocation.

    Compute nodes have no outbound route, so a download there hangs for
    ~270 s and then leaves things unconfigured. Better to refuse.
    """
    # All the spellings the rest of the codebase recognises. PBS_JOBID
    # can be set in a compute-node subprocess where PBS_NODEFILE is not
    # (see ezpz/pbs.py), and SLURM uses both SLURM_JOB_ID and the older
    # SLURM_JOBID (see ezpz/slurm.py). Missing any of them starts the
    # very network operation this guard exists to prevent.
    return any(
        os.environ.get(v)
        for v in (
            "PBS_NODEFILE",
            "PBS_JOBID",
            "SLURM_JOB_ID",
            "SLURM_JOBID",
        )
    )


def _installed_direct_url(name: str) -> str:
    """Return ``direct_url.json`` content for installed distribution *name*."""
    try:
        from importlib import metadata
    except ImportError:  # pragma: no cover - py3.10+ always has it
        return ""
    try:
        dist = metadata.distribution(name)
    except metadata.PackageNotFoundError:
        return ""
    try:
        return dist.read_text("direct_url.json") or ""
    except Exception:
        return ""


def _installed_project_urls(name: str) -> str:
    try:
        from importlib import metadata
    except ImportError:  # pragma: no cover
        return ""
    try:
        dist = metadata.distribution(name)
    except metadata.PackageNotFoundError:
        return ""
    meta = dist.metadata
    parts = list(meta.get_all("Project-URL") or [])
    home = meta.get("Home-page") or ""
    if home:
        parts.append(home)
    return "\n".join(parts)


def _is_our_legacy_ezpz() -> tuple[bool, str]:
    """Detect the pre-rename git install of this repo.

    The PyPI name ``ezpz`` now belongs to an unrelated project, so the
    distribution *name* proves nothing. Only treat an installed ``ezpz``
    as ours when its origin points at saforem2/ezpz.

    Returns ``(is_ours, reason)``; reason explains a positive or a
    "present but unknown" result for the caller to surface.
    """
    try:
        from importlib import metadata
        metadata.distribution("ezpz")
    except metadata.PackageNotFoundError:
        return False, ""
    except Exception:
        return False, ""
    direct = _installed_direct_url("ezpz")
    if "saforem2/ezpz" in direct:
        return True, "installed from a saforem2/ezpz git URL"
    urls = _installed_project_urls("ezpz")
    if "saforem2/ezpz" in urls:
        return True, "project URLs point at saforem2/ezpz"
    return False, "a distribution named 'ezpz' is installed but does not look like saforem2/ezpz"


def _uninstall_cmd() -> list[str]:
    if shutil.which("uv"):
        return ["uv", "pip", "uninstall", "--python", sys.executable, "ezpz"]
    return [sys.executable, "-m", "pip", "uninstall", "-y", "ezpz"]


def _pip_install_cmd(spec: str) -> list[str]:
    """Return the install command for the active environment.

    Prefers ``uv pip`` when available, matching the project's own
    tooling, and falls back to ``python -m pip``.
    """
    if shutil.which("uv"):
        # --python is required, not optional: `uv pip install` targets a
        # venv discovered from the CURRENT DIRECTORY, so a bare call can
        # fail outside a project or silently upgrade an unrelated .venv
        # rather than the environment running this command.
        return [
            "uv",
            "pip",
            "install",
            "--python",
            sys.executable,
            "--upgrade",
            spec,
        ]
    return [sys.executable, "-m", "pip", "install", "--upgrade", spec]


def _remove_legacy_install(dry_run: bool) -> str | None:
    """Uninstall the pre-rename git distribution of this project, if present.

    Returns a note for the caller to print, or ``None`` when there is
    nothing to remove. A distribution named ``ezpz`` that does not look
    like this project is left strictly alone: it belongs to an unrelated
    PyPI project and uninstalling it would break someone's environment.
    """
    ours, reason = _is_our_legacy_ezpz()
    if not ours:
        return f"note: {reason}" if reason else None
    cmd = _uninstall_cmd()
    click.echo(f"$ {' '.join(cmd)}  # {reason}")
    if dry_run:
        return None
    proc = subprocess.run(cmd)
    if proc.returncode != 0:
        raise click.ClickException(
            f"could not remove the legacy 'ezpz' distribution (exit {proc.returncode}); "
            "remove it manually: pip uninstall ezpz"
        )
    return "removed legacy 'ezpz' distribution"

def _installed_version(name: str = "ezpz-ai") -> str | None:
    """Return the installed version of *name*, or ``None`` if absent."""
    from importlib import metadata

    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None
    except Exception:
        return None


def _is_prerelease(version: str) -> bool:
    try:
        from packaging.version import Version

        return Version(version).is_prerelease
    except Exception:
        return bool(re.search(r"(a|b|rc|dev)\d*$", version))


def _python_requires_permits(requires_python: str | None) -> bool:
    """True if this interpreter satisfies a ``Requires-Python`` specifier.

    Unparseable or missing specifiers are treated as compatible so an
    unusual-but-installable release is not hidden from the user.
    """
    if not requires_python:
        return True
    try:
        from packaging.specifiers import InvalidSpecifier, SpecifierSet
        from packaging.version import Version
    except Exception:
        return True
    try:
        spec = SpecifierSet(requires_python)
    except (InvalidSpecifier, ValueError):
        return True
    current = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    try:
        return Version(current) in spec
    except Exception:
        return True


def _select_release(releases, *, allow_prerelease: bool = False) -> str | None:
    """Pick the best release from a PyPI ``releases`` mapping.

    Skips releases whose files are all yanked, prereleases (unless
    *allow_prerelease*), and releases whose ``requires_python`` excludes
    this interpreter.
    """
    best = None
    best_key = None
    for name, files in (releases or {}).items():
        if not files or all(f.get("yanked", False) for f in files):
            continue
        if not allow_prerelease and _is_prerelease(name):
            continue
        py_reqs = {f.get("requires_python") for f in files}
        if py_reqs and not any(_python_requires_permits(r) for r in py_reqs):
            continue
        key = _version_key(name)
        if best_key is None or key > best_key:
            best, best_key = name, key
    return best


def _version_key(version: str) -> tuple:
    """Best-effort PEP 440-ish key for comparing release versions.

    Falls back to a loose numeric tuple when ``packaging`` is unavailable
    so the module never hard-depends on it (it is not a declared dep).
    """
    try:
        from packaging.version import Version

        return (0, Version(version))
    except Exception:
        nums = [int(p) for p in re.findall(r"\d+", version)[:4]]
        while len(nums) < 4:
            nums.append(0)
        return (1, tuple(nums))


def _urlopen(url: str, timeout: float):
    """Open *url* with a working CA bundle.

    python.org framework builds (macOS) point OpenSSL at
    ``.../etc/openssl/cert.pem``, which does not exist until the user runs
    "Install Certificates.command". Falling back to the platform bundle lets
    ``ezpz update`` work without that manual step.
    """
    try:
        return urllib.request.urlopen(url, timeout=timeout)
    except urllib.error.URLError as exc:
        reason = getattr(exc, "reason", None)
        if not isinstance(reason, ssl.SSLError):
            raise
        for candidate in ("/etc/ssl/cert.pem", "/private/etc/ssl/cert.pem"):
            if os.path.exists(candidate):
                ctx = ssl.create_default_context(cafile=candidate)
                return urllib.request.urlopen(url, timeout=timeout, context=ctx)
        raise


def _latest_release(timeout: float = 10.0) -> str | None:
    """Return the latest non-yanked ``ezpz-ai`` version on PyPI, or None."""
    try:
        with _urlopen(PYPI_JSON_URL, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, OSError, TimeoutError, ValueError):
        return None
    return _select_release(data.get("releases") or {})



@click.command(name="update")
@click.option(
    "--ref",
    default=None,
    metavar="REF",
    help="Install a specific git ref (branch, tag, or SHA) instead of main.",
)
@click.option(
    "--utils-only",
    is_flag=True,
    default=False,
    help="Refresh the cached utils.sh only; do not touch the package.",
)
@click.option(
    "--package-only",
    is_flag=True,
    default=False,
    help="Upgrade the package only; do not refresh utils.sh.",
)
@click.option(
    "--dry-run",
    is_flag=True,
    default=False,
    help="Print what would run without doing it.",
)
@click.option(
    "--check",
    is_flag=True,
    default=False,
    help="Report installed vs. latest PyPI release and exit; change nothing.",
)
@click.option(
    "--fix-ld-library-path",
    is_flag=True,
    default=False,
    help=(
        "After the torch upgrade, install a startup preload into this "
        "environment's site-packages that loads the venv's own "
        "libur/libumf/libsycl with RTLD_GLOBAL before torch, working "
        "around $LD_LIBRARY_PATH entries pointing at an older oneAPI "
        "(Aurora/Sunspot). Reversible with --unfix-ld-library-path."
    ),
)
@click.option(
    "--unfix-ld-library-path",
    is_flag=True,
    default=False,
    help="Remove the preload installed by --fix-ld-library-path and exit.",
)
@click.option(
    "--torch-backend",
    default=None,
    metavar="BACKEND",
    help=(
        "--torch-backend for uv/pip when updating the torch stack, e.g. "
        "'cpu', 'xpu', 'cu126', 'rocm6.4', or 'auto'. Default: detect from "
        "the installed torch build, then nvidia-smi, then 'auto'."
    ),
)
@click.argument("target", required=False, type=click.Choice(["torch"]))
def update_cmd(
    ref: str | None,
    utils_only: bool,
    package_only: bool,
    dry_run: bool,
    check: bool,
    fix_ld_library_path: bool,
    unfix_ld_library_path: bool,
    torch_backend: str | None,
    target: str | None,
) -> None:
    """Upgrade ezpz in the active environment and refresh `utils.sh`.

    With ``torch`` as a positional argument, upgrade the PyTorch stack
    (``torch``/``torchvision``/``torchaudio``) instead of ezpz itself,
    picking the wheel index from the detected accelerator (or
    ``--torch-backend``).

    Steps, either of which can be skipped:

    1. Upgrade the ``ezpz-ai`` package from PyPI in the active environment.
       With ``--ref``, install that branch/tag/SHA from GitHub instead.
       Without ``--ref``, a release that is already the latest on PyPI is
       reported as such instead of reinstalling.
    2. Re-download the cached ``utils.sh`` that the installer placed.

    ``--check`` prints the installed and latest released versions and exits.
    ``--fix-ld-library-path`` additionally installs the startup preload
    described above (``ezpz update torch`` only); ``--unfix-ld-library-path``
    removes it and exits.

    Refuses to run inside a batch job: compute nodes have no outbound
    network, so both steps would hang and then fail confusingly.
    """
    if target == "torch":
        if ref or utils_only or package_only:
            raise click.UsageError(
                "`ezpz update torch` only accepts --torch-backend, --dry-run, "
                "--check, --fix-ld-library-path and --unfix-ld-library-path"
            )
        return _update_torch(
            backend=torch_backend,
            dry_run=dry_run,
            check=check,
            fix_ld_library_path=fix_ld_library_path,
            unfix_ld_library_path=unfix_ld_library_path,
        )
    if unfix_ld_library_path:
        if check:
            raise click.UsageError("--check cannot be combined with --unfix-ld-library-path")
        return _unfix_libpath(dry_run=dry_run)
    if fix_ld_library_path:
        raise click.UsageError(
            "--fix-ld-library-path only applies to `ezpz update torch`"
        )
    if utils_only and package_only:
        raise click.UsageError(
            "--utils-only and --package-only are mutually exclusive"
        )
    if check and (utils_only or package_only or ref):
        raise click.UsageError("--check cannot be combined with --ref/--utils-only/--package-only")
    if torch_backend:
        raise click.UsageError("--torch-backend only applies to `ezpz update torch`")

    # Refuse in batch jobs before doing any network I/O: the version check
    # below would block for the proxy timeout and only then refuse.
    in_batch = _in_batch_job()
    if in_batch and not dry_run:
        if check:
            click.echo("installed: (not checked)")
            click.echo("latest on PyPI: not checked (inside a batch job; no outbound network)")
            return
        raise click.ClickException(
            "refusing to update inside a batch job: compute nodes have no "
            "outbound network. Run this on a login node."
        )

    installed = _installed_version()
    if in_batch:
        # --dry-run is allowed inside a job, but do not touch the network:
        # report "not checked" rather than hang on the proxy timeout.
        latest = None
        if not ref:
            dry_run_note = True
        else:
            dry_run_note = False
    else:
        latest = None if ref else _latest_release()
        dry_run_note = False

    if check:
        if ref:  # pragma: no cover - guarded above
            raise click.UsageError("--check takes no --ref")
        click.echo(f"installed: {installed or 'not installed'}")
        unknown = "not checked (inside a batch job; no outbound network)" if dry_run_note else "unknown (could not reach PyPI)"
        click.echo(f"latest on PyPI: {latest or unknown}")
        if installed and latest:
            if _version_key(installed) >= _version_key(latest):
                click.echo("status: up to date")
            else:
                click.echo(f"status: update available ({installed} -> {latest})")
        return

    if ref:
        spec: str | None = f"git+https://github.com/saforem2/ezpz@{ref}"
        already = False
    else:
        spec = "ezpz-ai"
        # Skip the reinstall entirely when we already have the latest release.
        already = bool(
            installed and latest and _version_key(installed) >= _version_key(latest)
        )

    if not utils_only:
        # A pre-rename git install shares files with `ezpz-ai`. Decide
        # up-front whether we are actually going to (re)install ezpz-ai;
        # removing the legacy distribution when we are *not* about to
        # reinstall would leave the environment with neither importable.
        removing_legacy_is_safe = (not already) or bool(ref)
        # Remove a pre-rename git install of this repo first, so the new
        # `ezpz-ai` distribution does not end up sharing the `ezpz` package
        # files with the old one. A same-named distribution from someone
        # else's project is left untouched.
        if removing_legacy_is_safe:
            note = _remove_legacy_install(dry_run)
            if note:
                click.echo(note)
        else:
            ours, reason = _is_our_legacy_ezpz()
            if ours:
                click.echo(
                    "note: legacy `ezpz` distribution present but ezpz-ai is already "
                    "current; leaving it in place so the environment stays importable. "
                    "Reinstall with `ezpz update --ref main` to migrate."
                )
        if latest:
            click.echo(f"installed: {installed or 'not installed'}   latest: {latest}")
        elif not ref:
            why = (
                "not checked (inside a batch job; no outbound network)"
                if dry_run_note
                else "unknown (could not reach PyPI; proceeding anyway)"
            )
            click.echo(
                f"installed: {installed or 'not installed'}   latest: {why}"
            )
        if already:
            click.echo("ezpz-ai is already at the latest release; nothing to do.")
        else:
            cmd = _pip_install_cmd(spec)
            click.echo(f"$ {' '.join(cmd)}")
            if not dry_run:
                proc = subprocess.run(cmd)
                if proc.returncode != 0:
                    raise click.ClickException(
                        f"package upgrade failed (exit {proc.returncode})"
                    )


    if not package_only:
        share = _share_dir()
        dest = share / "utils.sh"
        url = os.environ.get("EZPZ_UTILS_URL", DEFAULT_UTILS_URL)
        click.echo(f"$ curl -fsSL {url} -o {dest}")
        if not dry_run:
            _refresh_utils(url, dest)

    if dry_run:
        click.echo("(dry run — nothing was changed)")

def _unfix_libpath(*, dry_run: bool) -> None:
    """Remove the preload installed by --fix-ld-library-path."""
    from ezpz.cli import torch_update

    status = torch_update.libpath_fix_status()
    if status.get("error"):
        click.echo(f"LD_LIBRARY_PATH preload: unavailable ({status['error']})")
        return
    if not (status["module"] and status["pth"]):
        click.echo("LD_LIBRARY_PATH preload not fully installed; nothing to do.")
        return
    for path in (status["module_path"], status["pth_path"]):
        click.echo(f"$ rm {path}")
    if dry_run:
        click.echo("(dry run — nothing was changed)")
        return
    removed = torch_update.uninstall_libpath_fix()
    click.echo(f"removed {len(removed)} file(s)")


def _fix_libpath(*, dry_run: bool) -> None:
    from ezpz.cli import torch_update

    if dry_run:
        for path in torch_update.install_libpath_fix(dry_run=True):
            click.echo(f"would write {path}")
        return
    written = torch_update.install_libpath_fix()
    for path in written:
        click.echo(f"wrote {path}")
    click.echo(
        "preload installed; restart Python for it to take effect. "
        "Disable with EZPZ_TORCH_LIBPATH_FIX_DISABLE=1 or remove with "
        "--unfix-ld-library-path."
    )


def _update_torch(
    *,
    backend: str | None,
    dry_run: bool,
    check: bool,
    fix_ld_library_path: bool = False,
    unfix_ld_library_path: bool = False,
) -> None:
    """Upgrade the PyTorch ecosystem packages in the active env."""
    from ezpz.cli import torch_update

    if unfix_ld_library_path:
        return _unfix_libpath(dry_run=dry_run)

    chosen, reason = (backend, "--torch-backend") if backend else torch_update.detect_torch_backend()
    if backend and backend not in torch_update.UV_TORCH_BACKENDS:
        raise click.UsageError(
            f"unknown --torch-backend {backend!r}; "
            f"expected one of: {', '.join(torch_update.UV_TORCH_BACKENDS)}"
        )
    packages = torch_update.installed_torch_packages() or list(torch_update.TORCH_PACKAGES)
    cmd = torch_update.torch_install_cmd(chosen, packages)
    printable = " ".join(cmd)
    if check:
        installed = torch_update.installed_torch_info()
        if installed:
            version, cuda = installed
            click.echo(f"installed torch: {version}" + (f" (CUDA {cuda})" if cuda else ""))
        else:
            click.echo("installed torch: not importable")
        click.echo(f"packages to update: {', '.join(packages)}")
        click.echo(f"torch backend: {chosen}  ({reason})")
        click.echo(f"would run: {printable}")
        status = torch_update.libpath_fix_status()
        if status.get("error"):
            state = f"unavailable ({status['error']})"
        else:
            state = "installed" if (status["pth"] and status["module"]) else "not installed"
        click.echo(f"ld-library-path preload: {state}")
        if fix_ld_library_path:
            _fix_libpath(dry_run=True)
        return

    if _in_batch_job() and not dry_run:
        raise click.ClickException(
            "refusing to update inside a batch job: compute nodes have no "
            "outbound network. Run this on a login node."
        )
    click.echo(f"torch backend: {chosen}  ({reason})")
    click.echo(f"$ {printable}")
    if dry_run:
        click.echo("(dry run — nothing was changed)")
        if fix_ld_library_path:
            _fix_libpath(dry_run=True)
        return
    proc = subprocess.run(cmd)
    if proc.returncode != 0:
        raise click.ClickException(
            f"torch upgrade failed (exit {proc.returncode})"
        )
    if fix_ld_library_path:
        try:
            _fix_libpath(dry_run=False)
        except Exception as exc:
            raise click.ClickException(
                f"torch was upgraded successfully, but installing the "
                f"ld-library-path preload failed: {exc}. "
                f"Re-run `ezpz fix ld-library-path` to retry."
            ) from exc


def _refresh_utils(url: str, dest: Path) -> None:
    """Download *url* to *dest*, validating before replacing.

    Writes to a ``.part`` file and checks it parses as shell first: a
    truncated ``utils.sh`` passes a non-empty test and then fails much
    later as "every ``ezpz_*`` function is undefined", which is a far
    worse failure than a clean download error.

    Args:
        url: Source of ``utils.sh``.
        dest: Final path.

    Raises:
        click.ClickException: On download failure or a bad file.
    """
    import urllib.error
    import urllib.request

    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(".part")
    try:
        with urllib.request.urlopen(url, timeout=120) as resp:
            data = resp.read()
    except (urllib.error.URLError, OSError) as exc:
        raise click.ClickException(f"could not download {url}: {exc}") from exc

    if not data or not data.lstrip().startswith(b"#"):
        raise click.ClickException(
            f"{url} did not return a shell script; refusing to install"
        )
    part.write_bytes(data)

    check = subprocess.run(
        ["bash", "-n", str(part)], capture_output=True, text=True
    )
    if check.returncode != 0:
        part.unlink(missing_ok=True)
        raise click.ClickException(
            f"downloaded utils.sh has a syntax error: {check.stderr.strip()}"
        )

    # `bash -n` alone does NOT catch truncation: a response cut at any
    # syntactically complete boundary parses fine. The first ten lines
    # of the real utils.sh pass it, and installing that would replace a
    # working 140 KB file with a stub whose functions are all missing --
    # exactly the failure this check exists to prevent.
    #
    # So also require the functions a caller actually invokes. These are
    # long-standing entry points; if one is genuinely renamed, this
    # fails loudly at update time rather than silently at job time.
    missing = [
        fn
        for fn in _REQUIRED_FUNCTIONS
        if f"\n{fn}()".encode() not in b"\n" + data
    ]
    if missing:
        part.unlink(missing_ok=True)
        raise click.ClickException(
            f"downloaded utils.sh looks truncated ({len(data)} bytes): "
            f"missing {', '.join(missing)}. Existing file left unchanged."
        )
    part.replace(dest)
    click.echo(f"  utils.sh updated ({len(data)} bytes) -> {dest}")
