"""Opt-in integration with ALCF Copper (read-only caching layer).

`Copper <https://docs.alcf.anl.gov/aurora/data-management/copper/copper/>`_
is a read-only FUSE filesystem backed by an RPC overlay. On Aurora it is
commonly used to make massively concurrent Python imports (e.g. ``torch``)
scale by serving the *same* files from a near cache instead of hammering
Lustre with identical metadata and reads.

This module implements the wiring behind ``ezpz launch --copper``:

1. Resolve and validate a :class:`CopperConfig` (mount path, log dir,
   the absolute source paths to route through the mount, module to load).
2. Start Copper once per ``ezpz launch`` invocation via the facility's
   launcher (e.g. ``launch_copper_aurora.sh`` on Aurora).
3. Wrap the launched command so every rank sees the Copper-mounted
   equivalents of the requested paths prepended to ``PYTHONPATH``.
4. Stop Copper via the matching stop script after the launch completes
   (including on failure), leaving the allocation clean.

The launched ranks never write through Copper: the mount is read-only and
only the paths the user explicitly routed (default: this interpreter's
``purelib`` site-packages) are exposed through it. Outputs, checkpoints,
and scratch paths must *not* be routed through Copper.
"""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import sysconfig
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import ezpz

logger = ezpz.get_logger(__name__)

DEFAULT_MODULE = "copper"
_MOUNT_ENV = "EZPZ_COPPER_MOUNT"
_PATHS_ENV = "EZPZ_COPPER_PATHS"

# ALCF ships facility-specific launcher names. Discover in order.
_LAUNCH_CANDIDATES = (
    "launch_copper.sh",
    "launch_copper_aurora.sh",
    "launch_copper_frontier.sh",  # OLCF; mirrored in doctor.check_copper
)
_STOP_CANDIDATES = (
    "stop_copper.sh",
    "stop_copper_aurora.sh",
    "stop_copper_frontier.sh",
)
ADDRESS_BOOK_SOURCES = ("facility", "discover")


class CopperError(RuntimeError):
    """Raised when Copper is requested but cannot be set up."""


@dataclass(frozen=True)
class CopperConfig:
    """Resolved, validated Copper settings for one ``ezpz launch``."""

    mount: str
    log_dir: str
    paths: tuple[str, ...]
    module: str = DEFAULT_MODULE
    launch_script: str = "launch_copper.sh"
    stop_script: str = "stop_copper.sh"
    address_book: str = "facility"

    @property
    def mounted_paths(self) -> tuple[str, ...]:
        """Absolute source paths as seen through the Copper mount."""
        return tuple(copper_path(self.mount, p) for p in self.paths)


def copper_path(mount: str, path: str) -> str:
    """Return the in-mount view of an absolute *path*.

    Copper exposes the backing filesystem beneath the mount point, so the
    mounted view of ``/lus/flare/foo`` under mount ``/tmp/u/copper`` is
    ``/tmp/u/copper/lus/flare/foo``.
    """
    mount = mount.rstrip("/")
    return mount + "/" + path.lstrip("/")


def default_mount(jobid: str | None, user: str | None = None) -> str:
    """Default mount path: ``/tmp/$USER/copper-$PBS_JOBID`` (job-unique)."""
    user = user or os.environ.get("USER") or os.environ.get("USERNAME") or "user"
    suffix = _safe_token(jobid) if jobid else "job"
    return f"/tmp/{user}/copper-{suffix}"


def default_log_dir(jobid: str | None) -> str:
    """Default log dir: ``${PBS_O_WORKDIR:-cwd}/copper-<jobid>``."""
    base = os.environ.get("PBS_O_WORKDIR") or os.getcwd()
    suffix = _safe_token(jobid) if jobid else "run"
    return str(Path(base) / f"copper-{suffix}")


def _safe_token(value: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in str(value))


def default_routed_paths() -> list[str]:
    """Default path to route through Copper: this interpreter's site-packages.

    Raises :class:`CopperError` if the purelib path cannot be determined
    unambiguously, rather than silently routing nothing (or everything).
    """
    purelib = sysconfig.get_path("purelib")
    if not purelib:
        raise CopperError(
            "Could not determine this interpreter's site-packages via "
            "sysconfig. Pass --copper-path explicitly."
        )
    p = Path(purelib)
    if not p.is_absolute():
        raise CopperError(
            f"sysconfig reported a non-absolute purelib path ({purelib!r}). "
            "Pass --copper-path explicitly."
        )
    if not p.is_dir():
        raise CopperError(
            f"Default site-packages path {purelib!r} does not exist. "
            "Pass --copper-path explicitly."
        )
    return [str(p)]


def _find_on_path(names: Sequence[str]) -> str | None:
    for name in names:
        found = shutil.which(name)
        if found:
            return found
    return None


def _find_via_module(module: str, names: Sequence[str]) -> str | None:
    # Probe each candidate in turn; first one that resolves wins.
    for name in names:
        probe = (
            f"module load {shlex.quote(module)} >/dev/null 2>&1 || exit 1; "
            f"command -v {shlex.quote(name)}"
        )
        try:
            out = subprocess.run(
                ["bash", "-lc", probe],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        path = out.stdout.strip().splitlines()[0].strip() if out.stdout.strip() else ""
        if out.returncode == 0 and path:
            return path
    return None


def _paired_stop(launch: str) -> str | None:
    """Return the stop script that ships next to *launch*, if present.

    ``launch_copper_aurora.sh`` pairs with ``stop_copper_aurora.sh`` in the
    same directory; searching for the stopper independently could pick one
    from a different Copper installation and leave this one running.
    """
    head, name = os.path.split(launch)
    if not name.startswith("launch_"):
        return None
    cand = os.path.join(head, "stop_" + name[len("launch_"):])
    return cand if os.path.isfile(cand) and os.access(cand, os.X_OK) else None


def _resolve_scripts(module: str) -> tuple[str, str]:
    """Locate the Copper start/stop scripts, loading the module if needed.

    The stop script is taken from the launcher's own directory when one is
    there, so start and stop always come from the same installation.
    """
    def _from_path() -> tuple[str, str] | None:
        launch = _find_on_path(_LAUNCH_CANDIDATES)
        if launch:
            stop = _paired_stop(launch) or _find_on_path(_STOP_CANDIDATES)
            if stop:
                return launch, stop
        return None

    def _from_module() -> tuple[str, str] | None:
        launch = _find_via_module(module, _LAUNCH_CANDIDATES)
        if launch:
            stop = _paired_stop(launch) or _find_via_module(module, _STOP_CANDIDATES)
            if stop:
                return launch, stop
        return None

    # An explicit --copper-module wins over whatever Copper is already on
    # PATH, so the scripts match the module _sh() loads at run time.
    order = (
        (_from_path, _from_module)
        if module == DEFAULT_MODULE
        else (_from_module, _from_path)
    )
    for find in order:
        pair = find()
        if pair:
            return pair
    raise CopperError(
        f"Copper launcher scripts not found (tried {', '.join(_LAUNCH_CANDIDATES)}). "
        f"Install/load the Copper module (`module load {module}`) before "
        f"`ezpz launch --copper`."
    )


def prepare_copper_config(
    *,
    paths: Sequence[str] | None = None,
    mount: str | None = None,
    log_dir: str | None = None,
    module: str = DEFAULT_MODULE,
    environ: dict[str, str] | None = None,
    require_pbs: bool = True,
    address_book: str = "facility",
) -> CopperConfig:
    """Validate inputs and return a :class:`CopperConfig`.

    Raises :class:`CopperError` with an actionable message on any problem.
    """
    env = os.environ if environ is None else environ

    if address_book not in ADDRESS_BOOK_SOURCES:
        raise CopperError(
            f"--copper-address-book must be one of {', '.join(ADDRESS_BOOK_SOURCES)}; "
            f"got {address_book!r}."
        )


    if require_pbs:
        jobid = env.get("PBS_JOBID")
        if not jobid:
            if env.get("SLURM_JOB_ID"):
                raise CopperError(
                    "--copper currently supports PBS (Aurora) allocations only; "
                    "found SLURM_JOB_ID but no PBS_JOBID."
                )
            raise CopperError(
                "--copper requires an active PBS allocation (PBS_JOBID is unset). "
                "Run inside `qsub -I` or a PBS job script."
            )
    else:
        jobid = env.get("PBS_JOBID") or env.get("SLURM_JOB_ID")

    mount = mount or env.get(_MOUNT_ENV) or default_mount(jobid)
    if not os.path.isabs(mount):
        raise CopperError(f"--copper-mount must be an absolute path, got {mount!r}.")
    if any(c in mount for c in "\n\r\x00"):
        raise CopperError(f"--copper-mount contains a control character: {mount!r}")
    mount = mount.rstrip("/")
    if not mount:
        raise CopperError("--copper-mount cannot be the filesystem root '/'.")

    log_dir = log_dir or default_log_dir(jobid)
    if not os.path.isabs(log_dir):
        raise CopperError(f"--copper-log-dir must be an absolute path, got {log_dir!r}.")
    if any(c in log_dir for c in "\n\r\x00"):
        raise CopperError(f"--copper-log-dir contains a control character: {log_dir!r}")

    raw_paths: Sequence[str]
    if paths:
        raw_paths = list(paths)
    elif env.get(_PATHS_ENV):
        raw_paths = [p for p in env[_PATHS_ENV].split(os.pathsep) if p]
    else:
        raw_paths = default_routed_paths()

    resolved: list[str] = []
    seen: set[str] = set()
    for raw in raw_paths:
        p = Path(raw).expanduser()
        if not p.is_absolute():
            raise CopperError(f"--copper-path must be absolute, got {raw!r}.")
        rp = str(p).rstrip("/") or "/"
        if any(c in rp for c in "\n\r\x00"):
            raise CopperError(f"--copper-path contains a control character: {raw!r}")
        if not os.path.isdir(rp):
            raise CopperError(f"--copper-path {rp!r} is not a directory.")
        if rp not in seen:
            seen.add(rp)
            resolved.append(rp)
    if not resolved:
        raise CopperError("No paths to route through Copper. Pass --copper-path PATH.")

    launch_script, stop_script = _resolve_scripts(module)

    return CopperConfig(
        mount=mount,
        log_dir=log_dir,
        paths=tuple(resolved),
        launch_script=launch_script,
        stop_script=stop_script,
        module=module,
        address_book=address_book,
    )


def _sh(script: str, module: str, args: Sequence[str]) -> list[str]:
    """Argv to run *script* with the Copper module loaded.

    The ALCF launcher scripts read ``$COPPER_ROOT`` and friends from the
    module environment, so always go through a login shell that loads the
    module rather than exec'ing the script directly.
    """
    quoted = " ".join(shlex.quote(a) for a in args)
    inner = (
        f"module load {shlex.quote(module)} >/dev/null 2>&1 && "
        f"exec {shlex.quote(script)} {quoted}"
    )
    return ["bash", "-lc", inner]


DEFAULT_START_TIMEOUT_S = 1800.0


def _start_timeout() -> float:
    """Seconds to wait for the Copper launcher (``EZPZ_COPPER_START_TIMEOUT``)."""
    raw = os.environ.get("EZPZ_COPPER_START_TIMEOUT", "")
    try:
        val = float(raw)
    except ValueError:
        return DEFAULT_START_TIMEOUT_S
    return val if val > 0 else DEFAULT_START_TIMEOUT_S


def start_copper(config: CopperConfig) -> float:
    """Start the Copper service; return elapsed seconds.

    Raises :class:`CopperError` if the launcher exits non-zero or does not
    finish within ``EZPZ_COPPER_START_TIMEOUT`` seconds (default 1800).
    """
    os.makedirs(config.log_dir, exist_ok=True)
    args = ["-d", config.log_dir, "-v", config.mount]
    if config.address_book != "facility":
        args += ["-a", config.address_book]
    argv = _sh(config.launch_script, config.module, args)
    logger.info("Starting Copper: %s", shlex.join(argv))
    t0 = time.perf_counter()
    timeout = _start_timeout()
    try:
        proc = subprocess.run(
            argv, capture_output=True, text=True, check=False, timeout=timeout
        )
    except subprocess.TimeoutExpired as exc:
        raise CopperError(
            f"{config.launch_script} did not finish within {timeout:.0f}s "
            "(set EZPZ_COPPER_START_TIMEOUT to raise the limit)"
        ) from exc
    except FileNotFoundError as exc:
        raise CopperError(
            f"could not execute bash to launch {config.launch_script}: {exc}"
        ) from exc
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-20:]
        raise CopperError(
            f"{config.launch_script} exited with {proc.returncode} after {dt:.1f}s:\n"
            + "\n".join(tail)
        )
    logger.info(
        "Copper ready in %.1fs (mount=%s, logs=%s)", dt, config.mount, config.log_dir
    )
    return dt


def stop_copper(config: CopperConfig) -> None:
    """Stop the Copper service. Never raises; logs on failure."""
    argv = _sh(config.stop_script, config.module,
               ["-d", config.log_dir, "-v", config.mount])
    logger.info("Stopping Copper: %s", shlex.join(argv))
    try:
        proc = subprocess.run(argv, capture_output=True, text=True, check=False, timeout=300)
    except FileNotFoundError:
        logger.warning("bash not found; leaving Copper running.")
        return
    except subprocess.TimeoutExpired:
        logger.warning("%s timed out after 300s; leaving Copper running.", config.stop_script)
        return
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-10:]
        logger.warning(
            "%s exited with %s:\n%s", config.stop_script, proc.returncode, "\n".join(tail)
        )


_WRAP_SCRIPT = (
    'export PYTHONPATH="$1${PYTHONPATH:+:$PYTHONPATH}"; shift; exec "$@"'
)


def copper_prefix(config: CopperConfig) -> list[str]:
    """Return launcher-argument tokens that route the child through Copper.

    The returned tokens expand to a bash shim placed between the MPI
    launcher and the user command. Each rank then exports a ``PYTHONPATH``
    of ``<mount><path>[:<mount><path2>...][:$PYTHONPATH]`` before
    ``exec``-ing the real command. The parent process environment is
    left untouched.
    """
    joined = os.pathsep.join(config.mounted_paths)
    return ["bash", "-c", _WRAP_SCRIPT, "ezpz-copper", joined]


def describe_config(config: CopperConfig) -> list[str]:
    """Human-readable lines describing the routing, for ``--help``/logs."""
    lines = [
        f"Copper mount: {config.mount}",
        f"Copper logs:  {config.log_dir}",
        f"Address book: {config.address_book}",
    ]
    for src, dst in zip(config.paths, config.mounted_paths):
        lines.append(f"  {src} -> {dst}")
    return lines
