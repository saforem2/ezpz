"""Shared environment probes for ``ezpz doctor`` and ``ezpz fix``.

Kept separate from ``ezpz.doctor`` so the ``fix`` command can reuse the
same detection logic without importing the diagnostic CLI, and so the
probes can be unit-tested without touching the network or the loader.

Everything here must be cheap and must never raise: callers treat a
``ProbeResult`` as advisory. Network access (PyPI version checks) has a
short timeout and degrades to status ``"unknown"``.
"""

from __future__ import annotations

import importlib.metadata
import json
import os
import re
import sys
import urllib.request
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path
from typing import Callable, Optional

Status = str  # "ok" | "warning" | "error" | "unknown"

_SYCL_RE = re.compile(r"libsycl\.so|urGraphGetIdExp|LIBUR_LOADER")


@dataclass(frozen=True)
class ProbeResult:
    name: str
    status: Status
    message: str
    remedy: Optional[str] = None
    details: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Finding the active virtualenv and its library directories
# ---------------------------------------------------------------------------

def _env(environ: Optional[dict]) -> dict:
    """Overlay *environ* onto os.environ (passed dict wins per-key)."""
    env = dict(os.environ)
    if environ:
        env.update(environ)
    return env


def venv_root(environ: Optional[dict] = None) -> Optional[Path]:
    """Return the active virtualenv root, or None inside a system Python."""
    env = _env(environ)
    venv = env.get("VIRTUAL_ENV")
    if venv:
        path = Path(venv)
        return path if path.is_dir() else None
    prefix, base = Path(sys.prefix), Path(sys.base_prefix)
    return prefix if prefix != base else None


def _site_packages(root: Path) -> list[Path]:
    out: list[Path] = []
    for candidate in (root / "lib", root / "Lib"):
        if not candidate.is_dir():
            continue
        out.extend(candidate.glob("site-packages"))
        out.extend(candidate.glob("python*/site-packages"))
    return out


def venv_lib_dirs(root: Path) -> list[Path]:
    dirs = [root / "lib"]
    site = _site_packages(root)
    dirs.extend(site)
    # torch ships its own runtime under site-packages/torch/lib
    dirs.extend(sp / "torch" / "lib" for sp in site)
    return [d for d in dirs if d.is_dir()]


def ld_library_path(environ: Optional[dict] = None) -> list[str]:
    env = _env(environ)
    raw = env.get("LD_LIBRARY_PATH", "")
    return [p for p in (os.path.normpath(p) for p in raw.split(os.pathsep)) if p]


def _has_glob(directory: Path, pattern: str) -> bool:
    try:
        return any(directory.glob(pattern))
    except OSError:
        return False


def _dir_has_runtime(path: Path) -> bool:
    return _has_glob(path, "libsycl.so*") or _has_glob(path, "libur_loader.so*")


def find_conflicting_ld_entries(
    root: Path, environ: Optional[dict] = None
) -> list[str]:
    """LD_LIBRARY_PATH entries outside the venv that ship a SYCL/UR runtime."""
    venv_libs = {str(p.resolve()) for p in venv_lib_dirs(root)}
    conflicts: list[str] = []
    for entry in ld_library_path(environ):
        p = Path(entry)
        if not p.is_dir():
            continue
        resolved = str(p.resolve())
        if resolved in venv_libs or resolved.startswith(str(root.resolve()) + os.sep):
            continue
        if _dir_has_runtime(p):
            conflicts.append(entry)
    return conflicts


def preload_installed(root: Path) -> bool:
    return any((sp / "ezpz_torch_libpath_fix.pth").is_file() for sp in _site_packages(root))


# ---------------------------------------------------------------------------
# LD_LIBRARY_PATH / stale oneAPI runtime
# ---------------------------------------------------------------------------

def probe_ld_library_path(
    environ: Optional[dict] = None,
    import_torch: Optional[Callable[[], object]] = None,
) -> ProbeResult:
    """Detect stale system oneAPI shadowing the venv's UR/SYCL/UR-adapter runtime.

    ``import_torch`` is optional and off by default: importing torch from a
    doctor/diagnostic probe would be slow and can abort a job that never
    asked about torch. Pass a callable (e.g. ``lambda: __import__("torch")``)
    to escalate the severity to ``error`` when the import actually fails.
    """
    root = venv_root(environ)
    if root is None:
        return ProbeResult(
            name="ld-library-path",
            status="ok",
            message="Not running in a virtual environment; nothing to shadow.",
        )
    if not any(_dir_has_runtime(d) for d in venv_lib_dirs(root)):
        return ProbeResult(
            name="ld-library-path",
            status="ok",
            message="Venv ships no UR/SYCL runtime; preload not applicable.",
        )
    conflicts = find_conflicting_ld_entries(root, environ)
    if not conflicts:
        return ProbeResult(
            name="ld-library-path",
            status="ok",
            message="No external oneAPI runtime ahead of the venv on LD_LIBRARY_PATH.",
        )
    detail = ", ".join(conflicts)
    if preload_installed(root):
        return ProbeResult(
            name="ld-library-path",
            status="ok",
            message=f"System runtime on LD_LIBRARY_PATH ({detail}), but the ezpz preload is installed.",
            details={"conflicts": conflicts},
        )
    imp_error: Optional[str] = None
    if import_torch is not None:
        try:
            import_torch()
        except Exception as exc:  # noqa: BLE001 - any import failure is diagnostic
            imp_error = f"{type(exc).__name__}: {exc}"
    if imp_error and _SYCL_RE.search(imp_error):
        return ProbeResult(
            name="ld-library-path",
            status="error",
            message=(
                f"torch fails to import against the system runtime on "
                f"LD_LIBRARY_PATH ({detail}): {imp_error}"
            ),
            remedy="Run `ezpz fix ld-library-path` "
            "(or `ezpz update torch --fix-ld-library-path`).",
            details={"conflicts": conflicts, "import_error": imp_error},
        )
    return ProbeResult(
        name="ld-library-path",
        status="warning",
        message=(
            f"System oneAPI on LD_LIBRARY_PATH precedes a newer venv runtime ({detail}). "
            "Import may fail or silently bind stale symbols."
        ),
        remedy="Run `ezpz fix ld-library-path` to pin the venv runtime via a site-packages preload.",
        details={"conflicts": conflicts, "import_error": imp_error},
    )


# ---------------------------------------------------------------------------
# Intel MPI (impi-rt) shipped by pip wheels
# ---------------------------------------------------------------------------

def _normalize_dist_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def intel_mpi_reverse_deps(dist_name: str = "impi-rt") -> list[str]:
    target = _normalize_dist_name(dist_name)
    reverse: list[str] = []
    for dist in importlib.metadata.distributions():
        for req in dist.requires or []:
            head = req.split(";", 1)[0].strip()
            name = re.split(r"[\s(<>=!~\[]", head, maxsplit=1)[0]
            if _normalize_dist_name(name) == target:
                reverse.append(dist.metadata["Name"] or "unknown")
                break
    return sorted(set(reverse))


def probe_intel_mpi(environ: Optional[dict] = None) -> ProbeResult:
    """Detect Intel MPI (impi-rt) coexisting with the system MPICH."""
    try:
        dist = metadata.distribution("impi-rt")
    except metadata.PackageNotFoundError:
        return ProbeResult(
            name="intel-mpi",
            status="ok",
            message="impi-rt not installed; no Intel MPI shadowing risk.",
        )
    version = dist.version
    reverse = intel_mpi_reverse_deps("impi-rt")
    reverse_note = ", ".join(reverse) if reverse else "nothing"
    env = _env(environ)
    system = env.get("LMOD_MPI_NAME") or env.get("MPI_NAME") or ""
    system_note = f" System MPI module: {system}." if system else ""
    if reverse:
        return ProbeResult(
            name="intel-mpi",
            status="warning",
            message=(
                f"impi-rt {version} installed (required by: {reverse_note})."
                f"{system_note} Its libmpi.so.12 can shadow the system MPICH on LD_LIBRARY_PATH."
            ),
            remedy=(
                f"Only remove it if you don't need it: `ezpz fix mpi --force` "
                f"(uninstalls impi-rt despite {reverse_note}). "
                "Prefer keeping it and keeping the venv's lib off LD_LIBRARY_PATH."
            ),
            details={"version": version, "reverse_deps": reverse},
        )
    return ProbeResult(
        name="intel-mpi",
        status="warning",
        message=(
            f"impi-rt {version} installed with no reverse dependencies."
            f"{system_note} It can shadow the system MPICH on LD_LIBRARY_PATH."
        ),
        remedy="Run `ezpz fix mpi` to uninstall it.",
        details={"version": version, "reverse_deps": reverse},
    )


# ---------------------------------------------------------------------------
# Staleness of torch and ezpz themselves (network; degrades to "unknown")
# ---------------------------------------------------------------------------

def _installed_version(name: str) -> Optional[str]:
    try:
        return metadata.version(name)
    except Exception:
        return None


def _in_batch_job() -> bool:
    return any(
        os.environ.get(v)
        for v in ("PBS_NODEFILE", "PBS_JOBID", "SLURM_JOB_ID", "SLURM_JOBID")
    )


def _latest_torch_release(timeout: float = 5.0) -> Optional[str]:
    """Latest non-yanked torch on PyPI, or None when unreachable."""
    from ezpz.cli.update_cmd import _version_key

    if _in_batch_job():
        return None
    try:
        with urllib.request.urlopen(
            "https://pypi.org/pypi/torch/json", timeout=timeout
        ) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None
    best: Optional[str] = None
    for name, files in (data.get("releases") or {}).items():
        if not files or all(f.get("yanked", False) for f in files):
            continue
        if best is None or _version_key(name) > _version_key(best):
            best = name
    return best


def _probe_update(name, dist, remedy, latest_fn):
    from ezpz.cli.update_cmd import _version_key

    if _in_batch_job():
        return ProbeResult(
            name=name,
            status="unknown",
            message="Update check skipped inside a batch job (no outbound network assumed).",
            remedy="Run `ezpz doctor` on a login node.",
        )
    installed = _installed_version(dist)
    if installed is None:
        return ProbeResult(
            name=name, status="ok",
            message=f"{dist} not installed; nothing to compare.",
        )
    latest = latest_fn()
    if latest is None:
        return ProbeResult(
            name=name,
            status="unknown",
            message="Could not reach PyPI to check for updates.",
            remedy="Check network access, or retry later.",
        )
    base = re.match(r"[\d.]+", installed)
    cmp_installed = base.group(0) if base else installed
    if _version_key(latest) > _version_key(cmp_installed):
        return ProbeResult(
            name=name,
            status="warning",
            message=f"{dist} {installed} installed; latest on PyPI is {latest}.",
            remedy=remedy,
        )
    return ProbeResult(
        name=name,
        status="ok",
        message=f"{dist} {installed} is current (latest: {latest}).",
    )


def probe_torch_update() -> ProbeResult:
    return _probe_update(
        "torch-update",
        "torch",
        "Run `ezpz update torch` (add --fix-ld-library-path on Aurora/Sunspot).",
        _latest_torch_release,
    )


def probe_ezpz_update() -> ProbeResult:
    from ezpz.cli.update_cmd import _latest_release

    return _probe_update(
        "ezpz-update",
        "ezpz-ai",
        "Run `ezpz update` to upgrade.",
        _latest_release,
    )
