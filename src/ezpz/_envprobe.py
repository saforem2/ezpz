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
import urllib.error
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


def _glob(directory: Path, pattern: str) -> list[Path]:
    try:
        return list(directory.glob(pattern))
    except OSError:
        return []


# SONAME families the stale oneAPI runtime gets confused about. The first
# component (the soname major) is what the dynamic loader matches against,
# so version comparison is done on that, not on the full triple.
_RUNTIME_FAMILIES = ("libsycl.so", "libur_loader.so", "libumf.so")

_SOVERSION_RE = re.compile(r"^(?P<soname>lib[A-Za-z0-9_+.-]+\.so)(?P<ver>(\.\d+)*)$")


def _soversions(path: Path) -> dict[str, int]:
    """Map soname family -> highest numeric suffix seen in *path*.

    ``libsycl.so.9.0.0`` and ``libsycl.so.9`` both describe the ``libsycl.so``
    family at version 9. A bare ``.so`` (dev symlink) carries no version and is
    ignored for comparison purposes.
    """
    out: dict[str, int] = {}
    for family in _RUNTIME_FAMILIES:
        best: Optional[int] = None
        for child in _glob(path, family + "*"):
            m = _SOVERSION_RE.match(child.name)
            if not m or m.group("soname") != family:
                continue
            parts = [int(x) for x in m.group("ver").split(".") if x]
            if not parts:
                continue
            major = parts[0]
            if best is None or major > best:
                best = major
        if best is not None:
            out[family] = best
    return out


def _dir_has_runtime(path: Path) -> bool:
    return any(_glob(path, family + "*") for family in _RUNTIME_FAMILIES)


def _venv_runtime_max(root: Path) -> dict[str, int]:
    best: dict[str, int] = {}
    for directory in venv_lib_dirs(root):
        for family, major in _soversions(directory).items():
            if family not in best or major > best[family]:
                best[family] = major
    return best


def find_conflicting_ld_entries(
    root: Path, environ: Optional[dict] = None
) -> list[str]:
    """External LD_LIBRARY_PATH entries that shadow an *older* venv runtime.

    An external directory is only a conflict when it carries a runtime
    family the venv ships, at a *lower or equal* soname major than the
    venv's copy, and it appears *before* the venv's own lib directory in
    LD_LIBRARY_PATH. LD_LIBRARY_PATH is searched ahead of the loader's
    default paths, so an entry ahead of the venv wins the symbol; a newer
    or equal-or-compatible runtime supplies the symbols the venv needs and
    is not flagged.
    """
    venv_max = _venv_runtime_max(root)
    venv_lib_dirs_resolved = {str(p.resolve()) for p in venv_lib_dirs(root)}
    # Position of the first venv runtime directory on LD_LIBRARY_PATH.
    ld = ld_library_path(environ)
    venv_ld_positions = [
        i for i, e in enumerate(ld)
        if str(Path(e).resolve()) in venv_lib_dirs_resolved
        or str(Path(e).resolve()).startswith(str(root.resolve()) + os.sep)
    ]
    venv_first = min(venv_ld_positions) if venv_ld_positions else None

    conflicts: list[str] = []
    for idx, entry in enumerate(ld):
        p = Path(entry)
        if not p.is_dir():
            continue
        resolved = str(p.resolve())
        if resolved in venv_lib_dirs_resolved or resolved.startswith(str(root.resolve()) + os.sep):
            continue
        # Anything at or after the venv's own first entry cannot shadow it.
        if venv_first is not None and idx >= venv_first:
            continue
        external = _soversions(p)
        if not external:
            continue
        shadows = any(
            family in venv_max and ext_major <= venv_max[family]
            for family, ext_major in external.items()
        )
        # Venv ships no comparable runtime (e.g. CPU-only build) but an
        # external one is on the path ahead of nothing in particular: that
        # is still the runtime that will be loaded, so report it.
        if shadows or not venv_max:
            conflicts.append(entry)
    return conflicts


def _preload_disabled(environ: Optional[dict] = None) -> bool:
    env = _env(environ)
    return env.get("EZPZ_TORCH_LIBPATH_FIX_DISABLE", "") == "1"


def preload_installed(root: Path, environ: Optional[dict] = None) -> bool:
    """True only if the preload is present *and* will actually run.

    A bare ``.pth`` whose module was deleted leaves the interpreter intact
    (the import inside the ``.pth`` line fails silently at startup), but it
    also means the workaround is gone. Likewise an explicit disable env var
    turns the preload into a no-op. Both cases must read as "not installed"
    to callers that use this to decide whether to warn.
    """
    if _preload_disabled(environ):
        return False
    for sp in _site_packages(root):
        pth = sp / "ezpz_torch_libpath_fix.pth"
        module = sp / "_ezpz_torch_libpath_fix.py"
        if pth.is_file() and module.is_file():
            return True
    return False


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
    if preload_installed(root, environ):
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
    try:
        from packaging.requirements import InvalidRequirement, Requirement
    except Exception:
        Requirement = None  # type: ignore[assignment]

    def _applies(req_str: str) -> bool:
        if Requirement is None:
            # Without packaging we can't evaluate markers; fall back to the
            # conservative behaviour of reporting the requirement.
            return True
        try:
            req = Requirement(req_str)
        except InvalidRequirement:
            return True
        if req.marker is None:
            return True
        try:
            return bool(req.marker.evaluate())
        except Exception:
            return True

    for dist in importlib.metadata.distributions():
        for req in dist.requires or []:
            if Requirement is not None:
                try:
                    req_obj = Requirement(req)
                except InvalidRequirement:
                    continue
                if _normalize_dist_name(req_obj.name) != target:
                    continue
                if not _applies(req):
                    continue
            else:
                head = req.split(";", 1)[0].strip()
                name = re.split(r"[\s(<>=!~\[]", head, maxsplit=1)[0]
                if _normalize_dist_name(name) != target:
                    continue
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


def _urlopen_with_ca_fallback(url: str, timeout: float):
    """``urlopen`` tolerating macOS framework builds with a missing CA file."""
    import ssl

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


def _latest_torch_release(timeout: float = 5.0) -> Optional[str]:
    """Latest non-yanked, non-prerelease, interpreter-compatible torch."""
    from ezpz.cli.update_cmd import _select_release

    if _in_batch_job():
        return None
    try:
        with _urlopen_with_ca_fallback(
            "https://pypi.org/pypi/torch/json", timeout=timeout
        ) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None
    return _select_release(data.get("releases") or {})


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
    if _version_key(latest) > _version_key(installed):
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
