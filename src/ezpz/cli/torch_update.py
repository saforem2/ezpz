"""``ezpz update torch`` -- refresh the PyTorch stack in the active env.

The plain ``ezpz update`` upgrades the ``ezpz-ai`` distribution; this module
handles the orthogonal question of the PyTorch stack itself, which is the
part that actually needs to know what accelerator the host has.

Why not just ``uv pip install --upgrade torch``? Because the right wheel
depends on the machine. PyPI's default linux build is a CUDA variant of
one specific version; on an Intel XPU box (Aurora/Sunspot) or a CUDA box
with a different CUDA major/minor than that default, a blind upgrade can
silently swap in an unusable build. uv's ``--torch-backend`` flag rewrites
the index for the ``torch`` ecosystem packages, so pass the value that
matches the hardware.

Resolution order for the backend:

1. ``--torch-backend`` on the command line, if given.
2. The installed torch build, if any: ``+xpu``/``+rocm`` local-version
   tags and ``torch.version.cuda`` map to an equivalent backend. Keeping
   the existing build's family is the least surprising upgrade.
3. Hardware probing: ``nvidia-smi`` (parses its ``CUDA Version:``),
   ``xpu-smi``, otherwise ``auto`` and let uv decide.
"""

from __future__ import annotations

import glob
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

# Backends uv knows about (uv >= 0.5, `uv pip install --help`). Kept as a
# constant so an unknown CUDA version can fall back to the nearest one we
# know instead of emitting a flag uv will reject.
UV_TORCH_BACKENDS = (
    "auto", "cpu", "xpu",
    *[f"cu{v}" for v in (
        132, 130, 129, 128, 126, 125, 124, 123, 122, 121, 120, 119, 118,
        117, 116, 115, 114, 113, 112, 111, 110, 102, 101, 100, 92, 91, 90,
        80,
    )],
    *[f"rocm{v}" for v in (
        "7.2", "7.1", "7.0", "6.4", "6.3", "6.2.4", "6.2", "6.1", "6.0",
        "5.7", "5.6", "5.5", "5.4.2", "5.4", "5.3", "5.2", "5.1.1", "4.2",
        "4.1", "4.0.1",
    )],
)

TORCH_PACKAGES = ("torch", "torchvision", "torchaudio")

# pip fallback: download.pytorch.org hosts per-backend wheel indexes.
_PIP_INDEX = {
    "cpu": "https://download.pytorch.org/whl/cpu",
    "xpu": "https://download.pytorch.org/whl/xpu",
}


def _backend_from_torch_build(version: str, cuda: str | None) -> str | None:
    """Map an installed torch version to a uv torch-backend, or None."""
    local = version.split("+", 1)[1] if "+" in version else ""
    if local.startswith("xpu"):
        return "xpu"
    if local.startswith("rocm"):
        rocm = local[len("rocm"):]
        return f"rocm{rocm}" if f"rocm{rocm}" in UV_TORCH_BACKENDS else None
    if local.startswith("cpu"):
        return "cpu"
    if cuda:
        m = re.match(r"(\d+)\.(\d+)", str(cuda))
        if m:
            major, minor = int(m.group(1)), int(m.group(2))
            return _nearest_cuda_backend(major, minor)
    return None


def _cu_key(backend: str) -> tuple[int, int]:
    digits = backend[2:]
    # cuXYY = CUDA X.YY; minor is always a single trailing digit here
    # (cu80, cu92, cu118, cu124, cu121, cu130, ...).
    return (int(digits[:-1]), int(digits[-1]))


def _nearest_cuda_backend(major: int, minor: int) -> str | None:
    """Pick the newest known cu<major><minor> not newer than the target."""
    want = (major, minor)
    known = sorted(
        (b for b in UV_TORCH_BACKENDS if b.startswith("cu")),
        key=_cu_key,
        reverse=True,
    )
    for cand in known:
        if _cu_key(cand) <= want:
            return cand
    return None


def installed_torch_info() -> tuple[str, str | None] | None:
    """Return (version, cuda_version) for installed torch, else None."""
    try:
        import torch
    except Exception:
        return None
    try:
        return str(torch.__version__), getattr(torch.version, "cuda", None)
    except Exception:
        return None


def _run_quiet(cmd: list[str], timeout: float = 15.0) -> str | None:
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout


def _cuda_version_from_nvidia_smi(text: str) -> tuple[int, int] | None:
    m = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", text)
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


def detect_torch_backend() -> tuple[str, str]:
    """Detect the right ``--torch-backend`` for this machine.

    Returns:
        ``(backend, reason)`` where ``backend`` is a value accepted by
        ``uv pip install --torch-backend`` and ``reason`` explains how it
        was chosen (for ``--dry-run`` / ``--check`` output).
    """
    info = installed_torch_info()
    if info is not None:
        version, cuda = info
        backend = _backend_from_torch_build(version, cuda)
        if backend:
            detail = f"torch {version}" + (f" (CUDA {cuda})" if cuda else "")
            return backend, f"installed {detail} -> keeping the same build family"
        return "auto", f"installed torch {version} but its backend is unrecognized"

    smi = shutil.which("nvidia-smi")
    if smi:
        out = _run_quiet([smi])
        parsed = _cuda_version_from_nvidia_smi(out) if out else None
        if parsed:
            backend = _nearest_cuda_backend(*parsed)
            if backend:
                return backend, f"nvidia-smi reports CUDA {parsed[0]}.{parsed[1]}"
        return "auto", "nvidia-smi present but CUDA version unreadable"

    if platform.system() == "Darwin":
        # PyPI macOS wheels ship MPS; uv's auto resolution is right here.
        return "auto", "macOS (PyPI wheel carries MPS support)"

    if shutil.which("xpu-smi") or glob.glob("/dev/dri/renderD*"):
        # Heuristic: Intel accelerators expose render nodes; without
        # xpu-smi we can't confirm the vendor, so only trust the tool.
        if shutil.which("xpu-smi"):
            return "xpu", "xpu-smi found on PATH"

    return "auto", "no accelerator detected (or not identifiable); letting uv decide"


def installed_torch_packages() -> list[str]:
    """Return the subset of TORCH_PACKAGES installed in this env."""
    from importlib import metadata

    found = []
    for name in TORCH_PACKAGES:
        try:
            metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
        found.append(name)
    return found


def torch_install_cmd(
    backend: str, packages: list[str], python: str | None = None
) -> list[str]:
    """Build the install command, preferring uv with a pip fallback."""
    py = python or sys.executable
    uv = shutil.which("uv")
    if uv:
        return [
            uv, "pip", "install", "--python", py, "--upgrade",
            "--torch-backend", backend, *packages,
        ]
    index = _PIP_INDEX.get(backend)
    if index:
        return [py, "-m", "pip", "install", "--upgrade", "--index-url", index,
                *packages]
    if backend == "auto":
        return [py, "-m", "pip", "install", "--upgrade", *packages]
    # cuXXX / rocmX.Y: point pip at the matching PyTorch wheel index.
    return [
        py, "-m", "pip", "install", "--upgrade",
        "--index-url", f"https://download.pytorch.org/whl/{backend}",
        *packages,
    ]

# Installed into the target environment by `ezpz update torch --fix-ld-library-path`.
LIBPATH_FIX_MODULE = "_ezpz_torch_libpath_fix"
LIBPATH_FIX_PTH = "ezpz_torch_libpath_fix.pth"
LIBPATH_FIX_PAYLOAD = "import _ezpz_torch_libpath_fix" + "\n"


def _current_site_packages() -> list[Path]:
    import site

    # Only directories the target interpreter actually reads at startup.
    # The user-site directory is ignored by venvs (ENABLE_USER_SITE is
    # False inside a virtualenv), so writing the preload there would be
    # silently inert; asking the target interpreter is the only reliable
    # way to know what it reads.
    dirs = [Path(p) for p in site.getsitepackages()]
    if getattr(site, "ENABLE_USER_SITE", False):
        try:
            user = site.getusersitepackages()
        except Exception:
            user = None
        if user:
            dirs.append(Path(user))
    return dirs


def _same_interpreter(a: str, b: str) -> bool:
    """True when *a* refers to the same interpreter invocation as *b*.

    venv `bin/python` symlinks into a shared, uv-managed base install, so
    ``realpath`` cannot distinguish two venvs stacked on one base -- use
    ``sys.prefix``, which is what actually defines the environment.
    """
    wa, wb = os.path.abspath(a), os.path.abspath(b)
    if wa == wb:
        return True
    code = "import json,sys;print(json.dumps(sys.prefix))"
    out = _run_quiet([a, "-c", code], timeout=30)
    if not out:
        return False
    try:
        import json

        prefix_a = json.loads(out.strip())
    except Exception:
        return False
    return bool(prefix_a) and os.path.realpath(prefix_a) == os.path.realpath(
        getattr(sys, "prefix", "")
    )


_ENV_PROBE = (
    "import json, site, sys\n"
    "paths = list(site.getsitepackages())\n"
    "if getattr(site, 'ENABLE_USER_SITE', False):\n"
    "    user = site.getusersitepackages()\n"
    "    if user: paths.append(user)\n"
    "print(json.dumps({'prefix': sys.prefix, 'base_prefix': sys.base_prefix,"
    " 'prefix_isolated': bool(sys.prefix) and sys.prefix != sys.base_prefix,"
    " 'paths': paths}))\n"
)


def _probe_interpreter(python: str) -> dict | None:
    out = _run_quiet([python, "-c", _ENV_PROBE], timeout=30)
    if not out:
        return None
    try:
        import json

        data = json.loads(out.strip())
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    return data


def _in_own_environment() -> bool:
    if os.environ.get("VIRTUAL_ENV") or os.environ.get("CONDA_PREFIX"):
        return True
    prefix = getattr(sys, "prefix", "")
    base = getattr(sys, "base_prefix", prefix)
    return bool(prefix) and prefix != base


def _site_packages_dirs(python: str | None = None) -> list[Path]:
    """Return importable site-packages directories for *python*.

    Asks the interpreter itself when targeting a different one; for the
    running interpreter, answer in-process without spawning anything.
    """
    if python is None:
        return _current_site_packages()
    if _same_interpreter(python, sys.executable):
        return _current_site_packages()
    probe = _probe_interpreter(python)
    if not probe:
        # Do NOT fall back to this interpreter's site-packages: installing into
        # the wrong environment is worse than failing loudly.
        return []
    dirs = [Path(p) for p in probe.get("paths", []) if p]
    return dirs


def _is_isolated_python_probed(python: str) -> bool | None:
    probe = _probe_interpreter(python)
    if probe is None:
        return None
    if "prefix_isolated" in probe:
        return bool(probe["prefix_isolated"])
    prefix = probe.get("prefix") or ""
    base = probe.get("base_prefix") or prefix
    return bool(prefix) and prefix != base


def is_isolated_python(python: str | None = None) -> bool:
    """True when *python* runs in its own environment (venv/conda/virtualenv).

    Repairs that write into site-packages must never touch a shared,
    system-owned interpreter. For the current interpreter we can answer
    in-process; for a foreign one we ask it.
    """
    if python is None:
        return _in_own_environment()
    if _same_interpreter(python, sys.executable):
        return _in_own_environment()
    probed = _is_isolated_python_probed(python)
    return bool(probed)


def libpath_fix_targets(python: str | None = None) -> tuple[Path, Path]:
    """Return ``(module_path, pth_path)`` for the first writable site-packages.

    Raises :class:`RuntimeError` when *python* is not an isolated
    environment, or no writable site-packages directory exists: installing a
    startup hook into a shared interpreter affects every user of it.
    """
    if not is_isolated_python(python):
        raise RuntimeError(
            "refusing to install the preload into a non-isolated interpreter; "
            "activate a virtualenv (or conda env) first"
        )
    dirs = _site_packages_dirs(python)
    if not dirs:
        raise RuntimeError("could not determine site-packages for this interpreter")
    writable = [d for d in dirs if os.access(d, os.W_OK)]
    existing = [d for d in writable if d.is_dir()]
    chosen = (existing or writable or [None])[0]
    if chosen is None:
        raise RuntimeError(
            "no writable site-packages directory found for "
            + (python or "this interpreter")
            + "; refusing to install the preload"
        )
    return chosen / f"{LIBPATH_FIX_MODULE}.py", chosen / LIBPATH_FIX_PTH


def libpath_fix_payload() -> str:
    """Return the source of the preload module shipped with ezpz."""
    from importlib import resources

    return (
        resources.files("ezpz")
        .joinpath("_torch_libpath_fix.py")
        .read_text(encoding="utf-8")
    )


def install_libpath_fix(
    python: str | None = None, *, dry_run: bool = False
) -> list[str]:
    """Install (or refresh) the startup preload in *python*'s environment.

    Returns the list of paths written (or that would be written).
    """
    module_path, pth_path = libpath_fix_targets(python)
    payload = libpath_fix_payload()
    targets = [module_path, pth_path]
    if dry_run:
        return [str(p) for p in targets]
    module_path.parent.mkdir(parents=True, exist_ok=True)
    # Module first, then the .pth that imports it: a reader that sees the
    # .pth must find the module. On failure between the two, roll back the
    # module so we never leave a half-installed pair.
    previous_module = module_path.read_bytes() if module_path.exists() else None
    previous_pth = pth_path.read_bytes() if pth_path.exists() else None
    try:
        module_path.write_bytes(payload.encode("utf-8"))
        tmp_pth = pth_path.with_suffix(pth_path.suffix + ".tmp")
        tmp_pth.write_text(LIBPATH_FIX_PAYLOAD, encoding="utf-8")
        os.replace(tmp_pth, pth_path)
    except Exception:
        # Roll back to the prior state (best effort) so we never leave a
        # .pth pointing at a missing or truncated module.
        try:
            if previous_module is None:
                module_path.unlink(missing_ok=True)
            else:
                module_path.write_bytes(previous_module)
            if previous_pth is None:
                pth_path.unlink(missing_ok=True)
            else:
                pth_path.write_bytes(previous_pth)
        except OSError:
            pass
        raise
    return [str(p) for p in targets]


def uninstall_libpath_fix(python: str | None = None) -> list[str]:
    """Remove the preload module and .pth; returns paths that were removed."""
    removed = []
    module_path, pth_path = libpath_fix_targets(python)
    # .pth first: this immediately disarms the import hook, so a failure
    # part-way through can never leave a .pth pointing at a missing module.
    for path in (pth_path, module_path):
        try:
            path.unlink()
        except FileNotFoundError:
            continue
        removed.append(str(path))
    return removed


def libpath_fix_status(python: str | None = None) -> dict:
    """Report the preload state without writing anything.

    Never raises: on a shared or read-only interpreter (for example a
    system conda base) the preload simply cannot be installed, and
    callers such as ``ezpz update --check`` must still succeed. The
    returned dict carries ``isolated``/``writable`` and, when the
    environment cannot host the preload, a human-readable ``error``.
    """
    try:
        module_path, pth_path = libpath_fix_targets(python)
    except RuntimeError as exc:
        return {
            "module": False,
            "pth": False,
            "module_path": None,
            "pth_path": None,
            "isolated": is_isolated_python(python),
            "error": str(exc),
        }
    return {
        "module": module_path.exists(),
        "pth": pth_path.exists(),
        "module_path": str(module_path),
        "pth_path": str(pth_path),
        "isolated": True,
        "error": None,
    }

