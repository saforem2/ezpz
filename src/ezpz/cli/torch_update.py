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
import platform
import re
import shutil
import subprocess
import sys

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

