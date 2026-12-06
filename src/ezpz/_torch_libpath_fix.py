"""``ezpz update torch --fix-ld-library-path`` payload.

Installed into the target interpreter's ``site-packages`` as
``_ezpz_torch_libpath_fix.py`` plus a one-line ``.pth`` that imports it
at interpreter startup.

Background: on Aurora/Sunspot a torch wheel newer than the loaded
``frameworks``/oneAPI module ships its own Unified Runtime, SYCL, UMF
and TCM runtimes under ``<venv>/lib``. The module puts its older copies
on ``LD_LIBRARY_PATH``, and glibc resolves ``libsycl.so.9`` against
that stale copy, so ``import torch`` dies with::

    undefined symbol: urGraphGetIdExp, version LIBUR_LOADER_0.12

``LD_LIBRARY_PATH`` cannot be repaired from inside the process (glibc
reads it once at startup), but the venv's own libraries can be loaded
explicitly with ``RTLD_GLOBAL`` before torch dlopens them. The dynamic
loader then finds every needed symbol already satisfied and never falls
back to the stale system copies.

Rather than loading them eagerly in every interpreter (including
``pip --version`` and other processes that never touch torch), the
``.pth`` registers a meta-path finder that preloads the libraries the
first time anything imports ``torch`` -- i.e. as late as possible while
still being early enough to matter. Rank or ``OMPI_COMM_WORLD_RANK``
plays no role; every rank that imports torch needs this.

This module is intentionally dependency-free and must never raise: a
failure here would break *every* Python invocation in the venv,
including ones that never import torch. Any error exits silently.
Set ``EZPZ_TORCH_LIBPATH_FIX_DISABLE=1`` to turn the preload off
without uninstalling anything.
"""

from __future__ import annotations

import ctypes
import os
import sys

# Load order matters: dependencies before dependents. Only the
# UR/UMF/SYCL family -- the libraries whose system copies are too old on
# Aurora/Sunspot. We deliberately do NOT preload tcmalloc-style allocators
# (loading a second allocator process-wide can abort the process) nor the
# UR adapters, which the loader discovers itself.
_FAMILIES = (
    "libumf",
    "libur_loader",
    "libsycl",
)


def _candidate_dirs() -> list[str]:
    dirs = [os.path.join(sys.prefix, "lib")]
    try:
        import site

        for path in site.getsitepackages():
            dirs.append(os.path.join(path, "torch", "lib"))
        user = site.getusersitepackages()
        if user:
            dirs.append(os.path.join(user, "torch", "lib"))
    except Exception:
        pass
    # De-duplicate, preserving order.
    seen, out = set(), []
    for d in dirs:
        if d not in seen:
            seen.add(d)
            out.append(d)
    return out


def _find(prefix: str, dirs: list[str]) -> list[str]:
    matches: list[str] = []
    for d in dirs:
        try:
            names = os.listdir(d)
        except OSError:
            continue
        # Prefer the most-versioned file per directory (libfoo.so.0.1.2
        # beats libfoo.so); never load two variants of one soname family.
        found = [n for n in names if n.startswith(prefix) and ".so" in n]
        if found:
            best = max(found, key=lambda n: (n.count("."), len(n)))
            matches.append(os.path.join(d, best))
    return matches


def _preload() -> None:
    if os.environ.get("EZPZ_TORCH_LIBPATH_FIX_DISABLE") == "1":
        return
    dirs = _candidate_dirs()
    for family in _FAMILIES:
        for d in dirs:
            matches = _find(family, [d])
            if not matches:
                continue
            try:
                ctypes.CDLL(matches[0], mode=ctypes.RTLD_GLOBAL)
            except OSError:
                continue
            break  # one copy per family is enough


class _TorchPreloadFinder:
    """Meta-path finder that preloads the venv's UR/UMF/SYCL libs once,
    the first time ``torch`` (or a submodule) is imported."""

    _done = False

    def find_spec(self, fullname, path=None, target=None):
        # We never claim to find anything; we only preload as a side effect.
        if self._done:
            return None
        if fullname == "torch" or fullname.startswith("torch."):
            type(self)._done = True
            try:
                _preload()
            except Exception:
                pass
        return None


def _install() -> None:
    if os.environ.get("EZPZ_TORCH_LIBPATH_FIX_DISABLE") == "1":
        return
    finder = _TorchPreloadFinder()
    # Prepend so we run before the real finders; we never claim to find
    # anything, so import proceeds normally after the preload.
    sys.meta_path.insert(0, finder)


try:
    _install()
except Exception:
    pass
