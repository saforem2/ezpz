"""``ezpz update torch --fix-ld-library-path`` payload.

Installed into the target interpreter's ``site-packages`` as
``_ezpz_torch_libpath_fix.py`` plus a one-line ``.pth``. The ``.pth`` runs at
interpreter startup (as ``.pth`` files do) but only registers a meta-path
finder; the libraries themselves are dlopen'ed at the first ``import torch``.

Background: on Aurora/Sunspot a torch wheel newer than the loaded
``frameworks``/oneAPI module ships its own Unified Runtime, SYCL and UMF
libraries under ``<venv>/lib``. The module puts its older copies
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
import re
import sys

# Load order matters: dependencies before dependents. The UR loader dlopen()s
# the level-zero adapter by soname at enumeration time, so the adapter must
# be covered too -- otherwise the venv's newer loader is paired with the
# stale system adapter (same soname, older build) and crashes inside
# urDeviceGet. We deliberately do NOT preload tcmalloc-style allocators
# (loading a second allocator process-wide can abort the process).
_FAMILIES = (
    "libumf",
    "libur_loader",
    "libur_adapter_level_zero",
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
    """Return the loadable shared object per directory for ``prefix``.

    Only real ELF shared objects are eligible: the filename must be
    ``<prefix>.so[.<version...>]`` with all-numeric version components.
    That rules out ``.gdb.py`` helpers, ``.bc`` bitcode, ``.o`` objects and
    ``libfoo.so.unstripped`` debug copies, all of which ship next to the real
    libraries in oneAPI runtime directories and would either fail to dlopen or
    load the wrong thing. Within a directory, prefer the most fully-versioned
    object (``libfoo.so.1.2.3`` beats ``libfoo.so.1`` and the bare ``.so``
    symlink).
    """
    suffix = re.compile(r"^\.so(\.\d+)*$")
    matches: list[str] = []
    for d in dirs:
        try:
            names = os.listdir(d)
        except OSError:
            continue
        best = None
        for n in names:
            if not n.startswith(prefix):
                continue
            rest = n[len(prefix):]
            if not suffix.match(rest):
                continue
            if best is None or rest.count(".") > best[0].count("."):
                best = (rest, n)
        if best:
            matches.append(os.path.join(d, best[1]))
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
    """Meta-path finder that preloads the venv's UR/UMF/SYCL/adapter libs once,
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
