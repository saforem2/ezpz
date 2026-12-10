# `ezpz update`

Upgrade `ezpz` (distributed as `ezpz-ai` on PyPI) in the environment you
are currently in, and optionally refresh a cached copy of `utils.sh`.

```bash
ezpz update
```

Two steps, either of which can be skipped:

1. Install `ezpz-ai` from PyPI into the **active** environment —
   whichever venv or conda env is on your `PATH` right now. With `--ref`,
   install that branch, tag, or SHA from GitHub instead.
2. Re-download `utils.sh` into `~/.local/share/ezpz/` (or wherever
   `EZPZ_SHARE_DIR` points).

Before installing, `ezpz update` checks for a leftover pre-rename
`ezpz` distribution (installed from `git+https://github.com/saforem2/ezpz`
before the PyPI rename) and uninstalls it, since it would otherwise
shadow `ezpz-ai`'s files. The check only removes a distribution whose
origin URLs point at `saforem2/ezpz`; an unrelated `ezpz` package from
PyPI is left alone. If nothing of ours is found, it prints a note and
carries on.

## Options

| Flag | Description |
|------|-------------|
| `--ref REF` | Install a specific branch, tag or SHA from GitHub instead of `ezpz-ai` from PyPI |
| `--utils-only` | Refresh `utils.sh` only; leave the package alone |
| `--package-only` | Upgrade the package only; leave `utils.sh` alone |
| `--dry-run` | Print the commands without running them |
| `--check` | Report installed vs. latest PyPI release and exit; changes nothing |

`ezpz-ai` is only reinstalled when a newer release exists on PyPI. If the
installed release is already current, the package step is skipped and says
so; `utils.sh` is still refreshed unless `--package-only` is passed.

Inside a batch job (`PBS_JOBID` / `PBS_NODEFILE` / `SLURM_JOB_ID` set) the
command refuses to touch the network: `ezpz update` exits with an error
before any PyPI request, `ezpz update --check` prints
`latest on PyPI: not checked (inside a batch job; no outbound network)` and
exits 0, and `--dry-run` prints the plan without contacting PyPI. Run it on a
login node instead.

## `ezpz update torch`

Upgrades the PyTorch stack (`torch`, `torchvision`, `torchaudio`) instead of
`ezpz-ai`, choosing a wheel index that matches the machine:

```bash
ezpz update torch                 # detect accelerator, upgrade the stack
ezpz update torch --check         # explain what would happen; change nothing
ezpz update torch --dry-run       # print the install command; change nothing
ezpz update torch --torch-backend xpu   # override the detected backend
ezpz update torch --fix-ld-library-path   # also install the preload below
ezpz update torch --unfix-ld-library-path # remove it again
```

Detection order (first match wins):

1. An explicitly installed torch build: `+xpu` / `+rocmX.Y` / `+cpu` local
   version tags and `torch.version.cuda` are mapped to the matching
   `--torch-backend` (`xpu`, `rocmX.Y`, `cpu`, or the nearest `cuXXX` not
   newer than the installed CUDA). Upgrading keeps the wheel family you
   already have.
2. `nvidia-smi` (parses `CUDA Version:`) mapped the same way.
3. macOS → uv's `auto` (PyPI wheels ship MPS).
4. Anything else → `auto`, letting uv choose.

Uses `uv pip install --python <this interpreter> --torch-backend BACKEND`
when `uv` is on `PATH`; otherwise falls back to `pip` with the matching
`download.pytorch.org/whl/<backend>` index. `ezpz update torch` shares the
batch-job refusal and never runs on a compute node.

### `--fix-ld-library-path` on Aurora/Sunspot

A venv whose torch is newer than the loaded oneAPI/`frameworks` module ships
its own `libur_loader` / `libumf` / `libsycl` / `libur_adapter_level_zero`
in `<venv>/lib`. When the old module is on `LD_LIBRARY_PATH` the loader
resolves `libsycl.so.9` against it and dies with `undefined symbol:
urGraphGetIdExp, version LIBUR_LOADER_0.12`. If the UR loader is resolved
from the venv but the Level-Zero adapter is picked up from the system, the
failure instead shows up later, as a segfault in `urDeviceGet` on the first
XPU query.
Because `LD_LIBRARY_PATH` is read once at process start, setting it inside
Python cannot help.

`--fix-ld-library-path` installs a tiny preload into the active environment's
`site-packages` (`_ezpz_torch_libpath_fix.py` plus a one-line
`ezpz_torch_libpath_fix.pth`) that `dlopen()`s the venv's own
UR/UMF/SYCL/Level-Zero-adapter libraries with `RTLD_GLOBAL` the first time
something imports `torch`, so the stale system copies are never consulted.
It is opt-in, applies to every entry path (login shell, `mpiexec` ranks,
PBS), and is fully reversible with `--unfix-ld-library-path`. Set
`EZPZ_TORCH_LIBPATH_FIX_DISABLE=1` to no-op it without uninstalling.

Note the preload runs at first `import torch`, not at interpreter startup:
`pip --version` and other processes that never touch torch pay nothing.

## Examples

```bash
ezpz update                        # package + utils.sh
ezpz update --ref v0.29.3          # pin a release
ezpz update --utils-only           # just the shell helpers
ezpz update --dry-run              # see what would happen
ezpz update --check                # installed vs. latest PyPI release
ezpz update torch --dry-run        # preview the accelerator-aware torch upgrade
```

## Login nodes only

`ezpz update` **refuses to run inside a PBS or SLURM job**:

```console
$ ezpz update
Error: refusing to update inside a batch job: compute nodes have no
outbound network. Run this on a login node.
```

This is a guard, not a limitation. Compute nodes on Aurora, Polaris and
Sunspot have no outbound route, so the download would hang for ~270 s
and then leave things unconfigured — a failure that surfaces much later
as `CONDA_PREFIX still not set` or as every `ezpz_*` function being
undefined. One line now beats four minutes of confusion later.

`--dry-run` is still allowed inside a job, since it touches nothing. `--check` is also accepted, but does not reach the network: it prints `installed: (not checked)` and exits 0.

## A partial download never replaces a good file

`utils.sh` is written to a `.part` file and checked with `bash -n`
before it replaces the installed copy. A truncated download passes a
naive non-empty test and then fails as "every function is undefined",
which is strictly worse than a clean error — so a bad fetch leaves your
working `utils.sh` exactly as it was.

## Relationship to the one-liner

For a throwaway shell, sourcing directly is still the shortest path and
caches nothing:

```bash
source <(curl -fsSL https://ezpz.cool/utils.sh) && ezpz_setup_env
```

`ezpz update` is for the case that one-liner does not cover: upgrading
the **installed package** in an environment you intend to keep, and
pinning it to a known ref.

Note that a `pip install`ed ezpz already ships `utils.sh` at
`ezpz/bin/utils.sh`, so `--utils-only` is only useful if you keep a
separate cached copy under `EZPZ_SHARE_DIR`.

## See also

- [`ezpz fix`](fix.md) — repair environments (oneAPI runtime shadowing, Intel MPI)
- [`ezpz doctor`](doctor.md) — diagnose first
- [`ezpz submit`](submit.md)
- [Quickstart](../quickstart.md)
