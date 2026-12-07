# `ezpz fix`

Apply targeted repairs for problems [`ezpz doctor`](doctor.md) reports.

```bash
ezpz fix ld-library-path          # install the UR/SYCL/UR-adapter preload into this env
ezpz fix ld-library-path --uninstall
ezpz fix mpi                      # remove impi-rt when it is safe
ezpz fix mpi --force              # …even when other packages require it
ezpz fix all                      # everything that is safe to apply
ezpz fix all --force              # also allow reverse-dependency overrides
```

## `ezpz fix ld-library-path`

On Aurora/Sunspot (and similar oneAPI systems) a virtual environment whose
PyTorch is newer than the loaded oneAPI module ships its own `libsycl`,
`libur_loader`, `libumf` and `libur_adapter_level_zero` under `<venv>/lib`.
When `LD_LIBRARY_PATH` points at the *system* oneAPI directories first, the
dynamic loader resolves those system libraries instead and `import torch`
dies with, e.g.:

```
undefined symbol: urGraphGetIdExp, version LIBUR_LOADER_0.12
```

or, if the UR loader itself resolves but the Level-Zero adapter is picked up
from the system, the process instead segfaults inside `urDeviceGet` the
first time torch queries the GPU.

Because `LD_LIBRARY_PATH` is read once at process start, no amount of
in-process monkey-patching helps. This fix installs a small preload into the
environment's `site-packages` (`_ezpz_torch_libpath_fix.py` plus a one-line
`.pth`) which, the first time anything imports `torch`, `dlopen`s the venv's
own UR/UMF/SYCL/Level-Zero-adapter libraries with `RTLD_GLOBAL`. The system
libraries then lose the race they were winning by accident.

It is:

- **opt-in** — nothing is installed unless you ask
- **per-environment** — the file lives in the venv's `site-packages`, so it
  affects only that environment
- **lazy** — no cost to Python processes that never import torch
- **reversible** — `ezpz fix ld-library-path --uninstall` (or
  `ezpz update torch --unfix-ld-library-path`, or set
  `EZPZ_TORCH_LIBPATH_FIX_DISABLE=1`)

`--dry-run` prints the paths that would be written without writing them.

## `ezpz fix mpi`

Intel MPI (`impi-rt`) installs a `libmpi.so.12` that can shadow the system
MPICH that Aurora/Sunspot jobs are launched under. Symptoms are hangs or
`PMI`/`PMIx` errors *after* ranks spawn, often only under multi-node launches.

`ezpz fix mpi` uninstalls `impi-rt` — **but only when nothing else depends on
it**. In practice `oneccl` requires it, so on an Intel-only oneCCL build the
command refuses and tells you which packages block the removal. Passing
`--force` uninstalls anyway; oneCCL's MPI transport will then be broken.

```bash
ezpz fix mpi            # safe uninstall, or explain why not
ezpz fix mpi --dry-run  # print what would happen
ezpz fix mpi --force    # uninstall even with reverse dependencies
```

If you actually need Intel MPI's collectives, do not run this — use the
system module instead (`module load frameworks`), or keep `impi-rt` and make
sure the venv's `lib/` is not ahead of the system MPI on the loader path.

## `ezpz fix all`

Runs every safe probe and applies what it can:

| Probe | Action |
|-------|--------|
| `ld-library-path` | installs the preload when a stale system oneAPI is detected and the preload is missing |
| `intel-mpi` | uninstalls `impi-rt` only when it has no reverse dependencies (or `--force` is given) |
| `torch-update` / `ezpz-update` | **reports only** — never upgrades packages on its own; follow the printed `ezpz update torch` / `ezpz update` hint |
| PyPI reachability | skipped silently inside batch jobs (`PBS_JOBID`/`SLURM_JOB_ID` set) |

`ezpz fix all` never edits files outside the active environment and never
untars, downloads, or rewrites wheels. With `--dry-run` it only prints what
it would do.

## Relationship to `ezpz update`

| | `ezpz update` | `ezpz fix` |
|---|---|---|
| Upgrades `ezpz-ai` | ✅ | ❌ |
| Upgrades `torch` (`update torch`) | ✅ | ❌ |
| Installs the UR/SYCL/UR-adapter preload | via `update torch --fix-ld-library-path` | ✅ |
| Removes `impi-rt` | ❌ | ✅ |
| Refreshes cached `utils.sh` | ✅ | ❌ |

Typical flow on a fresh Sunspot venv:

```bash
uv venv && source .venv/bin/activate
uv pip install ezpz-ai
ezpze update torch --fix-ld-library-path
ezpze doctor        # should now show ld-library-path: ok
```

## See also

- [`ezpz doctor`](doctor.md) — the diagnostics these fixes repair
- [`ezpz update`](update.md) — upgrading ezpz and torch
