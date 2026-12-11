# Shell Environment

ezpz ships a collection of Bash helper functions (all prefixed `ezpz_`) that
handle Python environment setup, job discovery, and launch-command construction
on HPC systems.  The two main entry points are:

```bash
source <(curl -fsSL https://ezpz.cool/utils.sh)
ezpz_setup_env      # sets up python + job in one shot
```

!!! tip "Already have a working environment?"

    If you already have a Python environment with `torch` and `mpi4py`, you can
    skip the shell helpers entirely and run:

    ```bash
    uv run --with ezpz-ai ezpz test
    ```

## Sourcing `utils.sh`

The helpers live in
[`src/ezpz/bin/utils.sh`](https://github.com/saforem2/ezpz/blob/main/src/ezpz/bin/utils.sh).
Source them into your current shell session:

```bash
source <(curl -fsSL https://ezpz.cool/utils.sh)
```

??? info "Full list of provided functions"

    ```bash
    $ functions | egrep "ezpz.+\(" | awk '{print $1}' | sort
    _ezpz_install_from_git
    _ezpz_setup_conda_polaris
    ezpz_activate_or_create_micromamba_env
    ezpz_build_bdist_wheel_from_github_repo
    ezpz_check_and_kill_if_running
    ezpz_check_if_already_built
    ezpz_check_working_dir
    ezpz_check_working_dir_pbs
    ezpz_check_working_dir_slurm
    ezpz_ensure_micromamba_hook
    ezpz_ensure_uv
    ezpz_generate_cpu_ranges
    ezpz_get_cpu_bind_aurora
    ezpz_get_dist_launch_cmd
    ezpz_get_job_env
    ezpz_get_jobenv_file
    ezpz_get_jobid_from_hostname
    ezpz_get_machine_name
    ezpz_get_num_gpus_nvidia
    ezpz_get_num_gpus_per_host
    ezpz_get_num_gpus_total
    ezpz_get_num_hosts
    ezpz_get_num_xpus
    ezpz_get_pbs_env
    ezpz_get_pbs_jobid
    ezpz_get_pbs_jobid_from_nodefile
    ezpz_get_pbs_nodefile_from_hostname
    ezpz_get_python_prefix_nersc
    ezpz_get_python_root
    ezpz_get_scheduler_type
    ezpz_get_shell_name
    ezpz_get_slurm_env
    ezpz_get_slurm_running_jobid
    ezpz_get_slurm_running_nodelist
    ezpz_get_tstamp
    ezpz_get_venv_dir
    ezpz_get_working_dir
    ezpz_getjobenv_main
    ezpz_has
    ezpz_head_n_from_pbs_nodefile
    ezpz_install
    ezpz_install_and_setup_micromamba
    ezpz_install_micromamba
    ezpz_install_uv
    ezpz_is_sourced
    ezpz_launch
    ezpz_load_new_pt_modules_aurora
    ezpz_load_python_modules_nersc
    ezpz_make_slurm_nodefile
    ezpz_parse_hostfile
    ezpz_prepare_repo_in_build_dir
    ezpz_print_hosts
    ezpz_print_job_env
    ezpz_qsme_running
    ezpz_realpath
    ezpz_require_file
    ezpz_reset
    ezpz_reset_pbs_vars
    ezpz_save_deepspeed_env
    ezpz_save_dotenv
    ezpz_save_ds_env
    ezpz_save_pbs_env
    ezpz_save_slurm_env
    ezpz_savejobenv_main
    ezpz_set_proxy_alcf
    ezpz_setup_alcf
    ezpz_setup_conda
    ezpz_setup_conda_aurora
    ezpz_setup_conda_frontier
    ezpz_setup_conda_perlmutter
    ezpz_setup_conda_polaris
    ezpz_setup_conda_sirius
    ezpz_setup_conda_sophia
    ezpz_setup_conda_sunspot
    ezpz_setup_env
    ezpz_setup_env_pt28_aurora
    ezpz_setup_env_pt29_aurora
    ezpz_setup_host
    ezpz_setup_host_pbs
    ezpz_setup_host_slurm
    ezpz_setup_install
    ezpz_setup_job
    ezpz_setup_job_alcf
    ezpz_setup_job_slurm
    ezpz_setup_new_uv_venv
    ezpz_setup_python
    ezpz_setup_python_alcf
    ezpz_setup_python_nersc
    ezpz_setup_python_pt28_aurora
    ezpz_setup_python_pt29_aurora
    ezpz_setup_python_pt_new_aurora
    ezpz_setup_srun
    ezpz_setup_uv_venv
    ezpz_setup_venv_from_conda
    ezpz_setup_venv_from_pythonuserbase
    ezpz_setup_xpu
    ezpz_show_env
    ezpz_tail_n_from_pbs_nodefile
    ezpz_timeit
    ezpz_write_job_info
    ezpz_write_job_info_slurm
    log_message
    ```

These are especially useful on DOE leadership computing facilities
(ALCF, OLCF, NERSC) where you need to load the right modules, build
virtual environments on top of system conda, and construct MPI launch commands.

## `ezpz_setup_env`

The recommended one-liner.  Internally it calls:

1. **`ezpz_setup_python`** — load modules and activate a virtual environment
2. **`ezpz_setup_job`** — discover job resources and build a `launch` alias

```bash
ezpz_setup_env
```

!!! warning "In a batch job, run the script under a login shell"

    PBS and Slurm execute job scripts under a **non-login** shell, so
    your login profile never runs and `module` is either undefined or
    left with an empty `MODULEPATH`. Every `module load` inside
    `ezpz_setup_env` is then a silent no-op, setup falls through to the
    system Python, and the job dies later with `ModuleNotFoundError:
    torch` or a missing `libmkl_intel_lp64.so`.

    Use `#!/bin/bash -l`, or re-exec once at the top of the script.
    Sourcing lmod's init is **not** enough — it defines the `module`
    function but not the site `MODULEPATH`. See
    [Import Errors](../troubleshooting.md#module-load-does-nothing-in-a-pbs-slurm-job-script)
    for the full recipe.

    `ezpz_setup_env` detects both states and names them rather than
    reporting success.

### Key Functions

| Function                     | Description                                                                               |
| ---------------------------- | ----------------------------------------------------------------------------------------- |
| `ezpz_setup_env`             | Wrapper: `ezpz_setup_python && ezpz_setup_job`                                            |
| `ezpz_setup_job`             | Determine `NGPUS`, `NGPU_PER_HOST`, `NHOSTS`; build `launch` alias                        |
| `ezpz_setup_python`          | Wrapper: `ezpz_setup_conda && ezpz_setup_venv_from_conda`                                 |
| `ezpz_setup_conda`           | Find and activate the appropriate conda module[^1]                                        |
| `ezpz_setup_venv_from_conda` | From `${CONDA_NAME}`, build or activate the venv in `venvs/${CONDA_NAME}/`                |
| `ezpz_get_scheduler_type`    | Echo the active scheduler: `pbs`, `slurm`, or empty when neither is detected              |
| `ezpz_get_working_dir`       | Echo the current working directory (shells out to `python3 -c 'os.getcwd()'`)             |
| `ezpz_check_working_dir`     | Resolve and export `WORKING_DIR`; returns non-zero on failure (see below)                 |
| `ezpz_activate_venv`         | Activate a venv **and** put its bundled libs first on `LD_LIBRARY_PATH` (see below)        |

### Shell Variables Exported

After `ezpz_setup_env` completes, the following are available in your shell
**and** visible to the Python side via `os.environ`:

| Variable        | Example          | Description                       |
|-----------------|------------------|-----------------------------------|
| `NHOSTS`        | `2`              | Number of hosts in the job        |
| `NGPU_PER_HOST` | `12`             | Accelerators per host             |
| `NGPUS`         | `24`             | Total accelerators                |
| `HOSTFILE`      | `/var/spool/...` | Path to hostfile                  |
| `DIST_LAUNCH`   | `mpiexec ...`    | Full launch command prefix        |
| `JOBENV_FILE`   | `.jobenv`        | Saved job environment file        |
| `WORKING_DIR`   | `/lus/.../proj`  | Resolved working dir (set by `ezpz_check_working_dir`) |

### `ezpz_check_working_dir` — error semantics

`ezpz_check_working_dir` resolves the current working directory (via
`ezpz_get_working_dir`, which shells out to `python3 -c 'os.getcwd()'`),
exports it as `WORKING_DIR`, and dispatches to the scheduler-specific
check (`ezpz_check_working_dir_pbs` / `_slurm`) that reconciles
`PBS_O_WORKDIR` / `SLURM_SUBMIT_DIR`.

As of **v0.18.4** the function actually returns a non-zero rc when
resolution fails:

```bash
if ! ezpz_check_working_dir; then
    log_message ERROR "Failed to set WORKING_DIR. Please check your environment."
fi
```

Two failure modes the function now signals:

- **Empty resolution** (e.g. `python3` not on PATH, stripped env, import
  error): logs `ERROR Unable to determine WORKING_DIR (ezpz_get_working_dir returned empty)`,
  leaves `WORKING_DIR` **unset** (not exported as empty — important so
  that `[[ -n "$WORKING_DIR" ]] && skip-recompute` patterns in caller
  scripts don't accept the bad value), and returns `1`.
- **Scheduler-specific check fails**: the exit code from
  `ezpz_check_working_dir_pbs` / `_slurm` now propagates up (previously
  discarded).

Pre-v0.18.4 the function had no `return 1` anywhere, so the
`|| log_message ERROR ...` branch in `ezpz_setup_job` was unreachable
and a silent empty `WORKING_DIR` could leak through.

### `ezpz_activate_venv` — activate + fix `LD_LIBRARY_PATH`

```bash
ezpz_activate_venv [venv_dir]   # defaults to ${WORKING_DIR:-$(pwd)}/.venv
```

Activates a Python venv **and** ensures the venv's bundled libraries are
**first** on `LD_LIBRARY_PATH`. This matters for accelerator wheels (e.g.
`torch+xpu`) that ship their own runtime libs (`libsycl`,
`libur_loader`, …) under `${VIRTUAL_ENV}/lib`: if `ezpz_load_modules`
loaded a system oneAPI whose copy of those libs is **older**, it shadows
the wheel's and `import torch` fails with e.g.

```
ImportError: libsycl.so.9: undefined symbol: urDeviceWaitExp, version LIBUR_LOADER_0.12
```

`LD_LIBRARY_PATH` takes precedence over a library's own `RUNPATH`
(`$ORIGIN`), so the robust fix is to (re-)prepend `${VIRTUAL_ENV}/lib`
**after** module setup. Put it last in the chain:

```bash
source <(curl -fsSL https://ezpz.cool/utils.sh) \
  && ezpz_setup_job && ezpz_load_modules && ezpz_activate_venv
```

Behavior:

- venv `bin/activate` exists → source it, then prepend its lib dir.
- already in a venv (`VIRTUAL_ENV` set), no activate script at the path →
  skip activation but still (re-)prepend the lib dir.
- neither → warn and return `1` (does **not** create a venv; use
  `ezpz_setup_uv_venv`).
- The lib dir is forced to the **front**: no-op only if already first,
  otherwise any existing occurrence is removed and it is re-prepended.
  Skipped when `${VIRTUAL_ENV}/lib` doesn't exist (a plain CPU venv).

## Setup Python

```bash
ezpz_setup_python
```

This will:

1. **Load and activate conda** via `ezpz_setup_conda`.

    How this works varies by machine:

    - **ALCF** (Aurora, Polaris, Sophia, Sunspot): Load the most recent
      conda module and activate the base environment.
    - **Sirius**: Load `conda/2026-10-09` (CUDA 13.0 / cuDNN 9.26) and
      activate `base`. Set `EZPZ_SIRIUS_CONDA_MODULE` to select a replacement
      module when the site retires that version. The module tree defaults to
      `/soft/modulefiles`; set `EZPZ_SIRIUS_MODULE_ROOT` to use another tree.
      If the module cannot be loaded, setup keeps the micromamba fallback.
    - **Frontier**: Load AMD modules (ROCm, RCCL, etc.) and activate base conda.
    - **Perlmutter**: Load the appropriate `pytorch` module and activate.
    - **Unknown**: Look for a `conda`, `mamba`, or `micromamba` executable
      and use that to activate base.

    /// tip | Using your own conda

    If you are already in a conda environment when calling
    `ezpz_setup_python`, it will use that environment as the base.
    For example, if `~/conda/envs/custom` is active, the virtual env will
    be created in `venvs/custom/`.

    ///

2. **Build or activate a virtual environment** on top of the active conda
   base, at `venvs/${CONDA_NAME}/`.

    The venv directory is resolved relative to the first non-empty match:

    1. `$PBS_O_WORKDIR`
    2. `$SLURM_SUBMIT_DIR`
    3. `$(pwd)`

    If the venv doesn't exist, it is created with:

    ```bash
    python3 -m venv venvs/${CONDA_NAME} --system-site-packages
    ```

## Setup Job

```bash
ezpz_setup_job
```

Once inside a suitable Python environment, this function constructs the
launch command. It needs:

1. **Which machine** we're on (and which scheduler: PBS or SLURM)
2. **How many nodes** are allocated
3. **How many GPUs per node**
4. **What type of GPUs** they are

With this it builds the `mpiexec` / `mpirun` / `srun` command and exports
it as the `DIST_LAUNCH` variable (and a convenient `launch` alias).

### Machine Detection

The function `ezpz_get_machine_name` inspects `$(hostname)`:

| Hostname prefix | Machine       | Scheduler |
|-----------------|---------------|-----------|
| `x4*`           | Aurora        | PBS       |
| `x1*`           | Sunspot       | PBS       |
| `x3*`           | Polaris[^2]   | PBS       |
| `sophia-*`      | Sophia        | PBS       |
| `frontier*`     | Frontier      | SLURM     |
| `login*`/`nid*` | Perlmutter    | SLURM     |
| _(other)_       | Unknown       | fallback  |

### PBS Hostfile Discovery

On PBS systems, the hostfile is found by:

1. `ezpz_qsme_running` — list all running jobs for `$USER` with their hosts
2. `ezpz_get_pbs_nodefile_from_hostname` — match `$(hostname)` to a job ID
3. Resolve the hostfile at `/var/spool/pbs/aux/${PBS_JOBID}.*`

### SLURM Hostfile Discovery

On SLURM systems, the hostfile is generated from `$SLURM_NODELIST` using
`scontrol show hostnames` and written to a local file.

## Intel XPU Setup (`ezpz_setup_xpu`)

For Intel GPU training (Aurora, Sunspot), `ezpz_setup_xpu` loads the
oneAPI software stack and sets the runtime environment:

```bash
ezpz_setup_xpu
```

This is roughly equivalent to:

```bash
module load oneapi/release hdf5 pti-gpu
export ZE_FLAT_DEVICE_HIERARCHY=FLAT
export CCL_PROCESS_LAUNCHER=pmix
# CCL_OP_SYNC defaults to 1 (correctness); explicit caller values win.
export ONEAPI_DEVICE_SELECTOR="opencl:gpu;level_zero:gpu"
export TORCH_CPP_LOG_LEVEL=ERROR
```

!!! warning "Two reasons to prefer the helper over the raw `module load`"

    **Don't pin the oneAPI version.** This recipe used to read
    `oneapi/release/2025.3.1`. On the current `26.181.0` stack that is
    *not* the default (`2026.1.0` is, and is already loaded), and it
    survives only in the older `26.26.0` module tree — so the load
    **succeeds** while silently downgrading oneAPI and swapping
    `MODULEPATH`. Measured on Sunspot: `import torch` goes from working
    to `ModuleNotFoundError` immediately after.

    **The raw command evicts an active Python environment.**
    `module load oneapi/release` prepends its own Python to `PATH` and
    **unsets `CONDA_PREFIX`**, so an already-activated conda env (e.g.
    the frameworks-RC stack) is discarded — `python3` flips to
    `/usr/bin/python3`. `ezpz_setup_xpu` captures the active
    interpreter first and restores it afterwards, which the raw
    `module load` above does not. If you must run the modules by hand
    on top of an activated env, re-prepend your env's `bin` to `PATH`
    afterwards.

| Variable | Purpose |
|----------|---------|
| `ZE_FLAT_DEVICE_HIERARCHY=FLAT` | Expose each PVC tile as a separate device |
| `CCL_PROCESS_LAUNCHER=pmix` | Use PMIx for oneCCL bootstrap (matches `mpiexec`) |
| `CCL_OP_SYNC` | Defaults to `1` when unset. An explicit `0` or `1` always wins and is preserved across module loading. |
| `ONEAPI_DEVICE_SELECTOR` | Restrict to GPU devices (skip CPU OpenCL backend) |
| `TORCH_CPP_LOG_LEVEL=ERROR` | Suppress noisy PyTorch C++ logs |

The XPU setup helpers default `CCL_OP_SYNC=1` when the caller has not chosen.
This is a **correctness** default: on oneCCL 2022.x (`frameworks/2026.1.0`),
FSDP2 + TP>1 hangs without it — 20/20 completions with `CCL_OP_SYNC=1` versus
2/20 without, measured with arms alternating inside single allocations
(ezpz #252). The hang is silent: no error, no traceback, no watchdog.

Throughput points the other way and the trade is real: matched 4-node
TorchTitan controls found async about 6x faster, and a 64-node / 768-rank run
was about 27x slower synchronous. So this is a default, not a policy —
**an explicit `CCL_OP_SYNC=0` is honoured exactly as before**, for workloads
that have measured their own behaviour. Cost of the default at 2 nodes:
about 11%.

The default is applied in every entry point, including
`ezpz_setup_conda_aurora` / `ezpz_setup_conda_sunspot`, which is the path the
recommended `ezpz_setup_env` flow actually takes.

The helpers snapshot both whether `CCL_OP_SYNC` was set and its exact value,
then restore that caller state after `module load`. Thus explicit `0`, `1`, and
empty values survive a modulefile that overwrites or clears the variable; only
an initially **unset** variable becomes `1`.

## ALCF System Module Loaders (`ezpz_load_modules_*`)

When you want to bring up your **own** Python / venv on top of an
ALCF system stack — instead of using the prebuilt `frameworks`
(Aurora/Sunspot) or `conda` (Polaris) module — use the matching
`ezpz_load_modules_*` helper. Each loads everything the canonical
environment module would have pulled in **except** the framework /
conda module itself:

```bash
ezpz_load_modules_aurora      # or _sunspot / _polaris
uv venv --python=$(which python3)
source .venv/bin/activate
uv pip install ...
```

| Function | Loads | Excludes |
|---|---|---|
| `ezpz_load_modules_aurora` | `oneapi`, `hdf5`, `pti-gpu` + XPU runtime env + `FI_MR_CACHE_MONITOR=userfaultfd` | `frameworks` |
| `ezpz_load_modules_sunspot` | `oneapi`, `hdf5`, `pti-gpu` + XPU runtime env | `frameworks` |
| `ezpz_load_modules_polaris` | `PrgEnv-gnu`, `craype-x86-milan`, `cray-hdf5-parallel`, `cudnn`, `gcc-native` + CUDA paths, NCCL/TensorRT, ALCF proxy, MPI/JAX hints | `conda` |
| `ezpz_load_modules_sirius` | CUDA 13 system runtime modules (`PrgEnv-gnu`, `craype-x86-milan`, `cray-hdf5-parallel`, `cudnn/9.26.0`, `gcc-native`) | `conda` |

The all-in-one Sirius setup uses the pinned `conda/2026-10-09` module, which
provides the CUDA 13.0 / cuDNN 9.26 Python stack. Override it with
`EZPZ_SIRIUS_CONDA_MODULE`; override the module tree with
`EZPZ_SIRIUS_MODULE_ROOT`. `ezpz_load_modules_sirius` loads only the system
runtime modules for custom environments and checks that `cudnn/9.26.0` became
active. The cudnn module can be swapped with `EZPZ_SIRIUS_CUDNN_MODULE`
(e.g. `EZPZ_SIRIUS_CUDNN_MODULE=cudnn/9.13.0`), or skipped entirely with
`EZPZ_SIRIUS_CUDNN_MODULE=none` — useful when the Python environment ships its
own cuDNN (PyTorch wheels bundle `nvidia-cudnn-cu13`) and the site tree lacks a
matching `cudnn` module. If a Python environment is already active, Sirius
setup preserves it and loads that CUDA 13 system runtime.

The Polaris helper reverse-engineers the env vars the canonical
conda module sets (`/soft/modulefiles/conda/<DATE>.lua`) — CUDA
paths, NCCL/TensorRT lib paths, ALCF HTTP proxy, MPI/JAX hints —
so the resulting environment matches what the conda module would
have produced, just without the prebuilt PyTorch/Python.

Pairs naturally with [`ezpz tar-env`](../cli/tar-env.md) +
[`ezpz yeet`](../cli/yeet.md) for distributing the venv to all
worker nodes.

[^1]:
    System-dependent. See
    [`ezpz_setup_conda`](https://github.com/saforem2/ezpz/blob/main/src/ezpz/bin/utils.sh)
    for the full implementation.

[^2]:
    For `x3*` hostnames, `$PBS_O_HOST` is checked to distinguish Polaris
    from Sirius. Sirius *login* nodes are matched separately, on the
    `sirius*` hostname prefix — only its compute nodes are `x3*`.
