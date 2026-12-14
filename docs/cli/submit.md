# `ezpz submit`

Submit jobs to PBS (`qsub`) or SLURM (`sbatch`) schedulers directly from
the command line.

## Environment setup

Choose the environment explicitly before submitting. `--env PATH` selects an
existing venv, conda prefix, Python installation, **or a tarball of an
environment** (`*.tar.gz`/`*.tgz`/`*.tar` — extracts to
`.ezpz-env-$PBS_JOBID` in the job workdir and activates from there).
`--env` is smart: a `venv/` path activates that venv, a `bin/python3` path
selects that executable, and a `setup.sh` path is auto-routed as a shell
script (`--env ./setup.sh` ⇢ `--env-setup-script ./setup.sh`). `--env-setup-script PATH`
sources your site-specific shell script **before** selecting that environment.
`--module-load / --ml / --module MOD` is sugar for `module load MOD` lines in
the job shell (repeatable: `--ml cray-mpich --ml PrgEnv-gnu`), composable with
`--env` but not with `--env-setup-script` — one source of truth for module init.
With `--ml` alone (no `--env`), the job checks that `ezpz` is on `PATH` after the
module loads and stops with a clear error if not, rather than failing later with
`ezpz: command not found`; add `--env` for a venv that has ezpz, or `--no-launch`.
On PBS targets (Aurora/Sunspot), `--ml` alone also exports
`CCL_OP_SYNC="${CCL_OP_SYNC:-1}"`, the oneCCL default managed setup would have
set; SLURM targets get no CCL default.
Either form replaces managed environment setup; ezpz does not download scripts or
install packages into your explicit environment.

```bash
# Replace ACCOUNT and /shared/PROJECT/USER paths with real target-side values.
# Pre-create the shared workdir and install ezpz into the selected environment.
ezpz submit aurora --dry-run -N 2 -q debug -A ACCOUNT \
    --workdir /shared/PROJECT/USER/runs/example \
    --env-setup-script /shared/PROJECT/USER/site-setup.sh \
    --env /shared/PROJECT/USER/venvs/train \
    -- python3 -m ezpz.examples.test --model debug
```

For a pre-built tarball, pass the tarball itself:
`--env /shared/PROJECT/USER/venvs/train.tar.gz` — the job script extracts it to
`.ezpz-env-<jobid>` inside the job workdir (`$PBS_JOBID` / `$SLURM_JOB_ID`) and
activates from there. A stock venv archive (`python -m venv`, `uv venv`,
`ezpz tar-env` output) still records the path it was built at, so before
activation the job relocates it to the extracted path with the archive's own
Python: the `VIRTUAL_ENV` line in `bin/activate*`, the venv-path fields of
`pyvenv.cfg` (`home`, the base interpreter, is left alone), and the
interpreter line of `bin/` console scripts. A conda-pack archive gets its
`bin/conda-unpack` run instead. The base interpreter named by `home` must
exist at the same path on the target, and other absolute paths inside the env
(editable-install `.pth` files, extension rpaths) are not rewritten. The workdir is on shared storage, so ranks on every node
see the same environment (node-local `/tmp` would exist only on the head node;
use [`ezpz yeet`](./yeet.md) to fan a copy out to each node's `/tmp`). The
extracted copy is left in place after the job. Stage the tarball on shared
storage; ezpz does not upload it.

An environment directory does not automatically load site modules. Put those
prerequisites in the setup script. Script-only mode owns the complete setup;
env-only mode activates/selects Python. With neither option, managed defaults
remain. Stage scripts and environments on target-side shared storage; ezpz does
not upload them or check remote paths against your laptop's filesystem.

A conda prefix runs the conda Bash hook and `conda activate PATH`; initialize
conda in your script if needed. A Python executable under `PREFIX/bin/` selects
that containing installation, without rewriting the payload's interpreter name.
Use an interpreter name available there, or an explicit executable in the payload.
Versioned-only installations do not need `python`/`python3` aliases.

These flags apply to both local and remote **generated commands**. Existing
scheduler scripts own their setup and reject the environment flags. For the
complete ordering, defaults, and offline setup guidance, read
[Remote submission](../guides/remote-submission.md#choose-the-environment-first).

!!! warning "`--env` migration"

    `--env` now means an environment path — a venv/conda prefix, a Python
    executable, or a tarball. A `*.sh`/`*.bash` path passed via `--env` is
    auto-routed to `--env-setup-script` (so `--env ./setup.sh` works), but
    prefer the explicit `--env-setup-script` form. Inline shell commands
    (`--env 'export FOO=bar'`) are not accepted — move them into a real
    setup script. The Python API's `env_setup` remains raw shell.

## Two Modes

### 1. Wrap a command

Provide a command after `--` and `ezpz submit` generates a job script
automatically:

```bash
ezpz submit -N 2 -q debug -t 01:00:00 \
    -- python3 -m ezpz.examples.test --model small
```

The generated script includes:

- Scheduler directives (`#PBS` or `#SBATCH`)
- Explicit environment setup, or the managed default when neither override is set
- `ezpz launch` wrapping for distributed execution

### 2. Submit an existing script

Pass a `.sh`, `.bash`, `.job`, `.pbs`, `.sbatch` or `.slurm` file directly:

```bash
ezpz submit job.pbs
ezpz submit job.pbs --remote aurora --workdir /lus/flare/projects/<proj>/<repo>
```

The script is submitted as-is with a bare `qsub <script>` / `sbatch <script>`,
locally and over SSH. Resources come only from its own `#PBS` / `#SBATCH`
directives, so put everything there: node count, walltime, queue, account,
filesystems, and the output path (`#PBS -o`). There is no `-v` either, so
any knob the script reads needs an in-script default.

Script mode therefore rejects `--nodes`, `--time`, `--queue`, `--account`,
`--filesystems`, `--job-name`, `--gpus-per-node`, `--ntasks-per-node` and
`--constraint`, the environment flags (`--env`, `--env-setup-script`,
`--module-load` / `--ml` / `--module`) and every `--copper*` flag with a usage
error instead of silently dropping them. Put module loads and
`ezpz launch --copper ...` inside the script instead.

With `--remote`, the local file is piped to `~/.ezpz-remote-job.sh` on the
host and submitted from `--workdir` (which becomes `PBS_O_WORKDIR`). Script
mode always uses the SSH backend: IRI takes node count, walltime and queue as
API arguments rather than reading the script, so `--backend auto` uses SSH and
`--backend iri` is rejected. Check with `--dry-run` first; it prints the exact
script that would be sent.

## Options

| Flag | Description |
|------|-------------|
| `-N`, `--nodes` | Number of compute nodes (default: 1) |
| `-t`, `--time` | Walltime in `HH:MM:SS` format (default: `01:00:00`) |
| `-q`, `--queue` | Queue (PBS) or partition (SLURM) (default: `debug`) |
| `-A`, `--account` | Project/account for billing |
| `--filesystems` | PBS filesystems directive (default: `home`) |
| `--job-name` | Job name (auto-derived from command if omitted) |
| `--scheduler` | Force `PBS` or `SLURM` (auto-detected by default) |
| `--env PATH` | Existing target-side venv/conda/Python prefix, a Python executable under its `bin/` directory, or an environment tarball (`*.tar.gz`/`*.tgz`/`*.tar`, extracted to `.ezpz-env-$PBS_JOBID` in the job workdir); a `*.sh` path is auto-routed to `--env-setup-script` |
| `--env-setup-script PATH` | Target-side shell script to source before selecting `--env` |
| `--module-load` / `--ml` / `--module MOD` | `module load MOD` in the job shell (repeatable); composable with `--env`, mutually exclusive with `--env-setup-script` |
| `--dry-run` | Print the script without submitting |
| `--launch` / `--no-launch` | Wrap the command with `ezpz launch` (default: on) |
| `--copper` | Route the launched process tree through [ALCF Copper](launch/copper.md) (Aurora and Sunspot only). Injects `--copper` into the wrapped `ezpz launch` (generated commands only) |
| `--copper-path` | Repeatable absolute path to route through Copper (passed through to `ezpz launch`) |
| `--copper-mount` | FUSE mount point (default `/tmp/$USER/copper-$PBS_JOBID`) |
| `--copper-log-dir` | Copper log directory passed as `-d` (default `${PBS_O_WORKDIR:-cwd}/copper-$PBS_JOBID`) |
| `--copper-module` | Module to `module load` before launching (default: `copper`) |
| `--copper-address-book` | `facility` (default) or `discover`; use `discover` on systems whose nodes are absent from the staged facility address book (e.g. Sunspot) |
| `--gpus-per-node` | SLURM `--gpus-per-node` (ignored for PBS) |
| `--ntasks-per-node` | SLURM `--ntasks-per-node` (ignored for PBS) |
| `-C`, `--constraint` | SLURM `--constraint`, e.g. `gpu` (ignored for PBS) |
| `--strict` / `--no-strict` | Emit `set -eo pipefail` (default: on) |
| `--remote` | Submit to another machine, e.g. `--remote aurora` or positional `aurora` (see below) |
| `--backend` | `auto` (default), `ssh`, or `iri` — see [Remote submission](../guides/remote-submission.md) |
| `--workdir` | Exact remote working directory (pre-create it). Otherwise use shared-FS `$PBS_O_WORKDIR/ezpz-$PBS_JOBID` or `$SLURM_SUBMIT_DIR/ezpz-$SLURM_JOB_ID`, with a job-specific `$HOME` fallback. Never default to node-local `/tmp`. |

!!! tip "Positional remote sugar"

    `ezpz submit aurora -N2 -- python train.py` ≡ `ezpz submit --remote aurora -N2 -- python train.py`.
    The first positional that looks like a known host (`aurora`, `polaris`, `crux`, `sunspot`, `sophia`, `sirius`, `perlmutter`, `frontier`) is treated as `--remote`. Any `HOST JOBID` pair like `ezpz cancel aurora 123` works the same — `ezpz status aurora` lists your jobs on Aurora without `--remote`. Job IDs are numeric, hosts are alphabetic, so there is no ambiguity in practice.

!!! note "No double `ezpz launch`"

    `ezpz submit` already wraps with `ezpz launch` (CPU binding, rank counts, hostfile). If your command starts with `ezpz launch`, the redundant prefix is auto-stripped and a warning is printed. Use `--no-launch` only when you need custom launch flags (`ezpz submit --no-launch -- ezpz launch --timeout 600 -- python train.py`).

!!! warning "Perlmutter needs the GPU directives"

    Without `--gpus-per-node`, a SLURM GPU job is allocated **no GPUs**
    and fails at device init. Perlmutter also wants `-C gpu` to select
    the GPU node type:

    ```bash
    ezpz submit -N 2 -q debug -A m4388_g -C gpu \
        --gpus-per-node 4 --ntasks-per-node 4 \
        -- python3 -m ezpz.examples.fsdp_tp --tp 2
    ```

!!! tip "`--no-strict` for multi-arm experiment scripts"

    The generated script uses `set -eo pipefail`. In a script that runs
    several arms in sequence, an arm that times out (`rc=124`) or whose
    teardown returns non-zero would abort the job and lose every later
    arm. `--no-strict` keeps `pipefail` and drops `-e`.

    `set -u` is never emitted: Lmod is not `set -u`-clean, and sourcing
    `/etc/profile` under it aborts the script before it prints a line.

## Examples

### Dry-run to preview the generated script

```bash
ezpz submit --dry-run -N 2 -q debug -A myproject \
    -- python3 -m ezpz.examples.fsdp --model small
```

### Submit with specific filesystems (PBS/Aurora)

```bash
ezpz submit -N 2 -q debug -t 01:00:00 \
    --filesystems home:eagle:grand \
    -A myproject \
    -- python3 -m ezpz.examples.test
```

### Submit with `ezpz launch` wrapping

```bash
ezpz submit --launch -N 1 -q debug \
    -- python3 -m ezpz.examples.test
```

### Submit with Copper for import-heavy jobs on Sunspot

`--copper*` only applies to *generated* commands. Add the flags yourself when
submitting a hand-written script.

```bash
# Sunspot's nodes are not in Copper's staged facility address book:
ezpz submit -N 1 -t 00:30:00 -q workq -A datascience --filesystems tegu:home \
    --copper --copper-address-book discover \
    --copper-path /path/to/site-packages \
    -- python3 -m ezpz.examples.test
```

```bash
# Aurora: default facility address book matches its nodes
ezpz submit -N 2 -q debug -A myproject \
    --copper -- python3 -m ezpz.examples.test
```

Aurora and Sunspot are the only systems with a `copper` module; the flag is
rejected elsewhere at launch time, not at submit time.

Copper is available on Aurora and Sunspot only. Polaris and Sirius do not ship
a `copper` module, so `--copper` there cannot pass the launcher checks.

Note for `--remote`: the generated remote script bootstraps the latest ezpz
release from GitHub (or an existing install). `--copper*` flags are only
valid there once the remote environment provides a release that supports
them; use `--dry-run` to inspect the generated script first.

## Managed defaults

Without either environment flag, local submissions use `EZPZ_SETUP_ENV` when
set (a setup file or inline shell), otherwise the installed `utils.sh` and
`ezpz_setup_env`. This is site-aware setup, not a guarantee that the submitter's
current `VIRTUAL_ENV` or `CONDA_PREFIX` is reproduced. Use `--env` to select one.

Remote defaults choose the job-unique workdir, set proxies on recognized ALCF
targets, fetch `utils.sh`, and may install missing ezpz. This requires network
access; prefer staged setup scripts and a prebuilt environment for offline runs.

Remote workdir selection is independent of the environment overrides and always
happens first. Slurm jobs also get a job-ID suffix, including when `$HOME` is
the fallback base. Explicit `--workdir` directories are not suffixed.

Generated scripts also export a shared `TMPDIR`. PBS defaults it to a
node-local `/var/tmp/pbs.<id>...` path, and `/tmp` is node-local too — both
break cross-node rendezvous through files under `$TMPDIR` (for example the
multiprocessing resource-sharer sockets torch creates). The generated script
uses a shared path: `$PWD` when it is short enough for `AF_UNIX` sockets
(`sun_path` is 107 bytes and torch appends ~38), otherwise `~/.ezpz/tmp`.
Set `EZPZ_TMPDIR` to override.

## Example: `ezpz benchmark` on Aurora

The benchmark controller launches its own distributed payloads. Run it once
with `--no-launch`:

```bash
# Target-side placeholders; install ezpz and the benchmark dependencies first.
ezpz submit sunspot --dry-run --no-launch -N 2 -q workq -A ACCOUNT \
    --env-setup-script /shared/PROJECT/USER/site-setup.sh \
    --env /shared/PROJECT/USER/venvs/train \
    -- ezpz benchmark
```

Use [`ezpz fetch`](fetch.md) to retrieve a PBS stdout snapshot after submission.

### Historical benchmark run

The transcript below records an older v0.11.3 run. It is not the current script
or environment-option contract; use the commands above for new submissions.

```bash
#[aurora_frameworks-2025.3.1](ezpz-aurora_frameworks-2025.3.1)
#[04/02/26,10:24:48][aurora-uan-0009][/f/A/f/p/s/ezpz][dev][$?]
; ezpz submit -A AuroraGPT -N 2 -q capacity -t 00:30:00 -- ezpz benchmark
Generated job script:
------------------------------------------------------------
#!/bin/bash --login
#PBS -l select=2
#PBS -l walltime=00:30:00
#PBS -l filesystems=home
#PBS -A AuroraGPT
#PBS -k doe
#PBS -j oe
#PBS -q capacity
#PBS -N ezpz

set -eo pipefail
cd /lus/flare/projects/AuroraGPT/foremans/projects/saforem2/ezpz

# ── Environment setup ──
source /path/to/site-packages/ezpz/bin/utils.sh && ezpz_setup_env

ezpz benchmark

------------------------------------------------------------
Submitted job 8414055.aurora-pbs-0001.hostmgmt.cm.aurora.alcf.anl.gov
Script saved to /lus/flare/projects/AuroraGPT/foremans/projects/saforem2/ezpz/.ezpz-submit-20260402_102453.sh
took: 5s
```

### Output

??? quote "Job output"

    ```bash
    [2026-04-02-104328][I][/dev/fd/63:2850] Detected PBS scheduler environment.
    [2026-04-02-104328][W][/dev/fd/63:2886] Current working directory does not match PBS_O_WORKDIR! This may cause issues with the job submission.
    [2026-04-02-104328][W][/dev/fd/63:2887] PBS_O_WORKDIR /flare/AuroraGPT/foremans/projects/saforem2/ezpz
    [2026-04-02-104328][W][/dev/fd/63:2888] WORKING_DIR /lus/flare/projects/AuroraGPT/foremans/projects/saforem2/ezpz
    [2026-04-02-104328][W][/dev/fd/63:2889] Exporting PBS_O_WORKDIR=WORKING_DIR=/lus/flare/projects/AuroraGPT/foremans/projects/saforem2/ezpz and continuing...
    [2026-04-02-104328][I][/dev/fd/63:2582] [ezpz_setup_env]...
    [2026-04-02-104328][I][/dev/fd/63:1363] [PYTHON]
    [2026-04-02-104328][I][/dev/fd/63:1370]   - No conda_prefix OR pythonuserbase OR virtual_env found in environment. Setting up conda...
    Lmod Warning: ONEAPI_DEVICE_SELECTOR has been set to
    "opencl:gpu;level_zero:gpu"
    to enable Triton-XPU, vLLM, Ray, and dpctl functionality.

    If you encounter issues, you can revert to:
      export ONEAPI_DEVICE_SELECTOR="level_zero:gpu"

    If you do need to revert, please email support@alcf.anl.gov
    so we can track and address compatibility issues.

    While processing the following module(s):
        Module fullname      Module Filename
        ---------------      ---------------
        frameworks/2025.3.1  /opt/aurora/26.26.0/modulefiles/frameworks/2025.3.1.lua

    Lmod Warning: ONEAPI_DEVICE_SELECTOR has been set to
    "opencl:gpu;level_zero:gpu"
    to enable Triton-XPU, vLLM, Ray, and dpctl functionality.

    If you encounter issues, you can revert to:
      export ONEAPI_DEVICE_SELECTOR="level_zero:gpu"

    If you do need to revert, please email support@alcf.anl.gov
    so we can track and address compatibility issues.

    While processing the following module(s):
        Module fullname      Module Filename
        ---------------      ---------------
        frameworks/2025.3.1  /opt/aurora/26.26.0/modulefiles/frameworks/2025.3.1.lua

    [2026-04-02-104330][I][/dev/fd/63:852] Setting FI_MR_CACHE_MONITOR=userfaultfd
    [2026-04-02-104330][I][/dev/fd/63:934] List of active modules:

    Currently Loaded Modules:
      1) gcc/13.4.0
      2) oneapi/release/2025.3.1
      3) mpich/opt/5.0.0.aurora_test.3c70a61
      4) libfabric/1.22.0
      5) cray-pals/1.8.0
      6) cray-libpals/1.8.0
      7) gcc-runtime/13.4.0-2tg3zy7            (H)
      8) intel-oneapi-runtime/2025.3.1-h4uj4w3 (H)
      9) hdf5/1.14.6
     10) pti-gpu/0.16.0-rc1
     11) miniforge3/25.11.0-1
     12) frameworks/2025.3.1

      Where:
       H:  Hidden Module

    [2026-04-02-104330][I][/dev/fd/63:1383]   - Found Python at /opt/aurora/26.26.0/frameworks/aurora_frameworks-2025.3.1
    [2026-04-02-104330][I][/dev/fd/63:1204]   - Found python root at /opt/aurora/26.26.0/frameworks/aurora_frameworks-2025.3.1
    [2026-04-02-104330][I][/dev/fd/63:1219]   - No VIRTUAL_ENV found in environment!
    [2026-04-02-104330][I][/dev/fd/63:1222]   - Looking for venv in venvs/aurora/ezpz-aurora_frameworks-2025.3.1...
    [2026-04-02-104330][I][/dev/fd/63:1246]   - Activating existing venv in VENV_DIR=venvs/ezpz-aurora_frameworks-2025.3.1
    [2026-04-02-104330][I][/dev/fd/63:1248]   - Found /lus/flare/projects/AuroraGPT/foremans/projects/saforem2/ezpz/venvs/aurora/ezpz-aurora_frameworks-2025.3.1/bin/activate
    [2026-04-02-104330][I][/dev/fd/63:1418]   - Using python from: /lus/flare/projects/AuroraGPT/foremans/projects/saforem2/ezpz/venvs/aurora/ezpz-aurora_frameworks-2025.3.1/bin/python3
    [2026-04-02-104330][I][/dev/fd/63:2424] [JOB]
    [2026-04-02-104330][I][/dev/fd/63:2425]   - Parsing job env for foremans
    [2026-04-02-104330][I][/dev/fd/63:2426]   - Detected pbs scheduler
    [2026-04-02-104330][I][/dev/fd/63:2427]   - Machine: aurora
    [2026-04-02-104330][I][/dev/fd/63:2428]   - Hostname: x4514c6s0b0n0
    [2026-04-02-104330][I][/dev/fd/63:2338]   - PBS_JOBID=8414055.aurora-pbs-0001.hostmgmt.cm.aurora.alcf.anl.gov
        to calculate:
          - num_hosts: 2
          - num_cores_per_host: 208
          - num_cpus_per_host: 104
          - num_gpus_per_host: 12
          - depth: 8
          - num_gpus: 24
    [2026-04-02-104331][I][/dev/fd/63:1844] [HOSTS]
    [2026-04-02-104331][I][/dev/fd/63:1846]   - Detected PBS Scheduler
    [2026-04-02-104331][I][/dev/fd/63:1864]   - HOSTFILE=/var/spool/pbs/aux/8414055.aurora-pbs-0001.hostmgmt.cm.aurora.alcf.anl.gov
    [2026-04-02-104331][I][/dev/fd/63:1865]   - NHOSTS=2
    [2026-04-02-104331][I][/dev/fd/63:1866]   - HOSTS:
    [2026-04-02-104331][I][/dev/fd/63:1869]     - [host:0] - x4514c6s0b0n0.hsn.cm.aurora.alcf.anl.gov
    [2026-04-02-104331][I][/dev/fd/63:1869]     - [host:1] - x4514c6s1b0n0.hsn.cm.aurora.alcf.anl.gov
    [2026-04-02-104331][I][/dev/fd/63:2030] [DIST_INFO]
    [2026-04-02-104331][I][/dev/fd/63:2031]   - HOSTFILE=/var/spool/pbs/aux/8414055.aurora-pbs-0001.hostmgmt.cm.aurora.alcf.anl.gov
    [2026-04-02-104331][I][/dev/fd/63:2032]   - NHOSTS=2
    [2026-04-02-104331][I][/dev/fd/63:2033]   - NGPU_PER_HOST=12
    [2026-04-02-104331][I][/dev/fd/63:2034]   - NGPUS=24
    [2026-04-02-104331][I][/dev/fd/63:2606] [✓] Finished [ezpz_setup_env]
    Benchmark output directory: outputs/benchmarks/20260402_104339
    Environment info written to outputs/benchmarks/20260402_104339/env.json
    Running 7 example(s): test, fsdp, vit, fsdp_tp, diffusion, hf, hf_trainer

    ════════════════════════════════════════════════════════════════
      [1/7] Running: test
             cmd: ezpz launch python3 -m ezpz.examples.test --model small
             log: outputs/benchmarks/20260402_104339/test.log
    ════════════════════════════════════════════════════════════════
      ✓ test completed in 2m 36s

    ════════════════════════════════════════════════════════════════
      [2/7] Running: fsdp
             ETA: ~15m 37s remaining
             cmd: ezpz launch python3 -m ezpz.examples.fsdp --model small
             log: outputs/benchmarks/20260402_104339/fsdp.log
    ════════════════════════════════════════════════════════════════
      ✓ fsdp completed in 40s

    ════════════════════════════════════════════════════════════════
      [3/7] Running: vit
             ETA: ~8m 12s remaining
             cmd: ezpz launch python3 -m ezpz.examples.vit --model small --warmup 0 --fsdp
             log: outputs/benchmarks/20260402_104339/vit.log
    ════════════════════════════════════════════════════════════════
      ✓ vit completed in 59s

    ════════════════════════════════════════════════════════════════
      [4/7] Running: fsdp_tp
             ETA: ~5m 41s remaining
             cmd: ezpz launch python3 -m ezpz.examples.fsdp_tp --model small --dataset stanfordnlp/imdb
             log: outputs/benchmarks/20260402_104339/fsdp_tp.log
    ════════════════════════════════════════════════════════════════
      ✓ fsdp_tp completed in 2m 05s

    ════════════════════════════════════════════════════════════════
      [5/7] Running: diffusion
             ETA: ~4m 46s remaining
             cmd: ezpz launch python3 -m ezpz.examples.diffusion --model small --dataset stanfordnlp/imdb
             log: outputs/benchmarks/20260402_104339/diffusion.log
    ════════════════════════════════════════════════════════════════
      ✓ diffusion completed in 45s

    ════════════════════════════════════════════════════════════════
      [6/7] Running: hf
             ETA: ~2m 50s remaining
             cmd: ezpz launch python3 -m ezpz.examples.hf --dataset_name=eliplutchok/fineweb-small-sample --streaming --model_name_or_path meta-llama/Llama-3.2-1B --bf16=true --do_train=true --do_eval=true --report-to=wandb --logging-steps=1 --max-steps=100 --optim=adamw_torch --logging-first-step --include-for-metrics=inputs,loss --max-eval-samples=100 --per_device_train_batch_size=1 --per_device_eval_batch_size=1 --block_size=2048 --fsdp=auto_wrap --output_dir=outputs/benchmarks/20260402_104339/outputs/ezpz.hf/20260402_104339
             log: outputs/benchmarks/20260402_104339/hf.log
    ════════════════════════════════════════════════════════════════
      ✓ hf completed in 3m 53s

    ════════════════════════════════════════════════════════════════
      [7/7] Running: hf_trainer
             ETA: ~1m 50s remaining
             cmd: ezpz launch python3 -m ezpz.examples.hf_trainer --dataset_name=eliplutchok/fineweb-small-sample --streaming --model_name_or_path meta-llama/Llama-3.2-1B --bf16=true --do_train=true --do_eval=true --report-to=wandb --logging-steps=1 --max-steps=100 --optim=adamw_torch --logging-first-step --include-for-metrics=inputs,loss --max-eval-samples=100 --per_device_train_batch_size=1 --per_device_eval_batch_size=1 --block_size=2048 --fsdp=auto_wrap --output_dir=outputs/benchmarks/20260402_104339/outputs/ezpz.hf_trainer/20260402_104339
             log: outputs/benchmarks/20260402_104339/hf_trainer.log
    ════════════════════════════════════════════════════════════════
      ✓ hf_trainer completed in 2m 53s

    ════════════════════════════════════════════════════════════════
      7/7 passed in 13m 54s
    ────────────────────────────────────────────────────────────────
      ✓ test           2m 36s
      ✓ fsdp              40s
      ✓ vit               59s
      ✓ fsdp_tp        2m 05s
      ✓ diffusion         45s
      ✓ hf             3m 53s
      ✓ hf_trainer     2m 53s
    ════════════════════════════════════════════════════════════════

    Generating report...
    ```

### Benchmark Report

| Key        | Value                                                         |
|------------|---------------------------------------------------------------|
| Date       | 2026-04-02T15:43:39                                           |
| Git Commit | `3f8cb86` (branch: dev)                                       |
| Job ID     | 8414055.aurora-pbs-0001.hostmgmt.cm.aurora.alcf.anl.gov (PBS) |
| Nodes      | 2 × 12 GPUs = 24 total                                       |
| Python     | 3.12.12                                                       |
| PyTorch    | 2.10.0a0+git449b176                                           |
| ezpz       | 0.11.3                                                        |

| Example    | Status | Wall Time | Steps | Final Loss | dt (s, steady) | Throughput (steady) | W&B                                                                                       |
|------------|--------|-----------|-------|------------|-------------|--------------|-------------------------------------------------------------------------------------------|
| test       | ✅      | 2m36s     | 199   | 0.2045     | 0.0151      | —            | [link](https://wandb.ai/aurora_gpt/ezpz.examples.test/runs/1z5ossno)                      |
| fsdp       | ✅      | 40s       | —     | —          | —           | —            | [link](https://wandb.ai/aurora_gpt/ezpz.examples.fsdp/runs/14qby73f)                      |
| vit        | ✅      | 59s       | 4     | —          | —           | —            | [link](https://wandb.ai/aurora_gpt/ezpz.examples.vit/runs/v8c3zcrg)                       |
| fsdp_tp    | ✅      | 2m05s     | —     | —          | —           | —            | [link](https://wandb.ai/aurora_gpt/ezpz.examples.fsdp_tp/runs/8bwphqxa)                   |
| diffusion  | ✅      | 45s       | —     | —          | —           | —            | [link](https://wandb.ai/aurora_gpt/ezpz.examples.diffusion/runs/yz3v0qcd)                 |
| hf         | ✅      | 3m53s     | 105   | 1.5889     | 0.4126      | 124692 tok/s | [link](https://wandb.ai/aurora_gpt/ezpz-hf-meta-llama-Llama-3.2-1B/runs/att7dkdq)         |
| hf_trainer | ✅      | 2m53s     | —     | —          | —           | —            | [link](https://wandb.ai/aurora_gpt/ezpz-hf_trainer-meta-llama-Llama-3.2-1B/runs/oawqgr4g) |

## Account Fallback

If `--account` is not provided, `ezpz submit` checks these environment variables
in order:

- `PBS_ACCOUNT` (PBS)
- `SLURM_ACCOUNT` (SLURM)
- `PROJECT`
