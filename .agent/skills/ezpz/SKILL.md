---
name: ezpz
description: Use when running, testing, or benchmarking ezpz on an HPC system (Aurora, Sunspot, Polaris, Perlmutter) — job submission, environment setup, and the failure modes that silently produce wrong results. Covers submit/status/fetch/launch, CCL hangs, proxy/modules, and per-machine caveats.
---

# Running ezpz on HPC

Read this **before** writing a batch script or ssh'ing into a cluster.
Everything here was learned by losing allocations to it.

## The one-liner

On **every** ALCF system, in the repo root:

```bash
source <(curl -fsSL https://ezpz.cool/utils.sh) && ezpz_setup_env
ezpz launch python3 -m ezpz.examples.test
```

`ezpz_setup_env` is the whole setup: it selects the python/venv, loads
the machine's module stack, and builds the hostfile. **Do not
hand-assemble it** from `ezpz_load_modules_<machine>` +
`ezpz_setup_conda_<machine>` + a venv activation. Four Sunspot
allocations were burned doing that; each failed differently and none
produced a result.

To exercise a working tree instead of the installed package:

```bash
uv pip install -e .   # editable install
```

## Prefer `ezpz submit` over hand-writing a batch script

`ezpz submit` generates the scheduler script for you (PBS/SLURM
auto-detected), emits `#!/bin/bash --login` + proxy + workdir, and
wraps with `ezpz launch` (hostfile + CPU binding). Always prefer it.

## Quick dispatch

| intent | command | notes |
|---|---|---|
| smoke on login node | `source <(curl -fsSL https://ezpz.cool/utils.sh) && ezpz_setup_env` → `ezpz launch python3 -m ezpz.examples.test` | 4-line contract, see below |
| remote smoke (one node) | `ezpz submit --remote <host> -N 1 -q debug --time 00:30:00 -- python3 -m ezpz.examples.test` | then `ezpz status` / `ezpz fetch` |
| multi-node training | `ezpz submit -N 2 -q debug -A <acct> --filesystems home,flare -- python3 -m ezpz.examples.fsdp_tp --model large --tp 2` | add `--gpus-per-node`, `-C gpu` on Perlmutter |
| watch progress | `ezpz status --limit 10` (fanout), `ezpz status --remote <host> --limit 5`, `ezpz fetch $JID --remote <host> --lines 40` | fanout is zero-scrape; see `docs/cli/status.md`, `docs/cli/fetch.md` |
| cancel / extend | `ezpz cancel $JID --remote <host> --dry-run`, `ezpz extend $JID --remote <host> --time 02:00:00` | both take `--backend [auto\|ssh\|iri]` (SSH = `qdel`/`qalter`); `JOB_ID` is required, even with `--dry-run`, and comes **first** (`ezpz extend $JID aurora`, not `ezpz extend aurora $JID`). **Never `ezpz cancel $JID --dry-run` without `--remote`** — until fixed (see PR for cancel `--dry-run`), the local path runs `qdel`/`scancel` before checking `--dry-run`; see `docs/cli/cancel.md`, `docs/cli/extend.md` |
| local launch | `ezpz launch python3 -m ezpz.examples.fsdp --model small` | computes hostfile + `--cpu-bind`, `--timeout`; see `docs/cli/launch/index.md` |
| benchmark sweep | `ezpz benchmark --model small` | see `docs/cli/benchmark.md` |
| CLI from an uninstalled checkout | `python3 -c "from ezpz.cli import main; main()" <cmd>` | `python3 -m ezpz.cli` does **not** work (package, no `__main__`); `python3 -m ezpz.examples.<name>` does |
| completions | `ezpz completion bash\|zsh\|fish` | see `docs/cli/completion.md` |

`ezpz submit` auto-wraps with `ezpz launch` (hostfile + CPU binding). Pass `--no-launch` only for custom launch flags. A redundant `ezpz launch` prefix is stripped with a warning. `ezpz submit --dry-run` prints the script without submitting.

### Smoke — the four-line contract

The smoke is intentionally tiny — no `PYTHONPATH`, no `bash -c` wrapper, no `--workdir` pinning to a shared cache. Each submit gets a fresh `ezpz-<timestamp>` workdir so its venv can't go stale:

```bash
# On a login node (interactive):
NOW=$(date "+%Y-%m-%d-%H%M%S"); tdir="ezpz-${NOW}"; mkdir "${tdir}" && cd "${tdir}" && pwd
source <(curl -fsSL https://ezpz.cool/utils.sh) && ezpz_setup_env
uv pip install ezpz-ai
ezpz launch python3 -m ezpz.examples.test

# Via ezpz submit (preferred — proxy + --login + workdir + launch handled):
# Default (no --workdir): job gets its own WORKDIR on shared FS — nothing to create.
ezpz submit --remote aurora -N 1 -q debug --time 00:30:00 -- python3 -m ezpz.examples.test
# Then watch:
ezpz status --limit 10; ezpz fetch $JID --remote aurora --lines 40
```

Repeat the submit per host; `ezpz status` fanout picks them all up in one table.
Only pass `--workdir` when you control the directory and have already created
it on the target host (otherwise `cd $WORKDIR` fails before setup).

Anti-pattern: hand-building `qsub … -- /bin/bash $D/script.sh` with a separate `smoke-wrap.sh` + `smoke-job.sh` — that trio is how the harness grew stale-venv `127 ezpz: command not found` (`0.31.1`/`0.24.0`).

### Submit — flags worth knowing

```bash
ezpz submit --help
```

Key flags: `--remote` (or positional `ezpz submit aurora …`), `--backend [auto|ssh|iri]`, `-N` nodes, `-q` queue, `-A` account, `-t`/`--time` walltime, `--workdir` (must exist; PBS defaults to `$PBS_O_WORKDIR/ezpz-$PBS_JOBID`, Slurm to `$SLURM_SUBMIT_DIR/ezpz-$SLURM_JOB_ID`), `--filesystems`, `--job-name`, `--no-launch`, `--no-strict`, `--dry-run`, `--gpus-per-node`, `-C` constraint, `--copper` (see "Launch"). Those resource flags apply only to generated commands.

**Environment flags** (all explicit — each replaces the managed `curl … utils.sh` bootstrap; details under "Remote control"). Caveat: `--ml` without `--env` still runs an inherited `EZPZ_SETUP_ENV` from the submitting shell (which may download/install), so `unset EZPZ_SETUP_ENV` for module-only setup:

- `--env PREFIX` — existing venv/conda/Python prefix on the target. Shorthands: `--env x.sh|x.bash` is auto-routed to `--env-setup-script`; `--env x.tar.gz|x.tgz|x.tar` is extracted into `.ezpz-env-$PBS_JOBID` in the job workdir (shared FS, so every node sees it — not `/tmp`) and activated.
- `--env-setup-script PATH` — target-side script sourced before `--env`.
- `--ml/--module/--module-load MOD` — repeatable `module load MOD` lines, run before `--env`. Composes with `--env`; rejected with `--env-setup-script` (or a `.sh` `--env`). With `--ml` alone and launch on, the job exits 1 right after setup if `ezpz` is not on `PATH` (`ezpz is not on PATH after --module-load`) — add `--env /path/to/venv-with-ezpz`, or `--no-launch`. `--ml` alone also exports `CCL_OP_SYNC=${CCL_OP_SYNC:-1}`.

**Existing scheduler scripts** (`ezpz submit job.pbs`; also `.sh/.bash/.job/.sbatch/.slurm`) are submitted as-is with a bare `qsub`/`sbatch`, locally and over SSH: `-N/-t/-q/-A/--filesystems/--job-name/--gpus-per-node/--ntasks-per-node/-C`, `--env`/`--env-setup-script`/`--ml`, and every `--copper*` flag are rejected, and there is no `-o` or `-v`. Put every resource, the output path (`#PBS -o`), and a default for every knob inside the script (use `ezpz launch --copper …` inside it if you want Copper). With `--remote`, the local file is piped to `~/.ezpz-remote-job.sh` and submitted from `--workdir`; script mode always uses SSH (IRI would take node count/walltime/queue from CLI defaults, not the directives), and `--backend iri` is rejected. Older ezpz silently dropped those flags and let `auto` try IRI — on those versions pass `--backend ssh` explicitly. Always `--dry-run` first:

```bash
ezpz submit job.pbs --remote aurora --workdir /lus/flare/projects/<proj>/<repo> --dry-run
```

Full contract: `docs/guides/remote-submission.md`, `docs/cli/submit.md`.

### Status / fetch / logs

- `ezpz status` with no args fans out to every reachable host (IRI + SSH) — columns Host/Job ID/User/State/Queue/Output/Exit + running-nodes block like `qmert`. Filters: `--owner`, `--all-users`, `--historical`, `--states`, `--queue`.
- `ezpz status --remote <host>` — per-host. Add `--watch` to poll (`--interval 10`, `--once`, `--no-notify`); requires `--remote`.
- `ezpz fetch $JID --remote <host> --lines 40` — one PBS stdout snapshot, not a live tail. Dedupe is on by default (`--no-dedupe` for verbatim). Discovery may use IRI, reading still needs SSH; the path fallback is PBS `qstat`, not Slurm. `--out err|both` exists but stream selection is incomplete — don't promise it.
- **The `.o` file is written during the run**, so a mid-run fetch/copy is partial. Classify a run only after it reaches state `F`.
- `ezpz logs $JID --remote <host> --example test --lines 20` — per-example; the workdir resolver is site-specific, so don't promise it as portable.

See `docs/cli/status.md`, `docs/cli/fetch.md`, `docs/cli/logs.md`. Where IRI-submitted output lands: "Remote control" → IRI.

### Launch

`ezpz launch` computes hostfile, rank counts, and the `--cpu-bind=list:…` map for the machine. **Always use it** over bare `mpiexec`; a hand-written `mpiexec -n 24 -ppn 12` supplies no CPU binding and is a confound for timing-sensitive hangs (an entire #252 campaign ran that way).

```bash
ezpz launch python3 -m ezpz.examples.fsdp_tp --tp 2   # yes
mpiexec -n 24 -ppn 12 python3 -m ezpz.examples.fsdp_tp --tp 2   # no
```

Bare `mpiexec` is defensible only for non-training fan-out (unpacking a venv one-per-node, reaping ranks) — say so in a comment when you do it. This is the canonical copy of the rule; `references/experiment-scripts.md` adds the experiment-specific reasons.

**Copper** (`ezpz launch --copper`, PBS only): routes Python imports through an ALCF Copper read-only caching FUSE mount instead of Lustre. `--copper-path DIR` (repeatable, absolute; default: the interpreter's site-packages), `--copper-module NAME` (default `copper`), `--copper-mount`, `--copper-log-dir`, and `--copper-address-book discover` on Sunspot (its nodes are not in the facility book; Aurora uses the default `facility`). `ezpz submit --copper …` forwards the same flags to the wrapped launch; it is PBS-only, rejected with `--no-launch`, and rejected in script mode. Stop on `qdel`/walltime is **best-effort**: ezpz starts `stop_copper*.sh` on SIGTERM, but PBS SIGKILLs the job before the ~20 s stop finishes (Aurora job 9146346), leaving the node-local mount to the PBS epilogue.

See `docs/cli/launch/index.md`, `docs/cli/launch/copper.md`.

## Inside a batch script, two things matter

Use `ezpz submit` and both are handled. The rest of this section is the "why".

### Compute nodes need the proxy; PBS scripts must be login shells

- Proxy: `http_proxy=http://proxy.alcf.anl.gov:3128` (and
  `https_proxy`/`no_proxy`) — `ezpz submit` emits this; for interactive
  shells put it in `~/.bashrc`/`~/.zshrc`.
- Shebang: `#!/bin/bash --login` sets `MODULEPATH` so `module load`
  works; `ezpz submit` already emits it.

HF caches (`hf`/`hf_trainer`/`fsdp_tp`/`diffusion`) must be pre-staged:
`ls "${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}"`.

### Login-node checks do not predict compute-node behaviour

`ezpz_setup_env` **fails on the Sunspot login node** (`CONDA_PREFIX
still not set`) because `module load frameworks` is a compute-node
thing. A login-node smoke test is not evidence the job will work —
and conversely, a login-node success is not evidence either: a
Perlmutter module combination that verified clean on the login node
still died with `ImportError: libcudart.so.13` on the compute nodes.

## Machine specifics

| | Sunspot | Aurora | Polaris | Sirius | Perlmutter |
|---|---|---|---|---|---|
| accel | PVC (XPU) | PVC (XPU) | A100 | NVIDIA, CUDA 13 stack (model not in code) | A100 |
| collectives | xccl | xccl | NCCL | NCCL (inferred from CUDA; unverified) | NCCL |
| per node | 12 tiles | 12 tiles | 4 GPUs | unknown | 4 GPUs |
| scheduler | PBS | PBS | PBS | PBS | SLURM |

**Sunspot.** `qsub` is not on `$PATH` over plain ssh — use
`/opt/pbs/bin/qsub`. All four flags are required:

```
/opt/pbs/bin/qsub -l select=2 -l walltime=01:00:00 \
  -l filesystems=tegu:home -A datascience -q workq \
  -o $D/job.o -e $D/job.e -- /bin/bash $D/script.sh
```

- `-A datascience` — `Aurora_deployment` has no active Sunspot allocation.
- `-l filesystems=tegu:home` — required; `flare` is not valid here.
- Scripts **and** `-o`/`-e` must live on a shared filesystem. The login
  node's `/tmp` is not the compute node's `/tmp`.
- `$HOME/datascience` → `/lus/tegu/projects/datascience` (same dir).

**Polaris.** `module use /soft/modulefiles` first, then
`module load conda && conda activate base`. Available conda modules, as
of 2026-09-26: `2025-09-25` (the default, torch 2.8.0), `2025-09-28`,
`2026-09-17` (torch 2.14.0), and `2026-10-01` (torch 2.14.0).
`2026-10-01` is the newest and is **verified working end-to-end on
compute nodes** (job 7660718: module load, activate, FSDP+TP at tp=2 and
tp=4 across 2 nodes over NCCL). `2026-09-17` is likewise verified —
module load, activate, `ezpz_setup_job`, and a 2-node NCCL collective —
but neither is the site default
(`.modulerc.lua` still has its `module_version(..., "default")`
commented out), so `ezpz_setup_conda_polaris` still pins `2025-09-25`.
To use the newer one, preload it: `ezpz_setup_conda_polaris` early-returns
when `CONDA_PREFIX` is already set, which is the supported way to choose
a different conda.

**Sirius** (ezpz #294). What the code establishes:

- Login nodes are `sirius-uan-NNNN`; compute nodes are `x3*` like
  Polaris, told apart by `PBS_O_HOST=sirius*` (`utils.sh`
  `ezpz_get_machine_name`) or a `sirius` domain (`distributed.py`).
  `MASTER_ADDR` uses `<host>.hsn.cm.sirius.alcf.anl.gov`.
- `ezpz_setup_env` loads `conda/2026-10-09` from `/soft/modulefiles`
  (Torch CUDA 13.0 / cuDNN 9.26) and activates `base`. The site
  **default** `conda` module is the Polaris CUDA 12.9 / cuDNN 9.13 stack
  and fails at the first convolution with
  `CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED` — don't `module load conda`
  by hand. Overrides: `EZPZ_SIRIUS_CONDA_MODULE`,
  `EZPZ_SIRIUS_MODULE_ROOT`, `EZPZ_SIRIUS_CUDNN_MODULE` (set to `none` to
  skip the `cudnn/9.26.0` module when the venv ships its own cuDNN).
  `ezpz_load_modules_sirius` loads only the
  CUDA 13 runtime (`PrgEnv-gnu craype-x86-milan cray-hdf5-parallel
  cudnn/9.26.0 gcc-native`) for custom envs.
- `ezpz submit --remote sirius` is PBS over SSH (no IRI resource) and
  gets the ALCF proxy.
- **Not established anywhere in the repo:** queue names, the
  `--filesystems` value, the `-A` account, and accel count per node. Ask
  or check `qstat -Q` / `qmgr` on Sirius rather than copying Polaris
  values.
- Caveat (as of v0.38.0): when a conda/venv is already active, and on
  the micromamba fallback, `ezpz_setup_conda_sirius` runs
  `return ezpz_sirius_load_cuda13_modules`. Bash `return` needs a number,
  so this prints `numeric argument required`, returns 2, and **never
  loads the CUDA 13 modules**. Run `ezpz_load_modules_sirius` yourself
  in that case.

**Perlmutter.** `module load nccl/2.24.3` or **NCCL silently falls back
to TCP** — 8.3× slower inter-node, no error, nothing in the log. Also
load `cudatoolkit/12.9` and do **not** swap it per torch build: the
NERSC NCCL plugin links `libcudart.so.12`, so under `cudatoolkit/13.0`
it fails with `Failed to initialize any NET plugin`.

!!! warning "That `module load nccl/…` may be inert"

    The NERSC PyTorch 2.13 install bundles its own `libnccl.so.2`
    (2.29.7) under `site-packages/nvidia/nccl/lib/`, which **wins via
    RPATH** — so the module load changes nothing and you are running a
    different NCCL than you asked for. Verify with `NCCL_DEBUG=INFO`
    rather than assuming; that mismatched pairing (aws-ofi-nccl 1.6.0
    against NCCL 2.29.7) is the leading suspect in ezpz #239.

## `CCL_OP_SYNC=1` on XPU: required for FSDP2 + TP>1

On oneCCL 2022.x (Aurora/Sunspot `frameworks/2026.1.0`), a 2D
`(dp_shard, tp)` mesh **hangs without `CCL_OP_SYNC=1`**. Measured on Sunspot,
24 ranks / 2 nodes, arms alternating within single allocations:

| setting | completions |
|---|---|
| `CCL_OP_SYNC=1` | **20/20** |
| unset (oneCCL default) | **2/20** |

~90% of runs hang with `SequenceParallel`, ~8% without it. The hang has **no
error, no traceback and no watchdog** — ranks stay alive inside a collective
that never returns, stopping at a different iteration each run (0, 2, 13, 54,
93, 117, 171 all observed).

**ezpz now defaults this to `1`** in every XPU setup entry point
(`ezpz_load_modules_*`, `ezpz_setup_xpu`, and `ezpz_setup_conda_*` — the last
being the one the recommended `ezpz_setup_env` flow actually reaches).
`tests/test_ccl_op_sync_default.sh` pins all five.

**An explicit caller value always wins, in both directions**, and is
preserved across `module load`:

```bash
export CCL_OP_SYNC=0   # async opt-in, for workloads that have measured it
export CCL_OP_SYNC=1   # explicit sync (same as the default)
```

Choose `0` deliberately only if you have measured your own workload: a
64-node / 768-rank TorchTitan run was ~27x slower synchronous, so at scale
the trade can invert. It is a default, not a policy.

`0` is oneCCL's own default, so `export CCL_OP_SYNC=0` is not a no-op — it is
the hanging configuration. oneCCL confirms the change in its log:

```
|CCL_WARN| value of CCL_OP_SYNC changed to be 1 (default:0)
```

**Cost: ~11%** (240 steps: async 83-88 s, sync 92 s on every run —
synchronous completion also makes runtime near-deterministic). Note this is
the *opposite* trade from the TorchTitan measurement above: async is faster
when it works, and on oneCCL 2022.x with FSDP2+TP it frequently does not.

Five other oneCCL knobs were tested against a live control and **none** help:
`CCL_ATL_SYNC_COLL=1`, `CCL_ZE_DEPS_SYNC=1`, `CCL_ZE_SERIALIZE=1`,
`CCL_WORKER_WAIT=0`, `CCL_STRICT_ORDER=1`, `CCL_SYCL_OUTPUT_EVENT=0`.

!!! warning "The loudest message in the log is a red herring"

    Every hung run is full of

    ```
    |CCL_WARN| explicit dependencies are not supported for group calls: reduce_scatter
    ```

    It is not the mechanism. `CCL_ZE_DEPS_SYNC=1` — the knob that warning
    names — gives **0/8 completions**, no better than control. The warning
    also appears at the same rate (~24 per iteration) in runs that complete.

Background and full evidence: ezpz #252.

## Debugging a hang

**Lower `TORCH_DDP_TIMEOUT`.** It defaults to 3600 s, so a deadlock
outlives a debug allocation and looks like silence rather than a
watchdog dump. This is the single highest-value diagnostic:

```bash
export TORCH_DDP_TIMEOUT=300
export TORCH_NCCL_DESYNC_DEBUG=1
export TORCH_NCCL_TRACE_BUFFER_SIZE=2000
```

**Actually set it.** A full session was spent on #252 with the default
3600 s timeout, so every hang ran its whole budget in silence and had to
be diagnosed by attaching `py-spy` to wedged ranks afterwards. The
watchdog would have named the stuck collective on its own.

On XPU the NCCL-specific variables above are inert; the timeout is not.
`py-spy dump --pid <rank>` remains the fallback, and it is what finally
showed ranks blocked in *different* collectives:

```bash
mapfile -t pids < <(pgrep -f "[e]zpz.examples.fsdp_tp")
for p in "${pids[@]}"; do py-spy dump --pid "$p" | head -30; done
```

Dump **every rank on every node**, not one node: an 8/4 split read from
a single node was really 8/16 across two, and the shape of the split is
the evidence.

## Writing an experiment script

The full rule list — copy argv not approximations, capture `rc` before
any pipe, never classify by exit code, a third `INDETERMINATE` verdict,
reap orphaned ranks after every arm, discriminate zero-iteration runs by
elapsed time, warm caches with the exact config, test the classifier on
recorded logs, a feeder for `debug`-queue campaigns — lives in
[`references/experiment-scripts.md`](references/experiment-scripts.md).
Read it before writing a multi-arm harness; every rule there cost a
#252 allocation.

`ezpz benchmark` used to need an `ezpz` console script on `PATH` (a shim
was documented here); since v0.28.2 (#262) `run_all.py` falls back to
`python -c "from ezpz.cli import main; main()" launch` itself.

## Gotchas that produce silently wrong results

- **PALS `mpiexec` copies the executable unless told not to.** On
  Aurora, Sunspot, Polaris and Sirius, `--transfer` is PALS' default:
  `python3` is copied to `/var/run/palsd/<id>/files/0/python3`, which
  has no `pyvenv.cfg`, so every rank runs the **base** interpreter, not
  your venv. The head node looks fine; the ranks import whatever the
  base env and `~/.local` provide (Polaris job 7905981: stale ezpz
  0.24.0 from `~/.local`). `ezpz launch` now adds `--no-transfer` for
  PALS (`EZPZ_MPI_TRANSFER=1` restores the copy). Any bare `mpiexec`
  you write needs `--no-transfer` too. Verify per rank, not on the
  head node: print `sys.executable` / `sys.prefix` from each rank.

- **Never pipe `module load`.** A pipeline runs its stages in a
  **subshell**, so everything a modulefile exports via `execute{}` —
  including the `conda` shell function — is discarded when the subshell
  exits. Trimming a banner is enough to break it:

  ```bash
  module load conda/2026-09-17 | grep -v Lmod   # conda: NOTFOUND
  module load conda/2026-09-17 >/dev/null       # conda: conda   ✅
  ```

  A redirect is fine; a pipe is not. This cost a wrong bug report: the
  module looked broken (`conda: command not found`, `import torch`
  failing), the Lua `execute{cmd="source …/conda.sh"}` looked like it
  was not running, and the real cause was the `| grep` in the *test*.
  `module load conda && conda activate base` works exactly as
  documented.
- **Do not redirect the call you are debugging.** `cmd >/dev/null 2>&1`
  on a failing step throws away the only evidence of *why* it failed. A
  job that died with `exit 1` and no message cost two full rounds; the
  same job with output kept named its cause on the first try
  (`NGPUS: unbound variable`). Silence the noisy neighbours, never the
  suspect.
- **Non-editable installs.** The torchtitan venvs install `ezpz`
  non-editable, so `python3 -c "import ezpz"` imports the *installed*
  copy, not your working tree. Pytest is fine (`tests/conftest.py`
  prepends `src/`), which makes this confusing: unit tests pass while an
  inline probe raises `AttributeError` on a symbol you just added. Set
  `PYTHONPATH=$PWD/src`, and print `ezpz.__file__` to prove it.
- **`uv pip install torch` silently installs nothing.** `pyproject.toml`
  pins torch/torchvision/torchaudio/mpi4py to `sys_platform == 'never'`
  under `[tool.uv] override-dependencies`, and **uv applies that
  override to `uv pip install` too** — so it reports `Audited 1 package`
  and the venv still has no torch. Bootstrap pip and use bare pip, which
  ignores uv config (same trick as `.github/workflows/pytest.yml`):

  ```bash
  uv pip install --python "$V/bin/python" pip
  "$V/bin/python" -m pip install torch==2.13.0 \
      --index-url https://download.pytorch.org/whl/cu129
  ```

- **Under PALS, nothing derived from the interpreter's own location
  survives.** PBS/PALS copies the python binary into a per-job temp dir
  before launching ranks, which breaks every relative lookup. Three
  separate failures in one job, each looking unrelated:

  | what breaks | symptom | fix |
  |---|---|---|
  | `libpython` via `$ORIGIN/../lib` | `error while loading shared libraries: .../files/0/../lib/libpython3.12.so.1.0` | use a python with a real `RUNPATH` |
  | `site-packages` via `sys.prefix` → `pyvenv.cfg` | `ModuleNotFoundError: No module named 'torch'` *while the launcher clearly invoked the venv python* | put site-packages on `PYTHONPATH` |

  Note the first symptom quotes a **relative** path — that is an
  `$ORIGIN` lookup, and `LD_LIBRARY_PATH` cannot fix it. Reading it as a
  generic "library not found" cost an allocation.

  **Prefer Cray's python** (`/opt/cray/pe/python/3.12.12`) as the venv
  base on Polaris: it has `RUNPATH /opt/cray/pe/python/3.12.12/lib` and
  ships a working mpi4py, so it avoids both. A `uv`-managed CPython has
  **no** RUNPATH. Then belt-and-braces:

  ```bash
  _SP="$(echo "${V}"/lib/python3.*/site-packages)"
  export PYTHONPATH="${D}/src:${_SP}:${PYTHONPATH:-}"
  ```

- **On Polaris compute nodes, `import ezpz` hard-requires mpi4py.**
  `src/ezpz/__init__.py:18` does `if socket.getfqdn().startswith("x3")`
  → `from mpi4py import MPI`. Polaris compute nodes are `x3…`, login
  nodes are not — so ezpz imports fine on the login node and dies on the
  compute node with whatever is wrong with mpi4py. Do not conclude from
  a clean login-node import that the job will run. (Tracked in TODO.md
  §2 as a hardcoded hostname check.)

- **mpi4py on Polaris must be built against the MPI that exists.** A
  stock build can link `libmpi_gnu_123.so.12`, a soname absent from the
  current Cray PE — only `libmpi_gnu.so.12` is present. Symptom:
  `ImportError: libmpi_gnu_123.so.12: cannot open shared object file`.
  Forcing the wrong lib via `LD_LIBRARY_PATH` gives
  `*** stack smashing detected ***`, so rebuild rather than shim:

  ```bash
  module load craype cray-mpich PrgEnv-gnu
  export LDFLAGS="-L${MPICH_DIR}/lib -L/opt/cray/pe/lib64 -lmpi_gnu"
  export CFLAGS="-I${MPICH_DIR}/include"
  MPICC=cc python -m pip install --no-binary mpi4py --no-build-isolation mpi4py
  ```

  Check `ldd .../mpi4py/MPI*.so | grep mpi` shows no `not found`.

- **Downloads on ALCF need the proxy.** Nothing reaches the internet
  from a login node without:

  ```bash
  export http_proxy=http://proxy.alcf.anl.gov:3128
  export https_proxy=http://proxy.alcf.anl.gov:3128
  export no_proxy=localhost,127.0.0.1,*.alcf.anl.gov,*.anl.gov
  ```

- **torch 2.13 renamed FSDP2's collectives.**
  `all_gather_into_tensor` → `all_gather_single`,
  `reduce_scatter_tensor` → `reduce_scatter_single`. Any test that
  monkeypatches the old names records **zero** collectives on 2.13 — and
  `0 == 0` is symmetric, so a "collectives are balanced" assertion
  passes *vacuously*. Patch whichever pair exists, assert a hook landed,
  and pin absolute counts alongside any equality.
- **One SSH poller per cluster.** Parallel polling loops exhaust the
  login node's auth-attempt limit and lock you out
  (`Too many authentication failures`). An ssh-based watcher exiting
  255 means *connection*, not job failure — re-check `qstat`/`squeue`
  before reporting anything.
- **zsh eats `$h:e…` in an scp/rsync target.** In zsh, `rsync src $h:ezpz/`
  applies `:e` (extension) as a history modifier to `$h`, so the target
  becomes a *local* path and rsync quietly copies onto your own disk.
  Brace it: `rsync src "${h}:ezpz/"`.
- **`ls glob | wc -l` kills a strict job script.** With no match, `ls`
  exits 2; under `set -eo pipefail` (which `ezpz submit` emits by
  default) that aborts the job. Count with
  `find DIR -maxdepth 1 -name 'pat' | wc -l` (or
  `(compgen -G 'glob' || true) | wc -l`). Bare `compgen -G 'glob' | wc -l`
  is **not** a fix: `compgen` also exits 1 on no match and still aborts.
- **`debug` queues take one queued job per user** on Aurora and Polaris.
  A campaign that submits N jobs at once gets N-1 rejected; use a feeder
  that submits the next job as a slot frees.


## Remote control — submit/status/cancel from anywhere

Read `docs/guides/remote-submission.md` + the CLI pages under `docs/cli/` for the full contract. Summary for agents (status/fetch/logs: see "Status / fetch / logs" above; no-double-launch: see "Quick dispatch"):

- **Positional sugar:** `ezpz submit aurora ...` ≡ `ezpz submit --remote aurora ...`. `ezpz status aurora --limit 5` lists your jobs on Aurora. `cancel`/`extend` take the job ID **first**, host second: `ezpz cancel $JID aurora`, `ezpz extend $JID aurora --time 02:00:00` (`ezpz extend aurora $JID` fails); `--remote <host>` works for all of them.
- **Auto is IRI-first** on Aurora/Polaris/Crux, SSH elsewhere, for generated commands only; an existing job script always goes over SSH. Run `uvx alcf-tokens login iri` on the machine invoking ezpz, or supply `ALCF_IRI_TOKEN` there. Scheduler rejections must not trigger a retry. Verify ambiguous mutation failures before resubmitting.
- **IRI before v0.35.2 ran nothing.** The IRI API collapses newlines, so a default `ezpz submit --remote aurora|polaris …` (auto → IRI) became a single comment line that **exited 0 having run nothing** (Polaris job 7904590). v0.35.2+ base64-wraps the script. On older ezpz, upgrade or pass `--backend ssh`.
- **Where IRI output lands.** With `--workdir`: `WORKDIR/ezpz-iri.{out,err}`. Without it, up to v0.38.0 it went to `/tmp/ezpz-iri.{out,err}` on the IRI API host, which no user can read, so `ezpz fetch` finds nothing — pass `--workdir` (or `--backend ssh`). PR #311 (open as of this writing) changes the default to `/home/<user>/ezpz-iri-<stamp>.{out,err}` and prints the path at submit.
- **Choose the environment first:** `--env PATH` selects an existing venv/conda/Python prefix (or a Python executable under `PREFIX/bin/`). `--env-setup-script PATH` sources a target-side shell script **before** selecting `--env`; `--ml MOD` emits `module load` lines before `--env`. Use script+env or ml+env for module-dependent environments. None of them uploads files. Scripts/environment paths must be visible to compute nodes; prefer absolute shared paths. Flag details and shorthands: "Submit — flags worth knowing".
- **Explicit means explicit:** any environment option replaces the managed environment bootstrap, without injecting a curl download or package install — except that `--ml` without `--env`/`--env-setup-script` still runs an inherited `EZPZ_SETUP_ENV` (`remote_env.py` `build_env_setup`); `unset EZPZ_SETUP_ENV` before a module-only submit. Env-only does not load site modules (add `--ml`); script-only owns all setup. Install ezpz in the selected environment before using the launch wrapper (a tarball/prefix `--env` missing `bin/ezpz` exits 1). Existing scheduler scripts reject these flags; put setup inside the script. Old `--env setup.sh` usage still works (auto-routed to `--env-setup-script`); old **inline-shell** `--env "module load …"` does not — move it to `--ml` or a setup script. The Python API's `env_setup` remains raw shell.
- **Remote workdir:** choose it before environment setup, even with overrides. PBS defaults to `$PBS_O_WORKDIR/ezpz-$PBS_JOBID`, Slurm to `$SLURM_SUBMIT_DIR/ezpz-$SLURM_JOB_ID`; both use a job-specific `$HOME` fallback. Bases must be shared FS, never assume node-local `/tmp` is shared. Explicit `--workdir` is used exactly (no suffix) and must already exist. `mkdir`/`cd` failures stop the job even with `--no-strict`. Local submissions retain their cwd.
- **Offline setup:** with no environment option, the remote managed bootstrap still downloads `utils.sh` and may install ezpz. Compute-node internet is not guaranteed; prefer a staged setup script and prebuilt environment. Recognized ALCF targets (Aurora, Sunspot, Polaris, Crux, Sophia, Sirius) get proxy settings before setup; non-ALCF targets do not.
- **Preflight (hand-written scripts):** `.agent/skills/ezpz/preflight/preflight.sh <worktree> [venv] [machine] [job-script]` — see `/ezpz:preflight`. `ezpz submit` already covers most gates; use preflight for experiment harnesses and worktree/venv staging.
- **Useful commands:** `ezpz status --json`, `ezpz cancel $JID --remote <host> --dry-run` (never without `--remote`; see Quick dispatch), `ezpz extend $JID <host> --time`, `ezpz resources`, `ezpz incidents`, `ezpz fetch`, `ezpz logs --example test`, `ezpz completion`.

## Known open issues

**#239** — LoRA + FSDP2 deadlocks in the first backward on Perlmutter
(A100/NCCL, torch 2.13). Boundary is exact: `--lora-rank 17` hangs,
`18` trains. **Workaround: `--lora-rank 18` or higher.** Six hypotheses
refuted so far; see `docs/guides/lora-fsdp-deadlock.md` before
proposing a seventh.

**#252** — FSDP + TP>1 hangs nondeterministically on XPU
(Aurora/Sunspot, oneAPI 2026.1.0). `--tp 1` is clean and emits zero CCL
warnings; tp=2 and tp=4 hang at a different point every run (observed:
0, 3, 17, 77, 120, 135, and once a clean 240/240 on the same machine and
commit). No error, no watchdog, full speed then a dead stop. `py-spy`
shows ranks blocked in **different** collectives — 8 in `all_gather`,
16 in `reduce_scatter` — i.e. a collective mismatch, not a crash.

Six hypotheses are refuted on the issue; read them before proposing a
seventh. Three died to defects in the *measurement*, not the system.
Two framing traps worth inheriting:

- The premise "it works in torchtitan, not ezpz" was never established.
  The torchtitan reference ran **5 steps**; ezpz has completed **240** on
  the same machine. At a ~50% failure rate over 240 steps, a 5-step run
  essentially never catches it.
- Because the failure is probabilistic, **single-run comparisons cannot
  separate two programs**. Measure a rate over repeated alternating
  trials and state the interpretation before looking at the data.

## Sub-skills

- `/ezpz:preflight` (`.agent/skills/ezpz/preflight`) — gates hand-written PBS/Slurm scripts on `ZE_FLAT`, `--login`, `set -u`, shared-FS, stale worktree, and `ezpz.distributed` import. See its `SKILL.md` for the checklist.
