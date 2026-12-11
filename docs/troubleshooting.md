# 🔧 Troubleshooting

Common issues and fixes for `ezpz`. Most problems fall into one of the
categories below. Each table lists the symptom, likely cause, and
recommended fix.

## Common Issues

### NCCL / CCL Errors

| Symptom | Cause | Fix |
|---------|-------|-----|
| `NCCL timeout` | Network config or firewall | Set `NCCL_DEBUG=INFO` for details. `NCCL_SOCKET_IFNAME` controls which network interface NCCL uses — check available interfaces with `ip link show` and try e.g. `NCCL_SOCKET_IFNAME=eth0` |
| `CCL: ... error` | Version mismatch | Ensure `oneccl_bindings_pt` matches PyTorch version |
| `NCCL error: unhandled system error` | Driver/NCCL mismatch | Update GPU drivers; verify `nvidia-smi` works |

### Device Not Found

| Symptom | Cause | Fix |
|---------|-------|-----|
| `No CUDA/XPU device` | Missing drivers or modules | Load GPU modules (`module load cuda`); check `nvidia-smi` / `xpu-smi` |
| Wrong device selected | Env override | Set `TORCH_DEVICE=cuda` (or `xpu`, `cpu`) explicitly |
| `RuntimeError: CUDA out of memory` | GPU memory exhausted | Try in order: (1) reduce batch size, (2) enable gradient accumulation, (3) switch to FSDP via `wrap_model(model, use_fsdp=True)` |

### MPI Failures

| Symptom | Cause | Fix |
|---------|-------|-----|
| `ImportError: mpi4py` | Package not installed | `pip install mpi4py` (needs MPI headers) |
| `mpiexec: command not found` | MPI not on PATH | Load MPI module or install OpenMPI/MPICH |
| Hangs on init | Firewall / network | ezpz auto-detects `MASTER_ADDR`/`MASTER_PORT` from the scheduler. Verify with `echo $MASTER_ADDR` and ensure the address is reachable from all nodes. For non-standard networks, set them manually |

### Scheduler Issues

| Symptom | Cause | Fix |
|---------|-------|-----|
| `UNKNOWN` scheduler | No PBS/SLURM env vars | Run inside a job allocation; or set `PBS_JOBID`/`SLURM_JOB_ID` manually for testing |
| Hostfile not found | Scheduler didn't create it | ezpz auto-creates one; check `HOSTFILE` env var |
| Wrong number of ranks | Misconfigured job | Verify `--ntasks` (SLURM) or node count (PBS) matches expectations |
| `Exit_status=0` despite job failure (`F` + non-zero `ezpz launch`) | Wrapper masked non-zero exit with later `cat`/`echo` | `ezpz submit` now emits `RC=$?` + `exit "$RC"` (with `set +e` guard in strict mode) — hand-written wrappers must do the same: `ezpz launch …; RC=$?; …; exit "$RC"` (#246) |

### Weights & Biases Issues

| Symptom | Cause | Fix |
|---------|-------|-----|
| Hangs on `wandb.init()` | No internet on compute nodes | Set `WANDB_MODE=offline` |
| Auth errors | Missing API key | Run `wandb login` or set `WANDB_API_KEY` |

### Import Errors

| Symptom | Cause | Fix |
|---------|-------|-----|
| `ModuleNotFoundError: ezpz` | Not installed | `pip install ezpz-ai` |
| `ImportError: ... .so` | Binary incompatibility | Rebuild from source; match Python/PyTorch versions |
| `ImportError: libsycl.so.9: undefined symbol: urDeviceWaitExp` (XPU) | System oneAPI libs shadow the venv's bundled ones | Prepend the venv libs — use `ezpz_activate_venv` (see below) |
| `ModuleNotFoundError: torch` or `OSError: libmkl_intel_lp64.so.N` **inside a batch job** | `module load` was a silent no-op: schedulers run job scripts non-login | Run the job script under a login shell (see below) |

#### `module load` does nothing in a PBS / Slurm job script

Schedulers run job scripts under a **non-login** shell, so your login
profile never executes. Two distinct failures follow, both quiet:

1. **`module` is not defined at all.** `module load frameworks` is not a
   missing binary — it is a missing shell *function*, so the line does
   nothing and the script continues.
2. **`module` is defined but `MODULEPATH` is empty.** Every load then
   reports `The following module(s) are unknown`.

Either way setup falls through to the system Python, and the job dies
later somewhere unrelated:

```
OSError: libmkl_intel_lp64.so.3: cannot open shared object file
```

naming neither lmod nor the module that failed to load.

!!! warning "Sourcing lmod's init is not sufficient"

    ```bash
    . /usr/share/lmod/lmod/init/bash   # defines the `module` FUNCTION
    module load frameworks/2026.1.0    # still fails: MODULEPATH is undefined
    ```

    The init script supplies the function; the site `MODULEPATH` comes
    from the login profile. A script can therefore pass a
    `command -v module` check and still have every `module load` be a
    no-op.

Use a login shell. Either the shebang:

```bash
#!/bin/bash -l
```

or, when the shebang is not under your control, re-exec once at the top
of the script:

```bash
if [ -z "${_RELOGIN:-}" ]; then
    export _RELOGIN=1
    exec /bin/bash -l "$0" "$@"
fi
```

`ezpz_setup_env` detects both states and reports them by name rather
than letting the failure surface later as a missing module. Note also
that `module load frameworks` with **no version** loads nothing and
exits 0 — always pin the version.

#### `libsycl.so` undefined symbol on XPU

When a `torch+xpu` wheel is installed in a venv, it ships its own
`libsycl` / `libur_loader` / `libur_adapter_level_zero` under
`${VIRTUAL_ENV}/lib`. If you load a system oneAPI module (e.g. via
`ezpz_load_modules`) **after** activating the venv, the module's older copy
lands first on `LD_LIBRARY_PATH` and shadows the wheel's, so `import torch`
dies with:

```
ImportError: .../torch/lib/../../../../libsycl.so.9: undefined symbol: urDeviceWaitExp, version LIBUR_LOADER_0.12
```

A related, nastier variant: `import torch` succeeds but the process dies with
`Segmentation fault` inside `urDeviceGet` the first time torch queries the
GPU. That happens when the UR loader is resolved from the venv but the
`ur_adapter_level_zero` it dlopens is picked up from the stale system
directory — the adapter and loader versions no longer match.

`LD_LIBRARY_PATH` wins over a library's own `RUNPATH`, so the fix is to put
the wheel's runtime on it — but not the whole `lib/`, which also shadows the
system MPI / libfabric and breaks PMIx on multi-node runs. Use
`ezpz_setup` / `ezpz_activate_venv` (see the next section), which manage a
narrow symlink farm for exactly the libraries that need to win. For the
pip-wheel/oneAPI mismatch inside a plain venv, `ezpz fix ld-library-path`
preloads the venv's `libumf`/`libur_loader`/`libur_adapter_level_zero`/
`libsycl` with `RTLD_GLOBAL` at first `import torch`, which covers both
failure modes above.

#### Accelerator library paths (XPU + Cray CUDA) — `ezpz_fix_accelerator_libpaths`

`ezpz_setup` and `ezpz_activate_venv` both call `ezpz_fix_accelerator_libpaths`
automatically (issue #308). It creates a small symlink directory under
`${XDG_CACHE_HOME:-$HOME/.cache}/ezpz/libpath/<name>-<hash>/` and prepends it
to `LD_LIBRARY_PATH` (set `EZPZ_LIBPATH_CACHE` to override the root). The XPU
cache is keyed on a fingerprint of the accelerator libraries actually present,
so recreating or upgrading the venv re-links automatically. The no-argument
`ezpz_setup` flow runs it too, after `ezpz_setup_env`.

- **XPU (Aurora, Sunspot):** symlinks only the Unified Runtime / SYCL / UMF /
  TCM libraries (`libur_*`, `libsycl.so*`, `libumf*`, `libtcm*`) found in
  `${VIRTUAL_ENV}/lib` or in `…/site-packages/torch/lib`, plus `libumf`/`libtcm`
  etc. from `oneapi/lib` if present. Prepending the venv's **lib root** would
  also put its MPI and libfabric ahead of the system ones and break PMIx, so
  the helper does *not* do that — only the runtime libraries that must beat
  the oneAPI module are linked. Fixes the `urGraphGetIdExp` /
  `urDeviceWaitExp` missing-symbol errors when a system oneAPI is loaded
  ahead of the venv.
- **Cray CUDA (Polaris, Sirius):** mpi4py dlopens `libmpi.so.12`, which Cray
  MPICH ships only as an ABI symlink (`lib-abi-mpich/libmpi.so.12` ->
  `../lib/libmpi_nvidia.so.12`). The helper creates
  `<cache>/libmpi.so.12 -> <that abi lib>` and prepends the cache dir.
  `${CRAY_MPICH_DIR}/lib` is never prepended wholesale. Also exports
  `PALS_TRANSFER=0` (matches the `--no-transfer` flag `ezpz` passes to PALS
  `mpiexec`, #320; exported for direct `mpiexec` callers).
- Set `EZPZ_SKIP_LIBPATH_SETUP=1` to disable the whole block (debugging).

`MPICH_GPU_SUPPORT_ENABLED` previously defaulted to `1` in
`ezpz_load_modules_polaris`. That is only correct for Cray-GTL-linked MPI;
pip's mpi4py is not, and aborts with
`GPU_SUPPORT_ENABLED is requested, but GTL library is not linked`. The
default on the Cray CUDA path is now `0`; set `EZPZ_MPICH_GPU_SUPPORT_ENABLED=1`
to restore the old behavior (an explicitly-set `MPICH_GPU_SUPPORT_ENABLED`
is always honored). The same default is applied by `ezpz_load_modules_polaris`
(it is the only loader for the Cray CUDA path), so a fresh shell gets `0`
without any extra steps.

### Distributed Training Hangs / Deadlocks

Training freezes with no error output are usually caused by a
communication problem between ranks.

| Symptom | Cause | Fix |
|---------|-------|-----|
| All ranks freeze during init | Master address unreachable | Verify hostfile, check `MASTER_ADDR` is reachable from all nodes |
| Hangs during `backward()` or `all_reduce()` | One rank crashed silently | Set `NCCL_DEBUG=INFO` to see communication logs; check all ranks are alive |
| Freezes after several steps | Network timeout | Increase timeout: `TORCH_DDP_TIMEOUT=7200` |
| Hangs with no watchdog dump at all | Timeout (default 3600s) outlives the allocation | **Lower** it: `TORCH_DDP_TIMEOUT=300 TORCH_NCCL_DESYNC_DEBUG=1` |
| Hangs in `backward()` with LoRA + FSDP2 (Perlmutter) | Not FSDP2 — a ~4 MiB reduce-scatter stalls on the `aws-ofi-nccl` / Slingshot (`cxi`) transport | `--lora-rank 18` (full speed, preferred) or `NCCL_NET=Socket` (any rank, ~7x slower); see [LoRA + FSDP2 deadlock](guides/lora-fsdp-deadlock.md) (#239) |
| Only hangs at scale (>1 node) | Mismatched world_size or hostfile | Verify `PBS_NODEFILE` / `SLURM_NODELIST` matches expected node count |
| Intermittent hangs | Firewall or NIC misconfiguration | Set `NCCL_SOCKET_IFNAME` to the correct interface (check with `ip link show`) |
| **FSDP2 hangs on FIRST `all_gather_into_tensor`** on Aurora/Sunspot (XPU) | Process group bound to wrong device — fixed in `ezpz>=0.18.4` | See [XPU FSDP2 First-Step Hang](#xpu-fsdp2-first-step-hang) below |

### XPU FSDP2 First-Step Hang

!!! info "Fixed in v0.18.4"

    The two-part fix landed in
    [v0.18.4](https://github.com/saforem2/ezpz/releases/tag/v0.18.4)
    (PR [#149](https://github.com/saforem2/ezpz/pull/149)): `setup_torch`
    now calls `set_device(local_rank)` before `_setup_ddp`, and
    `_setup_ddp` binds `device_id=` for XPU just like CUDA. Upgrade is
    the recommended action.

**Symptom:** A `fully_shard`-wrapped model deadlocks on the very first
`all_gather_into_tensor` call inside `pre_forward`. A `py-spy` dump shows
rank 0 stuck in `sched_yield → ur::level_zero::urEventWait` and every
other local rank in `pthread_cond_wait`.

**Root cause (pre-0.18.4):** `setup_torch` called `init_process_group`
*before* `torch.xpu.set_device(local_rank)`. On XPU the "current device"
at PG-construction time was `xpu:0` on every rank; later `set_device`
switched the current device but the PG stayed bound to `xpu:0`.
`xccl/foreach_all_gather` then routed some ranks' collectives to `xpu:0`
and others to `xpu:LOCAL_RANK` — they never met up.

**Fix:** Upgrade to `ezpz>=0.18.4`. `setup_torch` now calls
`set_device(local_rank)` *before* `_setup_ddp` and binds `device_id=` on
XPU process groups (mirroring CUDA). If you must stay on an older
version, work around it by calling `torch.xpu.set_device(local_rank)`
manually before `setup_torch` — but the proper fix is the upgrade.

**Verifying:** an `ezpz>=0.18.4` run will print
`init_process_group: ... device_id=xpu:N` from `setup_torch`. If you
see `device_id` *absent* from that log line on XPU, you're on the old
behavior.

### Custom DeviceMesh on XPU

!!! info "Helper added in v0.18.4"

    `ezpz.init_device_mesh_safe()` is the drop-in replacement, added in
    [v0.18.4](https://github.com/saforem2/ezpz/releases/tag/v0.18.4)
    (PR [#149](https://github.com/saforem2/ezpz/pull/149)). On versions
    older than this, build the mesh dimensions yourself via
    `torch.distributed.new_group(ranks=...)`.

**Symptom:** Calling `torch.distributed.init_device_mesh(...)` directly
on Aurora/Sunspot raises:

```
RuntimeError: No backend for the parent process group or its backend
              does not support splitting
```

**Root cause:** When `setup_torch` binds the default PG to a device (via
`init_process_group(device_id=...)`, required for FSDP2 — see above),
torch's `DeviceMesh._init_one_process_group` prefers the `split_group`
code path. The current xccl backend reports `supports_splitting=False`
and raises.

**Fix:** Use `ezpz.init_device_mesh_safe(...)` instead — same signature
as torch's, but it round-trips `bound_device_id` around the call so
torch falls back to the `new_group(ranks, ...)` path (which xccl
supports). No-op on CUDA. See the [distributed reference](python/Code-Reference/distributed.md#multi-dimensional-devicemesh-xpu-safe)
for details.

```python
# Before (raises on XPU):
from torch.distributed.device_mesh import init_device_mesh
mesh = init_device_mesh("xpu", (dp, tp), mesh_dim_names=("dp", "tp"))

# After:
import ezpz
mesh = ezpz.init_device_mesh_safe(
    "xpu", (dp, tp), mesh_dim_names=("dp", "tp")
)
```

`ezpz.wrap_model`'s auto-created 1D mesh and `ezpz.examples.fsdp_tp`
already route through `init_device_mesh_safe`, so users on those paths
get the workaround for free.

### Hugging Face Datasets — `ArrowInvalid` / `FileNotFoundError` in multi-rank loading

!!! info "Auto-handled in `get_hf_text_dataset` since v0.18.4"

    The rank-0-first barrier landed in
    [v0.18.4](https://github.com/saforem2/ezpz/releases/tag/v0.18.4)
    (PR [#149](https://github.com/saforem2/ezpz/pull/149)). If you're on
    `ezpz.data.hf.get_hf_text_dataset` you get the fix for free; if
    you're writing your own data loader, use the pattern below.

**Symptom:** Multi-rank job using `datasets.load_dataset` or
`Dataset.map` on a shared filesystem (`/home`, `/lus`) crashes with one
or both of:

```
FileNotFoundError: [Errno 2] No such file or directory:
  '/home/.../datasets/.../cache-<hash>.arrow'
   ── arrow_dataset.py: os.chmod(cache_file_name, ...)

pyarrow.lib.ArrowInvalid: Tried reading schema message, was null or length 0
   ── opened a partially-written Arrow stream
```

You may also see N parallel "Tokenizing HF dataset" progress bars, one
per rank.

**Root cause:** Every rank computes the same fingerprint and races to
write the same Arrow cache file. One rank's `os.chmod` lands after
another rank renames the file (`FileNotFoundError`); another rank opens
a stream the writer hasn't finished (`ArrowInvalid`).

**Fix:** Have rank 0 populate the cache first, then release the others
to read it. `ezpz.get_hf_text_dataset` does this automatically as of
`ezpz>=0.18.4` (`_main_process_first()` barrier around both
`load_dataset` and `Dataset.map`).

For a **custom** data loader, use the same pattern with
`torch.distributed.barrier()`:

```python
import torch.distributed as dist

if dist.is_initialized() and dist.get_rank() != 0:
    dist.barrier()  # non-rank-0 waits

dataset = datasets.load_dataset(name, split=split)
tokenized = dataset.map(tokenize_fn, batched=True)

if dist.is_initialized() and dist.get_rank() == 0:
    dist.barrier()  # rank 0 releases everyone
```

!!! note "Shared vs node-local cache"
    The pattern above gates on **global** rank 0, which is correct for
    a shared cache dir (the default on ALCF — `/home`, `/lus`).  If
    you set a **node-local** `HF_DATASETS_CACHE` (e.g. `$TMPDIR`),
    every node needs its own rank-0 to populate its local cache —
    switch the gate to `ezpz.get_local_rank() == 0`.

**Debugging steps:**

```bash
# 1. Enable NCCL debug logging
NCCL_DEBUG=INFO ezpz launch -- python3 train.py 2>&1 | tee nccl_debug.log

# 2. Log from all ranks to find which one is stuck
LOG_FROM_ALL_RANKS=1 ezpz launch --line-buffer -- python3 train.py

# 3. Increase the timeout to rule out slow initialization
TORCH_DDP_TIMEOUT=7200 ezpz launch -- python3 train.py

# 4. ...but LOWER it to diagnose a hang you already believe is real
TORCH_DDP_TIMEOUT=300 TORCH_NCCL_DESYNC_DEBUG=1 \
    TORCH_NCCL_TRACE_BUFFER_SIZE=2000 \
    ezpz launch -- python3 train.py
```

!!! tip "Lower the timeout when you are hunting a hang"

    `TORCH_DDP_TIMEOUT` defaults to **3600s**. In a 29-minute debug
    allocation the watchdog can therefore **never fire** — the job hits
    the wall clock first, and you get a silent kill with no collective
    trace instead of a dump naming the stuck operation and its
    mismatched sequence numbers.

    That silence is not evidence of anything. Raise the timeout when you
    suspect a *slow* launch; lower it when you suspect a *stuck* one.
    `TORCH_NCCL_DESYNC_DEBUG=1` then reports which ranks disagree.

    Worked example: [LoRA + FSDP2 deadlock](guides/lora-fsdp-deadlock.md).

### FSDP-Specific Errors

| Symptom | Cause | Fix |
|---------|-------|-----|
| OOM during forward pass | All-gather materializes full parameters | Use `reshard_after_forward=True` (ZeRO-3) or reduce batch size |
| OOM in `loss.backward()` at a batch size that "should" fit (large-vocab / long-seq) | Activations saved at full size (`activation_memory_budget=1.0`) + a multi-GB cross-entropy logits/grad transient | In `ezpz.examples.fsdp_tp`: add `--compile --act-mem-budget 0.5` (inductor recomputes activations) and `--loss-impl compiled` (fuses the CE). See [Matching torchtitan](examples/fsdp-tp.md#matching-torchtitan) |
| `FSDP not supported on mps` | Apple MPS doesn't support FSDP | Expected — ezpz auto-falls back to DDP; or use `use_fsdp=False` |
| Checkpoint saved with FSDP won't load in DDP | State dict format mismatch | Save a portable checkpoint (see below) |
| `RuntimeError: ... DeviceMesh` | PyTorch version mismatch | FSDP2 requires PyTorch 2.4+; check `python -c "import torch; print(torch.__version__)"` |

??? example "Saving portable FSDP checkpoints"

    !!! note "FSDP1 API"

        The example below uses the **FSDP1** API (`torch.distributed.fsdp`).
        If you are using **FSDP2** (PyTorch 2.4+, `torch.distributed.fsdp2`),
        use `torch.distributed.checkpoint` instead — see the
        [PyTorch docs](https://pytorch.org/docs/stable/distributed.checkpoint.html).

    FSDP checkpoints are sharded by default and can't be loaded outside FSDP.
    To save a checkpoint that works with both FSDP and DDP:

    ```python
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from torch.distributed.fsdp import StateDictType

    with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT):
        state = model.state_dict()
        if ezpz.get_rank() == 0:
            torch.save(state, "checkpoint.pt")
    ```

## Diagnostic Tools

Run `ezpz doctor` to automatically check your environment for common
problems:

```bash
ezpz doctor
```

This will verify GPU availability, MPI configuration, environment
variables, and installed package versions.

!!! tip "ALCF-Specific Issues"
    For issues specific to ALCF systems (Polaris, Aurora, Sunspot), see the [FAQ](./notes/faq.md).

## Debugging Workflow

When something goes wrong, work through these steps in order:

!!! tip "Step-by-step"

    1. **Run `ezpz doctor`** — checks GPU availability, MPI configuration,
       environment variables, and installed package versions. Fix anything it
       flags before continuing.

    2. **Set `NCCL_DEBUG=INFO`** and reproduce the issue. This shows connection
       setup, transport selection, and basic error context:

        ```bash
        NCCL_DEBUG=INFO ezpz launch python3 -m your_app.train
        ```

    3. **Escalate to `NCCL_DEBUG=TRACE`** if INFO didn't reveal the problem.
       TRACE logs every collective call with timing — produces a lot of output,
       so redirect to a file:

        ```bash
        NCCL_DEBUG=TRACE ezpz launch python3 -m your_app.train 2>&1 | tee nccl_debug.log
        ```

    4. **Set `EZPZ_LOG_LEVEL=DEBUG`** for ezpz-internal decisions (device
       selection, backend choice, hostfile resolution):

        ```bash
        EZPZ_LOG_LEVEL=DEBUG ezpz launch python3 -m your_app.train
        ```

    5. **Enable all-rank logging** to see output from every process, not just
       rank 0:

        ```bash
        LOG_FROM_ALL_RANKS=1 ezpz launch --line-buffer python3 -m your_app.train
        ```
