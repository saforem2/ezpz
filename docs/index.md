---
# icon: lucide/citrus
hide:
  - navigation
  #  - toc
---

# 🍋 ezpz

> _Write once, run anywhere_.

`ezpz` makes distributed PyTorch code portable across any supported hardware
{NVIDIA, AMD, Intel, MPS, CPU} with **zero code changes**.
Built for researchers and engineers running distributed PyTorch on HPC
systems (ALCF, NERSC, OLCF) or local workstations.

This lets us write Python applications that can be run _anywhere_, _at any
scale_; with native job scheduler (PBS, Slurm)[^lcfs] integration and graceful
fallbacks for running locally[^dev] on Mac, Linux machines.

[^lcfs]: With first class support for all of the major HPC Supercomputing
    centers (e.g. ALCF, OLCF, NERSC)

[^dev]: This is particularly useful if you'd like to run development /
    debugging experiments locally

## 🤔 Why `ezpz`?

Distributed PyTorch requires boilerplate that varies by hardware, backend, and
job scheduler. `ezpz` replaces all of it.

=== "With ezpz"

    ``` python title="train.py" linenums='0'
    import ezpz
    import torch

    rank = ezpz.setup_torch()           # auto-detects device + backend
    device = ezpz.get_torch_device()
    model = torch.nn.Linear(128, 10).to(device)
    model = ezpz.wrap_model(model)       # FSDP (default)
    ```

    ```bash linenums='0' title='launch.sh'
    # Same command everywhere -- Mac laptop, NVIDIA cluster, Intel Aurora:
    ezpz launch python3 train.py
    ```

=== "Without ezpz"

    ```python title="train.py"
    import os, torch, torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP

    backend = "gloo"
    device_type = "cpu"
    if torch.cuda.is_available():
        backend = "nccl"
        device_type = "cuda"
    elif torch.xpu.is_available():
        backend = "xccl"
        device_type = "xpu"

    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    dist.init_process_group(backend, rank=rank, world_size=world_size)

    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    elif torch.xpu.is_available():
        torch.xpu.set_device(local_rank)
        device = torch.device(f"xpu:{local_rank}")
    else:
        device = torch.device("cpu")

    model = torch.nn.Linear(128, 10).to(device)
    model = DDP(
        model,
        device_ids=[local_rank] if backend in ["nccl", "xccl"] else None
    )
    ```

    ```bash linenums='0'
    # Different launch per {scheduler, cluster}:
    mpiexec -np 8 --ppn 4 python3 train.py      # Polaris    @ ALCF  [NVIDIA / PBS]
    mpiexec -np 24 --ppn 12 python3 train.py    # Aurora     @ ALCF  [INTEL / PBS]
    srun -N 2 -n 8 python3 train.py             # Frontier   @ ORNL  [AMD / SLURM]
    srun -N 2 -n 8 python3 train.py             # Perlmutter @ NERSC [NVIDIA / SLURM]
    torchrun --nproc_per_node=4 train.py        # Generic    @ ???   [NVIDIA / ???]
    ```

## 🏃‍♂️ Try it out!

No cluster required — this runs on a laptop[^uv]:

```bash linenums='0'
uv pip install ezpz-ai
```

[^uv]: if you _still_ haven't installed uv:

    ```bash linenums="0"
    curl -LsSf https://astral.sh/uv/install.sh | sh
    ```

```python title="hello.py" linenums='0'
import ezpz

rank = ezpz.setup_torch()
device = ezpz.get_torch_device()
world_size = ezpz.get_world_size()

if rank == 0:
    print(f"Using [{world_size} / {world_size}] available \"{device}\" devices !!")
    print(f"Hello from rank {rank} on {device}!")

ezpz.cleanup()
```

=== "Laptop (`python3`)"

    ```bash linenums='0'
    $ python3 hello.py
    Using [1 / 1] available "mps" devices !!
    Hello from rank 0 on mps!
    ```

=== "Laptop (`ezpz launch`)"

    ```bash linenums='0'
    $ ezpz launch python3 hello.py
    Using [2 / 2] available "mps" devices !!
    Hello from rank 0 on mps!
    ```

=== "Polaris (ALCF)"

    ```bash linenums='0'
    $ ezpz launch python3 hello.py   # 2 nodes × 4 GPUs
    Using [8 / 8] available "cuda" devices !!
    Hello from rank 0 on cuda!
    ```

=== "Aurora (ALCF)"

    ```bash linenums='0'
    $ ezpz launch python3 hello.py   # 2 nodes × 12 GPUs
    Using [24 / 24] available "xpu" devices !!
    Hello from rank 0 on xpu!
    ```

=== "Perlmutter (NERSC)"

    ```bash linenums='0'
    $ ezpz launch python3 hello.py   # 2 nodes × 4 GPUs
    Using [8 / 8] available "cuda" devices !!
    Hello from rank 0 on cuda!
    ```

Ready to get started? See the [Quick Start](./quickstart.md).

## 👀 Overview

`ezpz` is, at its core, a Python library that provides a variety of utilities
for both _writing_ and _launching_ distributed PyTorch applications.

These can be broken down (~roughly) into:

1. 🐍 [**Python library**](./python/Code-Reference/index.md): `import ezpz`
   Python API for writing hardware-agnostic, distributed PyTorch code.

1. 🧰 [**CLI**](./cli/index.md): `ezpz <command>`
   Utilities for launching, submitting, and managing distributed PyTorch jobs:

| `ezpz <cmd>` | what it does |
|:---|:---|
| [`ezpz launch`](./cli/launch/index.md) | launch a command across the detected scheduler (PBS/Slurm/mpirun) |
| [`ezpz test`](./cli/test.md) | distributed smoke test (allgather/allreduce sanity) |
| [`ezpz submit`](./cli/submit.md) | generate and submit a PBS/SLURM job script |
| [`ezpz status`](./cli/status.md) | job status, local or over SSH/IRI (fan-out, filters, JSON) |
| [`ezpz watch`](./cli/watch.md) | poll a queue and notify on Q→R / R→F transitions |
| [`ezpz cancel`](./cli/cancel.md) | cancel a queued or running job |
| [`ezpz extend`](./cli/extend.md) | extend walltime / retarget queue or account (`update-job` alias) |
| [`ezpz auth`](./cli/auth.md) | check or establish SSH/IRI authentication to remote machines |
| [`ezpz fetch`](./cli/fetch.md) | read a job's stdout/stderr without an interactive session |
| [`ezpz logs`](./cli/logs.md) | per-example benchmark logs for a run |
| [`ezpz bench-fleet`](./cli/bench-fleet.md) | run the benchmark suite across ALCF machines and collect results |
| [`ezpz benchmark`](./cli/benchmark.md) | run the example benchmarks locally and report |
| [`ezpz resources`](./cli/resources.md) | list IRI compute resources (Aurora, Polaris, Crux, …) |
| [`ezpz incidents`](./cli/incidents.md) | list IRI incidents — maintenance windows, outages |
| [`ezpz yeet`](./cli/yeet.md) | distribute files/envs to worker nodes via parallel rsync |
| [`ezpz tar-env`](./cli/tar-env.md) | pack the current environment into a tarball |
| [`ezpz doctor`](./cli/doctor.md) | diagnose the local environment for launch readiness |
| [`ezpz fix`](./cli/fix.md) | apply the fixes `doctor` suggests (oneAPI, Intel MPI, …) |
| [`ezpz kill`](./cli/kill.md) | kill ezpz-launched processes (local node or `--all-nodes`) |
| [`ezpz update`](./cli/update.md) | upgrade ezpz in the active environment |
| [`ezpz completion`](./cli/completion.md) | emit shell completion for bash/zsh/fish |
| [`ezpz export-amsc`](./cli/export-amsc.md) | export a finished run as one AmSC benchmark CSV row |

## ✨ Features

- **Automatic distributed initialization** — [`setup_torch()`](./python/Code-Reference/distributed.md#ezpz.distributed.setup_torch) detects device + backend
- **Universal launcher** — [`ezpz launch`](./cli/launch/index.md) auto-detects PBS, Slurm, or falls back to `mpirun`
- **Batch job submission** — [`ezpz submit`](./cli/submit.md) generates and submits PBS/Slurm job scripts
- **Model wrapping** — [`wrap_model()`](./python/Code-Reference/distributed.md#ezpz.distributed.wrap_model) for DDP, FSDP, or FSDP+TP with one call
- **Multi-backend experiment tracking** — [`History`](./history.md) with distributed statistics and automatic dispatch to W&B, MLflow, and CSV
- **MFU tracking** — [`compute_mfu()`](./recipes.md#mfu-tracking) measures hardware utilization across NVIDIA, AMD, and Intel accelerators
- **Environment diagnostics** — [`ezpz doctor`](./cli/doctor.md) checks your setup
- **Cross-backend timing** — [`synchronize()`](./python/Code-Reference/distributed.md#ezpz.distributed.synchronize) works on CUDA, XPU, MPS, and CPU

## 🔗 Next Steps

**Start here →** [Quick Start](./quickstart.md): install, write a
script, launch it. (~5 minutes.)

??? note "Other entry points"

    Once you've worked through the Quick Start, pick whichever of
    these matches what you're trying to do:

    - **[Distributed Training Guide](./guides/distributed-training.md)** —
      progressive tutorial from hello world to production
    - **[Recipes](./recipes.md)** — copy-pasteable patterns for common tasks
    - **[End-to-End Walkthrough](./reference.md)** — full runnable example
      with real terminal output
    - **[Experiment Tracking](./history.md)** — `History` guide:
      distributed stats, multi-backend logging, plots
    - **[Examples](./examples/index.md)** — end-to-end training scripts
      (FSDP, ViT, Diffusion, etc.)
    - **[Comparison vs. alternatives](./compare.md)** — vs. raw torchrun,
      Accelerate, DeepSpeed
    - **[FAQ](./notes/faq.md)** — common questions and troubleshooting
    - **[Architecture](./architecture.md)** — how `ezpz` works under the hood
