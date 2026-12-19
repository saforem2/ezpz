# 🍋 ezpz

> Write once, run anywhere.

`ezpz` makes distributed PyTorch launches portable across any supported
hardware {NVIDIA, AMD, Intel, MPS, CPU} with **zero code changes**.

## Features

- **Multi-hardware** — automatic device detection and backend selection
  (CUDA/NCCL, XPU/CCL, MPS, CPU/Gloo)
- **Zero code changes** — same script runs on a laptop, a single GPU, or a
  thousand-node supercomputer
- **HPC integration** — native PBS and SLURM support with automatic hostfile
  discovery and rank assignment
- **Metric tracking** — built-in `History` class for recording, plotting, and
  saving training metrics
- **CLI tools** — `ezpz launch`, `ezpz test`, `ezpz doctor` for launching
  jobs, smoke-testing, and diagnostics

## Quick Install

```bash
uv pip install ezpz-ai
```

## Quick Start

```python
import torch
import ezpz

rank = ezpz.setup_torch()           # auto-detects device + backend
device = ezpz.get_torch_device()
model = torch.nn.Linear(128, 10).to(device)
model = ezpz.wrap_model(model)       # FSDP (default)

# Multi-dim parallelism (TP/PP/CP) on XPU? Use ezpz.init_device_mesh_safe
# instead of torch's init_device_mesh — works around xccl's missing
# split_group on Aurora/Sunspot. See https://ezpz.cool/troubleshooting/.
```

```bash
# Same command everywhere -- Mac laptop, NVIDIA cluster, Intel Aurora:
ezpz launch python3 train.py
```

For a side-by-side diff against the equivalent raw-torch boilerplate, see
the [API Cheat Sheet](https://ezpz.cool/quickstart/#api-cheat-sheet).

## CLI

```bash
ezpz launch python3 train.py    # launch distributed training
ezpz submit -N 2 -q debug -- python3 train.py   # submit batch job to PBS/SLURM
ezpz test                       # smoke-test your setup
ezpz doctor                     # diagnose environment issues
```

Every command:

| `ezpz <cmd>` | what it does |
|:---|:---|
| [`ezpz launch`](https://ezpz.cool/cli/launch/) | launch a command across the detected scheduler (PBS/Slurm/mpirun) |
| [`ezpz test`](https://ezpz.cool/cli/test/) | distributed smoke test (allgather/allreduce sanity) |
| [`ezpz submit`](https://ezpz.cool/cli/submit/) | generate and submit a PBS/SLURM job script |
| [`ezpz status`](https://ezpz.cool/cli/status/) | job status, local or over SSH/IRI (fan-out, filters, JSON) |
| [`ezpz watch`](https://ezpz.cool/cli/watch/) | poll a queue and notify on Q→R / R→F transitions |
| [`ezpz cancel`](https://ezpz.cool/cli/cancel/) | cancel a queued or running job |
| [`ezpz extend`](https://ezpz.cool/cli/extend/) | extend walltime / retarget queue or account (`update-job` alias) |
| [`ezpz auth`](https://ezpz.cool/cli/auth/) | check or establish SSH/IRI authentication to remote machines |
| [`ezpz fetch`](https://ezpz.cool/cli/fetch/) | read a job's stdout/stderr without an interactive session |
| [`ezpz logs`](https://ezpz.cool/cli/logs/) | per-example benchmark logs for a run |
| [`ezpz bench-fleet`](https://ezpz.cool/cli/bench-fleet/) | run the benchmark suite across ALCF machines and collect results |
| [`ezpz benchmark`](https://ezpz.cool/cli/benchmark/) | run the example benchmarks locally and report |
| [`ezpz resources`](https://ezpz.cool/cli/resources/) | list IRI compute resources (Aurora, Polaris, Crux, …) |
| [`ezpz incidents`](https://ezpz.cool/cli/incidents/) | list IRI incidents — maintenance windows, outages |
| [`ezpz yeet`](https://ezpz.cool/cli/yeet/) | distribute files/envs to worker nodes via parallel rsync |
| [`ezpz tar-env`](https://ezpz.cool/cli/tar-env/) | pack the current environment into a tarball |
| [`ezpz doctor`](https://ezpz.cool/cli/doctor/) | diagnose the local environment for launch readiness |
| [`ezpz fix`](https://ezpz.cool/cli/fix/) | apply the fixes `doctor` suggests (oneAPI, Intel MPI, …) |
| [`ezpz kill`](https://ezpz.cool/cli/kill/) | kill ezpz-launched processes (local node or `--all-nodes`) |
| [`ezpz update`](https://ezpz.cool/cli/update/) | upgrade ezpz in the active environment |
| [`ezpz completion`](https://ezpz.cool/cli/completion/) | emit shell completion for bash/zsh/fish |
| [`ezpz export-amsc`](https://ezpz.cool/cli/export-amsc/) | export a finished run as one AmSC benchmark CSV row |

## Why ezpz?

Compared to the alternatives:

- **vs raw `torchrun` / `mpirun` / `srun`**: one launcher that detects your
  scheduler, builds the right command, and works on a laptop too.
- **vs `accelerate`**: lower surface area, no config files, designed for
  HPC schedulers from the ground up rather than retrofitted.
- **vs `DeepSpeed`**: not an alternative — `ezpz` wraps your distributed
  init so you can still use DeepSpeed (or anything else) underneath.

See the [full comparison](https://ezpz.cool/compare/) for details.

## Documentation

Full documentation is available at [**ezpz.cool**](https://ezpz.cool).

Useful entry points:

- 🏃‍♂️ [Quickstart](https://ezpz.cool/quickstart/) — install → script → launch in 5 minutes
- 🎓 [Distributed Training Tutorial](https://ezpz.cool/guides/distributed-training/) — progressive hello-world → FSDP+TP
- 🍳 [Recipes](https://ezpz.cool/recipes/) — copy-pasteable patterns (checkpointing, gradient accumulation, MFU tracking)
- 🔧 [Troubleshooting](https://ezpz.cool/troubleshooting/) — XPU FSDP2 hangs, NCCL/CCL errors, scheduler issues
- 📝 [Examples](https://ezpz.cool/examples/) — runnable end-to-end (FSDP, ViT, Diffusion, HF Trainer)
