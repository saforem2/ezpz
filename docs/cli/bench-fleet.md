# `ezpz bench-fleet`

Build a wheel from the current checkout, submit it to the ALCF machines, run
`ezpz benchmark` on each one, and pull the per-example timings and report back.

This is the cross-machine companion to [`ezpz benchmark`](./benchmark.md): it
does not benchmark anything locally, it ships *this* tree to the remotes as a
wheel and runs the benchmark there, so the code under test is exactly what you
have checked out.

```bash
# Build the wheel, submit everywhere, wait, print a table
ezpz bench-fleet run

# Pick hosts and a cheaper model preset
ezpz bench-fleet run sunspot polaris --model debug --examples test,fsdp

# Submit without blocking; collect later
ezpz bench-fleet submit aurora
ezpz bench-fleet collect --out-root .bench-fleet/<run-id>

# See the built-in per-machine profiles
ezpz bench-fleet hosts
```

## Requirements

SSH access to each host as configured in your `~/.ssh/config` (the same
aliases used by [`ezpz submit`](./submit.md) and
[`ezpz status`](./status.md)) and allocation on them. The host must
authenticate **without interactive prompts** (key in agent / `BatchMode`
clean), because every remote call uses `BatchMode=yes`:

```bash
ssh -o BatchMode=yes <host> true   # must succeed with no prompt
```

Unreachable hosts are reported as `unreachable` and the rest of the fleet
continues. Sirius is reached through a `ProxyJump` via Polaris, so Polaris
must also accept the agent for Sirius to work.

## Subcommands

| Command | Description |
|---------|-------------|
| `run` | Build the wheel, submit to each host, optionally wait, fetch results, print a report |
| `submit` | Submit and return immediately; prints job ids and the `state.json` path |
| `collect` | Re-check a previous run and fetch `timings.csv` / `report.md` / logs |
| `hosts` | Print the built-in per-host profiles |

## What runs on the remote

Each job writes a `setup.sh` and `job.pbs` under
`<workdir-root>/bench-<run-id>/` on the remote, then submits with `qsub`. The
job `cd`s into that directory and runs:

```bash
ezpz benchmark --model <MODEL> --outdir "$WORKDIR/bench"
```

(the same command `ezpz bench-fleet` builds from `--examples` / `--model`).
`ezpz_setup_env` is sourced first, then the freshly built wheel is installed
on top with `pip install --no-deps --force-reinstall`, so site packages match
your checkout rather than the last release on PyPI.

Artifacts land under `<workdir-root>/bench-<run-id>/bench/` (`timings.csv`,
`report.md`, `<example>.log`) and are copied back to
`.bench-fleet/<run-id>/<host>/`. A `report.md` and `state.json` are written in
the local run directory.

## Console output

On a terminal, the status report, submission progress, `hosts` table and
performance table are rendered with [rich](https://rich.readthedocs.io/)
(colored status, aligned tables). While waiting for jobs, a live table shows
each host's PBS state (`queued`/`active`/`completed`), queue, and elapsed
time, refreshed every `--poll-interval` seconds (default 30), along with a
tail of the newest per-example log on each host (`bench/*.log`, falling back
to the job's own `logs/job.log`). A dim `log <host>: <path>` line above each
tail shows the full remote path of that file, so you know exactly which file
is being tailed (the table keeps to short names). A `nodes` column shows the requested node
count (from the host profile or `--nodes`), updated to the scheduler's
`Resource_List.nodect` once `qstat` reports it. The note column also shows
the Weights & Biases run URL(s) each example logged (`wandb.ai/<entity>/<project>/runs/<id>`)
once they appear in the logs — the wait loop greps `bench/*.log` on each poll
because the URL scrolls out of the tail window — so you can open the run from
the terminal (most terminals make the link clickable). The URLs are also
written into `state.json`, printed in plain (non-TTY) mode as
`[host] wandb <url>` lines, collected from the fetched logs by `collect`, and
listed in `report.md`. Per-example logs are written with ANSI
colors preserved (the benchmark child env gets `FORCE_COLOR` etc. unless
`NO_COLOR`/`NOCOLOR` is set or they are preset), and the preview decodes
those escape codes so lines render colored. Use `--no-logs` to skip the
per-host `ssh` tail **and** the per-poll wandb-URL grep on slow links; the
status table still updates, and URLs are then collected from the fetched
logs by `collect`. When output is
piped or redirected — or `EZPZ_NO_RICH` is set — the same information is
printed as plain text: one line per state change, plus a re-printed 6-line
log tail whenever it changes (the `----- host:<path> (tail) -----` header
carries the full remote path) and any newly discovered wandb URLs, so logs
stay greppable (and noisy; use `--no-logs` to silence the per-poll output).
Artifacts written to disk (`report.md`, `--metrics-out`) are
always plain Markdown and are unaffected by either mode.

## Built-in profiles

| Host | Queue | Nodes | Walltime | Filesystems | Account | Environment |
|------|-------|-------|----------|-------------|---------|-------------|
| `aurora` | `debug` | 2 | 01:00:00 | `flare:home` | `AuroraGPT` | `frameworks/2026.1.0`, `CCL_OP_SYNC=1` |
| `sunspot` | `workq` | 2 | 02:00:00 | `tegu:home` | `datascience` | `frameworks/2026.1.0`, `CCL_OP_SYNC=1` |
| `polaris` | `debug` | 2 | 01:00:00 | `eagle:home` | `datascience` | `conda/2026-10-01`, AWS OFI NCCL (`NCCL_NET="AWS Libfabric"`) |
| `sirius` | `workq` | 2 | 02:00:00 | `home` | `datascience` | CUDA 13 (`conda/2026-10-09` via `ezpz_setup_env`) |

All four profiles default to 2 nodes so a fleet run compares the same
topology everywhere. Override the whole fleet with `--nodes N`.

Polaris jobs use ALCF's [documented NCCL transport
settings](https://docs.alcf.anl.gov/polaris/applications-and-libraries/libraries/nccl/):
`NCCL_NET="AWS Libfabric"` plus the `libnccl-net` plugin and its
`libfabric`/`hwloc` dependencies. The `conda` module sets `NCCL_HOME` but
does not select the plugin, so without these exports multi-node jobs
silently fall back to sockets; that made FSDP/ViT 3-4x slower across two
nodes in the investigation of #343. The shared
`ezpz_setup_polaris_nccl` helper applies this on ordinary
`ezpz_setup_env` jobs and `bench-fleet` runs. Ordinary jobs warn and
continue if the plugin is unavailable; `bench-fleet` calls the helper with
`--strict` so a benchmark cannot silently measure the wrong transport.

If a workload ever hits an OFI-related hang, set `NCCL_NET=Socket` in that
job's environment: an explicit non-OFI `NCCL_NET` removes the AWS OFI
plugin path and the tuning variables this helper set. `libfabric`/`hwloc`
library paths are left alone (they are harmless without the plugin and may
be shared by other software). Sites can override the default paths with
`EZPZ_POLARIS_OFI_ROOT`, `EZPZ_POLARIS_LIBFABRIC_ROOT`, and
`EZPZ_POLARIS_HWLOC_ROOT`.

Every field is overridable per invocation:

```bash
ezpz bench-fleet run aurora --queue capacity --nodes 4 --walltime 04:00:00 --account AuroraGPT
ezpz bench-fleet run polaris --workdir-root /lus/grand/projects/datascience/$USER/bench
```

## Options (`run` / `submit`)

| Flag | Description |
|------|-------------|
| `HOSTS...` | Subset of `aurora sunspot polaris sirius` (default: all four) |
| `--examples NAMES` | Comma/space separated examples for `ezpz benchmark --run` |
| `--model SIZE` | Model size preset forwarded as `--model` |
| `--nodes`, `--queue`, `--account`, `--walltime`, `--filesystems` | PBS overrides |
| `--workdir-root PATH` | Remote parent directory for the run directory |
| `--out-root PATH` | Local directory for fetched artifacts (default `./.bench-fleet/<run-id>`) |
| `--run-id ID` | Use a specific run id (letters, digits, `.`, `_`, `-` only; also names the remote/local run dir) |
| `--no-wait` | Return after submitting (`submit` is exactly this) |
| `--timeout SECONDS` | Max wait for jobs in `run` (default 7200; `0` checks once, negative waits forever) |
| `--show-logs` / `--no-logs` | Tail each host's newest benchmark log under the status table while waiting (default on) |
| `--dry-run` | Print the job scripts; build nothing, submit nothing |
| `--qsub-retries N` | Retries when PBS rejects qsub because the per-user queued-job limit is hit (default 20; `0` disables) |
| `--qsub-retry-interval SECONDS` | Base delay between queue-limit retries, with linear backoff capped at 60s (default 30) |

`collect` accepts `--out-root` (defaults to the most recent
`./.bench-fleet/*`), `--timeout` (default `0`: single check, no waiting),
`--format report|metrics|both` (default `both`) and `--metrics-out`.

## Performance metrics

`collect` also pulls the per-example metrics JSONL written by each run (the
`Metrics JSONL:` path in the example log, under `outputs/...`) into
`.bench-fleet/<run-id>/<host>/metrics/<example>/`. From those it builds a
cross-host performance table with wall time, steady-state per-step time,
TFLOPS, MFU and (where the example records it) tokens/s:

```bash
# Print the status report plus the performance table
ezpz bench-fleet collect --out-root .bench-fleet/<run-id> --format both

# Metrics only, and write them somewhere the docs can include
ezpz bench-fleet collect --out-root .bench-fleet/<run-id> \
    --format metrics --metrics-out includes/bench-fleet-metrics.md
```

TFLOPS/MFU are the per-GPU values each example records (`fsdp` logs
per-epoch `dt`, so the table uses its `dt_per_step` for step time). MFU is
already recorded as a percentage; the table does not rescale it. The `dt`,
TFLOPS, MFU and throughput columns use the **median of post-warmup
records** (the first 10 are discarded for runs longer than 10 records), so
one-time setup and periodic logging/eval spikes do not distort the
steady-state summary. Wall time is the whole example subprocess, including
startup/eval/teardown.

For `hf`, `tok/s` is the example's global `train/tokens_per_sec`; for
`fsdp_tp` it is global `train/tps` (not the per-GPU `train/tps_per_gpu`).
Missing values are `—` (the example did not record that metric, e.g.
`test`/`fsdp`/`vit` do not log token throughput). `--format report`
restores the pre-metrics output.

The table below is a checked-in snapshot, `includes/bench-fleet-metrics.md`,
from the 2026-12-14 `--model s` run on Aurora, Sunspot, Polaris, and Sirius
(`test`, `fsdp`, `vit`, `fsdp_tp`, and `hf` on the ezpz-ai 0.42.4 wheel).
All 20 example/host cells exited 0. In that snapshot run, Aurora and Sunspot
ran 2 nodes x 12 PVC GPUs; Polaris and Sirius ran 1 node x 4 A100 GPUs (the
Sirius profile now defaults to 2 nodes). These are real ~100M-parameter
workloads, but small-model/short-run numbers — useful for comparing hosts,
not for quoting peak production throughput. The two machine pairs also give
`fsdp_tp` different global batch sizes, so compare per-step efficiency
(TFLOPS/MFU) before wall time or step counts. Regenerate the snapshot after
a new run with:

```bash
ezpz bench-fleet collect --out-root .bench-fleet/<run-id> \
    --format metrics --metrics-out includes/bench-fleet-metrics.md
```

--8<-- "includes/bench-fleet-metrics.md"

## Exit behavior

- `run` (waiting) exits non-zero if any host did not finish successfully.
  The job script propagates the benchmark's exit code through
  `set -eo pipefail`, so a failing example fails the PBS job and shows up as
  a non-zero `exit_code`.
- `submit` and `run --no-wait` exit non-zero only when a host is `failed` or
  `unreachable`. Successfully queued jobs that are still running exit 0.
- `collect` exits non-zero while any host has no completed `timings.csv`
  (e.g. still queued, or the job produced none).

## Recovery and failure modes

State is written to `.bench-fleet/<run-id>/state.json` **after every host
submission**, so a `run` interrupted while waiting (Ctrl-C, ssh drop) does
not lose already-submitted job ids:

```bash
# Recover and keep waiting / collecting after an interrupted run:
ezpz bench-fleet collect --out-root .bench-fleet/<run-id> --timeout 600
```

`collect` is idempotent: it re-fetches `timings.csv`, `report.md`,
`<example>.log`, and `env.json` for each host and rewrites the state, so it
can be run repeatedly. Already-fetched artifacts are replaced, not mixed.
Hosts that failed before qsub keep their original status and error text from
`state.json` (now including the `error` field), so a failed submission is
not silently relabeled.

What a run actually looks like when things go wrong:

| Symptom in report | Meaning | Exit |
|---|---|---|
| `unreachable` + SSH error | Host not reachable over `BatchMode` ssh (bad key, down, or jump host). Other hosts continue. | failed/nonzero |
| `failed` + `qsub: would exceed queue ... limit` | Host reachable, but the per-user queued-job limit was hit. `run`/`submit` retry this by default (see `--qsub-retries`); if it still fails, the error is saved in `state.json` and other hosts continue. | failed/nonzero |
| `failed` + `no bench/timings.csv produced (exit=1)` | Job ran but setup/benchmark aborted (e.g. module/env failure); the log tail is in the report. | failed/nonzero |
| `done` with `exit_code=0` | Timings and `report.md` fetched to `.bench-fleet/<run-id>/<host>/`. | success |
| `running`/`-` after `--timeout` | Still queued/running; `collect --timeout N` later. | nonzero |

!!! note "Aurora account"
    The default Aurora profile targets the `AuroraGPT` project on `debug`.
    Pass `--account <your-project>` (and `--queue` / `--workdir-root`) if you
    need to charge a different allocation; `scratch` defaults under
    `/lus/flare/projects/<allocation>/scratch` for that reason.
