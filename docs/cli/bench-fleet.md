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

Each host must be reachable without interactive prompts from the machine
running `bench-fleet`: an `ssh <host>` entry in `~/.ssh/config` (including any
`ProxyJump`) that authenticates non-interactively (key in agent / `BatchMode`
clean). Hosts that fail the SSH check are reported as `unreachable` in the
report and in `state.json` with exit code unset; the rest of the fleet still
runs. Check reachability with `ssh -o BatchMode=yes <host> true` before a run.

Note Sirius is reached through a `ProxyJump` via Polaris; if Polaris rejects
the agent or the jump host is down, Sirius is reported `unreachable`.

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

## Built-in profiles

| Host | Queue | Nodes | Walltime | Filesystems | Account | Environment |
|------|-------|-------|----------|-------------|---------|-------------|
| `aurora` | `debug` | 2 | 01:00:00 | `flare:home` | `AuroraGPT` | `frameworks/2026.1.0`, `CCL_OP_SYNC=1` |
| `sunspot` | `workq` | 2 | 02:00:00 | `tegu:home` | `datascience` | `frameworks/2026.1.0`, `CCL_OP_SYNC=1` |
| `polaris` | `debug` | 2 | 01:00:00 | `eagle:home` | `datascience` | `conda/2026-10-01` |
| `sirius` | `workq` | 1 | 02:00:00 | `home` | `datascience` | CUDA 13 (`conda/2026-10-09` via `ezpz_setup_env`) |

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
| `--run-id ID` | Use a specific run id instead of a timestamp |
| `--no-wait` | Return after submitting (`submit` is exactly this) |
| `--timeout SECONDS` | Max wait for jobs in `run` (default 7200; `0` checks once, negative waits forever) |
| `--dry-run` | Print the job scripts; build nothing, submit nothing |

`collect` accepts `--out-root` (defaults to the most recent
`./.bench-fleet/*`) and `--timeout` (default `0`: single check, no waiting).

## Exit behavior

`run` and `collect` exit non-zero if any host did not finish successfully.
The job script itself propagates the benchmark's own exit code through
`set -eo pipefail`, so a failing example fails the PBS job and shows up as a
non-zero `exit_code` in the report.

## Requirements

SSH access to the hosts as configured in your `~/.ssh/config` (the same
aliases used by [`ezpz submit`](./submit.md) and [`ezpz status`](./status.md)),
and allocation on them. `qsub`/`qstat` are invoked remotely; nothing is
submitted from your workstation.

!!! note "Aurora account"
    The default Aurora profile targets the `AuroraGPT` project on `debug`.
    Pass `--account <your-project>` (and `--queue` / `--workdir-root`) if you
    need to charge a different allocation; `scratch` defaults under
    `/lus/flare/projects/AuroraGPT/foremans/scratch` for that reason.
