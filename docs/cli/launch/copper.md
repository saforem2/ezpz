# 🟤 `ezpz launch --copper`

Route the Python environment through [ALCF Copper](https://docs.alcf.anl.gov/aurora/data-management/copper/copper/),
the read-only cooperative caching layer, for the duration of one
`ezpz launch` invocation.

Copper is a FUSE mount backed by an RPC overlay. Instead of every rank on
every node independently pulling the same files from Lustre, the first node
to touch a path fetches it and the rest are served from the peer cache.
It is aimed at massively concurrent *read-only* startup I/O — classically,
thousands of ranks all `import torch` at once.

## When to use it

Use `--copper` when:

- you are on **Aurora** (or another ALCF system with the `copper` module),
- your job starts hundreds-to-thousands of ranks that all import the same
  Python packages,
- those packages live on a shared filesystem (Lustre) that shows up as
  slow or saturated at job start.

Do **not** use it when:

- your packages come from the Aurora system frameworks module — those are
  typically already replicated or otherwise cheap to load;
- you need to *write* to the path (Copper is read-only);
- your bottleneck is not startup import I/O.

## Requirements

- An **active PBS allocation** (`PBS_JOBID` set). `--copper` is rejected
  otherwise (exit code 2).
- The Copper module loadable as `module load copper` (or set
  `--copper-module` / have the launcher scripts already on `PATH`).
  Copper is currently present only on Aurora and Sunspot; Polaris and
  Sirius do not ship a `copper` module.
- An absolute path to route through the mount. Defaults to the
  interpreter's `sysconfig` `purelib` site-packages directory.

## Quick start

```bash
# Inside a PBS allocation (qsub -I, or a batch script)
module load copper    # optional — ezpz will probe for it

ezpz launch --copper -- python3 -m ezpz.examples.test
```

On **Sunspot** (or any system whose nodes are not in the facility address
book) pass `--copper-address-book discover`; otherwise the launcher fails
with `prepared address book generation failed` because no allocated node
matches the staged Aurora book:

```bash
ezpz launch --copper --copper-address-book discover -- python3 -c 'import torch; print(torch.__file__)'
```

That will:

1. Resolve the paths to route (default: this interpreter's site-packages).
2. Load the `copper` module (if needed) and start Copper once via the
   facility's launcher (e.g. `launch_copper_aurora.sh`; `ezpz` searches
   `PATH` for `launch_copper.sh`, `launch_copper_aurora.sh`, and
   `launch_copper_frontier.sh`, in that order) with `-d <log-dir> -v <mount>`.
3. Launch ranks with a `bash -c 'PYTHONPATH=<mount><site-packages>:$PYTHONPATH …'`
   shim in place of the user command, so each rank imports from the
   Copper mount instead of Lustre.
4. Stop Copper with the matching `stop_copper*.sh` after the launch exits:
   on success, on failure, on Ctrl-C, and when the launcher itself fails
   part-way through startup. On SIGTERM (`qdel`, walltime expiry) `ezpz`
   *starts* the stop, but PBS sends SIGKILL a few seconds later, before
   `stop_copper*.sh` (~20s on Aurora) can finish; verified on Aurora (job
   9146346). In that case the node-local mount under `/tmp` is left to the
   PBS job epilogue.

Verify the import path from inside the job:

```bash
ezpz launch --copper -- python3 -c 'import torch; print(torch.__file__)'
# → /tmp/<user>/copper-<jobid>/lus/.../site-packages/torch/__init__.py
```

## Flags

| Flag | Default | Meaning |
| --- | --- | --- |
| `--copper` | off | Enable the Copper integration. PBS only; outside an allocation ezpz exits with code 2. |
| `--copper-mount PATH` | `/tmp/$USER/copper-$PBS_JOBID` | FUSE mount point on a node-local filesystem. Must be absolute. |
| `--copper-log-dir PATH` | `${PBS_O_WORKDIR:-$PWD}/copper-$PBS_JOBID` | Log directory passed as `-d`. |
| `--copper-path PATH` | this interpreter's `purelib` | Absolute directory to route through Copper. Repeatable. |
| `--copper-module NAME` | `copper` | Module to `module load` before launching. |
| `--copper-address-book` | `facility` | `facility` uses the staged facility address book. `discover` builds the address book at launch on the allocated nodes (`list_cxi_hsn_thallium`); required on systems whose nodes are not in the facility book. |

`--copper-path` may be given multiple times:

```bash
ezpz launch --copper \
    --copper-path /lus/flare/projects/foo/myenv/lib/python3.12/site-packages \
    --copper-path /lus/flare/projects/foo/myenv/lib/python3.12 \
    -- python3 train.py
```

Paths are prepended to `PYTHONPATH` in the given order (first entry wins
for import resolution), ahead of any pre-existing `PYTHONPATH`.

## What happens under the hood

```text
┌─ ezpz launch (login / batch shell) ─────────────────────────────────┐
│  1. resolve + validate (PBS_JOBID, absolute paths, module reachable) │
│  2. launch_copper_*.sh -d <log-dir> -v <mount> [-a discover]       │
│  3. mpiexec … bash -c 'PYTHONPATH=<mount><p1>:<mount><p2>:$PYTHONPATH │
│               exec "$@"' ezpz-copper <your command> <args>           │
│  4. stop_copper_*.sh -d <log-dir> -v <mount> (on exit/error/Ctrl-C) │
└──────────────────────────────────────────────────────────────────────┘
```

The mount is **read-only**. Nothing your code writes will land on Copper.
Only the paths you pass via `--copper-path` (or the single default
site-packages directory) are exposed through the mount.

## Caveats

- **Allocation-scoped.** Copper is started once per `ezpz launch` call and
  stopped on exit. If you invoke `ezpz launch` several times in one
  allocation, each invocation pays the start/stop cost. If you want one
  long-lived Copper for a whole job, start it yourself in the job script
  and skip `--copper`.
- **Not for outputs.** Do not point `--copper-path` at directories you
  intend to write to (checkpoints, scratch, datasets being generated).
- **Lustre paths only.** The mount mirrors absolute paths, so the path
  you route must live on a filesystem Copper can see (e.g. Lustre on
  Aurora).
- **Service cores.** Copper pins a small number of cores per node
  (commonly 48–51 on Aurora). If your CPU binding overlaps those, adjust
  `--cpu-bind`.
- **Not a substitute for `ezpz yeet`.** `yeet` copies an environment to
  node-local `/tmp` once; Copper serves it on demand from shared storage.
  Pick based on how many nodes and how repeatable the access pattern is.

## Troubleshooting

Run the preflight check:

```bash
ezpz doctor
```

The `copper` check reports whether the Copper launcher/stopper scripts are
visible on `PATH` (after `module load copper`). Common failures:

- **`--copper requires an active PBS allocation`** — you ran outside PBS.
- **`Copper launcher scripts not found`** — `module load copper` failed or
  the module is named differently; pass `--copper-module <name>`.
- **`launch_copper*.sh did not finish within 1800s`** — the launcher hung
  (often address-book generation on a bad node). Raise the limit with
  `EZPZ_COPPER_START_TIMEOUT=<seconds>`; Copper is stopped before exiting.
- **`prepared address book generation failed`** — the allocated nodes
  are not in the facility address book (this is the case on Sunspot).
  Re-run with `--copper-address-book discover`.
- **Imports still hit Lustre** — confirm `torch.__file__` starts with the
  mount path. If not, the package may live in a different site-packages
  than the one you routed; pass it explicitly with `--copper-path`.

## Supported systems

Copper is not universally available on ALCF systems. Verified module
availability (`module avail copper`):

| System | Copper module | Verification |
| --- | --- | --- |
| Aurora | `copper/main` | Launcher scripts available after `module load copper`; facility address book is expected to match Aurora nodes. |
| Sunspot | `copper/main` | Works with `--copper-address-book discover`; facility book does not contain Sunspot nodes and fails before ranks launch. |
| Polaris | none found | Not supported there; `ezpz launch --copper` cannot pass PBS-allocation/launcher checks without the module. |
| Sirius | none found | Not supported there; same as Polaris. |

## What is tested

| Configuration | Result |
| --- | --- |
| Unit tests (`tests/test_launch_copper.py`): flag parsing, config validation, mount-prefix math, start/stop invocation, `discover` passthrough, doctor check | pass |
| Any host, login shell (no PBS allocation): `ezpz launch --copper ...` | exits 2 with `--copper requires an active PBS allocation` |
| Sunspot, 1 node × 12 ranks, `ezpz submit ... --copper --copper-address-book discover`, marker package routed via `--copper-path` | exit 0; ranks imported through the mount; import path confirmed as `/tmp/$USER/copper-<jobid>/...` |
| Sunspot, 2 nodes × 12 ranks, direct `ezpz launch --copper --copper-address-book discover`, 256 MiB file read through the routed mount by 24 ranks | exit 0; all ranks read the same file through `/tmp/$USER/copper-<jobid>/...` with identical SHA-256 |
| Sunspot, same `--copper-address-book facility` | exits 2 before ranks launch: `prepared address book generation failed` because Sunspot nodes are not in the staged Aurora facility book |
| Aurora, 2 nodes × 12 ranks, `ezpz launch --copper --copper-address-book facility`, 256 MiB file read through the routed mount by 24 ranks | exit 0; all ranks reported `sha=a6d72ac7690f53be` read through `/tmp/foremans/copper-<jobid>/...`; Copper ready in ~15 s; job total ~24 s |
| Polaris / Sirius | **not supported**: no `copper` module in the module tree |
| `ezpz submit --remote aurora --copper ...` | dry-run only; untested end-to-end |

None of the runs above is a benchmark. They exercised 24 ranks concurrently
but did not isolate cache-hit vs. cache-miss cost across repeated runs.
Measure on your own workload before adopting Copper for training startup.
