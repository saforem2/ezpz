# 🚀 `ezpz launch`

Single entry point for launching distributed applications.

```bash
ezpz launch <cmd>
```

This will:

1. Automatically detect your PBS/Slurm job and 
2. Launch `<cmd>` across all available accelerators.

This is done by detecting if `ezpz launch` is being executed from inside a
PBS/Slurm job[^schedulers].

If so, it determines the specifics of the active job (number of nodes, and
number of GPUs _per_ node), and uses this information to build and execute the
appropriate launch command (e.g. `mpiexec`, `srun`).

When not running inside a PBS/Slurm job, `ezpz launch` falls back to `mpirun`
with sensible defaults.

Arguments can be passed through to the `mpiexec`/`srun` launcher by separating
them from the `<cmd>` with `--`[^launch-args], e.g.:

```bash
ezpz launch <launch-args> -- <cmd> <cmd-args>
```

[^launch-args]: When no `--` is present, all arguments are treated as part of
    the command to run.

For example, to run with 8 processes total, 4 processes per node, on 2 hosts,
we can:

```bash
ezpz launch -n 8 -ppn 4 -nh 2 -- python3 -m ezpz.examples.fsdp_tp
```

Assuming your current job can satisfy this (i.e. at least 4 accelerators per
node, and at least 2 nodes), this would launch `python3 -m
ezpz.examples.fsdp_tp` across 8 processes, 4 per node, on the first two hosts
allocated to your job.

- ??? abstract "`ezpz launch --help`"

        ```bash
        ezpz launch --help
        usage: ezpz launch [-h] [--print-source] [--filter FILTER [FILTER ...]]
                           [-n NPROC] [-ppn NPROC_PER_NODE] [-nh NHOSTS]
                           [--hostfile HOSTFILE] [--cpu-bind CPU_BIND] ...

        Launch a command on the current PBS/SLURM job.

        Additional `<launcher flags>` can be passed through directly
        to the launcher by including '--' as a separator before
        the command.

        Examples:

            ezpz launch <launcher flags> -- <command> <args>

            ezpz launch -n 8 -ppn 4 --verbose --tag-output -- python3 -m ezpz.examples.fsdp_tp

            ezpz launch --nproc 8 -x EZPZ_LOG_LEVEL=DEBUG -- python3 my_script.py --my-arg val

        positional arguments:
        command               Command (and arguments) to execute. Use '--' to separate options when needed.

        options:
        -h, --help            show this help message and exit
        --print-source        Print the location of the launch CLI source and exit.
        --filter FILTER [FILTER ...]
                                Deprecated: output filtering has been removed. This flag is ignored.
        -n NPROC, -np NPROC, --n NPROC, --np NPROC, --nproc NPROC, --world_size NPROC, --nprocs NPROC
                                Number of processes.
        -ppn NPROC_PER_NODE, --ppn NPROC_PER_NODE, --nproc_per_node NPROC_PER_NODE
                                Processes per node.
        -nh NHOSTS, --nh NHOSTS, --nhost NHOSTS, --nnode NHOSTS, --nnodes NHOSTS, --nhosts NHOSTS, --nhosts NHOSTS
                                Number of nodes to use.
        --hostfile HOSTFILE   Hostfile to use for launching.
        --cpu-bind CPU_BIND   CPU binding value to pass to the launcher.
                                Takes precedence over CPU_BIND when both are specified.
        --timeout IDLE_TIMEOUT_S
                                Idle-output watchdog timeout in seconds. Off by default.
        --retries RETRIES     Re-execute on non-zero exit, up to N times. Default: 0.
        --auto-retry          Unbounded bad-node failover loop. Mutually
                                exclusive with --retries. Requires an explicit
                                active size: --nhosts (-nh) or --nproc (-n/--np).
        --spare-nodes SPARE_NODES
                                Spare-node pool for --auto-retry. "auto" (default)
                                derives from total_pbs_nodes - active_hosts
                                (--nhosts, else ceil($nproc / $ppn)); pass an int
                                for an explicit cap.
        --max-failover-retries MAX_FAILOVER_RETRIES
                                Optional upper bound on --auto-retry attempts.
                                Default: unbounded (see termination matrix).
        --copper              Route Python imports through ALCF Copper.
        --copper-mount PATH   FUSE mount point (default: /tmp/$USER/copper-$PBS_JOBID).
        --copper-log-dir PATH Copper logs (default: ${PBS_O_WORKDIR:-cwd}/copper-$PBS_JOBID).
        --copper-path PATH    Repeatable; defaults to this interpreter's site-packages.
        --copper-module NAME  Module to load (default: copper).
        --copper-address-book {facility,discover}
                                'facility' (staged facility book, default) or
                                'discover' (build at launch; for systems absent
                                from the facility book, e.g. Sunspot).
        ```

## Executable transfer on PALS (`--no-transfer`)

On HPE/Cray PALS systems (Aurora, Sunspot, Polaris, Sirius), `ezpz launch`
adds `--no-transfer` to `mpiexec`. PALS otherwise copies the executable to
each node (`--transfer` is its default). For `python3` that copy runs from
`/var/run/palsd/<id>/files/0/python3`, where there is no `pyvenv.cfg`, so
every rank silently runs the **base** interpreter instead of your venv:
`sys.prefix` is the conda base, and imports come from the base env and your
user site. On Polaris job 7905981 the head node imported the venv's ezpz while
every rank imported a stale `~/.local` ezpz 0.24.0.

Detection is by the resolved `mpiexec` path (`/opt/cray/pals/...`). Other
launchers are unchanged. `EZPZ_MPI_TRANSFER` overrides it in both directions:

| `EZPZ_MPI_TRANSFER` | Effect |
|---|---|
| unset | `--no-transfer` when `mpiexec` is PALS |
| `1` / `true` / `yes` | keep PALS' default transfer |
| `0` / `false` / `no` | always add `--no-transfer` |

The shell helper (`ezpz_get_dist_launch_cmd` in `utils.sh`) follows the same
rule. To check what your ranks run, print `sys.executable` and `sys.prefix`
from each rank; a `/var/run/palsd/` path means the executable was transferred.

## Idle-output watchdog (`--timeout`)

`--timeout SECONDS` arms a watchdog that monitors the launched
process's output. If no output appears (on **stdout or stderr** —
they are merged at the watchdog) for `SECONDS` consecutive seconds,
the watchdog sends `SIGTERM`, waits up to 10 seconds for a clean
shutdown, then sends `SIGKILL`. The exit code returned by
`ezpz launch` is `124` (matching GNU `timeout(1)` convention) so
shell wrappers can distinguish "killed for going silent" from
"command failed". Passing `--timeout 0` disables the watchdog (same
as omitting the flag).

```bash
# Abort if the training script goes silent for 10 minutes.
ezpz launch --timeout 600 -- python3 -m my_app.train
```

**Idle, not walltime.** The process can run indefinitely as long as
it keeps emitting at least one line per `SECONDS` on either stream.
This is the right semantics for catching *collective hangs* (e.g.
xccl on XPU silently deadlocking) where the process is alive but
every rank is blocked in the same collective and nothing reaches
either stream. For a hard walltime limit, use the scheduler's
existing mechanism (`#PBS -l walltime=...`).

**Python buffering.** The watchdog sets `PYTHONUNBUFFERED=1` in the
child environment so Python's default block-buffering (which kicks
in when stdout isn't a TTY) doesn't fool the watchdog into killing a
healthy job that's accumulating output in a 4-8 KB buffer. The
variable is benign for non-Python children: they ignore it.

**Scope caveat.** The watchdog only watches the process `ezpz launch`
spawns directly. If you `qsub` a job script that internally invokes
`python train.py`, the watchdog needs to live inside *that* script
(or call `ezpz launch` from inside it), not the outer `qsub`.

## Retry on non-zero exit (`--retries`)

`--retries N` re-executes the command up to `N` additional times
whenever the previous attempt returns a non-zero exit code, including
the watchdog's `124`. Exponential backoff is applied between attempts
(5s, 10s, 20s, 40s, then capped at 60s).

```bash
# Up to 3 retries with watchdog protection. Useful for flaky fabrics
# or transient EC2 spot interruptions.
ezpz launch --timeout 600 --retries 3 -- python3 -m my_app.train
```

A clean exit on any attempt short-circuits the loop and returns 0.
If every attempt fails, the final attempt's exit code is returned.
Combine with `--timeout` to convert silent hangs into retryable
failures.

## Auto-retry on bad-node failure (`--auto-retry`)

`--auto-retry` engages the failover loop. On every non-zero exit,
ezpz scrapes the log for known bad-node signatures (Aurora/Sunspot
PALS shepherd-9, gloo TCP peer-closed), swaps each named host out for
a spare from the rest of the PBS allocation, and re-runs the command.
Unlike `--retries N`, the loop is *unbounded* by default — it
continues until one of the conditions in the **termination matrix**
below fires.

!!! warning "Most real failures name no host"

    Those two signatures are the *only* ones that yield a named swap.
    Anything else — a `kill -9`, an I/O error, a silent hang, an
    unrecognised traceback — scrapes empty and falls to
    `swap_one_blind`, which evicts `active[0]` with no evidence at all.
    That still makes forward progress, and on a real Sunspot node-kill
    it recovered the job, but it can retire a healthy node
    ([#233](https://github.com/saforem2/ezpz/issues/233),
    [#234](https://github.com/saforem2/ezpz/issues/234)). Size your
    spare pool with that in mind, and see
    [Node-kill postmortem](../../guides/autoretry-nodekill.md).

```bash
# 50 nodes allocated by PBS on Aurora (12 ranks/node = 600 GPUs).
# Train on 512 ranks (= ceil(512/12) = 43 hosts), reserve the
# remaining 7 hosts as spares. Loop until success / walltime /
# spare exhaustion.
ezpz launch --auto-retry --np 512 -- python3 -m ezpz.examples.test
```

`--auto-retry` is **mutually exclusive** with `--retries`. They model
different things: `--retries N` is a bounded *process-level* retry
that re-launches the same command on the same nodes. `--auto-retry`
is an unbounded *node-level* failover that swaps bad hosts out
between attempts.

### Decision flow at a glance

```mermaid
flowchart TD
    Start(["ezpz launch --auto-retry<br/>--nhosts N (or --np N)"]) --> Validate{"active size set<br/>explicitly?"}
    Validate -->|no| ErrParse["SystemExit at parse:<br/>requires --nhosts or --nproc"]
    Validate -->|yes| Split["Split PBS nodelist<br/>into active + spare,<br/>write active.hostfile"]
    Split --> Attempt["Run attempt i<br/>tee to attempt-i.log,<br/>watchdog armed<br/>(default 1800s)"]
    Attempt -->|"SIGINT<br/>(Ctrl-C)"| Interrupted(["FAILOVER STOP:<br/>interrupted<br/>return 130"])
    Attempt --> GotRC["rc = child exit<br/>124 if watchdog fired"]
    GotRC --> Strip["Strip ANSI codes,<br/>strip innocent<br/>rank-cascade lines"]
    Strip --> CheckSuccess{"rc==0 AND<br/>no crash patterns<br/>AND inner_rc==0?"}
    CheckSuccess -->|yes| Success(["FAILOVER STOP:<br/>success<br/>return 0"])
    CheckSuccess -->|no| CheckWalltime{"rc==143 AND<br/>no crash patterns?"}
    CheckWalltime -->|yes| Walltime(["FAILOVER STOP:<br/>walltime<br/>return 143"])
    CheckWalltime -->|no| CheckIO{"out of space /<br/>over quota,<br/>and under the<br/>3-retry budget?"}
    CheckIO -->|yes| Unattributed["retryable_unattributed:<br/>retry in place —<br/>no swap, no spare"]
    Unattributed --> Backoff
    CheckIO -->|no| CheckStuck{"0 progress markers<br/>twice AND scraper<br/>named nobody?"}
    CheckStuck -->|yes| Stuck(["FAILOVER STOP:<br/>stuck_pre_training<br/>(inferred)<br/>return rc"])
    CheckStuck -->|no| CheckSpares{"spares left?"}
    CheckSpares -->|no| Exhausted(["FAILOVER STOP:<br/>exhausted<br/>return rc"])
    CheckSpares -->|yes| CheckScraper{"scraper found<br/>named host(s)?"}
    CheckScraper -->|yes| Swap["Swap bad host(s)<br/>for spare(s),<br/>rewrite active.hostfile"]
    CheckScraper -->|no| Swap
    Swap --> Backoff["Backoff sleep:<br/>5/10/20/40/60s"]
    Backoff --> Attempt
```

The single `Swap` node above is `swap_in` when the scraper named
hosts and `swap_one_blind` when it didn't — see the
[empty-`swap_in` fallback](#termination-matrix) note for the
edge case where `swap_in` finds no live hosts to replace and
falls through to a blind rotation.

### Required: an explicit active size (`--nhosts` **or** `--nproc`)

`--auto-retry` needs the **active host count** so it can split the PBS
allocation into active + spare. We **do not guess** it. Pass either:

- `--nhosts N` (`-nh` / `--nnodes`) — states the host count directly,
  used verbatim; or
- `--nproc N` (`-n` / `--np`) — states *ranks*, which we ceiling-divide
  by the ranks-per-node to get hosts.

```bash
# Equivalent on Aurora (12 ranks/node): 43 active hosts either way.
ezpz launch --auto-retry --nhosts 43 -- python3 train.py
ezpz launch --auto-retry --np 512   -- python3 train.py
```

If you think in nodes (the usual case when sizing a PBS job), prefer
`--nhosts`; it avoids a rank-count round trip and sidesteps the
ceiling-division rounding entirely. When both are given, `--nhosts`
wins for the split.

The CLI errors out at parse time when neither is set:

```text
$ ezpz launch --auto-retry -- python3 train.py
--auto-retry requires the active size to be set explicitly: pass
--nhosts (-nh/--nnodes) or --nproc (-n/--np). ...
```

A non-positive value is reported distinctly from a missing one — `--nhosts 0`
gets `--auto-retry: --nhosts must be > 0, got 0`, not a misleading
"pass `--nhosts`".

!!! warning "`--auto-retry` needs an active PBS/SLURM allocation"

    Failover works by splitting the scheduler's nodelist into active +
    spare hosts. With no active job, `ezpz launch` falls back to a local
    `mpirun` and there is no pool to fail over *to* — the command runs
    once and `--auto-retry` has no effect. You get a warning rather than
    silence:

    ```text
    --auto-retry has no effect without an active PBS/SLURM job: there is
    no allocation to split into active + spare hosts. Running the
    command once via the local mpirun fallback.
    ```

    On that fallback path `--nhosts N` without `--ppn` derives ranks as
    `N × get_gpus_per_node()`.

### Spare-node policy (`--spare-nodes`)

By default (`--spare-nodes auto`), the spare pool is
`total_pbs_nodes - active_hosts`, where `active_hosts` is either
`--nhosts` verbatim or `ceil($nproc / $ppn)`. The `--nproc` (or `-n`,
`--np`) flag counts *ranks*, not nodes; we ceiling-divide by the
ranks-per-node (`--ppn` or the cluster's `get_gpus_per_node()`) to
get the number of *hosts* actually needed for training. Any
allocated nodes beyond that go into the spare pool.

So if PBS gave you 50 nodes on Aurora (12 GPUs/node) and you ask
for 512 training ranks, the active set is `ceil(512/12) = 43`
hosts and the spare pool is `50 - 43 = 7`. Pass `--spare-nodes N`
to cap the pool explicitly (useful when you'd rather not use the
full leftover slice):

```bash
# Cap the spare pool at 5, regardless of how many nodes PBS gave us.
ezpz launch --auto-retry --np 512 --spare-nodes 5 -- ...
```

### Termination matrix

Every termination logs a single `FAILOVER STOP: <reason>` line so
post-mortem `grep` is reliable — in the **job's** stdout, not in
`attempt-*.log`.

| # | Condition                                              | Result                |
|---|--------------------------------------------------------|-----------------------|
| 1 | exit 0 (clean inner trailer, no crash patterns)        | **SUCCESS** → return 0|
| 2 | exit 143 (walltime SIGTERM), no crash patterns         | **WALLTIME** → return rc|
| 3 | exit 143 *with* crash patterns in log                  | bad-node retry (real failure raced the walltime kill) |
| 4 | out-of-space / over-quota in the log                   | **RETRYABLE_UNATTRIBUTED** → retry in place, no swap |
| 5 | exit 124 (idle-output watchdog tripped)                | bad-node retry (silent hang → blind rotation) |
| 6 | any other non-zero, scraper found named host(s)        | **swap_in** named → retry |
| 7 | any other non-zero, scraper found nothing              | **swap_one_blind** → retry |
| 8 | zero progress markers twice **and** scraper named nobody | **STUCK_PRE_TRAINING** → return rc |
| 9 | bad-node verdict but no spares left                    | **EXHAUSTED** → return rc |
| 10 | SIGINT (Ctrl-C)                                       | **INTERRUPTED** → return 130 |
| 11 | exit 143 with only segfault lines (`Fatal Python error: Segmentation fault`, or ≥16 `rank N died from signal 11`) and walltime left (or unknown) | crash, not walltime → retry |
| 12 | ≥16 ranks segfault and nothing else names an origin    | **RETRYABLE_NON_NODE_SPECIFIC** → retry in place, no swap |
| 13 | same crash classes at the same last `iter=`/`step=` on 3 consecutive attempts (2 for a mass segfault) | **DETERMINISTIC_FAILURE** → return rc, spares unused |

**Mass segfaults and walltime (#11–#12).** When every rank segfaults,
PALS tears the job down with SIGTERM and the aggregate is `143`, the
same code as a walltime kill, while the `rank N died from signal 11`
lines are stripped as an innocent cascade. Aurora job 8929146 (20B,
6144 ranks) was filed as `FAILOVER STOP: walltime` with ~42,800 s left.
A segfault-only log at `143` is now walltime only when the scheduler
(`qstat -f $PBS_JOBID`, or `squeue` on SLURM) reports ≤300 s remaining;
with more time left, or no scheduler answer, it is a crash. Thousands of
ranks dying says nothing about one host, so the scraper's named host is
ignored and nothing is swapped. A segfault cascading from a node-local
origin (`std::bad_alloc`, `UR_RESULT_ERROR_OUT_OF_RESOURCES`) keeps its
swap.

**Deterministic failures (#13).** A failure that repeats with the same
crash classes at the same last `iter=`/`step=` after nodes were swapped
was not the nodes. The loop stops with `FAILOVER STOP:
deterministic_failure` and leaves the remaining spares unused instead of
retiring one innocent host per attempt. A hardware fault does not repeat
at an identical step, so a genuinely bad node does not trip this.

**Unattributed storage failures (#4).** A checkpoint write that dies of
`ENOSPC` tears the whole job down, and on PALS the teardown cascade
prints a `<host>: rank N ...` line for whichever host it reaches — not
the one that failed. Reading that host as bad retires a healthy node
and burns a spare for nothing, which is exactly what happened on
Sunspot job 12473704. So an I/O failure the log explains on its own
retries **in place**: no swap, no spare consumed, nothing written to
`bad_nodes.txt`.

Retrying (rather than giving up) is deliberate. On that job `/lus/tegu`
was 10% full but two of its four OSTs were at 99–100%, and the
directory striped `stripe_count: 1`, so each shard file landed wholly
on one round-robin-chosen OST — about half the writes failed and the
rest succeeded. A reissued write has a real chance of landing on a
healthy OST, and a terminal verdict here would kill a recoverable job.

The pass is bounded: after 3 consecutive attempts ending this way the
loop stops believing the storage story and resumes normal node
swapping, so a genuine node fault that happens to emit an I/O line
cannot pin the loop to one broken host.

**The progress guard needs corroboration (#8).** "No progress marker"
is an *inference from absence*. It is equally true of a node that died
during a long init, and of a trainer whose counter name the regex does
not know — which has already shipped once, when the pattern was
`\bstep=\d+` while every ezpz example emits `iter=`. A scraper-named
host is positive evidence of a node fault and outranks that inference,
so the guard only fires when the scraper named nobody either. Same
shape as row 2's `and not crash` clause. The `FAILOVER STOP` line says
`INFERRED, not observed` so an operator whose trainer prints an
unrecognised counter can spot the misfire.

**Empty-`swap_in` fallback.** Row 5's `swap_in` skips any host that
isn't currently in the active set (the named host was already
replaced on a prior attempt, the scraper picked up stale lines from
an older log, etc.). If `swap_in` ends up swapping zero hosts, the
loop falls through to row 6's `swap_one_blind` so it still makes
forward progress instead of looping on the same bad set.

The `step=` marker guard (#7) replaces a numeric "max consecutive
blind rotations" cap. The intent is to catch broken configs / missing
datasets / pre-training-loop bugs before they burn the entire spare
pool — if two attempts in a row die before `History.update` prints
its first `step=N` line, no amount of node-swapping will help.

### Worked example — real Aurora `UR_RESULT_ERROR_OUT_OF_RESOURCES`

Here's an excerpt from a real Aurora torchtitan job that the
classifier handles correctly. The relevant signals from
`attempt-1.log`:

```
[2026-05-12 08:04:23][I][components/metrics:526:log] step:  1  loss: 12.94587  ...
[2026-05-12 08:04:30][I][components/metrics:526:log] step:  2  loss: 12.90856  ...
... (16 more clean training steps) ...
[2026-05-12 08:06:24][I][components/metrics:526:log] step: 18  loss: 10.27772  ...
[rank7]: RuntimeError: level_zero backend failed with error: 40 (UR_RESULT_ERROR_OUT_OF_RESOURCES)
x4610c4s3b0n0.hsn.cm.aurora.alcf.anl.gov: rank 7 exited with code 1
x4610c4s5b0n0.hsn.cm.aurora.alcf.anl.gov: rank 14 died from signal 15
[ezpz/launch] Execution finished with 143.
```

What the classifier does step by step:

1. `rc=143` from the shell (mpiexec teardown after the GPU OOM).
2. Strip ANSI codes from the log.
3. Strip innocent rank-cascade lines: `rank 14 died from signal 15`
   is a **downstream cascade** from the primary kill on
   `x4610c4s3b0n0`, not a bad-node indicator on `x4610c4s5b0n0`.
   This line is excluded *before* the crash-pattern match runs
   (job 8466848 postmortem — tagging cascade victims as bad nodes
   burns spares for nothing).
4. Run the crash-pattern grep on the stripped text:
   `UR_RESULT_ERROR_OUT_OF_RESOURCES` matches → there IS a real
   hardware failure in the log.
5. `rc==143 AND crash_patterns` → **bad-node retry path**, not
   `WALLTIME`. Without the strip we'd still get to bad-node retry
   (the cascade lines also contain `died from signal`), but we'd
   reach it via the *wrong* condition — a clean walltime kill, which
   emits nothing but cascade lines, would take the same path and burn
   a spare on every job. (The strip protects the crash *verdict*; the
   scraper has its own, independent exclusion for cascade lines, so
   `x4610c4s5b0n0` is never scraped either way.)
6. The scraper runs — and finds **nothing**. `rank N exited with code K`
   is a crash *pattern* (step 4) but it is **not** a scrape pattern: the
   Aurora/Sunspot pattern sets register only `shepherd died from signal 9`
   and the gloo peer-closed signature. Confirm it yourself:

    ```console
    $ printf 'x4610c4s3b0n0.hsn.cm.aurora.alcf.anl.gov: rank 7 exited with code 1\n' > /tmp/ur.log
    $ python3 -m ezpz.failover --machine aurora /tmp/ur.log
    $          # empty
    ```

7. So this lands on row 6, not row 5: `swap_one_blind` evicts
   `active[0]` and `bad_nodes.txt` records *that* host — which is
   `x4610c4s3b0n0` only if it happened to be first in the active set.
   Since #233 the line carries its provenance, so the postmortem says
   plainly that this was a guess:

    ```text
    x4610c4s1b0n0.hsn.cm.aurora.alcf.anl.gov  blind  attempt=1
    ```
   `active.hostfile` is rewritten with the evicted host replaced by the
   next spare. Getting a **named** swap here requires a
   `shepherd died from signal 9` line; see
   [Node-kill postmortem](../../guides/autoretry-nodekill.md) for a real
   run where every swap was blind.
8. Backoff 5 seconds, run `attempt-2.log`. The retry uses the
   updated active set; the bad GPU is no longer in the training
   pool.

This exact log shape is pinned as a regression test in both code
paths:
[`test_crash_patterns_real_ur_oom_with_cascade_regression`](https://github.com/saforem2/ezpz/blob/main/tests/test_launch_autoretry.py)
(Python) and
[`test_run_walltime_143_retries_on_real_aurora_ur_oom_with_cascade`](https://github.com/saforem2/ezpz/blob/main/tests/test_failover_lib.sh)
(bash).

### Reading the postmortem log

After a run finishes (success, walltime, or exhausted), the
`logs/failover-<jobid>/` directory is the postmortem entry point.
A few one-liners:

```bash
# What was the final verdict, and were the swaps named or blind?
# NOTE: these lines are the SUPERVISOR's, so they land in the job's own
# stdout (the #PBS -o file) — NOT in attempt-*.log, which only contains
# the child's output. Grep the job log:
grep -E "FAILOVER STOP|blind rotation|\[auto-retry\] attempt" <your-job>.log

# Which nodes were swapped out across all attempts?
# Careful: this file does NOT distinguish "scraper named it" from
# "swap_one_blind evicted active[0]" — see issue #233.
cat logs/failover-*/bad_nodes.txt

# Which step did each attempt reach before dying?
# Two traps: (1) `iter=N` is what every ezpz example emits, `step: N` is
# torchtitan's; (2) ezpz colorizes its logs, and the escapes land INSIDE
# the token (`\e[36miter\e[0m=42`), so a naive grep matches nothing —
# strip ANSI first, exactly as classify_attempt does.
for f in logs/failover-*/attempt-*.log; do
  echo "=== $f ==="
  sed -e 's/\x1b\[[0-9;]*m//g' "$f" \
    | grep -oE "\b(iter|step)[[:space:]]*[=:][[:space:]]*[0-9]+" | tail -1
done

# Was the failure a real hardware death, an I/O failure, or a walltime hit?
grep -E "OutOfMemoryError|UR_RESULT_ERROR|gloo.*Connection closed|shepherd died|No space left on device|rank [0-9]+ exited with code [1-9]" \
  logs/failover-*/attempt-*.log
```

!!! tip "A silent death leaves nothing to grep"

    A `kill -9`'d rank set produces no signature at all — the log just
    stops mid-training. If the last line of `attempt-N.log` is an
    ordinary metrics line and the next attempt exists, that is what
    happened, and the swap was blind. See
    [Node-kill postmortem](../../guides/autoretry-nodekill.md).

### Default idle-output watchdog

When `--auto-retry` is set, `--timeout` defaults to **1800 seconds**
(30 minutes) instead of being off. This matches the
`FAILOVER_IDLE_TIMEOUT` default in `src/ezpz/bin/failover.sh` and
prevents silent xccl hangs from burning the full PBS walltime
before the loop can intervene. Pass `--timeout 0` to disable, or
`--timeout N` to override.

### Optional cap (`--max-failover-retries`)

`--max-failover-retries N` is an additional belt-and-suspenders
cap. Default is unbounded — terminate only via the matrix above.
Useful for short jobs where you'd rather give up than retry 100
times.

### Files written

Per-job, in `$(pwd)/logs/failover-<jobid>/`:

- `active.hostfile` — the *current* active node set, mutated in
  place as nodes are swapped. Always reflects what the next attempt
  will run on.
- `bad_nodes.txt` — every host that's been swapped out (named
  swap_in *and* blind rotations), one per line, append-only. Each
  line records *why* the host was retired:

  ```
  x4610c4s3b0n0.hsn.cm.aurora.alcf.anl.gov  scraped  attempt=1
  x4610c4s5b0n0.hsn.cm.aurora.alcf.anl.gov  blind    attempt=2
  ```

  Column 1 is the hostname, so `awk '{print $1}' bad_nodes.txt`
  gives you the bare list. Column 2 is the provenance:

  - `scraped` — the scraper **named** this host from a failure
    signature in the log. This is evidence.
  - `blind` — nothing in the log implicated this host;
    `swap_one_blind` evicted `active[0]` because the crash could
    not be attributed. This is a **guess**, and a `blind` entry is
    not grounds for pulling a node out of service.

  `attempt=N` is the attempt that retired the host. It is omitted
  when the caller didn't supply one rather than filled with a
  guessed value.

  `src/ezpz/bin/failover.sh` writes the identical format, and
  `ezpz.launch_autoretry.parse_bad_nodes_file` reads either this
  or the older bare-hostname files.
- `attempt-N.log` — combined stdout+stderr of attempt N. The
  supervisor's own `[auto-retry]` lines (`blind rotation`,
  `FAILOVER STOP`) are **not** here; they go to the job's stdout.

> **Note on `active.hostfile` mutation.** The file is rewritten in
> place between attempts. If you `cat` it from a second shell
> mid-run, you'll see the *current* active set, not the original
> PBS allocation. The launcher reads it fresh at each attempt — no
> re-launch of `ezpz launch` itself is needed for the new contents
> to take effect, since the launcher subprocess re-resolves the
> hostfile path's contents per spawn. To inspect the *original*
> PBS allocation, look at `$PBS_NODEFILE` (unmodified) instead.

### Relationship to `src/ezpz/bin/failover.sh`

`failover.sh` is the bash equivalent for users who can't put
`ezpz launch` at the top of their job script — for example,
`qsub`'ing a wrapper that already invokes `python` directly. The
scrape source is identical (`ezpz.failover.scrape_bad_nodes`); the
retry/swap mechanics are independent re-implementations because the
classifier is much easier to test in Python. Prefer `--auto-retry`
when you can, fall back to sourcing the bash lib when you can't.

### Testing on real Aurora / Sunspot allocations

Two ready-to-submit PBS drivers ship with the package, both
following the same scenario-runner pattern (each scenario writes
`PASS|FAIL` to a summary at the end):

The `--auto-retry` driver is machine-agnostic — the `#PBS` directives
default to Aurora, but qsub command-line flags override them, so pass the
per-machine account / queue / filesystems (nothing inside the script is
Aurora-specific):

```bash
# In an ezpz checkout (run `mkdir -p logs` first):

# Aurora:
qsub src/ezpz/bin/test_launch_auto_retry.pbs

# Sunspot:
qsub -A datascience -q workq -l filesystems=tegu:home -l select=4 \
    src/ezpz/bin/test_launch_auto_retry.pbs

# Or for the pre-#144 watchdog/retries (PR #136):
qsub src/ezpz/bin/test_launch_timeout_retries_aurora.pbs
```

The `--auto-retry` driver requests 4 nodes and runs 9 scenarios
(~30 min walltime budget):

| Scenario | What it covers |
|----------|----------------|
| A | Happy path — succeeds first attempt, 0 swaps |
| B | Blind rotation — scraper finds nothing, swap_one_blind, succeed |
| C | Named swap — emit a PALS `shepherd died from signal 9` line; verify the named host (not a blind one) gets swapped out |
| D | `--max-failover-retries 2` cap — always-fail, exactly 3 attempts before bail |
| E | `STUCK_PRE_TRAINING` guard — 2 consecutive zero-step attempts, bail at attempt 2 |
| F | Realistic — `ezpz.examples.test --model debug --train-iters 20` under `--auto-retry` |
| G | `--hostfile` honored — pass a 2-node filtered hostfile, verify the loop splits THAT (not the full PBS allocation) |
| H | `--nhosts` sizing — no `--nproc` at all; verify the host count is honored verbatim |
| I | No active size — `--auto-retry` alone must refuse at parse time, naming both `--nhosts` and `--nproc` |

The driver works on **Sunspot too** — swap `-A AuroraGPT` → `-A datascience`
and `filesystems=flare:home` → `filesystems=tegu:home` in the PBS header
(everything else is identical: same scrape patterns, same workflow).

Inspect after the run:

```bash
tail -f logs/ezpz-launch-auto-retry-test.*.log   # scenario summary
ls /tmp/ezpz-aurora-auto-retry-*/scen-*/logs/   # per-scenario failover dirs
```

For a one-off manual test against your own workload (no scenario
harness, just `--auto-retry` on a job you'd be running anyway):

```bash
# Inside any PBS allocation with .venv set up:
ezpz launch --auto-retry --np <N> --timeout 600 -- python3 -m your.module
```

If you want to force-trigger a swap to validate the loop end-to-end,
make your script emit one of the recognized Aurora crash signatures
on rank 0 of the first attempt — e.g.:

```bash
# Sentinel must live on SHARED filesystem (PBS_O_WORKDIR is your
# submit dir, on Lustre/GPFS); /tmp would be per-node and the
# sentinel would vanish after the failover swaps the active host out.
SENTINEL="${PBS_O_WORKDIR}/.ezpz-attempt2-$$"

# Aurora scraper recognizes the .hsn.cm.aurora.alcf.anl.gov FQDN
# form; `hostname` on compute nodes returns just the short name. Use
# the first PBS_NODEFILE entry — those entries are always in HSN form.
ACTIVE_HOST=$(head -n 1 "${PBS_NODEFILE}")

ezpz launch --auto-retry --np 12 -ppn 12 --timeout 60 -- bash -c "
  if [[ ! -f '${SENTINEL}' ]]; then
    touch '${SENTINEL}'
    echo '${ACTIVE_HOST}: shepherd died from signal 9'
    exit 1
  fi
  echo 'iter step=1 loss=0.5'
  exit 0
"
# Should produce 2 attempts, ${ACTIVE_HOST} swapped into bad_nodes.txt.
# After: `cat logs/failover-*/bad_nodes.txt` shows the swapped host;
# `cat logs/failover-*/active.hostfile` shows the replacement.
# Clean up: rm "${SENTINEL}"
```

## Copper (ALCF)

See [`ezpz launch --copper`](copper.md) for routing Python imports through [ALCF Copper](https://docs.alcf.anl.gov/aurora/data-management/copper/copper/), the read-only caching filesystem, inside a PBS allocation. `--copper` and `--auto-retry` compose: Copper starts once per `ezpz launch` and stays up across retries.

## Python interpreter resolution

When `ezpz launch` needs to invoke `python3` (e.g.
`ezpz launch python3 -m my.module`), it picks the interpreter in this
order:

1. **`$VIRTUAL_ENV/bin/python3`** if `$VIRTUAL_ENV` is set and exists
2. **`shutil.which("python3")`** — first python3 on `$PATH`
3. **`sys.executable`** as a last resort

Why not just `sys.executable`? It's frozen at interpreter startup. If
you ran [`ezpz yeet`](../yeet.md) to copy your env to `/tmp/`
and then `source /tmp/.venv/bin/activate`, `sys.executable` would still
point to the original Lustre path because the `ezpz` CLI script's
shebang is baked in at install time. Reading `$VIRTUAL_ENV` (set by
`activate`) lets the launcher follow the user's actual current venv.

## Examples

Use it to launch:

- Arbitrary command(s):

    ```bash
    ezpz launch hostname
    ```

- Arbitrary Python string:

    ```bash
    ezpz launch python3 -c 'import ezpz; ezpz.setup_torch()'
    ```

- One of the Distributed Training examples:

    ```bash
    ezpz launch python3 -m ezpz.examples.test --profile
    ezpz launch -n 8 -- python3 -m ezpz.examples.fsdp_tp --tp 4
    ```

- Your own distributed training script:

    ```bash
    ezpz launch -n 16 -ppn 8 -- python3 -m your_app.train --config configs/your_config.yaml
    ```

    to launch `your_app.train` across 16 processes, 8 per node.

[^schedulers]: By default, this will detect if we're running behind a job
    scheduler (e.g. PBS or Slurm).<br>
    If so, we automatically determine the specifics of the currently active
    job; explicitly, this will determine:

    1. The number of available nodes
    2. How many GPUs are present on each of these nodes
    3. How many GPUs we have _total_

    It will then use this information to automatically construct the
    appropriate {`mpiexec`, `srun`} command to launch, and finally, execute the
    launch cmd.


??? tip "Sequence Diagram"

    Two primary control paths drive `ezpz launch`: a scheduler-aware path used when
    running inside PBS/SLURM allocations, and a local fallback that shells out to
    `mpirun` when no scheduler metadata is available.

    ```mermaid
    sequenceDiagram
        autonumber
        actor User
        participant CLI as ezpz_launch
        participant Scheduler as PBS_or_Slurm
        participant MPI as mpirun_mpiexec
        participant App as User_application

        User->>CLI: ezpz launch <launch_flags> -- <cmd> <cmd_flags>
        CLI->>Scheduler: detect_scheduler()
        alt scheduler_detected
            Scheduler-->>CLI: scheduler_type, job_metadata
            CLI->>Scheduler: build_scheduler_command(cmd_to_launch)
            Scheduler-->>CLI: launch_cmd (mpiexec_or_srun)
            CLI->>MPI: run_command(launch_cmd)
            MPI->>App: start_ranks_and_execute
            App-->>MPI: return_codes
            MPI-->>CLI: aggregate_status
        else no_scheduler_detected
            Scheduler-->>CLI: unknown
            CLI->>MPI: mpirun -np 2 <cmd> <cmd_flags>
            MPI->>App: start_local_ranks
            App-->>MPI: return_codes
            MPI-->>CLI: aggregate_status
        end
        CLI-->>User: exit_code
    ```

## Distributed Training Examples

--8<-- "../includes/example-table.md"


  [ex-test]: ../../examples/test.md "Example"
  [api-test]: ../../python/Code-Reference/examples/test.md "API Reference"
  [gh-test]: https://github.com/saforem2/ezpz/blob/main/src/ezpz/examples/test.py "GitHub Source"
  [ex-fsdp]: ../../examples/fsdp.md "Example"
  [api-fsdp]: ../../python/Code-Reference/examples/fsdp.md "API Reference"
  [gh-fsdp]: https://github.com/saforem2/ezpz/blob/main/src/ezpz/examples/fsdp.py "GitHub Source"
  [ex-vit]: ../../examples/vit.md "Example"
  [api-vit]: ../../python/Code-Reference/examples/vit.md "API Reference"
  [gh-vit]: https://github.com/saforem2/ezpz/blob/main/src/ezpz/examples/vit.py "GitHub Source"
  [ex-fsdp-tp]: ../../examples/fsdp-tp.md "Example"
  [api-fsdp-tp]: ../../python/Code-Reference/examples/fsdp_tp.md "API Reference"
  [gh-fsdp-tp]: https://github.com/saforem2/ezpz/blob/main/src/ezpz/examples/fsdp_tp.py "GitHub Source"
  [ex-diffusion]: ../../examples/diffusion.md "Example"
  [api-diffusion]: ../../python/Code-Reference/examples/diffusion.md "API Reference"
  [gh-diffusion]: https://github.com/saforem2/ezpz/blob/main/src/ezpz/examples/diffusion.py "GitHub Source"
  [ex-hf-trainer]: ../../examples/hf-trainer/index.md "Example"
  [api-hf-trainer]: ../../python/Code-Reference/examples/hf_trainer.md "API Reference"
  [gh-hf-trainer]: https://github.com/saforem2/ezpz/blob/main/src/ezpz/examples/hf_trainer.py "GitHub Source"

[^distributed-history]: The `ezpz.History` class automatically computes
    distributed statistics (min, max, mean, std. dev) across ranks for all
    recorded metrics.  
    **NOTE**: This is automatically disabled when
    `ezpz.get_world_size() >= 384` (e.g. >= {32, 96} {Aurora, Polaris} nodes)
    due to the additional overhead introduced (but can be manually enabled, if
    desired).
