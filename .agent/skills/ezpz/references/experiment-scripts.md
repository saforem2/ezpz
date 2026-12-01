# Writing an experiment script

Rules that come from real misreadings, not style preference. Most were
learned during the #252 measurement campaigns (FSDP + TP>1 hangs on
XPU). Linked from `../SKILL.md`.

- **Always launch with `ezpz launch`, never bare `mpiexec`.** Canonical
  rule and example: `SKILL.md` → "Launch". For experiments specifically:
  a bare `mpiexec` supplies no CPU binding, so ranks land wherever the OS
  puts them — a confound for a timing-sensitive, nondeterministic hang,
  and an entire #252 campaign ran that way before anyone noticed.
  `ezpz launch --timeout N` is an **idle-output** watchdog (SIGTERM, exit
  124 after N s with no stdout/stderr), not a wall-clock limit — a run
  that keeps printing can go forever. It catches silent collective hangs;
  for a fixed per-arm budget keep `timeout(1)` around the launch, and
  reap ranks afterwards (below), since `timeout` kills only the launcher. Bare `mpiexec` is defensible
  only for non-training fan-out (unpacking a venv one-per-node, reaping
  ranks — see below) where there is no rank topology to compute; say so
  in a comment.
- **Reproduce a reference by copying its argv, not approximating it.**
  A run's own log prints the full command (`ezpz launch` logs
  `cmd_to_launch:`). Retyping the flags you think matter drops the ones
  you did not know about: omitting `--hf-assets-path` killed every rank
  with `FileNotFoundError: Tokenizer path './assets/hf/gemma-7b'`, and
  the "reference" being reproduced had also run only 5 steps against the
  240 it was being compared to.
- **Capture `$?` before any pipe.** `cmd | tail -60` then
  `echo "exit=$?"` reports *tail's* status, so a command that never
  started records `exit=0` — this turned a benchmark that died on its
  first line into a clean pass (Polaris job 7665390). Likewise `| head`
  SIGPIPEs `tee` and clobbers `PIPESTATUS`, which once reported `rc=1`
  for a run that trained fine. Redirect to a file, save `rc`, *then*
  tail:

  ```bash
  # `if`, not a bare call: under `set -e` a nonzero exit kills the shell
  # BEFORE `rc=$?` runs -- losing the status in exactly the failing case
  # you wanted to diagnose. Verified: `set -e; false; rc=$?` never
  # reaches the assignment.
  if timeout 900 python3 -c "from ezpz.cli import main; main()" \
          benchmark --model=small >"${W}/bench.log" 2>&1; then
      rc=0
  else
      rc=$?                  # captured BEFORE any pipe, and survives set -e
  fi
  tail -70 "${W}/bench.log"
  echo "benchmark exit=${rc}"
  ```

  `set -o pipefail` also fixes the `| tail` case (`ezpz submit` emits it
  by default; `--no-strict` drops only `-e`, keeping `pipefail`). Saving `rc` off an unpiped command
  is the belt-and-braces version: it survives someone later dropping
  `pipefail`.
- **Never classify a run by exit code.** A cell can exit `rc=1` having
  trained all 20 iterations (teardown failure), and hanging cells exit
  124 *or* 134. Classify on evidence: a watchdog line means HANG,
  reaching the plotting stage means TRAINED.
- **Classify only after the job reaches state `F`** — the `.o` file is
  written during the run (`SKILL.md` → "Status / fetch / logs").
- **Do not gate on an `iter=` marker** — `fsdp_tp` runs do not emit one,
  and requiring it once labelled a clean 173 s pass INDETERMINATE.
- **Have a third verdict.** A crash, OOM, or bad environment is
  `INDETERMINATE` — it is *not* evidence for either arm. Print
  `(log is EMPTY)` when a cell produced no output, so the next reader
  knows the launch never started.
- **Assert the code under test by behaviour, not by name.** Checking an
  env var passes vacuously against a checkout that predates it — one
  job silently measured the opposite experimental arm that way. Import
  the function and assert what it returns.
- **Run the control in the same allocation** as the arm it controls, so
  a difference cannot be node or topology luck.
- **`timeout` kills the launcher, not the ranks.** MPI ranks survive it
  as orphans and keep holding accelerators. A later trial in the same job
  then starts on a contended node and hangs before iteration 1 — which
  looks exactly like the bug under test. Observed in job 8872503: 13
  orphaned torchtitan ranks plus 17 `fsdp_tp` ranks alive on a 12-tile
  node, 25 minutes after their `timeout 600` fired, and both trials of
  that job were void. Reap after **every** arm and assert clean before
  the next:

  ```bash
  RANK_PAT='[e]zpz\.examples\.fsdp_tp|[t]orchtitan\.experiments'
  reap()  { mpiexec -n "$NNODES" -ppn 1 bash -c "pkill -f '$RANK_PAT'; sleep 3; pkill -9 -f '$RANK_PAT'; exit 0" >/dev/null 2>&1; }
  count() { mpiexec -n "$NNODES" -ppn 1 bash -c "pgrep -cf '$RANK_PAT' || echo 0" 2>/dev/null | awk '{t+=$1} END {print t+0}'; }
  ```

  The **bracket form is load-bearing**: with a plain pattern, `pgrep -f`
  matches the counter's own `bash -c` argv and reports stragglers on a
  freshly-reaped node, so every trial is discarded as dirty. Abort the
  job if `count` is non-zero right after a reap — a gate that always
  trips is worse than no gate.
- **Zero iterations is two different outcomes.** A launch failure (dies
  in seconds) and a hang before the first iteration (runs the whole
  budget) both produce no `iter=` line. Scoring them alike turns a real
  hang into "NO-PROGRESS" and hides it. Discriminate on **elapsed time**
  against the budget, not on the iteration count alone.
- **A cache key includes the run config.** `--training.steps` feeds
  torchtitan's blendcorpus index hash, so an index warmed at 2 steps does
  not serve a 240-step run and 24 ranks then race to build the missing
  one — `FileNotFoundError` on a file that exists moments later. Warm the
  cache with the **exact** config the trials use, once, before measuring.
- **`date -d` is GNU-only.** It fails silently on macOS/BSD, so a
  `last_epoch=$(date -d "$ts" +%s 2>/dev/null || echo "$now")` fallback
  makes quiet-time zero and the STALLED branch unreachable — every hang
  reads as "still running". Try `date -j -f "%Y-%m-%d %H:%M:%S"` as well
  and emit `UNKNOWN-TIME` if both fail, rather than defaulting.
- **Test the classifier against recorded logs before trusting a run.**
  Feed it one known-hung and one known-completed log and check it says
  so. Six harness defects in a single measurement campaign each produced
  plausible output; three nearly became reported findings.
- **Batch campaigns on `debug` need a feeder** (one queued job per user
  on Aurora/Polaris) — see `SKILL.md` → "Gotchas". The same section
  covers `ls glob | wc -l` under strict mode, which aborts a harness
  when a glob matches nothing.
