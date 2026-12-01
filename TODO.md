# ezpz TODO

Tracked issues, improvements, and potential enhancements identified
from a full codebase review. **Last audited: 2026-12-01** (v0.38.0, `e2e5abb`). Specs live in
`docs/superpowers/specs/` (see [2026-11-01 roadmap/QOL+docs](docs/superpowers/specs/2026-11-01-roadmap-qol-docs-design.md)).

> **Queued — 2026-11-01 brainstorm** (12 items, grouped; see [design](docs/superpowers/specs/2026-11-01-roadmap-qol-docs-design.md) for rationale).
>
> **Quick wins 1–4 — Status: DONE**, all merged 2026-11-03: `ezpz status --watch` (PR #289); `profile.py` export-before-table, `RecursionError` guard, `--with-stack` off by default (PR #286, closed #272; #270 range annotations and #275 still open); PBS wrapper exit-status masking (PR #288, closed #246); CLI docs index + preflight fix (PR #287). Prune next audit.
>
> **Medium — spec, then branch** (3 plans landing on `main`):
> 5. `jobs.py` PBS-only (#4 TODO, issues for Sunspot/Perlmutter SLURM): unify behind `scheduler_for()` + `squeue` parser mirroring `qstat` JSON from #285. → `docs/superpowers/specs/*-jobs-slurm-*.md`
> 6. `ezpz doctor` polish: `ssh -O check` staleness, `ControlPersist` hint, `~/.ssh/config` User mismatch (the `sam`→`foremans` bug). → `docs/superpowers/specs/*-doctor-*.md`
> 7. `utils/__init__.py` grab-bag (#8) + `history.py` slim (#5/#11) via re-export shim → `docs/history.md` outline. → `docs/superpowers/specs/*-utils-history-*.md`
>
> **Deferred (stub in spec, not forgotten):** `fetch`/`logs --follow` over SSH multiplex, `yeet` uv-managed Python, DeepSpeed explicit wrapper, CI deselected tests. Tracked in design § "Deferred" for a future spec.

> **Prior audit — 2026-06-24.**

When updating: include a `Status: DONE` line + commit/PR ref when an
item ships, then prune in the next audit pass.

**Shipped between 2026-06-10 and 2026-06-24** (PRs #166, #167):

- Examples: unified `s/m/l/xl/xxl/xxxl` size ladder across all 5
  example modules targeting 100M → 10B params (#166).
- Examples: `agpt-2b` / `agpt-20b` presets in `fsdp_tp` reproducing
  torchtitan's `agpt_configs` registry exactly (#166).
- Examples: HF model loading via `--model owner/repo` in `fsdp_tp`,
  with auto-tokenizer-default and `--tp 1` coercion (#166).
- Examples: `--activation-checkpoint {none,block,full,selective}`
  flag in `fsdp_tp` with HF-aware delegation to
  `gradient_checkpointing_enable` (#166).
- Examples: `--compile` + `--compile-mode` across all 5 example
  modules; wrapped AFTER FSDP/TP/AC (#166).
- Examples: `_arg_provided` consolidated into
  `ezpz.examples._presets` so `--flag=value` overrides correctly
  beat presets across every example (#166).
- Distributed: per-rank `setup_torch` log gated on `local_rank=0`
  — was 96 lines per launch, now 1 per host (#166).
- Distributed: `get_tensor_parallel_rank` / `_world_size` return
  identity defaults when TP isn't initialised — fixed `--tp=1`
  crash in `fsdp_tp` (#166).
- Library: `ezpz.utils` no longer hard-imports torch/xarray/torchinfo
  at module top → `ezpz launch` works in torchless venvs
  (partially addresses item 2; #166).
- Library: `ezpz.__getattr__` now surfaces underlying ImportErrors
  instead of silently swallowing them (#166).
- Logging: HF `datasets` library's two-channel spam (Python logging
  + internal verbosity router) silenced in `silence_noisy_loggers`
  (#166).
- Models: `hidden_dim` + `rope_theta` added to `ezpz.models.llama
  .ModelArgs`; threaded through `TransformerBlock` and
  `precompute_freqs_cis` call sites including the defensive
  fallback (#166).
- Shell: `utils.sh` `log_message` now writes to stderr instead of
  stdout — fixes `ezpz_setup_uv_venv` producing literal directories
  named after log lines when output is captured via `$(...)`
  (#167).

---

## Shipped and pruned in the 2026-12-01 audit

- **§1 `dist.py` duality**: `src/ezpz/dist.py` is a 386-line
  re-export shim that warns on import. No live importer remains in
  `src/` or `tests/`; the only references are comments
  (`tests/test_property_based.py:9`, `src/ezpz/jobs.py:534`,
  `src/ezpz/__init__.py:128`). Deleting the shim breaks downstream
  callers; not tracked here.
- **§3 shell injection**: no `shell=True` or `os.system(` call left in
  `src/` (only a comment at `src/ezpz/pbs.py:672`). `0d27c51`, shipped
  in v0.38.0. `run_bash_command` still takes a caller-supplied string
  by design.
- **§7 duplicated code**: every listed case fixed in `0d27c51`
  (v0.38.0). DeepSpeed writers delegate to
  `write_deepspeed_zero_auto_config` (`src/ezpz/utils/__init__.py:1523`);
  `ForkedPdb` subclasses `DistributedPdb` (`:187`); `pbs.py:394`
  `_normalize_cpu_bind_value` delegates to `launch.py:381`;
  `cmd_exists` and `launch.command_exists` delegate to
  `configs.command_exists`; `_expand_slurm_nodelist` lives only in
  `distributed.py:2318`. New duplication found this audit is §20.
- **§9 concrete bugs**: all 5 verified fixed 2026-06-10.
- **§18 CI deselects**: `.github/workflows/pytest.yml` has no
  `--deselect` (comment at `:81`). `0d27c51`, shipped in v0.38.0. Last
  `main` CI run: 2041 passed, 32 skipped.

---

## 2. Module-Level Side Effects [HIGH, PARTIAL]

Several modules still execute work at import time:

- `src/ezpz/__init__.py:18-20`: hardcoded `socket.getfqdn().startswith("x3")`
  check eagerly imports `mpi4py` and `torch`. Brittle hostname
  coupling.
- `src/ezpz/jobs.py:18`: `RANK = get_rank()` at module scope.
- `src/ezpz/train.py:37,39`: `RANK = get_rank()`, `DEVICE = get_torch_device()`
  at module scope.

**Fixed** (no longer reproduces): `dist.py` eager wandb probe, the
unconditional `os.environ["COLORTERM"] = "truecolor"`. Also (2026-06,
PR #166) `ezpz.utils.__init__` no longer hard-imports
`torch`/`xarray`/`tqdm`/`torchinfo` at module top — each is wrapped
in `try/except ImportError` with a `None` fallback so the module
loads in torchless venvs. `ezpz.get_timestamp()` and other
torch-free helpers stay usable in environments that only run
`ezpz launch`. `ezpz.__getattr__` now also surfaces the underlying
ImportError when a submodule fails to load, so future regressions
of this shape are debuggable instead of silently raising "no
attribute".

**Resolution**: move remaining computations to function-local or
lazily-computed properties (still applies to `__init__.py:18-20`,
`jobs.py`, `train.py`).

---

## 4. `jobs.py` Is PBS-Only [MEDIUM, NOT FIXED]

Almost every function still raises or asserts when scheduler is
not PBS:

- `check_scheduler()` (`jobs.py:37`, raise at `:58`): `raise TypeError("{scheduler}
  not yet implemented!")`
- `get_jobenv()` (`jobs.py:115`, raise at `:153`): `raise ValueError("{scheduler} not
  yet implemented!")`
- `get_jobid()` (`jobs.py:80-83`): hardcodes `PBS_JOBID`.

(Line numbers re-verified 2026-12-01.)

SLURM has partial support in `slurm.py` and `launch.py`, but
`jobs.py` is a dead end for SLURM users.

**Resolution**: add SLURM support OR clearly document PBS-only
scope and rename to `pbs_jobs.py` to set expectations.

---

## 5. `history.py` Complexity [MEDIUM, MOSTLY NOT FIXED]

3039 lines (audit 2026-12-01; 2977 on 2026-06-10, 2600 originally). The
`History` class still mixes metric accumulation, plotting (plotext,
matplotlib, wandb), dataset serialization (xarray, h5py, netcdf),
timing, and logging.

- Unbounded memory growth (no windowing or flush-to-disk).
- Still 2 `shade=True` calls (deprecated seaborn API):
  `history.py:1948` and `:2326`.
- `_tplot_metric_group()` (`history.py:922`) and similar mega-functions
  still present.

**Resolution**: consider splitting metric accumulation from
plotting/serialization. Big refactor; deserves its own spec.

---

## 6. Heavy Hard Dependencies [MEDIUM, NOT FIXED]

For a library named "ezpz", the hard dependency list (per current
`pyproject.toml`) is heavy:

- `transformers>=4.50`: pulls hundreds of transitive deps. Only used
  in example scripts.
- `evaluate`: only used for HF training examples.
- `seaborn`: only used for plotting utilities.

(Audit 2026-12-01: `sh` is no longer a dependency or imported anywhere
in `src/`. `h5py` + `h5netcdf` were ADDED as hard deps in `0d27c51` so
`History.finalize()` can write netCDF in minimal installs.)

**Resolution**: move these to optional dependency groups (`[hf]`,
`[plot]`). Existing `[project.optional-dependencies]` has `vit`, `mpi`,
`hf`, `zephon`, `cli`, `torch`, `docs`, `dev` — drop the above 3 from
`dependencies` and add them to appropriate optional groups.

Care needed: anything in `src/ezpz/` (not just `examples/`) that
imports these would break for users who don't install the extra.
Audit imports first.

---

## 8. `utils/__init__.py` Is a Grab-Bag [LOW, NOT FIXED]

1610 lines (audit 2026-12-01) mixing Color/ANSI, debuggers,
timestamps, model summaries, GPU peak FLOPS, tensor conversion,
tarball creation, xarray/h5py I/O, and DeepSpeed config generation
(now one `write_deepspeed_zero_auto_config` at `:1523`).

**Resolution**: split DeepSpeed config helpers into a new
`ezpz.deepspeed` module (which doesn't exist yet — confirmed via
`ls src/ezpz/deepspeed* → no matches`).

---

## 10. Test Organization [LOW, PARTIAL]

Still present (audit 2026-06-10):

- `test_basic.py`, `test_simple_ezpz.py`, `test_ezpz.py`,
  `comprehensive_test.py` — overlapping scope
- `test_config.py` and `test_configs.py` coexist (different
  content, but the name collision is confusing)
- `test.py`, `test_test_dist_module.py` — odd names

**Fixed**: `simple_test.py` is gone.

**Resolution**: low priority. The PR #158 pytest CI workflow now
runs these every PR, so they're at least gated; consolidating is
cosmetic.

---

## 11. Tracker Improvements [MEDIUM, MIXED]

- **CSV fallback on backend failure**: when a backend (e.g.
  MLflow) fails during `__init__`, automatically add a CSV
  backend so metrics are always captured locally. Currently a
  backend failure means those metrics are only in JSONL and
  wandb (if enabled). NOT IMPLEMENTED.
- **TensorBoard backend**: add `TensorBoardBackend` using
  `torch.utils.tensorboard.SummaryWriter`. Straightforward
  (~50 lines), widely used, works offline. NOT IMPLEMENTED
  (no `TensorBoardBackend` class in `src/ezpz/tracker.py`).
- **AMSC MLflow server permissions**: shared MLflow server
  intermittently returns 403. Server-side, not ezpz code; worth
  documenting workarounds. Status: still happening per recent
  reports.

---

## 12. Log System: Auto-strip ANSI for Non-TTY Output [MEDIUM, PARTIAL]

`NO_COLOR` env honored (`log/__init__.py:220`, `log/config.py:50`,
`log/console.py:127`); `isatty()` checked in `log/console.py:142`.

But the global "log to a redirected file = no ANSI" behavior
isn't end-to-end automatic — some paths still emit colors when
piped. Audit + sweep needed.

---

## 13. Potential Enhancements [LOW]

- Configurable timeout with better error messaging for
  `init_process_group` failures / NCCL hangs.
  **Note**: PR #136 (v0.18.0) shipped `--timeout` for the launcher
  watchdog. The "better init_process_group error messages" sub-item
  is the remaining work.
- Extend `ezpz doctor` to verify GPU-to-GPU connectivity.
- Retry logic for `scontrol`/`qstat` (transient failures on loaded
  login nodes). **Partially done**: `qstat` retries via
  `_run_qstat_with_retry` (`pbs.py:83`). SLURM has none:
  `_run_slurm_command` (`slurm.py:25`) is a single attempt, and the
  `scontrol show job` slow path (`slurm.py:96`) goes through it.
- `cleanup()` that covers all backends (MPI finalize in all paths).

---

## 14. `bin/utils.sh` Cleanup [MEDIUM, MOSTLY DONE]

`utils.sh` is now ~3950 lines (grew with PBS/SLURM setup logic).

**Fixed** (2026-11-30, unreleased):

- **Dead-code logging wrappers** `log_info` / `log_warn` / `log_error`:
  deleted; nothing called them.
- **`EZPZ_LOG_LEVEL` is now honored as a threshold**: `_ezpz_log_rank`
  converts level names (DEBUG/INFO/WARN/ERROR/FATAL) to ranks and
  `log_message` drops messages below the configured threshold.
  Unrecognised values disable filtering (log everything) rather than
  silently swallowing diagnostics.
- **Dead zsh branches** removed (both commented-out blocks).
- **`ezpz_kill_mpi`** deprecated: now prints a pointer to
  `ezpz kill --all-nodes` and delegates when the CLI is available,
  otherwise returns 1. Docs index updated.
- **`ezpz_check_and_kill_if_running`** takes an optional port argument
  (default 29500) instead of a hardcoded literal.
- **Stale snapshot files** (`bin/utils-2025-12-12-093630.sh`,
  `bin/utils-2025-12-17-163108.sh`): confirmed already absent; nothing
  tracked them in git.

**Remaining**:

- **One file, ~3950 lines**: biggest architectural smell. Natural
  split points exist in the function-name prefixes:
  `_setup_python_*`, `_setup_conda_*`, `_save_*_env`,
  `_get_pbs_*` / `_get_slurm_*`. Split into ~5–6 sourced files.
  Real refactor with regression risk — deserves its own spec.

## 15. `wrap_model` Coverage of ZeRO Stages [LOW, NOT FIXED]

Today `wrap_model` (in `src/ezpz/distributed.py:1013`) covers DDP,
ZeRO-2 (`reshard_after_forward=False`), ZeRO-3 (`True`), and
HYBRID_SHARD (`int`), but not ZeRO-1 (shard optimizer states only).
No `shard-optim` entry in `FSDP_SHARDING_STRATEGIES`.

PyTorch FSDP doesn't have a native ZeRO-1 mode. Closest path:
`torch.distributed.optim.ZeroRedundancyOptimizer` wrapping a
DDP-wrapped model — params and grads stay replicated, optim state
gets sharded.

**Resolution sketch**: add a new value to `FSDP_SHARDING_STRATEGIES`
(e.g. `"shard-optim"`) that takes the DDP path in `wrap_model`,
expose a thin helper `wrap_optimizer_for_zero1(opt)` that wraps it
with `ZeroRedundancyOptimizer`. Document trade-offs in
`docs/guides/distributed-training.md`.

---

## 16. Explicit DeepSpeed Wrapper [LOW, NOT FIXED]

`ezpz` already has plumbing for DeepSpeed — `_init_deepspeed`
(`distributed.py:2193`), config builder
`write_deepspeed_zero_auto_config` (`utils/__init__.py:1523`), example scripts under
`examples/deepspeed/`. What's missing is a
`wrap_model_for_deepspeed(model, optimizer, zero_stage, ...)`
sibling to `wrap_model_for_ddp` / `wrap_model_for_fsdp2`. Verified
not yet present.

**Why a sibling, not a `wrap_model(use_deepspeed=True)` flag**:
`deepspeed.initialize(...)` returns `(engine, optimizer, _,
scheduler)` — a different API shape than the FSDP path which
returns just the wrapped model. A unifying wrapper would either
lie about the return type or force callers to handle two APIs.

**What to build**:

- `wrap_model_for_deepspeed(model, optimizer, *, zero_stage=2,
  config=None, ...) -> tuple[engine, optimizer, scheduler]`.
  Accepts either an explicit DS config dict or builds one from
  `get_deepspeed_config_json(stage=zero_stage, ...)`.
- Document in `docs/guides/distributed-training.md` next to the
  FSDP section, with a comparison table.
- Update the FSDP-vs-FSDP chart in the walkthrough to show the
  DeepSpeed equivalent of each stage.

---

## 17. `ezpz yeet` Should Handle uv-Managed Python [MEDIUM, NOT FIXED]

`uv venv` (default mode, no `--copies`) builds a venv whose
`bin/python3` is a symlink into uv's interpreter cache at
`~/.local/share/uv/python/cpython-X.Y.Z-.../`. The stdlib lives
in that cache directory, NOT inside the venv.

After `ezpz yeet`:

- The venv contents land in `/tmp/.venv/`.
- `bin/python3`'s symlink target still points at the home-FS cache.
- Every `import` of a stdlib module (asyncio, threading, json,
  selectors, etc.) hits `~/.local/share/uv/...` over the network FS.
- At 4k+ ranks, this becomes the same import-storm tax yeet was
  supposed to eliminate.

Documented as a user footgun in `docs/cli/yeet.md` ("Build your
venv against a Python that exists on every node"), but the proper
fix is for yeet itself to handle uv-managed Python.

**Resolution sketch**:

1. Detect when the venv's `pyvenv.cfg` `home =` points under
   `~/.local/share/uv/python/`.
2. In that case, also yeet the uv Python directory:
   `~/.local/share/uv/python/cpython-X.Y.Z-.../` →
   `/tmp/cpython-X.Y.Z-.../`.
3. After local copy, rewrite `pyvenv.cfg`'s `home =` line to
   point at the new `/tmp/` location.
4. Re-link `.venv/bin/python3` to `/tmp/cpython-.../bin/python3`.

About 50-80 lines of changes to `_patch_venv_paths_local` plus a
second broadcast pass for the Python directory. A `--include-python`
flag on the CLI would let users opt in explicitly while we shake
out edge cases (uv venvs that share an interpreter across multiple
environments).

---

## 19. IRI default output path + `--job-name` [LOW, IN REVIEW]

The IRI remote path's default output path was hard to read and
`--job-name` was not honoured. Status: in review, PR #311 (open as of
2026-12-01).

---

## 20. Failover helpers copy-pasted across machines [MEDIUM, NOT FIXED]

Status: OPEN (found in the 2026-12-01 audit).

Violates the AGENTS.md shared-helper rule.

- `_extract_shepherd_sig9` and `_extract_gloo_peer` are defined three
  times: `src/ezpz/failover/patterns/aurora.py:54,104`,
  `sunspot.py:54,116`, `polaris.py:162,179`. ASTs are identical once
  docstrings are dropped (checked 2026-12-01).
- `_strip_ansi` exists three times and has already drifted:
  `src/ezpz/examples/report.py:81` strips every CSI sequence
  (`\x1b\[[0-9;]*[a-zA-Z]`), while `src/ezpz/launch_autoretry.py:185`
  (used at `:671`) and `src/ezpz/examples/run_all.py:279` strip only SGR
  (`...m`). Cursor-movement codes survive the latter two.

**Resolution**: move the extractors to a shared
`failover/patterns/_common.py` and one `_strip_ansi` (full-CSI) to a
leaf module; add a parametrized test over every consumer.

---

## 21. Silent `except Exception: pass` in `distributed.py` [MEDIUM, NOT FIXED]

Status: OPEN (found in the 2026-12-01 audit).

Seven sites swallow errors with no log: `src/ezpz/distributed.py:860`
(`cleanup`, wandb), `:1147` and `:1159` (`get_hostname`), `:1401`
(timing wrapper, wandb), `:1471` (`verify_wandb`), `:1704`
(`setup_wandb`, job-id discovery via `get_active_jobid`), `:1884`
(`get_hostfile_with_fallback`, PBS nodefile discovery). The last two
make a wrong job id or hostfile undebuggable.

**Resolution**: `logger.debug(..., exc_info=True)` at each site; keep
the fallback behavior.

---

## 22. Optional-dependency tests and CI coverage [LOW, NOT FIXED]

Status: OPEN (found in the 2026-12-01 audit).

- `accelerate` is only in the `hf` extra; CI installs `--extra dev`
  (`.github/workflows/pytest.yml:54`), so the `importorskip("accelerate")`
  guard in `tests/test_hf_trainer_fsdp_tied.py:158` should skip in CI
  unless something pulls `accelerate` in transitively. Unverified: the
  CI run reports 32 skipped with no breakdown (`pytest -q`, no `-rs`).
- `rich-argparse` IS declared (`cli` and `dev` extras), so its 3
  `importorskip` tests run in CI and skip only in venvs without either
  extra.

**Resolution**: add `-rs` to the CI pytest call, and install `--extra hf`
(or a CPU-safe subset) in CI.

---

## 23. Copper stop on `qdel` is best-effort [LOW, KNOWN LIMITATION]

Status: OPEN (found in the 2026-12-01 audit).

`launch.py:963-1003`: on job deletion, `_stop_copper_once` runs
`stop_copper` (~20 s), but PBS `kill_delay` SIGKILLs the job first
(Aurora job 9146346). Documented in the code comment at
`launch.py:992`. A clean stop needs a longer `kill_delay` or a
scheduler epilogue.

---

## 24. Sirius untested this release cycle [LOW, OPEN]

Status: OPEN (found in the 2026-12-01 audit).

Not validated for v0.38.0: SSH to Sirius was refused. Re-run
`ezpz test` there when access returns.
