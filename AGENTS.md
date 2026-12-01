# AGENTS.md

Guidance for AI coding assistants (and humans) working in this repo.

> [!IMPORTANT]
> **Running anything on an HPC system (Aurora, Sunspot, Polaris,
> Perlmutter)? Use `/ezpz` (`.agent/skills/ezpz/SKILL.md`) FIRST.**
>
> Job submission, environment setup, and — more importantly — the
> failure modes that silently produce *wrong results* rather than
> errors: batch-shell `MODULEPATH` no-ops, non-editable installs that
> shadow your working tree, exit codes that misreport a successful run,
> and collectives that vanish from a probe after a torch rename.

## Dev environment tips

- Use `source <(curl -LsSf https://ezpz.cool/utils.sh) && ezpz_setup_env` to
  setup the development environment.
- `ezpz doctor` can be used to verify the functionality of the environment.
- On a cluster, submit with `ezpz submit` and launch with `ezpz launch` —
  never hand-rolled `qsub`/`sbatch` scripts or bare `mpiexec`. `ezpz launch`
  computes the hostfile, rank counts and `--cpu-bind` map; bare `mpiexec`
  supplies no CPU binding at all. `ezpz submit --dry-run` prints the
  generated script without submitting. See `/ezpz` (`.agent/skills/ezpz/SKILL.md`).
- `ezpz test` can be used as a distributed PyTorch smoke test to verify:

  1. `ezpz` installed correctly
  2. functionality of distributed PyTorch with MPI

- When running Python directly during development, prefer the project venv:
  `.venv/bin/python` (so you get the editable install + pinned deps).

## Repo management

- Use `uv` for dependency management, falling back to `pip` ONLY when `uv`
  breaks (or gives unexpected behavior).
- Build backend is `hatchling`; the version lives in
  `src/ezpz/__about__.py`.

## Development dependencies

- Use `ruff` for linting/formatting.
- Use `ty` for type checking.
- Use `pytest` for testing — run via `.venv/bin/pytest`.

## Documentation

- Use Google-style docstrings consistently across the codebase.
- **The docs site is built with `zensical`, NOT `mkdocs`.** The config is
  `zensical.toml` (TOML format). `mkdocs.yml` no longer exists — do not
  recreate it. Nav entries use TOML inline-table syntax:
  `{ "Label" = "path.md" }`. Serve locally with `zensical serve`.
- Update docs in the **same change** as the code they describe — don't
  leave doc updates for a follow-up. Each example page has a
  "Common modifications" section; new CLI flags / presets belong there.
- Doc code is pulled from source via pymdownx snippet includes that
  reference **named sections**, not line ranges: the source carries
  `# --8<-- [start:name]` / `# --8<-- [end:name]` comment markers and the
  page uses `--8<-- "src/ezpz/examples/fsdp.py:name"`. Editing inside a
  marked block (e.g. adding a `MODEL_PRESETS` entry) needs no doc change;
  moving, renaming, or deleting a block means moving its markers too.
  Don't add `path:start:end` includes of `src/ezpz/examples` —
  `tests/test_docs_snippets.py` rejects them and checks every section
  exists. Example-page command lines are checked against each module's
  parser by `tests/test_docs_example_flags.py`.

## Commits & PRs

- Break changes into logical, atomic commits with descriptive messages.
  Never lump unrelated changes into one commit.
- Follow the existing commit style: `type(scope): message`
  (e.g. `fix(history): ...`, `feat(examples): ...`, `chore(todo): ...`).
- **Never merge a PR with unresolved review comments.** Before merging, fetch `gh api repos/saforem2/ezpz/pulls/<N>/comments` (inline threads) and `gh pr view <N> --json comments,reviews` (conversation threads). Verify every inline thread is `isResolved` via the GraphQL `reviewThreads` query (or replied + resolved in the UI). Address each finding with a code change or a written justification, and re-request review if needed. A green CI alone does not clear a review (see PR #280 / review `5588767600`: `micromamba activate` P2 at `src/ezpz/bin/utils.sh:1026` — swallowed failure).
- **Every PR needs a `release:` label before merge**: one of
  `release:patch`, `release:minor`, `release:major`, or `release:skip`.
  There is no default-to-patch — pick deliberately. Merging triggers
  `.github/workflows/release-on-merge.yml`, which releases **everything
  merged since the last `v*` tag** at the **highest** bump among those PRs'
  labels: it bumps the version (via `hatch version`), appends a
  `CHANGELOG.md` entry, tags, and cuts a GitHub release. A range that is all
  `release:skip` releases nothing. Any PR in the range with no release
  label, or with two bump labels, fails the run before anything is pushed —
  label it and re-run the job. Two PRs merged in quick succession therefore
  ship as one release; the later PR's run sees its merge commit already
  tagged and exits (a re-run after a partial failure resumes instead of
  bumping again).
- **Merge with a merge commit, not squash.** `release-on-merge.yml` builds
  the changelog + release notes from `git log --pretty=%s {prev_tag}..HEAD`
  — i.e. *every* commit in the range. A merge commit preserves each
  branch commit as its own release-note bullet; a squash collapses the
  whole PR to one line. Keep branch commits atomic and well-titled
  (`type(scope): message`) so each becomes a clean bullet. (Trade-off: the
  `Merge pull request #NN …` line also appears as a bullet — acceptable
  noise for the per-change detail.)

## Module structure

- `src/ezpz/distributed.py` — canonical distributed-training module
  (rank/topology/device/lifecycle/collectives/model-wrapping).
- `src/ezpz/dist.py` — **deprecated** thin re-export shim; new code should
  import from `distributed.py`.
- `src/ezpz/history.py` — metric tracking (`History` class); large + complex.
- `src/ezpz/launch.py` — scheduler-aware launcher (PBS/SLURM/mpirun). Must
  work WITHOUT torch installed (it only orchestrates `mpiexec`); don't add
  torch-importing code to its import path.
- `src/ezpz/cli/` — `ezpz <subcommand>` entry points + argparse (`flags.py`).
- `src/ezpz/examples/` — runnable training examples. Shared helpers live in
  `src/ezpz/examples/_presets.py` (see below).

## Examples: model-size presets

All 5 training examples (`test`, `fsdp`, `vit`, `diffusion`, `fsdp_tp`)
expose a unified `--model` size ladder:

| Preset | Target params | Notes |
|---|---|---|
| `debug` | sub-MB | laptop-runnable smoke test |
| `s` / `small` | ~100M | |
| `m` / `medium` | ~250M | |
| `l` / `large` | ~500M | |
| `xl` | ~1B | |
| `xxl` | ~5B | |
| `xxxl` | ~10B | architectural ceiling for most archs |

- Short names (`s/m/l/xl/xxl/xxxl`) are canonical; long forms
  (`small`/`xlarge`/`extra-large`/etc) are aliases in each module's
  `MODEL_ALIASES`.
- `fsdp_tp` additionally exposes `agpt-2b` / `agpt-20b` (verbatim from
  torchtitan's `agpt_configs`) and accepts HF repo ids via
  `--model owner/repo`.
- When changing a preset, keep the analytic param count within ±40% of
  its target — `tests/test_example_size_targets.py` enforces this.
- Adding/renaming an alias means updating ALL 5 modules' `MODEL_ALIASES`
  in the same change; `tests/test_example_model_sizes.py` pins parity.

## Conventions for cross-file helpers

- If a helper is used by more than one example, put it in a shared leaf
  module (e.g. `ezpz.examples._presets`) and import it everywhere — do NOT
  copy-paste. Copy-pasted helpers drift: a fix in one copy silently leaves
  the others broken. Back this with a parametrized regression test that
  exercises every consumer.
- When a circular import blocks extraction (e.g. `cli/flags.py` is imported
  by `examples/test.py`, so it can't import back), keep the duplicated
  constant but add a drift-pinning test that asserts the two stay in sync
  (see `tests/test_cli_flags_model_choices_in_sync.py`).

## Logging at scale

- Per-rank log lines should be gated to `local_rank == 0` (one line per
  host) — a 96-rank job printing from every rank is unreadable. The
  `setup_torch` summary follows this; new per-rank logs should too.
- Noisy third-party libraries (`transformers`, `datasets`, `huggingface_hub`,
  ...) are quieted via `ezpz.silence_noisy_loggers()`. Note `datasets` and
  `transformers` emit through TWO channels — Python `logging` AND their own
  internal verbosity routers — so both must be silenced.

## Tracked work

- `TODO.md` at the repo root is the tracked-issues list (sectioned,
  numbered, with `Status:` flags). Update it when shipping an item: add a
  `Status: DONE` line + commit/PR ref, then prune in the next audit pass.
