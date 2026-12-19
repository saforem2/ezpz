# Train Transformer with FSDP and TP on HF Datasets

Use this example when your model is large enough that FSDP alone isn't
sufficient — 2D parallelism combines tensor parallelism (splitting individual
layers across GPUs within a node) with FSDP (sharding parameters across
nodes). This is the approach for training very large transformer models where
both memory and communication efficiency matter.

!!! note "FSDP2 (`fully_shard`)"

    This example uses **FSDP2** — each module group (embedding, every
    `TransformerBlock`, `[norm, output]`, then the root) is sharded
    independently with `fully_shard`. Per-module sharding keeps backward
    memory bounded — in particular for the 256K-vocab embedding + output
    projection — where FSDP1's single flat-parameter wrap OOM'd at long
    sequence length. Tensor parallelism is only applied when `--tp > 1`
    (at `--tp 1` the model stays in plain tensors, no SequenceParallel
    overhead). The first-step logits debug probe is gated behind
    `EZPZ_TRACK_LOGITS=1` (off by default — it allocates a full-logits
    tensor that can itself OOM a large-vocab run).

!!! info "Key API Functions"

    - [`setup_torch()`][ezpz.distributed.setup_torch] — Initialize distributed training
    - [`wrap_model()`][ezpz.distributed.wrap_model] — Wrap model for FSDP
    - [`ezpz.tp`](../python/Code-Reference/tp/index.md) — Tensor parallelism utilities

See:

- 📘 [examples/FSDP TP](../python/Code-Reference/examples/fsdp_tp.md)
- 🐍 [src/ezpz/examples/fsdp_tp.py](https://github.com/saforem2/ezpz/blob/main/src/ezpz/examples/fsdp_tp.py)

```bash
ezpz launch python3 -m ezpz.examples.fsdp_tp \
    --tp=2 \
    --epochs=1 \
    --batch-size=2 \
    --dataset=eliplutchok/fineweb-small-sample \
```

## Common modifications

- **Pick a model size** — pass `--model {debug,s,m,l,xl,xxl,xxxl}`. Each
  short-name size also accepts long-form aliases (`small`/`medium`/`large`/
  `xlarge`/`extra-large`/etc). Shared size ladder across all 5 example
  modules:

  | Preset | Llama-arch (vocab=32k) |
  |---|---|
  | `debug` | ~10K (laptop smoke test) |
  | `s` (small) | **~125M** |
  | `m` (medium) | **~246M** |
  | `l` (large) | **~495M** |
  | `xl` | **~1.21B** (Llama-1.5B-ish) |
  | `xxl` | **~5.93B** (Llama-7B-ish) |
  | `xxxl` | **~11.34B** (Llama-13B-ish) |

  > **Breaking change**: `--model small` now resolves to ~125M (was a
  > toy ~6M). Use `--model debug` for laptop-runnable smoke tests.

- **AuroraGPT presets** — `--model agpt-2b` or `--model agpt-20b` reproduce
  torchtitan's `agpt_configs` registry exactly (`dim`, `n_layers`, `n_heads`,
  `n_kv_heads`, `vocab_size`, `hidden_dim`, `rope_theta` all match). Useful
  for A/B'ing against a torchtitan agpt run on identical architecture.
  See the [Pre-Training AuroraGPT on Intel XPUs paper](
  https://www.computer.org/csdl/proceedings-article/sc-w/2026/122100a636/2lkuEi9dZFS).
  Aliases: `agpt2b`, `agpt_2b`, `AGPT-2B` (and 20b counterparts).
- **Load a HuggingFace model** — pass any `--model owner/repo` (e.g.
  `--model meta-llama/Llama-3.2-1B`). The `/` is the sentinel — anything
  with one is treated as a HF repo id, pulled via `AutoModelForCausalLM`,
  and wrapped with FSDP. `--tokenizer_name` auto-defaults to the same repo.
  **Note**: HF mode forces `--tp 1` (the TP plan is hardcoded to ezpz's own
  Transformer module names; doesn't apply to HF's `LlamaDecoderLayer`). See
  [HuggingFace models](#huggingface-models) for details.
- **HSDP (replicate + shard)** — split the data-parallel dim into a
  replicate × shard mesh with `--dp-replicate` / `--dp-shard`. Weights are
  **replicated** across `dp_replicate` groups and **sharded** within each
  `dp_shard` group — e.g. shard within a node, replicate across nodes to
  cut inter-node all-gather traffic:

  ```bash
  # 16 ranks: shard within groups of 4, replicate across 4 groups (tp=1)
  ezpz launch python3 -m ezpz.examples.fsdp_tp \
    --model agpt-2b --dp-replicate 4 --dp-shard 4 --tp 1
  ```

  Constraint: `dp_replicate * dp_shard * tp == WORLD_SIZE`. Defaults
  (`--dp-replicate 1 --dp-shard -1`) give a single flat sharded dp dim
  (pure FSDP), identical to the pre-HSDP behavior — `--dp-shard -1` means
  "use all remaining ranks" = `WORLD_SIZE / (dp_replicate * tp)`. Mirrors
  torchtitan's `data_parallel_replicate_degree` / `data_parallel_shard_degree`.
  (The legacy `--sharding-strategy hybrid_shard*` names have been **removed**
  — they now hard-error. Use `--dp-replicate` / `--dp-shard` for HSDP.)

- **Activation checkpointing** — `--ac {none,block,full,selective}` (or
  `--activation-checkpoint`) trades compute for memory during training.
  `block`/`full` wraps each TransformerBlock (~30-40 pct activation-memory
  reduction, ~20 pct throughput hit); matches torchtitan's default for
  agpt-2b/agpt-20b. See [Activation checkpointing](#activation-checkpointing).
- **Compile with torch.compile** — pass `--compile` to compile each
  TransformerBlock after the FSDP/TP wrap. Tune the mode with
  `--compile-mode {default,reduce-overhead,max-autotune}` (default: `default`).
  Use `reduce-overhead` for cudagraphs on small models / large batches;
  `max-autotune` for the slowest startup / fastest steady-state. See
  [torch.compile](#torchcompile) for the per-block rationale and the
  `--tp`/`--ac`/`--compile` interaction caveat.
- **Cross-entropy implementation** —
  `--loss-impl {eager,chunked,chunked-backward,compiled,fused-linear,loss-parallel}`
  (default `eager`). At a large vocab (agpt's 256K) and long sequence, eager
  `F.cross_entropy` materializes a multi-GB `(B·T, vocab)` fp32 logits +
  gradient transient in backward that OOMs even when the model fits. The
  large-vocab output path is *the* memory bottleneck; pick by need (numbers
  measured on agpt-2b, tp=1, bs=2, seq=8192):
    - `eager` — full logits; OOMs at this scale. Small vocab/seq only.
    - `chunked` — chunks the **forward** only (`--loss-chunk-size`); does
      **not** bound backward, still OOMs at large vocab. Rarely useful.
    - `chunked-backward` — custom autograd Function that also bounds the
      backward **graph** (recomputes each chunk's grad), saving ~one full
      logits buffer vs eager. General + model-agnostic: works for **HF
      models** (where `fused-linear` can't) and needs **no `torch.compile`** —
      good at *moderate* vocab/seq or when compile is unavailable. Still holds
      two logit-sized buffers, so it does **not** fix the very-large-vocab OOM
      (use `fused-linear`/`compiled` there).
    - `compiled` — `torch.compile` fuses log-softmax + NLL + backward so the
      full transient never materializes (torchtitan's approach). Fits
      (~45 GiB) and is the **fastest that fits** (~28% MFU). Best default
      when it fits + compile works.
    - `fused-linear` — runs the output projection per row-chunk so the full
      `(B·T, vocab)` logits/grad are **never built** (Liger/Cut-CE style);
      bounds **both** the row and vocab dims. **Lowest memory** (~32 GiB,
      below compiled) at ~24% MFU — trade a little speed for headroom (bigger
      batch/seq). ezpz `Transformer` + tp=1 only (HF / tp>1 fall back to
      compiled).
    - `loss-parallel` — vocab-parallel CE sharding the vocab across TP ranks
      (each holds `vocab/tp`) via TP all-reduces. Bounds the **vocab** dim;
      only helps at tp>1 (falls back to eager at tp=1). At tp>1 it is also the
      **only correct path** (plain CE hits a Tensor/DTensor mismatch on the
      replicated logits). ~23 GiB/rank, ~34% MFU at tp=2.

  See [Matching torchtitan](#matching-torchtitan).

- **Activation-memory budget** — `--act-mem-budget <float>` (default `1.0`,
  only active with `--compile`). Sets
  `torch._functorch.config.activation_memory_budget`: `1.0` saves every
  activation, lower values let the inductor partitioner recompute a fraction
  in backward to cut peak memory. This is the knob that lets larger batches
  fit. See [Matching torchtitan](#matching-torchtitan).

- **Profile** — `--profile` (plus the shared `--pytorch-profiler-*`
  schedule flags; see [PyTorch Profiler](profiler.md)). At `--tp` > 1 it
  does not work everywhere
  ([#275](https://github.com/saforem2/ezpz/issues/275)):
    - **Stack traces are off by default** on every device.
      `--with-stack` turns them on.
    - **Aurora / XPU**: works with the default. With `--with-stack`,
      FSDP2 + TP stacks make `key_averages()` raise `RecursionError`
      and no trace is written.
    - **Perlmutter**: `--profile` **hangs** until the job is killed, with
      or without the fast transport. Do not profile `fsdp_tp` at
      `--tp` > 1 there until #275 is resolved. The failing runs recorded
      stacks, so whether `--no-with-stack` helps is untested.
    - **Polaris**: works, even with `--with-stack`.

> Note: combining `--compile` with `--ac` on HuggingFace models can trigger a
> `CheckpointError: tensor count mismatch` due to HF's DynamicCache. Drop one
> if you hit it.

## Source

<details closed><summary><code>src/ezpz/examples/fsdp_tp.py</code></summary>

```python title="src/ezpz/examples/fsdp_tp.py"
--8<-- "src/ezpz/examples/fsdp_tp.py"
```

</details>

## Code Walkthrough


<details closed markdown><summary><strong>Module Docstring: Parallel Layout</strong></summary>

The file opens with a docstring describing the 2D parallelism layout --
TP (tensor parallel) within each host, FSDP (data parallel) across hosts.

```python title="src/ezpz/examples/fsdp_tp.py" linenums="1"
"""
ezpz/examples/fsdp_tp.py

2D tensor/sequence parallel + FSDP training demo on a Llama-style model.

Sam Foreman
2025-09-08

Modified from:
<https://pytorch.org/tutorials/intermediate/TP_tutorial.html>


This is the script to test 2D Parallel which combines Tensor/Sequence
parallel with Fully Sharded Data Parallel (TP/SP + FSDP) on a example
Llama2 model. We show an E2E working flow from forward, backward
and optimization.

We enabled Fully Sharded Data Parallel + Tensor Parallel in
separate parallel dimensions:
    Data Parallel ("dp") across hosts
    Tensor Parallel ("tp") within each host

We use a simple diagram to illustrate below:

+-----.-----+-----+-----+
|  0  |  1  |  2  |  3  |
|     |     |     |     |
+-----+-----+-----+-----+
|  4  |  5  |  6  |  7  |
|     |     |     |     |
+-----+-----+-----+-----+
|  8  |  9  | 10  | 11  |
|     |     |     |     |
+-----+-----+-----+-----+


+----------+        +------------+       +----------+       +------------+
| Host 1   |        | Host 2     |       |          |       |  Host N    |
| 8 GPUs   |        | 8 GPUs     |       |          |       |  8 GPUs    |
|          |        |            |       |    ...   |       |            |
| (TP)     |        | (TP)       |       |          |       |  (TP)      |
|[0,1,..,7]|        | [8,9..,15] |       |          |       | [8N-8,8N-7 |
|          |        |            |       |          |       |  .., 8N-1] |
|          |        |            |       |          |       |            |
+----------+        +------------+       +----------+       +------------+

- FSDP:

  [0, 8, ..., 8N-8],
  [1, 9, ..., 8N-7],
  ...,
  [7, 15, ..., 8N-1]
"""
```

</details>

<details closed markdown><summary><strong>Imports</strong></summary>

Standard library, PyTorch, and `ezpz` imports. The key distributed
primitives -- `DeviceMesh`, `FSDP`, and `parallelize_module` -- are
all pulled in here.

```python title="src/ezpz/examples/fsdp_tp.py"
--8<-- "src/ezpz/examples/fsdp_tp.py:imports"
```

A logger is set up and W&B is optionally imported.

```python title="src/ezpz/examples/fsdp_tp.py"
--8<-- "src/ezpz/examples/fsdp_tp.py:logger_wandb"
```

</details>

<details closed markdown><summary><strong>Model Presets</strong></summary>

`MODEL_PRESETS` defines canned configurations that override default CLI
values for quick experimentation:

- Toy / smoke-test sizes: `debug`, `small`, `medium`, `large`.
- Production-scale sizes: `xl`, `xxl`, `xxxl` — chosen to map roughly to
  Llama-1.5B / Llama-7B / Llama-13B (`dim 2048/4096/5120`,
  `n_layers 24/32/40`, `n_heads 32/32/40`, `n_kv_heads 8`).
- **AuroraGPT (agpt) sizes**: `agpt-2b`, `agpt-20b` — verbatim from
  torchtitan's `agpt_configs` registry. agpt-2b is
  `dim=2048, n_layers=12, n_heads=16, n_kv_heads=4, vocab_size=256128, hidden_dim=11008, rope_theta=50000`.
  agpt-20b is `dim=5120, n_layers=64, n_heads=40, n_kv_heads=8, vocab_size=256128, hidden_dim=14336, rope_theta=500000`.
  These exist so an ezpz `fsdp_tp` run can be A/B'd against a torchtitan
  agpt run on the same architecture.

Each `xN` size also accepts long-form aliases via `MODEL_ALIASES`
(`xlarge` / `extra-large` → `xl`, `xxlarge` / `extra-extra-large` →
`xxl`, `xxxlarge` / `extra-extra-extra-large` → `xxxl`), so spelling
them out works too. agpt presets accept the natural variants
`agpt2b` / `agpt_2b` / `AGPT-2B` (and the 20b counterparts).

### HuggingFace models

`--model` also accepts a HuggingFace repo id whenever the value contains
a `/`:

```bash
ezpz launch python3 -m ezpz.examples.fsdp_tp --model meta-llama/Llama-3.2-1B
```

The HF path:

- Pulls both the architecture (config) AND the pretrained weights via
  `AutoModelForCausalLM.from_pretrained(...)`.
- Auto-defaults `--tokenizer_name` to the same repo id (override with
  `--tokenizer_name <other>` if you want a different one).
- Reads `$HF_TOKEN` / `$HUGGING_FACE_HUB_TOKEN` for gated repos; you can
  also `huggingface-cli login` once and skip the env var.
- **Forces `--tp 1`** (FSDP-only). The existing TP `parallelize()` plan is
  hardcoded to ezpz's own `TransformerBlock` module names (`attention.wq`,
  `feed_forward.w1`, etc.) and won't apply cleanly to HF's
  `LlamaDecoderLayer` / `GemmaDecoderLayer` / etc. The example logs a
  warning if you pass `--tp > 1` along with a HF model.
- Wraps the model with FSDP2: each block in the HF model's own decoder
  `ModuleList` gets its own `fully_shard` unit, then the root — so each
  decoder layer is sharded independently.

### Activation checkpointing

Pass `--activation-checkpoint` (alias `--ac`) to trade compute for
memory during training:

```bash
ezpz launch python3 -m ezpz.examples.fsdp_tp --model agpt-2b --ac block
```

Modes:

- **`none`** (default) — keeps all forward activations in memory.
  Lowest latency, highest memory.
- **`block`** (alias: **`full`**) — wraps each TransformerBlock with
  the compile-aware `checkpoint_wrapper`
  (`torch.distributed.algorithms._checkpoint.checkpoint_wrapper`). The
  block re-runs its forward during backward instead of caching
  intermediate activations. Typical **30-40% activation-memory reduction**,
  **~20% throughput hit**. Matches torchtitan's default for
  agpt-2b / agpt-20b. `--ac full` is accepted as a compatibility
  alias with torchtitan's CLI.
- **`selective`** — checkpoints only the attention computation
  inside each block. Smaller memory savings (~15-20%), smaller
  throughput hit (~10%). Less robust than `block` for arbitrary
  architectures.

Under FSDP2, AC is applied to each block **before** `fully_shard` (the
checkpoint wrapper lives inside the FSDP2 unit) — this is torchtitan's
ordering. (This is the reverse of the FSDP1 order, where AC wrapped the
already-sharded module.)

Caveat: AC only helps with **training-time** activation memory. It
will NOT fix init-time OOMs (every rank holds the full unsharded
model momentarily during `model.to(device)` before FSDP shards). If
the model OOMs during init, raise `--tp` (halves per-rank weight
memory for each doubling) or use a smaller preset.

```python title="src/ezpz/examples/fsdp_tp.py"
--8<-- "src/ezpz/examples/fsdp_tp.py:model_presets"
```

</details>

<details closed markdown><summary><strong>Reshard-after-forward policy</strong></summary>

`--reshard-after-forward {always,never}` (and its shorthand
`--no-reshard-after-forward`) map directly to FSDP2's `reshard_after_forward`
bool: `always` -> `True` (ZeRO-3: reshard params after forward — lowest
memory, re-all-gathers params in backward), `never` -> `False` (ZeRO-2: keep
params gathered after forward — more memory, skips the backward all-gather).
Bare `--reshard-after-forward` == `always` (the default);
`--no-reshard-after-forward` == `never`.

The legacy `--sharding-strategy` flag is a deprecated hidden alias (kept so
existing scripts don't break, but suppressed from `--help`): `full_shard`
maps to `always`, `shard_grad_op`/`no_shard` map to `never` (with a
deprecation warning). The `hybrid_shard`/`hybrid_shard_zero2` names have been
removed and now hard-error — use `--dp-replicate` / `--dp-shard` for HSDP.

```python title="src/ezpz/examples/fsdp_tp.py"
--8<-- "src/ezpz/examples/fsdp_tp.py:reshard_policy"
```

</details>

<details closed markdown><summary><strong>Sequence Parallel Label Slicing</strong></summary>

When sequence parallelism is active, each TP rank only sees a slice of
the sequence dimension. This helper narrows the label tensor to match
the local shard so `cross_entropy` computes the correct loss.

```python title="src/ezpz/examples/fsdp_tp.py"
--8<-- "src/ezpz/examples/fsdp_tp.py:sp_label_slicing"
```

</details>

<details closed markdown><summary><strong>Argument Parsing</strong></summary>

`parse_args` defines every CLI flag. The `--model` flag selects a preset
from `MODEL_PRESETS`; any flag the user provides explicitly takes
precedence over the preset via `apply_model_preset`.

```python title="src/ezpz/examples/fsdp_tp.py"
--8<-- "src/ezpz/examples/fsdp_tp.py:parse_args"
```

</details>

<details closed markdown><summary><strong><code>parallelize</code>: TP Parallelization + FSDP Wrapping</strong></summary>

This is the core of the 2D parallelism setup. It takes the model and
device mesh, applies tensor/sequence parallelism along the `"tp"` mesh
dimension, then wraps the result with FSDP along the `"dp"` dimension.

```python title="src/ezpz/examples/fsdp_tp.py"
--8<-- "src/ezpz/examples/fsdp_tp.py:parallelize_setup"
```

**Top-level TP plan.** Applied only when `--tp > 1` (at `--tp 1` the whole
TP plan is skipped — no SequenceParallel overhead). The embedding is
row-sharded, the final output projection is column-sharded, and the RMS
norm between them uses `SequenceParallel`.

```python title="src/ezpz/examples/fsdp_tp.py"
--8<-- "src/ezpz/examples/fsdp_tp.py:parallelize_root_tp"
```

**Per-layer TP plan.** Each transformer block's attention and FFN
sub-modules are parallelized: Q/K/V projections are column-sharded,
output projections are row-sharded, and norms use `SequenceParallel`.
Attention head counts are divided by the TP mesh size.

```python title="src/ezpz/examples/fsdp_tp.py"
--8<-- "src/ezpz/examples/fsdp_tp.py:parallelize_layer_tp"
```

**FSDP2 wrapping.** After TP is applied, each module group is sharded
independently on the `"dp"` sub-mesh with `fully_shard` — the embedding,
each TransformerBlock, then `[norm, output]`, then the root last. A final
`_configure_fsdp_gradient_division` call forces SUM reduction for gradient
comms on CCL/XPU (matching torchtitan).

```python title="src/ezpz/examples/fsdp_tp.py"
--8<-- "src/ezpz/examples/fsdp_tp.py:parallelize_fsdp"
```

</details>

<details closed markdown><summary><strong><code>train</code>: Device Mesh, Data Loading, and Training Loop</strong></summary>

`train` orchestrates the full run. It first creates the 2D device mesh,
loads data, then runs the epoch loop.

**Device mesh creation.** World size is split into `dp` x `tp`
dimensions.

```python title="src/ezpz/examples/fsdp_tp.py"
--8<-- "src/ezpz/examples/fsdp_tp.py:train_device_mesh"
```

**HuggingFace dataset loading.** If `--dataset` is not `"mnist"` or
`"random"`, a tokenized HF text dataset is loaded and the vocab size is
synced to the tokenizer.

```python title="src/ezpz/examples/fsdp_tp.py"
--8<-- "src/ezpz/examples/fsdp_tp.py:train_hf_dataset"
```

**Model construction and parallelization.** A `Transformer` is built
from `ModelArgs`, moved to the device, optionally given a
`MixedPrecision` config, and then handed to `parallelize`.

```python title="src/ezpz/examples/fsdp_tp.py"
--8<-- "src/ezpz/examples/fsdp_tp.py:train_model_build"
```

```python title="src/ezpz/examples/fsdp_tp.py"
--8<-- "src/ezpz/examples/fsdp_tp.py:train_parallelize_call"
```

**DataLoader setup.** Three branches: MNIST, random synthetic data, or
HuggingFace datasets. For HF data, a `DistributedSampler` partitions
across the DP dimension, and `TPBroadcastDataLoader` replicates batches
within each TP group. Pass `--dataloader zephon --zephon-recipe <toml>`
(requires `ezpz-ai[zephon]`) for streaming mixtures that can resume across
data-parallel degree changes; see the [Zephon data loading guide](../guides/zephon-dataloader.md)
and the design spec in `docs/superpowers/specs/2026-11-01-zephon-dataloader-design.md` in the repo.

```python title="src/ezpz/examples/fsdp_tp.py"
--8<-- "src/ezpz/examples/fsdp_tp.py:train_dataloader"
```

**Metric tracking.** An `ezpz.history.History` object is created for
JSONL metric logging and optional distributed aggregation.

!!! note "The W&B run is created earlier, in `main()`"

    The Weights & Biases run is now created in `main()` rather than
    first coming into existence when `History` is constructed. `main()`
    calls `setup_wandb()` immediately after resolving the output
    directory — *before* dataset tokenization, model build, FLOP
    counting, FSDP wrapping and `torch.compile`.

    On a 4-node `agpt-2b` run those steps take roughly a minute, and at
    20b they include the OOM-prone build/compile phase. With the run
    created late, a job that died during model build uploaded **nothing
    at all**; now the config, model summary, FLOP estimate and precision
    summary are all recorded before the first step.

    `History` still owns the tracker, and its `WandbBackend` still calls
    `setup_wandb()` — it simply *adopts* the run that already exists
    instead of creating one. `wandb.init()` returns the live run object
    when a run is active, so config updates from both call sites land on
    a single run.

    Opting out works as before: `WANDB_MODE=disabled` (or `offline`),
    or `EZPZ_TRACKER_BACKENDS` set to a selection without `wandb` (e.g.
    `none`, or `csv`). The early init is gated on the same backend
    resolution `History` uses, so a non-W&B tracker configuration stays
    entirely offline.

    Note that W&B does not capture console output retroactively, so
    anything printed before `setup_wandb()` — including the `import
    torch` warnings — still won't appear in the run log.

```python title="src/ezpz/examples/fsdp_tp.py"
--8<-- "src/ezpz/examples/fsdp_tp.py:train_history"
```

**Training loop.** Each batch is moved to device, split into
`inp`/`labels`, run through the model, and the loss is computed with
`cross_entropy`. Labels are narrowed for sequence parallelism when
needed. Gradient clipping is applied before `optimizer.step()`.

```python title="src/ezpz/examples/fsdp_tp.py"
--8<-- "src/ezpz/examples/fsdp_tp.py:train_loop"
```

```python title="src/ezpz/examples/fsdp_tp.py"
--8<-- "src/ezpz/examples/fsdp_tp.py:train_forward_backward"
```

```python title="src/ezpz/examples/fsdp_tp.py"
--8<-- "src/ezpz/examples/fsdp_tp.py:train_optim_step"
```

After each step, timing and loss metrics are collected into a dict and
passed to `history.update` and `history.log_metrics`.

```python title="src/ezpz/examples/fsdp_tp.py"
--8<-- "src/ezpz/examples/fsdp_tp.py:train_metrics"
```

At the end of training, any in-flight async checkpoint is drained,
activation hooks are removed, and a barrier syncs all ranks. `main` then
calls `history.finalize` to write the summary dataset on rank 0.

```python title="src/ezpz/examples/fsdp_tp.py"
--8<-- "src/ezpz/examples/fsdp_tp.py:train_finalize"
```

</details>

<details closed markdown><summary><strong><code>main</code> and Entrypoint</strong></summary>

`main` calls `ezpz.distributed.setup_torch` to initialize the
distributed backend (including TP groups), determines the output
directory, and dispatches to `train`.

```python title="src/ezpz/examples/fsdp_tp.py"
--8<-- "src/ezpz/examples/fsdp_tp.py:main"
```

The `if __name__ == "__main__"` block parses args, runs `main`, cleans
up distributed state, and exits.

```python title="src/ezpz/examples/fsdp_tp.py"
--8<-- "src/ezpz/examples/fsdp_tp.py:entrypoint"
```

</details>

## MFU Tracking

Model FLOPs are estimated on the unwrapped model **before** the 2D
FSDP+TP parallelization, and per-step **TFLOPS** and **MFU** are reported
under `train/tflops` and `train/mfu`.

The example prefers an **exact** count via
[`try_estimate_fake`](../python/Code-Reference/flops.md): it runs a
forward+backward under `FakeTensorMode` (shape-only tensors — no
allocations, so it never OOMs at the real `(batch, seq)` shape) with
`sdpa_kernel(MATH)` forced so attention decomposes into matmuls the FLOP
counter can see. If that path fails it falls back to the older
linear-scaling probe (`try_estimate` at a tiny seq, scaled by the token
ratio).

> **Why the fake-tensor path matters.** The linear-scaling probe
> under-counts the `O(seq²)` attention term — and on CPU and the fused
> SDPA backends `FlopCounterMode` reports *zero* for the attention op
> entirely, so both the probe and the real shape silently drop it. For
> agpt-xl at `seq=8192` that made reported MFU ~36% **low**. The exact
> path includes attention, so when it falls back the printed MFU is a
> *lower bound*, not an upper bound.

```python
# exact (preferred), with a graceful fallback:
_model_flops = try_estimate_fake(model, (args.batch_size, args.seq_len))
# ... per step:
metrics["train/tflops"] = _model_flops / (t2 - t0) / 1e12
metrics["train/mfu"] = compute_mfu(_model_flops, t2 - t0)
```

See [`ezpz.flops`](../python/Code-Reference/flops.md) for details.

## Token Accounting

The global batch size is resolved once in `train` and backfilled onto
`args` so it lands in the run config (and the W&B config):

```python
# global batch = local batch × (dp_replicate × dp_shard); tp does NOT
# scale the batch — tp ranks share the same samples:
args.global_batch_size = args.batch_size * dp_replicate * dp_shard
```

This is the general Megatron/NeMo global-batch formula —
`micro_batch × world_size × grad_accum / (tensor_parallel ×
pipeline_parallel)` — specialized to this example, which has no pipeline
parallelism and no gradient accumulation (both factors are `1`), and where
`world_size / tp == dp_replicate × dp_shard`. Add a fine-tuning loop with
gradient accumulation or a pipeline dimension and this would need the
matching `× grad_accum` / `÷ pipeline_parallel` factor.

Per step, the example reports how many tokens were consumed:

| Metric | Meaning |
|--------|---------|
| `train/tokens` | Global tokens processed **this step** |
| `train/tokens_seen` | Cumulative tokens over the whole run (the standard x-axis for loss-vs-tokens curves) |
| `train/tps` | Global tokens/sec (over distinct-data ranks — see the `dp_size` note below) |
| `train/tps_per_gpu` | Per-GPU tokens/sec (global ÷ world_size; correct under TP) |

Global tokens/step is `batch × seq_len × dp_size`, using the **full,
pre-shard** sequence length (`inp.shape[1]`) and the data-parallel degree:

- The model **input** is replicated across the TP group (the TP plan shards
  only the embedding *output*, not the input), so `inp.shape[1]` is the full
  sequence and is identical on every rank — the metric is rank-invariant
  even though only rank 0 logs.
- `tp` does **not** enter the global count: the TP ranks hold the *same*
  sequence, not distinct sequences — as full-length logits under the default
  `Replicate()` output, or as `Shard(1)` slices whose lengths sum to the full
  sequence under `--loss-impl fused-linear`/`loss-parallel`. The tempting
  `local_seq_len × dp_size × tp` over-counts: by a full `~tp×` in the default
  eager path (there `local_seq_len` is the *gathered* full sequence), or by
  `dp_size × (tp − remainder)` in the seq-sharded paths when `seq_len` isn't
  divisible by `tp` (and `inp = x[:, :-1]` makes an odd length common).
- **HF models (`--model owner/repo`)** force `tp=1` with no sequence
  parallelism, so the TP-dim ranks see duplicate samples; multiplying by
  `dp_size` (not `world_size`) counts each distinct token exactly once.

The global *batch* (samples/step) is `batch × dp_size` — the same `dp_size`
factor — so tokens/step is simply the global batch times the sequence
length, on every parallelism configuration.

## Checkpointing

`fsdp_tp` saves **sharded** checkpoints via PyTorch's Distributed Checkpoint
(DCP): each rank writes its own shard in parallel (no gather-to-rank-0 that
would OOM at scale), so it works identically under FSDP-only, HSDP, and 2D
FSDP+TP.

| Flag | Meaning |
|------|---------|
| `--ckpt-dir DIR` | Enable checkpointing (and auto-resume) into `DIR` |
| `--save-interval N` | Save every `N` optimizer steps (`0` = off) |
| `--train-iters N` | Stop after `N` steps, regardless of `--epochs` (`0` = full epochs) |
| `--no-resume` | Ignore an existing checkpoint and start fresh |
| `--async-ckpt` | Save asynchronously (stage to node-local, fan out to `--ckpt-dir`); overlaps the write with training. Requires `--ckpt-dir`. |
| `--ckpt-stage-dir DIR` | Node-local staging dir for `--async-ckpt` (default `/tmp/ezpz-ckpt-<jobid>`) |

**Auto-resume.** On startup, if `--ckpt-dir` contains a complete checkpoint,
the newest one is loaded and training continues from its step — no flag
required. Each `step-<N>/` dir gets a `.complete` marker written **last**, so
a checkpoint interrupted mid-save (e.g. by the very failure you're recovering
from) is skipped and resume falls back to the previous good step.

Because resume is automatic on startup, it composes directly with
[`ezpz launch --auto-retry`](../cli/launch/index.md), which relaunches the
identical command each attempt — a swapped-node retry simply resumes:

```bash
ezpz launch --auto-retry --np <N> -- \
  python3 -m ezpz.examples.fsdp_tp --model debug \
    --ckpt-dir ./ckpts --save-interval 10 --train-iters 100
```

### Restart-time measurement

Two signals report how long a resume takes:

- a `RESUMED from step=N (epoch=…, batch_offset=…, tokens_seen=…)` log line
  at load time, and
- a **`train/restart_seconds`** metric logged once on the first completed
  post-resume step — measured from `train()` entry, so it captures the full
  cold path a real failover pays (process init + distributed setup + model
  build + `dcp.load` + first step), not just the load call.

Inject a failure mid-run (kill a rank, or the `--auto-retry` driver's
crash-signal scenarios) and `train/restart_seconds` on the next attempt is
your restart cost; compare against a cold start (no checkpoint) for the
speedup.

See the [**Checkpoint & Restart Under Failure**](../guides/checkpoint-restart.md)
guide for a full worked experiment with real Sunspot restart-time
measurements.

## torch.compile

Pass `--compile` to apply `torch.compile` after the FSDP/TP wrap. The
example compiles **each `TransformerBlock` individually** (matching
torchtitan's `apply_compile`) rather than wrapping the whole model in a
single `torch.compile` call:

```bash
ezpz launch python3 -m ezpz.examples.fsdp_tp --model agpt-2b --tp 2 --compile
```

- Per-block compile dodges a Dynamo graph break that whole-model compile
  hits on the TP-wrapped `tok_embeddings` (the embedding's
  `RowwiseParallel` output transform redistributes a `_MaskPartial`
  DTensor, which Dynamo can't trace under fake tensors), and it amortizes
  compile cost across the `N` identical layers.
- `--compile-mode {default,reduce-overhead,max-autotune}` selects the
  compile mode (default: `default`).
- The example uses **FSDP2** (`fully_shard`), which has no flat
  `FlatParameter` and so no `use_orig_params` knob — the Dynamo refusal that
  FSDP1 hit there is moot. Activation checkpointing still uses the
  compile-aware `checkpoint_wrapper` (see
  [Activation checkpointing](#activation-checkpointing)).

> **Known limitation.** Combining all three of `--tp > 1`,
> `--activation-checkpoint`, and `--compile` at once trips an upstream
> AOTAutograd assertion (a `DeviceMesh` reaches the saved-tensors check).
> Drop any one of the three until it's fixed upstream. Any two together
> work.

## Matching torchtitan

This example targets parity with [torchtitan](https://github.com/pytorch/torchtitan)
on the same AuroraGPT model. On Sunspot (Intel PVC), agpt-2b at
`--batch-size 2 --seq-len 7320 --tp 1`, default reshard-after-forward
(ZeRO-3), 2 nodes (dp=24), the recipe below reproduces torchtitan's
throughput within noise:

```bash
ezpz launch python3 -m ezpz.examples.fsdp_tp \
  --model agpt-2b --seq-len 7320 --batch-size 2 --tp 1 \
  --compile --loss-impl compiled --act-mem-budget 0.5
```

| metric | torchtitan | this example |
|---|---|---|
| MFU | ~26% | ~26% |
| TFLOP/s (per rank) | ~79 | ~77 |
| tokens/s (per rank) | ~7,300 | ~7,180 |

Three pieces close the gap, all matching what torchtitan does:

- **`--act-mem-budget 0.5`** — the decisive one for memory. torchtitan's
  `MemoryBudgetAC` sets `activation_memory_budget = 0.5`; this example
  defaulted to `1.0` (save all activations) and so OOM'd at `bs=2` where
  torchtitan fit. The budget only takes effect with `--compile` (it drives
  the inductor min-cut partitioner). `--loss-impl` alone is **not** enough —
  the eager `(B·T, vocab)` cross-entropy transient is only one contributor;
  the activation budget is what actually makes `bs=2` fit.
- **`--loss-impl compiled`** — torchtitan compiles its loss
  (`compile.components = ["model", "loss"]`); this fuses the large-vocab
  cross-entropy so its logits/grad transient never fully materializes.
- **Fused AdamW + FSDP gradient division** — the optimizer now uses
  `fused=True` with torchtitan's betas/eps/wd, and FSDP2 gradient comms force
  SUM reduction on CCL/XPU (mirroring torchtitan's
  `disable_fsdp_gradient_division`). Both are automatic — no flags.

!!! warning "Reading the memory number: allocated vs reserved"

    This example's `memory=<cur>/<peak>GiB (cur/peak, …)` line reports
    **current and peak *allocated*** bytes (the right-hand number is the
    peak); torchtitan's `memory:` line reports **peak *reserved*** bytes,
    reset per step. They are different metrics, so don't compare them
    directly. The **allocated** peaks match (~44 GiB for this recipe vs
    torchtitan's ~44 GiB). This example's cumulative *reserved* peak looks
    higher only because it includes the one-time compile-warmup
    high-water mark that torchtitan's per-step reset discards — it is not
    extra real usage.

Verified batch/loss/budget sweep (agpt-2b, seq=8192, tp=1, default
reshard-after-forward (ZeRO-3), dp=48, `--compile`):

| batch | `--loss-impl` | `--act-mem-budget` | result |
|---|---|---|---|
| 1 | eager | 1.0 | fits (peak ~41 GiB alloc) |
| 2 | eager | 1.0 | OOM in `loss.backward()` |
| 2 | compiled | 1.0 | OOM (FSDP reduce-scatter) |
| 2 | chunked | 1.0 | OOM in backward |
| 2 | compiled | 0.5 | **fits** (peak ~44 GiB alloc) |

Lower the budget further (e.g. `0.3`) to trade more recompute for less
memory if you need headroom for a bigger batch.

## `compiled` vs `fused-linear` benchmark (agpt-2b, 128K vocab)

A head-to-head of the two production-scale `--loss-impl` modes on Sunspot
(Intel PVC). To keep the run in a regime where both modes comfortably fit —
so the comparison measures *speed vs memory*, not who hits the OOM cliff
first — the agpt-2b architecture is paired with the **`meta-llama/Llama-3.2-1B`
tokenizer**, which drops the vocab from agpt's native 256,128 to **128,000**
(the `(B·T, vocab)` logits/grad buffers roughly halve). The example does this
override automatically: pass a real HF dataset + `--tokenizer_name` and the
tokenizer's `vocab_size` replaces the preset's (logged as `Overriding
vocab_size from 256128 to tokenizer vocab_size=128000`).

Setup: agpt-2b (`dim=2048`, `n_layers=12`, `hidden_dim=11008`),
`--tokenizer_name meta-llama/Llama-3.2-1B` (vocab 128,000), `--seq-len 8192`,
`--batch-size 2`, `--tp 1`, default reshard-after-forward (ZeRO-3), 2× Sunspot
nodes (dp=24), dataset `eliplutchok/fineweb-small-sample`. Each config runs ~31
iters; metrics are the steady-state mean over 26 iters (warmup + the final
eval-pass step dropped).

```bash
# compiled (fastest that fits)
ezpz launch python3 -m ezpz.examples.fsdp_tp \
  --model agpt-2b --tokenizer_name meta-llama/Llama-3.2-1B \
  --seq-len 8192 --batch-size 2 --tp 1 \
  --compile --loss-impl compiled --act-mem-budget 0.5

# fused-linear (lowest memory)
ezpz launch python3 -m ezpz.examples.fsdp_tp \
  --model agpt-2b --tokenizer_name meta-llama/Llama-3.2-1B \
  --seq-len 8192 --batch-size 2 --tp 1 \
  --loss-impl fused-linear
```

| metric | `compiled` | `fused-linear` | Δ (fused vs compiled) |
|---|---|---|---|
| MFU | **33.4 %** | 28.8 % | −13.8 % |
| TFLOP/s (per rank) | **99.5** | 85.8 | −13.8 % |
| tokens/s (global) | **248,400** | 214,200 | −13.8 % |
| tokens/s (per GPU) | 10,351 | 8,926 | −13.8 % |
| step time | 1.58 s | 1.84 s | +16 % |
| memory (peak reserved) | 28.64 GiB | 29.10 GiB | +1.6 % |
| memory (allocated) | 8.76 GiB | **1.50 GiB** | **−83 %** |

Takeaways:

- **`compiled` is ~14% faster** on every throughput metric. Compiling the
  block + the fused cross-entropy keeps the GPU busy; this is the mode to use
  when it fits.
- **`fused-linear`'s win is allocated memory: 1.50 GiB vs 8.76 GiB (−83%).**
  It runs the output projection per row-chunk so the full `(B·T, vocab)`
  logits/grad are never materialized — exactly its design goal. The *reserved*
  peak looks ~equal only because at 128K vocab the activation high-water mark
  dominates the allocator arena; the headroom shows up in **allocated** bytes,
  which is what lets you push a bigger batch or sequence before OOM.
- Net guidance: **`compiled` for raw speed when it fits; `fused-linear` for
  memory headroom.** At this 128K-vocab / seq-8192 operating point both fit
  easily and `compiled` wins on speed. (At the native 256K vocab the picture
  is more nuanced — both avoid the eager OOM but have severe first-step
  latency on XPU; see "The real baseline" below.)

> Loss reads `nan` during these runs — expected, since the model is
> randomly initialized with no real LR schedule. The benchmark measures
> throughput and memory only, not convergence.

### The real baseline: `eager` doesn't run at all

The `compiled`-vs-`fused-linear` table above is a tradeoff *between two
bounded modes*. The more important comparison is against the **default
(`eager`) cross-entropy**, which is what these modes replace. Measured on the
same 2-node Sunspot setup (agpt-2b, bs=2, seq=8192, tp=1, dp=24):

| `--loss-impl` | vocab=128,000 (Llama-3.2-1B tok) | vocab=256,128 (native agpt-2b) |
|---|---|---|
| `eager` | ❌ OOM in `loss.backward()` (step 0) | ❌ OOM in `F.cross_entropy` fwd (step 0) |
| `compiled` | ✅ 33.4% MFU, 8.76 GiB | ⚠️ runs (no OOM); compile warmup did not finish in 15 min |
| `fused-linear` | ✅ 28.8% MFU, 1.50 GiB | ⚠️ runs (no OOM); first step >26 min (see below) |

So the headline is **enablement, not just speed**: at bs=2/seq=8192 the eager
`(B·T, vocab)` cross-entropy transient OOMs the PVC tile at step 0 — at *both*
vocab sizes (it OOMs in the backward at 128K, and can't even materialize the
forward logits at 256K). The bounded modes turn "doesn't run" into "trains."
That is the actual before/after this PR delivers.

!!! warning "256K vocab: avoids OOM, but first-step latency is severe on XPU"

    At agpt's native 256K vocab, neither bounded mode OOMs — but neither
    produced a steady-state step in a practical wall-clock on the current
    XPU/torch build:

    - `compiled`: `torch.compile` warmup over the 256K-vocab reduction did not
      finish within a 15-min cap (0 steps; not an OOM — it was still compiling).
    - `fused-linear`: reached the first step but the chunked output-projection +
      CE over 256K vocab took **>26 min for step 0 alone** (vs *seconds* at
      128K), i.e. a superlinear first-step cliff, not the ~2× you'd expect from
      doubling the vocab.

    Net: at 256K on PVC today, the bounded modes are *correct and non-OOMing*
    but not yet *fast to warm up*. Steady-state 256K throughput is therefore
    not reported here. If you hit this, prefer a smaller effective vocab
    (custom tokenizer) for throughput work, and track the first-step latency as
    a separate XPU-inductor / chunked-matmul issue.

### Full six-mode comparison at a config where *every* mode runs

To get real throughput/memory numbers for **all** `--loss-impl` modes side by
side — not just "what each unlocks" — we need an operating point where even
`eager` fits. Pairing the **`google/gemma-7b` tokenizer (vocab 256,000 —
realistically large)** with a shorter **seq-len 2048** does it: the
`(B·T, vocab)` transient is ~4× smaller than the seq-8192 case above, so eager
fits with headroom and every mode produces steady-state steps.

Setup: agpt-2b arch, `--tokenizer_name google/gemma-7b` (vocab 256,000),
`--seq-len 2048`, `--batch-size 2`, `--tp 1`, default reshard-after-forward
(ZeRO-3), 2× Sunspot nodes (dp=24), `eliplutchok/fineweb-small-sample`.
Steady-state mean
over 26 iters (warmup + final eval-pass step dropped).

| `--loss-impl` | extra flags | MFU | TFLOP/s/rank | tokens/s | alloc mem | peak mem |
|---|---|---|---|---|---|---|
| `eager` | — | 19.1% | 57.0 | 145,900 | 5.18 GiB | 22.94 GiB |
| `chunked` | — | 17.5% | 52.1 | 133,400 | 5.18 GiB | 21.96 GiB |
| `chunked-backward` | — | 18.1% | 53.9 | 138,000 | 5.18 GiB | 18.37 GiB |
| `compiled` | — | 19.7% | 58.9 | 150,700 | 5.18 GiB | 18.37 GiB |
| `compiled` | `--compile --act-mem-budget 0.5` | **20.0%** | **59.6** | **152,600** | 5.18 GiB | 14.38 GiB |
| `fused-linear` | — | 17.0% | 50.8 | 129,900 | **2.27 GiB** | **13.19 GiB** |

Reading the table (all relative to the `eager` baseline):

- **The `compiled` modes are the throughput winners** — both beat eager.
  `compiled` (loss only) is +3% tps over eager while cutting peak memory
  (18.4 vs 22.9 GiB), because the fused log-softmax+NLL avoids eager's extra
  softmax buffer. Adding `--compile --act-mem-budget 0.5` (compile the
  transformer blocks too, with activation recompute) is the **best overall**:
  highest throughput (20.0% MFU, 152.6k tps) *and* the second-lowest peak
  memory (14.4 GiB — the activation-memory budget recomputes in backward).
  When `torch.compile` is available and warms up in time, this is the default
  to reach for. (Caveat: at 256K-vocab × seq-8192 the compile warmup did not
  finish in a practical wall-clock on XPU — see the warning above; that's why
  this comparison uses seq-2048.)
- **Chunked vs non-chunked:** `chunked` (forward-only) costs ~9% throughput for
  *no* allocated-memory win (it chunks the forward but the backward still
  builds the full grad). `chunked-backward` is strictly better among the
  hand-rolled chunked variants — less throughput hit (~5%) *and* it cuts peak
  memory (bounds the backward graph). Allocated stays at 5.18 GiB for both
  because the input logits are still materialized.
- **Fused vs non-fused:** `fused-linear` is the only mode that cuts *both*
  allocated (−56%, 2.27 vs 5.18 GiB) and peak (−42%, 13.2 vs 22.9 GiB) — it
  never materializes the `(B·T, vocab)` logits at all. It pays ~11% throughput
  for that headroom, which is exactly what buys the bigger-batch / longer-seq /
  larger-vocab regimes where `eager` OOMs outright (the seq-8192 cases above).

Bottom line: where everything fits, the bounded modes cost **5–11% throughput**
(except `compiled`, which is a net win), and the memory savings track precisely
what each mode bounds — forward buffer (`chunked`: none), backward graph
(`chunked-backward`: peak), or the logits entirely (`fused-linear`: both). The
mode you pick is a throughput-vs-headroom dial, and at scales past the OOM
cliff it's not a dial at all — only the bounded modes run.

## Help

<details closed><summary><code>--help</code></summary>

```bash
usage: fsdp_tp.py [-h] [--dim DIM] [--n-layers N_LAYERS]
                  [--n-heads N_HEADS]
                  [--n-kv-heads N_KV_HEADS]
                  [--multiple-of MULTIPLE_OF]
                  [--ffn-dim-multiplier FFN_DIM_MULTIPLIER]
                  [--hidden-dim HIDDEN_DIM]
                  [--rope-theta ROPE_THETA]
                  [--norm-eps NORM_EPS]
                  [--vocab-size VOCAB_SIZE] [--lr LR]
                  [--epochs EPOCHS]
                  [--batch-size BATCH_SIZE]
                  [--model MODEL]
                  [--test-batch-size TEST_BATCH_SIZE]
                  [--num-workers NUM_WORKERS]
                  [--seed SEED] [--tp TP]
                  [--reshard-after-forward [{always,never}]]
                  [--no-reshard-after-forward]
                  [--activation-checkpoint {none,block,full,selective}]
                  [--max-grad-norm MAX_GRAD_NORM]
                  [--outdir OUTDIR] [--dataset DATASET]
                  [--tokenizer_name TOKENIZER_NAME]
                  [--hf-split HF_SPLIT]
                  [--hf-text-column HF_TEXT_COLUMN]
                  [--hf-limit HF_LIMIT]
                  [--seq-len SEQ_LEN]
                  [--max-seq-len MAX_SEQ_LEN] [--fp32]
                  [--compile]
                  [--compile-mode {default,reduce-overhead,max-autotune}]
                  [--act-mem-budget ACT_MEM_BUDGET]
                  [--loss-impl {eager,chunked,chunked-backward,compiled,fused-linear,loss-parallel}]
                  [--loss-chunk-size LOSS_CHUNK_SIZE]

2D Parallel Training

options:
  -h, --help            show this help message and exit
  --dim DIM             Model hidden / embedding dimension (a.k.a. d_model).
                        Overridden when --model selects a preset. (default:
                        256)
  --n-layers N_LAYERS   Number of TransformerBlocks stacked in the model.
                        Overridden when --model selects a preset. (default:
                        32)
  --n-heads N_HEADS     Number of attention heads per layer. Must divide
                        --dim. Overridden when --model selects a preset.
                        (default: 32)
  --n-kv-heads N_KV_HEADS
                        Number of key/value heads for grouped-query attention
                        (GQA). Must divide --n-heads. Set equal to --n-heads
                        for standard MHA. Overridden when --model selects a
                        preset. (default: 4)
  --multiple-of MULTIPLE_OF
                        Round the SwiGLU FFN hidden dim up to a multiple of
                        this value (for hardware-friendly shapes). Ignored
                        when --hidden-dim is set explicitly. (default: 360)
  --ffn-dim-multiplier FFN_DIM_MULTIPLIER
                        Scale factor applied to the SwiGLU FFN hidden dim
                        before the --multiple-of rounding step. None (default)
                        means no extra scaling; Llama2-style models use 1.3.
                        Ignored when --hidden-dim is set explicitly. (default:
                        None)
  --hidden-dim HIDDEN_DIM
                        Override SwiGLU FFN hidden dim. When None (default),
                        TransformerBlock derives it as `4 * dim` and
                        FeedForward applies the 2/3 + ffn_dim_multiplier +
                        multiple_of pipeline. Set this to a concrete value
                        (e.g. 11008 for agpt-2b, 14336 for agpt-20b) to bypass
                        the formula and hit a published architecture exactly.
                        (default: None)
  --rope-theta ROPE_THETA
                        Base frequency for RoPE positional embeddings.
                        Llama1/2 used 10000 (the default); Llama3 uses 500000;
                        agpt-2b uses 50000. (default: 10000.0)
  --norm-eps NORM_EPS   Epsilon added to RMSNorm denominators for numerical
                        stability. (default: 1e-05)
  --vocab-size VOCAB_SIZE
                        Tokenizer vocabulary size. Sets the embedding table
                        and output projection sizes; must match the tokenizer
                        used for the dataset. (default: 32000)
  --lr LR               Peak learning rate for the AdamW optimizer. (default:
                        0.003)
  --epochs EPOCHS       Number of passes over the training dataset. (default:
                        1)
  --batch-size BATCH_SIZE
                        Per-DP-rank training batch size (a.k.a. micro-batch).
                        Global batch = --batch-size * (world_size / --tp).
                        (default: 1)
  --model MODEL         Model size preset (overrides dim/layer defaults).
                        Presets:
                        debug/small/medium/large/xl/xxl/xxxl/agpt-2b/agpt-20b.
                        xl/xxl/xxxl accept long-form aliases (`xlarge`/`extra-
                        large`, etc). agpt presets accept `agpt2b`/`agpt_2b`
                        etc. Pass a HuggingFace repo id with a `/` (e.g.
                        `meta-llama/Llama-3.2-1B`) to load HF weights instead
                        — that path forces --tp 1 (FSDP-only). (default: None)
  --test-batch-size TEST_BATCH_SIZE
                        Per-DP-rank batch size for the eval/test loader. Only
                        consumed by the MNIST data path; ignored for random
                        and HF datasets. (default: 1000)
  --num-workers NUM_WORKERS
                        Subprocess workers for the DataLoader. 0 (default)
                        loads in-process — fine for tokenized HF datasets;
                        bump for image pipelines or heavy on-the-fly
                        preprocessing. (default: 0)
  --seed SEED           Seed for torch/numpy/python RNGs (forwarded to
                        ezpz.setup_torch). None (default) leaves the RNGs
                        unseeded for non-deterministic runs. (default: None)
  --tp TP               Tensor-parallel degree (a.k.a. TP / Megatron-style
                        sharding). Must divide WORLD_SIZE. The remaining
                        dimension (WORLD_SIZE / --tp) is used for FSDP data
                        parallelism. Set to 1 for FSDP-only. Forced to 1 when
                        --model is a HF repo id. (default: 2)
  --reshard-after-forward [{always,never}]
                        FSDP2 reshard_after_forward policy (memory vs. comm
                        tradeoff). `always` (default, ZeRO-3): reshard params
                        after forward — lowest memory, re-all-gathers params
                        in backward. `never` (ZeRO-2): keep params gathered
                        after forward — more memory, skips the backward all-
                        gather. Bare `--reshard-after-forward` == `always`;
                        `--no-reshard-after-forward` == `never`. For HSDP
                        (replicate + shard) use --dp-replicate / --dp-shard.
                        (default: always)
  --no-reshard-after-forward
                        Alias for --reshard-after-forward never (ZeRO-2).
                        (default: None)
  --activation-checkpoint, --ac {none,block,full,selective}
                        Activation checkpointing strategy. `none` (default)
                        keeps all forward activations in memory. `block`
                        (alias: `full`) wraps each TransformerBlock — typical
                        30-40 pct activation memory reduction, ~20 pct
                        throughput hit (matches torchtitan's default for
                        agpt-2b/agpt-20b). `selective` checkpoints only the
                        attention computation inside each block — ~15-20 pct
                        memory reduction, ~10 pct throughput hit. Trade
                        activation memory for recomputation cost — useful when
                        OOM-ing during training (NOT during init; for init-
                        time OOM consider increasing --tp or reducing --seq-
                        len). NOTE: cannot be combined with --compile
                        (upstream AOTAutograd DeviceMesh-in-saved-tensors bug
                        — see the --compile warning). With FSDP2 you usually
                        don't need --ac anyway; it was a workaround for the
                        FSDP1 backward-memory OOM that FSDP2 fixes. (default:
                        none)
  --max-grad-norm MAX_GRAD_NORM
                        Clip gradients to this L2 norm before the optimizer
                        step. Set to 0 (or negative) to disable gradient
                        clipping. (default: 1.0)
  --outdir OUTDIR       Base directory for checkpoints and logs. None
                        (default) writes under the current working directory.
                        (default: None)
  --dataset DATASET     Training dataset. Special values: `mnist` (image debug
                        dataset) and `random` (synthetic tokens, no IO).
                        Anything else is treated as a HuggingFace dataset repo
                        id. (default: eliplutchok/fineweb-small-sample)
  --tokenizer_name TOKENIZER_NAME
                        HuggingFace tokenizer repo id used to tokenize the HF
                        dataset. Auto-overridden to --model when --model is a
                        HF repo id and --tokenizer_name wasn't passed
                        explicitly. (default: meta-llama/llama-2-7b-hf)
  --hf-split, --hf_split HF_SPLIT
                        Dataset split to load. (default: train)
  --hf-text-column, --hf_text_column HF_TEXT_COLUMN
                        Column containing raw text in the dataset. (default:
                        text)
  --hf-limit, --hf_limit HF_LIMIT
                        Maximum number of rows to sample from the HF dataset.
                        0 (default) = no limit (use the full dataset). Pass a
                        positive value (e.g. `--hf-limit 512`) to subsample
                        for smoke tests. Subsampling is deterministic given
                        $EZPZ_HF_SAMPLE_SEED. (default: 0)
  --seq-len SEQ_LEN     Training sequence length (tokens per sample). Defaults
                        to $SEQ_LEN if set, otherwise 1024. Must be <= --max-
                        seq-len. (default: 1024)
  --max-seq-len MAX_SEQ_LEN
                        Maximum sequence length the model is built to support
                        — sets the RoPE frequency table size and the attention
                        scratch budget. Increase if you raise --seq-len.
                        (default: 32768)
  --fp32                Disable mixed precision (use fp32) for debugging NaNs.
                        (default: False)
  --compile             Compile each TransformerBlock with torch.compile after
                        FSDP/TP wrap (matches torchtitan's apply_compile
                        pattern). Per-block compile dodges the Dynamo +
                        DTensor _MaskPartial graph break that whole-model
                        compile hits on TP-wrapped tok_embeddings, and
                        amortizes compile cost across N layers. (default:
                        False)
  --compile-mode {default,reduce-overhead,max-autotune}
                        torch.compile mode (only used when --compile is set).
                        `default` is safest. `reduce-overhead` enables
                        cudagraphs for small models / large batches. `max-
                        autotune` does extensive kernel search — slow startup,
                        fastest steady state. (default: default)
  --act-mem-budget ACT_MEM_BUDGET
                        Activation-memory budget for the inductor min-cut
                        partitioner (sets
                        torch._functorch.config.activation_memory_budget).
                        Only takes effect with --compile. 1.0 (default) saves
                        ALL activations (no recompute); lower values let the
                        compiler recompute activations in backward to cut peak
                        memory — e.g. 0.5 keeps ~half. This is how torchtitan
                        fits larger batches for the same model (its
                        MemoryBudgetAC sets 0.5). Try 0.5 if you OOM in
                        backward at a batch size that should fit. (default:
                        1.0)
  --loss-impl {eager,chunked,chunked-backward,compiled,fused-linear,loss-parallel}
                        Cross-entropy implementation. `eager` (default) is the
                        plain F.cross_entropy over the full (B*T, vocab)
                        logits — simplest, but at large vocab (e.g. agpt's
                        256K) and long seq it materializes a multi-GB fp32
                        logits+grad transient in loss.backward() that can OOM
                        a GPU tile (UR_RESULT_ERROR_OUT_OF_RESOURCES) even
                        when the model itself fits. `chunked` computes CE over
                        row-chunks (see --loss-chunk-size) so only one chunk's
                        logits/grad exist at once — pure eager, no
                        torch.compile needed. `compiled` wraps CE in
                        torch.compile so inductor fuses
                        log_softmax+NLL+backward and never materializes the
                        full transient (torchtitan's approach). NOTE:
                        `--compile` only compiles the transformer blocks, NOT
                        the loss, so it does NOT fix this — use --loss-impl
                        for the loss transient. (default: eager)
  --loss-chunk-size LOSS_CHUNK_SIZE
                        Row-chunk size for --loss-impl=chunked (number of
                        (B*T) token rows per cross-entropy chunk). Smaller =
                        lower peak memory, more kernel launches. Ignored for
                        other --loss-impl. (default: 1024)
```

</details>

## Output

<details closed><summary>Output on Sunspot</summary>

```bash
$ ezpz launch python3 -m ezpz.examples.fsdp_tp
```

/embed `ezpz-fsdp-tp.html`


</details>
