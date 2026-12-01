"""Tiny diffusion example for short text generation.

This script trains a tiny denoising diffusion model on a handful of toy
sentences and then samples new sentences by running the reverse process.
The goal is to keep the code minimal while showcasing the full flow:

    1. Build a small vocabulary from a list of prompts.
    2. Train a denoising network to predict noise on token embeddings.
    3. Sample text by iterating the reverse diffusion process.

Typical usage (customize with args as needed):

    ezpz-launch -m ezpz.examples.diffusion --timesteps 64 --train-steps 500 --batch-size 16
    # with FSDP and a HF dataset slice:
    WORLD_SIZE=2 ezpz-launch -m ezpz.examples.diffusion --hf-dataset ag_news --fsdp

Launch with:

    ezpz launch -m ezpz.examples.diffusion --timesteps 64 --train-steps 500

Help output (``python3 -m ezpz.examples.diffusion --help``):

    usage: diffusion.py [-h] [--batch-size BATCH_SIZE] [--dtype DTYPE]
                        [--extra-text [EXTRA_TEXT ...]] [--fsdp]
                        [--hidden HIDDEN]
                        [--hf-dataset HF_DATASET] [--hf-split HF_SPLIT]
                        [--hf-text-column HF_TEXT_COLUMN] [--hf-limit HF_LIMIT]
                        [--log_freq LOG_FREQ] [--outdir OUTDIR]
                        [--samples SAMPLES] [--seed SEED] [--seq-len SEQ_LEN]
                        [--timesteps TIMESTEPS] [--train-steps TRAIN_STEPS]
                        [--lr LR]

    Tiny diffusion example for text generation.

    options:
      -h, --help            show this help message and exit
      --batch-size BATCH_SIZE
      --dtype DTYPE
      --extra-text [EXTRA_TEXT ...]
                            Additional sentences to add to the tiny corpus.
      --fsdp                Enable FSDP wrapping (requires WORLD_SIZE>1 and torch.distributed init).
      --hidden HIDDEN
      --hf-dataset HF_DATASET
                            Optional Hugging Face dataset name (e.g., 'ag_news'). When set, replaces the toy corpus.
      --hf-split HF_SPLIT   Dataset split to load.
      --hf-text-column HF_TEXT_COLUMN
                            Column containing raw text in the dataset.
      --hf-limit HF_LIMIT   Max rows from the HF dataset. 0 (default) = no
                            limit. Pass e.g. `--hf-limit 512` to subsample
                            for smoke tests.
      --log_freq LOG_FREQ
      --outdir OUTDIR
      --samples SAMPLES
      --seed SEED
      --seq-len SEQ_LEN
      --timesteps TIMESTEPS
      --train-steps TRAIN_STEPS
      --lr LR
"""

# --8<-- [start:imports]
import argparse
from ezpz.cli.help_format import DefaultsFormatter
import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any, Dict, Iterable, List, Optional, Tuple
from contextlib import nullcontext
import ezpz
import ezpz.distributed

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset, DistributedSampler
import torch.nn.functional as F
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
# from torch.distributed.fsdp import MixedPrecision

from ezpz.cli.flags import add_profiling_args
from ezpz.examples import get_example_outdir
from ezpz.examples._presets import arg_provided as _arg_provided
from ezpz.flops import compute_mfu, try_estimate
from ezpz.profile import profiling_context_from_args
# --8<-- [end:imports]

logger = ezpz.get_logger(__name__)

fp = Path(__file__)
WBPROJ_NAME = f"ezpz.{fp.parent.stem}.{fp.stem}"

# MODEL_PRESETS defines a consistent size ladder shared across all
# ezpz example modules:
#
#   s    (~100M), m    (~250M), l    (~500M),
#   xl   (~1B),   xxl  (~5B),   xxxl (~10B)
#
# `debug` remains a tiny laptop smoke-test config and is not part of
# the ladder.
#
# BREAKING CHANGE: the previous keys `small`/`medium`/`large` are now
# aliased to `s`/`m`/`l` (see MODEL_ALIASES) and have substantially
# larger parameter counts than before. Previous `xl`/`xxl`/`xxxl`
# values are also replaced with the new ladder targets.
# --8<-- [start:model_presets]
MODEL_PRESETS = {
    "debug": {
        "hidden": 64,
        "n_layers": 2,
        "n_heads": 2,
        "seq_len": 12,
        "timesteps": 32,
        "batch_size": 4,
    },
    "s": {
        "hidden": 768,
        "n_layers": 12,
        "n_heads": 12,
        "seq_len": 256,
        "timesteps": 1024,
        "batch_size": 4,
    },  # ~101M
    "m": {
        "hidden": 1024,
        "n_layers": 20,
        "n_heads": 16,
        "seq_len": 256,
        "timesteps": 1024,
        "batch_size": 4,
    },  # ~274M
    "l": {
        "hidden": 1280,
        "n_layers": 24,
        "n_heads": 16,
        "seq_len": 256,
        "timesteps": 1024,
        "batch_size": 2,
    },  # ~500M
    "xl": {
        "hidden": 1536,
        "n_layers": 32,
        "n_heads": 16,
        "seq_len": 256,
        "timesteps": 1024,
        "batch_size": 2,
    },  # ~939M
    "xxl": {
        "hidden": 3072,
        "n_layers": 48,
        "n_heads": 24,
        "seq_len": 256,
        "timesteps": 1024,
        "batch_size": 1,
    },  # ~5.50B
    "xxxl": {
        "hidden": 4096,
        "n_layers": 56,
        "n_heads": 32,
        "seq_len": 256,
        "timesteps": 1024,
        "batch_size": 1,
    },  # ~11.4B
}
# Long-form aliases (--model small|medium|large|xlarge|extra-large …
# all resolve to the corresponding ladder preset).
MODEL_ALIASES = {
    "small": "s",
    "medium": "m",
    "large": "l",
    "extra-large": "xl",
    "xlarge": "xl",
    "extra-extra-large": "xxl",
    "xxlarge": "xxl",
    "extra-extra-extra-large": "xxxl",
    "xxxlarge": "xxxl",
}
MODEL_PRESET_FLAGS = {
    "hidden": ["--hidden"],
    "n_layers": ["--n-layers"],
    "n_heads": ["--n-heads"],
    "seq_len": ["--seq-len"],
    "timesteps": ["--timesteps"],
    "batch_size": ["--batch-size"],
}
# --8<-- [end:model_presets]


# `_arg_provided` is imported from `ezpz.examples._presets` — single
# source of truth for the preset-override helper. See fsdp.py for the
# original drift-prevention rationale.


# --8<-- [start:apply_model_preset]
def apply_model_preset(args: argparse.Namespace, argv: list[str]) -> None:
    if args.model is None:
        return
    # Resolve aliases (e.g. "xlarge" → "xl") before looking up the
    # preset. Direct preset keys fall through unchanged.
    model_key = MODEL_ALIASES.get(args.model, args.model)
    preset = MODEL_PRESETS[model_key]
    for field_name, value in preset.items():
        flags = MODEL_PRESET_FLAGS.get(field_name, [])
        if not _arg_provided(argv, flags):
            setattr(args, field_name, value)
    # --8<-- [end:apply_model_preset]


# --8<-- [start:build_vocab]
def build_vocab(texts: Iterable[str]) -> Tuple[Dict[str, int], Dict[int, str]]:
    """Create a tiny vocabulary from a list of strings."""
    specials = ["<pad>", "<unk>"]
    words = sorted({word for text in texts for word in text.lower().split()})
    vocab = {tok: idx for idx, tok in enumerate(specials + words)}
    inv_vocab = {idx: tok for tok, idx in vocab.items()}
    return vocab, inv_vocab
    # --8<-- [end:build_vocab]


# --8<-- [start:toy_text_dataset]
class ToyTextDataset(Dataset):
    """Pads or truncates sentences to a fixed length."""

    def __init__(
        self, texts: List[str], vocab: Dict[str, int], seq_len: int = 12
    ):
        """Store corpus and vocabulary for encoding.

        Args:
            texts: Raw sentences.
            vocab: Token-to-id mapping.
            seq_len: Target sequence length for padding/truncation.
        """
        self.texts = texts
        self.vocab = vocab
        self.seq_len = seq_len
        self.pad_id = vocab["<pad>"]
        self.unk_id = vocab["<unk>"]

    def __len__(self) -> int:
        """Return number of sentences in the corpus."""
        return len(self.texts)

    def _encode(self, text: str) -> torch.Tensor:
        """Convert a sentence to a fixed-length tensor of token ids."""
        tokens = [
            self.vocab.get(tok, self.unk_id) for tok in text.lower().split()
        ]
        tokens = tokens[: self.seq_len]
        tokens += [self.pad_id] * (self.seq_len - len(tokens))
        return torch.tensor(tokens, dtype=torch.long)

    def __getitem__(self, idx: int) -> torch.Tensor:  # type:ignore
        """Return encoded tokens for the indexed sentence."""
        return self._encode(self.texts[idx])
        # --8<-- [end:toy_text_dataset]


# --8<-- [start:diffusion_schedule]
@dataclass
class DiffusionSchedule:
    """Precompute alpha/beta schedule values for DDPM style updates."""

    timesteps: int = 64
    beta_start: float = 1e-4
    beta_end: float = 0.02

    def __post_init__(self) -> None:
        """Precompute alpha and alpha_bar schedules for diffusion steps."""
        self.betas = torch.linspace(
            self.beta_start, self.beta_end, self.timesteps
        )
        self.alphas = 1.0 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)
        # --8<-- [end:diffusion_schedule]


class DiffusionTextModel(nn.Module):
    """Simple transformer that predicts noise on token embeddings."""

    # --8<-- [start:model_init]
    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        max_seq_len: int,
        timesteps: int,
        n_layers: int = 2,
        n_heads: int = 4,
    ) -> None:
        """Initialize embeddings and transformer encoder.

        Args:
            vocab_size: Size of the token vocabulary.
            hidden_size: Dimensionality of embeddings and model width.
            max_seq_len: Maximum sequence length.
            timesteps: Number of diffusion steps.
            n_layers: Number of transformer encoder layers.
            n_heads: Attention heads per layer.
        """
        super().__init__()
        self.hidden_size = hidden_size  # type:ignore
        self.token_emb = nn.Embedding(vocab_size, hidden_size)
        self.pos_emb = nn.Embedding(max_seq_len, hidden_size)
        self.time_emb = nn.Embedding(timesteps, hidden_size)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=n_heads,
            dim_feedforward=4 * hidden_size,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=n_layers
        )
        self.proj = nn.Linear(hidden_size, hidden_size)
        # --8<-- [end:model_init]

    # --8<-- [start:embed_tokens]
    def embed_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        """Embed token ids and scale them for transformer input."""
        # Clone avoids autograd complaints about views when using sharded params.
        return self.token_emb(tokens).clone() * math.sqrt(self.hidden_size)
        # --8<-- [end:embed_tokens]

    # --8<-- [start:forward]
    def forward(
        self, noisy_embs: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        """Predict noise residuals given noisy embeddings and timestep."""
        _, seq_len, _ = noisy_embs.shape
        pos = self.pos_emb(torch.arange(seq_len, device=noisy_embs.device))
        temb = self.time_emb(t).unsqueeze(1)
        h = noisy_embs + pos.unsqueeze(0) + temb
        h = self.encoder(h)
        return self.proj(h)
        # --8<-- [end:forward]

    # --8<-- [start:decode_tokens]
    def decode_tokens(self, embs: torch.Tensor) -> torch.Tensor:
        """Project embeddings back to token ids via tied embeddings."""
        weights = self.token_emb.weight  # (vocab, hidden)
        logits = torch.einsum("bld,vd->blv", embs, weights)
        return logits.argmax(dim=-1)
        # --8<-- [end:decode_tokens]


# --8<-- [start:sample_timesteps]
def sample_timesteps(
    batch_size: int, schedule: DiffusionSchedule, device: torch.device
) -> torch.Tensor:
    """Uniformly sample diffusion steps for a batch."""
    return torch.randint(0, schedule.timesteps, (batch_size,), device=device)
    # --8<-- [end:sample_timesteps]


# --8<-- [start:add_noise]
def add_noise(
    x0: torch.Tensor, t: torch.Tensor, schedule: DiffusionSchedule
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply forward diffusion noise to clean embeddings."""
    noise = torch.randn_like(x0)
    alpha_bar = schedule.alpha_bars.to(x0.device)[t].view(-1, 1, 1)
    noisy = torch.sqrt(alpha_bar) * x0 + torch.sqrt(1 - alpha_bar) * noise
    return noisy, noise
    # --8<-- [end:add_noise]


# --8<-- [start:p_sample]
def p_sample(
    model: DiffusionTextModel,
    xt: torch.Tensor,
    t: int,
    schedule: DiffusionSchedule,
) -> torch.Tensor:
    """Predict one reverse-diffusion step at timestep ``t``."""
    t_batch = torch.full((xt.size(0),), t, device=xt.device, dtype=torch.long)
    beta = schedule.betas.to(xt.device)[t]
    alpha = schedule.alphas.to(xt.device)[t]
    alpha_bar = schedule.alpha_bars.to(xt.device)[t]
    eps = model(xt, t_batch)
    mean = (xt - (beta / torch.sqrt(1 - alpha_bar)) * eps) / torch.sqrt(alpha)
    if t == 0:
        return mean
    noise = torch.randn_like(xt)
    return mean + torch.sqrt(beta) * noise
    # --8<-- [end:p_sample]


# --8<-- [start:generate_text]
def generate_text(
    model: DiffusionTextModel,
    schedule: DiffusionSchedule,
    inv_vocab: Dict[int, str],
    seq_len: int,
    num_samples: int,
    skip_tokens: Tuple[str, ...] = ("<pad>", "<unk>"),
) -> List[str]:
    """Sample sequences from the trained diffusion model.

    Args:
        model: Trained diffusion network (possibly FSDP wrapped).
        schedule: Noise schedule with precomputed alphas.
        inv_vocab: Mapping from token ids back to string tokens.
        seq_len: Maximum sequence length.
        num_samples: Number of sentences to generate.
        skip_tokens: Tokens to drop from decoded outputs.

    Returns:
        List of generated text strings.
    """
    model.eval()
    samples: List[str] = []
    do_sample = ezpz.get_rank() == 0
    is_fsdp = isinstance(model, FSDP)
    base_model = model.module if hasattr(model, "module") else model
    full_param_ctx = (
        FSDP.summon_full_params(model)  # , recursive=True)
        if is_fsdp
        else nullcontext()
    )

    with torch.no_grad():
        with full_param_ctx:
            if not do_sample:
                return samples
            token_emb_weight = base_model.token_emb.weight  # type:ignore
            for _ in range(num_samples):
                xt = torch.randn(
                    (1, seq_len, base_model.hidden_size),
                    device=token_emb_weight.device,
                )
                for t in reversed(range(schedule.timesteps)):
                    xt = p_sample(base_model, xt, t, schedule)
                logits = torch.einsum("bld,vd->blv", xt, token_emb_weight)
                token_ids = logits.argmax(dim=-1)[0].tolist()
                words = [
                    inv_vocab.get(tok_id, "<unk>") for tok_id in token_ids
                ]
                words = [w for w in words if w not in skip_tokens]
                samples.append(" ".join(words))
    return samples
    # --8<-- [end:generate_text]


@ezpz.timeitlogit(rank=ezpz.get_rank())
def test(model, test_loader):
    """Evaluate the classifier outputs on a held-out loader."""
    DEVICE = ezpz.get_torch_device()
    DEVICE_ID = f"{DEVICE}:{ezpz.get_local_rank()}"
    model.eval()
    # correct = 0
    ddp_loss = torch.zeros(3).to(DEVICE_ID)
    with torch.no_grad():
        for batch, target in test_loader:
            batch, target = batch.to(DEVICE_ID), target.to(DEVICE_ID)
            output = model(batch)
            ddp_loss[0] += F.nll_loss(
                output, target, reduction="sum"
            ).item()  # sum up batch loss
            pred = output.argmax(
                dim=1, keepdim=True
            )  # get the index of the max log-probability
            ddp_loss[1] += pred.eq(target.view_as(pred)).sum().item()
            ddp_loss[2] += len(batch)

    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(ddp_loss, op=dist.ReduceOp.SUM)

    test_loss = ddp_loss[0] / ddp_loss[2]

    return {
        "test_loss": test_loss,
        "test_acc": 100.0 * ddp_loss[1] / ddp_loss[2],
    }


# --8<-- [start:train_setup]
@ezpz.timeitlogit(rank=ezpz.get_rank())
def train(
    model: DiffusionTextModel,
    loader: DataLoader,
    schedule: DiffusionSchedule,
    args: argparse.Namespace,
    steps: int,
    outdir: Path | os.PathLike | str,
    lr: float = 1e-3,
    profiler: Optional[Any] = None,
) -> tuple[ezpz.History, torch.nn.Module]:
    """Train the diffusion text model for a fixed number of steps.

    When ``profiler`` is non-None (from
    :func:`ezpz.profile.profiling_context_from_args`), ``profiler.step()``
    is called once per training step to advance the profiler schedule.
    """
    device = ezpz.get_torch_device(as_torch_device=True)
    # if not isinstance(model, (DistributeFSDP):
    model.to(device)
    model.train()

    _model_flops = try_estimate(model, (args.batch_size, args.seq_len))

    reshard = ezpz.distributed.resolve_fsdp_strategy(
        args.fsdp_sharding_strategy
    )
    use_fsdp = args.fsdp and reshard is not None
    wrapped_model = ezpz.distributed.wrap_model(
        model,
        use_fsdp=use_fsdp,
        dtype=args.dtype,
        **({"reshard_after_forward": reshard} if reshard is not None else {}),
    )
    if args.compile:
        logger.info(
            "Compiling model with torch.compile(mode=%s)...", args.compile_mode
        )
        wrapped_model = torch.compile(wrapped_model, mode=args.compile_mode)
    optim = torch.optim.AdamW(wrapped_model.parameters(), lr=lr)
    mstr = ezpz.models.summarize_model(
        wrapped_model,
        verbose=False,
        depth=2,
    )
    logger.info("Model summary:\n%s", mstr)

    # outdir = Path(os.getcwd()) if outdir is None else outdir
    # outdir_parent = Path(outdir).joinpath(ezpz.utils.get_timestamp())
    # outdir = Path(outdir).as_posix()
    metrics_path = Path(outdir).joinpath(f"metrics-{ezpz.get_rank()}.jsonl")
    history = ezpz.history.History(
        project_name=WBPROJ_NAME,
        config={"args": vars(args), **ezpz.get_dist_info()},
        outdir=outdir,
        report_dir=outdir,
        report_enabled=True,
        jsonl_path=metrics_path,
        jsonl_overwrite=True,
        # Disable cross-rank history aggregation while profiling (either
        # profiler) — the all-gather of per-rank metrics perturbs the very
        # step times the profiler is measuring.
        distributed_history=(
            1 < ezpz.get_world_size() <= 384
            and not getattr(args, "pytorch_profiler", False)
            and not getattr(args, "pyinstrument_profiler", False)
        ),
    )
    # --8<-- [end:train_setup]

    # log_freq = max(1, steps // 100)
    assert isinstance(
        wrapped_model, (nn.Module, FSDP, DistributedDataParallel)
    ), "Model should be wrapped for training."
    base_model = (
        wrapped_model.module
        if hasattr(wrapped_model, "module")
        else wrapped_model
    )
    assert callable(getattr(base_model, "embed_tokens", None)), (
        "Model should have embed_tokens method."
    )
    is_fsdp = isinstance(wrapped_model, FSDP)
    # --8<-- [start:train_step]
    loader_iter = iter(loader)
    for step in range(steps):
        t0 = time.perf_counter()
        try:
            tokens = next(loader_iter)
        except StopIteration:
            loader_iter = iter(loader)
            tokens = next(loader_iter)
        tokens = tokens.to(device)
        t1 = time.perf_counter()
        ezpz.distributed.synchronize()
        full_param_ctx = (
            FSDP.summon_full_params(wrapped_model)
            if is_fsdp
            else nullcontext()
        )
        with full_param_ctx:
            x0 = base_model.embed_tokens(tokens)
        t = sample_timesteps(tokens.size(0), schedule, device=device)
        xt, noise = add_noise(x0, t, schedule)
        pred_noise = wrapped_model(xt, t)
        loss = torch.mean((pred_noise - noise) ** 2)
        t2 = time.perf_counter()
        ezpz.distributed.synchronize()

        loss.backward()
        optim.step()
        optim.zero_grad(set_to_none=True)
        # --8<-- [end:train_step]
        t3 = time.perf_counter()
        ezpz.distributed.synchronize()
        # Advance the torch.profiler schedule once per optimizer step.
        # No-op when not profiling (profiler is None).
        if profiler is not None:
            profiler.step()

        if step % args.log_freq == 0 or step == steps - 1:
            train_metrics = {
                "train/step": step,
                "train/loss": loss.item(),
                "train/dt": t3 - t0,
                "train/dtd": t1 - t0,
                "train/dtf": t2 - t1,
                "train/dtb": t3 - t2,
            }
            if _model_flops > 0 and (t3 - t0) > 0:
                # Step time: data + forward + backward (no optimizer).
                train_metrics["train/tflops"] = _model_flops / (t3 - t0) / 1e12
                train_metrics["train/mfu"] = compute_mfu(_model_flops, t3 - t0)
            # Device memory: empty on CPU/MPS, 4 keys on CUDA/XPU.
            train_metrics |= ezpz.get_memory_metrics(prefix="train/")
            logger.info(
                history.update(train_metrics).replace("train/", "")
            )

    # loader_iter = iter(loader)
    # for step in range(steps):
    #     try:
    #         tokens = next(loader_iter)
    #     except StopIteration:
    #         loader_iter = iter(loader)
    #         tokens = next(loader_iter)
    #     tokens = tokens.to(device)
    #     x0 = model.embed_tokens(tokens)
    #     t = sample_timesteps(tokens.size(0), schedule, device=device)
    #     xt, noise = add_noise(x0, t, schedule)
    #     pred_noise = model(xt, t)
    #     loss = torch.mean((pred_noise - noise) ** 2)
    #
    #     loss.backward()
    #     optim.step()
    #     optim.zero_grad(set_to_none=True)
    #
    #     if step % log_freq == 0 or step == steps - 1:
    #         summary = history.update({"step": step, "loss": loss.item()})
    #         logger.info(summary)
    return history, wrapped_model


# --8<-- [start:get_default_texts]
def get_default_texts() -> List[str]:
    """Return a small corpus of seed sentences for toy training."""
    return [
        "the product team ships updates every week",
        "customers ask for faster onboarding",
        "the service autoscaling keeps latency steady",
        "data pipelines need reliable monitoring",
        "large language models assist with code reviews",
        "cloud costs drop when workloads are right sized",
        "edge devices sync logs during quiet hours",
        "dashboards show live metrics for incidents",
    ]
    # --8<-- [end:get_default_texts]


# --8<-- [start:load_hf_texts]
def load_hf_texts(
    dataset_name: str,
    split: str,
    text_column: str,
    limit: int,
) -> List[str]:
    """
    Pull a small slice of text from a Hugging Face dataset for quick experiments.

    This uses only a limited number of rows (`limit`) to keep the example light.
    """
    try:
        from datasets import load_dataset  # type: ignore
    except Exception as exc:  # pragma: no cover - best-effort import
        raise RuntimeError(
            "datasets package is required for --hf-dataset usage"
        ) from exc

    logger.info(
        "Loading HF dataset %s split=%s column=%s limit=%s",
        dataset_name,
        split,
        text_column,
        limit,
    )
    dataset = load_dataset(dataset_name, split=split)
    if text_column not in list(dataset.column_names):
        raise ValueError(
            f"text_column '{text_column}' not in dataset columns {dataset.column_names}"
        )
    # `--hf-limit 0` is DOCUMENTED as "no limit (use the full dataset)", but
    # `range(0)` is empty -- so the default selected nothing and every run
    # raised "No text rows found" on a dataset that loaded fine. Measured on
    # Aurora: stanfordnlp/imdb yields 25000 rows with a `text` column, and
    # `ezpz benchmark` (which passes no --hf-limit) failed here in 14s.
    #
    # ezpz.data.hf.get_hf_text_dataset already handles `limit <= 0` this way;
    # keep the two consistent rather than inventing a third convention.
    total = len(dataset)
    n = total if limit <= 0 else min(limit, total)
    texts = [str(row[text_column]) for row in dataset.select(range(n))]
    if not texts:
        raise ValueError("No text rows found from HF dataset.")
    return texts
    # --8<-- [end:load_hf_texts]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the diffusion text example."""
    argv = argv if argv is not None else sys.argv[1:]
    parser = argparse.ArgumentParser(
        description="Tiny diffusion example for text generation.",
        formatter_class=DefaultsFormatter,
    )
    parser.add_argument(
        "--batch-size", type=int, default=int(os.environ.get("BATCH_SIZE", 8))
    )
    parser.add_argument(
        "--dtype", type=str, default=os.environ.get("DTYPE", "float32")
    )
    parser.add_argument(
        "--extra-text",
        type=str,
        nargs="*",
        default=None,
        help="Additional sentences to add to the tiny corpus.",
    )
    parser.add_argument(
        "--fsdp",
        action="store_true",
        help="Enable FSDP wrapping (requires WORLD_SIZE>1 and torch.distributed init).",
    )
    parser.add_argument(
        "--fsdp-sharding-strategy",
        type=str,
        default="full-shard",
        choices=list(ezpz.distributed.FSDP_SHARDING_STRATEGIES),
        help="FSDP sharding strategy",
    )
    parser.add_argument(
        "--hidden", type=int, default=int(os.environ.get("HIDDEN", 128))
    )
    parser.add_argument(
        "--hf-dataset",
        "--dataset",
        type=str,
        default=None,
        help="Optional Hugging Face dataset name (e.g., 'ag_news'). When set, replaces the toy corpus.",
    )
    parser.add_argument(
        "--hf-split",
        "--split",
        type=str,
        default="train",
        help="Dataset split to load.",
    )
    parser.add_argument(
        "--hf-text-column",
        "--text-column",
        type=str,
        default="text",
        help="Column containing raw text in the dataset.",
    )
    parser.add_argument(
        "--hf-limit",
        type=int,
        default=0,
        help=(
            "Maximum number of rows to sample from the HF dataset. "
            "0 (default) = no limit (use the full dataset). Pass a "
            "positive value (e.g. `--hf-limit 512`) to subsample for "
            "smoke tests."
        ),
    )
    parser.add_argument(
        "--log_freq", type=int, default=int(os.environ.get("LOG_FREQ", 1))
    )
    parser.add_argument("--outdir", type=str, default=None)
    parser.add_argument(
        "--samples", type=int, default=int(os.environ.get("SAMPLES", 3))
    )
    parser.add_argument(
        "--seed", type=int, default=int(os.environ.get("SEED", 0))
    )
    parser.add_argument(
        "--seq-len", type=int, default=int(os.environ.get("SEQ_LEN", 12))
    )
    parser.add_argument(
        "--timesteps", type=int, default=int(os.environ.get("TIMESTEPS", 64))
    )
    parser.add_argument(
        "--train-steps",
        type=int,
        default=int(os.environ.get("TRAIN_STEPS", 400)),
    )
    parser.add_argument(
        "--lr", type=float, default=float(os.environ.get("LR", 3e-3))
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        choices=sorted([*MODEL_PRESETS.keys(), *MODEL_ALIASES.keys()]),
        help=(
            "Model size preset (overrides hidden/layer/head defaults). "
            "xl/xxl/xxxl accept long-form aliases too: "
            "`xlarge`/`extra-large`, `xxlarge`/`extra-extra-large`, etc."
        ),
    )
    parser.add_argument(
        "--n-layers", type=int, default=2,
    )
    parser.add_argument(
        "--n-heads", type=int, default=4,
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Wrap the model with torch.compile after FSDP/TP wrap.",
    )
    parser.add_argument(
        "--compile-mode",
        type=str,
        default="default",
        choices=["default", "reduce-overhead", "max-autotune"],
        help=(
            "torch.compile mode (only used when --compile is set). "
            "`default` is safest. `reduce-overhead` enables cudagraphs "
            "for small models / large batches. `max-autotune` does "
            "extensive kernel search — slow startup, fastest steady state."
        ),
    )
    # Shared profiler flags (--profile / --pyinstrument-profiler / etc.),
    # consumed by profiling_context_from_args around the training loop.
    add_profiling_args(parser)
    args = parser.parse_args(argv)
    apply_model_preset(args, argv)
    return args


# --8<-- [start:main_setup]
@ezpz.timeitlogit(rank=ezpz.get_rank())
def main(args: argparse.Namespace) -> None:
    """Set up distributed training, fit the model, and log samples."""
    t0 = time.perf_counter()
    rank = ezpz.setup_torch(seed=args.seed)
    t_setup = time.perf_counter()
    if rank == 0:
        jstr = json.dumps(vars(args), indent=2, sort_keys=True, default=str)
        logger.info(f"config:\n{jstr}")
    base_dir = args.outdir if args.outdir else None
    outdir = get_example_outdir(WBPROJ_NAME, base_dir=base_dir)
    logger.info("Outputs will be saved to %s", outdir)
    # --8<-- [end:main_setup]
    # self._created_at = ezpz.distributed.broadcast(self._created_at, root=0)
    # Tracker setup is handled by History constructor above (via train_fn)
        # wandb.config.update({"args": {**vars(args)}})

    # --8<-- [start:main_data_model]
    base_texts: List[str]
    if args.hf_dataset:
        base_texts = load_hf_texts(
            dataset_name=args.hf_dataset,
            split=args.hf_split,
            text_column=args.hf_text_column,
            limit=args.hf_limit,
        )
    else:
        base_texts = get_default_texts()
        if args.extra_text:
            base_texts = base_texts + args.extra_text

    vocab, inv_vocab = build_vocab(base_texts)
    dataset = ToyTextDataset(base_texts, vocab, seq_len=args.seq_len)
    sampler = (
        DistributedSampler(dataset) if ezpz.get_world_size() > 1 else None
    )
    loader = DataLoader(
        dataset,
        sampler=sampler,
        batch_size=args.batch_size,
        shuffle=(sampler is None),
        drop_last=False,
    )

    schedule = DiffusionSchedule(timesteps=args.timesteps)
    model = DiffusionTextModel(
        vocab_size=len(vocab),
        hidden_size=args.hidden,
        max_seq_len=args.seq_len,
        timesteps=args.timesteps,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
    )
    device = ezpz.get_torch_device(as_torch_device=True)
    model.to(device)
    # --8<-- [end:main_data_model]

    # --8<-- [start:main_train]
    train_start = time.perf_counter()
    # nullcontext (prof=None) unless --profile / --pyinstrument-profiler set.
    with profiling_context_from_args(args, outdir) as prof:
        history, wrapped_model = train(
            model=model,
            loader=loader,
            schedule=schedule,
            args=args,
            steps=args.train_steps,
            lr=args.lr,
            outdir=outdir,
            profiler=prof,
        )
    train_end = time.perf_counter()

    samples = generate_text(
        wrapped_model,
        schedule,
        inv_vocab,
        seq_len=args.seq_len,
        num_samples=args.samples,
    )
    if ezpz.get_rank() == 0:
        for idx, text in enumerate(samples):
            logger.info("sample %s: %s", idx, text)
    end_time = time.perf_counter()
    timings = {
        "main/setup_torch": t_setup - t0,
        "main/train": train_end - train_start,
        "main/total": end_time - t0,
        "timings/training_start": train_start - t0,
        "timings/train_duration": train_end - train_start,
        "timings/end-to-end": end_time - t0,
    }
    logger.info("Timings: %s", timings)
    history.tracker.log(
        {
            (f"timings/{k}" if not k.startswith("timings/") else k): v
            for k, v in timings.items()
        }
    )
    if ezpz.get_rank() == 0:
        dataset = history.finalize(
            run_name=WBPROJ_NAME,
            dataset_fname="train",
            warmup=0.0,
        )
    # --8<-- [end:main_train]


# --8<-- [start:entrypoint]
if __name__ == "__main__":
    args = parse_args()
    main(args)
    ezpz.distributed.cleanup()
# --8<-- [end:entrypoint]
