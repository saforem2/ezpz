"""The training step, split into ``forward_backward`` and ``optim_step``.

``ezpz.examples.fsdp_tp`` grew its step inline: batch prep, forward, loss,
``zero_grad``, ``backward``, clip and ``optimizer.step()`` all sit in one
~400-line loop body over ~25 locals. That shape can express exactly one
thing -- "one batch, one update". This module carves out the two halves so
callers can interleave them, which buys three things the fused loop could
not do:

* **gradient accumulation** -- N microbatches, then one update;
* **RL / preference losses** -- generate, score, then update, with the
  extra per-loss inputs riding along in :class:`~ezpz.tinker.types.Datum`;
* **a client API** -- the same two calls a hosted service would expose.

The one semantic change: ``zero_grad`` moves from the *top* of the update
block (``fsdp_tp.py:3416``, immediately before ``backward()``) to the *end*
of :func:`optim_step`. In the fused loop those are equivalent; once the
halves are separable they are not -- the old placement silently discarded
every gradient but the last, so accumulation was impossible. Same number
of ``zero_grad`` calls in the same order for a 1:1 caller, so an
unchanged loop behaves identically.

Everything else is moved verbatim. The state each half needs is gathered
into :class:`TrainState`, which is a plain view over objects ``train()``
already builds -- it owns nothing and constructs nothing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from time import perf_counter

import torch

import ezpz
from ezpz.tinker.types import (
    AdamParams,
    ForwardBackwardResult,
    OptimStepResponse,
    validate_loss_fn,
)

logger = ezpz.get_logger(__name__)


@dataclass
class TrainState:
    """Everything one step touches.

    A *view* over objects ``fsdp_tp.train()`` already has in scope, not a
    new owner: pass the same ``model`` / ``optimizer`` and behavior is
    unchanged. ``global_step`` is the only field this module mutates.
    """

    model: torch.nn.Module
    optimizer: torch.optim.Optimizer
    device: torch.device
    args: Any
    """The argparse Namespace. Read live rather than snapshotted: `train()`
    mutates it during setup (`fsdp_tp.py:2547`, `:2610`, `:2679`, `:2822`),
    so a copy taken earlier would be stale."""

    base_model: Optional[torch.nn.Module] = None
    """FSDP-unwrapped view, for ``base_model.output`` under fused-linear."""

    dataset: Any = None
    """Only for ``dataset.pad_id``."""

    tp_group: Any = None
    use_fused_linear: bool = False
    use_loss_parallel: bool = False
    profiler: Any = None
    global_step: int = 0

    # Loss implementations, injected by fsdp_tp so this module does not
    # import it back (that would be circular). Signatures match the
    # originals exactly.
    compute_loss: Optional[Callable[..., torch.Tensor]] = None
    localize_logits: Optional[Callable[..., torch.Tensor]] = None
    fused_linear_loss: Optional[Callable[..., torch.Tensor]] = None
    vocab_parallel_loss: Optional[Callable[..., torch.Tensor]] = None
    slice_for_sequence_parallel: Optional[Callable[..., torch.Tensor]] = None

    extras: dict[str, Any] = field(default_factory=dict)

    @property
    def output_module(self) -> torch.nn.Module:
        """The output projection the fused-linear loss calls per chunk."""
        src = self.base_model if self.base_model is not None else self.model
        out = getattr(src, "output", None)
        if out is None:
            raise AttributeError(
                "fused-linear loss needs `.output` on the (unwrapped) model; "
                f"{type(src).__name__} has none."
            )
        return out


@dataclass
class PreparedBatch:
    """A batch turned into model inputs + masked labels."""

    inp: torch.Tensor
    labels: torch.Tensor
    attn_mask: Optional[torch.Tensor] = None
    num_tokens: int = 0
    """VALID (non-ignored) targets, i.e. ``(labels != -100).sum()`` --
    the same notion ``ForwardBackwardOutput.num_tokens`` uses. Counting
    raw ``labels.numel()`` here would silently mean two different things
    by the same name; the client weights microbatches by this."""


def prepare_batch(state: TrainState, batch: Any) -> PreparedBatch:
    """Unpack, move to device, shift for causal LM, build the ignore mask.

    Verbatim from ``fsdp_tp.py:3272-3290`` (unpack/shift) and ``:3316-3332``
    (ignore mask). The SP-slicing that sat in between needs the model's
    output shape, so it happens in :func:`forward_backward` instead.
    """
    from ezpz.tinker.types import Datum, ModelInput

    attn_mask = None
    if isinstance(batch, Datum):
        # The exported, documented Tinker contract. Without this branch
        # a caller following the advertised API trips the isinstance
        # assert below before the model ever runs.
        batch = batch.model_input
    if isinstance(batch, ModelInput):
        x = torch.as_tensor(batch.token_ids, dtype=torch.long)
        if x.ndim == 1:  # a single sequence -> batch of 1
            x = x.unsqueeze(0)
    elif isinstance(batch, dict) and "input_ids" in batch:
        x = batch["input_ids"]
        attn_mask = batch.get("attention_mask")
    else:
        x = batch
    if not isinstance(x, torch.Tensor):
        raise TypeError(
            f"prepare_batch got {type(x).__name__}; expected a Tensor, a "
            "dict with 'input_ids', a ModelInput, or a Datum"
        )
    x = x.to(state.device)
    x = x.to(torch.long)
    # Both branches of the original `if args.dataset == "random"` did the
    # same shift; collapsed.
    inp = x[:, :-1]
    labels = x[:, 1:]
    inp = inp.to(state.device)
    labels = labels.to(state.device)
    if attn_mask is not None:
        attn_mask = attn_mask.to(state.device)
    return PreparedBatch(
        inp=inp,
        labels=labels,
        attn_mask=attn_mask,
        num_tokens=count_valid_tokens(state, labels, attn_mask),
    )


def count_valid_tokens(
    state: TrainState,
    labels: torch.Tensor,
    attn_mask: Optional[torch.Tensor] = None,
) -> int:
    """How many targets the loss will actually score.

    :func:`_apply_ignore_mask` runs inside :func:`forward_backward`,
    AFTER the model call -- it needs the output shape for the
    sequence-parallel slice. So at :func:`prepare_batch` time the labels
    still contain pads, and a naive ``(labels != -100).sum()`` there
    counts every one of them.

    This predicts the post-mask count from the pad id and attention mask
    without mutating anything, so callers that must size a batch BEFORE
    running it -- e.g. weighting ragged microbatches in
    :meth:`~ezpz.tinker.client.LocalTrainingClient.forward_backward` --
    get the real number. The SP slice only drops positions this rank
    does not own, so it does not change the global count.
    """
    ignore = labels == -100
    pad_id = getattr(state.dataset, "pad_id", None)
    if pad_id is not None:
        ignore = ignore | (labels == int(pad_id))
    if attn_mask is not None:
        attn_labels = (
            attn_mask[:, 1:] if attn_mask.shape[1] > 1 else attn_mask
        )
        if attn_labels.shape == labels.shape:
            ignore = ignore | (attn_labels == 0)
    return int((~ignore).sum().item())


def _apply_ignore_mask(
    state: TrainState,
    labels: torch.Tensor,
    attn_labels: Optional[torch.Tensor],
) -> torch.Tensor:
    """One ``masked_fill`` for attention-pad OR tokenizer-pad.

    Verbatim from ``fsdp_tp.py:3316-3332``. The single-fill form is a
    deliberate perf choice: two ``.clone()`` + boolean index-assigns were
    ~8.8% of an agpt-2b step in ``aten::copy_``.
    """
    pad_id = getattr(state.dataset, "pad_id", None)
    ignore_mask = None
    if attn_labels is not None:
        ignore_mask = attn_labels == 0
    if pad_id is not None:
        pad_mask = labels == int(pad_id)
        ignore_mask = pad_mask if ignore_mask is None else (ignore_mask | pad_mask)
    if ignore_mask is not None:
        labels = labels.masked_fill(ignore_mask, -100)
    return labels


def compute_loss(
    state: TrainState,
    pred: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    """Three-way dispatch, verbatim from ``fsdp_tp.py:3363-3400``.

    The mode is fixed at setup (``use_fused_linear`` / ``use_loss_parallel``
    are resolved in ``train()``), which is why this reads booleans rather
    than a string.
    """
    args = state.args
    if state.use_fused_linear:
        # `pred` is hidden states (B,T,dim); the fused loss runs the output
        # projection MODULE per row-chunk so FSDP unshards the weight and
        # routes its grad, never materializing (B,T,vocab).
        assert state.fused_linear_loss is not None
        return state.fused_linear_loss(
            pred,
            state.output_module,
            labels,
            ignore_index=-100,
            chunk_size=args.loss_chunk_size,
        )
    if state.use_loss_parallel:
        # `pred` is this rank's local [B, T, vocab/tp] shard; vocab-parallel
        # CE reduces across the TP group and needs the global vocab size to
        # compute shard bounds.
        assert state.vocab_parallel_loss is not None
        return state.vocab_parallel_loss(
            pred,
            labels,
            ignore_index=-100,
            global_vocab_size=args.vocab_size,
            tp_group=state.tp_group,
        )
    # tp>1 non-loss-parallel: `pred` is a REPLICATED DTensor but `labels` is
    # plain, so plain CE would raise "mixed torch.Tensor and DTensor".
    # Localize first (no-op at tp=1 / HF).
    assert state.compute_loss is not None
    assert state.localize_logits is not None
    return state.compute_loss(
        state.localize_logits(pred),
        labels,
        impl=args.loss_impl,
        ignore_index=-100,
        chunk_size=args.loss_chunk_size,
    )


def forward_backward(
    state: TrainState,
    batch: Any,
    loss_fn: str = "cross_entropy",
    *,
    loss_scale: float = 1.0,
    on_forward_done: Optional[
        Callable[[torch.Tensor, torch.Tensor, int], None]
    ] = None,
) -> ForwardBackwardResult:
    """Forward, loss, backward. Accumulates grads; does NOT update.

    Call repeatedly before one :func:`optim_step` to accumulate over
    microbatches. Note ``zero_grad`` is deliberately absent -- it belongs
    to :func:`optim_step`, which is what makes accumulation work.

    Args:
        loss_scale: multiplies the loss before ``backward()``. Pass
            ``1/N`` when accumulating N microbatches so the summed
            gradient matches a single batch of the same total size.
        on_forward_done: invoked as ``fn(pred, labels, local_seq_len)``
            after the forward pass and label masking, before the loss
            -- and after ``t1_barrier`` is taken, so the barrier is
            already set when the callback runs. Two callers need this
            point:

            * ``fsdp_tp``'s first-step debug probes (``track_logits``,
              ``loss_inputs``) inspect ``pred``/``labels``.
            * the ``t1`` barrier itself is drawn here unconditionally, so
              ``train/dtf`` / ``train/dtb`` keep their meanings with or
              without this hook.

            Passing the tensors to a callback rather than returning them
            keeps this function from retaining a reference to a
            ``(B,T,vocab)`` tensor after the step -- at agpt's 256K vocab
            that is multiple GB.

    Returns:
        A :class:`ForwardBackwardResult`: the unscaled loss (so the
        number a caller logs is comparable regardless of accumulation),
        the token count, ``t1_barrier`` (``perf_counter()`` taken after a
        ``synchronize()`` at the forward/backward split point), and this
        rank's ``local_seq_len``.
    """
    validate_loss_fn(loss_fn)
    prepared = prepare_batch(state, batch)
    inp, labels = prepared.inp, prepared.labels

    # fused-linear wants hidden states, everything else wants logits.
    if state.use_fused_linear:
        pred = state.model(inp, return_hidden=True)
    else:
        pred = state.model(inp)
    # HF causal-LM models return a dataclass; ezpz's Transformer returns
    # logits directly.
    if hasattr(pred, "logits"):
        pred = pred.logits

    # dim-1 is the (SP-local) sequence length either way.
    local_seq_len = pred.shape[1]
    attn_labels = None
    if labels.shape[1] != local_seq_len:
        assert state.slice_for_sequence_parallel is not None
        labels = state.slice_for_sequence_parallel(labels, local_seq_len)
    if prepared.attn_mask is not None:
        attn_mask = prepared.attn_mask
        attn_labels = attn_mask[:, 1:] if attn_mask.shape[1] > 1 else attn_mask
        if attn_labels.shape[1] != local_seq_len:
            assert state.slice_for_sequence_parallel is not None
            attn_labels = state.slice_for_sequence_parallel(
                attn_labels, local_seq_len
            )
    labels = _apply_ignore_mask(state, labels, attn_labels)

    # The forward/backward split point. Draw the `t1` barrier here
    # unconditionally (so train/dtf and train/dtb keep their meanings
    # with or without a callback), then fire the callback -- the callback
    # is for probes/logging only and sees `t1_barrier` already set.
    ezpz.distributed.synchronize()
    t1 = perf_counter()
    if on_forward_done is not None:
        on_forward_done(pred, labels, local_seq_len)

    loss = compute_loss(state, pred, labels)
    (loss * loss_scale if loss_scale != 1.0 else loss).backward()

    return ForwardBackwardResult(
        loss=float(loss.detach()),
        num_tokens=int((labels != -100).sum().item()),
        metrics={
            "local_seq_len": float(local_seq_len),
            # FULL pre-shard sequence length, i.e. `inp.shape[1]`. Callers
            # need this (not local_seq_len) for a rank-invariant global
            # token count: under sequence parallelism local_seq_len is
            # only this rank's slice.
            "input_seq_len": float(prepared.inp.shape[1]),
        },
        t1_barrier=t1,
        local_seq_len=int(local_seq_len),
    )


def optim_step(
    state: TrainState,
    adam_params: Optional[AdamParams] = None,
    *,
    before_zero_grad: Optional[Callable[[], None]] = None,
) -> OptimStepResponse:
    """Clip, update, advance the profiler, then zero the grads.

    Verbatim from ``fsdp_tp.py:3418-3423`` (clip + step) and ``:3433-3437``
    (step counter + profiler), with ``zero_grad`` moved here from
    ``:3416``.

    Args:
        adam_params: when given, ``learning_rate`` and ``grad_clip_norm``
            are applied to this step -- which is how an RL loop varies
            them without rebuilding the optimizer. When ``None``, the
            optimizer's existing LR and ``args.max_grad_norm`` are used,
            reproducing the current behavior exactly.
        before_zero_grad: optional hook invoked after ``optimizer.step()``
            but before ``zero_grad`` -- the only point where gradients are
            already clipped yet still attached to the parameters. Use it to
            capture post-clip grad statistics (e.g. ``fsdp_tp``'s
            ``grad/*`` metrics). Runs on every call; exceptions propagate.
    """
    args = state.args
    clip = args.max_grad_norm
    if adam_params is not None:
        clip = adam_params.grad_clip_norm
        for group in state.optimizer.param_groups:
            group["lr"] = adam_params.learning_rate

    grad_norm_preclip = None
    if clip and clip > 0:
        grad_norm_preclip = torch.nn.utils.clip_grad_norm_(
            state.model.parameters(), clip
        )
    state.optimizer.step()
    if before_zero_grad is not None:
        # Grads are post-clip here and still attached; zero_grad (below)
        # would detach them, so any consumer of `.grad` must run now.
        before_zero_grad()
    state.global_step += 1
    # Advance the torch.profiler schedule once per OPTIMIZER step (not per
    # microbatch). No-op when not profiling.
    if state.profiler is not None:
        state.profiler.step()
    # Moved from the top of the old update block: with the halves split,
    # zeroing before backward would discard every accumulated microbatch
    # but the last.
    state.optimizer.zero_grad(set_to_none=True)

    return OptimStepResponse(
        step=state.global_step,
        grad_norm=(
            float(grad_norm_preclip) if grad_norm_preclip is not None else None
        ),
        learning_rate=float(state.optimizer.param_groups[0]["lr"]),
    )
