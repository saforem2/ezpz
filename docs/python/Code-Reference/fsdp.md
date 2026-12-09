# `ezpz.fsdp`

- See [ezpz/`fsdp.py`](https://github.com/saforem2/ezpz/blob/main/src/ezpz/fsdp.py)

FSDP2 (`fully_shard`) audit helpers for the silent failure mode where a
trainable parameter sits outside every `fully_shard` root. Such a parameter
is never reduce-scattered: each rank keeps a full, diverging copy of its
gradient, and training drifts with no error raised.

## Typical use

Call after wrapping, before the training loop:

```python
import ezpz

model = ...
model = ezpz.wrap_model_for_fsdp2(model, dtype="bf16")

from ezpz.fsdp import assert_trainable_sharded
assert_trainable_sharded(model, context="before optimizer.step")
```

`assert_trainable_sharded` raises `RuntimeError` naming the offending
parameter names (and the remediation) if any trainable parameter is not
managed by a `fully_shard` root. A `fully_shard` root at the model root
covers everything beneath it; otherwise each wrapping unit manages exactly
its own subtree.

## API

### `unmanaged_trainable_params(model) -> list[str]`

Returns the sorted qualified names of trainable parameters not managed by any
`fully_shard` root. Empty list means fully sharded. Raises `RuntimeError` if
the running PyTorch has no `torch.distributed.fsdp.FSDPModule` (i.e. FSDP2 is
unavailable).

### `assert_trainable_sharded(model, *, context="") -> None`

Same detection, as a hard stop. `context` is included in the error message to
identify the call site.

::: ezpz.fsdp
