"""FSDP2 (``fully_shard``) audit helpers.

A model wrapped with :func:`torch.distributed.fsdp.fully_shard` can
silently leave some trainable parameters outside every
``fully_shard``-managed module.  Those parameters are never
reduce-scattered during backward: their gradients are produced locally
and each rank keeps a full, diverging copy, so training drifts without
any error being raised.

This module provides :func:`unmanaged_trainable_params` and
:func:`assert_trainable_sharded` to detect that situation up front.
Point them at a model after sharding and before the training loop:

.. code-block:: python

    from ezpz.fsdp import assert_trainable_sharded

    model = ...  # build model
    wrap_model_for_fsdp2(model)
    assert_trainable_sharded(model, context="pre-training")
"""

from __future__ import annotations

import torch

try:  # torch >= 2.4
    from torch.distributed.fsdp import FSDPModule
except ImportError:  # pragma: no cover - older torch builds
    FSDPModule = None  # type: ignore[assignment, misc]

__all__ = [
    "unmanaged_trainable_params",
    "assert_trainable_sharded",
]


def unmanaged_trainable_params(model: torch.nn.Module) -> list[str]:
    """Return the qualified names of trainable params outside every FSDP2 root.

    A *root* is a module in ``model.named_modules()`` that is an instance
    of :class:`torch.distributed.fsdp.FSDPModule`.  A parameter with
    qualified name ``n`` is *managed* iff its owner module
    (``n.rpartition(".")[0]``) equals a root or starts with ``root + "."``,
    or a root is ``""`` (the model itself is a ``fully_shard`` root, which
    manages everything).

    Args:
        model: The (possibly sharded) model to audit.

    Returns:
        Sorted list of qualified parameter names that are trainable but not
        managed by any ``fully_shard`` root.  Empty when every trainable
        parameter is managed (or there are none).

    Raises:
        RuntimeError: If FSDP2 is unavailable in this PyTorch build.
    """
    if FSDPModule is None:
        raise RuntimeError(
            "FSDP2 (torch.distributed.fsdp) is unavailable in this PyTorch build"
        )

    trainable = [
        name for name, param in model.named_parameters() if param.requires_grad
    ]
    if not trainable:
        return []

    roots = [
        name
        for name, module in model.named_modules()
        if isinstance(module, FSDPModule)
    ]
    if not roots:
        return sorted(trainable)

    if "" in roots:
        # The model itself is a fully_shard root: everything is managed.
        return []

    root_prefixes = tuple(root + "." for root in roots)
    unmanaged = []
    for name in trainable:
        owner = name.rpartition(".")[0]
        if owner not in roots and not owner.startswith(root_prefixes):
            unmanaged.append(name)
    return sorted(unmanaged)


def assert_trainable_sharded(
    model: torch.nn.Module, *, context: str = ""
) -> None:
    """Raise if any trainable parameter is not managed by a ``fully_shard`` root.

    Args:
        model: The (possibly sharded) model to audit.
        context: Optional label (e.g. phase or run name) included in the
            error message to help locate the offending call site.

    Raises:
        RuntimeError: If any trainable parameter is not managed by any
            ``fully_shard`` module.
    """
    unmanaged = unmanaged_trainable_params(model)
    if not unmanaged:
        return None
    where = f" ({context})" if context else ""
    shown = ", ".join(unmanaged[:8])
    more = f" (+{len(unmanaged) - 8} more)" if len(unmanaged) > 8 else ""
    raise RuntimeError(
        f"{len(unmanaged)} trainable parameter(s) not managed by any "
        f"fully_shard module{where}: {shown}{more}. "
        "Parameters outside every fully_shard root are never reduce-scattered "
        "during backward, so their gradients diverge silently across ranks. "
        "Remedy: wrap the owning modules with fully_shard / wrap_model_for_fsdp2, "
        "or freeze the params (requires_grad_(False)) if they are not meant to train."
    )
