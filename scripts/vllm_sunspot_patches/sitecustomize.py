"""Force vLLM's engine to run ONE batch at a time when pipeline parallelism is on.

Why: on Sunspot (xccl point-to-point across nodes) pipeline parallel deadlocks as soon as
two micro-batches are in flight: every stage-0 rank sits in `isend_tensor_dict`, every
stage-1 rank in `irecv_tensor_dict`. vLLM sizes the engine's batch queue with
`VllmConfig.max_concurrent_batches == pipeline_parallel_size`. Returning 1 makes the
engine core run steps synchronously. Concurrent requests are still batched together
inside each step; only the cross-stage overlap is given up.

Mechanism: a lazy import hook. Nothing is imported at interpreter start. When (and only
when) `vllm.config.vllm` is first imported, `VllmConfig.max_concurrent_batches` is replaced.
Enabled only if `SERVE_FORCE_SINGLE_BATCH=1`, so it is inert everywhere else.

Install: `scripts/vllm_sunspot.sh push` copies this file to `~/vllm-serve/patches/` on
Sunspot; submit with `SERVE_PYTHONPATH_PREPEND=$HOME/vllm-serve/patches` and
`-e SERVE_FORCE_SINGLE_BATCH=1`.
"""

import importlib.abc
import importlib.machinery
import os
import sys

_TARGET = "vllm.config.vllm"


def _patch(mod):
    cls = getattr(mod, "VllmConfig", None)
    if cls is None or not isinstance(cls.__dict__.get("max_concurrent_batches"), property):
        sys.stderr.write(
            "[sitecustomize] WARNING: VllmConfig.max_concurrent_batches not found; not patched\n"
        )
        return
    cls.max_concurrent_batches = property(lambda _self: 1)
    sys.stderr.write("[sitecustomize] VllmConfig.max_concurrent_batches forced to 1\n")


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, _target=None):
        if name != _TARGET:
            return None
        # Find the real spec while this finder is out of the way, then wrap its loader.
        sys.meta_path.remove(self)
        try:
            spec = importlib.machinery.PathFinder.find_spec(name, path)
        finally:
            sys.meta_path.insert(0, self)
        if spec is None or spec.loader is None:
            return None
        orig_exec = spec.loader.exec_module

        def exec_module(module, _orig=orig_exec):
            _orig(module)
            try:
                _patch(module)
            finally:
                if self in sys.meta_path:
                    sys.meta_path.remove(self)

        spec.loader.exec_module = exec_module
        return spec


if os.environ.get("SERVE_FORCE_SINGLE_BATCH") == "1":
    sys.meta_path.insert(0, _Finder())
