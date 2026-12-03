"""
profile.py

Sam Foreman
[2024-06-21]

- `get_context_manager`
- `PyInstrumentProfiler`
- `range`

which can be used as a context manager to profile a block of code, e.g.


```python
# test.py


def main():
    print("Hello!")
    from ezpz.profile import get_context_manager

    # NOTE:
    # 1. if `rank` is passed to `get_context_manager`:
    #        - it will ONLY be instantiated if rank == 0,
    #          otherwise, it will return a contextlib.nullcontext() instance.
    # 2. if `strict=True`:
    #        - only run if "PYINSTRUMENT_PROFILER=1" in environment
    cm = get_context_manager(rank=RANK, strict=False)
    with cm:
        main()


if __name__ == "__main__":
    main()
```

"""

import datetime
import logging
import os
import time
from pathlib import Path
from typing import Any, Callable, Optional

import torch
import torch.profiler
from torch.profiler import (
    ProfilerAction,
    ProfilerActivity,
    profile,
    record_function,
)

import ezpz

logger = logging.getLogger(__name__)

from contextlib import AbstractContextManager, nullcontext


def _cuda_nvtx_range():
    """Return ``(push, pop)`` for CUDA's NVTX, or ``None`` if unavailable."""
    try:
        import torch.cuda.nvtx as nvtx
    except ImportError:
        return None
    if not hasattr(nvtx, "range_push") or not hasattr(nvtx, "range_pop"):
        return None
    return nvtx.range_push, nvtx.range_pop


def _xpu_itt_range():
    """Return ``(push, pop)`` for Intel's ITT, or ``None`` if unavailable."""
    try:
        from torch.profiler import itt
    except ImportError:
        return None
    if not hasattr(itt, "range_push") or not hasattr(itt, "range_pop"):
        return None
    return itt.range_push, itt.range_pop


_VENDOR_RANGE_FACTORIES: dict[str, Callable[[], tuple[Callable, Callable] | None]] = {
    "cuda": _cuda_nvtx_range,
    "xpu": _xpu_itt_range,
}

# Devices we've already warned about (vendor API present at import time but
# failing at call time, e.g. a CPU-only build). Keeps a hot training loop
# from emitting one warning per step.
_vendor_range_warned: set[str] = set()


def _vendor_range(device_type: str):
    """Return ``(push, pop)`` for ``device_type``, or ``None``.

    ``None`` means "record_function only" — either the device has no
    vendor range API (cpu/mps/…) or the import failed. Call-time failures
    are handled by the caller (see :func:`range`).
    """
    factory = _VENDOR_RANGE_FACTORIES.get(device_type)
    if factory is None:
        return None
    try:
        return factory()
    except Exception:  # noqa: BLE001 — any import-time failure => skip vendor range
        logger.debug("Vendor range API for %r unavailable", device_type, exc_info=True)
        return None


class _RangeContext(AbstractContextManager):
    """Context manager backing :func:`range`.

    Emits a ``torch.autograd.profiler.record_function`` annotation (so the
    label shows up in ``key_averages()`` and chrome traces) plus the
    vendor-specific timeline range for the detected device:

    - ``cuda`` -> :func:`torch.cuda.nvtx.range_push` / ``range_pop``
    - ``xpu``  -> :func:`torch.profiler.itt.range_push` / ``range_pop``
    - anything else -> ``record_function`` only

    The vendor call is skipped (not fatal) when its import or the call
    itself fails — e.g. a CUDA-less torch build where ``torch.cuda.nvtx``
    raises ``RuntimeError``.
    """

    def __init__(self, name: str, device_type: str | None) -> None:
        self.name = name
        self.device_type = device_type
        self._record: Optional[AbstractContextManager] = None
        self._vendor_pop: Optional[Callable[[], Any]] = None

    def __enter__(self) -> None:
        device = self.device_type
        if device is None:
            device = ezpz.get_torch_device_type()
        # Keep the resolved device on the instance so __exit__ logs correctly.
        self.device_type = device
        self._record = record_function(self.name)
        self._record.__enter__()
        vendor = _vendor_range(device)
        if vendor is not None:
            push, pop = vendor
            try:
                push(self.name)
            except Exception:  # noqa: BLE001 — vendor API may raise at call time
                if device not in _vendor_range_warned:
                    _vendor_range_warned.add(device)
                    logger.debug(
                        "Vendor range push failed for device %r; "
                        "falling back to record_function only",
                        device,
                        exc_info=True,
                    )
                self._vendor_pop = None
            else:
                self._vendor_pop = pop
        return None

    def __exit__(self, exc_type, exc_value, traceback) -> bool:
        if self._vendor_pop is not None:
            try:
                self._vendor_pop()
            except Exception:  # noqa: BLE001 — never mask the body's exception
                logger.debug(
                    "Vendor range pop failed for device %r",
                    self.device_type,
                    exc_info=True,
                )
            self._vendor_pop = None
        record, self._record = self._record, None
        if record is not None:
            record.__exit__(exc_type, exc_value, traceback)
        return False


def range(name: str, *, device_type: str | None = None) -> AbstractContextManager:
    """Annotate a region of code for profilers.

    Emits a ``torch.autograd.profiler.record_function(name)`` (visible in
    ``key_averages()`` and in the chrome trace) plus the vendor timeline
    range for the active device:

    * ``cuda`` → ``torch.cuda.nvtx.range_push``/``range_pop``
      (``nsys stats --report nvtx_sum``; also visible in the Nsight Systems UI)
    * ``xpu``  → ``torch.profiler.itt.range_push``/``range_pop``
      (``unitrace --chrome-itt-logging`` emits the ITT ranges into the
      chrome trace JSON)
    * anything else → ``record_function`` only

    Args:
        name (str): Label shown in the trace / profiler table.
        device_type (str | None): One of ``"cuda"``, ``"xpu"``, ``"cpu"``, …
            ``None`` (default) auto-detects via :func:`ezpz.get_torch_device_type`.
            An unknown/unsupported value yields ``record_function`` only.

    Returns:
        AbstractContextManager: a context manager yielding ``None``.

    Example:
        >>> from ezpz.profile import range
        >>> with range("forward"):
        ...     output = model(batch)
        >>> with range("backward"):
        ...     loss.backward()
        >>> with range("optimizer"):
        ...     optimizer.step()
    """
    return _RangeContext(name, device_type)


def _table_sort_key(device_type: str) -> str:
    """Pick a valid ``key_averages().table(sort_by=...)`` column.

    The torch profiler only records ``self_{cpu,cuda,xpu}_time_total`` (the
    only device activities :func:`get_torch_profiler` adds).
    :func:`ezpz.get_torch_device_type` can return ``"mps"`` (or another
    accelerator we don't profile), for which no ``self_<dev>_time_total``
    column exists -> ``AttributeError`` in ``key_averages().table()``. Map
    only cuda/xpu to their column; everything else (mps, cpu, ...) sorts by
    CPU. Pure string map (no ``is_available()`` re-probe, which can itself
    raise on some accelerator stacks).
    """
    if device_type in ("cuda", "xpu"):
        return f"self_{device_type}_time_total"
    return "self_cpu_time_total"


def get_profiling_context(
    profiler_type: str,
    wait: int,
    warmup: int,
    active: int,
    repeat: int,
    rank_zero_only: bool,
    record_shapes: bool = True,
    with_stack: bool = False,
    with_flops: bool = True,
    with_modules: bool = True,
    acc_events: bool = False,
    profile_memory: bool = False,
    outdir: Optional[str | Path | os.PathLike] = None,
    strict: Optional[bool] = True,
) -> AbstractContextManager:
    """
    Returns a context manager for profiling code blocks using either
    PyTorch Profiler or PyInstrument.

    Args:
        profiler_type (str): The type of profiler to use.
            Must be one of ['torch', 'pyinstrument'].
        wait (int): The number of steps to wait before starting profiling.
        warmup (int): The number of warmup steps before profiling starts.
        active (int): The number of active profiling steps.
        repeat (int): The number of times to repeat the profiling schedule.
        rank_zero_only (bool): If True, the profiler will only run on rank 0.
            Defaults to True.
        record_shapes (bool): If True, shapes of tensors are recorded.
            Defaults to True.
        with_stack (bool): If True, stack traces are recorded.
            Defaults to False.
        with_flops (bool): If True, FLOPs are recorded.
            Defaults to True.
        with_modules (bool): If True, module information is recorded.
            Defaults to True.
        acc_events (bool): If True, accumulated events are recorded.
            Defaults to False.
        profile_memory (bool): If True, memory profiling is enabled.
            Defaults to False.
        outdir (Optional[str | Path | os.PathLike]): The output directory
            for saving profiles. Defaults to `ezpz.OUTPUTS_DIR`.
        strict (Optional[bool]): If True, the profiler will only run if
            "PYINSTRUMENT_PROFILER" is set in the environment. Defaults to True.
    Returns:
        AbstractContextManager: A context manager that starts and stops
            the profiler.
    """
    if profiler_type not in {"pt", "pytorch", "torch", "pyinstrument"}:
        raise ValueError(
            f"Invalid profiling type: {profiler_type}. "
            "Must be one of ['torch', 'pyinstrument']"
        )
    outdir_fallback = Path(os.getcwd()).joinpath("ezpz", "torch_profiles")
    outdir = outdir_fallback if outdir is None else outdir
    _ = Path(outdir).mkdir(parents=True, exist_ok=True)
    if profiler_type in {"torch", "pytorch", "pt"}:

        def trace_handler(p: torch.profiler.profile):
            """Export the trace first, then log the table (so a table bug doesn't destroy the trace; #272)."""
            # Export before key_averages — key_averages can RecursionError on deep stacks (Aurora)
            fname: str = "-".join(  # noqa: F811 — intentional shadowing
                [
                    "torch-profiler",
                    f"rank{ezpz.get_rank()}",
                    f"step{p.step_num}",
                    f"{ezpz.get_timestamp()}",
                ]
            )
            trace_output = Path(outdir).joinpath(f"{fname}.json")
            logger.info(
                f"Saving torch profiler trace to: {trace_output.as_posix()}"
            )
            p.export_chrome_trace(trace_output.as_posix())
            sort_key = _table_sort_key(ezpz.get_torch_device_type())
            try:
                logger.info(
                    "\n"
                    + p.key_averages().table(sort_by=sort_key, row_limit=-1)
                )
            except RecursionError:
                logger.warning(
                    "key_averages().table() hit RecursionError (deep --with-stack tree); trace was still saved"
                )

        schedule = torch.profiler.schedule(
            wait=wait,
            warmup=warmup,
            active=active,
            repeat=repeat,
        )

        return get_torch_profiler(
            rank=ezpz.get_rank(),
            schedule=schedule,
            on_trace_ready=trace_handler,
            rank_zero_only=rank_zero_only,
            profile_memory=profile_memory,
            record_shapes=record_shapes,
            with_stack=with_stack,
            with_flops=with_flops,
            with_modules=with_modules,
            acc_events=acc_events,
        )

    if profiler_type == "pyinstrument":
        # Forward outdir + rank_zero_only so pyinstrument honors the
        # requested output directory and rank gating (previously dropped,
        # so pyinstrument profiles always landed in the default dir).
        return get_context_manager(
            rank=ezpz.get_rank(),
            outdir=(None if outdir is None else os.fspath(outdir)),
            strict=strict,
            rank_zero_only=rank_zero_only,
        )

    raise ValueError(
        f"Invalid profiling type: {profiler_type}. "
        "Must be one of ['torch', 'pyinstrument']"
    )


def profiling_context_from_args(
    args: Any,
    outdir: Optional[str | Path | os.PathLike] = None,
) -> AbstractContextManager:
    """Build a profiling context manager from parsed CLI ``args``.

    Thin adapter over :func:`get_profiling_context` that maps the shared
    profiler flag-set (see :func:`ezpz.cli.flags.add_profiling_args`) onto
    the context-manager call, so every ``ezpz.examples.*`` module wires
    profiling the same way:

    .. code-block:: python

        with profiling_context_from_args(args, outdir) as prof:
            train(..., profiler=prof)
        # in the loop:  if prof is not None: prof.step()

    Returns a :func:`contextlib.nullcontext` (whose ``as`` target is
    ``None``) when neither ``--profile`` nor ``--pyinstrument-profiler``
    was passed (and ``PYINSTRUMENT_PROFILER`` is unset), so the default
    code path is completely unaffected.

    ``getattr`` defaults mirror :func:`add_profiling_args` so this is
    safe to call even on a namespace that only set a subset of the flags.

    Backward-compatible activation: the ``PYINSTRUMENT_PROFILER`` env var
    also turns on the pyinstrument profiler even with no flag, matching
    the long-standing :func:`get_context_manager` ``strict`` behavior.

    Args:
        args: Parsed argparse namespace (or any object exposing the
            profiler attributes as fields).
        outdir: Directory for profiler output. Defaults to
            ``get_profiling_context``'s own fallback when ``None``.

    Returns:
        AbstractContextManager: torch / pyinstrument profiler context, or
        ``nullcontext()`` when profiling was not requested.
    """
    pyinstrument = bool(getattr(args, "pyinstrument_profiler", False))
    pytorch = bool(getattr(args, "pytorch_profiler", False))
    # Honor the legacy env-var opt-in so callers that relied on
    # PYINSTRUMENT_PROFILER=1 (no flag) keep working.
    if os.environ.get("PYINSTRUMENT_PROFILER") is not None:
        pyinstrument = True
    if not (pyinstrument or pytorch):
        return nullcontext()
    return get_profiling_context(
        # torch profiler wins if both flags are somehow set: it produces
        # the per-op chrome trace that the schedule flags are about.
        profiler_type=("torch" if pytorch else "pyinstrument"),
        wait=int(getattr(args, "pytorch_profiler_wait", 1)),
        warmup=int(getattr(args, "pytorch_profiler_warmup", 2)),
        active=int(getattr(args, "pytorch_profiler_active", 3)),
        repeat=int(getattr(args, "pytorch_profiler_repeat", 5)),
        rank_zero_only=bool(getattr(args, "rank_zero_only", False)),
        record_shapes=bool(getattr(args, "record_shapes", True)),
        with_stack=bool(getattr(args, "with_stack", False)),
        with_flops=bool(getattr(args, "with_flops", True)),
        with_modules=bool(getattr(args, "with_modules", True)),
        acc_events=bool(getattr(args, "acc_events", False)),
        profile_memory=bool(getattr(args, "profile_memory", True)),
        outdir=outdir,
        # The torch path ignores `strict`; for pyinstrument, passing
        # `--pyinstrument-profiler` is itself the opt-in, so don't also
        # require the PYINSTRUMENT_PROFILER env var.
        strict=not pyinstrument,
    )


def get_context_manager(
    rank: Optional[int] = None,
    outdir: Optional[str] = None,
    strict: Optional[bool] = True,
    *,
    profiler_type: str = "pyinstrument",
    rank_zero_only: bool = True,
    **profile_kwargs: Any,
) -> AbstractContextManager:
    """
    Returns a context manager for profiling code blocks using PyInstrument.

    Args:
        rank (Optional[int]): The rank of the process (default: None).
            If provided, the profiler will only run if rank is 0.
        outdir (Optional[str]): The output directory for saving profiles.
            Defaults to `ezpz.OUTPUTS_DIR`.
        strict (Optional[bool]): If True, the profiler will only run if
            "PYINSTRUMENT_PROFILER" is set in the environment.
            Defaults to True.

    Returns:
        AbstractContextManager: A context manager that starts and stops
            the PyInstrument profiler.
    """
    if profiler_type != "pyinstrument":
        return get_profiling_context(
            profiler_type=profiler_type,
            wait=profile_kwargs.get("wait", 0),
            warmup=profile_kwargs.get("warmup", 0),
            active=profile_kwargs.get("active", 1),
            repeat=profile_kwargs.get("repeat", 1),
            rank_zero_only=rank_zero_only,
            record_shapes=profile_kwargs.get("record_shapes", True),
            # Off unless asked for: deep FSDP2+TP stacks make key_averages()
            # raise RecursionError on XPU (#275).
            with_stack=profile_kwargs.get("with_stack", False),
            with_flops=profile_kwargs.get("with_flops", True),
            with_modules=profile_kwargs.get("with_modules", True),
            acc_events=profile_kwargs.get("acc_events", False),
            profile_memory=profile_kwargs.get("profile_memory", False),
            outdir=outdir,
            strict=strict,
        )

    if rank_zero_only and rank not in (None, 0):
        return nullcontext()

    d = ezpz.OUTPUTS_DIR if outdir is None else outdir
    fp = Path(d)
    fp = fp.joinpath("ezpz", "pyinstrument_profiles")

    if strict and os.environ.get("PYINSTRUMENT_PROFILER", None) is None:
        return nullcontext()

    return PyInstrumentProfiler(
        rank=rank,
        outdir=fp.as_posix(),
        rank_zero_only=rank_zero_only,
    )


def get_torch_profiler(
    rank: Optional[int] = None,
    schedule: Optional[Callable[[int], ProfilerAction]] = None,
    on_trace_ready: Optional[Callable] = None,
    rank_zero_only: bool = True,
    profile_memory: bool = False,
    record_shapes: bool = True,
    with_stack: bool = False,
    with_flops: bool = True,
    with_modules: bool = True,
    acc_events: bool = False,
):
    """
    A thin wrapper around `torch.profiler.profile` that:

    1. Supports automatic device detection {CPU, CUDA, XPU}
    2. Runs on rank 0 only (by default)
       - To run from _all_ ranks, set `rank_zero_only=False`

    Args:
        rank (Optional[int]): The rank of the process (default: None).
            If provided, the profiler will only run if rank is 0.
        schedule (Optional[Callable[[int], ProfilerAction]]): A callable
            that returns a `ProfilerAction` for the profiler schedule.
        on_trace_ready (Optional[Callable]): A callback function that is
            called when the trace is ready.
        rank_zero_only (bool): If True, the profiler will only run on rank 0.
            Defaults to True.
        profile_memory (bool): If True, memory profiling is enabled.
            Defaults to False.
        record_shapes (bool): If True, shapes of tensors are recorded.
            Defaults to True.
        with_stack (bool): If True, stack traces are recorded.
            Defaults to False: on XPU, deep FSDP2 + TP stacks make
            ``key_averages()`` raise ``RecursionError`` (#275).
        with_flops (bool): If True, FLOPs are recorded.
            Defaults to True.
        with_modules (bool): If True, module information is recorded.
            Defaults to True.
        acc_events (bool): If True, accumulated events are recorded.
            Defaults to False.
    Returns:
        torch.profiler.profile: A profiler context manager that can be used
            to profile code blocks.
    """
    if rank_zero_only and (rank is None or rank != 0):
        return nullcontext()

    activities = [ProfilerActivity.CPU]
    if torch.cuda.is_available():
        activities.append(ProfilerActivity.CUDA)
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        activities.append(ProfilerActivity.XPU)
    return profile(
        activities=activities,
        schedule=schedule,
        on_trace_ready=on_trace_ready,
        record_shapes=record_shapes,
        profile_memory=profile_memory,
        with_stack=with_stack,
        with_flops=with_flops,
        with_modules=with_modules,
        # use_cuda=(torch.cuda.is_available()),
        # acc_events=acc_events,
    )


class PyInstrumentProfiler:
    def __init__(
        self,
        rank: Optional[int] = None,
        outdir: Optional[str] = None,
        rank_zero_only: bool = False,
        **_: Any,
    ):
        try:
            import pyinstrument  # pyright: ignore
        except ImportError:
            pyinstrument = None  # type:ignore
        if pyinstrument is None:
            self.profiler = None
            logger.critical(
                "Unable to import 'pyinstrument', not running profiles!!"
            )
            logger.error(
                "To run with 'pyinstrument',"
                "run: 'python3 -m pip install pyinstrument'"
            )
        else:
            if rank_zero_only and rank not in (None, 0):
                self.profiler = None
            else:
                self.profiler = (
                    pyinstrument.Profiler()
                    if (rank is None or rank == 0)
                    else None
                )
        self._start = time.perf_counter_ns()
        # Honor the requested outdir (callers pass one through
        # get_context_manager); fall back to cwd when none is given.
        self.outdir = (
            Path(outdir)
            if outdir is not None
            else Path(os.getcwd()).joinpath("ezpz_pyinstrument_profiles")
        )
        self.outdir.mkdir(exist_ok=True, parents=True)

    def __enter__(self):
        self._start = time.perf_counter_ns()
        if self.profiler is not None:
            self.profiler.start()

    def __exit__(self, type, value, traceback):  # noqa
        dtpyinstrument = (time.perf_counter_ns() - self._start) / (10**9)
        if self.profiler is not None:
            self.profiler.stop()
            self.profiler.print(
                color=True, timeline=True
            )  # , time='percent_of_total')
            now = datetime.datetime.now().strftime("%Y-%m-%d-%H%M%S")
            html_fp = Path(self.outdir).joinpath(
                f"pyinstrument-profile-{now}.html"
            )
            text_fp = Path(self.outdir).joinpath(
                f"pyinstrument-profile-{now}.txt"
            )
            logger.info(
                " ".join(
                    [
                        "Saving pyinstrument profile output to:",
                        f"{self.outdir.as_posix()}",
                    ]
                )
            )
            logger.info(
                " ".join(
                    [
                        "PyInstrument profile saved (as html) to: ",
                        f"{html_fp.as_posix()}",
                    ]
                )
            )
            logger.info(
                " ".join(
                    [
                        "PyInstrument profile saved (as text) to: ",
                        f"{text_fp.as_posix()}",
                    ]
                )
            )
            self.profiler.write_html(html_fp)
            ptext = self.profiler.output_text(unicode=True, color=True)
            with text_fp.open("w") as f:
                f.write(ptext)
            logger.info(
                " ".join(
                    [
                        "Finished with pyinstrument profiler.",
                        f"Took: {dtpyinstrument:.5f}s",
                    ]
                )
            )
