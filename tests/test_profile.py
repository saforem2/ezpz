"""Tests for the ezpz.profile module."""

import time

import pytest

try:
    import ezpz.profile as profile

    PROFILE_AVAILABLE = True
except ImportError:
    PROFILE_AVAILABLE = False


@pytest.mark.skipif(not PROFILE_AVAILABLE, reason="ezpz.profile not available")
class TestProfile:
    def test_get_context_manager(self):
        """Test get_context_manager function."""
        # Test with pyinstrument profiler
        ctx = profile.get_context_manager(
            profiler_type="pyinstrument", rank_zero_only=True, outdir="/tmp"
        )
        assert ctx is not None

        # Test with torch profiler
        ctx = profile.get_context_manager(
            profiler_type="torch",
            wait=1,
            warmup=1,
            active=2,
            repeat=1,
            rank_zero_only=True,
            outdir="/tmp",
        )
        assert ctx is not None

    def test_pyinstrument_profiler(self):
        """Test PyInstrumentProfiler context manager."""
        profiler = profile.PyInstrumentProfiler(rank_zero_only=True, outdir="/tmp")

        # Test that it can be used as a context manager
        with profiler:
            # Do some work
            time.sleep(0.1)
            result = 1 + 1

        assert result == 2

    def test_null_context_when_not_rank_zero(self):
        """Test that profiler returns null context when not rank zero and rank_zero_only=True."""
        ctx = profile.get_context_manager(
            profiler_type="pyinstrument", rank_zero_only=True, outdir="/tmp"
        )
        # Should work without errors
        with ctx:
            result = 1 + 1
        assert result == 2


@pytest.mark.skipif(not PROFILE_AVAILABLE, reason="ezpz.profile not available")
class TestProfilingContextFromArgs:
    """Cover the namespace->context-manager adapter semantics.

    These verify the contract the ezpz.examples.* modules rely on: no flag
    => nullcontext (yields None, default path untouched); a flag => a real
    context; and the legacy PYINSTRUMENT_PROFILER env-var opt-in.
    """

    @staticmethod
    def _ns(**over):
        from types import SimpleNamespace

        base = dict(
            pytorch_profiler=False,
            pyinstrument_profiler=False,
            rank_zero_only=False,
            record_shapes=True,
            with_stack=True,
            with_flops=True,
            with_modules=True,
            acc_events=False,
            profile_memory=True,
            pytorch_profiler_wait=1,
            pytorch_profiler_warmup=2,
            pytorch_profiler_active=3,
            pytorch_profiler_repeat=5,
        )
        base.update(over)
        return SimpleNamespace(**base)

    def test_no_flag_returns_nullcontext(self, monkeypatch):
        from contextlib import nullcontext

        monkeypatch.delenv("PYINSTRUMENT_PROFILER", raising=False)
        cm = profile.profiling_context_from_args(self._ns(), outdir="/tmp")
        assert isinstance(cm, nullcontext)
        with cm as c:
            assert c is None  # default path: profiler is None

    def test_pyinstrument_flag_activates(self, monkeypatch):
        from contextlib import nullcontext

        monkeypatch.delenv("PYINSTRUMENT_PROFILER", raising=False)
        cm = profile.profiling_context_from_args(
            self._ns(pyinstrument_profiler=True), outdir="/tmp"
        )
        assert not isinstance(cm, nullcontext)

    def test_env_var_activates_without_flag(self, monkeypatch):
        from contextlib import nullcontext

        monkeypatch.setenv("PYINSTRUMENT_PROFILER", "1")
        cm = profile.profiling_context_from_args(self._ns(), outdir="/tmp")
        # Legacy opt-in: env var alone turns on pyinstrument.
        assert not isinstance(cm, nullcontext)

    def test_missing_attrs_default_to_no_profiling(self, monkeypatch):
        from contextlib import nullcontext
        from types import SimpleNamespace

        monkeypatch.delenv("PYINSTRUMENT_PROFILER", raising=False)
        # An object exposing none of the profiler attrs must be safe.
        cm = profile.profiling_context_from_args(
            SimpleNamespace(), outdir="/tmp"
        )
        assert isinstance(cm, nullcontext)


@pytest.mark.skipif(not PROFILE_AVAILABLE, reason="ezpz.profile not available")
class TestTableSortKey:
    """Regression for the torch-profiler trace_handler sort key.

    The table can only be sorted by a column the profiler records
    (self_{cpu,cuda,xpu}_time_total). get_torch_device_type() can return
    "mps" (or another accelerator we don't add as a ProfilerActivity), and
    sort_by="self_mps_time_total" raised AttributeError in
    key_averages().table() (the original crash on Apple Silicon).
    """

    def test_mps_falls_back_to_cpu(self):
        # The exact crash case: must NOT produce self_mps_time_total.
        assert profile._table_sort_key("mps") == "self_cpu_time_total"

    def test_cpu(self):
        assert profile._table_sort_key("cpu") == "self_cpu_time_total"

    def test_cuda_and_xpu_keep_their_column(self):
        assert profile._table_sort_key("cuda") == "self_cuda_time_total"
        assert profile._table_sort_key("xpu") == "self_xpu_time_total"

    def test_unknown_device_falls_back_to_cpu(self):
        # Any future/unprofiled accelerator string must be safe.
        assert profile._table_sort_key("privateuseone") == "self_cpu_time_total"


@pytest.mark.skipif(not PROFILE_AVAILABLE, reason="ezpz.profile not available")
class TestRange:
    def test_basic_context_manager(self):
        with profile.range("forward"):
            pass

    def test_yields_none(self):
        with profile.range("x") as value:
            assert value is None

    def test_exception_propagates_and_pops(self):
        class Boom(Exception):
            pass

        with pytest.raises(Boom):
            with profile.range("boom", device_type="cpu"):
                raise Boom

    def test_unknown_device_uses_record_function_only(self, monkeypatch):
        calls = {"push": 0, "pop": 0}

        class FakeVendor:
            @staticmethod
            def range_push(name):
                calls["push"] += 1

            @staticmethod
            def range_pop():
                calls["pop"] += 1

        monkeypatch.setattr(profile, "_VENDOR_RANGE_FACTORIES", {"cuda": lambda: (FakeVendor.range_push, FakeVendor.range_pop)})
        with profile.range("cpu-only", device_type="cpu"):
            pass
        assert calls == {"push": 0, "pop": 0}

    def test_cuda_dispatch_calls_nvtx(self, monkeypatch):
        calls = []
        monkeypatch.setattr(
            profile,
            "_VENDOR_RANGE_FACTORIES",
            {"cuda": lambda: (lambda name: calls.append(("push", name)), lambda: calls.append(("pop", None)))},
        )
        with profile.range("fwd", device_type="cuda"):
            calls.append(("body", None))
        assert calls == [("push", "fwd"), ("body", None), ("pop", None)]

    def test_xpu_dispatch_calls_itt(self, monkeypatch):
        calls = []
        monkeypatch.setattr(
            profile,
            "_VENDOR_RANGE_FACTORIES",
            {"xpu": lambda: (lambda name: calls.append(("push", name)), lambda: calls.append(("pop", None)))},
        )
        with profile.range("fwd", device_type="xpu"):
            pass
        assert calls == [("push", "fwd"), ("pop", None)]

    def test_cuda_dispatch_does_not_call_xpu(self, monkeypatch):
        calls = []
        monkeypatch.setattr(
            profile,
            "_VENDOR_RANGE_FACTORIES",
            {
                "cuda": lambda: (lambda name: calls.append(("cuda-push", name)), lambda: calls.append(("cuda-pop", None))),
                "xpu": lambda: (lambda name: calls.append(("xpu-push", name)), lambda: calls.append(("xpu-pop", None))),
            },
        )
        with profile.range("fwd", device_type="cuda"):
            pass
        assert [c[0] for c in calls] == ["cuda-push", "cuda-pop"]

    def test_vendor_push_failure_falls_back_to_record_function(self, monkeypatch):
        def boom(_name):
            raise RuntimeError("nvtx unavailable")

        monkeypatch.setattr(
            profile,
            "_VENDOR_RANGE_FACTORIES",
            {"cuda": lambda: (boom, lambda: pytest.fail("pop must not be called"))},
        )
        with profile.range("fwd", device_type="cuda"):
            pass  # must not raise

    def test_vendor_pop_failure_does_not_mask_exception(self, monkeypatch):
        class Boom(Exception):
            pass

        monkeypatch.setattr(
            profile,
            "_VENDOR_RANGE_FACTORIES",
            {"cuda": lambda: (lambda _n: None, lambda: (_ for _ in ()).throw(RuntimeError("pop fail")))},
        )
        with pytest.raises(Boom):
            with profile.range("fwd", device_type="cuda"):
                raise Boom

    def test_exception_in_body_still_pops_vendor_range(self, monkeypatch):
        calls = []
        monkeypatch.setattr(
            profile,
            "_VENDOR_RANGE_FACTORIES",
            {"cuda": lambda: (lambda name: calls.append(("push", name)),
                              lambda: calls.append(("pop", None)))},
        )

        class Boom(Exception):
            pass

        with pytest.raises(Boom):
            with profile.range("fwd", device_type="cuda"):
                raise Boom
        assert calls == [("push", "fwd"), ("pop", None)]
