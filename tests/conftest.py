"""Configuration file for pytest."""

import logging
import os
import shutil
import sys
import tempfile
import warnings
from pathlib import Path

import pytest

# Add src to path so we can import ezpz modules
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

# Set environment variables for testing
os.environ["WANDB_MODE"] = "disabled"
os.environ["EZPZ_LOG_LEVEL"] = "CRITICAL"

# gloo transports over the interface it can resolve the hostname on. On
# hosts whose `socket.getfqdn()` resolves to a non-loopback address that
# can't hairpin to itself (Tailscale/CGNAT, some VPN setups), `MASTER_ADDR=
# 127.0.0.1` is NOT enough — the workers still try to reach each other on
# the tailnet address and block forever in `connectFullMesh` (observed:
# 30-minute default PG timeout). Force loopback so gloo's control plane
# stays on-host. setdefault so an operator can override.
import socket as _socket


def _loopback_ifname() -> str | None:
    for name in ("lo", "lo0"):
        try:
            _socket.if_nametoindex(name)
        except OSError:
            continue
        return name
    return None


_loopback = _loopback_ifname()
if _loopback is not None:
    os.environ.setdefault("GLOO_SOCKET_IFNAME", _loopback)

# Cap thread pools BEFORE torch is imported anywhere.
#
# torch defaults to one OpenMP thread per core, which on a big shared
# node means 128 intra-op + 128 inter-op threads. Login nodes impose a
# per-user PID ceiling (`/sys/fs/cgroup/users/$USER/pids.max`, 256 on
# Polaris) and THREADS COUNT AGAINST IT, so the suite idles at ~141
# threads and the first conv2d exhausts the cgroup:
#
#     libgomp: Thread creation failed: Resource temporarily unavailable
#
# That surfaced as the whole run freezing indefinitely in
# `test_flops.py::TestEstimateModelFlops::test_cnn` -- a plain CPU test
# with no distributed code -- and as spurious ProcessExitedException in
# every `mp.spawn` test. Measured on a Polaris login node:
#
#     default            peak 144 threads, 256/256 PIDs, 15 failed
#     OMP_NUM_THREADS=1  peak  16 threads,  59/256 PIDs,  2 failed
#
# `setdefault` so an operator can still opt out. The env var (rather
# than only torch.set_num_threads) is what matters for `mp.spawn`
# children, which inherit os.environ but not the parent's torch config.
for _var in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_var, "1")


@pytest.fixture(autouse=True, scope="session")
def _cap_torch_threads():
    """Belt-and-braces for the PID-ceiling problem described above.

    The env vars are what `mp.spawn` children inherit, but torch reads
    them only at first import -- if something imported torch before this
    conftest ran, its pools are already sized to the core count. Setting
    them explicitly here is idempotent and costs nothing.

    Skipped silently when torch is absent (several CI jobs run without
    it) and when the pools are already smaller.
    """
    torch = sys.modules.get("torch")
    if torch is None:
        return
    try:
        if torch.get_num_threads() > 1:
            torch.set_num_threads(1)
    except (RuntimeError, AttributeError):
        pass
    # Be honest about the half we cannot fix here. If torch was imported
    # before this fixture ran, its inter-op pool is already started and
    # set_num_interop_threads() would raise -- so we warn rather than
    # silently leave a 128-thread pool while implying the ceiling is
    # capped. Not an error: OMP_NUM_THREADS (set at module scope, before
    # any torch import) is what actually bounds the worker pools, and it
    # is what mp.spawn children inherit.
    try:
        n_interop = torch.get_num_interop_threads()
    except (RuntimeError, AttributeError):
        return
    if n_interop > 1:
        warnings.warn(
            f"torch inter-op pool already started with {n_interop} threads; "
            "conftest could not cap it (torch was imported before this "
            "fixture). OMP_NUM_THREADS still bounds the OpenMP pools. If "
            "you hit 'libgomp: Thread creation failed', set "
            "OMP_NUM_THREADS=1 in the environment before pytest starts.",
            RuntimeWarning,
            stacklevel=2,
        )
    # NOTE: no set_num_interop_threads() call here. It only works before
    # the interop pool starts, and under pytest something has always
    # imported torch and started it by the time a session fixture runs --
    # measured on Polaris, the call raised RuntimeError and left
    # get_num_interop_threads() == 128 while the exception was swallowed.
    # It was dead code pretending to work. The OMP_NUM_THREADS env var
    # set at the top of this file is what actually bounds the pools (and
    # is also what mp.spawn children inherit), so nothing is lost.


@pytest.fixture(autouse=True, scope="session")
def _suppress_ezpz_loggers():
    """Silence all ezpz loggers during tests to keep output clean.

    Tests that need to verify log output should use caplog or
    temporarily lower the level on the specific logger they need.
    """
    # Suppress the root ezpz logger and all children
    for name in ("ezpz", "ezpz.tracker", "ezpz.launch", "ezpz.history"):
        logging.getLogger(name).setLevel(logging.CRITICAL)


# Rendezvous variables are process-global, and a test that writes them
# through raw `os.environ` (rather than monkeypatch) leaks them into every
# test that follows. That is not a cosmetic problem: a later gloo
# rendezvous inherits the stale value, and if it points somewhere
# unreachable -- a fabricated `MASTER_ADDR`, a port owned by nothing --
# the rendezvous does not fail. It blocks until torch's default process
# group timeout, which is *30 minutes*. A handful of those turned this
# suite into a 2-hour run in which every individual file still passed in
# seconds, so nothing looked broken.
#
# Two defenses, because the failure is silent and expensive:
#   * this fixture scrubs the variables between tests, so a leak cannot
#     reach the next test, and
#   * `_no_rendezvous_leak` fails the *leaking* test by name, so the
#     scrub never quietly papers over a real bug.
_RENDEZVOUS_VARS = ("MASTER_ADDR", "MASTER_PORT")


@pytest.fixture(autouse=True)
def _no_rendezvous_leak():
    """Fail a test that leaks MASTER_ADDR/MASTER_PORT, and scrub them.

    Use `monkeypatch.setenv`/`delenv` for these in tests. Note that
    `delenv` alone is not enough when the code under test *writes* the
    variable: monkeypatch records it as absent, restores nothing, and
    the write survives teardown.
    """
    before = {k: os.environ.get(k) for k in _RENDEZVOUS_VARS}
    try:
        yield
    finally:
        after = {k: os.environ.get(k) for k in _RENDEZVOUS_VARS}
        leaked = {
            k: after[k]
            for k in _RENDEZVOUS_VARS
            if after[k] is not None and after[k] != before[k]
        }
        # Scrub first: the next test must not inherit this either way.
        for k, v in before.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        if leaked:
            raise AssertionError(
                f"test leaked rendezvous env {leaked} into the process; "
                "a later gloo rendezvous inherits it and blocks for the "
                "30-minute default PG timeout. Set these via "
                "`monkeypatch.setenv` so teardown restores them."
            )


@pytest.fixture
def mock_dist_env():
    """Mock distributed environment variables."""
    original_env = os.environ.copy()
    os.environ["RANK"] = "0"
    os.environ["WORLD_SIZE"] = "1"
    os.environ["LOCAL_RANK"] = "0"
    yield
    os.environ.clear()
    os.environ.update(original_env)


@pytest.fixture
def mock_pbs_env():
    """Mock PBS environment variables."""
    original_env = os.environ.copy()
    temp_home = tempfile.mkdtemp(prefix="ezpz-home-")
    os.environ["HOME"] = temp_home
    os.environ["PBS_JOBID"] = "12345.test"
    os.environ["PBS_NODEFILE"] = "/tmp/test_nodefile"
    try:
        yield
    finally:
        os.environ.clear()
        os.environ.update(original_env)
        shutil.rmtree(temp_home, ignore_errors=True)
