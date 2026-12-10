"""Tests for the Sirius CUDA module selection in utils.sh."""

import os
import shutil
import subprocess

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _find_bash() -> str | None:
    for cand in (shutil.which("bash"), "/opt/homebrew/bin/bash", "/bin/bash"):
        if not cand:
            continue
        try:
            proc = subprocess.run(
                [cand, "-c", "[[ ${BASH_VERSINFO[0]} -ge 4 ]]"],
                capture_output=True,
            )
        except OSError:
            continue
        if proc.returncode == 0:
            return cand
    return None


BASH = _find_bash()
requires_bash4 = pytest.mark.skipif(
    BASH is None, reason="no bash >= 4 available (utils.sh requires it)"
)


@requires_bash4
def test_sirius_uses_cuda13_conda_module(tmp_path):
    module_root = tmp_path / "modulefiles"
    module_root.mkdir()
    calls = tmp_path / "module-calls.txt"
    script = """
source "$EZPZ_UTILS_FILE"
module() { printf '%s\\n' "$*" >> "$MODULE_CALLS"; }
ezpz_sirius_load_cuda13_stack
"""
    env = dict(os.environ, SHELL="/bin/bash")
    env.update(
        EZPZ_UTILS_FILE=os.path.join(ROOT, "src", "ezpz", "bin", "utils.sh"),
        EZPZ_SIRIUS_MODULE_ROOT=str(module_root),
        MODULE_CALLS=str(calls),
    )
    run = subprocess.run([BASH, "-c", script], env=env, capture_output=True, text=True)

    assert run.returncode == 0, run.stdout + run.stderr
    assert calls.read_text().splitlines() == [
        f"use {module_root}",
        "load conda/2026-10-09",
        "is-loaded conda/2026-10-09",
    ]


@requires_bash4
def test_existing_env_still_loads_cuda13_runtime(tmp_path):
    """`return ezpz_sirius_load_cuda13_modules` was a bash error (status 2,
    "numeric argument required"), so the CUDA 13 modules never loaded for a
    caller that already had a venv/conda env active."""
    module_root = tmp_path / "modulefiles"
    module_root.mkdir()
    calls = tmp_path / "module-calls.txt"
    script = """
source "$EZPZ_UTILS_FILE"
module() { printf '%s\\n' "$*" >> "$MODULE_CALLS"; }
ezpz_setup_conda_sirius
"""
    env = dict(os.environ, SHELL="/bin/bash", VIRTUAL_ENV=str(tmp_path / "venv"))
    env.pop("CONDA_PREFIX", None)
    env.update(
        EZPZ_UTILS_FILE=os.path.join(ROOT, "src", "ezpz", "bin", "utils.sh"),
        EZPZ_SIRIUS_MODULE_ROOT=str(module_root),
        MODULE_CALLS=str(calls),
    )
    run = subprocess.run([BASH, "-c", script], env=env, capture_output=True, text=True)

    assert run.returncode == 0, run.stdout + run.stderr
    assert "numeric argument required" not in run.stderr
    lines = calls.read_text().splitlines()
    assert any(line.startswith("load ") and "cudnn/9.26.0" in line for line in lines), lines


@requires_bash4
def test_cudnn_module_override_is_used(tmp_path):
    """EZPZ_SIRIUS_CUDNN_MODULE should select a different cudnn module."""
    module_root = tmp_path / "modulefiles"
    module_root.mkdir()
    calls = tmp_path / "module-calls.txt"
    script = """
source "$EZPZ_UTILS_FILE"
module() { printf '%s\\n' "$*" >> "$MODULE_CALLS"; }
ezpz_sirius_load_cuda13_modules
"""
    env = dict(os.environ, SHELL="/bin/bash")
    env.update(
        EZPZ_UTILS_FILE=os.path.join(ROOT, "src", "ezpz", "bin", "utils.sh"),
        EZPZ_SIRIUS_MODULE_ROOT=str(module_root),
        EZPZ_SIRIUS_CUDNN_MODULE="cudnn/9.13.0",
        MODULE_CALLS=str(calls),
    )
    run = subprocess.run([BASH, "-c", script], env=env, capture_output=True, text=True)

    assert run.returncode == 0, run.stdout + run.stderr
    lines = calls.read_text().splitlines()
    assert any(line == "load PrgEnv-gnu craype-x86-milan cray-hdf5-parallel cudnn/9.13.0 gcc-native" for line in lines), lines
    assert any(line == "is-loaded cudnn/9.13.0" for line in lines), lines


@requires_bash4
def test_cudnn_module_none_skips_cudnn(tmp_path):
    """EZPZ_SIRIUS_CUDNN_MODULE=none loads no cudnn module at all."""
    module_root = tmp_path / "modulefiles"
    module_root.mkdir()
    calls = tmp_path / "module-calls.txt"
    script = """
source "$EZPZ_UTILS_FILE"
module() { printf '%s\\n' "$*" >> "$MODULE_CALLS"; }
ezpz_sirius_load_cuda13_modules
"""
    env = dict(os.environ, SHELL="/bin/bash")
    env.update(
        EZPZ_UTILS_FILE=os.path.join(ROOT, "src", "ezpz", "bin", "utils.sh"),
        EZPZ_SIRIUS_MODULE_ROOT=str(module_root),
        EZPZ_SIRIUS_CUDNN_MODULE="none",
        MODULE_CALLS=str(calls),
    )
    run = subprocess.run([BASH, "-c", script], env=env, capture_output=True, text=True)

    assert run.returncode == 0, run.stdout + run.stderr
    lines = calls.read_text().splitlines()
    assert any(line == "load PrgEnv-gnu craype-x86-milan cray-hdf5-parallel gcc-native" for line in lines), lines
    assert not any("cudnn/" in line for line in lines if line.startswith(("load", "is-loaded"))), lines
