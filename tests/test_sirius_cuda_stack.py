"""Tests for the Sirius CUDA module selection in utils.sh."""

import os
import subprocess


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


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
    run = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True)

    assert run.returncode == 0, run.stdout + run.stderr
    assert calls.read_text().splitlines() == [
        f"use {module_root}",
        "load conda/2026-10-09",
        "is-loaded conda/2026-10-09",
    ]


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
    run = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True)

    assert run.returncode == 0, run.stdout + run.stderr
    assert "numeric argument required" not in run.stderr
    lines = calls.read_text().splitlines()
    assert any(line.startswith("load ") and "cudnn/9.26.0" in line for line in lines), lines
