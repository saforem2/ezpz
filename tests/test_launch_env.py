"""Tests for :mod:`ezpz.launch_env`.

Stdlib-only: this module and its tests must not import torch.
All environments are built as plain dicts so the host's own launcher
variables (if any) cannot leak into the assertions.
"""

from __future__ import annotations

import pytest

from ezpz.launch_env import (
    LaunchEnvConflict,
    audit_launch_env,
    validate_launch_env,
)


# ---------------------------------------------------------------------------
# Consistent environments
# ---------------------------------------------------------------------------


def test_consistent_pals_env_has_no_problems():
    env = {
        "PALS_RANKID": "3",
        "PALS_LOCAL_RANKID": "1",
        "WORLD_SIZE": "8",
    }
    assert audit_launch_env(env) == []
    assert validate_launch_env(env) == []


def test_consistent_rank_local_rank_world_size_triple():
    env = {
        "RANK": "2",
        "LOCAL_RANK": "1",
        "WORLD_SIZE": "4",
    }
    assert audit_launch_env(env) == []
    assert validate_launch_env(env) == []


def test_empty_env_has_no_problems():
    assert audit_launch_env({}) == []
    assert validate_launch_env({}) == []


def test_consistent_full_family_agreement():
    env = {
        "RANK": "5",
        "PMI_RANK": "5",
        "PMIX_RANK": "5",
        "SLURM_PROCID": "5",
        "LOCAL_RANK": "1",
        "PMIX_LOCAL_RANK": "1",
        "PMI_LOCAL_RANK": "1",
        "WORLD_SIZE": "16",
        "PMI_SIZE": "16",
        "SLURM_NTASKS": "16",
    }
    assert audit_launch_env(env) == []


def test_blank_values_are_ignored():
    env = {"RANK": "", "PALS_RANKID": "  ", "WORLD_SIZE": "4"}
    assert audit_launch_env(env) == []


# ---------------------------------------------------------------------------
# Conflicts
# ---------------------------------------------------------------------------


def test_stale_outer_rank_vs_inner_pals_rank():
    env = {"RANK": "0", "PALS_RANKID": "7", "WORLD_SIZE": "8"}
    problems = audit_launch_env(env)
    assert len(problems) == 1
    assert "RANK=0" in problems[0]
    assert "PALS_RANKID=7" in problems[0]


def test_conflicting_world_size_vars():
    env = {"WORLD_SIZE": "8", "PMI_SIZE": "16"}
    problems = audit_launch_env(env)
    assert len(problems) == 1
    assert "WORLD_SIZE=8" in problems[0]
    assert "PMI_SIZE=16" in problems[0]


def test_local_rank_conflict():
    env = {"LOCAL_RANK": "0", "PMIX_LOCAL_RANK": "3"}
    problems = audit_launch_env(env)
    assert len(problems) == 1
    assert "LOCAL_RANK=0" in problems[0]
    assert "PMIX_LOCAL_RANK=3" in problems[0]


def test_conflicting_rank_vars_from_slurm_and_mpi():
    env = {"SLURM_PROCID": "2", "OMPI_COMM_WORLD_RANK": "5"}
    problems = audit_launch_env(env)
    assert any(
        "SLURM_PROCID=2" in p and "OMPI_COMM_WORLD_RANK=5" in p
        for p in problems
    )


def test_strict_raises_on_conflict():
    env = {"RANK": "0", "PALS_RANKID": "7", "WORLD_SIZE": "8"}
    with pytest.raises(LaunchEnvConflict) as excinfo:
        validate_launch_env(env)
    message = str(excinfo.value)
    assert "RANK=0" in message
    assert "PALS_RANKID=7" in message


def test_lenient_returns_problems_without_raising():
    env = {"EZPZ_LAUNCH_ENV_STRICT": "0", "RANK": "0", "PALS_RANKID": "7"}
    problems = validate_launch_env(env)
    assert problems
    assert any("RANK=0" in p and "PALS_RANKID=7" in p for p in problems)


# ---------------------------------------------------------------------------
# Non-integer values
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "env, var",
    [
        ({"RANK": "mauve"}, "RANK"),
        ({"PALS_RANKID": "x"}, "PALS_RANKID"),
        ({"LOCAL_RANK": "1.5"}, "LOCAL_RANK"),
        ({"WORLD_SIZE": "lots"}, "WORLD_SIZE"),
        ({"PMI_SIZE": ""}, None),  # blank is ignored, not an error
    ],
)
def test_non_integer_values(env, var):
    problems = audit_launch_env(env)
    if var is None:
        assert problems == []
    else:
        assert any(var in p and "not an integer" in p for p in problems)


def test_non_integer_does_not_raise_in_audit():
    # audit_launch_env must never raise, even on garbage input.
    assert audit_launch_env({"RANK": "mauve"}) != []


# ---------------------------------------------------------------------------
# rank >= world_size
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "env",
    [
        {"RANK": "8", "WORLD_SIZE": "8"},
        {"RANK": "9", "WORLD_SIZE": "8"},
        {"PALS_RANKID": "4", "WORLD_SIZE": "4"},
    ],
)
def test_rank_not_below_world_size_is_a_problem(env):
    problems = audit_launch_env(env)
    assert any("rank" in p and "world size" in p for p in problems)


def test_rank_below_world_size_is_fine():
    assert audit_launch_env({"RANK": "7", "WORLD_SIZE": "8"}) == []


# ---------------------------------------------------------------------------
# Strictness control
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("value", ["0", "false", "FALSE", "False"])
def test_strict_opt_out_values(value):
    env = {"EZPZ_LAUNCH_ENV_STRICT": value, "RANK": "0", "PALS_RANKID": "7"}
    problems = validate_launch_env(env)
    assert problems


@pytest.mark.parametrize("value", ["1", "true", "TRUE", "yes", "", "nonsense"])
def test_strict_default_values_raise(value):
    env = {"EZPZ_LAUNCH_ENV_STRICT": value, "RANK": "0", "PALS_RANKID": "7"}
    with pytest.raises(LaunchEnvConflict):
        validate_launch_env(env)


def test_strict_default_when_unset_raises():
    env = {"RANK": "0", "PALS_RANKID": "7"}
    with pytest.raises(LaunchEnvConflict):
        validate_launch_env(env)


def test_strict_flag_overrides_env_opt_out():
    env = {"EZPZ_LAUNCH_ENV_STRICT": "0", "RANK": "0", "PALS_RANKID": "7"}
    with pytest.raises(LaunchEnvConflict):
        validate_launch_env(env, strict=True)


def test_lenient_flag_returns_problems_despite_strict_env():
    env = {"EZPZ_LAUNCH_ENV_STRICT": "1", "RANK": "0", "PALS_RANKID": "7"}
    problems = validate_launch_env(env, strict=False)
    assert problems


# ---------------------------------------------------------------------------
# LaunchEnvConflict
# ---------------------------------------------------------------------------


def test_launch_env_conflict_carries_problems_list():
    env = {
        "RANK": "0",
        "PALS_RANKID": "7",
        "WORLD_SIZE": "8",
        "PMI_SIZE": "16",
    }
    with pytest.raises(LaunchEnvConflict) as excinfo:
        validate_launch_env(env)
    problems = excinfo.value.problems
    assert isinstance(problems, list)
    assert len(problems) == 2  # rank conflict + world-size conflict
    assert all(isinstance(p, str) for p in problems)
    # All problems appear in the string form too.
    for problem in problems:
        assert problem in str(excinfo.value)


def test_launch_env_conflict_is_runtime_error():
    assert issubclass(LaunchEnvConflict, RuntimeError)


# ---------------------------------------------------------------------------
# Default env source (os.environ)
# ---------------------------------------------------------------------------


def test_validate_defaults_to_os_environ(monkeypatch):
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("PALS_RANKID", "7")
    monkeypatch.setenv("EZPZ_LAUNCH_ENV_STRICT", "0")
    problems = validate_launch_env()
    assert any("RANK=0" in p for p in problems)


def test_audit_defaults_to_os_environ(monkeypatch):
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("PALS_RANKID", "7")
    problems = audit_launch_env()
    assert any("RANK=0" in p for p in problems)
