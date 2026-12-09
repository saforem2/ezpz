"""Audit launcher-provided environment variables for consistency.

Failure mode this module exists to catch: a nested or outer launcher
leaves stale variables in the environment that an inner ``mpiexec`` /
``srun`` inherits.  Every rank of the inner launch sees the *same* stale
value (e.g. ``RANK=0`` from an outer ``srun``), and first-set-wins
resolution silently picks it over the inner launcher's own variables.
The symptom is a job where every rank believes it is rank 0 — a silent
deadlock or data corruption rather than a crash.

:mod:`ezpz.distributed` resolves ranks with a first-non-empty-wins
precedence and never cross-checks the whole family of variables.  This
module performs that cross-check: it parses every variable in each
family, reports non-integer values, detects disagreement between
variables in the same family, and flags ``rank >= world_size``.  It
never mutates the environment and never raises on its own; the caller
decides whether a conflict is fatal (see :func:`validate_launch_env`).

Opt out of the hard failure with ``EZPZ_LAUNCH_ENV_STRICT=0`` (or
``false``); anything else — including unset — means strict.
"""

from __future__ import annotations

import os
from collections.abc import Mapping

__all__ = [
    "RANK_VARS",
    "LOCAL_RANK_VARS",
    "WORLD_SIZE_VARS",
    "LaunchEnvConflict",
    "audit_launch_env",
    "validate_launch_env",
]

# Global (node-spanning) rank variables, in resolution order.
#
# ``PMIX_RANK_LOCAL`` is deliberately NOT included: PMIx exposes the
# job-wide rank as ``PMIX_RANK`` and the node-local rank as
# ``PMIX_LOCAL_RANK`` (in ``LOCAL_RANK_VARS``); ``PMIX_RANK_LOCAL`` is not
# a standard PMIx variable, and treating it as a global rank would
# manufacture false conflicts with real PMIx launches.
RANK_VARS = (
    "RANK",
    "PALS_RANKID",
    "PMIX_RANK",
    "PMI_RANK",
    "SLURM_PROCID",
    "OMPI_COMM_WORLD_RANK",
)

# Node-local rank (device index) variables, in resolution order.
LOCAL_RANK_VARS = (
    "LOCAL_RANK",
    "PALS_LOCAL_RANKID",
    "PMIX_LOCAL_RANK",
    "PMI_LOCAL_RANK",
    "SLURM_LOCALID",
    "OMPI_COMM_WORLD_LOCAL_RANK",
    "MPI_LOCALRANKID",
    "MPICH_LOCALRANKID",
)

# World-size variables, in resolution order.
WORLD_SIZE_VARS = (
    "WORLD_SIZE",
    "PMI_SIZE",
    "OMPI_COMM_WORLD_SIZE",
    "SLURM_NTASKS",
)

_STRICT_ENV_VAR = "EZPZ_LAUNCH_ENV_STRICT"


class LaunchEnvConflict(RuntimeError):
    """Raised in strict mode when launcher environment variables disagree.

    Attributes:
        problems: The full list of human-readable problem descriptions.
    """

    def __init__(self, problems: list[str]) -> None:
        self.problems = list(problems)
        super().__init__(
            "launch environment conflict:\n" + "\n".join(self.problems)
        )


def _parse_family(
    family: str,
    variables: tuple[str, ...],
    env: Mapping[str, str],
) -> tuple[dict[str, int], list[str]]:
    """Parse one variable family from *env*.

    Returns the successfully parsed ``{var: value}`` mapping (in family
    order) and any problems found (non-integer values, disagreements).
    """
    parsed: dict[str, int] = {}
    problems: list[str] = []
    for var in variables:
        raw = env.get(var)
        if raw is None:
            continue
        stripped = raw.strip()
        if not stripped:
            continue
        try:
            parsed[var] = int(stripped)
        except ValueError:
            problems.append(f"{var}={raw!r} is not an integer")
    if len(set(parsed.values())) > 1:
        detail = ", ".join(f"{var}={value}" for var, value in parsed.items())
        problems.append(f"conflicting {family} variables: {detail}")
    return parsed, problems


def audit_launch_env(env: Mapping[str, str] | None = None) -> list[str]:
    """Check *env* (defaults to ``os.environ``) for launcher contradictions.

    Pure and total: never mutates anything and never raises. Returns a
    list of human-readable problem descriptions; an empty list means the
    environment is consistent (or simply carries no launcher variables).
    """
    if env is None:
        env = os.environ

    rank, rank_problems = _parse_family("rank", RANK_VARS, env)
    _, local_problems = _parse_family("local rank", LOCAL_RANK_VARS, env)
    world_size, world_problems = _parse_family(
        "world size", WORLD_SIZE_VARS, env
    )

    problems = [*rank_problems, *local_problems, *world_problems]

    # Cross-check rank against world size only when both families parsed
    # cleanly and agree internally; otherwise the family problems above
    # already say what is wrong.
    if rank and world_size and not rank_problems and not world_problems:
        rank_value = next(iter(rank.values()))
        world_value = next(iter(world_size.values()))
        if rank_value >= world_value:
            problems.append(f"rank {rank_value} >= world size {world_value}")

    return problems


def _strict_from_env(env: Mapping[str, str]) -> bool:
    raw = env.get(_STRICT_ENV_VAR)
    if raw is None:
        return True
    norm = raw.strip().lower()
    # Explicit opt-out; anything unset, empty, or unrecognized stays strict.
    if norm in ("0", "false"):
        return False
    return True


def validate_launch_env(
    env: Mapping[str, str] | None = None,
    *,
    strict: bool | None = None,
) -> list[str]:
    """Audit *env* and either raise or report problems.

    Args:
        env: Environment mapping to inspect; defaults to ``os.environ``.
        strict: Override strictness. When ``None`` (default), strictness
            is read from ``EZPZ_LAUNCH_ENV_STRICT`` in *env*: unset,
            empty, ``"1"`` and ``"true"`` (case-insensitive) mean strict;
            ``"0"`` and ``"false"`` mean lenient. Unrecognized values are
            treated as strict.

    Returns:
        The list of problems found (empty when the environment is
        consistent). In strict mode with problems this function raises
        instead of returning.

    Raises:
        LaunchEnvConflict: In strict mode when any problem is found. The
            exception's ``problems`` attribute carries the full list.
    """
    if env is None:
        env = os.environ
    problems = audit_launch_env(env)
    if strict is None:
        strict = _strict_from_env(env)
    if strict and problems:
        raise LaunchEnvConflict(problems)
    return problems
