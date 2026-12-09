# `ezpz.launch_env`

- See [ezpz/`launch_env.py`](https://github.com/saforem2/ezpz/blob/main/src/ezpz/launch_env.py)

Cross-check launcher-provided rank / local-rank / world-size variables for
contradictions *before* the distributed stack reads them.

## Why this exists

A stale variable inherited from an outer launcher (an outer `srun`/`mpiexec`,
`qsub`, or container runtime) survives into the inner launch. First-set-wins
resolution then silently picks the stale value, and every rank of the inner
launch believes it is rank 0 — a silent deadlock or data corruption, not a
crash.

`ezpz.setup_torch()` calls this check before initializing the process group:

```python
rank = ezpz.setup_torch(seed=42)   # raises LaunchEnvConflict on a contradiction
```

By default a conflict raises instead of proceeding. Set
`EZPZ_LAUNCH_ENV_STRICT=0` (or `false`) to downgrade the conflict to a logged
warning; `1`, `true`, or unset keeps the strict default. Explicit
`STRICT=0` never overrides a conflict that is a provable impossibility
(`rank >= world_size`) — it logs and continues.

## What is checked

| Variable family | Members |
|---|---|
| global rank | `RANK`, `PALS_RANKID`, `PMIX_RANK`, `PMI_RANK`, `SLURM_PROCID`, `OMPI_COMM_WORLD_RANK` |
| local rank | `LOCAL_RANK`, `PALS_LOCAL_RANKID`, `PMIX_LOCAL_RANK`, `PMI_LOCAL_RANK`, `SLURM_LOCALID`, `OMPI_COMM_WORLD_LOCAL_RANK`, `MPI_LOCALRANKID`, `MPICH_LOCALRANKID` |
| world size | `WORLD_SIZE`, `PMI_SIZE`, `OMPI_COMM_WORLD_SIZE`, `SLURM_NTASKS` |

For each family: every set variable must parse as an integer, all set values
must agree, and `rank` must be less than `world size` when both are known.
`PMIX_RANK_LOCAL` is deliberately not treated as a rank variable — see the
module docstring.

## Example failure

```
LaunchEnvConflict: conflicting rank variables: PALS_RANKID=0, RANK=0, SLURM_PROCID=0 ...
```

The message lists every disagreeing variable; `LaunchEnvConflict.problems`
carries the structured list.

## API

::: ezpz.launch_env
