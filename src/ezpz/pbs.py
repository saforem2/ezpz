"""
pbs.py

Contains helper functions for working with the PBS Pro scheduler @ ALCF

See:
[docs/pbs.md](https://github.com/saforem2/ezpz/blob/main/docs/pbs.md)
for more information.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Optional, Union, Tuple

import socket

# LCMD1: 1.43 ms +- 8.66 us per loop (mean +- std. dev. of 7 runs, 1,000 loops each)
# LCMD2: 1.35 ms +- 7.27 us per loop (mean +- std. dev. of 7 runs, 1,000 loops each)
from getpass import getuser

import ezpz
from ezpz.distributed import get_hostfile_with_fallback

Pathish = Union[str, os.PathLike, Path]

logger = ezpz.get_logger(__name__)


def _qstat(*args: str) -> str:
    """Run ``qstat`` via subprocess and return its stdout as a string.

    Drop-in replacement for the old ``sh.qstat`` callable — same
    ``(*args) -> str`` shape, so it plugs straight into
    :func:`_run_qstat_with_retry`. Each argument is passed as its own
    argv token (``qstat`` never shell-splits), so callers should pass
    ``"-fn1wru", user`` rather than a single ``"-fn1wru {user}"`` string.

    Raises ``FileNotFoundError`` if ``qstat`` isn't on ``PATH`` (mirrors
    the old ``ImportError`` from ``from sh import qstat`` on login/compute
    nodes that lack the PBS binaries), and ``RuntimeError`` with the
    combined stderr on a non-zero exit — the message carries PBS's
    "Communication failure" / "cannot connect to server" text so the
    retry logic in :func:`_run_qstat_with_retry` still triggers.
    """
    if shutil.which("qstat") is None:
        raise FileNotFoundError(
            "qstat not found on PATH — PBS client tools unavailable"
        )
    proc = subprocess.run(
        ["qstat", *args],
        capture_output=True,
        text=True,
        errors="replace",
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"qstat exited {proc.returncode}: "
            f"{(proc.stderr or proc.stdout).strip()}"
        )
    return proc.stdout


_QSTAT_MAX_RETRIES = 5
_QSTAT_RETRY_DELAY = 2  # seconds
_PBS_JOBS_CACHE_TTL = 30  # seconds
_pbs_jobs_cache: tuple[float, dict[str, list[str]]] | None = None

# Default CPU bindings for Intel XPU machines (Aurora, Sunspot).
# 12 ranks per node, 8 physical cores per rank, distributed across
# 2 sockets (cores 0 and 52 excluded).
# Source: https://github.com/argonne-lcf/pbs_utils/blob/main/doc/guide-get_cpu_bind_aurora.md
_CPU_BIND_AURORA = (
    "list:1-8:9-16:17-24:25-32:33-40:41-48:"
    "53-60:61-68:69-76:77-84:85-92:93-100"
)


def _run_qstat_with_retry(qstat_fn, *args, **kwargs) -> str:
    """Run a qstat command with retries on transient PBS server errors."""
    last_exc = None
    for attempt in range(_QSTAT_MAX_RETRIES):
        try:
            return str(qstat_fn(*args, **kwargs))
        except Exception as e:
            last_exc = e
            if "Communication failure" in str(e) or "cannot connect to server" in str(e):
                logger.warning(
                    "qstat failed (attempt %d/%d): %s — retrying in %ds",
                    attempt + 1, _QSTAT_MAX_RETRIES, e, _QSTAT_RETRY_DELAY,
                )
                time.sleep(_QSTAT_RETRY_DELAY)
            else:
                raise
    raise last_exc  # type: ignore[misc]


def get_pbs_running_jobs_for_user() -> dict[str, list[str]]:
    """Get all running jobs for the current user.

    Results are cached for up to 30 s to avoid redundant qstat calls
    during a single launch sequence.  Only rank 0 runs qstat; other
    ranks use the cached result.
    """
    global _pbs_jobs_cache
    if _pbs_jobs_cache is not None:
        ts, cached = _pbs_jobs_cache
        if time.monotonic() - ts < _PBS_JOBS_CACHE_TTL:
            return cached

    output = _run_qstat_with_retry(_qstat, "-fn1wru", getuser())
    jobarr = [
        i for i in output.split("\n") if " R " in i
    ]
    jobs: dict[str, list[str]] = {}
    for row in jobarr:
        jstr = [i for i in row.split(" ") if len(i) > 0]
        jobid = jstr[0].split(".")[0]
        nodelist = [h.split("/")[0] for h in jstr[-1].split("+")]
        jobs[jobid] = nodelist

    _pbs_jobs_cache = (time.monotonic(), jobs)
    return jobs


def get_pbs_nodelist_from_jobid(jobid: int | str) -> list[str]:
    """Get the nodelist for a given jobid."""
    assert jobid is not None, "No jobid provided and no active job found."
    jobs = get_pbs_running_jobs_for_user()
    assert str(jobid) in jobs, (
        f"Job ID {jobid} not found in running jobs for user {getuser()}"
    )
    return jobs[str(jobid)]


def get_pbs_jobid_of_active_job() -> str | None:
    """Get the jobid of the currently active job.

    Short-circuits on ``$PBS_JOBID`` if set, which is the case in any
    job spawned via ``qsub`` (PBS exports it into the script's
    environment). Falling back to ``qstat`` is only needed when this
    function is called outside of a job context — and that fallback
    requires the ``qstat`` binary on ``PATH``, which is NOT available
    on compute nodes on systems like Aurora where PBS server binaries
    live under ``/opt/pbs/bin`` on login nodes only. Without this
    short-circuit, ``ezpz launch`` raises
    ``ImportError: cannot import name 'qstat' from 'sh'`` from any
    compute-node Python subprocess.

    .. note::
       When ``$PBS_NODEFILE`` is *also* set and readable, the fast
       path cross-checks the local hostname against it before
       trusting ``$PBS_JOBID``. This catches the (rare) case where
       a user manually exports ``PBS_JOBID=<some-other-job>`` for
       backwards compatibility or runs ``ezpz`` from an
       ``ssh``-into-a-compute-node shell of a different job. If the
       hostname is missing from the nodefile we log a warning and
       fall through to the ``qstat`` lookup. When ``$PBS_NODEFILE``
       is absent (e.g. compute-node Python subprocesses that don't
       inherit the full PBS env) we skip the check and trust
       ``$PBS_JOBID`` — that's the original motivating case.
    """
    # Fast path: $PBS_JOBID is set by qsub and propagated by
    # mpiexec --envall — skip the qstat shell-out entirely.
    pbs_jobid = os.environ.get("PBS_JOBID")
    if pbs_jobid:
        # PBS_JOBID is of the form "12345.aurora-pbs-0001..." — strip
        # the server suffix to match the rest of ezpz's jobid handling.
        short = pbs_jobid.split(".")[0]

        # Sanity check: when PBS_NODEFILE is readable, verify our
        # hostname is actually in it. If not, $PBS_JOBID is lying
        # (manual override, stale env, etc.) and we should fall
        # through to the qstat-based lookup. Skip silently when
        # PBS_NODEFILE is absent — that's the compute-node-subprocess
        # case the fast path was built for.
        #
        # IMPORTANT: PBS_NODEFILE on Aurora contains FQDNs like
        # `x4114c1s7b0n0.hostmgmt2.cm.aurora.alcf.anl.gov` while
        # `socket.getfqdn()` returns the SHORT name `x4114c1s7b0n0` on
        # compute nodes (because reverse DNS doesn't include the
        # hostmgmt suffix from inside a job). Compare on short names
        # only — strip the first `.`-separated segment from BOTH
        # sides before membership check.
        pbs_nodefile = os.environ.get("PBS_NODEFILE")
        if pbs_nodefile:
            try:
                raw_nodes = Path(pbs_nodefile).read_text().split()
            except OSError:
                raw_nodes = None
            if raw_nodes is not None:
                nodes_short = {n.split(".", 1)[0] for n in raw_nodes}
                local = socket.getfqdn().split(".", 1)[0]
                if local not in nodes_short:
                    # Demoted from warning to debug: on 96-rank jobs
                    # this previously produced 96 identical lines of
                    # yellow output, and the function self-recovers
                    # via qstat. Keep the message so it's visible
                    # under EZPZ_LOG_LEVEL=debug when actually
                    # debugging a stale-jobid case.
                    logger.debug(
                        "$PBS_JOBID=%s but local hostname %s is not "
                        "in $PBS_NODEFILE=%s; falling through to qstat.",
                        pbs_jobid,
                        local,
                        pbs_nodefile,
                    )
                else:
                    return short
            else:
                return short
        else:
            return short

    # Slow path: walk the user's running jobs and match by hostname.
    # Requires the qstat binary on PATH, which is NOT installed on
    # compute nodes on Aurora/Sunspot/Polaris — keep this confined to
    # login-node callers (e.g. `ezpz doctor`).
    #
    #    ```python
    #    jobs = {
    #        jobid_A: [host_A0, host_A1, host_A2, ..., host_AN],
    #        jobid_B: [host_B0, host_B0, host_B2, ..., host_BN],
    #        ...,
    #    }
    #    ```
    #
    # Loop over {jobid, [hosts]} dictionary. At each iteration, look
    # and see if _our_ `hostname` is anywhere in the `[hosts]` list.
    # If so, then we know that we are currently participating in the
    # `jobid` of that entry.
    jobs = get_pbs_running_jobs_for_user()
    for jobid, nodelist in jobs.items():
        # NOTE:
        # - `socket.fqdn()` (fully qualified domain name):
        #   - This will be of the form `x[0-9]+.cm.aurora.alcf.anl.gov`
        #     We only need the part before the first '.'
        if socket.getfqdn().split(".")[0] in nodelist:
            return jobid
    return None


def get_pbs_nodefile_from_jobid(jobid: int | str) -> str:
    """Get the nodefile for a given jobid."""
    assert jobid is not None, "No jobid provided and no active job found."

    pbs_parent = Path("/var/spool/pbs/aux")
    pfiles = [
        Path(pbs_parent).joinpath(f)
        for f in os.listdir(pbs_parent)
        if str(jobid) in f
    ]
    assert len(pfiles) == 1, (
        f"Found {len(pfiles)} files matching {jobid} in {pbs_parent}"
    )
    pbs_nodefile = pfiles[0]
    assert pbs_nodefile.is_file(), f"Nodefile {pbs_nodefile} does not exist."
    return pbs_nodefile.absolute().resolve().as_posix()


def get_pbs_nodefile_of_active_job() -> str | None:
    """Get the nodefile for the currently active job."""
    jobid = get_pbs_jobid_of_active_job()
    return None if jobid is None else get_pbs_nodefile_from_jobid(jobid)


def get_pbs_nodefile(jobid: Optional[int | str] = None) -> str | None:
    """Get the nodefile for a given jobid.

    Args:
        jobid (int | str, optional): The jobid to get the nodefile for. Defaults to None.

    Returns:
        str: The path to the nodefile.
    """
    if jobid is None:
        jobid = get_pbs_jobid_of_active_job()
    if jobid is None:
        logger.warning("No active job found.")
        return None
    return get_pbs_nodefile_from_jobid(jobid)


def _infer_topology(
    *,
    ngpus: Optional[int],
    nhosts: Optional[int],
    ngpu_per_host: Optional[int],
    hostfile: Path,
) -> Tuple[int, int, int]:
    """
    Infer (ngpus, nhosts, ngpu_per_host) from user inputs and machine limits.

    Rules:
      - If nothing is specified, use all resources.
      - If combinations are inconsistent (e.g. ngpus not divisible by nhosts),
        raise ValueError instead of relying on `assert`.
    """
    ngpus_max = ezpz.get_world_size(total=True)
    ngpu_per_host_max = ezpz.get_gpus_per_node()
    nhosts_max = ezpz.get_num_nodes(hostfile=hostfile)

    # A zero from get_gpus_per_node() means "accelerator count unknown on
    # this host" (torch absent or unimportable), never "zero GPUs". Only
    # take it as authoritative when the caller asked for nothing at all.
    unknown_ngpu = ngpu_per_host_max == 0
    if unknown_ngpu and ngpu_per_host is None and ngpus is None:
        raise ValueError(
            "cannot infer GPU topology: the accelerator count is unknown on "
            "this host (torch is missing or failed to import, and no "
            "NGPU_PER_HOST/GPU_COUNT/etc. hint is set). Pass --ngpus/--ngpu-per-host "
            "explicitly, or set NGPU_PER_HOST."
        )

    if nhosts is not None and not (0 < nhosts <= nhosts_max):
        raise ValueError(
            f"`nhosts` must be > 0 and <= {nhosts_max}, got {nhosts}."
        )

    if nhosts is None:
        # When both ngpus and ngpu_per_host are given, infer nhosts from them
        # rather than defaulting to the max available nodes.  This lets users
        # request a subset of their allocation (e.g. -n 2 -ppn 2 on a 2-node
        # job to use only 1 node).
        if ngpus is not None and ngpu_per_host is not None:
            if ngpu_per_host <= 0 or ngpus % ngpu_per_host != 0:
                raise ValueError(
                    f"`ngpus` must be divisible by `ngpu_per_host`: "
                    f"ngpus={ngpus}, ngpu_per_host={ngpu_per_host}"
                )
            nhosts = ngpus // ngpu_per_host
        else:
            nhosts = nhosts_max

    # Case A: ngpus not provided -> infer from nhosts / ngpu_per_host.
    if ngpus is None:
        assert nhosts is not None
        if ngpu_per_host is None:
            # Use all GPUs on all hosts
            if ngpu_per_host_max <= 0:
                raise ValueError(
                    "cannot infer `ngpu_per_host`: the accelerator count is "
                    "unknown on this host. Pass --ngpu-per-host explicitly."
                )
            ngpu_per_host = ngpu_per_host_max
            ngpus = nhosts * ngpu_per_host
        else:
            # ngpu_per_host given, nhosts known (we just set it)
            ngpus = nhosts * ngpu_per_host
    else:
        assert ngpus is not None
        # Case B: ngpus provided
        if ngpu_per_host is None:
            # Deduce ngpu_per_host from ngpus and nhosts
            assert nhosts is not None
            if ngpus % nhosts != 0:
                raise ValueError(
                    f"`ngpus` must be divisible by `nhosts`: ngpus={ngpus}, nhosts={nhosts}"
                )
            ngpu_per_host = ngpus // nhosts
        else:
            # All three specified: check consistency
            assert nhosts is not None
            if ngpus != nhosts * ngpu_per_host:
                raise ValueError(
                    "Mismatch in `ngpus` and `nhosts * ngpu_per_host`: "
                    f"ngpus={ngpus}, nhosts={nhosts}, ngpu_per_host={ngpu_per_host}"
                )

    assert (
        ngpus is not None and nhosts is not None and ngpu_per_host is not None
    )
    if not (0 < ngpus <= ngpus_max):
        raise ValueError(
            f"`ngpus` must be > 0 and <= {ngpus_max}, got {ngpus}."
        )

    return ngpus, nhosts, ngpu_per_host


def _maybe_add_cpu_bind(
    cmd: list[str], ngpus: int, machine_name: str
) -> list[str]:
    """Add CPU binding flags to cmd in-place based on env and machine."""
    cpu_bind = os.environ.get("CPU_BIND")
    if cpu_bind:
        logger.warning(f"Detected CPU_BIND from environment: {cpu_bind}")
        cpu_bind_val = cpu_bind.replace("--cpu-bind=", "")
        cmd.append(f"--cpu-bind={cpu_bind_val}")
        return cmd

    # No explicit CPU_BIND -> set sensible defaults by machine.
    # NOTE: `--no-vni` used to be auto-added on Aurora/Sunspot for a
    # transient network-interface workaround; dropped as of v0.18.x.
    # Users who still need it can pass it via the launcher
    # passthrough or set their own CPU_BIND.
    machine_name_l = machine_name.lower()
    if machine_name_l in {"aurora", "sunspot"}:
        cmd.append(f"--cpu-bind={_CPU_BIND_AURORA}")
    else:
        cmd.extend(["--cpu-bind=depth", "--depth=8"])

    return cmd


def _normalize_cpu_bind_value(cpu_bind: str) -> str:
    """Normalize user-provided CPU bind values to a launcher value."""
    from ezpz.launch import _normalize_cpu_bind_value as _norm

    result = _norm(cpu_bind)
    return result if result is not None else ""


def _mpiexec_is_pals(mpiexec: str = "mpiexec") -> bool:
    """Return True when *mpiexec* on ``PATH`` is HPE/Cray PALS.

    Detected by the resolved path (``/opt/cray/pals/<ver>/bin/mpiexec`` on
    Aurora, Polaris and Sirius; ``/opt/cray/pals/bin/mpiexec`` on Sunspot).
    No subprocess: this runs on every launch.
    """
    found = shutil.which(mpiexec)
    if not found:
        return False
    return "/pals/" in os.path.realpath(found)


def _pals_no_transfer() -> bool:
    """Whether to pass ``--no-transfer`` to PALS ``mpiexec``.

    PALS copies the executable to each node by default (``--transfer``).
    For Python that copy is ``/var/run/palsd/<id>/files/0/python3``, which
    has no ``pyvenv.cfg`` beside it, so every rank silently runs the BASE
    interpreter instead of the job's venv: ``sys.prefix`` is the conda
    base, and imports resolve to whatever the base and user site provide
    (Polaris job 7905981: ranks imported a stale ``~/.local`` ezpz 0.24.0
    while the head node used the venv's). ``--no-transfer`` runs the
    executable in place, which also lets the venv's own ``python3`` find
    its site-packages.

    ``EZPZ_MPI_TRANSFER`` overrides detection in both directions:
    1/true/yes keeps PALS' default transfer, 0/false/no forces
    ``--no-transfer``.
    """
    env = os.environ.get("EZPZ_MPI_TRANSFER", "").strip().lower()
    if env in {"1", "true", "yes"}:
        return False
    if env in {"0", "false", "no"}:
        return True
    return _mpiexec_is_pals()


def get_pbs_launch_cmd(
    ngpus: Optional[int] = None,
    nhosts: Optional[int] = None,
    ngpu_per_host: Optional[int] = None,
    hostfile: Optional[Pathish] = None,
    cpu_bind: Optional[str] = None,
    *,
    verbose: bool = False,
) -> str:
    """Get the PBS launch command.

    Parameters
    ----------
    ngpus : int, optional
        Total number of GPUs to use. If None, inferred from other args or max.
    nhosts : int, optional
        Number of hosts (nodes). If None, defaults to max available.
    ngpu_per_host : int, optional
        GPUs per host. If None, inferred when possible.
    hostfile : path-like, optional
        Hostfile to use. If None, uses a fallback from `get_hostfile_with_fallback`.
    verbose : bool, keyword-only
        If True, log more and pass `--verbose` (where applicable).
    """

    hostfile = hostfile or get_hostfile_with_fallback(hostfile)
    hostfile_path = Path(hostfile)

    ngpus, nhosts, ngpu_per_host = _infer_topology(
        ngpus=ngpus,
        nhosts=nhosts,
        ngpu_per_host=ngpu_per_host,
        hostfile=hostfile_path,
    )

    ngpus_max = ezpz.get_world_size(total=True)
    emoji = "✅" if ngpus == ngpus_max else "⚠️"
    logger.info(
        f"{emoji} Using [{ngpus}/{ngpus_max}] GPUs "
        f"[{nhosts} hosts] x [{ngpu_per_host} GPU/host]"
    )

    if ngpus != ngpus_max:
        logger.warning(
            f"[🚧 WARNING] Using only [{ngpus}/{ngpus_max}] available GPUs!!"
        )

    machine_name = ezpz.get_machine().lower()
    hostfile_str = str(hostfile_path)

    if machine_name == "sophia":
        # mpirun style
        cmd_list = [
            "mpirun",
            f"-n={ngpus}",
            f"-N={ngpu_per_host}",
            f"--hostfile={hostfile_str}",
            "-x PATH",
            "-x LD_LIBRARY_PATH",
        ]
        if verbose:
            cmd_list.append("--verbose")
        return " ".join(cmd_list)

    # Default: mpiexec
    cmd_list = [
        "mpiexec",
        "--envall",
        "--line-buffer",
        f"--np={ngpus}",
        f"--ppn={ngpu_per_host}",
        f"--hostfile={hostfile_str}",
    ]
    if _pals_no_transfer():
        # Without this every rank runs a copied base interpreter, not the
        # job's venv. See `_pals_no_transfer`.
        cmd_list.append("--no-transfer")

    # PALS `--label` prefixes every output line with `<fqdn> <rank>: `.
    # Without it, a Python traceback (e.g. a CUDA device fault raised
    # inside a rank) reaches the log with NO host attribution, so the
    # bad-node scraper cannot name a culprit and the failover loop
    # falls back to BLIND rotation -- which swaps a healthy node and
    # leaves the sick one in the allocation. Polaris job 7550301 burned
    # ~1 hour of 130 nodes to exactly this.
    #
    # Default ON for Polaris, because that is the machine whose dominant
    # failure mode (a CUDA fault raised inside a rank's Python process)
    # is unattributable without it. Leaving it opt-in would ship the
    # Polaris scraper patterns in a state where they never fire for
    # anyone who did not also know to set the variable.
    #
    # Default OFF elsewhere: the Aurora and Sunspot patterns anchor on
    # UNLABELED `^<host>: ` lines, so turning the prefix on for those
    # machines would silently stop their scrapers from matching.
    #
    # `EZPZ_MPI_LABEL` overrides the per-machine default in BOTH
    # directions -- set it to 0/false/no to suppress labeling on
    # Polaris, or to 1/true/yes to enable it anywhere else.
    _label_env = os.environ.get("EZPZ_MPI_LABEL", "").strip().lower()
    if _label_env in {"1", "true", "yes"}:
        _use_label = True
    elif _label_env in {"0", "false", "no"}:
        _use_label = False
    else:
        # `get_machine()` maps a compute node (`x3...`) to "Polaris", but a
        # LOGIN node falls through to the raw hostname
        # ("polaris-login-04.hsn.cm.polaris.alcf.anl.gov"). An equality test
        # would therefore be silently False off the compute nodes, so match
        # the machine token instead of the exact string.
        _use_label = "polaris" in machine_name and "sirius" not in machine_name
    if _use_label:
        cmd_list.append("--label")
    if verbose:
        cmd_list.append("--verbose")

    cpu_bind_env = os.environ.get("CPU_BIND")
    cpu_bind_cli = (
        _normalize_cpu_bind_value(cpu_bind)
        if cpu_bind is not None and cpu_bind.strip()
        else None
    )
    cpu_bind_env_value = (
        _normalize_cpu_bind_value(cpu_bind_env)
        if cpu_bind_env is not None and cpu_bind_env.strip()
        else None
    )
    cpu_bind_prefix = (
        "--cpu-bind=verbose," if verbose else "--cpu-bind="
    )
    selected_cpu_bind = cpu_bind_cli or cpu_bind_env_value

    if selected_cpu_bind:
        if cpu_bind_cli is not None:
            logger.info("Using cpu bind from --cpu-bind: %s", cpu_bind_cli)
        else:
            logger.warning(
                "Detected CPU_BIND from environment: %s", cpu_bind_env
            )
        cmd_list.append(f"{cpu_bind_prefix}{selected_cpu_bind}")
    else:
        is_intel_xpu_machine = machine_name in {"aurora", "sunspot"}
        if is_intel_xpu_machine:
            # `--no-vni` was previously auto-added here for a
            # transient network-interface workaround; dropped as of
            # v0.18.x. Pass via launcher passthrough or set a custom
            # CPU_BIND if you still need it.
            cmd_list.append(f"{cpu_bind_prefix}{_CPU_BIND_AURORA}")
        else:
            # generic CPU binding
            cmd_list.extend(["--cpu-bind=depth", "--depth=8"])

    return " ".join(cmd_list)


def get_running_jobs_from_qstat() -> list[int]:
    """Get the running jobs from qstat"""
    # getuser() resolves the current user robustly (env vars → pwd), so we
    # never pass an empty `-u ""` to qstat. Matches the other qstat site
    # (get_pbs_running_jobs_for_user) which already uses getuser().
    output = _run_qstat_with_retry(_qstat, "-u", getuser())
    return [
        int(i.split(".")[0])
        for i in output.split("\n")[2:-1]
        if " R " in i
    ]


def get_pbs_launch_info(
    hostfile: Optional[str | Path] = None,
    jobid: Optional[int | str] = None,
) -> dict[str, str]:
    """Get the PBS launch info"""
    from ezpz.configs import get_scheduler

    assert get_scheduler() == "PBS"
    if hostfile is None:
        hostfile = get_pbs_nodefile(jobid=jobid)
    assert hostfile is not None
    hfp = Path(hostfile)
    hosts = ezpz.distributed.get_nodes_from_hostfile(hfp)
    hosts = [h.split(".")[0] for h in hosts]
    nhosts = len(hosts)
    ngpu_per_host = ezpz.distributed.get_gpus_per_node()
    ngpus_available = ezpz.distributed.get_world_size(total=True)
    ngpus = nhosts * ngpu_per_host
    world_size_total = ezpz.distributed.get_world_size_total()
    launch_cmd = get_pbs_launch_cmd(hostfile=hostfile)
    return {
        "HOSTFILE": hfp.as_posix(),
        "HOSTS": (
            f"[{', '.join(hosts)}]"
            if nhosts < 1000
            else "[truncated (>1000 nodes)]"
        ),
        "NHOSTS": f"{nhosts}",
        "NGPU_PER_HOST": f"{ngpu_per_host}",
        "NGPUS": f"{ngpus}",
        "NGPUS_AVAILABLE": f"{ngpus_available}",
        "MACHINE": ezpz.distributed.get_machine(),
        "DEVICE": ezpz.distributed.get_torch_device_type(),
        "BACKEND": ezpz.distributed.get_torch_backend(),
        "LAUNCH_CMD": launch_cmd,
        "world_size_total": f"{world_size_total}",
    }


def get_pbs_env(
    hostfile: Optional[Union[str, Path]] = None,
    jobid: Optional[Union[int, str]] = None,
    verbose: Optional[bool] = None,
) -> dict[str, str]:
    """Get the PBS environment variables"""
    from ezpz.configs import get_scheduler

    assert get_scheduler() == "PBS"
    pbsenv = {k: v for k, v in dict(os.environ).items() if "PBS" in k}
    if hostfile is None:
        hostfile = os.environ.get("PBS_NODEFILE")
    if hostfile is None:
        hostfile = get_pbs_nodefile(jobid=jobid)

    assert hostfile is not None
    if (hfp := Path(hostfile)).is_file():
        pbsenv |= {
            f"{k.upper()}": f"{v}" for k, v in get_pbs_launch_info(hfp).items()
        }
        pbsenv |= {"LAUNCH_CMD": get_pbs_launch_cmd(hostfile=hostfile)}
    os.environ |= pbsenv
    if verbose and ezpz.distributed.get_rank() == 0:
        ezpz.distributed.log_dict_as_bulleted_list(pbsenv, name="pbsenv")
    return pbsenv


def build_launch_cmd(
    ngpus: Optional[int] = None,
    nhosts: Optional[int] = None,
    ngpu_per_host: Optional[int] = None,
    hostfile: Optional[Union[str, Path, os.PathLike]] = None,
    cpu_bind: Optional[str] = None,
) -> str:
    """Build the launch command for the current job.

    Returns:
        str: The launch command.
    """
    from ezpz.configs import get_scheduler

    scheduler = get_scheduler().lower()
    if scheduler == "pbs":
        return get_pbs_launch_cmd(
            ngpus=ngpus,
            nhosts=nhosts,
            ngpu_per_host=ngpu_per_host,
            hostfile=hostfile,
            cpu_bind=cpu_bind,
        )

    elif scheduler == "slurm":
        import ezpz.slurm

        return ezpz.slurm.build_launch_cmd(
            ngpus=ngpus,
            nhosts=nhosts,
            ngpu_per_host=ngpu_per_host,
            hostfile=hostfile,
            cpu_bind=cpu_bind,
        )
    else:
        raise ValueError(f"Unsupported scheduler: {scheduler}")


if __name__ == "__main__":
    # Demo entry point: print the launch command instead of executing it.
    # `os.system(LAUNCH_CMD)` executed a string assembled from environment
    # values; printing is all a caller can safely do here.
    print(ezpz.get_jobenv()["LAUNCH_CMD"])
