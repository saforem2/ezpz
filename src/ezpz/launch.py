#!/usr/bin/env python

"""
ezpz/launch.py

Launch a command on the current PBS or SLURM job.

By default, the command to be executed will be launched across _all_ nodes.
"""

import os
import shlex
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Optional

import ezpz
from ezpz.cli.flags import build_launch_parser
from ezpz.configs import get_json_log_file

logger = ezpz.get_logger(__name__)

# Exit code returned when the idle-stdout watchdog kills a process.
# Matches GNU coreutils `timeout(1)` convention so users can `$? == 124`
# to detect "killed because it went silent".
_WATCHDOG_EXIT_CODE = 124

# Grace period between SIGTERM and SIGKILL when the watchdog fires.
# Gives well-behaved processes a chance to flush logs and shut down
# cleanly; SIGKILL is the hammer for anything stuck.
_WATCHDOG_KILL_GRACE_S = 10.0

# Backoff cap between retry attempts (5s, 10s, 20s, 40s, then capped).
_RETRY_BACKOFF_CAP_S = 60.0


def _run_with_watchdog(
    cmd: Sequence[str], idle_timeout_s: Optional[int]
) -> int:
    """Run *cmd* with an optional idle-output watchdog.

    When ``idle_timeout_s is None`` (or ``<= 0``) this is a thin
    pass-through to ``subprocess.run`` — no threading, no overhead.

    Otherwise: spawn the process, stream its combined stdout+stderr
    to this process's stdout in real time, and SIGTERM it (then
    SIGKILL after ``_WATCHDOG_KILL_GRACE_S``) if no output appears
    for ``idle_timeout_s`` consecutive seconds. Returns the process's
    exit code, or ``_WATCHDOG_EXIT_CODE`` (124) if the watchdog fired.

    Idle = silence on *both* stdout and stderr (stderr is merged into
    stdout). The process can run indefinitely as long as it keeps
    emitting at least one line per ``idle_timeout_s`` on either
    stream. Designed for catching collective hangs (xccl, NCCL, etc.)
    where the process is alive but every rank is blocked in the same
    collective and nothing reaches either stream.

    **Buffering note**: forces ``PYTHONUNBUFFERED=1`` in the child
    environment. CPython block-buffers stdout when it isn't attached
    to a TTY (which it isn't here — we attached a pipe), and a healthy
    Python training script can easily produce zero bytes for minutes
    while accumulating a fat buffer. Without this nudge the watchdog
    would routinely kill perfectly-healthy jobs. The variable is
    benign for non-Python children: they ignore it.
    """
    if idle_timeout_s is None or idle_timeout_s <= 0:
        proc = subprocess.run(cmd, check=False)
        return proc.returncode

    # Force unbuffered stdout in the child. See the buffering note in
    # the docstring — without this, Python children that go through
    # `print()` get block-buffered (4-8KB) and emit nothing for long
    # stretches even while actively running, fooling the watchdog.
    child_env = os.environ.copy()
    child_env.setdefault("PYTHONUNBUFFERED", "1")

    # Merge stderr into stdout so a single reader thread covers both.
    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",  # ezpz#163: tolerate non-utf8 child bytes
        bufsize=1,  # line-buffered on our side; child uses PYTHONUNBUFFERED
        env=child_env,
    )

    last_activity = time.monotonic()
    activity_lock = threading.Lock()
    reader_done = threading.Event()

    def _drain_output() -> None:
        """Pump child output to ours, updating the activity timestamp."""
        nonlocal last_activity
        assert process.stdout is not None
        try:
            for line in process.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                with activity_lock:
                    last_activity = time.monotonic()
        finally:
            reader_done.set()

    threading.Thread(target=_drain_output, daemon=True).start()

    # Poll the process and the activity deadline. `try/finally`
    # ensures the reader thread gets one final chance to flush
    # whichever way we exit (clean exit, watchdog kill, exception).
    try:
        while True:
            rc = process.poll()
            if rc is not None:
                return rc

            with activity_lock:
                idle_for = time.monotonic() - last_activity

            if idle_for >= idle_timeout_s:
                logger.error(
                    "Watchdog: no output for %.1fs (timeout=%ds). "
                    "Sending SIGTERM to PID %d.",
                    idle_for,
                    idle_timeout_s,
                    process.pid,
                )
                process.terminate()
                try:
                    process.wait(timeout=_WATCHDOG_KILL_GRACE_S)
                except subprocess.TimeoutExpired:
                    logger.error(
                        "Watchdog: PID %d still alive %ds after SIGTERM. "
                        "Sending SIGKILL.",
                        process.pid,
                        int(_WATCHDOG_KILL_GRACE_S),
                    )
                    process.kill()
                    process.wait()
                return _WATCHDOG_EXIT_CODE

            # Sleep until the soonest of (process exit, idle deadline).
            # Cap sleep so we still notice process exit promptly.
            sleep_for = min(1.0, max(0.1, idle_timeout_s - idle_for))
            time.sleep(sleep_for)
    except BaseException:
        # Interrupted (SIGTERM -> SystemExit, Ctrl-C): take the launcher
        # down before the caller tears down anything it depends on (e.g.
        # Copper), instead of leaving live ranks behind. subprocess.run on
        # the no-timeout path already does this.
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=_WATCHDOG_KILL_GRACE_S)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        raise
    finally:
        # Always give the reader thread a chance to flush remaining
        # buffered output — covers normal exit, watchdog kill, and any
        # unexpected exception out of the poll loop.
        reader_done.wait(timeout=2.0)


def _run_with_retries(
    cmd: Sequence[str],
    idle_timeout_s: Optional[int],
    retries: int,
) -> int:
    """Wrap :func:`_run_with_watchdog` in a non-zero-exit retry loop.

    Re-executes *cmd* up to ``retries`` additional times when the
    previous attempt returns a non-zero exit code (including the
    watchdog's 124). Applies exponential backoff between attempts:
    5s, 10s, 20s, 40s, then capped at ``_RETRY_BACKOFF_CAP_S``.
    """
    max_attempts = max(1, retries + 1)
    last_rc = 0
    for attempt in range(1, max_attempts + 1):
        if attempt > 1:
            backoff = min(_RETRY_BACKOFF_CAP_S, 5.0 * (2 ** (attempt - 2)))
            logger.warning(
                "Retry %d/%d (prior exit=%d). Waiting %.0fs before relaunch...",
                attempt - 1,
                max_attempts - 1,
                last_rc,
                backoff,
            )
            time.sleep(backoff)
            logger.info("Retry attempt %d/%d", attempt, max_attempts)
        last_rc = _run_with_watchdog(cmd, idle_timeout_s)
        if last_rc == 0:
            if attempt > 1:
                logger.info(
                    "Retry attempt %d succeeded after %d prior failure(s).",
                    attempt,
                    attempt - 1,
                )
            return 0
    return last_rc


def _split_launch_and_command(
    argv: Sequence[str],
) -> tuple[list[str], list[str]]:
    """Split ezpz launch args from the command to execute at the first ``--``."""
    if "--" in argv:
        idx = list(argv).index("--")
        return list(argv[:idx]), list(argv[idx + 1 :])
    return list(argv), []


def _resolve_launch_python() -> str:
    """Pick the python interpreter to prefix into the launch command.

    Resolution order:

    1. ``$VIRTUAL_ENV/bin/python3`` if it exists
    2. ``$VIRTUAL_ENV/bin/python`` if it exists (some envs lack the
       versioned symlink)
    3. ``shutil.which("python3")`` — picks up conda envs and pyenv
       shims via PATH
    4. ``sys.executable`` — last resort

    ``sys.executable`` is *intentionally* the last fallback: it's
    frozen at interpreter startup and on HPC clusters often points
    to a Lustre-resident venv that the user has since copied to
    ``/tmp`` (via ``ezpz yeet-env``).  Returning that stale path
    re-imports modules from Lustre and defeats the whole point of
    the local copy.  Both ``$VIRTUAL_ENV/bin/python*`` and a fresh
    ``shutil.which`` reflect the current ``activate``-d environment.
    """
    venv = os.environ.get("VIRTUAL_ENV")
    if venv:
        for name in ("python3", "python"):
            candidate = os.path.join(venv, "bin", name)
            if os.path.isfile(candidate):
                return candidate
    return shutil.which("python3") or sys.executable


def command_exists(cmd: str) -> bool:
    """Return True when the command is discoverable on PATH."""
    from ezpz.configs import command_exists as _command_exists

    return _command_exists(cmd)


def get_scheduler(_scheduler: Optional[str] = None) -> str:
    """Delegate scheduler detection to the configs module."""
    from ezpz.configs import get_scheduler as _get_scheduler

    return _get_scheduler(_scheduler=_scheduler)


def run_bash_command(command: str) -> subprocess.CompletedProcess[str]:
    """Execute a bash command and capture its output.

    ``command`` is a shell command line and is passed to ``bash -c``.
    Callers must not interpolate untrusted input into it.
    """

    return subprocess.run(
        ["bash", "-c", command],
        check=False,
        text=True,
        errors="replace",  # ezpz#163: tolerate non-utf8 child bytes
        capture_output=True,
    )


def _log_json_log_file(active_logger) -> None:
    json_log_file = get_json_log_file()
    if json_log_file is not None:
        active_logger.info("Logs available at: %s", json_log_file)


EZPZ_LOG_LEVEL: str = os.environ.get("EZPZ_LOG_LEVEL", "INFO").upper()


def parse_args(argv: Optional[Sequence[str]] = None):
    """Parse command line arguments."""
    argv = [] if argv is None else list(argv)
    launch_argv, command_from_sep = _split_launch_and_command(argv)
    if any(flag in launch_argv for flag in ("-h", "--help")):
        # Show help with the positional command documented.
        parser = build_launch_parser(include_command=True)
        parser.parse_args(launch_argv)
    parser = build_launch_parser(include_command=False)
    args, unknown = parser.parse_known_args(launch_argv)
    args.command = command_from_sep if command_from_sep else unknown
    # Unknown flags that precede the ``--`` separator are forwarded to the
    # underlying launcher (e.g., mpirun -x FOO=bar -- python ...).
    args.launcher_args = unknown if command_from_sep else []

    # Cross-flag validation. argparse mutex groups can't express
    # "--auto-retry vs --retries with a non-zero value" (since
    # --retries defaults to 0), so do it here. Same for --auto-retry
    # needing an explicit size — the value depends on whether the user
    # passed the flag at all, which argparse can't observe from
    # inside the parser.
    if getattr(args, "auto_retry", False):
        if getattr(args, "retries", 0):
            raise SystemExit(
                "--auto-retry is mutually exclusive with --retries. "
                "--retries is bounded per-process retry; --auto-retry "
                "is unbounded node-level failover. Pick one."
            )
        # What auto-retry actually needs is the ACTIVE HOST COUNT, so
        # it can split the allocation into active + spare. --nproc
        # gives that indirectly (ranks -> hosts); --nhosts gives it
        # directly. Accept either rather than forcing users to convert
        # a node count into a rank count just to satisfy this check.
        # Both default to -1, which lets us tell "not provided" apart
        # from "provided but nonsensical". Collapsing the two would tell
        # a user who typed `--nhosts 0` to "pass --nhosts", which is
        # actively confusing.
        _nproc = getattr(args, "nproc", -1)
        _nhosts = getattr(args, "nhosts", -1)
        for _flag, _val in (("--nproc", _nproc), ("--nhosts", _nhosts)):
            if _val != -1 and _val <= 0:
                raise SystemExit(
                    f"--auto-retry: {_flag} must be > 0, got {_val}. The "
                    "auto-retry loop needs a positive active size to "
                    "split the allocation into active + spare hosts."
                )
        if _nproc <= 0 and _nhosts <= 0:
            raise SystemExit(
                "--auto-retry requires the active size to be set "
                "explicitly: pass --nhosts (-nh/--nnodes) or --nproc "
                "(-n/--np). The auto-retry loop needs it to split the "
                "PBS allocation into active + spare hosts."
            )
    return args


def _normalize_command(command: Sequence[str] | str) -> list[str]:
    """Return a list suitable for ``subprocess`` from *command*."""

    if isinstance(command, str):
        return shlex.split(command)
    return list(command)


def _mpirun_supports_flag(flag: str) -> bool:
    try:
        proc = subprocess.run(
            ["mpirun", "--help"],
            check=False,
            capture_output=True,
            text=True,
            errors="replace",  # ezpz#163: tolerate non-utf8 child bytes
        )
    except Exception:
        return False
    output = f"{proc.stdout}\n{proc.stderr}"
    return flag in output


def _get_mpirun_env_flags() -> list[str]:
    if _mpirun_supports_flag("--envall"):
        return ["--envall"]
    if _mpirun_supports_flag("-envall"):
        return ["-envall"]
    env_keys = []
    if os.environ.get("TORCH_DEVICE"):
        env_keys.append("TORCH_DEVICE")
    if _mpirun_supports_flag("-x") and env_keys:
        flags: list[str] = []
        for key in env_keys:
            flags.extend(["-x", key])
        return flags
    return []


def _normalize_cpu_bind_value(cpu_bind: Optional[str]) -> Optional[str]:
    """Normalize user-provided CPU bind values to a launcher value."""
    if cpu_bind is None:
        return None
    normalized = cpu_bind.strip().removeprefix("--cpu-bind=").strip()
    return normalized or None


def _cpu_bind_launcher_args(cpu_bind: Optional[str]) -> list[str]:
    """Render launcher args for CPU bind, if provided."""
    if cpu_bind is None:
        return []
    return [f"--cpu-bind={cpu_bind}"]


def run_command(
    command: Sequence[str] | str, filters: Optional[Sequence[str]] = None
) -> int:
    """Run a command and print its output line by line.

    Args:

    - command (str or list): The command to run. If a string, it will be split
      into a list
    - filters (list, optional): A list of strings to filter the output
      lines.
    """
    # XXX: Replace `subprocess.Popen`
    # with `subprocess.run` for better error handling ??
    # <https://docs.python.org/3.10/library/subprocess.html#subprocess.run>
    cmd_list = _normalize_command(command)

    if filters is not None and len(filters) > 0:
        logger.info(f"Caught {len(filters)} filters")
    logger.info(
        " ".join(
            [
                "Running command:\n",
                shlex.join(cmd_list),
            ]
        )
    )
    os.environ["EZPZ_RUN_COMMAND"] = str(cmd_list)
    with subprocess.Popen(
        cmd_list,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",  # ezpz#163: tolerate non-utf8 child bytes
        bufsize=1,
        close_fds=True,
    ) as process:
        assert process.stdout is not None
        for line in process.stdout:
            if (
                filters is None
                or len(filters) == 0
                or not any(f in line for f in filters)
            ):
                print(line.rstrip())
    return process.returncode or 0


def get_command_to_launch_from_argv() -> Optional[str | list[str]]:
    """Return the command specified on ``sys.argv`` or ``None`` if absent."""
    assert len(sys.argv) > 1, "No command to run."
    # cmd_to_launch = shlex.join(sys.argv[1:])
    cmd_to_launch = " ".join(sys.argv[1:])

    return cmd_to_launch


def configure_warnings():
    """Silence noisy deprecation warnings for child processes."""
    import os
    import warnings

    warnings.filterwarnings("ignore", category=DeprecationWarning)
    os.environ["PYTHONWARNINGS"] = "ignore::DeprecationWarning:__main__"


def get_aurora_filters(additional_filters: Optional[list] = None) -> list:
    """Return log filtering patterns tailored for Aurora clusters."""
    mn = ezpz.get_machine()
    filters = [*additional_filters] if additional_filters else []
    if mn.lower() == "aurora":
        if EZPZ_LOG_LEVEL == "DEBUG":
            filters = []
        else:
            filters += [
                "cuda",
                "CUDA",
                "cuDNN",
                "cuBLAS",
                "[W501",
                "AttributeError: 'MessageFactory' object has no attribute 'GetPrototype'",
                "  Overriding a previously registered kernel",
                "operator: aten::_cummax_helper",
                "    registered at build",
                "dispatch key: XPU",
                "previous kernel: registered at",
                "pkg_resources is deprecated as an API",
                "import pkg_resources",
                "UserWarning: pkg_resources",
                "new kernel: registered at",
                "/build/pytorch/build/aten/src/ATen/RegisterSchema.cpp",
                "Setting ds_accelerator to xpu",
                "Trying to register 2 metrics with the same name",
                "TF-TRT Warning",
                "Warning only once",
                "measureDifference between two events",
                "AttributeError",
                "Initialized with serialization",
                "AttributeError: 'MessageFactory' object has no attribute 'GetPrototype'",
                "In file included from /var/run/palsd/",
                "/opt/aurora/26.26.0/oneapi/compiler/latest/include/sycl/sycl.hpp:41:1",
                '41 | __SYCL_WARNING("You are including <sycl/sycl.hpp> without -fsycl flag',
                "| ^",
                "/opt/aurora/26.26.0/oneapi/compiler/latest/include/sycl/sycl.hpp:34:29: note:",
                "34 | #define __SYCL_WARNING(msg) _Pragma(__SYCL_TOSTRING(GCC warning msg))",
                # |                             ^
                "<scratch space>:58:6: note: expanded from here",
                '58 |  GCC warning "You are including <sycl/sycl.hpp> without -fsycl flag, which is errorenous for device code compilation.',
                "This warning can be disabled by setting SYCL_DISABLE_FSYCL_SYCLHPP_WARNING macro.",
                "|      ^",
                '# "operator: aten::geometric"',
                "1 warning generated.",
                "|                             ^",
                '41 | __SYCL_WARNING("You are including <sycl/sycl.hpp> without -fsycl flcan be disabled by setting SYCL_DISABLE_FSYCL_SYCLHPP_WARNING macro."',
                "ag, \\",
                "34 | #define __SYCL_WARNING(msg) _Pragma(__SYCL_TOmacro.",
                "STRING(GCC warning msg))",
                '41 | __SYCL_WARNING("are including <sycl/sycl.hpp> without -fsycl flag, \\',
                "by setting SYCL_DISABLE_FSYCL_SYCLHPP_WARNING macro.",
            ]
        logger.info(
            " ".join(
                [
                    "Filtering for Aurora-specific messages.",
                    "To view list of filters, run with EZPZ_LOG_LEVEL=DEBUG",
                ]
            )
        )
    logger.debug(f"Filters: {filters}")
    return filters


def kill_existing_processes(
    filters: Optional[list] = None,
    additional_filters: Optional[list] = None,
) -> int:
    """Kill existing processes that match the filters."""
    # TODO: Run this as preamble to launching
    filters = [] if filters is None else filters
    if ezpz.get_machine().lower() == "aurora":
        filters += get_aurora_filters(additional_filters=additional_filters)

    if len(filters) == 0:
        logger.info("No filters provided; skipping process cleanup.")
        return 0

    logger.info(f"Killing existing processes with filters: {filters}")
    filter_pattern = " ".join(filters)
    cmd = ["pkill", "-f", filter_pattern]
    return run_command(cmd, filters=filters)


def get_active_jobid() -> str | None:
    """Return the job identifier for the currently running PBS/SLURM job."""
    from ezpz.configs import get_scheduler

    scheduler = get_scheduler().lower()
    if scheduler == "pbs":
        import ezpz.pbs

        return ezpz.pbs.get_pbs_jobid_of_active_job()
    elif scheduler == "slurm":
        import ezpz.slurm

        return ezpz.slurm.get_slurm_jobid_of_active_job()
    else:
        return None


def get_nodelist_of_active_job() -> list[str] | None:
    """Get nodelist of active job."""
    from ezpz.configs import get_scheduler

    scheduler = get_scheduler().lower()
    if scheduler == "pbs":
        import ezpz.pbs

        jobid = ezpz.pbs.get_pbs_jobid_of_active_job()
        if jobid is not None:
            return ezpz.pbs.get_pbs_nodelist_from_jobid(jobid)
    elif scheduler == "slurm":
        import ezpz.slurm

        jobid = ezpz.slurm.get_slurm_jobid_of_active_job()
        if jobid is not None:
            return ezpz.slurm.get_nodelist_from_slurm_jobid(jobid)
    return None


def get_hostfile_of_active_job():
    """Get hostfile of active job."""
    from ezpz.configs import get_scheduler

    scheduler = get_scheduler().lower()
    if scheduler == "pbs":
        import ezpz.pbs

        return ezpz.pbs.get_pbs_nodefile_of_active_job()
    elif scheduler == "slurm":
        import ezpz.slurm

        # jobid = ezpz.slurm.get_slurm_jobid_of_active_job()
        # if jobid is not None:
        #     return ezpz.slurm.get_slurm_nodefile_from_jobid(jobid)
        return ezpz.slurm.get_slurm_nodefile_of_active_job()
    return None


def build_executable(
    launch_cmd: Optional[str] = None,
    cmd_to_launch: Optional[str | list[str]] = None,
    include_python: bool = False,
    ngpus: Optional[int] = None,
    nhosts: Optional[int] = None,
    ngpu_per_host: Optional[int] = None,
    hostfile: Optional[str | os.PathLike | Path] = None,
    cpu_bind: Optional[str] = None,
    extra_launch_args: Optional[Sequence[str]] = None,
    copper_prefix: Optional[Sequence[str]] = None,
) -> list:
    """Build the full executable command to launch.

    Args:
        launch_cmd (str, optional): The command to launch the job. If None,
            will be built using `build_launch_cmd()`.
        cmd_to_launch (str or list, optional): The command to run on the job.
            If None, will be taken from `sys.argv`.
        include_python (bool, optional): Whether to include the python
            executable in the command. Defaults to False.
        extra_launch_args (Sequence[str], optional): Additional arguments to
            append to the scheduler/launcher invocation (e.g., mpirun flags).
        copper_prefix (Sequence[str], optional): Wrapper tokens inserted
            between the launcher and the launched command (e.g. a Copper
            shim that exports ``PYTHONPATH`` inside each rank).

    Returns:
        list[str]: The full command to launch the job.
    """
    extra_launch_args = list(extra_launch_args) if extra_launch_args else []
    copper_prefix = list(copper_prefix) if copper_prefix else []
    from ezpz.pbs import build_launch_cmd

    launch_cmd = (
        build_launch_cmd(
            ngpus=ngpus,
            nhosts=nhosts,
            ngpu_per_host=ngpu_per_host,
            hostfile=hostfile,
            cpu_bind=cpu_bind,
        )
        if launch_cmd is None
        else launch_cmd
    )
    cmd_to_launch = (
        get_command_to_launch_from_argv()
        if cmd_to_launch is None
        else cmd_to_launch
    )
    cmd_to_launch_list: list[str] = (
        shlex.split(cmd_to_launch)
        if isinstance(cmd_to_launch, str)
        else (cmd_to_launch if cmd_to_launch is not None else [])
    )
    if include_python:
        found_python = any("python" in str(p) for p in cmd_to_launch_list)
        if not found_python:
            cmd_to_launch_list.insert(0, _resolve_launch_python())

    cmd_to_launch_str = shlex.join(cmd_to_launch_list)
    logger.info("Building command to execute by piecing together:")
    logger.info(f"(1.) launch_cmd: {launch_cmd}")
    logger.info(f"(2.) cmd_to_launch: {cmd_to_launch_str}")
    executable = [
        *shlex.split(launch_cmd),
        *extra_launch_args,
        *copper_prefix,
        *cmd_to_launch_list,
    ]
    # executable = [
    #     shlex.join(launch_cmd.split(' ')), *cmd_to_launch_list
    # ]
    # return shlex.split(shlex.join(executable))
    return executable


def _resolve_auto_retry_node_pool(
    hostfile: Optional[Path],
    scheduler_nodelist: Optional[Sequence[str]],
) -> list[str]:
    """Pick the node pool for ``--auto-retry`` to split into active + spare.

    Priority:

    1. ``hostfile`` if the user passed one — they might have pre-
       filtered the scheduler's list (e.g. dropped known-bad nodes
       from a previous job) and silently switching back would undo
       that work.
    2. ``scheduler_nodelist`` from PBS/SLURM otherwise.

    Raises :class:`SystemExit` if neither source yields a non-empty
    list — auto-retry can't split a pool of zero hosts.
    """
    if hostfile is not None:
        try:
            lines = hostfile.read_text().splitlines()
        except OSError as exc:
            raise SystemExit(
                f"--auto-retry: failed to read --hostfile {hostfile}: "
                f"{exc}"
            ) from exc
        pool = [ln.strip() for ln in lines if ln.strip()]
        if not pool:
            raise SystemExit(
                f"--auto-retry: --hostfile {hostfile} is empty. "
                "Cannot split into active + spare."
            )
        return pool
    if scheduler_nodelist:
        return list(scheduler_nodelist)
    raise SystemExit(
        "--auto-retry: failed to read the PBS nodelist (no active "
        "job?). Pass --hostfile explicitly or run inside a PBS/SLURM "
        "job. Cannot split into active + spare."
    )


def _ranks_to_hosts(nranks: int, ranks_per_host: int) -> int:
    """Ceiling-divide ranks → hosts.

    Example: 13 ranks on 12-GPU nodes → 2 hosts (not 1). We need
    enough hosts to fit every rank, not "as many as fit cleanly."

    Both args must be positive; the auto-retry wrapper validates
    at call time. Extracted so the auto-retry resolver and tests
    share a single canonical formula.
    """
    return (nranks + ranks_per_host - 1) // ranks_per_host


def _resolve_auto_retry_allocation(
    full_nodelist: Sequence[str],
    nproc_active_hosts: int,
    spare_nodes: "int | str | None",
    log_dir: Path,
):
    """Build a :class:`NodeAllocation` for ``--auto-retry``.

    Validates the spare-node policy against the actual PBS allocation
    and persists the active hostfile so the launcher (re-spawned each
    attempt with the same path) sees the current active set.

    ``spare_nodes`` semantics match the CLI flag:
      * ``"auto"``  → derive ``total - nproc_active_hosts``
      * ``int``     → explicit count (must fit in spare pool)
      * ``None``    → also ``auto`` (default when --auto-retry is set)
    """
    from ezpz.launch_autoretry import NodeAllocation, derive_spare_count

    total = len(full_nodelist)
    if nproc_active_hosts > total:
        raise SystemExit(
            f"--auto-retry: need {nproc_active_hosts} active hosts but "
            f"PBS allocation only has {total}"
        )

    spare_default = derive_spare_count(total, nproc_active_hosts)
    if spare_nodes is None or spare_nodes == "auto":
        resolved_spare = spare_default
    else:
        resolved_spare = int(spare_nodes)
        if resolved_spare > spare_default:
            raise SystemExit(
                f"--auto-retry: requested {resolved_spare} spare nodes "
                f"but allocation only has {spare_default} unused "
                f"(total={total}, active={nproc_active_hosts})"
            )

    # We slice the nodelist active-first, spare-second — only the
    # first nproc+resolved_spare hosts get used. Beyond that, the
    # PBS-allocated hosts just sit idle (consistent with how
    # failover.sh's `failover_init` truncates).
    slice_len = nproc_active_hosts + resolved_spare
    relevant_nodes = list(full_nodelist[:slice_len])

    log_dir.mkdir(parents=True, exist_ok=True)
    hostfile_path = log_dir / "active.hostfile"
    bad_nodes_path = log_dir / "bad_nodes.txt"

    allocation = NodeAllocation.from_full_nodelist(
        relevant_nodes,
        nproc_active_hosts,
        hostfile_path,
        bad_nodes_path,
    )
    logger.info(
        "[auto-retry] %d total / %d active / %d spare. Active hostfile: %s",
        total,
        len(allocation.active),
        len(allocation.spare),
        hostfile_path,
    )
    return allocation, hostfile_path


def _auto_retry_log_dir(jobid: str) -> Path:
    """Per-job log directory for attempt-N.log + bad_nodes.txt.

    Matches the bash lib's ``$FAILOVER_LOG_DIR`` shape
    (``$(pwd)/logs/failover-<short_jobid>``) so users grepping
    postmortems don't need to learn a second convention.
    """
    short = jobid.split(".", 1)[0]
    return Path.cwd() / "logs" / f"failover-{short}"


def launch(
    launch_cmd: Optional[str] = None,
    cmd_to_launch: Optional[str | list[str]] = None,
    include_python: bool = False,
    ngpus: Optional[int] = None,
    nhosts: Optional[int] = None,
    ngpu_per_host: Optional[int] = None,
    hostfile: Optional[str | os.PathLike | Path] = None,
    cpu_bind: Optional[str] = None,
    filters: Optional[list[str]] = None,
    launcher_args: Optional[Sequence[str]] = None,
    idle_timeout_s: Optional[int] = None,
    retries: int = 0,
    auto_retry: bool = False,
    spare_nodes: "int | str | None" = None,
    max_failover_retries: Optional[int] = None,
    copper: bool = False,
    copper_mount: Optional[str] = None,
    copper_log_dir: Optional[str] = None,
    copper_paths: Optional[Sequence[str]] = None,
    copper_module: str = "copper",
    copper_address_book: str = "facility",
) -> int:
    """Launch a command on the current {PBS, SLURM} job."""
    start = time.perf_counter()
    print("\n") if ezpz.get_rank() == 0 else None
    logger.info(f"----[🍋 ezpz.launch][started][{ezpz.get_timestamp()}]----")
    _log_json_log_file(logger)
    copper_config = None
    if copper:
        from ezpz.copper import (
            describe_config,
            prepare_copper_config,
        )

        copper_config = prepare_copper_config(
            paths=copper_paths,
            mount=copper_mount,
            log_dir=copper_log_dir,
            module=copper_module,
            address_book=copper_address_book,
        )
        for line in describe_config(copper_config):
            logger.info("copper: %s", line)

    jobid = get_active_jobid()
    assert jobid is not None, "No active job found."
    nodelist = get_nodelist_of_active_job()
    active_hostfile = get_hostfile_of_active_job()
    selected_hostfile: Optional[Path]
    if hostfile is not None:
        selected_hostfile = Path(hostfile).expanduser()
    else:
        selected_hostfile = (
            Path(active_hostfile).expanduser()
            if active_hostfile is not None
            else None
        )
    if selected_hostfile is not None and not selected_hostfile.exists():
        logger.warning(
            "Hostfile %s does not exist; continuing without explicit hostfile.",
            selected_hostfile,
        )
        selected_hostfile = None

    # --auto-retry path: split the full nodelist into active + spare
    # BEFORE building the launcher command, so the launcher's
    # topology inference sees the (smaller) active hostfile and we
    # don't trip _infer_topology's "ngpus > N_active*ppn" check on
    # the unused spare hosts.
    autoretry_allocation = None
    autoretry_log_dir: Optional[Path] = None
    if auto_retry:
        # CLI entrypoints (parse_args) already enforce this; the
        # check here is the library-level precondition for direct
        # `launch(auto_retry=True, ...)` callers. Same invariant,
        # different audience.
        #
        # The loop needs the ACTIVE HOST COUNT. `nhosts` states it
        # directly; `ngpus` implies it (ranks -> hosts). Either is
        # sufficient — requiring ngpus specifically just forced
        # node-count users to convert to ranks for no reason.
        if ngpus is None and nhosts is None:
            raise ValueError(
                "launch(auto_retry=True) requires nhosts or ngpus to "
                "be set explicitly. The auto-retry loop needs the "
                "active size to split the node pool into active + "
                "spare. (CLI: pass --nhosts / -nh, or --nproc / -n.)"
            )
        # Source the candidate node pool. Explicit --hostfile beats
        # the scheduler nodelist — see _resolve_auto_retry_node_pool.
        autoretry_pool = _resolve_auto_retry_node_pool(
            selected_hostfile, nodelist
        )
        # NB: GPU detection is deliberately NOT done here. The nhosts
        # route never needs it (an explicit host count is already the
        # answer), and ezpz.get_gpus_per_node() can raise
        # ModuleNotFoundError on a launcher/login node with no torch --
        # which would break a perfectly well-specified
        # `--auto-retry --nhosts N`. Only the ngpus route resolves it,
        # lazily, below.
        if nhosts is not None:
            # Explicit host count wins: it is what we need, verbatim,
            # with no ranks->hosts rounding in between. When BOTH are
            # given, honour nhosts and let the (unchanged) downstream
            # _infer_topology consistency checks flag any ngpus/nhosts
            # mismatch, rather than silently preferring one here.
            if nhosts <= 0:
                raise ValueError(
                    f"launch(auto_retry=True): nhosts must be > 0, "
                    f"got {nhosts}."
                )
            nhosts_active = nhosts
        else:
            assert ngpus is not None  # guarded above
            if ngpus <= 0:
                # Symmetric with the nhosts guard: _ranks_to_hosts(0, n)
                # returns 0, which would ask for a zero-host active set
                # and produce nonsense downstream.
                raise ValueError(
                    f"launch(auto_retry=True): ngpus must be > 0, "
                    f"got {ngpus}."
                )
            # Resolved HERE, not above, so the nhosts route never pays
            # for GPU detection (see the note at the top of this block).
            # `--ppn` (== ngpu_per_host) wins when given; else the
            # cluster's GPU count, the typical one-rank-per-GPU default.
            # `or 1` covers get_gpus_per_node() returning 0 on a
            # non-GPU node.
            ranks_per_node = ngpu_per_host or ezpz.get_gpus_per_node() or 1
            nhosts_active = _ranks_to_hosts(ngpus, ranks_per_node)
        autoretry_log_dir = _auto_retry_log_dir(jobid)
        autoretry_allocation, autoretry_hostfile = (
            _resolve_auto_retry_allocation(
                autoretry_pool,
                nhosts_active,
                spare_nodes,
                autoretry_log_dir,
            )
        )
        # Override: subsequent build_executable + topology inference
        # see the smaller active hostfile, not the full PBS aux file
        # (or the user-supplied --hostfile — both have been split into
        # active + spare and only the active subset goes to the launcher).
        selected_hostfile = autoretry_hostfile
        nhosts = nhosts_active

    logger.info(f"Job ID: {jobid}")
    logger.info(f"nodelist: {nodelist}")
    logger.info(f"hostfile: {selected_hostfile}")
    copper_started = False

    def _stop_copper_once() -> None:
        nonlocal copper_started
        if not copper_started:
            return
        copper_started = False
        import signal

        from ezpz.copper import stop_copper

        # A second SIGTERM must not abort the stop script half-way.
        prev = None
        if threading.current_thread() is threading.main_thread():
            prev = signal.signal(signal.SIGTERM, signal.SIG_IGN)
        try:
            stop_copper(copper_config)
        except Exception as exc:  # never mask the launch result
            logger.warning("Failed to stop Copper cleanly: %s", exc)
        finally:
            if prev is not None:
                signal.signal(signal.SIGTERM, prev)

    restore_sigterm = None
    if copper_config is not None:
        from ezpz.copper import start_copper

        # qdel / walltime expiry deliver SIGTERM, which Python does not turn
        # into an exception by default, so the BaseException cleanup below
        # would never run and the FUSE mount + daemons would outlive the
        # job. Convert it to SystemExit for the lifetime of the mount. This
        # is best-effort under PBS: kill_delay SIGKILLs the job before
        # stop_copper (~20s) completes (Aurora job 9146346), but it covers
        # plain `kill` and any scheduler with a longer grace period.
        restore_sigterm = _sigterm_as_system_exit()
        # Mark started *before* launching: a launcher that fails or times
        # out part-way may have brought daemons up on some nodes, and
        # stop_copper is safe to run against a partial start.
        copper_started = True
        try:
            start_copper(copper_config)
        except BaseException:
            _stop_copper_once()
            if restore_sigterm is not None:
                restore_sigterm()
            raise
    copper_prefix: list[str] = []
    if copper_config is not None:
        from ezpz.copper import copper_prefix as _copper_prefix

        copper_prefix = _copper_prefix(copper_config)
    try:
        cmd_list = build_executable(
            launch_cmd=launch_cmd,
            cmd_to_launch=cmd_to_launch,
            ngpus=ngpus,
            ngpu_per_host=ngpu_per_host,
            nhosts=nhosts,
            include_python=include_python,
            hostfile=selected_hostfile,
            cpu_bind=cpu_bind,
            extra_launch_args=launcher_args,
            copper_prefix=copper_prefix,
        )
    except BaseException:  # incl. SystemExit from the SIGTERM handler
        _stop_copper_once()
        if restore_sigterm is not None:
            restore_sigterm()
        raise
    cmd_str = shlex.join([f"{i}" for i in cmd_list])
    cmd = shlex.split(cmd_str)

    logger.info(
        f"Took: {time.perf_counter() - start:.2f} seconds to build command."
    )
    logger.info("Executing:\n" + "\n  ".join([f"{i}" for i in cmd_list]))
    t0 = time.perf_counter()

    os.environ["EZPZ_RUN_COMMAND"] = str(cmd)
    logger.info(f"Execution started @ {ezpz.get_timestamp()}...")
    cmd_start = time.perf_counter()
    try:
        if autoretry_allocation is not None:
            from ezpz.launch_autoretry import (
                AutoRetryConfig,
                DEFAULT_AUTO_RETRY_IDLE_TIMEOUT_S,
                run_with_auto_retry,
            )

            assert autoretry_log_dir is not None  # set above when auto_retry
            # Default --auto-retry's idle watchdog to 30min if the caller
            # didn't pass --timeout — matches FAILOVER_IDLE_TIMEOUT in
            # failover.sh and prevents 5h xccl hangs from burning the
            # full PBS walltime.
            effective_timeout = (
                idle_timeout_s
                if idle_timeout_s is not None
                else DEFAULT_AUTO_RETRY_IDLE_TIMEOUT_S
            )
            ar_config = AutoRetryConfig(
                cmd=list(cmd),
                log_dir=autoretry_log_dir,
                idle_timeout_s=effective_timeout,
                max_failover_retries=max_failover_retries,
            )
            retcode = run_with_auto_retry(ar_config, autoretry_allocation)
        else:
            retcode = _run_with_retries(
                cmd, idle_timeout_s=idle_timeout_s, retries=retries
            )
    except BaseException:
        _stop_copper_once()
        if restore_sigterm is not None:
            restore_sigterm()
        raise
    # Stop Copper *before* restoring the previous SIGTERM handler, so a
    # signal arriving now still goes through cleanup.
    _stop_copper_once()
    if restore_sigterm is not None:
        restore_sigterm()
    cmd_finish = time.perf_counter()
    _log_json_log_file(logger)
    logger.info(f"----[🍋 ezpz.launch][stop][{ezpz.get_timestamp()}]----")
    logger.info(f"Execution finished with {retcode}.")
    logger.info(f"Executing finished in {cmd_finish - cmd_start:.2f} seconds.")
    logger.info(
        f"Took {time.perf_counter() - t0:.2f} seconds to run. Exiting."
    )
    return retcode


def _sigterm_as_system_exit():
    """Raise ``SystemExit(143)`` on SIGTERM until the returned undo is called.

    Only installed from the main thread and only over the default handler,
    so an embedding application's own SIGTERM handling is left alone.

    Returns:
        A zero-argument callable restoring the previous handler, or ``None``
        when nothing was installed.
    """
    import signal
    import threading

    if threading.current_thread() is not threading.main_thread():
        return None
    try:
        previous = signal.getsignal(signal.SIGTERM)
    except (ValueError, AttributeError):
        return None
    if previous not in (signal.SIG_DFL, None):
        return None

    def _handler(signum, frame):  # noqa: ARG001
        logger.warning("Received SIGTERM; stopping Copper before exit.")
        raise SystemExit(128 + signal.SIGTERM)

    signal.signal(signal.SIGTERM, _handler)

    def _restore() -> None:
        signal.signal(signal.SIGTERM, previous)

    return _restore


def run(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for launching commands with scheduler fallback."""
    import ezpz.distributed

    configure_warnings()
    argv = [] if argv is None else list(argv)
    args = parse_args(argv)
    command_parts = [part for part in args.command if part]
    if not command_parts:
        if getattr(args, "print_source", False):
            from importlib import import_module

            launch_cli_mod = import_module("ezpz.cli.launch_cmd")
            source_path = Path(
                getattr(launch_cli_mod, "__file__", "")
            ).resolve()
            print(source_path)
            return 0
        raise SystemExit("No command provided to ezpz launch")

    scheduler = get_scheduler().lower()
    cli_cpu_bind = _normalize_cpu_bind_value(getattr(args, "cpu_bind", None))
    env_cpu_bind = _normalize_cpu_bind_value(os.environ.get("CPU_BIND"))
    selected_cpu_bind = cli_cpu_bind or env_cpu_bind
    if cli_cpu_bind is not None and env_cpu_bind is not None:
        logger.warning(
            "Both --cpu-bind and CPU_BIND are specified. "
            "Precedence order is: --cpu-bind > CPU_BIND. "
            "Using --cpu-bind=%s.",
            cli_cpu_bind,
        )

    if scheduler in {"pbs", "slurm"}:
        jobid = get_active_jobid()
        if jobid is not None:
            if getattr(args, "copper", False) and scheduler != "pbs":
                logger.error(
                    "--copper is currently supported on PBS (Aurora) only; "
                    "got scheduler=%s.",
                    scheduler,
                )
                return 2
            launcher_args = list(getattr(args, "launcher_args", []))
            if scheduler != "pbs":
                launcher_args.extend(
                    _cpu_bind_launcher_args(selected_cpu_bind)
                )
            try:
                rc = launch(
                    cmd_to_launch=command_parts,
                    include_python=False,
                    ngpus=(args.nproc if args.nproc > -1 else None),
                    nhosts=(args.nhosts if args.nhosts > -1 else None),
                    ngpu_per_host=(
                        args.nproc_per_node if args.nproc_per_node > -1 else None
                    ),
                    hostfile=args.hostfile,
                    cpu_bind=cli_cpu_bind if scheduler == "pbs" else None,
                    filters=args.filter,
                    launcher_args=launcher_args,
                    idle_timeout_s=getattr(args, "idle_timeout_s", None),
                    copper=getattr(args, "copper", False),
                    copper_mount=getattr(args, "copper_mount", None),
                    copper_log_dir=getattr(args, "copper_log_dir", None),
                    copper_paths=getattr(args, "copper_paths", None),
                    copper_module=getattr(args, "copper_module", "copper"),
                    copper_address_book=getattr(
                        args, "copper_address_book", "facility"
                    ),
                    retries=getattr(args, "retries", 0),
                    auto_retry=getattr(args, "auto_retry", False),
                    spare_nodes=getattr(args, "spare_nodes", None),
                    max_failover_retries=getattr(
                        args, "max_failover_retries", None
                    ),
                )
            except Exception as exc:
                from ezpz.copper import CopperError

                if isinstance(exc, CopperError):
                    logger.error("Copper setup failed: %s", exc)
                    ezpz.distributed.cleanup()
                    return 2
                raise
            ezpz.distributed.cleanup()
            return rc

    if getattr(args, "copper", False):
        logger.error("--copper requires an active PBS allocation (PBS_JOBID unset).")
        return 2
    requested_nproc = args.nproc if args.nproc > -1 else None
    requested_ppn = args.nproc_per_node if args.nproc_per_node > -1 else None
    requested_nhosts = args.nhosts if args.nhosts > -1 else None
    if requested_nproc is None and requested_nhosts is not None:
        # Derive ranks from the requested host count. `--ppn` when given,
        # else the machine's GPUs-per-node (the same fallback the
        # auto-retry path uses). Without this, `--nhosts N` with no
        # `--ppn` left requested_nproc None and silently fell through to
        # WORLD_SIZE-or-2 below -- so `--nhosts 4` would launch 2 ranks.
        # Only reachable now that --auto-retry accepts nhosts-only, but
        # the bug applies to any nhosts-only invocation on this path.
        _ppn = requested_ppn or ezpz.get_gpus_per_node() or 1
        requested_nproc = _ppn * requested_nhosts
    if requested_nproc is None:
        requested_nproc = int(os.environ.get("WORLD_SIZE", "2"))
    if getattr(args, "auto_retry", False):
        # The local-mpirun fallback has no node pool to split, so there
        # is nothing to fail over TO. Say so rather than appearing to
        # honour the flag.
        logger.warning(
            "--auto-retry has no effect without an active PBS/SLURM job: "
            "there is no allocation to split into active + spare hosts. "
            "Running the command once via the local mpirun fallback."
        )
    env_flags = _get_mpirun_env_flags()
    fallback_cmd = ["mpirun", *env_flags, "-np", str(requested_nproc)]
    if args.hostfile:
        fallback_cmd.extend(["--hostfile", args.hostfile])
    if requested_ppn is not None and requested_nhosts is not None:
        fallback_cmd.extend(["--map-by", f"ppr:{requested_ppn}:node"])
    fallback_cmd.extend(_cpu_bind_launcher_args(selected_cpu_bind))
    fallback_cmd.extend(getattr(args, "launcher_args", []))
    fallback_cmd.extend(command_parts)

    print("\n") if ezpz.get_rank() == 0 else None
    logger.info(f"----[🍋 ezpz.launch][started][{ezpz.get_timestamp()}]----")
    _log_json_log_file(logger)
    logger.info(
        "No active scheduler detected; falling back to local mpirun: %s",
        " ".join(shlex.quote(part) for part in fallback_cmd),
    )
    os.environ["EZPZ_RUN_COMMAND"] = " ".join(fallback_cmd)
    logger.info(f"Execution started @ {ezpz.get_timestamp()}...")
    cmd_start = time.perf_counter()
    retcode = _run_with_retries(
        fallback_cmd,
        idle_timeout_s=getattr(args, "idle_timeout_s", None),
        retries=getattr(args, "retries", 0),
    )
    cmd_finish = time.perf_counter()
    _log_json_log_file(logger)
    logger.info(f"----[🍋 ezpz.launch][stop][{ezpz.get_timestamp()}]----")
    logger.info(f"Execution finished with {retcode}.")
    logger.info(f"Executing finished in {cmd_finish - cmd_start:.2f} seconds.")
    ezpz.distributed.cleanup()
    return retcode


def main() -> int:
    """Backward-compatible console script entry point."""
    return run(sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
