"""Submit the full ``ezpz benchmark`` suite on ALCF machines and collect results.

This module implements ``ezpz bench-fleet``. It does not run any benchmark
locally: it ships the current working tree to each target as a wheel,
submits a PBS job that runs ``ezpz benchmark`` there, optionally polls for
completion, fetches the per-example logs and ``timings.csv`` back, and
prints a verdict table.

Subcommands:

``run``
    Build wheel -> submit to selected hosts -> wait -> collect -> report.
``submit``
    Build wheel and submit only; prints job ids (collect later).
``collect``
    Given a run id and the hosts, poll/fetch/report.

The per-host recipes live in :mod:`ezpz.bench_profiles`. Everything is
overridable from the CLI; the defaults reproduce the invocations that are
known to work on each machine.

Remote layout under the work dir::

    <workdir>/
        dist/ezpz_ai-<ver>-py3-none-any.whl
        setup.sh                 # generated; sourced by the job script
        job.pbs                  # the submitted script
        logs/job.log             # job stdout+stderr
        bench/timings.csv        # written by `ezpz benchmark --outdir $WORKDIR/bench`
        bench/report.md
        bench/<example>.log

Authentication is entirely the user's own ``ssh`` config (same as the rest
of ezpz's remote code). Nothing is stored locally except the fetched logs.
"""

from __future__ import annotations

import posixpath
import re
import shlex
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from collections.abc import Callable
from pathlib import Path

from ezpz.remote import get_job_status_via_ssh

from ezpz.bench_profiles import HostProfile, get_profile

_SAFE_TOKEN = re.compile(r"[A-Za-z0-9._-]+")

# PBS rejects a submission *before* queueing when the per-user queued-job
# limit is hit (observed: ``qsub: would exceed queue generic's per-user
# limit of jobs in 'Q' state``). Unlike other qsub failures, this one is
# safe to retry: the job was not accepted at all.
_QUEUE_LIMIT_RE = re.compile(
    r"would exceed queue .*per-user limit of jobs|queue.*per-user limit"
    r"|queued_jobs_threshold|too many queued jobs",
    re.IGNORECASE,
)
_RETRY_BACKOFF_CAP_S = 60.0


def _progress(host: str, message: str, *, style: str = "cyan") -> None:
    try:
        from ezpz import bench_fleet_render as render

        render.print_progress(host, message, style=style)
    except ImportError:
        print(f"[{host}] {message}", flush=True)


def _is_queue_limit_error(text: str) -> bool:
    return bool(_QUEUE_LIMIT_RE.search(text or ""))


def validate_run_id(run_id: str) -> str:
    """Reject run ids that would break PBS directives or remote paths."""
    if not _SAFE_TOKEN.fullmatch(run_id):
        raise ValueError(
            f"invalid --run-id {run_id!r}: only letters, digits, '.', '_' and '-' are allowed"
        )
    return run_id


__all__ = [
    "HostResult",
    "FleetResult",
    "build_wheel",
    "render_setup_script",
    "render_job_script",
    "submit_host",
    "poll_host",
    "fetch_remote_tail",
    "fetch_wandb_urls",
    "parse_wandb_urls",
    "collect_host",
    "collect_metrics_jsonl",
    "metrics_report",
    "metrics_rows",
    "MetricsRow",
    "format_report",
    "overall_verdict",
    "run_fleet",
    "collect_fleet",
]

QSUB = "/opt/pbs/bin/qsub"


def _run(
    cmd: list[str], *, cwd: str | Path | None = None
) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd, cwd=cwd, capture_output=True, text=True, check=False
    )


_WANDB_URL_RE = re.compile(r"https://wandb\.ai/[A-Za-z0-9_.\-]+/[A-Za-z0-9_.\-]+/runs/[A-Za-z0-9_.\-]+")

_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


def parse_wandb_urls(text: str) -> list[str]:
    """Extract unique ``wandb.ai/<entity>/<project>/runs/<id>`` URLs from *text*.

    ANSI escapes are stripped first, and URLs are de-duplicated in order of
    first appearance. Trailing sentence punctuation is trimmed.
    """
    if not text:
        return []
    clean = _ANSI_RE.sub("", text)
    seen: dict[str, None] = {}
    for match in _WANDB_URL_RE.finditer(clean):
        seen.setdefault(match.group(0).rstrip(".,;:)]}"), None)
    return list(seen)


def fetch_wandb_urls(
    host: str, remote_dir: str, *, timeout: int = 20
) -> list[str]:
    """Grep every ``*.log`` under *remote_dir* for wandb run URLs.

    One SSH round-trip; only matched URLs cross the wire. Returns an empty
    list on any failure so the wait loop keeps polling.
    """
    q_dir = shlex.quote(remote_dir)
    # grep -o keeps the transfer to just the matching URLs; exits 1 on no match.
    cmd = (
        f"grep -hoE 'https://wandb\\.ai/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+/runs/[A-Za-z0-9_.-]+' "
        f"{q_dir}/*.log 2>/dev/null"
    )
    try:
        proc = _ssh(host, cmd, timeout=timeout)
    except Exception:
        return []
    return parse_wandb_urls(proc.stdout)


def fetch_remote_tail(
    host: str,
    remote_dir: str,
    *,
    lines: int = 8,
    timeout: int = 20,
    on_error: Callable[[str], None] | None = None,
) -> tuple[str | None, str] | None:
    """Return ``(filename, tail)`` for the newest ``*.log`` under *remote_dir*.

    One SSH round-trip. Returns ``None`` when no log exists yet or the
    directory is not reachable; ``(None, "")`` is avoided. Never raises:
    failures are reported as ``None`` so the wait loop keeps polling.
    ``on_error`` (if given) receives a one-line diagnostic on every ``None``
    return so callers can surface silent fetch failures.
    """
    def _fail(reason: str):
        if on_error is not None:
            try:
                on_error(reason)
            except Exception:
                pass
        return None

    q_dir = shlex.quote(remote_dir)
    n = max(1, int(lines))
    cmd = (
        f"f=$(ls -t {q_dir}/*.log 2>/dev/null | head -n 1) || exit 3; "
        f'[ -n "$f" ] && [ -r "$f" ] || exit 4; '
        f"printf '@@NAME=%s\n' \"$f\"; tail -n {n} -- \"$f\""
    )
    try:
        proc = _ssh(host, cmd, timeout=timeout)
    except Exception as exc:
        return _fail(f"ssh failed: {exc}")
    if proc.returncode == 3:
        return _fail(f"no *.log under {remote_dir} yet")
    if proc.returncode == 4:
        return _fail(f"{remote_dir} has no readable *.log")
    if proc.returncode != 0:
        stderr = (proc.stderr or "").strip().splitlines()
        detail = stderr[-1] if stderr else f"exit {proc.returncode}"
        return _fail(f"remote tail failed: {detail}")
    if not proc.stdout:
        return _fail("remote tail returned empty output")
    out = proc.stdout
    if not out.startswith("@@NAME="):
        # Unexpected output shape; surface it raw rather than crash.
        return (None, out)
    first, _, rest = out.partition("\n")
    return (posixpath.basename(first[len("@@NAME="):].strip()), rest)


def _ssh(
    host: str, remote_cmd: str, *, timeout: int = 300, stdin: str | None = None
) -> subprocess.CompletedProcess:
    return subprocess.run(
        [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=15",
            host,
            remote_cmd,
        ],
        input=stdin,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _dist_version() -> str:
    from ezpz import __version__

    return __version__


def _now_stamp() -> str:
    import uuid

    return time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]


def repo_root() -> Path:
    """Locate the ezpz source tree containing this file."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").is_file() and (
            parent / "src" / "ezpz"
        ).is_dir():
            return parent
    raise RuntimeError(f"could not locate ezpz source tree from {here}")


def build_wheel(dest_dir: Path, *, root: Path | None = None) -> Path:
    """Build a wheel of the current checkout and return its path."""
    root = root or repo_root()
    dest_dir.mkdir(parents=True, exist_ok=True)
    for old in dest_dir.glob("ezpz_ai-*.whl"):
        old.unlink()
    proc = _run(
        ["uv", "build", "--wheel", "--out-dir", str(dest_dir), str(root)],
        cwd=root,
    )
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr or proc.stdout)
        raise RuntimeError(f"uv build failed ({proc.returncode})")
    wheels = sorted(dest_dir.glob("ezpz_ai-*-py3-none-any.whl"))
    if not wheels:
        raise RuntimeError(f"uv build produced no wheel in {dest_dir}")
    return wheels[-1]


def render_setup_script(profile: HostProfile, wheel_name: str) -> str:
    """Render the remote env-setup script (``@WHEEL@`` -> wheel filename)."""
    body = profile.setup_script.replace("@WHEEL@", wheel_name)
    # NB: no `set -u` here: the Lmod init file references $ZSH_EVAL_CONTEXT,
    # which is unbound under nounset and aborts the job before it starts.
    header = f"#!/bin/bash\nset -eo pipefail\n# generated by ezpz bench-fleet for {profile.host}\n"
    return header + body


def render_job_script(
    profile: HostProfile,
    *,
    workdir: str,
    run_id: str,
    run_examples: str | None,
    bench_outdir: str,
    model: str | None = None,
) -> str:
    """Render the PBS job script for *profile*."""
    flags = []
    if run_examples:
        flags.append(f"--run {shlex_quote(run_examples)}")
    if model:
        flags.append(f"--model {shlex_quote(model)}")
    flag_str = (" " + " ".join(flags)) if flags else ""
    bench_cmd = (
        f"ezpz benchmark{flag_str} --outdir {shlex_quote(bench_outdir)}"
    )
    env_lines = "\n".join(
        f"export {k}={v}" for k, v in sorted(profile.env.items())
    )
    return f"""#!/bin/bash -l
#PBS -N {profile.job_name.format(run_id=run_id)}
#PBS -A {profile.account}
#PBS -q {profile.queue}
#PBS -l select={profile.nodes}
#PBS -l walltime={profile.walltime}
#PBS -l filesystems={profile.filesystems}
#PBS -j oe
#PBS -o {workdir}/logs/job.log
set -eo pipefail
# Shared TMPDIR: PBS's default is node-local and deep workdirs overflow
# Linux's 107-byte AF_UNIX sun_path used by torch multiprocessing.
# Override with EZPZ_TMPDIR.
if [ -n "${{EZPZ_TMPDIR:-}}" ]; then
  export TMPDIR="$EZPZ_TMPDIR"
elif [ ${{#PWD}} -le 64 ]; then
  export TMPDIR="$PWD"
else
  TMPDIR="$HOME/.ezpz/tmp"; mkdir -p "$TMPDIR" && export TMPDIR
fi
export WORKDIR={shlex_quote(workdir)}
mkdir -p "$WORKDIR"/logs "$WORKDIR"/bench "$WORKDIR"/dist
{env_lines}
source "$WORKDIR/setup.sh"
cd "$WORKDIR"
{bench_cmd}
"""


def shlex_quote(s: str) -> str:
    return shlex.quote(s)


@dataclass
class HostResult:
    host: str
    workdir: str
    job_id: str | None = None
    status: str = (
        "pending"  # pending|submitted|running|done|failed|unreachable|skipped
    )
    # Nodes requested at submit time (from the host profile). Reported until
    # the scheduler tells us otherwise via qstat.
    nodes: int | None = None
    exit_code: int | None = None
    bench_dir: str | None = None
    timings_csv: str | None = None
    report_md: str | None = None
    error: str | None = None
    log_tail: list[str] = field(default_factory=list)
    wandb_urls: list[str] = field(default_factory=list)


@dataclass
class FleetResult:
    run_id: str
    results: list[HostResult] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return bool(self.results) and all(
            r.status == "done" and r.exit_code == 0 for r in self.results
        )

    def summary(self) -> str:
        lines = [f"run_id: {self.run_id}"]
        for r in self.results:
            code = "" if r.exit_code is None else f" exit={r.exit_code}"
            detail = r.error or ""
            lines.append(
                f"  {r.host:8s} {r.status:10s}{code}  {detail}".rstrip()
            )
        return "\n".join(lines)


def submit_host(
    profile: HostProfile,
    *,
    wheel: Path,
    workdir: str,
    run_id: str,
    run_examples: str | None,
    dry_run: bool = False,
    model: str | None = None,
    qsub_retries: int = 20,
    qsub_retry_interval: float = 30.0,
) -> HostResult:
    """Stage the wheel + scripts on *profile.host* and submit the job."""
    res = HostResult(host=profile.host, workdir=workdir, nodes=profile.nodes)
    bench_outdir = posixpath.join(workdir, "bench")  # == $WORKDIR/bench
    setup = render_setup_script(profile, wheel.name)
    job = render_job_script(
        profile,
        workdir=workdir,
        run_id=run_id,
        run_examples=run_examples,
        bench_outdir=bench_outdir,
        model=model,
    )
    if dry_run:
        print(
            f"===== {profile.host}: setup.sh =====\n{setup}\n===== {profile.host}: job.pbs =====\n{job}"
        )
        res.status = "skipped"
        return res

    made = _ssh(
        profile.host,
        f"mkdir -p {shlex_quote(workdir)}/dist {shlex_quote(workdir)}/logs {shlex_quote(workdir)}/bench",
    )
    if made.returncode != 0:
        res.status = "unreachable"
        res.error = (made.stderr or made.stdout).strip()[:500]
        return res

    cp = subprocess.run(
        [
            "scp",
            "-q",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=30",
            str(wheel),
            f"{profile.host}:{workdir}/dist/{wheel.name}",
        ],
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    if cp.returncode != 0:
        res.status = "failed"
        res.error = f"scp wheel: {(cp.stderr or cp.stdout).strip()[:400]}"
        return res

    for name, body in (("setup.sh", setup), ("job.pbs", job)):
        proc = _ssh(
            profile.host,
            f"cat > {shlex_quote(workdir)}/{name}",
            timeout=60,
            stdin=body,
        )
        if proc.returncode != 0:
            res.status = "failed"
            res.error = f"upload {name}: {proc.stderr.strip()[:300]}"
            return res

    attempt = 0
    while True:
        attempt += 1
        qsub = _ssh(
            profile.host,
            f"cd {shlex_quote(workdir)} && {QSUB} job.pbs",
            timeout=120,
        )
        if qsub.returncode != 0:
            message = (qsub.stderr or qsub.stdout).strip()[:400]
            if not (
                attempt <= qsub_retries and _is_queue_limit_error(message)
            ):
                res.status = "failed"
                res.error = f"qsub: {message}"
                return res
            time.sleep(
                min(_RETRY_BACKOFF_CAP_S, qsub_retry_interval * attempt)
            )
            continue
        job_id = qsub.stdout.strip().split()[0] if qsub.stdout.strip() else None
        if not job_id:
            res.status = "failed"
            res.error = f"qsub produced no job id: stdout={qsub.stdout!r} stderr={qsub.stderr!r}"
            return res
        res.job_id = job_id
        res.status = "submitted"
        return res


def poll_host(
    host: str,
    job_id: str,
    *,
    timeout: float = 0,
    interval: float = 30.0,
    on_poll=None,
) -> tuple[str, int | None]:
    """Poll PBS until the job exits. Returns ``(state, exit_code)``.

    ``state`` is one of ``done`` (has an ``Exit_status``), ``running`` (still
    in the queue when *timeout* elapsed), or ``unknown`` (qstat returned
    nothing usable, e.g. the job record was purged). ``timeout=0`` performs a
    single non-blocking check; a negative value polls forever. SSH transport
    failures are retried (until the deadline) rather than treated as fatal,
    so a transient blip does not abort a long wait.
    """
    deadline = None if timeout < 0 else time.monotonic() + timeout
    single = timeout == 0
    last_error: Exception | None = None
    started = time.monotonic()

    def _report(
        status,
        state=None,
        elapsed=None,
        exit_code=None,
        queue=None,
        error=None,
        nodes=None,
    ):
        if on_poll is None:
            return
        try:
            on_poll(
                host=host,
                job_id=job_id,
                status=status,
                state=state,
                elapsed=elapsed,
                exit_code=exit_code,
                queue=queue,
                error=error,
                nodes=nodes,
                waited=time.monotonic() - started,
            )
        except Exception:
            # Progress reporting must never break the wait loop.
            pass

    while True:
        try:
            st = get_job_status_via_ssh(host, job_id, historical=True)
        except ValueError:
            # Deterministic rejection (bad host/job id): retrying cannot help.
            raise
        except Exception as exc:
            last_error = exc
            if single or (
                deadline is not None and time.monotonic() >= deadline
            ):
                if last_error is not None:
                    sys.stderr.write(
                        f"poll_host({host}, {job_id}): giving up: {last_error}\n"
                    )
                _report("error", error=str(last_error))
                return "unknown", None
            _report("poll-error", error=str(exc))
            time.sleep(interval)
            continue
        nodes = st.nodes
        state = (st.state or "").lower()
        if st.exit_code is not None:
            _report("done", state=state, elapsed=getattr(st, "elapsed", None),
                    exit_code=st.exit_code, queue=getattr(st, "queue", None), nodes=nodes)
            return "done", st.exit_code
        if state in {"completed", "f", "x"}:
            # Job finished but PBS reported no Exit_status (or qstat fell
            # back to the text parser). We know it is done; we don't know how.
            _report("done", state=state, elapsed=getattr(st, "elapsed", None),
                    queue=getattr(st, "queue", None), nodes=nodes)
            return "done", None
        if single or (deadline is not None and time.monotonic() >= deadline):
            _report("timeout" if not single else "poll", state=state,
                    elapsed=getattr(st, "elapsed", None),
                    queue=getattr(st, "queue", None), nodes=nodes)
            return "running", None
        _report(
            "poll",
            state=state,
            elapsed=getattr(st, "elapsed", None),
            queue=getattr(st, "queue", None),
            nodes=nodes,
        )
        time.sleep(interval)


def _remote_cat(host: str, path: str) -> str | None:
    proc = _ssh(host, f"cat {shlex_quote(path)} 2>/dev/null", timeout=120)
    return proc.stdout if proc.returncode == 0 and proc.stdout else None


def collect_host(res: HostResult, *, out_root: Path) -> HostResult:
    """Fetch bench outputs from a (finished) job into ``out_root/<host>/``."""
    dest = out_root / res.host
    dest.mkdir(parents=True, exist_ok=True)
    # Drop artifacts from any previous collect so stale files cannot be
    # mistaken for fresh results.
    for stale in dest.iterdir():
        if stale.is_file() or stale.is_symlink():
            stale.unlink()
        elif stale.is_dir():
            shutil.rmtree(stale)
    bench_dir = posixpath.join(res.workdir, "bench")
    res.bench_dir = bench_dir
    cp = subprocess.run(
        [
            "scp",
            "-q",
            "-r",
            "-o",
            "BatchMode=yes",
            f"{res.host}:{bench_dir}/.",
            str(dest),
        ],
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    if cp.returncode != 0:
        res.error = (
            res.error + "; " if res.error else ""
        ) + f"scp bench: {(cp.stderr or cp.stdout).strip()[:300]}"
    csv_path = dest / "timings.csv"
    res.timings_csv = (
        csv_path.read_text(encoding="utf-8", errors="replace")
        if csv_path.is_file()
        else None
    )
    rep = dest / "report.md"
    res.report_md = (
        rep.read_text(encoding="utf-8", errors="replace")
        if rep.is_file()
        else None
    )
    log = _remote_cat(res.host, posixpath.join(res.workdir, "logs", "job.log"))
    if log:
        res.log_tail = log.splitlines()[-60:]
    urls: list[str] = []
    for logfile in sorted(dest.glob("*.log")):
        try:
            urls.extend(
                parse_wandb_urls(
                    logfile.read_text(encoding="utf-8", errors="replace")
                )
            )
        except OSError:
            continue
    if log:
        urls.extend(parse_wandb_urls(log))
    # The remote grep only runs when the downloaded logs produced nothing:
    # it costs an SSH round-trip and the logs are usually authoritative.
    if not urls:
        urls = fetch_wandb_urls(res.host, bench_dir)
    if urls:
        merged: dict[str, None] = dict.fromkeys(res.wandb_urls)
        for url in urls:
            merged.setdefault(url, None)
        res.wandb_urls = list(merged)
    if (
        res.status in {"submitted", "running", "done"}
        and res.timings_csv is None
    ):
        # The job ended without producing the benchmark output we asked for
        # (e.g. setup.sh aborted before `ezpz benchmark` ran). Report it as a
        # failure with the log tail rather than a silent "done".
        res.status = "failed"
        tail = (
            " | ".join(res.log_tail[-5:])
            if res.log_tail
            else "no job.log output"
        )
        res.error = (
            (res.error + "; " if res.error else "")
            + f"no bench/timings.csv produced (exit={res.exit_code}); log tail: {tail}"
        )
    elif res.status in {"submitted", "running"}:
        res.status = "done"
    return res


def run_fleet(
    hosts: list[str],
    *,
    run_id: str | None = None,
    run_examples: str | None = None,
    out_root: Path | None = None,
    overrides: dict[str, dict] | None = None,
    wait: bool = True,
    poll_interval: float = 30.0,
    timeout: float = 5400,
    dry_run: bool = False,
    model: str | None = None,
    on_submit: Callable[[FleetResult], None] | None = None,
    on_poll=None,
    on_log=None,
    on_wandb=None,
    show_logs: bool = True,
    qsub_retries: int = 20,
    qsub_retry_interval: float = 30.0,
) -> FleetResult:
    """Build one wheel and run the benchmark on *hosts*.

    When ``on_poll``/``on_log``/``on_wandb`` are supplied by the caller, only
    those callbacks are invoked; the built-in live view is skipped unless
    ``on_poll`` is omitted. ``on_log``/``on_wandb`` additionally require the
    corresponding callback (or the built-in tracker) to be present — pass a
    tracker via ``on_poll`` to get live logs and wandb URLs.
    """
    run_id = run_id or _now_stamp()
    validate_run_id(run_id)
    out_root = (
        Path(out_root) if out_root else Path.cwd() / ".bench-fleet" / run_id
    )
    out_root.mkdir(parents=True, exist_ok=True)
    if dry_run:
        # Dry-run prints the job scripts; no wheel is built or needed.
        wheel = (
            out_root / "dist" / f"ezpz_ai-{_dist_version()}-py3-none-any.whl"
        )
    else:
        wheel = build_wheel(out_root / "dist")
    fleet = FleetResult(run_id=run_id)
    for host in hosts:
        profile = get_profile(host, **(overrides or {}).get(host, {}))
        workdir = posixpath.join(profile.workdir_root, f"bench-{run_id}")
        for label, value in (
            ("workdir", workdir),
            ("filesystems", profile.filesystems),
            ("account", profile.account),
            ("queue", profile.queue),
            ("walltime", profile.walltime),
        ):
            if any(c in value for c in "\n\r"):
                raise ValueError(f"{label} contains a newline: {value!r}")
        res = submit_host(
            profile,
            wheel=wheel,
            workdir=workdir,
            run_id=run_id,
            run_examples=run_examples,
            dry_run=dry_run,
            model=model,
            qsub_retries=qsub_retries,
            qsub_retry_interval=qsub_retry_interval,
        )
        fleet.results.append(res)
        if on_submit is not None:
            # Persist every submitted job id immediately so an interrupted
            # run (or a later host failure) is recoverable via `collect`.
            on_submit(fleet)
        _progress(
            host,
            f"{res.status} job={res.job_id or '-'}",
            style="green" if res.status == "submitted" else "red"
            if res.status in {"failed", "unreachable"}
            else "cyan",
        )
    if dry_run or not wait:
        return fleet
    pending = [
        r for r in fleet.results if r.status == "submitted" and r.job_id
    ]
    if not pending:
        return fleet

    def _with_node_writeback(res, cb):
        # poll_host reports the scheduler's node count via on_poll; persist
        # it on the HostResult so finish()/summary tables don't revert to
        # the requested count.
        def _wrapper(**kwargs):
            nodes = kwargs.get("nodes")
            if nodes is not None:
                res.nodes = nodes
            if cb is not None:
                return cb(**kwargs)
            return None

        return _wrapper

    tracker = None
    if on_poll is None:
        try:
            from ezpz import bench_fleet_render as render

            tracker = render.wait_tracker(pending, poll_interval=poll_interval)
            tracker.start()
            on_poll = tracker.handle
        except Exception:
            on_poll = None
            tracker = None
    elif callable(on_poll) and getattr(on_poll, "start", None):
        tracker = on_poll
        tracker.start()
        on_poll = tracker.handle
    if not show_logs:
        # --no-logs is the slow-link escape hatch: no per-poll remote reads at
        # all (neither log tails nor the whole-tree wandb grep). URLs are
        # still collected from the downloaded logs by `collect` afterwards.
        on_log = None
        on_wandb = None
    elif on_log is None and tracker is not None and hasattr(tracker, "handle_log"):
        on_log = tracker.handle_log
    if on_wandb is None and tracker is not None and hasattr(tracker, "handle_wandb"):
        on_wandb = tracker.handle_wandb

    single_pass = timeout == 0
    deadline = None if timeout < 0 else time.monotonic() + timeout

    # Surface log-fetch failures instead of swallowing them: without this a
    # host whose `tail` keeps failing renders no log panel and no reason why.
    # One line per (host, reason) per wait, cleared once a fetch succeeds.
    _log_fail_state: dict[str, str] = {}

    def _on_log_fail(host: str):
        def _cb(reason: str) -> None:
            reason = reason.strip()
            if _log_fail_state.get(host) == reason:
                return
            _log_fail_state[host] = reason
            if tracker is not None and hasattr(tracker, "handle_error"):
                try:
                    tracker.handle_error(host=host, error=f"logs: {reason}")
                    return
                except Exception:
                    pass
            _progress(host, f"logs: {reason}", style="yellow")
        return _cb

    def _on_log_ok(host: str) -> None:
        _log_fail_state.pop(host, None)
        if tracker is not None and hasattr(tracker, "handle_error"):
            try:
                tracker.handle_error(host=host, error=None)
            except Exception:
                pass

    def _settle(res: HostResult, state: str, code: int | None) -> None:
        res.exit_code = code
        res.status = {
            "done": "done",
            "running": "running",
            "unknown": "running",
        }[state]
        if tracker is None:
            if state == "done":
                _progress(
                    res.host,
                    f"finished state={state} exit={code}",
                    style="green" if code == 0 else "yellow",
                )
            else:
                _progress(
                    res.host,
                    f"still {state}; collect later with `ezpz bench-fleet collect`",
                    style="yellow",
                )
        if state == "done":
            collect_host(res, out_root=out_root)
            collect_metrics_jsonl(res, out_root=out_root)

    try:
        while pending:
            remaining = []
            for res in pending:
                # One non-blocking probe per host per round; a transport
                # error is reported as "unknown" and simply retried next
                # round, matching poll_host's single-check semantics.
                host_on_poll = _with_node_writeback(res, on_poll)
                state, code = poll_host(
                    res.host, res.job_id, timeout=0, on_poll=host_on_poll
                )
                bench_dir = posixpath.join(res.workdir, "bench")
                # Scrape wandb run URLs from the per-example logs. The URL is
                # printed once near the start of each example, so it scrolls
                # out of the tail window; grep the whole file instead. Skipped
                # entirely when nothing consumes the URLs (e.g. --no-logs), to
                # avoid a full-tree grep over SSH on every poll.
                if on_wandb is not None:
                    found = fetch_wandb_urls(res.host, bench_dir)
                    new_urls = [u for u in found if u not in res.wandb_urls]
                    if new_urls:
                        res.wandb_urls.extend(new_urls)
                        try:
                            on_wandb(host=res.host, urls=list(res.wandb_urls))
                        except Exception:
                            pass
                if on_log is not None:
                    # Show what the job is doing right now; the per-example
                    # logs live under <workdir>/bench/*.log.
                    on_err = _on_log_fail(res.host)
                    tail_dir = bench_dir
                    tail = fetch_remote_tail(
                        res.host, bench_dir, lines=6, on_error=on_err
                    )
                    if tail is None:
                        tail_dir = posixpath.join(res.workdir, "logs")
                        tail = fetch_remote_tail(
                            res.host, tail_dir, lines=6, on_error=on_err
                        )
                    if tail is not None:
                        _on_log_ok(res.host)
                        log_path = (
                            posixpath.join(tail_dir, tail[0]) if tail[0] else None
                        )
                        try:
                            on_log(host=res.host, name=tail[0], text=tail[1], path=log_path)
                        except Exception:
                            pass
                timed_out = not single_pass and (
                    deadline is not None and time.monotonic() >= deadline
                )
                if state == "done":
                    _settle(res, "done", code)
                elif single_pass or timed_out:
                    _settle(res, "running", None)
                else:
                    remaining.append(res)
            pending = remaining
            if pending:
                sleep_for = poll_interval
                if deadline is not None:
                    sleep_for = min(sleep_for, max(0.0, deadline - time.monotonic()))
                if sleep_for > 0:
                    time.sleep(sleep_for)
    finally:
        if tracker is not None:
            tracker.finish(fleet)
    return fleet


def collect_fleet(
    hosts: list[str],
    *,
    run_id: str,
    workdir_root: dict[str, str] | str,
    out_root: Path,
    job_ids: dict[str, str] | None = None,
    poll_timeout: float = 0.0,
) -> FleetResult:
    """Re-check / fetch a previously submitted run.

    ``workdir_root`` may be either the per-host remote parent directory
    (``$PARENT/bench-<run_id>`` is appended) or the full per-host run
    directory recorded in ``state.json`` (used verbatim when it already ends
    with ``bench-<run_id>``).
    """
    fleet = FleetResult(run_id=run_id)
    for host in hosts:
        root = (
            workdir_root.get(host)
            if isinstance(workdir_root, dict)
            else workdir_root
        )
        if not root:
            root = get_profile(host).workdir_root
        suffix = f"bench-{run_id}"
        workdir = (
            root
            if root.rstrip("/").endswith(suffix)
            else posixpath.join(root, suffix)
        )
        res = HostResult(
            host=host, workdir=workdir, job_id=(job_ids or {}).get(host)
        )
        done = False
        if res.job_id:
            state, code = poll_host(host, res.job_id, timeout=poll_timeout)
            res.exit_code = code
            res.status = {
                "done": "done",
                "running": "running",
                "unknown": "unknown",
            }[state]
            done = state == "done"
        else:
            # No job id recorded: try to fetch whatever artifacts exist.
            done = True
        if done:
            collect_host(res, out_root=out_root)
            collect_metrics_jsonl(res, out_root=out_root)
        else:
            res.error = "job not finished; re-run with --timeout > 0 to wait"
        fleet.results.append(res)
    return fleet


def overall_verdict(fleet: "FleetResult") -> str:
    """Return PASS / FAIL / PENDING / DRY RUN for a fleet.

    Submit-only or still-running fleets have no verdict yet; reporting FAIL
    for merely queued jobs would be misleading.
    """
    statuses = [r.status for r in fleet.results]
    if any(s in {"failed", "unreachable"} for s in statuses):
        return "FAIL"
    if any(s not in {"done", "skipped"} for s in statuses):
        return "PENDING"
    if fleet.ok:
        return "PASS"
    if all(s == "skipped" for s in statuses):
        return "DRY RUN"
    return "FAIL"


def format_report(fleet: FleetResult) -> str:
    lines = [f"# ezpz bench-fleet {fleet.run_id}", ""]
    header = f"{'host':10} {'status':10} {'exit':>5}  bench dir"
    lines.append(header)
    lines.append("-" * len(header))
    for r in fleet.results:
        code = "" if r.exit_code is None else str(r.exit_code)
        lines.append(
            f"{r.host:10} {r.status:10} {code:>5}  {r.bench_dir or '-'}"
        )
    lines.append("")
    for r in fleet.results:
        if r.timings_csv:
            lines.append(f"## {r.host} — timings.csv")
            lines.append("```")
            lines.append(r.timings_csv.rstrip())
            lines.append("```")
            lines.append("")
        if r.wandb_urls:
            lines.append(f"## {r.host} — wandb")
            for url in r.wandb_urls:
                lines.append(f"- {url}")
            lines.append("")
        if r.error:
            lines.append(f"## {r.host} — error")
            lines.append(f"    {r.error}")
            lines.append("")
    lines.append("OVERALL: " + overall_verdict(fleet))
    return "\n".join(lines) + "\n"


METRICS_DIR = "metrics"


def collect_metrics_jsonl(res: HostResult, *, out_root: Path) -> Path:
    """Fetch metrics JSONL files discovered in *res*'s per-example logs.

    Walks ``<out_root>/<host>/<example>.log``, locates the remote
    ``Metrics JSONL:`` path emitted by each example, and copies those JSONL
    files into ``<out_root>/<host>/metrics/<example>/<basename>``. This is
    the input for the cross-host performance table; it is independent of
    ``timings.csv`` and may be absent (e.g. example produced no metrics).
    """
    host_dir = out_root / res.host
    metrics_root = host_dir / METRICS_DIR
    if metrics_root.exists():
        shutil.rmtree(metrics_root)
    if not host_dir.is_dir():
        return metrics_root
    ansi = re.compile(r"\x1b\[[0-9;]*m")
    pattern = re.compile(r"Metrics JSONL:\s*(\S+)")
    for log in sorted(host_dir.glob("*.log")):
        text = ansi.sub("", log.read_text(encoding="utf-8", errors="replace"))
        matches = pattern.findall(text)
        if not matches:
            continue
        example = log.stem
        dest_dir = metrics_root / example
        dest_dir.mkdir(parents=True, exist_ok=True)
        for remote_path in dict.fromkeys(matches):
            dest = dest_dir / posixpath.basename(remote_path)
            if dest.exists():
                continue
            cp = subprocess.run(
                [
                    "scp",
                    "-q",
                    "-o",
                    "BatchMode=yes",
                    "-o",
                    "ConnectTimeout=30",
                    f"{res.host}:{remote_path}",
                    str(dest),
                ],
                capture_output=True,
                text=True,
                timeout=300,
                check=False,
            )
            if cp.returncode != 0 and not dest.exists():
                continue
    return metrics_root


def _perf_value(values: list[float]) -> str:
    if not values:
        return "—"
    return f"{sum(values) / len(values):.4g}"


def _metric_value(value: float | None) -> str:
    return "—" if value is None else f"{value:.4g}"


def _percent_value(value: float | None) -> str:
    return "—" if value is None else f"{value:.2f}"


@dataclass(frozen=True)
class MetricsRow:
    """One host/example row of the cross-host performance table."""

    host: str
    example: str
    wall_seconds: float | None
    dt: float | None
    tflops: float | None
    mfu: float | None
    tokens_per_sec: float | None


def metrics_rows(
    out_root: Path, *, hosts: list[str] | None = None
) -> list[MetricsRow]:
    """Collect the cross-host performance rows from collected metrics JSONL.

    TFLOPS/MFU are the per-GPU values each example records; MFU is already
    a percentage. dt/TFLOPS/MFU/throughput use the median of post-warmup
    records so one-time setup and periodic spikes do not distort them.
    Missing values are ``None``; renderers format them.
    """
    from ezpz.examples.report import (
        PERF_DT_KEYS,
        _extract_first_metric,
        _extract_metric,
        _metric_key_candidates,
        _parse_jsonl,
        _summarize_metric,
    )

    hosts = hosts or sorted(
        p.name
        for p in out_root.iterdir()
        if p.is_dir() and (p / METRICS_DIR).is_dir()
    )
    rows: list[MetricsRow] = []
    for host in hosts:
        metrics_root = out_root / host / METRICS_DIR
        if not metrics_root.is_dir():
            continue
        for example_dir in sorted(p for p in metrics_root.iterdir() if p.is_dir()):
            entries: list[dict] = []
            for jsonl in sorted(example_dir.glob("*.jsonl")):
                entries.extend(_parse_jsonl(jsonl))
            if not entries:
                continue
            dt_key = PERF_DT_KEYS.get(example_dir.name)
            if dt_key is not None:
                dts = _extract_metric(entries, dt_key)
            else:
                dts = _extract_first_metric(
                    entries,
                    _metric_key_candidates(example_dir.name, "dt"),
                )
            tflops = _extract_metric(entries, "tflops") or _extract_metric(
                entries, "train/tflops"
            )
            mfu = _extract_metric(entries, "mfu") or _extract_metric(
                entries, "train/mfu"
            )
            tps = _extract_first_metric(
                entries,
                _metric_key_candidates(example_dir.name, "throughput"),
            )
            wall = _wall_seconds(out_root, host, example_dir.name)
            # compute_mfu() already returns percent (0-100); do not rescale.
            rows.append(
                MetricsRow(
                    host=host,
                    example=example_dir.name,
                    wall_seconds=wall[0] if wall else None,
                    dt=_summarize_metric(dts),
                    tflops=_summarize_metric(tflops),
                    mfu=_summarize_metric(mfu),
                    tokens_per_sec=_summarize_metric(tps),
                )
            )
    return rows


def metrics_report(out_root: Path, *, hosts: list[str] | None = None) -> str:
    """Build a cross-host performance table from collected metrics JSONL.

    Columns: host, example, wall time, steady-state per-step time,
    TFLOPS, MFU (%), and throughput (tok/s, when the example records it).
    Timings/metric semantics match :func:`metrics_rows`.
    """
    lines = [
        "| Host | Example | Wall (s) | dt (s, steady) | TFLOPS | MFU (%) | tok/s |",
        "|------|---------|---------:|---------------:|-------:|--------:|------:|",
    ]
    for row in metrics_rows(out_root, hosts=hosts):
        wall = [] if row.wall_seconds is None else [row.wall_seconds]
        lines.append(
            f"| {row.host} | {row.example} | "
            f"{_perf_value(wall)} | "
            f"{_metric_value(row.dt)} | "
            f"{_metric_value(row.tflops)} | "
            f"{_percent_value(row.mfu)} | "
            f"{_metric_value(row.tokens_per_sec)} |"
        )
    return "\n".join(lines) + "\n"


def _wall_seconds(out_root: Path, host: str, example: str) -> list[float]:
    csv_path = out_root / host / "timings.csv"
    if not csv_path.is_file():
        return []
    import csv as _csv

    with csv_path.open(newline="", encoding="utf-8") as f:
        for row in _csv.DictReader(f):
            if row.get("name") == example:
                try:
                    return [float(row.get("wall_seconds", 0) or 0)]
                except ValueError:
                    return []
    return []


def host_table() -> str:
    from ezpz.bench_profiles import list_profiles

    rows = [
        [
            "host",
            "account",
            "queue",
            "nodes",
            "walltime",
            "filesystems",
            "notes",
        ]
    ]
    for p in list_profiles():
        rows.append(
            [
                p.host,
                p.account,
                p.queue,
                str(p.nodes),
                p.walltime,
                p.filesystems,
                p.notes,
            ]
        )
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    return "\n".join(
        "  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row))
        for row in rows
    )
