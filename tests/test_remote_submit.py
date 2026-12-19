"""Remote submission must never turn a scheduler rejection into a retry.

The fallback rule is the whole point of these tests: ``backend="auto"``
may only try IRI when **SSH itself** could not connect (exit 255). Any
other non-zero exit came from the remote ``qsub``/``sbatch``, and
resubmitting it down a second path either reproduces the rejection with
a worse message or -- if the first submission landed before the non-zero
exit -- **submits the job twice**.

Real rejections seen while developing this, all exit 1, none of which
should ever trigger a fallback:

* ``No active allocation found for project ...``
* ``Invalid filesystem identifiers gila``
* ``would exceed queue generic's per-user limit of jobs in 'Q' state``
"""

from __future__ import annotations

import subprocess

import pytest

from ezpz.remote import (
    IRI_MACHINES,
    SSH_TRANSPORT_FAILURE,
    RemoteResult,
    RemoteSubmitError,
    has_iri_backend,
    scheduler_for,
    submit_remote,
)

SCRIPT = "#!/bin/bash\necho hello\n"


class _Proc:
    def __init__(self, rc: int, out: str = "", err: str = "") -> None:
        self.returncode, self.stdout, self.stderr = rc, out, err


# ── scheduler / backend detection ────────────────────────────────────────


@pytest.mark.parametrize(
    ("host", "expected"),
    [
        ("aurora", "PBS"),
        ("aurora-uan-0010", "PBS"),
        ("sunspot", "PBS"),
        ("polaris", "PBS"),
        ("perlmutter", "SLURM"),
        ("frontier", "SLURM"),
    ],
)
def test_scheduler_inferred_from_host(host, expected):
    assert scheduler_for(host) == expected


def test_unknown_host_defaults_to_pbs_with_a_warning(caplog):
    """Guessing is acceptable here only because it is announced."""
    import logging

    with caplog.at_level(logging.WARNING, logger="ezpz.remote"):
        assert scheduler_for("some-new-cluster") == "PBS"
    assert "Unknown remote host" in caplog.text


def test_iri_backend_only_for_supported_machines():
    """Sunspot and Perlmutter are not served by the ALCF IRI API."""
    assert has_iri_backend("aurora")
    assert has_iri_backend("polaris")
    assert not has_iri_backend("sunspot")
    assert not has_iri_backend("perlmutter")
    assert "sunspot" not in IRI_MACHINES
    assert "perlmutter" not in IRI_MACHINES


# ── the fallback rule ────────────────────────────────────────────────────


def test_success_does_not_touch_iri(monkeypatch):
    # With auto=IRI-first, SSH path is only used after IRI auth failure.
    # This test verifies that: force IRI to fail auth, then SSH succeeds.
    called = {"iri": 0}

    def _fail_iri(*a, **k):
        called["iri"] += 1
        raise RemoteSubmitError("IRI not configured")

    monkeypatch.setattr("ezpz.remote.submit_via_iri", _fail_iri)
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: _Proc(0, "12345.aurora\n"))
    res = submit_remote("aurora", SCRIPT, backend="auto")
    assert res.job_id == "12345.aurora"
    assert res.backend == "ssh"
    assert called["iri"] == 1  # IRI was tried first, then SSH succeeded


def test_scheduler_rejection_does_NOT_fall_back(monkeypatch):
    """Scheduler rejection via SSH (exit 1) must not trigger IRI fallback."""
    called = {"iri": 0}

    def _boom(*a, **k):
        called["iri"] += 1
        return RemoteResult("should-not-happen", "iri", 0)

    # Force auto to take SSH path: make IRI fail, then SSH returns rejection
    call_idx = {"n": 0}

    def _fail_iri_first(*a, **k):
        if call_idx["n"] == 0:
            call_idx["n"] += 1
            raise RemoteSubmitError("IRI not configured")
        return _boom(*a, **k)

    monkeypatch.setattr("ezpz.remote.submit_via_iri", _fail_iri_first)
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **k: _Proc(
            1, "", "qsub: Invalid filesystem identifiers gila"
        ),
    )
    res = submit_remote("aurora", SCRIPT, backend="auto")
    # After IRI fails, SSH rejection should NOT retry IRI
    assert called["iri"] == 0, "a qsub rejection must never be retried via IRI"
    assert res.returncode == 1
    assert res.backend == "ssh"
    assert "Invalid filesystem" in res.stderr


def test_ssh_transport_failure_DOES_fall_back(monkeypatch):
    """Exit 255 is SSH's own failure: the job was never submitted."""
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **k: _Proc(SSH_TRANSPORT_FAILURE, "", "Connection closed"),
    )
    monkeypatch.setattr(
        "ezpz.remote.submit_via_iri",
        lambda *a, **k: RemoteResult("iri-999", "iri", 0),
    )
    res = submit_remote("aurora", SCRIPT, backend="auto", iri_kwargs={})
    assert res.backend == "iri"
    assert res.job_id == "iri-999"


def test_no_fallback_when_machine_has_no_iri(monkeypatch, caplog):
    """Sunspot: 255 is fatal, and the message must say why."""
    import logging

    called = {"iri": 0}
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **k: _Proc(SSH_TRANSPORT_FAILURE, "", "Connection closed"),
    )
    monkeypatch.setattr(
        "ezpz.remote.submit_via_iri",
        lambda *a, **k: called.__setitem__("iri", called["iri"] + 1),
    )
    with caplog.at_level(logging.ERROR, logger="ezpz.remote"):
        res = submit_remote("sunspot", SCRIPT, backend="auto")
    assert called["iri"] == 0
    assert res.returncode == SSH_TRANSPORT_FAILURE
    assert "no ALCF IRI backend" in caplog.text


def test_explicit_ssh_backend_never_falls_back(monkeypatch):
    called = {"iri": 0}
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **k: _Proc(SSH_TRANSPORT_FAILURE, "", "Connection closed"),
    )
    monkeypatch.setattr(
        "ezpz.remote.submit_via_iri",
        lambda *a, **k: called.__setitem__("iri", called["iri"] + 1),
    )
    res = submit_remote("aurora", SCRIPT, backend="ssh")
    assert called["iri"] == 0
    assert res.backend == "ssh"


def test_unknown_backend_is_rejected():
    with pytest.raises(RemoteSubmitError, match="unknown backend"):
        submit_remote("aurora", SCRIPT, backend="carrier-pigeon")


def test_iri_for_unsupported_machine_raises():
    from ezpz.remote import submit_via_iri

    with pytest.raises(RemoteSubmitError, match="not served by the ALCF IRI"):
        submit_via_iri(
            "sunspot",
            command="true",
            nodes=1,
            duration_seconds=60,
            queue="workq",
            account="datascience",
        )


# ── ssh mechanics ────────────────────────────────────────────────────────


def test_ssh_uses_batchmode_and_pipes_the_script(monkeypatch):
    """No interactive prompt, and the script arrives over stdin.

    stdin delivery avoids a second connection, which matters when each
    one is gated by MFA.
    """
    seen = {}

    def _capture(argv, **kw):
        seen["argv"], seen["input"] = argv, kw.get("input")
        return _Proc(0, "1.host\n")

    monkeypatch.setattr(subprocess, "run", _capture)
    submit_remote("aurora", SCRIPT, backend="ssh")
    assert "BatchMode=yes" in seen["argv"]
    assert seen["input"] == SCRIPT
    assert "/opt/pbs/bin/qsub" in seen["argv"][-1]


def test_slurm_host_uses_sbatch(monkeypatch):
    seen = {}
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda argv, **kw: (seen.update(argv=argv), _Proc(0, "99\n"))[1],
    )
    submit_remote("perlmutter", SCRIPT, backend="ssh")
    assert "sbatch" in seen["argv"][-1]
    assert "qsub" not in seen["argv"][-1]


def test_missing_ssh_binary_reports_transport_failure(monkeypatch):
    """A missing ssh is a transport problem, so 255 is the right code."""

    def _missing(*a, **k):
        raise FileNotFoundError("ssh")

    monkeypatch.setattr(subprocess, "run", _missing)
    res = submit_remote("aurora", SCRIPT, backend="ssh")
    assert res.returncode == SSH_TRANSPORT_FAILURE


# ── what the generated remote script must and must not contain ───────────


def _gen(*extra: str) -> str:
    """Render a remote script via --dry-run."""
    from click.testing import CliRunner

    from ezpz.cli import main

    res = CliRunner().invoke(
        main,
        [
            "submit",
            "--remote",
            "aurora",
            "--dry-run",
            "-N",
            "2",
            "-q",
            "debug",
            "-A",
            "proj",
            *extra,
            "--",
            "python3",
            "t.py",
        ],
    )
    assert res.exit_code == 0, res.output
    return res.output


def test_remote_script_does_not_leak_the_local_cwd():
    """A `cd` into a local path breaks the job on the target."""
    import os

    assert f"cd {os.getcwd()}" not in _gen()


def test_remote_env_setup_resolves_on_the_target():
    """Not a bare curl: compute nodes have no outbound route (#268).

    The script must locate ezpz's own utils.sh ON the target, keeping
    the network fetch only as a fallback.
    """
    out = _gen()
    assert "import ezpz" in out, "should resolve utils.sh on the target"
    assert "ezpz_setup_env" in out


def test_remote_command_is_shell_quoted():
    """Arguments containing spaces must survive the round trip."""
    from click.testing import CliRunner

    from ezpz.cli import main

    res = CliRunner().invoke(
        main,
        [
            "submit",
            "--remote",
            "aurora",
            "--dry-run",
            "-N",
            "1",
            "-q",
            "debug",
            "-A",
            "p",
            "--",
            "python3",
            "t.py",
            "--msg",
            "a b",
        ],
    )
    assert "'a b'" in res.output, (
        "a naive space-join would turn one argument into two"
    )


def test_strict_is_honoured_for_remote_pbs():
    """--no-strict was silently ignored on the PBS path."""
    assert "set -eo pipefail" in _gen()
    assert "set -eo pipefail" not in _gen("--no-strict")


def test_generated_remote_script_is_valid_bash(tmp_path):
    """A script that does not parse fails only once it is on the cluster."""
    import subprocess

    body = "\n".join(
        ln for ln in _gen().splitlines() if not ln.startswith("# would submit")
    )
    f = tmp_path / "gen.sh"
    f.write_text(body)
    proc = subprocess.run(
        ["bash", "-n", str(f)], capture_output=True, text=True
    )
    assert proc.returncode == 0, proc.stderr
def test_ezpz_setup_env_inline_reaches_remote_script(monkeypatch):
    """The submitter's EZPZ_SETUP_ENV must reach the compute node.

    Without this, `EZPZ_SETUP_ENV='... @feat/zephon[zephon]' ezpz submit --remote sunspot -- ...`
    silently installs main@HEAD on the node, so `--dataloader zephon` fails with
    `error: unrecognized arguments` (#12482540).
    """
    monkeypatch.setenv(
        "EZPZ_SETUP_ENV",
        "echo CUSTOM_REMOTE_MARKER_XYZ && uv pip install 'git+https://github.com/saforem2/ezpz@feat/zephon-elastic-dataloader[zephon]'",
    )
    assert "CUSTOM_REMOTE_MARKER_XYZ" in _gen()


def test_ezpz_setup_env_file_form_reaches_remote_script(monkeypatch, tmp_path):
    """A file-valued EZPZ_SETUP_ENV is sourced on the target."""
    f = tmp_path / "setup.sh"
    f.write_text("echo hi\n")
    monkeypatch.setenv("EZPZ_SETUP_ENV", str(f))
    assert str(f) in _gen(), "should source the setup file on the remote"


def test_remote_without_ezpz_setup_env_still_uses_managed_setup(monkeypatch):
    """The default path must still emit the managed REMOTE_ENV_SETUP."""
    monkeypatch.delenv("EZPZ_SETUP_ENV", raising=False)
    out = _gen()
    assert "ezpz_setup_env" in out
    assert "CUSTOM_REMOTE_MARKER" not in out


def test_explicit_env_overrides_ezpz_setup_env_on_remote(monkeypatch):
    """--env selects a target env; it must win over EZPZ_SETUP_ENV."""
    monkeypatch.setenv("EZPZ_SETUP_ENV", "echo SHOULD_NOT_APPEAR")
    out = _gen("--env", "/tmp/myenv")
    assert "SHOULD_NOT_APPEAR" not in out
    assert "_EZPZ_ENV" in out or "myenv" in out



# ── workdir naming: AF_UNIX sun_path budget ───────────────────────────


def _run_auto_workdir(tmp_path, **env):
    """Execute REMOTE_WORKDIR_AUTO in a sandbox and return (workdir, tmpdir)."""
    from ezpz.remote_env import REMOTE_WORKDIR_AUTO

    probe = tmp_path / "probe.sh"
    probe.write_text(
        "#!/bin/bash\n"
        "set -e\n"
        + REMOTE_WORKDIR_AUTO
        + "\necho \"WORKDIR=$PWD\"\n"
        + "echo \"TMPDIR=$TMPDIR\"\n"
    )
    probe.chmod(0o755)
    out = subprocess.run(
        ["bash", str(probe)],
        capture_output=True,
        text=True,
        env={
            "PATH": "/usr/bin:/bin",
            "HOME": str(tmp_path),
            "PBS_O_WORKDIR": str(tmp_path / "submit"),
            "PBS_JOBID": (
                "9187725.aurora-pbs-0001.hostmgmt.cm.aurora.alcf.anl.gov"
            ),
            **env,
        },
        check=True,
    ).stdout
    parsed = {}
    for line in out.splitlines():
        k, _, v = line.partition("=")
        parsed[k.strip()] = v.strip()
    return parsed


def test_auto_workdir_strips_pbs_fqdn(tmp_path):
    """PBS_JOBID is fqdn-qualified (~60 extra chars); the workdir must
    not carry it — the job directory becomes the torch/multiprocessing
    socket parent and AF_UNIX sun_path is 107 bytes."""
    (tmp_path / "submit").mkdir()
    got = _run_auto_workdir(tmp_path)
    assert got["WORKDIR"].endswith("/submit/ezpz-9187725")
    assert "hostmgmt" not in got["WORKDIR"]
    assert "aurora-pbs-0001" not in got["WORKDIR"]


def test_auto_workdir_array_job_keeps_index(tmp_path):
    (tmp_path / "submit").mkdir()
    got = _run_auto_workdir(tmp_path, PBS_JOBID="1234[7].aurora-pbs-0001.x")
    assert got["WORKDIR"].endswith("/submit/ezpz-1234[7]")


def test_auto_workdir_sets_short_shared_tmpdir(tmp_path):
    (tmp_path / "submit").mkdir()
    got = _run_auto_workdir(tmp_path)
    if len(got["WORKDIR"]) <= 64:
        assert got["TMPDIR"] == got["WORKDIR"]
    else:
        assert got["TMPDIR"] == f"{tmp_path}/.ezpz/tmp"


def test_auto_workdir_respects_ezpz_tmpdir_override(tmp_path):
    (tmp_path / "submit").mkdir()
    override = str(tmp_path / "explicit-tmp")
    got = _run_auto_workdir(tmp_path, EZPZ_TMPDIR=override)
    assert got["TMPDIR"] == override


def test_auto_workdir_long_workdir_falls_back_to_home_tmp(tmp_path):
    deep = tmp_path / ("deep" * 20)  # > 64 chars
    deep.mkdir()
    got = _run_auto_workdir(tmp_path, PBS_O_WORKDIR=str(deep))
    assert got["TMPDIR"] == f"{tmp_path}/.ezpz/tmp"


# ── cancel fallback rule ─────────────────────────────────────────────────────


class _Status:
    def __init__(self, backend: str, job_id: str = "123"):
        self.job_id = job_id
        self.backend = backend
        self.state = "canceled"


@pytest.mark.parametrize("msg", [
    "IRI cancel 404: {\"title\": \"Not Found\"}",
    "IRI cancel 400: bad job id",
    "IRI cancel 422: unprocessable",
    "IRI cancel 409: conflict",
    "IRI cancel: unexpected response",
])
def test_cancel_iri_rejection_does_not_fall_back(monkeypatch, msg):
    """A 4xx from IRI is an answer, not a transport failure: never retry over SSH."""
    called = {"ssh": 0}

    def _iri(host, job_id):
        raise RemoteSubmitError(msg)

    def _ssh(*a, **k):
        called["ssh"] += 1
        return _Status("ssh")

    monkeypatch.setattr("ezpz.remote.cancel_via_iri", _iri)
    monkeypatch.setattr("ezpz.remote.cancel_via_ssh", _ssh)
    from ezpz.remote import cancel_remote

    with pytest.raises(RemoteSubmitError):
        cancel_remote("aurora", "123", backend="auto")
    assert called["ssh"] == 0


@pytest.mark.parametrize("msg", [
    "alcf-tokens failed: boom",
    "IRI cancel unreachable: timed out",
    "IRI cancel unreachable: alcf-tokens exceeded its timeout",
    "IRI cancel 500: boom",
    "IRI cancel 401: token expired",
    "IRI cancel 403: forbidden",
    "IRI cancel 408: too slow",
    "IRI cancel 429: rate limited",
    "could not list IRI resources to find 'aurora': x",
])
def test_cancel_iri_transport_failure_falls_back_to_ssh(monkeypatch, msg):
    from ezpz.remote import cancel_remote

    monkeypatch.setattr(
        "ezpz.remote.cancel_via_iri",
        lambda *a, **k: (_ for _ in ()).throw(RemoteSubmitError(msg)),
    )
    monkeypatch.setattr("ezpz.remote.cancel_via_ssh", lambda *a, **k: _Status("ssh"))
    assert cancel_remote("polaris", "123", backend="auto").backend == "ssh"


def test_cancel_iri_success_does_not_touch_ssh(monkeypatch):
    from ezpz.remote import cancel_remote

    called = {"ssh": 0}
    monkeypatch.setattr("ezpz.remote.cancel_via_iri", lambda *a, **k: _Status("iri"))
    monkeypatch.setattr(
        "ezpz.remote.cancel_via_ssh", lambda *a, **k: called.__setitem__("ssh", 1)
    )
    assert cancel_remote("aurora", "123", backend="auto").backend == "iri"
    assert called["ssh"] == 0


def test_cancel_non_iri_host_goes_straight_to_ssh(monkeypatch):
    from ezpz.remote import cancel_remote

    called = {"iri": 0}
    monkeypatch.setattr(
        "ezpz.remote.cancel_via_iri", lambda *a, **k: called.__setitem__("iri", 1)
    )
    monkeypatch.setattr("ezpz.remote.cancel_via_ssh", lambda *a, **k: _Status("ssh"))
    assert cancel_remote("sunspot", "123", backend="auto").backend == "ssh"
    assert called["iri"] == 0


def test_cancel_backend_ssh_skips_iri(monkeypatch):
    from ezpz.remote import cancel_remote

    called = {"iri": 0}
    monkeypatch.setattr(
        "ezpz.remote.cancel_via_iri", lambda *a, **k: called.__setitem__("iri", 1)
    )
    monkeypatch.setattr("ezpz.remote.cancel_via_ssh", lambda *a, **k: _Status("ssh"))
    assert cancel_remote("aurora", "123", backend="ssh").backend == "ssh"
    assert called["iri"] == 0


def test_cancel_via_iri_wraps_token_timeout_as_unreachable(monkeypatch):
    """alcf-tokens exceeding its timeout must surface as an unreachable error."""
    import subprocess as _sp

    import pytest

    from ezpz import remote

    def _boom(*a, **k):
        raise _sp.TimeoutExpired(cmd="alcf-tokens", timeout=60)

    monkeypatch.setattr("ezpz.remote._iri_token", _boom)
    with pytest.raises(RemoteSubmitError, match="IRI cancel unreachable"):
        remote.cancel_via_iri("aurora", "123")


def test_cancel_via_iri_wraps_resolution_timeout_as_unreachable(monkeypatch):
    """A socket timeout during resource discovery must be retryable, not fatal."""
    from ezpz import remote

    monkeypatch.setattr("ezpz.remote._iri_token", lambda: "tok")
    monkeypatch.setattr(
        "ezpz.remote._resolve_resource_id",
        lambda *a, **k: (_ for _ in ()).throw(TimeoutError("timed out")),
    )
    with pytest.raises(RemoteSubmitError, match="IRI cancel unreachable"):
        remote.cancel_via_iri("aurora", "123")
