"""IRI submissions must leave readable output and keep the job name.

Without ``--workdir`` the IRI payload used ``/tmp/ezpz-iri.{out,err}``.
IRI submits from its API host, so PBS delivered the files to that host's
``/tmp`` (``Output_Path = facility-api-vmw-01.cels.anl.gov:/tmp/...``),
where no user can read them. Paths under a shared ``/home`` are copied
locally by PBS instead (Polaris job 7905234). ``"name"`` was hardcoded to
``"ezpz"``, dropping ``--job-name``.
"""

from __future__ import annotations

import io
import json
import re

import pytest
from click.testing import CliRunner

import ezpz.remote as remote
from ezpz.cli import main


@pytest.fixture
def captured(monkeypatch):
    seen: dict = {}

    class _Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def fake_urlopen(req, timeout=None):
        seen["payload"] = json.loads(req.data.decode())
        return _Resp(json.dumps({"id": "123.polaris"}).encode())

    monkeypatch.setattr(remote, "_iri_token", lambda: "tok")
    monkeypatch.setattr(remote, "_resolve_resource_id", lambda h, t: "rid")
    monkeypatch.setattr(remote, "resolve_remote_owner", lambda h: "alice")
    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    return seen


def _submit(**kw):
    args = dict(
        command="echo hi", nodes=1, duration_seconds=60, queue="debug",
        account="A", filesystems="home",
    )
    args.update(kw)
    return remote.submit_via_iri("polaris", **args)


def test_default_output_goes_to_the_users_home_not_tmp(captured):
    res = _submit()
    p = captured["payload"]
    out, err = p["stdout_path"], p["stderr_path"]
    assert re.fullmatch(r"/home/alice/ezpz-iri-\d{8}-\d{6}-[0-9a-f]{6}\.out", out), out
    assert err == out[: -len(".out")] + ".err"
    assert not out.startswith("/tmp")
    assert res.stdout_path == out


def test_default_paths_are_unique_per_submission(captured):
    _submit()
    first = captured["payload"]["stdout_path"]
    _submit()
    assert captured["payload"]["stdout_path"] != first


def test_explicit_workdir_is_kept(captured):
    _submit(workdir="/lus/flare/projects/x/run1")
    assert captured["payload"]["stdout_path"] == "/lus/flare/projects/x/run1/ezpz-iri.out"


def test_job_name_is_passed_through(captured):
    _submit(job_name="prt-smoke")
    assert captured["payload"]["name"] == "prt-smoke"
    _submit()
    assert captured["payload"]["name"] == "ezpz"


def test_cli_uses_the_scripts_job_name_and_prints_output_path(captured, monkeypatch):
    monkeypatch.setattr("ezpz.remote.has_iri_backend", lambda h: True)
    res = CliRunner().invoke(
        main,
        ["submit", "--remote", "polaris", "--backend", "iri", "-A", "A",
         "--job-name", "my-run", "--no-launch", "--", "true"],
    )
    assert res.exit_code == 0, res.output
    assert captured["payload"]["name"] == "my-run"
    assert "/home/alice/ezpz-iri-" in res.output
