"""IRI must carry the job script intact.

The ALCF IRI API pastes ``arguments`` into a GraphQL query and collapses
newlines to ``; ``. Sent raw, a generated job script either fails with
``GRAPHQL_PARSE_FAILED`` (any quote in it) or -- worse -- becomes one long
``#!/bin/bash --login; #PBS ...`` comment line that runs nothing and exits
0 (Polaris job 7904590: 1s walltime, empty stdout, Exit_status=0).
"""

from __future__ import annotations

import io
import json
import os
import re
import subprocess

import pytest

import ezpz.remote as remote

SCRIPT = """#!/bin/bash --login
#PBS -l select=1
set -eo pipefail
echo "double $((1 + 1))"
echo 'single'
X=$(printf '%s' "a b"); echo "subst=$X backslash=\\\\ dollar=\\$HOME"
exit 7
"""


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
    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    return seen


def _submit(command: str) -> None:
    res = remote.submit_via_iri(
        "polaris", command=command, nodes=1, duration_seconds=60,
        queue="debug", account="A", workdir="/w", filesystems="home",
    )
    assert res.job_id == "123.polaris"


def test_arguments_are_graphql_and_newline_safe(captured):
    _submit(SCRIPT)
    args = captured["payload"]["arguments"]
    assert args[0] == "-lc"
    wire = args[1]
    assert "\n" not in wire
    assert not set(wire) & set("\"'`\\"), wire
    assert re.fullmatch(r"[A-Za-z0-9+/=$?|&;>._ -]+", wire), wire


def test_wire_command_runs_the_original_script(captured, tmp_path):
    _submit(SCRIPT)
    wire = captured["payload"]["arguments"][1]
    env = {**os.environ, "HOME": str(tmp_path), "PBS_JOBID": "42.pbs"}
    proc = subprocess.run(
        ["bash", "-c", wire], env=env, capture_output=True, text=True,
        timeout=30,
    )
    assert proc.returncode == 7, proc.stderr  # exit status survives
    assert proc.stdout.splitlines() == [
        "double 2",
        "single",
        "subst=a b backslash=\\ dollar=$HOME",
    ]
    # The decoded copy is removed afterwards.
    assert list(tmp_path.glob(".ezpz-iri-*")) == []
