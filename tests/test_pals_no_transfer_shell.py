"""`ezpz_pals_no_transfer` (utils.sh) must agree with `ezpz.pbs._pals_no_transfer`.

PALS copies the executable to each node by default; for `python3` the copy
has no pyvenv.cfg beside it, so ranks ran the base interpreter instead of
the job's venv (Polaris job 7905981). Both launch-command builders add
`--no-transfer` for PALS, with the same `EZPZ_MPI_TRANSFER` override.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

import ezpz.pbs as pbs

ROOT = Path(__file__).resolve().parents[1]
UTILS = ROOT / "src" / "ezpz" / "bin" / "utils.sh"
# utils.sh needs bash >= 4 (`[[ -v`); macOS /bin/bash is 3.2.
# Pick a bash that can actually parse the file: prefer whatever's on PATH,
# fall back to Homebrew's location, skip rather than fail on old bash.
def _find_bash() -> str | None:
    for cand in (shutil.which("bash"), "/opt/homebrew/bin/bash", "/bin/bash"):
        if not cand:
            continue
        try:
            proc = subprocess.run(
                [cand, "-c", "[[ ${BASH_VERSINFO[0]} -ge 4 ]]"],
                capture_output=True,
            )
        except OSError:
            continue
        if proc.returncode == 0:
            return cand
    return None


BASH = _find_bash()
requires_bash4 = pytest.mark.skipif(
    BASH is None, reason="no bash >= 4 available (utils.sh requires it)"
)


def _fake_mpiexec(tmp_path: Path, layout: str | None) -> str:
    """Return a PATH whose `mpiexec` symlinks to ``tmp_path/layout``."""
    shim = tmp_path / "shim"
    shim.mkdir()
    if layout is not None:
        real = tmp_path / layout
        real.parent.mkdir(parents=True)
        real.write_text("#!/bin/sh\n")
        real.chmod(0o755)
        (shim / "mpiexec").symlink_to(real)
    return f"{shim}:/usr/bin:/bin"


def _shell_says_no_transfer(path: str, env_value: str | None) -> bool:
    env = {
        "PATH": path,
        "HOME": os.environ.get("HOME", "/tmp"),
        "SHELL": "/bin/bash",
        "EZPZ_UTILS_FILE": str(UTILS),
    }
    if env_value is not None:
        env["EZPZ_MPI_TRANSFER"] = env_value
    run = subprocess.run(
        [BASH, "-c", 'source "$EZPZ_UTILS_FILE" >/dev/null 2>&1; ezpz_pals_no_transfer'],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert run.returncode in (0, 1), run.stdout + run.stderr
    return run.returncode == 0


@pytest.mark.parametrize(
    "layout",
    [
        "opt/cray/pals/1.8/bin/mpiexec",  # Aurora / Polaris / Sirius
        "opt/cray/pals/bin/mpiexec",  # Sunspot
        "usr/lib/mpich/bin/mpiexec",  # Hydra
        None,  # no mpiexec at all
    ],
)
@pytest.mark.parametrize("env_value", [None, "1", "TRUE", "0", "no", "bogus"])
@requires_bash4
def test_shell_matches_python(tmp_path, monkeypatch, layout, env_value):
    path = _fake_mpiexec(tmp_path, layout)
    monkeypatch.setenv("PATH", path)
    if env_value is None:
        monkeypatch.delenv("EZPZ_MPI_TRANSFER", raising=False)
    else:
        monkeypatch.setenv("EZPZ_MPI_TRANSFER", env_value)
    expected = pbs._pals_no_transfer()
    assert _shell_says_no_transfer(path, env_value) is expected


@requires_bash4
def test_pals_default_is_no_transfer(tmp_path):
    """The case that broke: PALS on PATH, no override."""
    path = _fake_mpiexec(tmp_path, "opt/cray/pals/1.8/bin/mpiexec")
    assert _shell_says_no_transfer(path, None) is True
