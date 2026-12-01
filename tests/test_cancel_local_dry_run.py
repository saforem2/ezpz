"""`ezpz cancel JOB --dry-run` without --remote must not cancel anything.

cancel_cmd called _cancel_local (which runs qdel/scancel) before checking
--dry-run, so on a login node the dry run deleted the real job.
"""

from __future__ import annotations

import subprocess

from click.testing import CliRunner

from ezpz.cli import main


def test_local_dry_run_does_not_run_the_scheduler(monkeypatch):
    ran = []
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: ran.append(a) or None)
    res = CliRunner().invoke(main, ["cancel", "123456", "--scheduler", "PBS", "--dry-run"])
    assert res.exit_code == 0, res.output
    assert ran == [], f"scheduler was invoked: {ran}"
    assert "would cancel 123456" in res.output
    assert "qdel" in res.output


def test_local_dry_run_names_scancel_for_slurm(monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(AssertionError("ran")))
    res = CliRunner().invoke(main, ["cancel", "42", "--scheduler", "SLURM", "--dry-run"])
    assert res.exit_code == 0, res.output
    assert "scancel" in res.output
