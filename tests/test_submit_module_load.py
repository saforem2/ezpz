"""`ezpz submit --ml/--module-load`, `--env *.sh` routing, and `--env *.tar*`.

Generated scripts are executed locally (no scheduler) with a fake `module`
on PATH, in the style of tests/test_submit_explicit_env.py.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest
from click.testing import CliRunner

from ezpz.cli import main


def _invoke(*argv: str):
    return CliRunner().invoke(main, ["submit", *argv])


def _render(*options: str, command: tuple[str, ...] = ("true",), launch=False) -> str:
    result = _invoke(
        "--remote",
        "aurora",
        "--dry-run",
        *(() if launch else ("--no-launch",)),
        *options,
        "--",
        *command,
    )
    assert result.exit_code == 0, result.output
    return result.output[result.output.index("#!/bin/bash") :]


def _fake_module(tmp_path: Path) -> tuple[Path, Path]:
    """A `module` executable that records its argv, one call per line."""
    bindir = tmp_path / "fakebin"
    bindir.mkdir()
    log = tmp_path / "module.log"
    exe = bindir / "module"
    exe.write_text(f'#!/usr/bin/env bash\necho "$*" >> "{log}"\n')
    exe.chmod(0o755)
    return bindir, log


def _run(script: str, cwd: Path, path_prefix: Path | None = None, **env_vars):
    env = os.environ.copy()
    for key in ("PBS_O_WORKDIR", "PBS_JOBID", "SLURM_SUBMIT_DIR", "SLURM_JOB_ID",
                "CCL_OP_SYNC", "EZPZ_SETUP_ENV"):
        env.pop(key, None)
    if path_prefix is not None:
        env["PATH"] = f"{path_prefix}{os.pathsep}{env['PATH']}"
    env.update(env_vars)
    return subprocess.run(
        ["bash", "-c", script], cwd=cwd, env=env,
        capture_output=True, text=True, timeout=60,
    )


# ── --ml / --module-load ──────────────────────────────────────────────────


def test_module_load_runs_each_module_in_order_and_sets_ccl_default(tmp_path):
    bindir, log = _fake_module(tmp_path)
    script = _render(
        "--ml", "frameworks", "--module", "cray-mpich/8.1",
        command=("bash", "-c", 'echo "CCL=$CCL_OP_SYNC"'),
    )
    result = _run(script, tmp_path, bindir)
    assert result.returncode == 0, result.stderr
    assert log.read_text().splitlines() == ["load frameworks", "load cray-mpich/8.1"]
    assert "CCL=1" in result.stdout


def test_module_load_keeps_explicit_ccl_op_sync(tmp_path):
    bindir, _ = _fake_module(tmp_path)
    script = _render("--ml", "frameworks",
                     command=("bash", "-c", 'echo "CCL=$CCL_OP_SYNC"'))
    result = _run(script, tmp_path, bindir, CCL_OP_SYNC="0")
    assert result.returncode == 0, result.stderr
    assert "CCL=0" in result.stdout


def test_failed_module_load_stops_the_job(tmp_path):
    bindir = tmp_path / "fakebin"
    bindir.mkdir()
    (bindir / "module").write_text("#!/usr/bin/env bash\nexit 3\n")
    (bindir / "module").chmod(0o755)
    script = _render("--ml", "nope", command=("echo", "PAYLOAD-RAN"))
    result = _run(script, tmp_path, bindir)
    assert result.returncode != 0
    assert "PAYLOAD-RAN" not in result.stdout


def test_module_name_is_shell_quoted(tmp_path):
    bindir, log = _fake_module(tmp_path)
    script = _render("--ml", "x; touch PWNED")
    result = _run(script, tmp_path, bindir)
    assert result.returncode == 0, result.stderr
    assert log.read_text().strip() == "load x; touch PWNED"
    assert not (tmp_path / "PWNED").exists()


def test_module_load_runs_before_env_selection(tmp_path):
    prefix = tmp_path / "venv"
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(prefix)],
                   check=True, timeout=60)
    bindir, log = _fake_module(tmp_path)
    script = _render(
        "--ml", "frameworks", "--env", str(prefix),
        command=("python3", "-c", "import sys; print(sys.prefix)"),
    )
    assert script.index("module load frameworks") < script.index("_EZPZ_ENV=")
    # Explicit --env owns its environment: no injected CCL default.
    assert "CCL_OP_SYNC" not in script
    result = _run(script, tmp_path, bindir)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == str(prefix)
    assert log.read_text().strip() == "load frameworks"


def test_module_only_launch_fails_fast_without_ezpz(tmp_path):
    bindir, _ = _fake_module(tmp_path)
    script = _render("--ml", "frameworks", command=("python3", "x.py"), launch=True)
    # PATH with no ezpz on it: only the fake module dir + system dirs.
    env_path = f"{bindir}{os.pathsep}/usr/bin{os.pathsep}/bin"
    result = _run(script, tmp_path, PATH=env_path)
    assert result.returncode == 1
    assert "ezpz is not on PATH after --module-load" in result.stderr


def test_module_only_no_launch_has_no_ezpz_check():
    script = _render("--ml", "frameworks")
    assert "command -v ezpz" not in script


@pytest.mark.parametrize(
    "extra, match",
    [
        (("--env-setup-script", "/x/setup.sh"), "not both"),
        (("--env", "/x/setup.sh"), "not valid with an --env that is a shell script"),
        (("--ml", "  "), "non-empty module name"),
    ],
)
def test_module_load_usage_errors(extra, match):
    result = _invoke("--dry-run", "--ml", "frameworks", *extra, "--", "true")
    assert result.exit_code == 2, result.output
    assert match in result.output


def test_module_load_rejected_for_existing_script(tmp_path):
    job = tmp_path / "job.pbs"
    job.write_text("#!/bin/bash\necho hi\n")
    result = _invoke("--dry-run", "--scheduler", "PBS", "--ml", "frameworks", str(job))
    assert result.exit_code == 2, result.output
    assert "apply only to generated commands" in result.output


# ── --env *.sh routing ────────────────────────────────────────────────────


@pytest.mark.parametrize("name", ["setup.sh", "setup.bash", " lead.sh"])
def test_env_shell_script_is_sourced_verbatim(tmp_path, name):
    setup = tmp_path / name
    setup.write_text("export ROUTED=yes\n")
    # Relative paths resolve against the job workdir.
    script = _render("--env", name, "--workdir", str(tmp_path),
                     command=("bash", "-c", 'echo "R=$ROUTED"'))
    result = _run(script, tmp_path)
    assert result.returncode == 0, result.stderr
    assert "R=yes" in result.stdout


def test_env_script_plus_setup_script_is_a_usage_error():
    result = _invoke("--dry-run", "--env", "/a/one.sh",
                     "--env-setup-script", "/a/two.sh", "--", "true")
    assert result.exit_code == 2, result.output
    assert "Pass one setup script" in result.output


# ── --env *.tar* ──────────────────────────────────────────────────────────


def _make_env_tar(tmp_path: Path, suffix: str, top: str | None) -> Path:
    """Tar a minimal Python prefix (bin/python3 + bin/activate)."""
    root = tmp_path / "src"
    prefix = root / top if top else root
    (prefix / "bin").mkdir(parents=True)
    py = prefix / "bin" / "python3"
    py.write_text(f'#!/usr/bin/env bash\nexec {sys.executable} "$@"\n')
    py.chmod(0o755)
    (prefix / "bin" / "activate").write_text(
        'export VIRTUAL_ENV="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"\n'
        'export PATH="$VIRTUAL_ENV/bin:$PATH"\n'
    )
    mode = {"tar": "w", "tar.gz": "w:gz", "tgz": "w:gz"}[suffix]
    out = tmp_path / f"env.{suffix}"
    with tarfile.open(out, mode) as tf:
        for child in sorted(root.iterdir()):
            tf.add(child, arcname=child.name)
    return out


@pytest.mark.parametrize("suffix", ["tar", "tar.gz", "tgz"])
@pytest.mark.parametrize("top", [None, ".venv", "env dir"])
def test_tarball_env_extracts_to_shared_workdir(tmp_path, suffix, top):
    tarball = _make_env_tar(tmp_path, suffix, top)
    workdir = tmp_path / "job dir"
    workdir.mkdir()
    script = _render(
        "--env", str(tarball), "--workdir", str(workdir),
        command=("bash", "-c", 'echo "{\\"env\\": \\"$_EZPZ_ENV\\", \\"py\\": \\"$(command -v python3)\\"}"'),
    )
    result = _run(script, tmp_path, PBS_JOBID="42.pbs")
    assert result.returncode == 0, result.stderr
    got = json.loads(result.stdout.strip().splitlines()[-1])
    base = (workdir / ".ezpz-env-42.pbs").resolve()
    expect = base / top if top else base
    # Shared workdir, never node-local /tmp.
    assert Path(got["py"]).resolve() == (expect / "bin" / "python3").resolve()
    assert "/tmp/" not in "".join(
        ln for ln in script.splitlines() if ln.startswith("_EZPZ_ENV=")
    )


# ── CCL_OP_SYNC default is PBS (ALCF/oneCCL) only ─────────────────────────


def _local_dry_run(*options: str) -> str:
    result = _invoke("--dry-run", "--no-launch", *options, "--", "true")
    assert result.exit_code == 0, result.output
    return result.output


def test_module_load_ccl_default_skipped_for_slurm():
    out = _local_dry_run("--scheduler", "SLURM", "--ml", "foo")
    assert "module load foo" in out
    assert "CCL_OP_SYNC" not in out


def test_module_load_ccl_default_kept_for_pbs():
    out = _local_dry_run("--scheduler", "PBS", "--ml", "foo")
    assert "module load foo" in out
    assert 'export CCL_OP_SYNC="${CCL_OP_SYNC:-1}"' in out


def test_module_load_ccl_default_skipped_for_remote_slurm_host():
    result = _invoke(
        "--remote", "perlmutter", "--dry-run", "--no-launch",
        "--ml", "foo", "--", "true",
    )
    assert result.exit_code == 0, result.output
    assert "#SBATCH" in result.output
    assert "CCL_OP_SYNC" not in result.output
