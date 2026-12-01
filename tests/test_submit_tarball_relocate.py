"""`ezpz submit --env <tarball>` relocates stock venv archives.

These tests execute the generated batch script locally: they build a real
``python -m venv``, tar it, delete the original, and check that the payload
runs inside the extracted copy rather than tripping the moved-prefix guard.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

from click.testing import CliRunner
import pytest

from ezpz.cli import main


def _render(*options: str, command: tuple[str, ...]) -> str:
    result = CliRunner().invoke(
        main,
        [
            "submit",
            "--remote",
            "aurora",
            "--dry-run",
            "--no-launch",
            *options,
            "--",
            *command,
        ],
    )
    assert result.exit_code == 0, result.output
    return result.output[result.output.index("#!/bin/bash") :]


def _run(script: str, cwd: Path, **variables: str) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    for key in (
        "PBS_O_WORKDIR",
        "PBS_JOBID",
        "SLURM_SUBMIT_DIR",
        "SLURM_JOB_ID",
        "VIRTUAL_ENV",
        "CONDA_PREFIX",
    ):
        env.pop(key, None)
    env.update(variables)
    return subprocess.run(
        ["bash", "-c", script],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )


def _console_script(prefix: Path, name: str, body: str) -> None:
    """Write a console script the way pip/distlib does.

    A direct ``#!<python>`` shebang when the interpreter path is plain, and
    the ``/bin/sh`` exec trampoline when it contains spaces.
    """
    python = prefix / "bin" / "python"
    if " " in str(python):
        header = f"#!/bin/sh\n'''exec' \"{python}\" \"$0\" \"$@\"\n' '''\n"
    else:
        header = f"#!{python}\n"
    script = prefix / "bin" / name
    script.write_text(header + body)
    script.chmod(0o755)


def _make_venv_tarball(
    tmp_path: Path, venv_name: str, top: str | None, suffix: str
) -> Path:
    """Create a stock venv, tar it, and delete the original prefix."""
    root = tmp_path / venv_name
    prefix = root / top if top else root
    subprocess.run(
        [sys.executable, "-m", "venv", "--without-pip", str(prefix)],
        check=True,
        timeout=60,
    )
    _console_script(
        prefix,
        "hello-ezpz",
        "import json, os, sys\n"
        "print('CONSOLE ' + json.dumps([sys.prefix, sys.executable]))\n",
    )
    activate = (prefix / "bin" / "activate").read_text()
    assert str(prefix) in activate, "venv activate should record its prefix"
    mode = {"tar": "w", "tar.gz": "w:gz", "tgz": "w:gz"}[suffix]
    out = tmp_path / f"env.{suffix}"
    with tarfile.open(out, mode) as tf:
        for child in sorted(root.iterdir()):
            tf.add(child, arcname=child.name)
    shutil.rmtree(root)
    return out


_PAYLOAD = (
    "bash",
    "-c",
    "python -c 'import json, os, sys; "
    "print(\"PREFIX \" + json.dumps([sys.prefix, os.environ.get(\"VIRTUAL_ENV\")]))'"
    " && hello-ezpz",
)


@pytest.mark.parametrize(
    "venv_name, top, suffix",
    [
        ("venv with spaces", ".venv", "tar.gz"),
        ("venv with spaces", None, "tar"),
        ("plainvenv", ".venv", "tar"),
        ("plainvenv", None, "tgz"),
        ("odd [chars] & (y)", ".venv", "tar.gz"),
    ],
)
def test_stock_venv_tarball_is_relocated(tmp_path, venv_name, top, suffix):
    tarball = _make_venv_tarball(tmp_path, venv_name, top, suffix)
    workdir = tmp_path / "job dir"
    workdir.mkdir()
    script = _render(
        "--env", str(tarball), "--workdir", str(workdir), command=_PAYLOAD
    )
    result = _run(script, tmp_path, PBS_JOBID="7.pbs")
    assert result.returncode == 0, result.stderr
    base = (workdir / ".ezpz-env-7.pbs").resolve()
    expect = base / top if top else base
    lines = result.stdout.splitlines()
    prefix_line = next(ln for ln in lines if ln.startswith("PREFIX "))
    sys_prefix, virtual_env = json.loads(prefix_line[len("PREFIX ") :])
    assert Path(sys_prefix).resolve() == expect
    assert virtual_env is not None
    assert Path(virtual_env).resolve() == expect
    console_line = next(ln for ln in lines if ln.startswith("CONSOLE "))
    console_prefix, _ = json.loads(console_line[len("CONSOLE ") :])
    assert Path(console_prefix).resolve() == expect
    # pyvenv.cfg keeps pointing at the base interpreter.
    cfg = (expect / "pyvenv.cfg").read_text()
    home = next(
        ln.split("=", 1)[1].strip()
        for ln in cfg.splitlines()
        if ln.split("=", 1)[0].strip() == "home"
    )
    assert Path(home).is_dir()
    assert str(tmp_path / venv_name) not in cfg


def test_conda_unpack_runs_for_conda_pack_archives(tmp_path):
    """A ``bin/conda-unpack`` in the archive runs before activation."""
    root = tmp_path / "packed"
    (root / "bin").mkdir(parents=True)
    py = root / "bin" / "python"
    py.write_text(f'#!/usr/bin/env bash\nexec "{sys.executable}" "$@"\n')
    py.chmod(0o755)
    (root / "bin" / "conda-unpack").write_text(
        "import os, sys\n"
        "prefix = os.path.dirname(os.path.dirname(os.path.abspath(sys.argv[0])))\n"
        "open(os.path.join(prefix, 'UNPACKED'), 'w').write(prefix)\n"
    )
    (root / "bin" / "conda-unpack").chmod(0o755)
    out = tmp_path / "packed.tar.gz"
    with tarfile.open(out, "w:gz") as tf:
        tf.add(root / "bin", arcname="bin")
    shutil.rmtree(root)
    script = _render(
        "--env",
        str(out),
        "--workdir",
        str(tmp_path),
        command=(
            "bash",
            "-c",
            'cat "$(dirname "$(dirname "$(command -v python)")")/UNPACKED"',
        ),
    )
    result = _run(script, tmp_path, PBS_JOBID="9.pbs")
    assert result.returncode == 0, result.stderr
    expect = (tmp_path / ".ezpz-env-9.pbs").resolve()
    assert result.stdout.strip().splitlines()[-1] == str(expect)


def test_relocation_runs_after_env_setup_script(tmp_path):
    """The setup script may be what lets the archived interpreter start.

    Review of PR #318: relocation ran before ``--env-setup-script`` was
    sourced, so an interpreter needing the script's modules failed both
    probes and relocation was silently skipped.
    """
    root = tmp_path / "packed"
    (root / "bin").mkdir(parents=True)
    py = root / "bin" / "python"
    py.write_text(
        "#!/usr/bin/env bash\n"
        '[[ "${EZPZ_TEST_MODULES:-}" == loaded ]] || exit 1\n'
        f'exec "{sys.executable}" "$@"\n'
    )
    py.chmod(0o755)
    (root / "bin" / "conda-unpack").write_text(
        "import os, sys\n"
        "prefix = os.path.dirname(os.path.dirname(os.path.abspath(sys.argv[0])))\n"
        "open(os.path.join(prefix, 'UNPACKED'), 'w').write(prefix)\n"
    )
    out = tmp_path / "packed.tar.gz"
    with tarfile.open(out, "w:gz") as tf:
        tf.add(root / "bin", arcname="bin")
    shutil.rmtree(root)
    setup = tmp_path / "site-setup.sh"
    setup.write_text("export EZPZ_TEST_MODULES=loaded\n")
    script = _render(
        "--env", str(out),
        "--env-setup-script", str(setup),
        "--workdir", str(tmp_path),
        command=("true",),
    )
    result = _run(script, tmp_path, PBS_JOBID="11.pbs")
    assert result.returncode == 0, result.stderr
    assert "cannot run conda-unpack" not in result.stderr
    assert (tmp_path / ".ezpz-env-11.pbs" / "UNPACKED").is_file()
