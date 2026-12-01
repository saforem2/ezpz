"""`ezpz tar-env` parses its arguments before doing anything.

It used to ignore every argument and start tarring the active environment
immediately: `ezpz tar-env --help` or a typo built a multi-hundred-MB
tarball (an audit passing `--overwrite` produced a 384 MB one).
"""

from __future__ import annotations

import tarfile
from pathlib import Path

import pytest
from click.testing import CliRunner

import ezpz.utils
from ezpz.cli import main


@pytest.fixture
def spy(monkeypatch):
    calls: list[dict] = []

    def _fake(env_prefix=None, overwrite=False):
        calls.append({"env_prefix": env_prefix, "overwrite": overwrite})
        return Path("/nonexistent/env.tar.gz")

    monkeypatch.setattr(ezpz.utils, "check_for_tarball", _fake)
    return calls


def _invoke(*argv: str):
    return CliRunner().invoke(main, ["tar-env", *argv])


@pytest.mark.parametrize("flag", ["--help", "-h"])
def test_help_has_no_side_effects(spy, flag):
    result = _invoke(flag)
    assert result.exit_code == 0, result.output
    assert "--overwrite" in result.output
    assert spy == []


def test_unknown_flag_errors_without_side_effects(spy):
    result = _invoke("--definitely-not-a-flag")
    assert result.exit_code == 2
    assert spy == []


def test_stray_positional_errors_without_side_effects(spy):
    result = _invoke("oops")
    assert result.exit_code == 2
    assert spy == []


def test_default_does_not_overwrite(spy):
    result = _invoke()
    assert result.exit_code == 0, result.output
    assert spy == [{"env_prefix": None, "overwrite": False}]


def test_overwrite_and_env_prefix_are_forwarded(spy, tmp_path):
    result = _invoke("--overwrite", "--env-prefix", str(tmp_path))
    assert result.exit_code == 0, result.output
    assert spy == [{"env_prefix": str(tmp_path), "overwrite": True}]


def test_creates_tarball_for_explicit_env_prefix(tmp_path):
    env = tmp_path / "tinyenv"
    (env / "bin").mkdir(parents=True)
    (env / "bin" / "python").write_text("#!/bin/sh\n")
    result = _invoke("--env-prefix", str(env))
    assert result.exit_code == 0, result.output
    tarball = tmp_path / "tinyenv.tar.gz"
    assert tarball.is_file()
    with tarfile.open(tarball) as tf:
        assert "tinyenv/bin/python" in tf.getnames()


@pytest.mark.parametrize("parent", ["project.gz", "data.tar", "a.tar.gz"])
def test_dotted_parent_dirs_are_preserved(tmp_path, parent):
    # make_tarfile used to strip ".tar"/".gz" anywhere in the path, so an
    # env under /scratch/project.gz/ was written to /scratch/project/ while
    # check_for_tarball returned the original path.
    env = tmp_path / parent / "env"
    (env / "bin").mkdir(parents=True)
    (env / "bin" / "python").write_text("#!/bin/sh\n")

    result = ezpz.utils.check_for_tarball(env_prefix=env)

    expected = tmp_path / parent / "env.tar.gz"
    assert Path(result) == expected
    assert expected.is_file()
    assert not (tmp_path / parent.split(".")[0] / "env.tar.gz").exists()


@pytest.mark.parametrize(
    "requested, written",
    [
        ("out", "out.tar.gz"),
        ("out.tar", "out.tar.gz"),
        ("out.gz", "out.tar.gz"),
        ("out.tar.gz", "out.tar.gz"),
        ("py3.11.tar.gz", "py3.11.tar.gz"),
    ],
)
def test_make_tarfile_normalizes_only_the_final_suffix(tmp_path, requested, written):
    src = tmp_path / "src.gz.d"
    src.mkdir()
    (src / "f").write_text("x")
    outdir = tmp_path / "x.tar.d"
    outdir.mkdir()
    out = ezpz.utils.make_tarfile(str(outdir / requested), src)
    assert out == str(outdir / written)
    assert (outdir / written).is_file()
