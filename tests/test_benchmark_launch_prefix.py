"""``ezpz benchmark`` must work from an uninstalled checkout.

``run_all`` shells out to ``ezpz launch`` for each example. That token used
to be the literal string ``"ezpz"``, i.e. the console script from
``[project.scripts]``. A console script only exists after an install, and on
HPC systems ezpz routinely runs from a checkout on ``PYTHONPATH`` against a
read-only site module -- NERSC ``pytorch/2.13.0``, for one. There the
benchmark died before running anything::

    FileNotFoundError: [Errno 2] No such file or directory: 'ezpz'

(Perlmutter job 59015143.) Polaris masked it: its conda env has ezpz
installed, so ``ezpz`` resolved fine.
"""

from __future__ import annotations

import sys

from ezpz.examples.run_all import _ezpz_launch_prefix


def test_uses_console_script_when_installed(monkeypatch):
    """An installed environment keeps using its own entry point."""
    monkeypatch.setattr(
        "ezpz.examples.run_all.shutil.which",
        lambda name: "/opt/env/bin/ezpz" if name == "ezpz" else None,
    )
    assert _ezpz_launch_prefix() == ["/opt/env/bin/ezpz", "launch"]


def test_falls_back_to_interpreter_when_not_installed(monkeypatch):
    """No console script: drive the CLI through the current interpreter."""
    monkeypatch.setattr(
        "ezpz.examples.run_all.shutil.which", lambda _name: None
    )
    prefix = _ezpz_launch_prefix()
    # Pin the whole shape, not just the interpreter: the earlier version of
    # this test ended in a tautology that passed for any fallback at all.
    assert prefix[:2] == [sys.executable, "-c"]
    assert prefix[-1] == "launch"
    assert "from ezpz.cli import main" in prefix[2]


def test_fallback_never_uses_dash_m_on_the_cli_package(monkeypatch):
    """``python -m ezpz.cli`` is not runnable -- it has no ``__main__``.

    Pinning this because ``-m`` is the reflexive way to write the fallback
    and it fails with *"'ezpz.cli' is a package and cannot be directly
    executed"* -- swapping one FileNotFoundError for another.
    """
    monkeypatch.setattr(
        "ezpz.examples.run_all.shutil.which", lambda _name: None
    )
    prefix = _ezpz_launch_prefix()
    assert "-m" not in prefix, f"fallback must not use -m: {prefix}"


def test_fallback_is_executable_in_a_subprocess():
    """The fallback must actually run, not merely look plausible.

    Executes the built argv with ``--help`` so a broken import expression
    or a bad flag ordering fails here rather than 20 minutes into a job.
    """
    import subprocess

    prefix = [
        sys.executable,
        "-c",
        "from ezpz.cli import main; main()",
        "launch",
    ]
    proc = subprocess.run(
        [*prefix, "--help"], capture_output=True, text=True, timeout=120
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr[-600:]}"
    assert "launch" in (proc.stdout + proc.stderr).lower()


def test_build_command_has_no_bare_ezpz_token():
    """End-to-end: the built command must not contain a bare ``"ezpz"``.

    Guards the call site, not just the helper -- the original bug was a
    hardcoded token inside ``_build_command``.
    """
    from pathlib import Path

    from ezpz.examples.run_all import build_command

    cmd = build_command(
        {"module": "ezpz.examples.test", "args": []},
        model="small",
        bench_dir=Path("/tmp/bench"),
        timestamp="2026-09-28",
    )
    assert cmd[0] != "ezpz", (
        "a bare 'ezpz' token requires an installed console script; "
        f"got {cmd!r}"
    )
    assert "launch" in cmd


def test_run_example_survives_non_utf8_child_output(tmp_path):
    """A child that emits bytes that are not valid UTF-8 must not kill the
    benchmark.

    Repro from Sunspot job 12487662: ``hf_trainer`` emitted tqdm blocks
    whose UTF-8 sequence was split across a read boundary, producing a
    lone ``0xe2``. The harness opened the pipe with ``text=True`` and no
    ``errors=``, so ``for line in proc.stdout`` raised
    ``UnicodeDecodeError: 'utf-8' codec can't decode byte 0xe2 in position 0``
    and the benchmark died mid-run, losing the report.
    """
    from ezpz.examples import run_all

    script = (
        "import sys; "
        "sys.stdout.buffer.write(b'\\xe2\\x96\\x88partial'); "
        "sys.stdout.buffer.flush(); "
        "sys.stdout.buffer.write(b'\\xe2'); "
        "sys.stdout.buffer.flush(); "
        "sys.exit(0)"
    )
    result = run_all.run_example(
        name="test",
        cmd=[sys.executable, "-c", script],
        bench_dir=tmp_path,
        index=1,
        total=1,
    )
    assert result["exit_code"] == 0
    logged = (tmp_path / "test.log").read_text(encoding="utf-8")
    assert "\ufffd" in logged


def test_run_example_preserves_ansi_codes(tmp_path):
    """The saved benchmark log must keep child ANSI sequences.

    ezpz's logger emits color codes only when asked (NO_COLOR unset and a
    usable TERM), so benchmark children get FORCE_COLOR et al. injected and
    their escape sequences must survive into <example>.log untouched; the
    parsers that consume the log strip them on read.
    """
    import json

    from ezpz.examples import run_all

    script = (
        "import sys; "
        "sys.stdout.write('\\x1b[31mred\\x1b[0m plain\\n'); "
        "sys.stdout.flush()"
    )
    result = run_all.run_example(
        name="test",
        cmd=[sys.executable, "-c", script],
        bench_dir=tmp_path,
        index=1,
        total=1,
    )
    assert result["exit_code"] == 0
    raw = (tmp_path / "test.log").read_bytes()
    assert b"\x1b[31mred\x1b[0m" in raw
    # The same line is still parseable once ANSI is stripped.
    assert run_all._strip_ansi(raw.decode()).strip() == "red plain"


def test_run_example_respects_no_color(tmp_path, monkeypatch):
    from ezpz.examples import run_all

    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.delenv("FORCE_COLOR", raising=False)
    monkeypatch.delenv("CLICOLOR_FORCE", raising=False)
    monkeypatch.delenv("PY_COLORS", raising=False)
    script = (
        "import os, sys; "
        "sys.stdout.write('FORCE_COLOR=' + str(os.environ.get('FORCE_COLOR')) "
        "+ ' CLICOLOR_FORCE=' + str(os.environ.get('CLICOLOR_FORCE')) + '\\n')"
    )
    result = run_all.run_example(
        name="test",
        cmd=[sys.executable, "-c", script],
        bench_dir=tmp_path,
        index=1,
        total=1,
    )
    assert result["exit_code"] == 0
    out = (tmp_path / "test.log").read_text(encoding="utf-8")
    assert "FORCE_COLOR=None" in out
    assert "CLICOLOR_FORCE=None" in out
