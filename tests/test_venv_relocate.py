"""`ezpz.venv_relocate` and both of its consumers.

The helper is imported by `ezpz yeet` (`_patch_venv_paths_local`) and
embedded as source in `ezpz submit --env <tarball>` scripts. The end-to-end
tarball path is exercised in `test_submit_tarball_relocate.py`; here we pin
the helper's behavior, the yeet consumer, and that the embedded copy cannot
drift from the module.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from ezpz import venv_relocate
from ezpz.remote_env import build_env_setup
from ezpz.utils.yeet_env import _patch_venv_paths_local


def _make_venv(prefix: Path) -> None:
    subprocess.run(
        [sys.executable, "-m", "venv", "--without-pip", str(prefix)],
        check=True,
        timeout=60,
    )
    python = prefix / "bin" / "python"
    body = "import json, sys\nprint(json.dumps(sys.prefix))\n"
    direct = prefix / "bin" / "direct-tool"
    direct.write_text(f"#!{python}\n{body}")
    trampoline = prefix / "bin" / "tramp-tool"
    trampoline.write_text(
        f"#!/bin/sh\n'''exec' \"{python}\" \"$0\" \"$@\"\n' '''\n{body}"
    )
    for script in (direct, trampoline):
        script.chmod(0o755)


def _activated(prefix: Path) -> str:
    out = subprocess.run(
        [
            "bash",
            "-c",
            'unset VIRTUAL_ENV; source "$1/bin/activate" && printf %s "$VIRTUAL_ENV"',
            "_",
            str(prefix),
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    return out.stdout


def _tool_prefix(prefix: Path, name: str) -> str:
    out = subprocess.run(
        [str(prefix / "bin" / name)],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    return json.loads(out.stdout)


@pytest.fixture
def moved_venv(tmp_path):
    """A venv built at a plain path, then moved under a path with spaces."""
    original = tmp_path / "orig"
    _make_venv(original)
    moved = tmp_path / "moved here [x]" / ".venv"
    moved.parent.mkdir()
    shutil.move(str(original), str(moved))
    return original, moved


def test_relocate_venv_rewrites_prefix_references(moved_venv):
    original, moved = moved_venv
    home_before = [
        ln
        for ln in (moved / "pyvenv.cfg").read_text().splitlines()
        if ln.startswith(("home", "executable"))
    ]
    assert venv_relocate.relocate_venv(moved) == str(original)
    assert _activated(moved) == str(moved)
    for name in ("direct-tool", "tramp-tool"):
        assert Path(_tool_prefix(moved, name)) == moved
    # A direct shebang cannot hold a path with spaces: it becomes a trampoline.
    assert (moved / "bin" / "direct-tool").read_text().startswith("#!/bin/sh\n")
    cfg = (moved / "pyvenv.cfg").read_text()
    assert [
        ln for ln in cfg.splitlines() if ln.startswith(("home", "executable"))
    ] == home_before
    assert str(original) not in cfg
    # Idempotent: nothing left to rewrite.
    assert venv_relocate.relocate_venv(moved) is None


def test_relocate_venv_respects_path_boundaries(tmp_path):
    prefix = tmp_path / "env"
    (prefix / "bin").mkdir(parents=True)
    (prefix / "bin" / "activate").write_text(
        "VIRTUAL_ENV=/a/env\nOTHER=/a/env2/bin\n"
    )
    (prefix / "pyvenv.cfg").write_text(
        "home = /a/env/bin\ncommand = /usr/bin/python3 -m venv /a/env\n"
    )
    assert venv_relocate.relocate_venv(prefix) == "/a/env"
    activate = (prefix / "bin" / "activate").read_text()
    assert f"VIRTUAL_ENV={shlex.quote(str(prefix))}\n" in activate
    assert "OTHER=/a/env2/bin" in activate
    cfg = (prefix / "pyvenv.cfg").read_text()
    assert "home = /a/env/bin\n" in cfg
    assert cfg.endswith(f"-m venv {prefix}\n")


def test_computed_activate_is_left_alone(tmp_path):
    prefix = tmp_path / "env"
    (prefix / "bin").mkdir(parents=True)
    activate = (
        'export VIRTUAL_ENV="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"\n'
    )
    (prefix / "bin" / "activate").write_text(activate)
    assert venv_relocate.discover_original_prefix(prefix) is None
    assert venv_relocate.relocate_venv(prefix) is None
    assert (prefix / "bin" / "activate").read_text() == activate


def test_yeet_consumer_relocates_copied_venv(moved_venv):
    original, moved = moved_venv
    _patch_venv_paths_local(moved, original)
    assert _activated(moved) == str(moved)
    assert Path(_tool_prefix(moved, "tramp-tool")) == moved


def test_tarball_script_embeds_the_helper_verbatim():
    """`--env <tarball>` must run exactly this module's source."""
    script = build_env_setup("/x/env.tar.gz")
    source = Path(venv_relocate.__file__).read_text()
    assert shlex.quote(source) in script
    # Non-tarball --env paths never run the relocation.
    assert shlex.quote(source) not in build_env_setup("/x/env")


def test_embedded_helper_runs_as_a_script(moved_venv):
    """The embedded form (`python -I -S -c <source> PREFIX`) works standalone."""
    original, moved = moved_venv
    source = Path(venv_relocate.__file__).read_text()
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    result = subprocess.run(
        [str(moved / "bin" / "python3"), "-I", "-S", "-c", source, str(moved)],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert f"relocated venv {original} -> {moved}" in result.stderr
    assert _activated(moved) == str(moved)


def test_unquoted_trampoline_is_requoted(tmp_path):
    """pip leaves a space-free trampoline interpreter unquoted.

    Review of PR #318: only the prefix was substituted, so moving such a
    venv under a path with spaces split the exec command (exit 127).
    """
    original = tmp_path / "orig"
    _make_venv(original)
    python = original / "bin" / "python"
    tool = original / "bin" / "bare-tramp"
    tool.write_text(
        f"#!/bin/sh\n'''exec' {python} \"$0\" \"$@\"\n' '''\n"
        "import json, sys\nprint(json.dumps(sys.prefix))\n"
    )
    tool.chmod(0o755)
    moved = tmp_path / "moved here" / ".venv"
    moved.parent.mkdir()
    shutil.move(str(original), str(moved))
    assert venv_relocate.relocate_venv(moved) == str(original)
    assert Path(_tool_prefix(moved, "bare-tramp")) == moved
    second = (moved / "bin" / "bare-tramp").read_text().splitlines()[1]
    assert second == f"'''exec' \"{moved}/bin/python\" \"$0\" \"$@\""


@pytest.mark.parametrize(
    "line, expect",
    [
        ("'''exec' /a/bin/python \"$0\" \"$@\"", ("/a/bin/python", ' "$0" "$@"')),
        ("'''exec' \"/a b/bin/py\" \"$0\"", ("/a b/bin/py", ' "$0"')),
        ("'''exec' \"/a\\\"b\\$c/py\" x", ('/a"b$c/py', " x")),
        # uv single-quotes the interpreter (Sunspot job 12486019 exited 127
        # when this form was left unrewritten).
        ("'''exec' '/a/bin/python3' \"$0\" \"$@\"", ("/a/bin/python3", ' "$0" "$@"')),
        ("'''exec' '/a b/it'\\''s/py' x", ("/a b/it's/py", " x")),
        ("'''exec' \"/a\\\\b\\n\" x", ("/a\\b\\n", " x")),
        ("'''exec' \"/unterminated", None),
        ("'''exec' '/unterminated", None),
        ("'''exec' ", None),
    ],
)
def test_parse_trampoline_interp(line, expect):
    assert venv_relocate._parse_trampoline_interp(line) == expect


def test_uv_single_quoted_trampoline_is_relocated(tmp_path):
    """uv writes ``'\'\'\'exec' '<python>' "$0" "$@"`` for long prefixes.

    The parser once read the single quotes as part of the path and skipped
    the rewrite, so every relocated job venv's ``ezpz`` exited 127 (Sunspot
    job 12486019). Header copied verbatim from that job's ``bin/ezpz``.
    """
    original = tmp_path / "orig"
    _make_venv(original)
    tool = original / "bin" / "uv-tramp"
    tool.write_text(
        "#!/bin/sh\n"
        + "'" * 3 + f"exec' '{original}/bin/python3' \"$0\" \"$@\"\n"
        + "' '" + "''\n"
        + "import json, sys\nprint(json.dumps(sys.prefix))\n"
    )
    tool.chmod(0o755)
    moved = tmp_path / "moved here" / ".venv"
    moved.parent.mkdir()
    shutil.move(str(original), str(moved))
    assert venv_relocate.relocate_venv(moved) == str(original)
    assert Path(_tool_prefix(moved, "uv-tramp")) == moved
