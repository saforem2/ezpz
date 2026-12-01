"""Copy-pasteable example commands in the docs must use real CLI flags.

Scans ``docs/**/*.md`` for ``python3 -m ezpz.examples.<mod> ...`` command
lines (including ``ezpz launch ...`` / ``ezpz submit ... --`` prefixes and
backslash continuations) and asserts every ``--flag`` on them is accepted by
that module's argument parser.

The parser is captured by patching ``argparse.ArgumentParser.parse_known_args``
(which ``parse_args`` and ``HfArgumentParser.parse_args_into_dataclasses``
both go through) and calling the module's ``parse_args()``. Modules whose
import needs an optional dependency that is not installed are skipped.
"""

from __future__ import annotations

import argparse
import importlib
import re
import shlex
import sys
from functools import lru_cache
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
DOCS = REPO / "docs"

_CMD_RE = re.compile(r"python3?\s+-m\s+ezpz\.examples\.([a-z_]+)(.*)$")
# Tokens that end the example command on a line.
_STOP = {"|", "||", "&&", ";", ">", ">>", "2>&1", "#"}
_LAUNCHER_ECHO = {"mpiexec", "mpirun", "srun", "aprun"}
_FLAG_RE = re.compile(r"^--[A-Za-z0-9][A-Za-z0-9_.-]*$")


class _Captured(Exception):
    def __init__(self, parser: argparse.ArgumentParser) -> None:
        super().__init__("captured")
        self.parser = parser


def _logical_lines(text: str) -> list[str]:
    """Join backslash-continued lines."""
    out: list[str] = []
    buf = ""
    for raw in text.splitlines():
        line = raw.rstrip()
        if line.endswith("\\"):
            buf += line[:-1] + " "
            continue
        out.append(buf + line)
        buf = ""
    if buf:
        out.append(buf)
    return out


def _is_log_echo(line: str) -> bool:
    """Lines that echo a command inside captured log output.

    Timestamped log records (``[2025-...][I][ezpz/launch...] cmd_to_launch:``)
    and the launcher's own ``mpiexec ... python3 -m ...`` echo are output, not
    something to copy, and are often clipped mid-flag.
    """
    stripped = line.lstrip(" \t>$")
    return (
        stripped.startswith("[") or stripped.split(" ", 1)[0] in _LAUNCHER_ECHO
    )


def _flags_in(tail: str) -> list[str]:
    try:
        tokens = shlex.split(tail, comments=False)
    except ValueError:
        tokens = tail.split()
    flags: list[str] = []
    for tok in tokens:
        if tok in _STOP or tok.startswith("#"):
            break
        name = tok.split("=", 1)[0]
        if _FLAG_RE.match(name):
            flags.append(name)
    return flags


def _doc_commands() -> list[tuple[str, int, str, list[str]]]:
    found = []
    for md in sorted(DOCS.rglob("*.md")):
        text = md.read_text(encoding="utf-8")
        for lineno, line in enumerate(_logical_lines(text), start=1):
            m = _CMD_RE.search(line)
            if not m or _is_log_echo(line):
                continue
            flags = _flags_in(m.group(2))
            if flags:
                rel = md.relative_to(REPO).as_posix()
                found.append((rel, lineno, m.group(1), flags))
    return found


@lru_cache(maxsize=None)
def _option_strings(module: str) -> frozenset[str] | str:
    """Return the module's accepted option strings, or a skip reason."""
    try:
        mod = importlib.import_module(f"ezpz.examples.{module}")
    except (
        ImportError
    ) as exc:  # optional heavy deps (accelerate, textual, ...)
        return f"cannot import ezpz.examples.{module}: {exc}"
    fn = getattr(mod, "parse_args", None)
    if fn is None:
        return f"ezpz.examples.{module} has no parse_args()"

    orig = argparse.ArgumentParser.parse_known_args

    def _capture(self, *a, **kw):
        raise _Captured(self)

    argparse.ArgumentParser.parse_known_args = _capture  # type: ignore[method-assign]
    saved_argv = sys.argv
    sys.argv = [f"ezpz.examples.{module}"]
    try:
        fn()
    except _Captured as cap:
        parser = cap.parser
    except Exception as exc:  # pragma: no cover - environment specific
        return f"parse_args() for {module} failed before parsing: {exc!r}"
    else:
        return f"parse_args() for {module} never reached the parser"
    finally:
        argparse.ArgumentParser.parse_known_args = orig  # type: ignore[method-assign]
        sys.argv = saved_argv
    opts: set[str] = set()
    for action in parser._actions:
        opts.update(action.option_strings)
    # hf_trainer rewrites legacy TrainingArguments spellings (dropped in
    # transformers v5) before parsing; accept any flag it rewrites away.
    normalize = getattr(mod, "_normalize_legacy_hf_cli_args", None)
    if normalize is not None:
        opts.update(_legacy_flags(normalize, opts))
    return frozenset(opts)


def _legacy_flags(normalize, opts: set[str]) -> set[str]:
    accepted: set[str] = set()
    for path, _lineno, _mod, flags in _COMMANDS:
        for flag in flags:
            if flag in opts:
                continue
            try:
                out, _overwrite, rewrites = normalize([flag, "true"])
            except Exception:
                continue
            if rewrites and flag not in out:
                accepted.add(flag)
    return accepted


_COMMANDS = _doc_commands()


def test_docs_contain_example_commands() -> None:
    # Guard against the scanner silently matching nothing.
    assert len(_COMMANDS) > 20


@pytest.mark.parametrize(
    "module", sorted({c[2] for c in _COMMANDS}), ids=lambda m: m
)
def test_doc_example_flags_exist(module: str) -> None:
    opts = _option_strings(module)
    if isinstance(opts, str):
        pytest.skip(opts)
    bad = [
        f"{path}:{lineno}: {flag}"
        for path, lineno, mod, flags in _COMMANDS
        if mod == module
        for flag in flags
        if flag not in opts
    ]
    assert not bad, (
        f"docs use flags that ezpz.examples.{module} does not accept "
        "(line numbers count joined continuation lines):\n" + "\n".join(bad)
    )
