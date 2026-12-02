"""Relocate a moved or extracted virtualenv to its new prefix.

A stock ``python -m venv`` (or ``uv venv``/``virtualenv``) records its
absolute prefix in ``bin/activate*``, ``pyvenv.cfg`` and console-script
shebangs. Copying or extracting it elsewhere leaves those pointing at the
old location, so activation silently selects the old prefix.

This module is a stdlib-only leaf with two consumers:

* :func:`ezpz.utils.yeet_env._patch_venv_paths_local` imports
  :func:`relocate_venv` after copying a venv to ``/tmp``.
* :func:`ezpz.remote_env.build_env_setup` embeds this file's *source* in
  the generated batch script and runs it with the extracted venv's own
  interpreter (``python -I -S -c <source> <prefix>``) after an
  ``--env <tarball>`` is unpacked. The job node need not have ezpz
  installed, so keep this file self-contained and compatible with old
  Python 3 interpreters (no imports from ezpz, no 3.10+ syntax).
"""

from __future__ import annotations

import os
import re
import shlex
import sys
from pathlib import Path
from typing import Optional, Tuple

# pyvenv.cfg keys that describe the *base* interpreter. They never point
# into the venv itself and must not be rewritten.
_BASE_KEYS = frozenset(
    {"home", "executable", "base-prefix", "base-exec-prefix", "base-executable"}
)

# Shebangs longer than this are truncated by older Linux kernels; pip
# switches to the /bin/sh trampoline past it (and for paths with spaces).
_MAX_SHEBANG = 127

_SH_ASSIGN = re.compile(r"^\s*(?:export\s+)?VIRTUAL_ENV=(.+?)\s*$")
_FISH_ASSIGN = re.compile(r"^\s*set\s+-gx\s+VIRTUAL_ENV\s+(.+?)\s*$")
_CSH_ASSIGN = re.compile(r"^\s*setenv\s+VIRTUAL_ENV\s+(.+?)\s*$")


def _parse_value(raw: str) -> Optional[str]:
    """Return a literal absolute path from a shell assignment value."""
    if not raw.startswith("'") and ("$" in raw or "`" in raw):
        # Computed at activation time (e.g. ``$(cygpath ...)`` or a
        # ``dirname $BASH_SOURCE`` relocatable script): nothing recorded.
        # Inside single quotes ``$`` is literal, so those values are kept.
        return None
    try:
        words = shlex.split(raw, comments=True)
    except ValueError:
        return None
    if len(words) != 1 or not words[0].startswith("/"):
        return None
    return words[0].rstrip("/") or None


def discover_original_prefix(prefix: Path) -> Optional[str]:
    """Return the absolute prefix a venv's activate scripts were built for.

    Args:
        prefix: Root of the (possibly moved) virtualenv.

    Returns:
        The recorded prefix, or ``None`` when no activate script records a
        literal path.
    """
    for name, pattern in (
        ("activate", _SH_ASSIGN),
        ("activate.fish", _FISH_ASSIGN),
        ("activate.csh", _CSH_ASSIGN),
    ):
        path = prefix / "bin" / name
        try:
            text = path.read_text(encoding="utf-8", errors="surrogateescape")
        except OSError:
            continue
        for line in text.splitlines():
            match = pattern.match(line)
            if match:
                value = _parse_value(match.group(1))
                if value:
                    return value
    return None


def _boundary(old: str) -> "re.Pattern[str]":
    # Match the old prefix only as a whole path component, so /a/env does
    # not also rewrite /a/env2.
    return re.compile(re.escape(old) + r"(?=$|[/'\"\s:;)\]])")


def _dq(value: str) -> str:
    """Escape *value* for use inside a double-quoted sh string."""
    for ch in ("\\", '"', "$", "`"):
        value = value.replace(ch, "\\" + ch)
    return value


def _quote_for(name: str, value: str) -> str:
    """Quote *value* for the shell that sources activate script *name*."""
    if name.endswith(".fish"):
        return "'" + value.replace("\\", "\\\\").replace("'", "\\'") + "'"
    # sh/bash/zsh and csh all accept POSIX-style '...'"'"'...' quoting.
    return shlex.quote(value)


def _rewrite_activate(
    path: Path, old: str, pattern: "re.Pattern[str]", new: str
) -> bool:
    """Rewrite an activate script.

    The ``VIRTUAL_ENV`` assignment is re-quoted for the new path, since
    venv leaves a plain old path unquoted and the new one may need quotes
    (e.g. it contains spaces). Other references are substituted in place.
    """
    try:
        text = path.read_text(encoding="utf-8", errors="surrogateescape")
    except OSError:
        return False
    out = []
    for line in text.splitlines(True):
        body = line.rstrip("\r\n")
        end = line[len(body) :]
        for assign in (_SH_ASSIGN, _FISH_ASSIGN, _CSH_ASSIGN):
            match = assign.match(body)
            if match and _parse_value(match.group(1)) == old:
                body = body[: match.start(1)] + _quote_for(path.name, new)
                break
        else:
            body = pattern.sub(lambda _m: new, body)
        out.append(body + end)
    updated = "".join(out)
    if updated == text:
        return False
    path.write_text(updated, encoding="utf-8", errors="surrogateescape")
    return True


def _rewrite_pyvenv_cfg(path: Path, pattern: "re.Pattern[str]", new: str) -> bool:
    try:
        lines = path.read_text(
            encoding="utf-8", errors="surrogateescape"
        ).splitlines(True)
    except OSError:
        return False
    changed = False
    for i, line in enumerate(lines):
        key = line.split("=", 1)[0].strip().lower()
        if "=" not in line or key in _BASE_KEYS:
            continue
        updated = pattern.sub(lambda _m: new, line)
        if updated != line:
            lines[i] = updated
            changed = True
    if changed:
        path.write_text("".join(lines), encoding="utf-8", errors="surrogateescape")
    return changed


_TRAMPOLINE_EXEC = "'" * 3 + "exec'"


def _parse_trampoline_interp(line: str) -> Optional[Tuple[str, str]]:
    """Split a trampoline exec line into ``(interpreter, rest)``.

    The interpreter is one POSIX sh word, quoted however the installer chose:
    pip/distlib double-quotes it only when it contains spaces (bare
    otherwise), and uv single-quotes it (``'/p/bin/python3'``, with an
    embedded ``'`` written as ``'\\''``). Returns ``None`` for a malformed
    line (unterminated quote or empty word).
    """
    rest = line[len(_TRAMPOLINE_EXEC) :].lstrip(" ")
    out = []
    i, n = 0, len(rest)
    while i < n and rest[i] not in " \t":
        ch = rest[i]
        if ch == "'":
            end = rest.find("'", i + 1)
            if end < 0:
                return None
            out.append(rest[i + 1 : end])
            i = end + 1
        elif ch == '"':
            i += 1
            while True:
                if i >= n:
                    return None
                ch = rest[i]
                if ch == '"':
                    i += 1
                    break
                if ch == "\\" and i + 1 < n and rest[i + 1] in '\\"$`':
                    out.append(rest[i + 1])
                    i += 2
                    continue
                out.append(ch)
                i += 1
        elif ch == "\\" and i + 1 < n:
            out.append(rest[i + 1])
            i += 2
        else:
            out.append(ch)
            i += 1
    word = "".join(out)
    return (word, rest[i:]) if word else None


def _rewrite_script_header(
    path: Path, old: str, pattern: "re.Pattern[str]", new: str
) -> bool:
    """Rewrite a console script's interpreter line(s); leave the body."""
    try:
        data = path.read_bytes()
    except OSError:
        return False
    if not data.startswith(b"#!"):
        return False
    lines = data.split(b"\n")
    first = lines[0].decode("utf-8", "surrogateescape")
    if old in first:
        interp = first[2:].strip()
        if interp.startswith(old + "/") and " " not in interp:
            target = new + interp[len(old) :]
            if " " in target or len(target) + 2 > _MAX_SHEBANG:
                # The kernel cannot exec this shebang; use pip's trampoline.
                header = [
                    "#!/bin/sh",
                    "'''exec' \"%s\" \"$0\" \"$@\"" % _dq(target),
                    "' '''",
                ]
                lines[:1] = [h.encode("utf-8", "surrogateescape") for h in header]
            else:
                lines[0] = ("#!" + target).encode("utf-8", "surrogateescape")
        else:
            lines[0] = pattern.sub(lambda _m: new, first).encode(
                "utf-8", "surrogateescape"
            )
    elif len(lines) > 1 and lines[1].startswith(b"'''exec'"):
        second = lines[1].decode("utf-8", "surrogateescape")
        if old not in second:
            return False
        parsed = _parse_trampoline_interp(second)
        if parsed is None:
            return False
        interp, tail = parsed
        if not (interp == old or interp.startswith(old + "/")):
            return False
        # Always re-quote: pip leaves a space-free interpreter unquoted, and
        # the new prefix may contain spaces.
        target = new + interp[len(old) :]
        rebuilt = _TRAMPOLINE_EXEC + ' "' + _dq(target) + '"' + tail
        lines[1] = rebuilt.encode("utf-8", "surrogateescape")
    else:
        return False
    path.write_bytes(b"\n".join(lines))
    return True


def _relink_pythons(bin_dir: Path, old: str, new: str) -> None:
    """Re-point ``bin/python*`` symlinks that target the old prefix."""
    for link in bin_dir.iterdir():
        if not (link.is_symlink() and link.name.startswith("python")):
            continue
        target = os.readlink(str(link))
        if target == old or target.startswith(old + "/"):
            moved = new + target[len(old) :]
            link.unlink()
            link.symlink_to(moved)


def relocate_venv(prefix: Path, original: Optional[str] = None) -> Optional[str]:
    """Rewrite a venv's recorded prefix so it works from *prefix*.

    Patches ``bin/activate*``, the non-base-interpreter fields of
    ``pyvenv.cfg`` (``home``/``executable``/``base-*`` are left alone),
    ``bin/python*`` symlinks into the old prefix, and the interpreter
    line of ``bin/`` scripts (direct ``#!`` or pip's ``/bin/sh``
    trampoline) that reference the old prefix.

    Args:
        prefix: Where the venv lives now.
        original: Fallback old prefix when the activate scripts do not
            record one.

    Returns:
        The old prefix that was rewritten, or ``None`` if nothing was done.
    """
    prefix = Path(prefix)
    new = str(prefix).rstrip("/") or "/"
    old = discover_original_prefix(prefix) or (
        str(original).rstrip("/") if original else None
    )
    if not old or old == new:
        return None
    pattern = _boundary(old)
    bin_dir = prefix / "bin"
    if bin_dir.is_dir():
        for path in sorted(bin_dir.iterdir()):
            if path.is_symlink() or not path.is_file():
                continue
            if path.name.lower().startswith("activate"):
                _rewrite_activate(path, old, pattern, new)
            else:
                _rewrite_script_header(path, old, pattern, new)
        _relink_pythons(bin_dir, old, new)
    cfg = prefix / "pyvenv.cfg"
    if cfg.is_file():
        _rewrite_pyvenv_cfg(cfg, pattern, new)
    return old


def main(argv: Optional[list] = None) -> int:
    """Relocate the venv at ``argv[0]``; print what changed to stderr."""
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        sys.stderr.write("usage: venv_relocate.py PREFIX\n")
        return 2
    old = relocate_venv(Path(args[0]))
    if old:
        sys.stderr.write("[ezpz] relocated venv %s -> %s\n" % (old, args[0]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
