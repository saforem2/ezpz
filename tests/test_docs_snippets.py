"""Every ``--8<--`` snippet include in the docs must resolve.

The docs pull source code in with pymdownx snippets. Line-range includes
(``"file.py:66:98"``) silently drift as soon as the file is edited, so
example code is referenced through named sections instead::

    # --8<-- [start:model_presets]
    MODEL_PRESETS = {...}
    # --8<-- [end:model_presets]

and in Markdown: ``--8<-- "src/ezpz/examples/fsdp.py:model_presets"``.

This test asserts that each included file exists (resolved against the
``base_path`` list in ``zensical.toml``), that every named section has both a
start and an end marker, and that no line-range includes of
``src/ezpz/examples`` remain.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
DOCS = REPO / "docs"
# Mirrors [project.markdown_extensions.pymdownx.snippets].base_path.
BASE_PATHS = [REPO / "includes", REPO]

# Block-form include on its own line; `;--8<--` is the escaped form.
_INCLUDE_RE = re.compile(r'^\s*(?<!;)-{1,}8<-{1,}\s+"([^"]+)"\s*$')
_SECTION_RE = re.compile(
    r"-{1,}8<-{1,}[ \t]+\[[ \t]*(start|end)[ \t]*:[ \t]*([a-z][-_0-9a-z]*)[ \t]*\]"
)
_RANGE_RE = re.compile(
    r"^(?P<path>.+?)((?::-?\d*){1,2}(?:,(?::?-?\d*){1,2})*)$"
)
_NAME_RE = re.compile(r"^(?P<path>.+):(?P<name>[a-z][-_0-9a-z]*)$")


def _includes() -> list[tuple[str, int, str]]:
    found = []
    for md in sorted(DOCS.rglob("*.md")):
        for lineno, line in enumerate(
            md.read_text(encoding="utf-8").splitlines(), start=1
        ):
            m = _INCLUDE_RE.match(line)
            if m:
                found.append(
                    (md.relative_to(REPO).as_posix(), lineno, m.group(1))
                )
    return found


def _resolve(path: str) -> Path | None:
    for base in BASE_PATHS:
        cand = (base / path).resolve()
        if cand.is_file():
            return cand
    return None


def _split(spec: str) -> tuple[str, str | None, bool]:
    """Return (path, section_name, is_line_range)."""
    if _resolve(spec) is not None:
        return spec, None, False
    m = _NAME_RE.match(spec)
    if m and _resolve(m.group("path")) is not None:
        return m.group("path"), m.group("name"), False
    m = _RANGE_RE.match(spec)
    if m and _resolve(m.group("path")) is not None:
        return m.group("path"), None, True
    return spec, None, False


def _sections(path: Path) -> dict[str, list[str]]:
    seen: dict[str, list[str]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        for kind, name in _SECTION_RE.findall(line):
            seen.setdefault(name, []).append(kind)
    return seen


_INCLUDES = _includes()


def test_docs_have_snippet_includes() -> None:
    assert len(_INCLUDES) > 50


@pytest.mark.parametrize(
    ("doc", "lineno", "spec"),
    _INCLUDES,
    ids=[f"{d}:{n}" for d, n, _ in _INCLUDES],
)
def test_snippet_include_resolves(doc: str, lineno: int, spec: str) -> None:
    path, name, is_range = _split(spec)
    target = _resolve(path)
    assert target is not None, f"{doc}:{lineno}: {spec!r} does not exist"
    if is_range:
        assert not path.startswith("src/ezpz/examples/"), (
            f"{doc}:{lineno}: line-range include {spec!r} drifts when the "
            "source changes; add `# --8<-- [start:NAME]` / `[end:NAME]` "
            "markers and include `path:NAME` instead"
        )
    if name is not None:
        kinds = _sections(target).get(name, [])
        assert kinds.count("start") == 1 and kinds.count("end") == 1, (
            f"{doc}:{lineno}: section {name!r} in {path} needs exactly one "
            f"start and one end marker (found {kinds})"
        )


def test_example_section_markers_are_balanced() -> None:
    bad = []
    for src in sorted((REPO / "src/ezpz/examples").rglob("*.py")):
        for name, kinds in _sections(src).items():
            if kinds.count("start") != 1 or kinds.count("end") != 1:
                bad.append(f"{src.relative_to(REPO)}: {name} -> {kinds}")
    assert not bad, "unbalanced snippet markers:\n" + "\n".join(bad)
