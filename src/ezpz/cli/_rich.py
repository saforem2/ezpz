"""Single import site for the Click implementation used by ``ezpz.cli``.

Uses ``rich-click`` when it is installed (the ``cli`` extra) and falls back
to stock ``click`` otherwise. ``rich-click`` re-exports the click public API,
so ``click.group``/``click.option``/... are unchanged — only help rendering
changes. ``rich-click`` does not provide ``click.shell_completion`` /
``click.testing``; import those from ``click`` directly.
"""

from __future__ import annotations

try:
    import rich_click as click  # type: ignore[no-redef]

    HAVE_RICH_CLICK = True
    RICH_CLICK_VERSION = getattr(click, "__version__", None)
except ImportError:  # pragma: no cover - exercised in a venv without the extra
    import click  # type: ignore[no-redef]

    HAVE_RICH_CLICK = False
    RICH_CLICK_VERSION = None

__all__ = ["click", "HAVE_RICH_CLICK", "RICH_CLICK_VERSION"]
