"""Locate or create a ``.tar.gz`` of the active Python environment.

Backs ``ezpz tar-env`` (and the legacy ``ezpz-tar-env`` script).
"""

from __future__ import annotations

import argparse
from typing import Optional, Sequence

import ezpz

logger = ezpz.get_logger(__name__)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse ``ezpz tar-env`` arguments.

    Args:
        argv: Argument list; ``None`` reads ``sys.argv[1:]``.

    Returns:
        The parsed namespace (``overwrite``, ``env_prefix``).
    """
    parser = argparse.ArgumentParser(
        prog="ezpz tar-env",
        description=(
            "Locate an existing .tar.gz of the active Python environment, "
            "or create one next to it."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-create the tarball even if one already exists.",
    )
    parser.add_argument(
        "--env-prefix",
        default=None,
        help=(
            "Environment to pack (default: detected from sys.executable)."
        ),
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run ``ezpz tar-env``.

    ``--help`` and invalid arguments exit through ``argparse`` before any
    tarball is located or created.

    Args:
        argv: Argument list; ``None`` reads ``sys.argv[1:]``.

    Returns:
        Process exit code (``0`` on success).
    """
    args = parse_args(argv)
    from ezpz.utils import check_for_tarball

    tarball_fp = check_for_tarball(
        env_prefix=args.env_prefix, overwrite=args.overwrite
    )
    logger.info(tarball_fp.as_posix())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
