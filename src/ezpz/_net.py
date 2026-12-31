"""Shared HTTPS helpers.

python.org framework builds (macOS) point OpenSSL at
``.../etc/openssl/cert.pem``, which does not exist until the user runs
"Install Certificates.command". In that situation any ``urlopen`` against a
normal CA-signed host fails with ``CERTIFICATE_VERIFY_FAILED`` even though the
machine has a perfectly good system bundle.

:func:`urlopen` falls back to the platform CA bundle (or certifi, if
installed) in that specific case instead of failing outright. All other
errors (HTTP status errors, DNS, timeouts, non-TLS SSL errors) propagate
unchanged.
"""

from __future__ import annotations

import os
import ssl
import urllib.error
import urllib.request
from typing import Any

# Platform CA bundle paths, in probe order. Also honour SSL_CERT_FILE via the
# default context (handled by OpenSSL/ssl itself when no explicit cafile is
# passed).
_CA_CANDIDATES = ("/etc/ssl/cert.pem", "/private/etc/ssl/cert.pem")


def _fallback_context() -> ssl.SSLContext | None:
    for candidate in _CA_CANDIDATES:
        if os.path.exists(candidate):
            return ssl.create_default_context(cafile=candidate)
    try:
        import certifi
    except ImportError:
        return None
    return ssl.create_default_context(cafile=certifi.where())


def urlopen(request: Any, timeout: float | None = None) -> Any:
    """``urllib.request.urlopen`` with a CA-bundle fallback.

    On ``CERTIFICATE_VERIFY_FAILED`` (missing CA file in python.org
    framework builds), retries once against the platform bundle. Any other
    error is raised unchanged.
    """
    try:
        return urllib.request.urlopen(request, timeout=timeout)
    except urllib.error.URLError as exc:
        reason = getattr(exc, "reason", None)
        if not isinstance(reason, ssl.SSLError):
            raise
        ctx = _fallback_context()
        if ctx is None:
            raise
        return urllib.request.urlopen(request, timeout=timeout, context=ctx)
