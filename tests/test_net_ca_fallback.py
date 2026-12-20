"""CA-bundle fallback for the macOS framework Python cert gap.

python.org framework builds point OpenSSL at a ``cert.pem`` that often does
not exist. The shared helper must retry once against the platform bundle in
that case and leave every other failure alone.
"""

from __future__ import annotations

import ssl
import urllib.error
import urllib.request

import pytest

import ezpz._net as net


class _Resp:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _load_platform_bundle() -> bytes:
    for candidate in ("/etc/ssl/cert.pem", "/private/etc/ssl/cert.pem"):
        try:
            with open(candidate, "rb") as fh:
                return fh.read()
        except OSError:
            continue
    pytest.skip("no platform CA bundle available")


def _ssl_urlerror() -> urllib.error.URLError:
    return urllib.error.URLError(
        ssl.SSLError(1, "certificate verify failed: unable to get local issuer certificate")
    )


def test_fallback_retries_with_platform_bundle(monkeypatch, tmp_path):
    calls = []

    def fake_urlopen(request, timeout=None, context=None):
        calls.append(context)
        if len(calls) == 1:
            raise _ssl_urlerror()
        return _Resp()

    bundle = tmp_path / "cert.pem"
    bundle.write_bytes(_load_platform_bundle())
    monkeypatch.setattr(net, "_CA_CANDIDATES", (str(bundle),))
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    with net.urlopen("https://example.invalid", timeout=5):
        pass

    assert len(calls) == 2
    assert calls[0] is None  # default context first
    assert isinstance(calls[1], ssl.SSLContext)


def test_non_ssl_errors_are_not_retried(monkeypatch):
    calls = []

    def fake_urlopen(request, timeout=None, context=None):
        calls.append(context)
        raise urllib.error.URLError("name resolution failed")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    with pytest.raises(urllib.error.URLError):
        net.urlopen("https://example.invalid", timeout=5)
    assert len(calls) == 1


def test_missing_bundle_reraises_original_ssl_error(monkeypatch):
    def fake_urlopen(request, timeout=None, context=None):
        raise _ssl_urlerror()

    monkeypatch.setattr(net, "_CA_CANDIDATES", ("/nonexistent/cert.pem",))
    monkeypatch.setattr(net, "_fallback_context", lambda: None)
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    with pytest.raises(urllib.error.URLError):
        net.urlopen("https://example.invalid", timeout=5)
