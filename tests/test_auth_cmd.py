"""Tests for ``ezpz auth`` (check/login) — no network or ssh required."""

from __future__ import annotations

from click.testing import CliRunner

import ezpz.authcheck as authcheck
from ezpz.authcheck import HostStatus
from ezpz.cli import main


def _status(host, *, ssh_ok=True, iri="unavailable", ssh_detail="ok", iri_detail=""):
    return HostStatus(host=host, ssh_ok=ssh_ok, ssh_detail=ssh_detail, iri=iri, iri_detail=iri_detail)


def test_probe_hosts_preserves_input_order(monkeypatch):
    monkeypatch.setattr(authcheck, "probe_host", lambda h, timeout=10: _status(h))
    out = authcheck.probe_hosts(["b", "a", "c"])
    assert [s.host for s in out] == ["b", "a", "c"]


def test_known_hosts_unique_and_includes_irrelevant_machines():
    hosts = authcheck.known_hosts()
    assert "aurora" in hosts and "perlmutter" in hosts and "sirius" in hosts
    assert len(hosts) == len(set(hosts))


def test_check_exit_nonzero_when_any_host_fails(monkeypatch):
    monkeypatch.setattr(
        authcheck,
        "probe_hosts",
        lambda hosts, timeout=10: [_status(h, ssh_ok=(h != "sirius")) for h in hosts],
    )
    result = CliRunner().invoke(main, ["auth", "check", "aurora", "sirius"])
    assert result.exit_code == 1
    assert "sirius" in result.output
    assert "OK" in result.output


def test_check_exit_zero_when_all_ok(monkeypatch):
    monkeypatch.setattr(authcheck, "probe_hosts", lambda hosts, timeout=10: [_status(h) for h in hosts])
    result = CliRunner().invoke(main, ["auth", "check", "aurora", "sunspot"])
    assert result.exit_code == 0, result.output


def test_check_json_output_and_exit_code(monkeypatch):
    monkeypatch.setattr(
        authcheck,
        "probe_hosts",
        lambda hosts, timeout=10: [_status("sirius", ssh_ok=False, ssh_detail="timeout")],
    )
    result = CliRunner().invoke(main, ["auth", "check", "--json", "sirius"])
    assert result.exit_code == 1
    import json

    payload = json.loads(result.output)
    assert payload == [
        {
            "host": "sirius",
            "ok": False,
            "backend": "none",
            "ssh": {"ok": False, "detail": "timeout"},
            "iri": {"status": "unavailable", "detail": ""},
        }
    ]


def test_iri_only_host_counts_as_ok(monkeypatch):
    monkeypatch.setattr(
        authcheck,
        "probe_hosts",
        lambda hosts, timeout=10: [
            _status("aurora", ssh_ok=False, ssh_detail="nope", iri="ok")
        ],
    )
    result = CliRunner().invoke(main, ["auth", "check", "aurora"])
    assert result.exit_code == 0
    assert "via iri" in result.output


def test_bare_host_dispatches_to_login(monkeypatch):
    calls = []
    monkeypatch.setattr(
        authcheck,
        "probe_host",
        lambda h, timeout=10: _status(h, ssh_ok=False, ssh_detail="closed", iri="unavailable"),
    )
    monkeypatch.setattr(authcheck, "login", lambda h, timeout=10: calls.append(h) or 0)
    result = CliRunner().invoke(main, ["auth", "sirius"])
    assert result.exit_code == 0, result.output
    assert calls == ["sirius"]


def test_login_refuses_without_tty(monkeypatch, capsys):
    monkeypatch.setattr("os.isatty", lambda fd: False)
    rc = authcheck.login("sirius")
    assert rc == 1


def test_login_runs_interactive_ssh_after_iri_failure(monkeypatch, capsys):
    monkeypatch.setattr("os.isatty", lambda fd: True)
    calls = []
    states = iter([
        _status("aurora", ssh_ok=False, ssh_detail="prompt", iri="error"),  # IRI pre-check
        _status("aurora", ssh_ok=True, ssh_detail="ok", iri="error"),       # post-login probe
    ])

    monkeypatch.setattr(authcheck, "probe_host", lambda h, timeout=10: next(states))

    def fake_call(argv):
        calls.append(argv)
        return 0

    monkeypatch.setattr(authcheck.subprocess, "call", fake_call)
    # aurora => has_iri_backend True; alcf-tokens missing -> warn, then ssh
    monkeypatch.setattr(authcheck.shutil, "which", lambda name: None)
    rc = authcheck.login("aurora", timeout=1)
    assert rc == 0
    assert any("ssh" in " ".join(map(str, c)) for c in calls)


def test_login_reports_when_still_unable(monkeypatch, capsys):
    monkeypatch.setattr("os.isatty", lambda fd: True)
    monkeypatch.setattr(
        authcheck, "probe_host",
        lambda h, timeout=10: _status(h, ssh_ok=False, ssh_detail="no", iri="error"),
    )
    monkeypatch.setattr(authcheck.subprocess, "call", lambda argv: 0)
    monkeypatch.setattr(authcheck.shutil, "which", lambda name: None)
    assert authcheck.login("aurora", timeout=1) == 1


def test_login_accepts_iri_when_ssh_still_fails(monkeypatch, capsys):
    """Successful alcf-tokens login should count even if ssh never comes up."""
    monkeypatch.setattr("os.isatty", lambda fd: True)
    # Pre-login probe: iri broken, ssh broken. Post-token re-probe: iri ok.
    states = iter([
        _status("aurora", ssh_ok=False, ssh_detail="prompt", iri="no-token"),
        _status("aurora", ssh_ok=False, ssh_detail="still down", iri="ok"),
    ])
    monkeypatch.setattr(authcheck, "probe_host", lambda h, timeout=10: next(states, _status(h, ssh_ok=False, iri="ok")))
    monkeypatch.setattr(authcheck, "_probe_iri", lambda host: ("ok", "api reachable, resource resolved"))
    monkeypatch.setattr(
        authcheck.shutil, "which",
        lambda name: "/usr/local/bin/alcf-tokens" if name == "alcf-tokens" else None,
    )
    monkeypatch.setattr(authcheck.subprocess, "call", lambda argv: 0)
    rc = authcheck.login("aurora", timeout=1)
    assert rc == 0
    assert "IRI authentication succeeded" in capsys.readouterr().out


def test_login_iri_only_when_ssh_fails_after_token_login(monkeypatch, capsys):
    """IRI ok but ssh prompt fails afterwards: still authenticated."""
    monkeypatch.setattr("os.isatty", lambda fd: True)
    monkeypatch.setattr(
        authcheck, "probe_host",
        lambda h, timeout=10: _status(h, ssh_ok=False, ssh_detail="refused", iri="no-token"),
    )
    monkeypatch.setattr(authcheck, "_probe_iri", lambda host: ("ok", "api reachable"))
    monkeypatch.setattr(
        authcheck.shutil, "which",
        lambda name: "/usr/local/bin/alcf-tokens" if name == "alcf-tokens" else None,
    )
    monkeypatch.setattr(authcheck.subprocess, "call", lambda argv: 255 if "ssh" in argv else 0)
    assert authcheck.login("aurora", timeout=1) == 0
