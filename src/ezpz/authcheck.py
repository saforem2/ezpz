"""Authentication preflight for remote machines.

Two backends are probed, mirroring :mod:`ezpz.remote`:

``ssh``
    A cheap ``ssh -o BatchMode=yes <host> true`` round trip. This is what
    every non-interactive ezpz path uses, so if it fails here it will fail
    there too (unless :func:`login` is used to establish a ControlMaster).

``iri``
    ALCF's IRI API (Aurora, Polaris, Crux only). Verified with a real
    authenticated call (resolving the resource id for the host), not merely
    the presence of a token, so a stale/invalid token is reported.

Nothing in this module reads or stores passwords. :func:`login` runs the
user's own ``ssh``/``alcf-tokens`` with the terminal attached.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from typing import Sequence

_DEFAULT_TIMEOUT = 10


@dataclass
class HostStatus:
    host: str
    ssh_ok: bool
    ssh_detail: str = ""
    # "ok" | "unavailable" (not an IRI machine) | "no-token" | "error: ..."
    iri: str = "unavailable"
    iri_detail: str = ""

    @property
    def ok(self) -> bool:
        if self.ssh_ok:
            return True
        return self.iri == "ok"

    @property
    def backend(self) -> str:
        # IRI is the preferred backend on hosts that serve it (it carries
        # submit/status/cancel); SSH is the fallback and is still required
        # for logs/file transfer. Matches remote.py's auto policy.
        if self.iri == "ok":
            return "iri"
        if self.ssh_ok:
            return "ssh"
        return "none"


def _probe_ssh(host: str, timeout: int = _DEFAULT_TIMEOUT) -> tuple[bool, str]:
    ssh = shutil.which("ssh")
    if ssh is None:
        return False, "ssh not found on PATH"
    # Never prompt. Command-line `-o BatchMode=yes` only reaches the ssh process
    # we spawn; a ProxyJump/ProxyCommand spawns a *separate* ssh that ignores
    # it and would open /dev/tty for the jump host's password. Take the
    # controlling terminal away from the whole process tree and hard-disable
    # askpass so no branch can prompt.
    env = {**os.environ, "SSH_ASKPASS": "/bin/false", "SSH_ASKPASS_REQUIRE": "never"}
    try:
        proc = subprocess.run(
            [ssh, "-o", "BatchMode=yes", "-o", f"ConnectTimeout={timeout}",
             "-o", "NumberOfPasswordPrompts=0",
             host, "true"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout + 5,
            start_new_session=True,
            env=env,
        )
    except subprocess.TimeoutExpired:
        return False, f"timeout after {timeout + 5}s"
    except OSError as exc:
        return False, str(exc)
    if proc.returncode == 0:
        return True, "ok"
    detail = (proc.stderr or proc.stdout or "").strip().splitlines()
    return False, (detail[-1] if detail else f"exit {proc.returncode}")[:160]


def _probe_iri(host: str) -> tuple[str, str]:
    """Return (status, detail). Status is one of ok|unavailable|no-token|error."""
    from ezpz.remote import has_iri_backend

    if not has_iri_backend(host):
        return "unavailable", ""
    try:
        from ezpz import remote

        token = remote._iri_token()
    except Exception as exc:  # RemoteSubmitError (missing/invalid alcf-tokens)
        return "no-token", str(exc).splitlines()[0][:160]
    try:
        remote._resolve_resource_id(host.lower(), token)
    except Exception as exc:
        return "error", str(exc).splitlines()[0][:160]
    return "ok", "api reachable, resource resolved"


def probe_host(host: str, *, timeout: int = _DEFAULT_TIMEOUT) -> HostStatus:
    ok, detail = _probe_ssh(host, timeout)
    iri_status, iri_detail = _probe_iri(host)
    return HostStatus(
        host=host, ssh_ok=ok, ssh_detail=detail, iri=iri_status, iri_detail=iri_detail
    )


def probe_hosts(
    hosts: Sequence[str], *, timeout: int = _DEFAULT_TIMEOUT
) -> list[HostStatus]:
    """Probe hosts concurrently, preserving input order."""
    if not hosts:
        return []
    if len(hosts) == 1:
        return [probe_host(hosts[0], timeout=timeout)]
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=min(8, len(hosts))) as pool:
        futures = [pool.submit(probe_host, h, timeout=timeout) for h in hosts]
        return [f.result() for f in futures]


def _log(level: str, text: str) -> None:
    try:
        from ezpz.auth_render import message
    except Exception:
        print(f"[{level.upper()}] {text}", flush=True)
        return
    message(level, text)


def login(host: str, *, timeout: int = _DEFAULT_TIMEOUT) -> int:
    """Drive an *interactive* login for *host*. Returns 0 on success.

    Order: IRI token (only for IRI-capable hosts without one), then a plain
    interactive SSH round trip so the terminal prompts for the password /
    MFA. Never reads or stores credentials itself.
    """
    from ezpz.remote import has_iri_backend

    if not os.isatty(0):
        _log("error", "ezpz auth login needs an interactive terminal")
        return 1

    iri_ok = False
    if has_iri_backend(host):
        pre = probe_host(host, timeout=timeout)
        if pre.iri == "ok":
            iri_ok = True
        else:
            detail = f": {pre.iri_detail}" if pre.iri_detail else ""
            _log("info", f"IRI token not usable for {host} ({pre.iri}{detail}); trying alcf-tokens login iri")
            exe = shutil.which("alcf-tokens")
            uvx = None if exe else shutil.which("uvx")
            if exe:
                rc = subprocess.call([exe, "login", "iri"])
            elif uvx:
                rc = subprocess.call([uvx, "alcf-tokens", "login", "iri"])
            else:
                rc = None
                _log("warn", "alcf-tokens not found; install it or set ALCF_IRI_TOKEN")
            if rc not in (0, None):
                _log("warn", f"alcf-tokens exited {rc}; continuing with ssh")
            else:
                # Re-probe IRI: a successful login gives us a working backend
                # even if SSH is unavailable, so don't make SSH a hard gate.
                iri_ok = _probe_iri(host)[0] == "ok"
                if iri_ok:
                    _log("ok", f"{host}: IRI authentication succeeded")
                    return 0

    _log("info", f"opening an interactive ssh session to {host}")
    _log("info", "enter the password/one-time code when prompted")
    ssh = shutil.which("ssh")
    if ssh is None:
        _log("error", "ssh not found on PATH")
        return 1
    rc = subprocess.call([ssh, "-tt", host, "true"])
    if rc != 0:
        if iri_ok:
            _log("warn", f"ssh to {host} exited {rc}, but IRI authentication is available")
            return 0
        _log("error", f"ssh to {host} exited {rc}")
        return 1
    status = probe_host(host, timeout=timeout)
    if status.ok:
        _log("ok", f"{host}: authenticated via {status.backend}")
        if status.backend == "ssh":
            _log("info", "subsequent ezpz commands will reuse the ssh ControlMaster connection")
        return 0
    if iri_ok:
        _log("warn", f"{host}: ssh probe still fails ({status.ssh_detail}) but IRI authentication works")
        return 0
    _log("error", f"{host}: ssh login succeeded but a non-interactive probe still fails: {status.ssh_detail}")
    _log("info", "ezpz needs ControlMaster/ControlPersist in ~/.ssh/config for this host")
    _log("info", "e.g. `ControlMaster auto` + `ControlPath ~/.ssh/sockets/%r@%h-%p` + `ControlPersist yes`")
    return 1


def known_hosts() -> list[str]:
    from ezpz.remote import REMOTE_SCHEDULERS, IRI_MACHINES

    seen: list[str] = []
    for h in [*REMOTE_SCHEDULERS, *IRI_MACHINES]:
        if h not in seen:
            seen.append(h)
    return seen
