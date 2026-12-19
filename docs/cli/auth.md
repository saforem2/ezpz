# 🔐 `ezpz auth`

Check or establish the authentication ezpz uses for remote machines. ezpz
talks to ALCF machines over SSH (`qsub`, `qstat`, `scp`) and, on Aurora,
Polaris and Crux, over the ALCF IRI API. Both need to be authenticated; this
command makes that state visible and recoverable.

Output is rendered as a rich table on a TTY; when piped (or `EZPZ_NO_RICH=1` is
set) you get the plain, greppable format shown below.

```bash
# Probe every host ezpz knows about (SSH + IRI). No prompting, safe for scripts.
ezpz auth check

# Probe one host (or several)
ezpz auth check sirius polaris

# Machine-readable output
ezpz auth check --json

# Authenticate interactively (prompts on your terminal)
ezpz auth login sirius
ezpz auth sirius            # shorthand for `ezpz auth login sirius`
```

## `ezpz auth check`

Runs a non-interactive probe per host:

- **SSH**: `ssh -o BatchMode=yes -o ConnectTimeout=N <host> true`. `BatchMode`
  disables any prompting, so a missing credential shows up as a failure
  instead of hanging on a password prompt.
- **IRI** (Aurora, Polaris, Crux only): an authenticated call to the IRI API
  (resource resolution) — not merely the presence of a token. Sunspot and
  Perlmutter report `iri=n/a` because IRI does not serve them.

Exit status is `0` only if every probed host is usable via at least one
backend (SSH or IRI); otherwise `1`. Output columns report which backend
worked, or the SSH/IRI error for the failures.

**IRI is preferred** on hosts that serve it (Aurora, Polaris, Crux), matching
`ezpz submit` and `ezpz cancel` use IRI first (falling back to SSH when IRI can't be reached/delivered). `ezpz status` still prefers SSH for full PBS/qstat fidelity (nodes, walltime, exec hosts) and falls back to IRI. Logs and file fetches are SSH-only today: IRI filesystem operations are async (you poll a task id), so `fetch`/`logs`/`bench-fleet` keep SSH.
`via` therefore names IRI whenever it answers, even if SSH is also up — but
SSH is still required for job logs, `scp`, and `bench-fleet`’s file transfer,
so a host reported `via iri` with a broken SSH leg can submit/query jobs but
cannot fetch output. Sunspot, Perlmutter, Frontier and Sophia are SSH-only.

`--timeout` bounds only the SSH connect (default 10s). The IRI probe uses the
`alcf-tokens` CLI with its own (longer, ~60s) internal timeout, so `ezpz auth
check --timeout 5` can still block for a minute or two on a host whose
token is missing or stale.

```console
$ ezpz auth check aurora sunspot polaris sirius
aurora      OK    via iri  (iri=ok, ssh=ok)
sunspot     OK    via ssh  (iri=n/a, ssh=ok)
polaris     OK    via iri  (iri=ok, ssh=ok)
sirius      ERROR iri=n/a | ssh: Permission denied (publickey,password).

1/4 unreachable: sirius
run `ezpz auth login <host>` to authenticate interactively
```

`ezpz auth check` with no arguments probes every known host (all of
`aurora`, `sunspot`, `polaris`, `crux`, `sirius`, `sophia`, `perlmutter`,
`frontier`), so the summary line counts all of them.

`--json` emits `[{host, ok, backend, ssh: {ok, detail}, iri: {status, detail}}, ...]`
with the same exit-code contract.

## `ezpz auth login`

For hosts where the probe fails, this:

1. **IRI-capable hosts without a usable token**: launches
   `alcf-tokens login iri` (or `uvx alcf-tokens login iri`) with your
   terminal attached, so you can complete the Globus login flow.
   `ALCF_IRI_TOKEN` is honored instead of running the login flow if you
   already have a token.
2. **SSH**: runs `ssh -tt <host> true` with your terminal attached. Enter the
   password / one-time code when prompted — including extra prompts for jump
   hosts (e.g. `sirius` prompts for Polaris first, then Sirius).
3. Re-probes non-interactively and reports success or failure.

Credentials are never read, stored, or forwarded by ezpz; the login flow is
the site's own `ssh` / `alcf-tokens` prompt.

!!! note "Why this is separate from the actual job commands"
    `ezpz submit`, `ezpz bench-fleet`, etc. open SSH non-interactively.
    Establishing authentication here means those commands never block on a
    hidden password prompt mid-run. With `ControlMaster`/`ControlPersist`
    (the ALCF default in `~/.ssh/config`), a single successful login covers
    all subsequent commands until the master connection expires.

!!! tip "Persistent sessions"
    Add to `~/.ssh/config` so one password covers many commands:

    ```sshconfig
    Host aurora polaris sunspot sirius
        ControlMaster auto
        ControlPath ~/.ssh/sockets/%r@%h-%p
        ControlPersist 8h
    ```
