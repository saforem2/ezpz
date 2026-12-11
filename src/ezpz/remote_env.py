"""Remote env setup templates for ezpz submit --remote.

Two modes:
- If --workdir is given, use it directly (user controls).
- If not given, use shared FS under PBS_O_WORKDIR/SLURM_SUBMIT_DIR/$HOME
  (NOT /tmp — node-local would shard output and require yeet).
"""

import shlex
from pathlib import Path


REMOTE_PROLOG = """\
# ── ALCF proxies (login + compute nodes) ──
export http_proxy="http://proxy.alcf.anl.gov:3128"
export https_proxy="http://proxy.alcf.anl.gov:3128"
export HTTP_PROXY="$http_proxy"
export HTTPS_PROXY="$https_proxy"
export no_proxy="localhost,127.0.0.1,*.alcf.anl.gov,*.anl.gov"
export NO_PROXY="$no_proxy"
"""

# When --workdir is not given, use a shared-fs path (NOT /tmp — node-local, would shard output).
# Require shared FS: flare/eagle/grand on ALCF, $SCRATCH on NERSC, /home fallback.
#
# The job id is truncated at the first '.', because PBS_JOBID is the fully
# qualified `<id>.<scheduler-host>` (e.g. `9187725.aurora-pbs-0001.hostmgmt.cm.aurora.alcf.anl.gov`,
# ~60 chars). Deep workdirs push the per-rank AF_UNIX
# `multiprocessing` resource-sharer socket
# (`<tmpdir>/pymp-XXXXXXXX/listener-XXXXXXXX`, ~33 chars on top of TMPDIR)
# over Linux's 107-byte sun_path limit, killing every rank with
# "OSError: AF_UNIX path too long" the moment a tensor is handed to a
# multiprocessing.Queue (observed on Aurora, job 9187725).
#
# Keep TMPDIR short and shared across ranks: prefer an explicit EZPZ_TMPDIR,
# then the (short) workdir itself, then $HOME/.ezpz/tmp.
_SHARED_TMPDIR = (
    'if [ -n "${EZPZ_TMPDIR:-}" ]; then export TMPDIR="$EZPZ_TMPDIR"; '
    'elif [ ${#PWD} -le 64 ]; then export TMPDIR="$PWD"; '
    'else TMPDIR="$HOME/.ezpz/tmp"; mkdir -p "$TMPDIR" && export TMPDIR; fi'
)

REMOTE_WORKDIR_AUTO = (
    # Strip the scheduler's domain suffix: `12345.aurora-pbs-0001...` -> `12345`,
    # `12345[3].host` -> `12345[3]` (array element index preserved).
    '_EZPZ_JOBID="${PBS_JOBID:-${SLURM_JOB_ID:-$$}}"; '
    '_EZPZ_JOBID="${_EZPZ_JOBID%%.*}"; '
    'WORKDIR="${PBS_O_WORKDIR:-${SLURM_SUBMIT_DIR:-$HOME}}/'
    'ezpz-${_EZPZ_JOBID}"; '
    'mkdir -p "$WORKDIR" && cd "$WORKDIR" || exit 1; '
    + _SHARED_TMPDIR
)

REMOTE_ENV_SETUP = """\
# ── ezpz environment (self-bootstrapping) ──
source <(curl -fsSL https://ezpz.cool/utils.sh) && ezpz_setup_env
# Install ezpz into the venv that ``ezpz_setup_env`` just created/active.
# ``command -v ezpz`` would hit a stale ``~/.local/bin/ezpz`` on the login
# node; ``import ezpz`` would hit an ancient base-conda install — neither
# proves the venv has it. Check the venv's python directly.
if ! python3 -c "import ezpz" 2>/dev/null || ! command -v ezpz >/dev/null 2>&1 || \
   ! python3 -c "import importlib.metadata as m; m.version('ezpz-ai')" 2>/dev/null; then
  echo "[ezpz] ezpz-ai not found in active env — installing..." >&2
  # Drop the pre-rename git install first so it cannot shadow ezpz-ai.
  # Only if it looks like ours (direct_url / project URLs); otherwise leave it alone.
  python3 - <<'EOF' || true
import importlib.metadata as m, subprocess, sys
try:
    d = m.distribution("ezpz")
except m.PackageNotFoundError:
    sys.exit(0)
try:
    direct = d.read_text("direct_url.json") or ""
except Exception:
    direct = ""
urls = " ".join(d.metadata.get_all("Project-URL") or []) + " " + (d.metadata.get("Home-page") or "")
if "saforem2/ezpz" in direct or "saforem2/ezpz" in urls:
    subprocess.call([sys.executable, "-m", "pip", "uninstall", "-y", "ezpz"])
EOF
  uv pip install --upgrade ezpz-ai || \
  python3 -m pip install --no-cache --upgrade "ezpz-ai"
fi
python3 -c "import ezpz; print(f'[ezpz] {ezpz.__version__} ready')" >&2
# Note: WORKDIR is on shared FS — no yeet needed. Only use /tmp + yeet for
# scale-sensitive runs where shared-FS I/O is the bottleneck (explicit opt-in).
"""


def _strict_setup(commands: list[str]) -> str:
    """Fail on setup errors while preserving the payload's errexit policy."""
    return "\n".join(
        [
            "_EZPZ_RESTORE_ERREXIT=0",
            "case $- in *e*) _EZPZ_RESTORE_ERREXIT=1 ;; esac",
            "set -e",
            *commands,
            "if [[ $_EZPZ_RESTORE_ERREXIT == 0 ]]; then set +e; fi",
        ]
    )


def _tarball_relocate() -> str:
    """Return shell that repairs an extracted env's recorded prefix.

    conda-pack archives ship ``bin/conda-unpack``, which rewrites every
    prefix reference; run it with the env's own interpreter. Otherwise run
    :mod:`ezpz.venv_relocate` (embedded as source, since ezpz need not be
    installed in the archive) with the extracted venv's interpreter, which
    works before activation because it only needs ``pyvenv.cfg`` beside it
    and the base interpreter named by ``home``. If no interpreter runs,
    leave the env untouched: the activation check below still refuses a
    venv that selects its old prefix.

    Returns:
        Shell commands that expect ``$_EZPZ_ENV`` to be the resolved prefix.
    """
    source = (Path(__file__).with_name("venv_relocate.py")).read_text()
    return f"""\
_EZPZ_RELOC_PY=""
for _EZPZ_CANDIDATE in "$_EZPZ_ENV/bin/python3" "$_EZPZ_ENV/bin/python"; do
    if [[ -x "$_EZPZ_CANDIDATE" ]] && "$_EZPZ_CANDIDATE" -I -S -c "" 2>/dev/null; then
        _EZPZ_RELOC_PY="$_EZPZ_CANDIDATE"
        break
    fi
done
if [[ -f "$_EZPZ_ENV/bin/conda-unpack" ]]; then
    if [[ -n "$_EZPZ_RELOC_PY" ]]; then
        "$_EZPZ_RELOC_PY" "$_EZPZ_ENV/bin/conda-unpack"
    else
        echo "[ezpz] cannot run conda-unpack: no working python in $_EZPZ_ENV/bin" >&2
    fi
elif [[ -n "$_EZPZ_RELOC_PY" ]]; then
    "$_EZPZ_RELOC_PY" -I -S -c {shlex.quote(source)} "$_EZPZ_ENV" \\
        || echo "[ezpz] warning: could not relocate $_EZPZ_ENV" >&2
fi
"""


def build_env_setup(
    env_path: str | None = None,
    setup_script: str | None = None,
    *,
    require_ezpz: bool = False,
) -> str | None:
    """Return activation commands for an explicit target-side environment.

    Args:
        env_path: Environment directory on the machine running the job.
        setup_script: Target-side shell script, sourced before activation.
        require_ezpz: Require ezpz in the selected environment for launch.

    Returns:
        Shell commands, or ``None`` to retain automatic setup.

    Notes:
        When neither *env_path* nor *setup_script* is given but
        ``EZPZ_SETUP_ENV`` is set in the caller's environment, that value
        is used implicitly (file → ``source <path>``, otherwise inline
        shell). This keeps the ``--remote`` path consistent with the local
        ``submit()`` path, which reads the same variable via
        :func:`ezpz.submit.detect_env_setup`.
    """
    # Implicit fallback: the submitter's EZPZ_SETUP_ENV selects the
    # compute-side setup even for --remote. This is how a branch-tester
    # tells the compute node to install a specific ref, e.g.
    #   EZPZ_SETUP_ENV='source <(curl -fsSL https://ezpz.cool/utils.sh) && ezpz_setup_env && uv pip install "git+https://github.com/saforem2/ezpz@feat/foo[zephon]"'
    # must affect the remote script, not just local submits.
    if env_path is None and setup_script is None:
        import os

        if os.environ.get("EZPZ_SETUP_ENV"):
            from ezpz.submit import detect_env_setup

            return _strict_setup([detect_env_setup()])
        return None
    parts = []
    relocate_part: str | None = None
    if env_path is not None:
        # Tarball shorthand: --env /path/to/env.tar.gz extracts and
        # activates it (complements `ezpz tar-env` + `ezpz yeet`). Extract
        # next to the job's workdir, not /tmp: the batch script runs on the
        # head node only, so a node-local /tmp copy would be missing on
        # every other node's ranks. `tar -xf` auto-detects compression, so
        # plain .tar works too (GNU tar refuses `-z` on uncompressed input).
        if env_path.endswith((".tar.gz", ".tgz", ".tar")):
            tar_src = shlex.quote(env_path)
            parts.append(f"""\
_EZPZ_TAR={tar_src}
if [[ "$_EZPZ_TAR" != /* ]]; then _EZPZ_TAR="$PWD/$_EZPZ_TAR"; fi
_EZPZ_ENV="$PWD/.ezpz-env-${{PBS_JOBID:-${{SLURM_JOB_ID:-$$}}}}"
mkdir -p "$_EZPZ_ENV"
tar -xf "$_EZPZ_TAR" -C "$_EZPZ_ENV"
# Many tarballs contain a single top-level dir (e.g. .venv/) — descend into
# it, unless the root is already a prefix (has bin/). Count dot-entries too
# (`ls -1` would hide .venv).
_EZPZ_N=0
_EZPZ_ONE=""
for _EZPZ_F in "$_EZPZ_ENV"/* "$_EZPZ_ENV"/.[!.]* "$_EZPZ_ENV"/..?*; do
    [[ -e "$_EZPZ_F" ]] || continue
    _EZPZ_N=$((_EZPZ_N + 1))
    _EZPZ_ONE="$_EZPZ_F"
done
if [[ ! -d "$_EZPZ_ENV/bin" && $_EZPZ_N -eq 1 && -d "$_EZPZ_ONE" ]]; then
    _EZPZ_ENV="$_EZPZ_ONE"
fi
_EZPZ_ENV="$(cd "$_EZPZ_ENV" && pwd -P)" || exit 1
""")
            # Relocate after --env-setup-script (appended below): it may
            # supply the modules or library paths the archived interpreter
            # needs just to start.
            relocate_part = _tarball_relocate()
        else:
            parts.append(f"""\
_EZPZ_ENV={shlex.quote(env_path)}
if [[ "$_EZPZ_ENV" != /* ]]; then _EZPZ_ENV="$PWD/$_EZPZ_ENV"; fi
""")
    if setup_script is not None:
        # A bare `source setup.sh` searches PATH before the current directory.
        # Force target-workdir-relative lookup, even for a bare filename.
        script_path = (
            setup_script
            if setup_script.startswith("/")
            else f"./{setup_script}"
        )
        parts.append(f"source {shlex.quote(script_path)}")
    if relocate_part is not None:
        parts.append(relocate_part)
    if env_path is None:
        return _strict_setup(parts) if parts else None
    parts.append("""\
_EZPZ_PYTHON=""
if [[ -f "$_EZPZ_ENV" && -x "$_EZPZ_ENV" && "${_EZPZ_ENV##*/}" =~ ^python([0-9]+([.][0-9]+)*)?[td]?$ ]]; then
    _EZPZ_PYTHON="$_EZPZ_ENV"
    _EZPZ_ENV="$(dirname "$(dirname "$_EZPZ_ENV")")"
else
    for _EZPZ_CANDIDATE in "$_EZPZ_ENV/bin/python3" "$_EZPZ_ENV/bin/python" "$_EZPZ_ENV"/bin/python[0-9]*; do
        if [[ -f "$_EZPZ_CANDIDATE" && -x "$_EZPZ_CANDIDATE" && "${_EZPZ_CANDIDATE##*/}" =~ ^python([0-9]+([.][0-9]+)*)?[td]?$ ]]; then
            _EZPZ_PYTHON="$_EZPZ_CANDIDATE"
            break
        fi
    done
fi
if [[ -z "$_EZPZ_PYTHON" ]]; then
    echo "[ezpz] invalid --env: $_EZPZ_ENV (expected a Python prefix or executable; use --env-setup-script for shell scripts)" >&2
    exit 1
fi
_EZPZ_ENV="$(cd "$_EZPZ_ENV" && pwd -P)" || exit 1
if [[ -d "$_EZPZ_ENV/conda-meta" ]]; then
    if command -v conda >/dev/null 2>&1; then
        _EZPZ_CONDA_HOOK="$(conda shell.bash hook)" || exit 1
    elif [[ -x "${CONDA_EXE:-}" ]]; then
        _EZPZ_CONDA_HOOK="$("$CONDA_EXE" shell.bash hook)" || exit 1
    else
        echo "[ezpz] conda is unavailable; initialize it in --env-setup-script" >&2
        exit 1
    fi
    eval "$_EZPZ_CONDA_HOOK"
    conda activate "$_EZPZ_ENV"
elif [[ -f "$_EZPZ_ENV/bin/activate" ]]; then
    source "$_EZPZ_ENV/bin/activate"
    if [[ ! "${VIRTUAL_ENV:-}" -ef "$_EZPZ_ENV" ]]; then
        echo "[ezpz] --env activation selected another prefix; recreate or repair the moved environment" >&2
        exit 1
    fi
else
    unset VIRTUAL_ENV CONDA_PREFIX
fi
export PATH="$_EZPZ_ENV/bin:$PATH"
hash -r
""")
    if require_ezpz:
        parts.append("""\
if [[ ! -x "$_EZPZ_ENV/bin/ezpz" ]]; then
    echo "[ezpz] ezpz is missing from --env $_EZPZ_ENV; install it there before submitting" >&2
    exit 1
fi
""")
    return _strict_setup(parts)


def build_remote_env_setup(
    workdir: str | None = None,
    *,
    env_setup: str | None = None,
    alcf_proxies: bool = True,
) -> str:
    """Return setup commands, retaining the workdir for custom environments.

    Args:
        workdir: Explicit shared directory, or a scheduler-job-specific default.
        env_setup: Custom activation commands; ``None`` uses managed setup.
        alcf_proxies: Include the ALCF proxy settings only for ALCF targets.

    Returns:
        Shell commands for the generated remote script.
    """
    parts = [REMOTE_PROLOG] if alcf_proxies else []
    if workdir:
        parts.append(
            f'WORKDIR={shlex.quote(workdir)}; cd "$WORKDIR" || exit 1; '
            + _SHARED_TMPDIR
        )
    else:
        parts.append(REMOTE_WORKDIR_AUTO)
    parts.append(REMOTE_ENV_SETUP if env_setup is None else env_setup)
    return "\n".join(parts)
