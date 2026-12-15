"""Per-machine job profiles for :mod:`ezpz.bench_fleet`.

Recipes capture what is needed to run ``ezpz benchmark`` on the four ALCF
machines we care about. They are defaults — every field is overridable on
the ``ezpz bench-fleet`` command line — but the defaults encode the
invocations verified on 2026-12-11/12:

* **aurora** / **sunspot**: ``module load frameworks/2026.1.0`` on top of
  which ``ezpz_setup_env`` builds a venv; ``CCL_OP_SYNC=1`` is required for
  XPU collectives (without it multi-rank runs can hang in ``xccl``).
* **aurora** (``debug``) and **polaris** (``debug``): ``debug`` caps walltime
  at 1h and nodes at 2, hence the profiles request exactly that.
* **polaris**: ``conda/2026-10-01`` (CUDA 13, torch 2.14, transformers 5.10).
  The default ``conda/2025-09-25`` module ships a transformers too old for
  the ``peft``/4-bit stack and breaks ``hf``/``hf_trainer``; always load the
  newer module first so ``ezpz_setup_env`` builds its venv on top of it.
  The ALCF-documented ``AWS Libfabric`` NCCL transport is enabled explicitly:
  without it, multi-node jobs fall back to sockets and FSDP/ViT step times
  are 3-4x slower (see bench-fleet issue #343).
* **sirius**: ``ezpz_setup_env`` already selects ``conda/2026-10-09`` (the
  CUDA-13 build); no extra pinning needed.

The wheel produced from the current checkout is force-reinstalled (with
``--no-deps``) after ``ezpz_setup_env`` so the job exercises the working
tree, not the released ``ezpz-ai`` that ``ezpz_setup_env`` pulls from PyPI.
Dependencies are resolved once by ``ezpz_setup_env``; we do not want to
re-resolve them (and risk pulling a different torch) on top of the ALCF
stack.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

#: Machines supported by ``ezpz bench-fleet``.
FLEET_HOSTS: tuple[str, ...] = ("aurora", "sunspot", "polaris", "sirius")

# Token replaced with the wheel filename by ``render_setup_script``. Not a
# .format() placeholder on purpose: the payload is shell with lots of braces.
WHEEL_TOKEN = "@WHEEL@"

_PROXY = """\
export http_proxy="${http_proxy:-http://proxy.alcf.anl.gov:3128}"
export https_proxy="${https_proxy:-http://proxy.alcf.anl.gov:3128}"
export no_proxy="${no_proxy:-localhost,127.0.0.1,*.alcf.anl.gov,*.anl.gov}"
"""

_LMOD = """\
# Make `module` available in non-interactive shells.
if ! type module >/dev/null 2>&1; then
  # Lmod init references unset vars under `set -u`; relax nounset while sourcing.
  _had_u=0; case "$-" in *u*) _had_u=1 ;; esac; set +u
  for _rc in /etc/profile.d/lmod.sh /etc/profile.d/z00_lmod.sh \\
             /opt/cray/pe/lmod/lmod/init/bash /usr/share/lmod/lmod/init/bash; do
    if [ -f "$_rc" ]; then . "$_rc"; break; fi
  done
  [ "$_had_u" = 1 ] && set -u
  unset _had_u _rc
fi
"""

_UV_INSTALL = f"""\
mkdir -p "$WORKDIR/dist"
if command -v uv >/dev/null 2>&1; then
  uv pip install --no-deps --force-reinstall "$WORKDIR/dist/{WHEEL_TOKEN}"
else
  python -m pip install --no-deps --force-reinstall "$WORKDIR/dist/{WHEEL_TOKEN}"
fi
python -c "import ezpz; print('[bench-fleet] ezpz', ezpz.__version__, 'from', ezpz.__file__)"
"""

_XPU_SETUP = (
    _PROXY
    + _LMOD
    + """\
module load "${EZPZ_FRAMEWORKS_MODULE:-frameworks/2026.1.0}"
export CCL_OP_SYNC="${CCL_OP_SYNC:-1}"
source <(curl -fsSL https://ezpz.cool/utils.sh) && ezpz_setup_env
"""
    + _UV_INSTALL
)

_POLARIS_SETUP = (
    _PROXY
    + _LMOD
    + """\
module use /soft/modulefiles
module load conda/2026-10-01
source /soft/applications/conda/2026-10-01/mconda3/etc/profile.d/conda.sh
conda activate base
# CONDA_PREFIX is now set, so ezpz_setup_env builds its venv on top of this
# conda instead of falling back to the default (and broken) 2025-09-25.
source <(curl -fsSL https://ezpz.cool/utils.sh) && ezpz_setup_env

# ALCF-recommended NCCL transport for Polaris. The conda module does not
# select the AWS OFI plugin, so without these exports NCCL silently falls
# back to sockets (3-4x slower for FSDP/ViT across nodes; see #343).
# https://docs.alcf.anl.gov/polaris/applications-and-libraries/libraries/nccl/
_ofi_root=/soft/libraries/aws-ofi-nccl/v1.9.1-aws
_libfabric_root=/opt/cray/libfabric/2.3.1
if [ -z "${NCCL_NET:-}" ] || [ "${NCCL_NET}" = "AWS Libfabric" ]; then
  if [ ! -d "${_ofi_root}/lib" ] || [ ! -d "${_libfabric_root}/lib64" ]; then
    echo "bench-fleet: AWS OFI NCCL plugin or libfabric not found" >&2
    echo "  plugin: ${_ofi_root}/lib" >&2
    echo "  libfabric: ${_libfabric_root}/lib64" >&2
    return 1
  fi
  export NCCL_NET="AWS Libfabric"
  # libnccl-net.so needs libfabric.so.1, which is not on the default loader
  # path even though the plugin's own .la file names /opt/cray/libfabric.
  export LD_LIBRARY_PATH="${_ofi_root}/lib:/soft/libraries/hwloc/lib:${_libfabric_root}/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
  export FI_CXI_DISABLE_HOST_REGISTER="${FI_CXI_DISABLE_HOST_REGISTER:-1}"
  export FI_MR_CACHE_MONITOR="${FI_MR_CACHE_MONITOR:-userfaultfd}"
  export FI_CXI_DEFAULT_CQ_SIZE="${FI_CXI_DEFAULT_CQ_SIZE:-131072}"
else
  # An explicit non-OFI NCCL_NET (e.g. Socket) must also keep the plugin
  # off LD_LIBRARY_PATH, or the selection can still load it.
  echo "bench-fleet: honoring NCCL_NET=${NCCL_NET}; not adding AWS OFI paths"
fi
export NCCL_NET_GDR_LEVEL="${NCCL_NET_GDR_LEVEL:-PHB}"
export NCCL_CROSS_NIC="${NCCL_CROSS_NIC:-1}"
export NCCL_COLLNET_ENABLE="${NCCL_COLLNET_ENABLE:-1}"
unset _ofi_root _libfabric_root
"""
    + _UV_INSTALL
)

_SIRIUS_SETUP = (
    _PROXY
    + _LMOD
    + """\
# ezpz_setup_env picks conda/2026-10-09 (CUDA 13) on Sirius.
source <(curl -fsSL https://ezpz.cool/utils.sh) && ezpz_setup_env
"""
    + _UV_INSTALL
)


@dataclass(frozen=True)
class HostProfile:
    """Everything needed to submit the benchmark on one machine.

    Attributes:
        host: SSH host alias.
        account: PBS project account.
        queue: PBS queue.
        nodes: Nodes to request (``select=<nodes>``).
        walltime: PBS walltime.
        filesystems: PBS ``filesystems=`` value.
        setup_script: Shell body executed on the compute node before the
            benchmark. ``@WHEEL@`` is replaced with the wheel filename.
        job_name: PBS job name (kept short: PBS truncates at 15 chars).
        env: Extra exports injected into the job script.
        notes: One-liner shown by ``bench-fleet hosts``.
        workdir_root: Remote parent for ``bench-<run-id>`` directories.
    """

    host: str
    account: str
    queue: str
    nodes: int
    walltime: str
    filesystems: str
    setup_script: str
    job_name: str = "ezpz-bench"
    env: dict[str, str] = field(default_factory=dict)
    notes: str = ""
    workdir_root: str = "$HOME"

    def with_overrides(self, **kwargs: Any) -> "HostProfile":
        return replace(
            self, **{k: v for k, v in kwargs.items() if v is not None}
        )


_PROFILES: dict[str, HostProfile] = {
    "aurora": HostProfile(
        host="aurora",
        account="AuroraGPT",
        queue="debug",
        nodes=2,
        walltime="01:00:00",
        filesystems="flare:home",
        setup_script=_XPU_SETUP,
        notes="XPU; frameworks/2026.1.0; CCL_OP_SYNC=1; flare:home",
        workdir_root="/lus/flare/projects/AuroraGPT/foremans/scratch",
    ),
    "sunspot": HostProfile(
        host="sunspot",
        account="datascience",
        queue="workq",
        nodes=2,
        walltime="02:00:00",
        filesystems="tegu:home",
        setup_script=_XPU_SETUP,
        notes="XPU; frameworks/2026.1.0; CCL_OP_SYNC=1; tegu:home",
        workdir_root="/lus/tegu/projects/datascience/foremans/scratch",
    ),
    "polaris": HostProfile(
        host="polaris",
        account="datascience",
        queue="debug",
        nodes=2,
        walltime="01:00:00",
        filesystems="eagle:home",
        setup_script=_POLARIS_SETUP,
        notes="A100; conda/2026-10-01; AWS OFI NCCL; eagle:home",
        workdir_root="/lus/eagle/projects/datascience/foremans/scratch",
    ),
    "sirius": HostProfile(
        host="sirius",
        account="datascience",
        queue="workq",
        nodes=1,
        walltime="02:00:00",
        filesystems="home",
        setup_script=_SIRIUS_SETUP,
        notes="CUDA 13; ezpz_setup_env picks conda/2026-10-09; home",
        workdir_root="/home/foremans",
    ),
}


def get_profile(host: str, **overrides: Any) -> HostProfile:
    """Return the profile for *host* (case-insensitive) with overrides applied."""
    key = host.strip().lower()
    try:
        profile = _PROFILES[key]
    except KeyError:
        known = ", ".join(FLEET_HOSTS)
        raise KeyError(
            f"unknown host {host!r}; known hosts: {known}"
        ) from None
    return profile.with_overrides(**overrides)


def list_profiles() -> list[HostProfile]:
    """Return all known profiles in canonical order."""
    return [_PROFILES[h] for h in FLEET_HOSTS]
