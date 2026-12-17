"""Tests for the shared Polaris AWS OFI NCCL setup in utils.sh."""

from __future__ import annotations

import os
import shutil
import subprocess

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UTILS = os.path.join(ROOT, "src", "ezpz", "bin", "utils.sh")


def _find_bash() -> str | None:
    for cand in (shutil.which("bash"), "/opt/homebrew/bin/bash", "/bin/bash"):
        if not cand:
            continue
        try:
            proc = subprocess.run(
                [cand, "-c", "[[ ${BASH_VERSINFO[0]} -ge 4 ]]"],
                capture_output=True,
            )
        except OSError:
            continue
        if proc.returncode == 0:
            return cand
    return None


BASH = _find_bash()
requires_bash4 = pytest.mark.skipif(
    BASH is None, reason="no bash >= 4 available (utils.sh requires it)"
)


def _fake_ofi_tree(tmp_path):
    ofi = tmp_path / "ofi"
    libfabric = tmp_path / "libfabric"
    hwloc = tmp_path / "hwloc"
    for d in (ofi / "lib", libfabric / "lib64", hwloc / "lib"):
        d.mkdir(parents=True, exist_ok=True)
    (ofi / "lib" / "libnccl-net.so").touch()
    (libfabric / "lib64" / "libfabric.so.1").touch()
    return ofi, libfabric, hwloc


def _run_setup(tmp_path, script, extra_env=None):
    """Run *script* with a fake Polaris AWS OFI/libfabric/hwloc tree."""
    ofi, libfabric, hwloc = _fake_ofi_tree(tmp_path)
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": os.environ.get("HOME", "/tmp"),
        "SHELL": "/bin/bash",
        "EZPZ_UTILS_FILE": UTILS,
        "EZPZ_POLARIS_OFI_ROOT": str(ofi),
        "EZPZ_POLARIS_LIBFABRIC_ROOT": str(libfabric),
        "EZPZ_POLARIS_HWLOC_ROOT": str(hwloc),
    }
    if extra_env:
        env.update(extra_env)
    run = subprocess.run(
        [BASH, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    return run


@requires_bash4
def test_polaris_setup_enables_aws_ofi(tmp_path):
    run = _run_setup(
        tmp_path,
        """
source "$EZPZ_UTILS_FILE" >/dev/null 2>&1
ezpz_get_machine_name() { printf polaris; }
ezpz_setup_polaris_nccl
printf 'NCCL_NET=%s\n' "$NCCL_NET"
printf 'LD=%s\n' "$LD_LIBRARY_PATH"
""",
    )
    assert "NCCL_NET=AWS Libfabric" in run.stdout
    assert f"{tmp_path}/ofi/lib" in run.stdout
    assert f"{tmp_path}/libfabric/lib64" in run.stdout
    assert f"{tmp_path}/hwloc/lib" in run.stdout


@requires_bash4
def test_polaris_strict_fails_without_plugin(tmp_path):
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": os.environ.get("HOME", "/tmp"),
        "SHELL": "/bin/bash",
        "EZPZ_UTILS_FILE": UTILS,
        "EZPZ_POLARIS_OFI_ROOT": str(tmp_path / "missing-ofi"),
        "EZPZ_POLARIS_LIBFABRIC_ROOT": str(tmp_path / "missing-libfabric"),
        "EZPZ_POLARIS_HWLOC_ROOT": str(tmp_path / "missing-hwloc"),
    }
    script = """
source "$EZPZ_UTILS_FILE" >/dev/null 2>&1
ezpz_get_machine_name() { printf polaris; }
ezpz_setup_polaris_nccl --strict
"""
    run = subprocess.run(
        [BASH, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert run.returncode == 1
    assert "AWS OFI NCCL plugin" in run.stderr


@requires_bash4
def test_non_strict_missing_plugin_warns_and_continues(tmp_path):
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": os.environ.get("HOME", "/tmp"),
        "SHELL": "/bin/bash",
        "EZPZ_UTILS_FILE": UTILS,
        "EZPZ_POLARIS_OFI_ROOT": str(tmp_path / "missing-ofi"),
        "EZPZ_POLARIS_LIBFABRIC_ROOT": str(tmp_path / "missing-libfabric"),
        "EZPZ_POLARIS_HWLOC_ROOT": str(tmp_path / "missing-hwloc"),
    }
    script = """
source "$EZPZ_UTILS_FILE" >/dev/null 2>&1
ezpz_get_machine_name() { printf polaris; }
unset NCCL_NET
ezpz_setup_polaris_nccl
printf 'rc=%s\n' "$?"
"""
    run = subprocess.run(
        [BASH, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    assert "rc=0" in run.stdout


@requires_bash4
def test_socket_override_removes_plugin_and_skips_ofi_tuning(tmp_path):
    run = _run_setup(
        tmp_path,
        """
source "$EZPZ_UTILS_FILE" >/dev/null 2>&1
ezpz_get_machine_name() { printf polaris; }
export NCCL_NET=Socket
export LD_LIBRARY_PATH="$EZPZ_POLARIS_OFI_ROOT/lib:/usr/lib"
ezpz_setup_polaris_nccl
printf 'NCCL_NET=%s\n' "$NCCL_NET"
printf 'LD=%s\n' "$LD_LIBRARY_PATH"
printf 'GDR=%s\n' "${NCCL_NET_GDR_LEVEL-<unset>}"
""",
    )
    assert "NCCL_NET=Socket" in run.stdout
    assert f"{tmp_path}/ofi/lib" not in run.stdout
    assert "GDR=<unset>" in run.stdout


@requires_bash4
@pytest.mark.parametrize(
    ("initial_path", "expected"),
    [
        ("{ofi}/lib", ""),
        ("/usr/lib:{ofi}/lib", "/usr/lib"),
        ("/usr/lib:{ofi}/lib:/opt/lib", "/usr/lib:/opt/lib"),
    ],
)
def test_socket_override_removes_plugin_from_every_ld_position(
    tmp_path, initial_path, expected
):
    rendered = initial_path.format(ofi="$EZPZ_POLARIS_OFI_ROOT")
    script = f"""
source "$EZPZ_UTILS_FILE" >/dev/null 2>&1
ezpz_get_machine_name() {{ printf polaris; }}
export NCCL_NET=Socket
export LD_LIBRARY_PATH="{rendered}"
ezpz_setup_polaris_nccl >/dev/null 2>&1
printf 'LD=%s\n' "$LD_LIBRARY_PATH"
"""
    run = _run_setup(tmp_path, script)
    assert f"LD={expected}" in run.stdout


@requires_bash4
def test_strict_fails_when_plugin_file_is_missing(tmp_path):
    ofi, libfabric, hwloc = _fake_ofi_tree(tmp_path)
    (ofi / "lib" / "libnccl-net.so").unlink()
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": os.environ.get("HOME", "/tmp"),
        "SHELL": "/bin/bash",
        "EZPZ_UTILS_FILE": UTILS,
        "EZPZ_POLARIS_OFI_ROOT": str(ofi),
        "EZPZ_POLARIS_LIBFABRIC_ROOT": str(libfabric),
        "EZPZ_POLARIS_HWLOC_ROOT": str(hwloc),
    }
    script = """
source "$EZPZ_UTILS_FILE" >/dev/null 2>&1
ezpz_get_machine_name() { printf polaris; }
ezpz_setup_polaris_nccl --strict
"""
    run = subprocess.run(
        [BASH, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert run.returncode == 1
    assert "libnccl-net.so" in run.stderr


@requires_bash4
def test_socket_override_clears_only_helper_owned_tuning(tmp_path):
    run = _run_setup(
        tmp_path,
        """
source "$EZPZ_UTILS_FILE" >/dev/null 2>&1
ezpz_get_machine_name() { printf polaris; }
export NCCL_NET_GDR_LEVEL=user-value
ezpz_setup_polaris_nccl >/dev/null 2>&1
export NCCL_COLLNET_ENABLE=user-override
export NCCL_NET=Socket
ezpz_setup_polaris_nccl >/dev/null 2>&1
printf 'NCCL_NET=%s\n' "$NCCL_NET"
printf 'GDR=%s\n' "${NCCL_NET_GDR_LEVEL-<unset>}"
printf 'CROSS=%s\n' "${NCCL_CROSS_NIC-<unset>}"
printf 'COLLNET=%s\n' "${NCCL_COLLNET_ENABLE-<unset>}"
printf 'CQ=%s\n' "${FI_CXI_DEFAULT_CQ_SIZE-<unset>}"
""",
    )
    assert "NCCL_NET=Socket" in run.stdout
    # A value the user set before our first call must survive.
    assert "GDR=user-value" in run.stdout
    # Defaults supplied by the helper must not leak into the Socket run.
    assert "CROSS=<unset>" in run.stdout
    assert "CQ=<unset>" in run.stdout
    # A value the user changed after the OFI call is also preserved.
    assert "COLLNET=user-override" in run.stdout


@requires_bash4
def test_ezpz_setup_env_invokes_polaris_nccl(tmp_path):
    """The recommended setup entry point must not skip the NCCL fix."""
    run = _run_setup(
        tmp_path,
        """
source "$EZPZ_UTILS_FILE" >/dev/null 2>&1
ezpz_check_working_dir() { return 0; }
ezpz_setup_python() { return 0; }
ezpz_setup_job() { return 0; }
ezpz_setup_polaris_nccl() { printf 'OFI_CALLED\\n'; }
ezpz_setup_env
""",
    )
    assert "OFI_CALLED" in run.stdout
    combined = run.stdout + run.stderr
    assert combined.index("OFI_CALLED") < combined.index("ezpz_setup_env]")
    # The completion message must come after the OFI call, not before it.
    assert combined.count("Finished [ezpz_setup_env]") == 1


@requires_bash4
def test_non_polaris_is_untouched(tmp_path):
    run = _run_setup(
        tmp_path,
        """
source "$EZPZ_UTILS_FILE" >/dev/null 2>&1
ezpz_get_machine_name() { printf aurora; }
unset NCCL_NET
ezpz_setup_polaris_nccl
printf 'NCCL_NET=%s\n' "${NCCL_NET-<unset>}"
""",
    )
    assert "NCCL_NET=<unset>" in run.stdout
