"""Tests for ``ezpz._envprobe`` and the ``ezpz fix`` command.

The probes must never raise, must work offline, and must be safe to
call in a venv that has no accelerator stack at all. The ``fix``
commands mutate the environment only behind explicit flags and only
inside a virtualenv — everything else is reported, not changed.
"""

from __future__ import annotations


import pytest
from click.testing import CliRunner

import ezpz._envprobe as probe
import ezpz.doctor as doctor
from ezpz.cli.fix_cmd import fix_cmd


@pytest.fixture
def runner():
    return CliRunner()


@pytest.fixture
def venv(tmp_path, monkeypatch):
    """A minimal fake venv with a lib/ and one site-packages."""
    root = tmp_path / "venv"
    sp = root / "lib" / "python3.12" / "site-packages"
    sp.mkdir(parents=True)
    (root / "lib").mkdir(exist_ok=True)
    monkeypatch.setenv("VIRTUAL_ENV", str(root))
    return root


# ── ld-library-path probe ─────────────────────────────────────────────


def test_ldpath_ok_without_venv(monkeypatch):
    monkeypatch.delenv("VIRTUAL_ENV", raising=False)
    monkeypatch.setattr(probe.sys, "prefix", "/usr")
    monkeypatch.setattr(probe.sys, "base_prefix", "/usr")
    result = probe.probe_ld_library_path({})
    assert result.status == "ok"
    assert "virtual environment" in result.message


def test_ldpath_ok_when_venv_has_no_runtime(venv, monkeypatch):
    monkeypatch.setenv("LD_LIBRARY_PATH", "/opt/oneapi/compiler/latest/lib")
    result = probe.probe_ld_library_path({"LD_LIBRARY_PATH": "/opt/oneapi/compiler/latest/lib"})
    assert result.status == "ok"
    assert "not applicable" in result.message


def test_ldpath_conflict_without_preload_reports_error(venv):
    (venv / "lib" / "libsycl.so.9").write_text("")
    stale = venv.parent / "stale"
    stale.mkdir()
    (stale / "libsycl.so.9").write_text("")

    def boom():
        raise ImportError("undefined symbol: urGraphGetIdExp, version LIBUR_LOADER_0.12")

    result = probe.probe_ld_library_path(
        {"LD_LIBRARY_PATH": str(stale)}, import_torch=boom
    )
    assert result.status == "error"
    assert "libsycl.so.9" in result.message or "urGraphGetIdExp" in result.message
    assert result.remedy and "ezpz fix ld-library-path" in result.remedy


def test_ldpath_conflict_with_plain_failure_is_warning(venv):
    (venv / "lib" / "libsycl.so.9").write_text("")
    stale = venv.parent / "stale"
    stale.mkdir()
    (stale / "libsycl.so.9").write_text("")

    def boom():
        raise RuntimeError("some other failure")

    result = probe.probe_ld_library_path(
        {"LD_LIBRARY_PATH": str(stale)}, import_torch=boom
    )
    assert result.status == "warning"


def test_ldpath_preload_installed_downgrades_to_ok(venv):
    (venv / "lib" / "libsycl.so.9").write_text("")
    stale = venv.parent / "stale"
    stale.mkdir()
    (stale / "libsycl.so.9").write_text("")
    sp = venv / "lib" / "python3.12" / "site-packages"
    (sp / "ezpz_torch_libpath_fix.pth").write_text("import _ezpz_torch_libpath_fix\n")
    result = probe.probe_ld_library_path({"LD_LIBRARY_PATH": str(stale)})
    assert result.status == "ok"
    assert "preload is installed" in result.message


# ── intel mpi ─────────────────────────────────────────────────────────


def test_intel_mpi_absent(monkeypatch):
    def fake_dist(name):
        raise probe.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(probe.metadata, "distribution", fake_dist)
    result = probe.probe_intel_mpi({})
    assert result.status == "ok"


def test_intel_mpi_present_without_reverse_deps(monkeypatch):
    class FakeDist:
        version = "2021.18.1"

    monkeypatch.setattr(probe.metadata, "distribution", lambda name: FakeDist())
    monkeypatch.setattr(probe, "intel_mpi_reverse_deps", lambda name="impi-rt": [])
    result = probe.probe_intel_mpi({})
    assert result.status == "warning"
    assert "no reverse dependencies" in result.message
    assert result.remedy is not None and "--force" not in result.remedy


def test_intel_mpi_present_with_reverse_deps_demands_force(monkeypatch):
    class FakeDist:
        version = "2021.18.1"

    monkeypatch.setattr(probe.metadata, "distribution", lambda name: FakeDist())
    monkeypatch.setattr(probe, "intel_mpi_reverse_deps", lambda name="impi-rt": ["oneccl"])
    result = probe.probe_intel_mpi({})
    assert result.status == "warning"
    assert "oneccl" in result.message
    assert result.remedy is not None and "--force" in result.remedy
    assert result.details["reverse_deps"] == ["oneccl"]


# ── update checks degrade gracefully ──────────────────────────────────


def test_update_probe_without_network_is_unknown(monkeypatch):
    monkeypatch.setattr(probe, "_latest_torch_release", lambda timeout=5.0: None)
    monkeypatch.setattr(probe, "_installed_version", lambda name: "2.5.0")
    result = probe.probe_torch_update()
    assert result.status == "unknown"
    assert "PyPI" in result.message


def test_update_probe_reports_newer_version(monkeypatch):
    monkeypatch.setattr(probe, "_installed_version", lambda name: "2.0.0")
    monkeypatch.setattr(probe, "_latest_torch_release", lambda timeout=5.0: "9.9.9")
    result = probe.probe_torch_update()
    assert result.status == "warning"
    assert result.remedy is not None and "ezpz update torch" in result.remedy


def test_update_probe_current_is_ok(monkeypatch):
    monkeypatch.setattr(probe, "_installed_version", lambda name: "9.9.9")
    monkeypatch.setattr(probe, "_latest_torch_release", lambda timeout=5.0: "9.9.9")
    assert probe.probe_torch_update().status == "ok"


# ── ezpz fix ld-library-path ───────────────────────────────────────────


def test_fix_ld_library_path_writes_module_and_pth(runner, tmp_path, monkeypatch):
    venv = tmp_path / "venv"
    sp = venv / "lib" / "python3.12" / "site-packages"
    sp.mkdir(parents=True)
    monkeypatch.setenv("VIRTUAL_ENV", str(venv))
    monkeypatch.setattr(
        "ezpz.cli.torch_update.libpath_fix_targets",
        lambda python=None: (sp / "_ezpz_torch_libpath_fix.py", sp / "ezpz_torch_libpath_fix.pth"),
    )
    monkeypatch.setattr(
        "ezpz.cli.torch_update.install_libpath_fix",
        lambda python=None, *, dry_run=False: [str(sp / "_ezpz_torch_libpath_fix.py"), str(sp / "ezpz_torch_libpath_fix.pth")],
    )
    monkeypatch.setattr(probe, "venv_root", lambda environ=None: venv)
    monkeypatch.setattr(probe, "venv_lib_dirs", lambda root: [venv / "lib"])
    monkeypatch.setattr(probe, "find_conflicting_ld_entries", lambda root, env=None: [])
    result = runner.invoke(fix_cmd, ["ld-library-path"])
    assert result.exit_code == 0, result.output


def test_fix_ld_library_path_uninstall(runner, tmp_path, monkeypatch):
    calls = {}

    def fake_uninstall(python=None):
        calls["called"] = True
        return ["/tmp/_ezpz_torch_libpath_fix.py", "/tmp/ezpz_torch_libpath_fix.pth"]

    monkeypatch.setattr("ezpz.cli.torch_update.uninstall_libpath_fix", fake_uninstall)
    result = runner.invoke(fix_cmd, ["ld-library-path", "--uninstall"])
    assert result.exit_code == 0
    assert calls.get("called")
    assert "removed" in result.output


# ── ezpz fix mpi ───────────────────────────────────────────────────────


def test_fix_mpi_refuses_with_reverse_deps(runner, monkeypatch):
    monkeypatch.setattr(
        "ezpz._envprobe.probe_intel_mpi",
        lambda environ=None: probe.ProbeResult(
            name="intel-mpi",
            status="warning",
            message="impi-rt installed",
            remedy="x",
            details={"version": "2021.18.1", "reverse_deps": ["oneccl"]},
        ),
    )
    result = runner.invoke(fix_cmd, ["mpi"])
    assert result.exit_code != 0
    assert "--force" in result.output or "reverse" in result.output.lower() or "oneccl" in result.output


def test_fix_mpi_dry_run_with_force(runner, monkeypatch):
    monkeypatch.setattr(
        "ezpz._envprobe.probe_intel_mpi",
        lambda environ=None: probe.ProbeResult(
            name="intel-mpi",
            status="warning",
            message="impi-rt installed",
            remedy="x",
            details={"version": "2021.18.1", "reverse_deps": ["oneccl"]},
        ),
    )
    result = runner.invoke(fix_cmd, ["mpi", "--dry-run", "--force"])
    assert result.exit_code == 0, result.output
    assert "would uninstall" in result.output


# ── doctor integration ──────────────────────────────────────────────────


def test_doctor_exposes_new_checks():
    import inspect

    src = inspect.getsource(doctor.run_checks)
    for expected in (
        "check_ld_library_path",
        "check_intel_mpi",
        "check_torch_update",
        "check_ezpz_update",
    ):
        assert expected in src
