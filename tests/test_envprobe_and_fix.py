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

BATCH_VARS = ("PBS_NODEFILE", "PBS_JOBID", "SLURM_JOB_ID", "SLURM_JOBID")


@pytest.fixture(autouse=True)
def _no_ambient_batch_env(monkeypatch):
    """Sandbox tests from the scheduler env of the machine running pytest.

    Compute nodes always export PBS_JOBID / PBS_NODEFILE, so any test that
    exercises the non-batch path (or mocks the network probe) sees a
    "skipped: inside a batch job" result instead. Tests that *set* these
    vars still work: this fixture deletes them first, their own
    setenv wins.
    """
    for v in BATCH_VARS:
        monkeypatch.delenv(v, raising=False)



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
    (sp / "_ezpz_torch_libpath_fix.py").write_text("# payload\n")
    result = probe.probe_ld_library_path({"LD_LIBRARY_PATH": str(stale)})
    assert result.status == "ok"
    assert "preload is installed" in result.message


def test_ldpath_pth_without_module_is_not_reported_as_fixed(venv):
    """A .pth whose module was deleted must not read as 'preload installed'."""
    (venv / "lib" / "libsycl.so.9").write_text("")
    stale = venv.parent / "stale"
    stale.mkdir()
    (stale / "libsycl.so.9").write_text("")
    sp = venv / "lib" / "python3.12" / "site-packages"
    (sp / "ezpz_torch_libpath_fix.pth").write_text("import _ezpz_torch_libpath_fix\n")
    result = probe.probe_ld_library_path({"LD_LIBRARY_PATH": str(stale)})
    assert result.status != "ok"


def test_ldpath_disable_env_var_is_not_reported_as_fixed(venv):
    (venv / "lib" / "libsycl.so.9").write_text("")
    stale = venv.parent / "stale"
    stale.mkdir()
    (stale / "libsycl.so.9").write_text("")
    sp = venv / "lib" / "python3.12" / "site-packages"
    (sp / "ezpz_torch_libpath_fix.pth").write_text("import _ezpz_torch_libpath_fix\n")
    (sp / "_ezpz_torch_libpath_fix.py").write_text("# payload\n")
    result = probe.probe_ld_library_path(
        {"LD_LIBRARY_PATH": str(stale), "EZPZ_TORCH_LIBPATH_FIX_DISABLE": "1"}
    )
    assert result.status != "ok"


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
        "ezpz.cli.torch_update.is_isolated_python", lambda python=None: True
    )
    monkeypatch.setattr(
        "ezpz.cli.torch_update._site_packages_dirs", lambda python=None: [sp]
    )
    monkeypatch.setattr(probe, "venv_root", lambda environ=None: venv)
    monkeypatch.setattr(probe, "venv_lib_dirs", lambda root: [venv / "lib"])
    monkeypatch.setattr(probe, "find_conflicting_ld_entries", lambda root, env=None: [])
    result = runner.invoke(fix_cmd, ["ld-library-path"])
    assert result.exit_code == 0, result.output
    module = sp / "_ezpz_torch_libpath_fix.py"
    pth = sp / "ezpz_torch_libpath_fix.pth"
    assert module.is_file() and pth.is_file()
    assert pth.read_text().strip() == "import _ezpz_torch_libpath_fix"
    assert "_ezpz_torch_libpath_fix" in module.read_text()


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
    calls = []

    def fake_uninstall(package, *, python):
        calls.append((package, python))
        class R:
            returncode = 0
            stdout = ""
            stderr = ""
        return R()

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
    import importlib
    mod = importlib.import_module("ezpz.cli.fix_cmd")
    monkeypatch.setattr(mod, "_pip_uninstall", fake_uninstall)
    monkeypatch.setattr("ezpz.cli.torch_update.is_isolated_python", lambda python=None: True)
    result = runner.invoke(fix_cmd, ["mpi"])
    assert result.exit_code != 0
    assert "--force" in result.output or "reverse" in result.output.lower() or "oneccl" in result.output
    assert calls == []


def test_fix_mpi_dry_run_with_force(runner, monkeypatch):
    calls = []

    def fake_uninstall(package, *, python):
        calls.append((package, python))
        class R:
            returncode = 0
            stdout = ""
            stderr = ""
        return R()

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
    import importlib
    mod = importlib.import_module("ezpz.cli.fix_cmd")
    monkeypatch.setattr(mod, "_pip_uninstall", fake_uninstall)
    monkeypatch.setattr("ezpz.cli.torch_update.is_isolated_python", lambda python=None: True)
    result = runner.invoke(fix_cmd, ["mpi", "--dry-run", "--force"])
    assert result.exit_code == 0, result.output
    assert "would uninstall" in result.output
    assert calls == []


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

# ── payload selection (no torch required) ───────────────────────────


def _load_payload_module():
    """Load the shipped payload source as a module without importing torch."""
    import importlib.util
    from pathlib import Path

    src = (
        Path(__file__).parents[1] / "src" / "ezpz" / "_torch_libpath_fix.py"
    ).read_text(encoding="utf-8")
    spec = importlib.util.spec_from_loader("ezpz_payload_under_test", loader=None)
    module = importlib.util.module_from_spec(spec)
    exec(compile(src, "_torch_libpath_fix.py", "exec"), module.__dict__)
    return module


def test_find_skips_non_shared_objects(tmp_path):
    mod = _load_payload_module()
    lib = tmp_path / "lib"
    lib.mkdir()
    for name in (
        "libsycl-preview.so.9.0.0-gdb.py",
        "libsycl.so.9.0.0.bc",
        "libsycl.so.9.0.0.unstripped",
        "libsycl.so.9.0.0.o",
        "libsycl.so.9.0.0",
        "libsycl.so.9",
        "libsycl.so",
    ):
        (lib / name).write_bytes(b"\x7fELF")
    assert mod._find("libsycl", [str(lib)]) == [str(lib / "libsycl.so.9.0.0")]


def test_find_returns_empty_when_only_debris_present(tmp_path):
    mod = _load_payload_module()
    lib = tmp_path / "lib"
    lib.mkdir()
    for name in ("libumf.so.9-gdb.py", "libumf.so.9.bc", "libumffoo.so.9"):
        (lib / name).write_bytes(b"x")
    assert mod._find("libumf", [str(lib)]) == []


def test_find_prefix_boundary_requires_dot(tmp_path):
    mod = _load_payload_module()
    lib = tmp_path / "lib"
    lib.mkdir()
    (lib / "libur_loaderbeta.so.9").write_bytes(b"x")
    (lib / "libur_loader.so.9").write_bytes(b"x")
    assert mod._find("libur_loader", [str(lib)]) == [str(lib / "libur_loader.so.9")]


def test_preload_loads_each_family_once(tmp_path, monkeypatch):
    mod = _load_payload_module()
    loaded = []

    class FakeCDLL:
        def __init__(self, path, mode=None):
            loaded.append(path)

    lib = tmp_path / "lib"
    lib.mkdir()
    for family in mod._FAMILIES:
        (lib / f"{family}.so.9").write_bytes(b"\x7fELF")

    monkeypatch.setattr(mod.ctypes, "CDLL", FakeCDLL)
    monkeypatch.setattr(mod, "_candidate_dirs", lambda: [str(lib)])
    mod._preload()
    assert loaded == [str(lib / f"{f}.so.9") for f in mod._FAMILIES]


def test_preload_skips_family_whose_only_candidate_fails(tmp_path, monkeypatch):
    mod = _load_payload_module()
    loaded = []

    class FakeCDLL:
        def __init__(self, path, mode=None):
            if "libumf" in path:
                raise OSError("boom")
            loaded.append(path)

    lib = tmp_path / "lib"
    lib.mkdir()
    for family in mod._FAMILIES:
        (lib / f"{family}.so.9").write_bytes(b"\x7fELF")

    monkeypatch.setattr(mod.ctypes, "CDLL", FakeCDLL)
    monkeypatch.setattr(mod, "_candidate_dirs", lambda: [str(lib)])
    mod._preload()
    assert str(lib / "libumf.so.9") not in loaded
    assert len(loaded) == len(mod._FAMILIES) - 1


def test_preload_respects_disable_env(tmp_path, monkeypatch):
    mod = _load_payload_module()
    monkeypatch.setenv("EZPZ_TORCH_LIBPATH_FIX_DISABLE", "1")
    monkeypatch.setattr(
        mod,
        "_candidate_dirs",
        lambda: (_ for _ in ()).throw(AssertionError("must not be called")),
    )
    mod._preload()


# ── install/uninstall round trip against a real temp venv ─────────────


def test_install_and_uninstall_roundtrip(tmp_path, monkeypatch):
    """Install into a real (empty) venv layout; payload must import and no-op
    without torch. The .pth line it writes is exercised for real below."""
    import importlib.util

    import ezpz.cli.torch_update as tu

    root = tmp_path / "venv"
    sp = root / "lib" / "python3.12" / "site-packages"
    sp.mkdir(parents=True)
    monkeypatch.setattr(tu, "_current_site_packages", lambda: [sp])

    written = tu.install_libpath_fix()
    assert set(written) == {str(sp / "_ezpz_torch_libpath_fix.py"), str(sp / "ezpz_torch_libpath_fix.pth")}

    module_src = sp / "_ezpz_torch_libpath_fix.py"
    pth = sp / "ezpz_torch_libpath_fix.pth"
    assert pth.read_text().strip() == "import _ezpz_torch_libpath_fix"
    spec = importlib.util.spec_from_file_location("_ezpz_torch_libpath_fix", module_src)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # must not raise without torch present
    assert any(isinstance(f, mod._TorchPreloadFinder) for f in mod.sys.meta_path)
    mod.sys.meta_path.remove(next(f for f in mod.sys.meta_path if isinstance(f, mod._TorchPreloadFinder)))

    removed = tu.uninstall_libpath_fix()
    assert set(removed) == set(written)
    assert not module_src.exists() and not pth.exists()


def test_uninstall_is_idempotent(tmp_path, monkeypatch):
    import ezpz.cli.torch_update as tu

    sp = tmp_path / "venv" / "lib" / "python3.12" / "site-packages"
    sp.mkdir(parents=True)
    monkeypatch.setattr(tu, "_current_site_packages", lambda: [sp])
    assert tu.uninstall_libpath_fix() == []


def test_fix_ld_library_path_uninstall_dry_run_writes_nothing(
    runner, tmp_path, monkeypatch
):
    import ezpz.cli.torch_update as tu

    sp = tmp_path / "venv" / "lib" / "python3.12" / "site-packages"
    sp.mkdir(parents=True)
    monkeypatch.setattr(tu, "_current_site_packages", lambda: [sp])
    monkeypatch.setattr(probe, "venv_root", lambda environ=None: tmp_path / "venv")
    tu.install_libpath_fix()
    before = {p.name for p in sp.iterdir()}
    result = runner.invoke(fix_cmd, ["ld-library-path", "--uninstall", "--dry-run"])
    assert result.exit_code == 0, result.output
    assert {p.name for p in sp.iterdir()} == before
    assert "would remove" in result.output


def test_user_site_not_offered_when_venv_active(tmp_path, monkeypatch):
    """In a venv, the user site-packages is not on sys.path; it must not be a target."""
    import site

    import ezpz.cli.torch_update as tu

    sp = tmp_path / "venv" / "lib" / "python3.12" / "site-packages"
    sp.mkdir(parents=True)
    monkeypatch.setattr(site, "getsitepackages", lambda: [str(sp)])
    monkeypatch.setattr(site, "ENABLE_USER_SITE", False, raising=False)
    fake_user = str(tmp_path / "usersite")
    monkeypatch.setattr(site, "getusersitepackages", lambda: fake_user)
    # Force the "different interpreter" path by hiding the running exe match.
    monkeypatch.setattr(tu.sys, "executable", str(tmp_path / "definitely-not-this-python"))
    dirs = tu._site_packages_dirs(str(tmp_path / "other-python"))
    # subprocess fails (no such python); falls back to in-process view
    assert fake_user not in [str(d) for d in dirs]
