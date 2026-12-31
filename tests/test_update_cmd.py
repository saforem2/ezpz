"""`ezpz update` must not run where the network is unavailable.

Compute nodes on Aurora/Polaris/Sunspot have no outbound route. A
download there hangs ~270 s and then leaves the environment silently
unconfigured -- the failure surfaces much later as `CONDA_PREFIX still
not set` or undefined `ezpz_*` functions. Refusing up front turns four
minutes of confusion into one line.

The other property worth pinning is that a *partial* download never
replaces a good `utils.sh`: a truncated file passes a non-empty check
and then fails as "every function is undefined", which is strictly
worse than a clean error.
"""

from __future__ import annotations

import re


import pytest
from click.testing import CliRunner

from ezpz.cli.update_cmd import _in_batch_job, _pip_install_cmd, update_cmd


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



# ── refusing to run on a compute node ────────────────────────────────────


def test_detects_pbs_job(monkeypatch):
    monkeypatch.setenv("PBS_NODEFILE", "/var/spool/pbs/aux/123")
    assert _in_batch_job() is True


def test_detects_slurm_job(monkeypatch):
    monkeypatch.delenv("PBS_NODEFILE", raising=False)
    monkeypatch.setenv("SLURM_JOB_ID", "12345")
    assert _in_batch_job() is True


def test_no_batch_vars_means_login_node(monkeypatch):
    monkeypatch.delenv("PBS_NODEFILE", raising=False)
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    assert _in_batch_job() is False


def test_refuses_inside_a_job(runner, monkeypatch):
    """The whole point: fail in one line, not after a 270 s hang."""
    monkeypatch.setenv("PBS_NODEFILE", "/var/spool/pbs/aux/123")
    result = runner.invoke(update_cmd, [])
    assert result.exit_code != 0
    flat = re.sub(r"[^0-9a-zA-Z]+", " ", result.output)
    assert "compute nodes have no outbound network" in flat


def test_dry_run_is_allowed_inside_a_job(runner, monkeypatch):
    """--dry-run touches nothing, so the guard should not block it."""
    monkeypatch.setenv("PBS_NODEFILE", "/var/spool/pbs/aux/123")
    result = runner.invoke(update_cmd, ["--dry-run"])
    assert result.exit_code == 0


# ── what it would run ────────────────────────────────────────────────────


def test_dry_run_changes_nothing(runner, monkeypatch, tmp_path):
    monkeypatch.delenv("PBS_NODEFILE", raising=False)
    monkeypatch.setenv("EZPZ_SHARE_DIR", str(tmp_path))
    result = runner.invoke(update_cmd, ["--dry-run"])
    assert result.exit_code == 0
    assert "dry run" in result.output
    assert not (tmp_path / "utils.sh").exists()


def test_ref_is_passed_to_the_installer(runner, monkeypatch, tmp_path):
    monkeypatch.delenv("PBS_NODEFILE", raising=False)
    monkeypatch.setenv("EZPZ_SHARE_DIR", str(tmp_path))
    result = runner.invoke(update_cmd, ["--dry-run", "--ref", "v0.29.3"])
    assert "@v0.29.3" in result.output


def test_mutually_exclusive_flags_rejected(runner):
    result = runner.invoke(update_cmd, ["--utils-only", "--package-only"])
    assert result.exit_code != 0


def test_utils_only_skips_the_package(runner, monkeypatch, tmp_path):
    monkeypatch.delenv("PBS_NODEFILE", raising=False)
    monkeypatch.setenv("EZPZ_SHARE_DIR", str(tmp_path))
    result = runner.invoke(update_cmd, ["--dry-run", "--utils-only"])
    assert "pip install" not in result.output
    assert "utils.sh" in result.output


def test_package_only_skips_utils(runner, monkeypatch, tmp_path):
    monkeypatch.delenv("PBS_NODEFILE", raising=False)
    monkeypatch.setenv("EZPZ_SHARE_DIR", str(tmp_path))
    result = runner.invoke(update_cmd, ["--dry-run", "--package-only"])
    assert "utils.sh" not in result.output


def test_prefers_uv_when_available(monkeypatch):
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/uv")
    assert _pip_install_cmd("pkg")[:3] == ["uv", "pip", "install"]


def test_falls_back_to_pip(monkeypatch):
    monkeypatch.setattr("shutil.which", lambda name: None)
    cmd = _pip_install_cmd("pkg")
    assert cmd[1:4] == ["-m", "pip", "install"]


# ── never replace a good utils.sh with a broken one ──────────────────────


def test_syntax_error_does_not_replace_the_existing_file(
    runner, monkeypatch, tmp_path
):
    """A truncated download must not overwrite a working utils.sh.

    The bad outcome is not a failed update -- it is a *successful* one
    that installs a file which fails later as "every ezpz_* function is
    undefined".
    """
    import sys

    mod = sys.modules["ezpz.cli.update_cmd"]

    good = tmp_path / "utils.sh"
    good.write_text("#!/usr/bin/env bash\necho fine\n")

    class _Resp:
        def read(self):
            return b"#!/usr/bin/env bash\nif then fi done\n"  # invalid

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: _Resp())
    with pytest.raises(Exception):
        mod._refresh_utils("https://example.invalid/utils.sh", good)
    assert good.read_text() == "#!/usr/bin/env bash\necho fine\n"


def test_non_script_response_is_rejected(monkeypatch, tmp_path):
    """An HTML error page must not be installed as utils.sh."""
    import sys

    mod = sys.modules["ezpz.cli.update_cmd"]

    class _Resp:
        def read(self):
            return b"<!DOCTYPE html><html>404</html>"

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: _Resp())
    dest = tmp_path / "utils.sh"
    with pytest.raises(Exception, match="did not return a shell script"):
        mod._refresh_utils("https://example.invalid/utils.sh", dest)
    assert not dest.exists()


def test_valid_download_is_installed(monkeypatch, tmp_path):
    import sys

    mod = sys.modules["ezpz.cli.update_cmd"]

    # Must define every required entry point: the completeness check
    # exists precisely to reject a file that lacks them.
    body = (
        b"#!/usr/bin/env bash\n"
        b"ezpz_setup_env() { :; }\n"
        b"ezpz_setup_python() { :; }\n"
        b"ezpz_get_machine_name() { :; }\n"
    )

    class _Resp:
        def read(self):
            return body

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: _Resp())
    dest = tmp_path / "sub" / "utils.sh"
    mod._refresh_utils("https://example.invalid/utils.sh", dest)
    assert dest.read_bytes() == body
    assert not dest.with_suffix(".part").exists()


# ── review follow-ups ────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "var",
    ["PBS_NODEFILE", "PBS_JOBID", "SLURM_JOB_ID", "SLURM_JOBID"],
)
def test_all_scheduler_job_vars_are_detected(monkeypatch, var):
    """Every spelling the rest of the codebase recognises.

    `PBS_JOBID` can be set in a compute-node subprocess where
    `PBS_NODEFILE` is not (ezpz/pbs.py), and SLURM uses both
    `SLURM_JOB_ID` and the older `SLURM_JOBID` (ezpz/slurm.py). Missing
    any of them starts the network operation the guard prevents.
    """
    for v in ("PBS_NODEFILE", "PBS_JOBID", "SLURM_JOB_ID", "SLURM_JOBID"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setenv(var, "set")
    assert _in_batch_job() is True


def test_uv_is_pointed_at_the_running_interpreter(monkeypatch):
    """`uv pip install` targets a venv found from the CWD by default.

    Without `--python` it can fail outside a project, or silently
    upgrade an unrelated `.venv` instead of the environment running
    this command.
    """
    import sys

    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/uv")
    cmd = _pip_install_cmd("pkg")
    assert "--python" in cmd
    assert cmd[cmd.index("--python") + 1] == sys.executable


def test_truncated_but_valid_shell_is_rejected(tmp_path, monkeypatch):
    """`bash -n` cannot detect truncation; content must be checked.

    A response cut at a syntactically complete boundary parses fine --
    the first ten lines of the real utils.sh do. Installing that would
    replace a working 140 KB file with a stub whose functions are all
    missing, which is precisely what this command promises not to do.
    """
    import sys

    mod = sys.modules["ezpz.cli.update_cmd"]

    good = tmp_path / "utils.sh"
    good.write_bytes(b"#!/usr/bin/env bash\nezpz_setup_env() { :; }\n")

    # Valid shell, but nothing a caller needs.
    partial = b"#!/usr/bin/env bash\n# header only\nset -o pipefail\n"
    import subprocess

    stub = tmp_path / "stub.sh"
    stub.write_bytes(partial)
    assert subprocess.run(["bash", "-n", str(stub)]).returncode == 0, (
        "precondition: the partial file must PASS bash -n"
    )

    class _Resp:
        def read(self):
            return partial

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: _Resp())
    with pytest.raises(Exception, match="truncated"):
        mod._refresh_utils("https://example.invalid/utils.sh", good)
    assert b"ezpz_setup_env" in good.read_bytes(), (
        "a rejected download must leave the existing file untouched"
    )


# ── release awareness ────────────────────────────────────────────────────


def _pypi_payload(releases):
    """Build a minimal PyPI JSON document.

    ``releases`` maps version -> list of file dicts (each with a
    ``yanked`` flag).
    """
    return {"releases": releases}


class _PyPIResp:
    def __init__(self, payload):
        import json as _json

        self._body = _json.dumps(payload).encode()

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_latest_release_ignores_yanked_only_releases(monkeypatch):
    import sys

    mod = sys.modules["ezpz.cli.update_cmd"]
    payload = _pypi_payload(
        {
            "0.40.0": [{"yanked": False}],
            "0.41.0": [{"yanked": True}],
            "0.39.0": [{"yanked": False}],
        }
    )
    monkeypatch.setattr(
        "urllib.request.urlopen", lambda *a, **k: _PyPIResp(payload)
    )
    assert mod._latest_release() == "0.40.0"


def test_latest_release_none_when_pypi_unreachable(monkeypatch):
    import sys
    import urllib.error

    mod = sys.modules["ezpz.cli.update_cmd"]

    def boom(*a, **k):
        raise urllib.error.URLError("no route")

    monkeypatch.setattr("urllib.request.urlopen", boom)
    assert mod._latest_release() is None


def test_version_key_orders_releases():
    import sys

    mod = sys.modules["ezpz.cli.update_cmd"]
    assert mod._version_key("0.40.0") > mod._version_key("0.9.0")
    assert mod._version_key("0.40.0") > mod._version_key("0.39.9")


def test_check_reports_up_to_date(runner, monkeypatch, capsys):
    import sys

    mod = sys.modules["ezpz.cli.update_cmd"]
    monkeypatch.setattr(mod, "_installed_version", lambda *a, **k: "0.40.0")
    monkeypatch.setattr(mod, "_latest_release", lambda *a, **k: "0.40.0")
    result = runner.invoke(mod.update_cmd, ["--check"])
    assert result.exit_code == 0
    assert "up to date" in result.output


def test_check_reports_update_available(runner, monkeypatch):
    import sys

    mod = sys.modules["ezpz.cli.update_cmd"]
    monkeypatch.setattr(mod, "_installed_version", lambda *a, **k: "0.39.0")
    monkeypatch.setattr(mod, "_latest_release", lambda *a, **k: "0.40.0")
    result = runner.invoke(mod.update_cmd, ["--check"])
    assert result.exit_code == 0
    assert "update available" in result.output
    assert "0.39.0 -> 0.40.0" in result.output


def test_check_tolerates_unreachable_pypi(runner, monkeypatch):
    import sys

    mod = sys.modules["ezpz.cli.update_cmd"]
    monkeypatch.setattr(mod, "_installed_version", lambda *a, **k: "0.40.0")
    monkeypatch.setattr(mod, "_latest_release", lambda *a, **k: None)
    result = runner.invoke(mod.update_cmd, ["--check"])
    assert result.exit_code == 0
    assert "unknown" in result.output


def test_already_latest_skips_reinstall(runner, monkeypatch, tmp_path):
    import sys

    mod = sys.modules["ezpz.cli.update_cmd"]
    monkeypatch.delenv("PBS_NODEFILE", raising=False)
    monkeypatch.setenv("EZPZ_SHARE_DIR", str(tmp_path))
    monkeypatch.setattr(mod, "_installed_version", lambda *a, **k: "0.40.0")
    monkeypatch.setattr(mod, "_latest_release", lambda *a, **k: "0.40.0")
    monkeypatch.setattr(mod, "_is_our_legacy_ezpz", lambda: (False, ""))
    called = []

    class _Ok:
        returncode = 0

    def _ok():
        return _Ok()

    monkeypatch.setattr(
        "subprocess.run", lambda *a, **k: called.append(a) or _ok()
    )
    result = runner.invoke(mod.update_cmd, ["--package-only"])
    assert result.exit_code == 0
    assert "already at the latest release" in result.output
    assert "pip install" not in result.output
    assert called == []


def test_check_rejects_mixing_with_ref(runner):
    result = runner.invoke(
        __import__("ezpz.cli.update_cmd", fromlist=["update_cmd"]).update_cmd,
        ["--check", "--ref", "v0.40.0"],
    )
    assert result.exit_code != 0


# ── torch target ───────────────────────────────────────────────────────


def test_update_torch_dry_run_prints_backend(runner, monkeypatch, tmp_path):
    import sys

    mod = sys.modules["ezpz.cli.update_cmd"]
    monkeypatch.delenv("PBS_NODEFILE", raising=False)
    monkeypatch.setenv("EZPZ_SHARE_DIR", str(tmp_path))
    monkeypatch.setattr(
        "ezpz.cli.torch_update.detect_torch_backend",
        lambda: ("xpu", "xpu-smi found on PATH"),
    )
    monkeypatch.setattr(
        "ezpz.cli.torch_update.installed_torch_packages",
        lambda: ["torch", "torchvision"],
    )
    # The emitted command depends on whether `uv` is on PATH: with uv it
    # prints `--torch-backend xpu`; the pip fallback pins the xpu wheel index.
    monkeypatch.setattr("ezpz.cli.torch_update.shutil.which", lambda name: "/usr/bin/uv")
    result = runner.invoke(mod.update_cmd, ["torch", "--dry-run"])
    assert result.exit_code == 0
    assert "xpu" in result.output
    assert "--torch-backend xpu" in result.output
    assert "dry run" in result.output


def test_update_torch_dry_run_pip_fallback_uses_wheel_index(
    runner, monkeypatch, tmp_path
):
    """Without `uv` on PATH, the dry-run falls back to pip with the xpu index."""
    import sys

    mod = sys.modules["ezpz.cli.update_cmd"]
    monkeypatch.delenv("PBS_NODEFILE", raising=False)
    monkeypatch.setenv("EZPZ_SHARE_DIR", str(tmp_path))
    monkeypatch.setattr(
        "ezpz.cli.torch_update.detect_torch_backend",
        lambda: ("xpu", "xpu-smi found on PATH"),
    )
    monkeypatch.setattr(
        "ezpz.cli.torch_update.installed_torch_packages",
        lambda: ["torch", "torchvision"],
    )
    monkeypatch.setattr("ezpz.cli.torch_update.shutil.which", lambda name: None)
    result = runner.invoke(mod.update_cmd, ["torch", "--dry-run"])
    assert result.exit_code == 0
    assert "download.pytorch.org/whl/xpu" in result.output
    assert "--torch-backend" not in result.output


def test_update_torch_check_does_not_invoke_installer(
    runner, monkeypatch, tmp_path
):
    import sys

    mod = sys.modules["ezpz.cli.update_cmd"]
    monkeypatch.setenv("EZPZ_SHARE_DIR", str(tmp_path))
    monkeypatch.setattr(
        "ezpz.cli.torch_update.detect_torch_backend",
        lambda: ("cpu", "forced for test"),
    )
    monkeypatch.setattr(
        "ezpz.cli.torch_update.installed_torch_packages",
        lambda: ["torch"],
    )
    monkeypatch.setattr(
        "ezpz.cli.torch_update.installed_torch_info",
        lambda: ("2.5.1", None),
    )
    called = []
    monkeypatch.setattr(
        "subprocess.run",
        lambda *a, **k: called.append(a) or (_ for _ in ()).throw(AssertionError("must not run installer")),
    )
    result = runner.invoke(mod.update_cmd, ["torch", "--check"])
    assert result.exit_code == 0
    assert "would run" in result.output
    assert called == []


def test_update_torch_rejects_package_flags(runner):
    import sys

    mod = sys.modules["ezpz.cli.update_cmd"]
    result = runner.invoke(mod.update_cmd, ["torch", "--package-only"])
    assert result.exit_code != 0


def test_update_torch_rejects_unknown_backend(runner, monkeypatch, tmp_path):
    import sys

    mod = sys.modules["ezpz.cli.update_cmd"]
    monkeypatch.setenv("EZPZ_SHARE_DIR", str(tmp_path))
    result = runner.invoke(mod.update_cmd, ["torch", "--torch-backend", "bogus"])
    assert result.exit_code != 0
    assert "unknown --torch-backend" in result.output


def test_update_torch_refuses_inside_batch_job(runner, monkeypatch, tmp_path):
    import sys

    mod = sys.modules["ezpz.cli.update_cmd"]
    monkeypatch.setenv("PBS_NODEFILE", "/var/spool/pbs/aux/123")
    monkeypatch.setenv("EZPZ_SHARE_DIR", str(tmp_path))
    monkeypatch.setattr(
        "ezpz.cli.torch_update.detect_torch_backend",
        lambda: ("cpu", "forced for test"),
    )
    monkeypatch.setattr(
        "ezpz.cli.torch_update.installed_torch_packages",
        lambda: ["torch"],
    )
    monkeypatch.setattr(
        "ezpz.cli.torch_update.torch_install_cmd",
        lambda backend, pkgs, python=None: ["true"],
    )
    result = runner.invoke(mod.update_cmd, ["torch"])
    assert result.exit_code != 0
    flat = re.sub(r"[^0-9a-zA-Z]+", " ", result.output)
    assert "compute nodes have no outbound network" in flat


def test_torch_install_cmd_prefers_uv(monkeypatch):
    from ezpz.cli import torch_update

    monkeypatch.setattr("shutil.which", lambda n: "/usr/bin/uv" if n == "uv" else None)
    cmd = torch_update.torch_install_cmd("cu126", ["torch"], python="/py")
    assert cmd[:3] == ["/usr/bin/uv", "pip", "install"]
    assert "--torch-backend" in cmd
    assert cmd[cmd.index("--torch-backend") + 1] == "cu126"


def test_torch_install_cmd_pip_fallback(monkeypatch):
    from ezpz.cli import torch_update

    monkeypatch.setattr("shutil.which", lambda n: None)
    cmd = torch_update.torch_install_cmd("xpu", ["torch"], python="/py")
    assert cmd[:3] == ["/py", "-m", "pip"]
    assert any("download.pytorch.org/whl/xpu" in part for part in cmd)


def test_nearest_cuda_backend_picks_floor():
    from ezpz.cli.torch_update import _nearest_cuda_backend

    assert _nearest_cuda_backend(12, 9) == "cu129"
    assert _nearest_cuda_backend(12, 3) == "cu123"
    assert _nearest_cuda_backend(13, 0) == "cu130"
    assert _nearest_cuda_backend(9, 0) == "cu90"
    assert _nearest_cuda_backend(7, 0) is None


def test_backend_from_torch_build_xpu_and_cuda():
    from ezpz.cli.torch_update import _backend_from_torch_build

    assert _backend_from_torch_build("2.15.0.dev+xpu", None) == "xpu"
    assert _backend_from_torch_build("2.15.0+cu126", "12.6") == "cu126"
    assert _backend_from_torch_build("2.5.1", "12.4") == "cu124"


def test_dry_run_in_batch_job_makes_no_network_call(runner, monkeypatch, tmp_path):
    """A compute node has no outbound route; --dry-run must not hang on one."""
    import sys

    mod = sys.modules["ezpz.cli.update_cmd"]
    monkeypatch.setenv("PBS_NODEFILE", "/var/spool/pbs/aux/123")
    monkeypatch.setenv("EZPZ_SHARE_DIR", str(tmp_path))
    called = []

    def _boom(*a, **k):
        called.append((a, k))
        raise AssertionError("network lookup attempted inside a batch job")

    monkeypatch.setattr(mod, "_latest_release", _boom)
    result = runner.invoke(mod.update_cmd, ["--dry-run"])
    assert result.exit_code == 0
    assert not called
    assert "not checked (inside a batch job" in result.output
