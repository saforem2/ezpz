"""Tests for ``ezpz launch --copper`` (ALCF Copper integration).

These tests never start a real Copper service; the shell-outs to
``launch_copper.sh`` / ``stop_copper.sh`` are mocked. They cover
argument parsing, path resolution, command construction, and the
start/stop lifecycle around a launch.
"""

from __future__ import annotations

import sys

import pytest

import ezpz.cli  # noqa: F401  (ensure the submodule is loaded)
import ezpz.copper as copper
from ezpz import launch as launch_mod
from ezpz.cli.flags import build_launch_parser

# NB: the ezpz.cli package re-exports the *command* under the name
# `submit_cmd`, shadowing the module attribute on `ezpz.cli`; sys.modules
# holds the module itself.
submit_cmd_mod = sys.modules["ezpz.cli.submit_cmd"]


# ── flags ────────────────────────────────────────────────────────────────


def _parse(argv):
    parser = build_launch_parser(include_command=False)
    return parser.parse_args(argv)


def test_copper_flags_default_off():
    args = _parse([])
    assert args.copper is False
    assert args.copper_mount is None
    assert args.copper_log_dir is None
    assert args.copper_paths is None
    assert args.copper_module == "copper"
    assert args.copper_address_book == "facility"


def test_copper_flags_parse_and_repeat():
    args = _parse(
        [
            "--copper",
            "--copper-mount", "/tmp/mount",
            "--copper-log-dir", "/tmp/logs",
            "--copper-path", "/opt/a",
            "--copper-path", "/opt/b",
            "--copper-module", "copper-ng",
            "--copper-address-book", "discover",
        ]
    )
    assert args.copper is True
    assert args.copper_mount == "/tmp/mount"
    assert args.copper_log_dir == "/tmp/logs"
    assert args.copper_paths == ["/opt/a", "/opt/b"]
    assert args.copper_module == "copper-ng"
    assert args.copper_address_book == "discover"


# ── path helpers ─────────────────────────────────────────────────────────


def test_copper_path_prefixes_absolute_path():
    assert copper.copper_path("/tmp/m", "/lus/flare/x") == "/tmp/m/lus/flare/x"
    assert copper.copper_path("/tmp/m/", "/lus/flare/x") == "/tmp/m/lus/flare/x"


def test_default_mount_uses_jobid_and_user(monkeypatch):
    monkeypatch.setenv("USER", "alice")
    assert copper.default_mount("12345.pbs") == "/tmp/alice/copper-12345.pbs"


def test_default_log_dir_prefers_pbs_oworkdir(monkeypatch, tmp_path):
    monkeypatch.setenv("PBS_O_WORKDIR", str(tmp_path))
    assert copper.default_log_dir("42.pbs") == str(tmp_path / "copper-42.pbs")


def test_default_routed_paths_uses_purelib(monkeypatch, tmp_path):
    fake = tmp_path / "site-packages"
    fake.mkdir()
    monkeypatch.setattr(copper.sysconfig, "get_path", lambda _name: str(fake))
    assert copper.default_routed_paths() == [str(fake)]


def test_default_routed_paths_rejects_missing_dir(monkeypatch, tmp_path):
    monkeypatch.setattr(copper.sysconfig, "get_path", lambda _name: str(tmp_path / "nope"))
    with pytest.raises(copper.CopperError):
        copper.default_routed_paths()


# ── config validation ────────────────────────────────────────────────────


def _fake_env(**overrides):
    env = {"PBS_JOBID": "123.pbs", "USER": "alice", "PBS_O_WORKDIR": "/work"}
    env.update(overrides)
    return env


def _patch_module_available(monkeypatch):
    monkeypatch.setattr(
        copper,
        "_resolve_scripts",
        lambda module: ("/usr/bin/launch_copper.sh", "/usr/bin/stop_copper.sh"),
    )


def test_prepare_rejects_bad_address_book(monkeypatch, tmp_path):
    _patch_module_available(monkeypatch)
    src = tmp_path / "pkg"
    src.mkdir()
    with pytest.raises(copper.CopperError, match="address-book"):
        copper.prepare_copper_config(
            paths=[str(src)], environ=_fake_env(), address_book="nonsense"
        )


def test_start_copper_passes_discover_flag(monkeypatch, tmp_path):
    cfg = copper.CopperConfig(
        mount="/tmp/mnt",
        log_dir=str(tmp_path / "logs"),
        paths=("/a",),
        address_book="discover",
    )
    calls = []

    class Result:
        returncode = 0
        stdout = ""
        stderr = ""

    monkeypatch.setattr(copper.subprocess, "run", lambda cmd, **kw: (calls.append(cmd), Result())[1])
    copper.start_copper(cfg)
    assert "-a" in calls[0][2]
    assert "discover" in calls[0][2]


def test_prepare_requires_pbs(monkeypatch, tmp_path):
    _patch_module_available(monkeypatch)
    src = tmp_path / "pkg"
    src.mkdir()
    with pytest.raises(copper.CopperError, match="PBS"):
        copper.prepare_copper_config(paths=[str(src)], environ={}, require_pbs=True)


def test_prepare_rejects_slurm_only(monkeypatch, tmp_path):
    _patch_module_available(monkeypatch)
    src = tmp_path / "pkg"
    src.mkdir()
    with pytest.raises(copper.CopperError, match="PBS"):
        copper.prepare_copper_config(
            paths=[str(src)], environ={"SLURM_JOB_ID": "9"}, require_pbs=True
        )


def test_prepare_rejects_relative_path(monkeypatch, tmp_path):
    _patch_module_available(monkeypatch)
    with pytest.raises(copper.CopperError, match="absolute"):
        copper.prepare_copper_config(
            paths=["relative/pkg"], environ=_fake_env(), require_pbs=True
        )


def test_prepare_rejects_missing_dir(monkeypatch, tmp_path):
    _patch_module_available(monkeypatch)
    with pytest.raises(copper.CopperError, match="not a directory"):
        copper.prepare_copper_config(
            paths=[str(tmp_path / "missing")], environ=_fake_env(), require_pbs=True
        )


def test_prepare_rejects_relative_mount(monkeypatch, tmp_path):
    _patch_module_available(monkeypatch)
    src = tmp_path / "pkg"
    src.mkdir()
    with pytest.raises(copper.CopperError, match="absolute"):
        copper.prepare_copper_config(
            paths=[str(src)], mount="rel/mount", environ=_fake_env()
        )


def test_prepare_dedupes_and_preserves_order(monkeypatch, tmp_path):
    _patch_module_available(monkeypatch)
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    cfg = copper.prepare_copper_config(
        paths=[str(a), str(b), str(a)],
        mount="/tmp/mnt",
        log_dir="/tmp/logs",
        environ=_fake_env(),
    )
    assert cfg.paths == (str(a), str(b))
    assert cfg.mounted_paths == (f"/tmp/mnt{a}", f"/tmp/mnt{b}")


# ── command construction ─────────────────────────────────────────────────


def test_copper_prefix_builds_bash_shim(tmp_path):
    cfg = copper.CopperConfig(
        mount="/tmp/mnt",
        log_dir="/tmp/logs",
        paths=("/a/b", "/c/d"),
    )
    prefix = copper.copper_prefix(cfg)
    assert prefix[0] == "bash"
    assert prefix[1] == "-c"
    assert prefix[3] == "ezpz-copper"
    assert prefix[4] == "/tmp/mnt/a/b:/tmp/mnt/c/d"
    assert "PYTHONPATH" in prefix[2]


def test_build_executable_inserts_copper_prefix(monkeypatch, tmp_path):
    monkeypatch.setattr(launch_mod.ezpz.pbs, "build_launch_cmd", lambda **kw: "mpiexec --np=2")
    monkeypatch.setattr(
        launch_mod, "get_command_to_launch_from_argv", lambda: ["python", "train.py"]
    )
    cmd = launch_mod.build_executable(
        cmd_to_launch=["python", "train.py"],
        copper_prefix=["bash", "-c", "shim", "ezpz-copper", "/mnt/a"],
    )
    assert cmd == [
        "mpiexec", "--np=2",
        "bash", "-c", "shim", "ezpz-copper", "/mnt/a",
        "python", "train.py",
    ]


# ── lifecycle ────────────────────────────────────────────────────────────


def test_start_and_stop_copper_invoke_scripts(monkeypatch, tmp_path):
    cfg = copper.CopperConfig(
        mount="/tmp/mnt", log_dir=str(tmp_path / "logs"), paths=("/a",)
    )
    calls = []

    class Result:
        def __init__(self, rc):
            self.returncode = rc
            self.stdout = ""
            self.stderr = ""

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        return Result(0)

    monkeypatch.setattr(copper.subprocess, "run", fake_run)

    copper.start_copper(cfg)
    copper.stop_copper(cfg)

    assert calls[0][0] == "bash"
    assert "launch_copper.sh" in calls[0][2]
    assert cfg.log_dir in calls[0][2] and "/tmp/mnt" in calls[0][2]
    assert "stop_copper.sh" in calls[1][2]


def test_start_copper_raises_on_nonzero_exit(monkeypatch, tmp_path):
    cfg = copper.CopperConfig(
        mount="/tmp/mnt", log_dir=str(tmp_path / "logs"), paths=("/a",)
    )

    class Result:
        returncode = 3
        stdout = ""
        stderr = "boom"

    monkeypatch.setattr(copper.subprocess, "run", lambda *a, **k: Result())
    with pytest.raises(copper.CopperError, match="exited with 3"):
        copper.start_copper(cfg)


def test_stop_copper_never_raises(monkeypatch, tmp_path):
    cfg = copper.CopperConfig(
        mount="/tmp/mnt", log_dir=str(tmp_path / "logs"), paths=("/a",)
    )

    class Result:
        returncode = 1
        stdout = ""
        stderr = "nope"

    monkeypatch.setattr(copper.subprocess, "run", lambda *a, **k: Result())
    copper.stop_copper(cfg)  # must not raise


# ── doctor check ─────────────────────────────────────────────────────────


def test_doctor_copper_reports_missing(monkeypatch):
    from ezpz import doctor

    monkeypatch.setattr(doctor.shutil, "which", lambda name: None)
    result = doctor.check_copper()
    assert result.name == "copper"
    assert result.status == "warning"


def test_doctor_copper_reports_present(monkeypatch):
    from ezpz import doctor

    monkeypatch.setattr(
        doctor.shutil, "which", lambda name: f"/usr/bin/{name}" if "copper" in name else None
    )
    result = doctor.check_copper()
    assert result.status == "ok"


# ── submit --copper plumbing ─────────────────────────────────────────────


def test_submit_copper_requires_copper_flag():
    import click

    with pytest.raises(click.UsageError, match="require --copper"):
        submit_cmd_mod._copper_launch_args(
            False, ("/tmp/a",), None, None, "copper", "facility"
        )


def test_submit_copper_rejects_relative_path():
    import click

    with pytest.raises(click.BadParameter, match="absolute"):
        submit_cmd_mod._copper_launch_args(
            True, ("rel/path",), None, None, "copper", "facility"
        )


def test_submit_copper_builds_launch_args():
    args = submit_cmd_mod._copper_launch_args(
        True, ("/opt/a", "/opt/b"), "/tmp/mnt", "/tmp/logs",
        "copper-ng", "discover",
    )
    tokens = args.split()
    assert tokens[0] == "--copper"
    assert tokens.count("--copper-path") == 2
    assert "/opt/a" in tokens and "/opt/b" in tokens
    assert "--copper-mount" in tokens and "/tmp/mnt" in tokens
    assert "--copper-log-dir" in tokens and "/tmp/logs" in tokens
    assert "--copper-module" in tokens and "copper-ng" in tokens
    assert "--copper-address-book" in tokens and "discover" in tokens


def test_submit_copper_rejects_slurm_scheduler():
    from click import UsageError

    src = submit_cmd_mod.submit_cmd.callback
    with pytest.raises(UsageError, match="SLURM"):
        src(
            args=("python", "x.py"),
            nodes=1, walltime="00:01:00", queue="debug", account=None,
            filesystems="home", job_name=None, scheduler="SLURM",
            env_path=None, env_setup_script=None, dry_run=True,
            launch=True, gpus_per_node=None, ntasks_per_node=None,
            constraint=None, strict=True, remote=None, backend="auto",
            workdir=None,
            copper=True, copper_paths=(), copper_mount=None,
            copper_log_dir=None, copper_module="copper",
            copper_address_book="facility",
        )


def test_submit_copper_rejects_no_launch(capsys):
    """--copper with --no-launch must fail, not silently drop the flags."""
    from click import UsageError

    raised = False
    src = submit_cmd_mod.submit_cmd.callback
    try:
        src(
            args=("python", "x.py"),
            nodes=1, walltime="00:01:00", queue="debug", account=None,
            filesystems="home", job_name=None, scheduler=None,
            env_path=None, env_setup_script=None, dry_run=True,
            launch=False, gpus_per_node=None, ntasks_per_node=None,
            constraint=None, strict=True, remote=None, backend="auto",
            workdir=None,
            copper=True, copper_paths=(), copper_mount=None,
            copper_log_dir=None, copper_module="copper",
            copper_address_book="facility",
        )
    except UsageError as exc:
        raised = True
        assert "--no-launch" in str(exc)
    assert raised, "expected UsageError when --copper is combined with --no-launch"


@pytest.mark.parametrize("sched,exe", [("pbs", "qsub"), ("Slurm", "sbatch")])
def test_submit_job_scheduler_is_case_insensitive(monkeypatch, tmp_path, sched, exe):
    """submit_job is public API; lowercase names worked before #309."""
    import ezpz.submit as submit_mod

    calls = []

    class R:
        stdout = "123.server\n"

    monkeypatch.setattr(
        submit_mod.subprocess, "run", lambda cmd, **kw: (calls.append(cmd), R())[1]
    )
    assert submit_mod.submit_job(tmp_path / "job.sh", sched) == "123.server"
    assert calls[0][0] == exe
