"""Environments are built with their temporary files on the node's own disk.

The replica's TMPDIR is on the app's shared folder. On a site whose file server
clock runs minutes ahead of the workers, a package that is compiled there fails:
meson and make see source files from the future ("Clock skew detected").
"""

import asyncio
import os
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import entry  # noqa: E402
import runtime  # noqa: E402

_ENTRY = entry.EntryDeployment.func_or_class
_RUNTIME = runtime.RuntimeDeployment.func_or_class


@pytest.fixture
def disks(tmp_path, monkeypatch):
    """A local disk and a shared one; the replica's TMPDIR is on the shared one."""
    local, shared = tmp_path / "local", tmp_path / "shared"
    local.mkdir(), shared.mkdir()
    monkeypatch.setattr(runtime, "LOCAL_BUILD_ROOT", str(local))
    for name in ("TMPDIR", "TMP", "TEMP"):
        monkeypatch.setenv(name, str(shared))
    monkeypatch.setenv("HOME", str(shared))
    return local, shared


def _free(monkeypatch, gigabytes):
    usage = types.SimpleNamespace(free=int(gigabytes * 1024**3))
    monkeypatch.setattr(runtime.shutil, "disk_usage", lambda path: usage)


def test_a_build_gets_a_folder_on_the_local_disk_and_it_is_removed(disks, monkeypatch):
    local, shared = disks
    _free(monkeypatch, 60)
    given = {"PATH": "p", "TMPDIR": str(shared)}
    with runtime.local_build_env(given) as env:
        folder = Path(env["TMPDIR"])
        assert folder.parent == local and folder.is_dir()
        assert env["TMP"] == env["TEMP"] == env["TMPDIR"] and env["PATH"] == "p"
        (folder / "left").write_text("x")
    assert not folder.exists()
    assert given["TMPDIR"] == str(shared), "the caller's own dict is not changed"


def test_it_is_removed_when_the_build_fails(disks, monkeypatch):
    local, _ = disks
    _free(monkeypatch, 60)
    with pytest.raises(ValueError):
        with runtime.local_build_env({}):
            raise ValueError
    assert list(local.iterdir()) == []


def test_too_little_local_disk_keeps_the_present_folder(disks, monkeypatch):
    local, shared = disks
    _free(monkeypatch, 14.9)
    said = []
    monkeypatch.setattr(runtime.logger, "warning", said.append)
    with runtime.local_build_env({"TMPDIR": str(shared)}) as env:
        assert env["TMPDIR"] == str(shared)
        assert list(local.iterdir()) == []
    assert "14.9 GB" in said[0]


def test_a_local_disk_that_cannot_be_used_keeps_the_present_folder(disks, monkeypatch):
    _, shared = disks
    monkeypatch.setattr(runtime, "LOCAL_BUILD_ROOT", str(shared / "missing"))
    with runtime.local_build_env({"TMPDIR": str(shared)}) as env:
        assert env["TMPDIR"] == str(shared)


def test_what_a_killed_replica_left_is_removed_after_a_day(disks, monkeypatch):
    local, _ = disks
    _free(monkeypatch, 60)
    old, young, other = local / "mr-build-old", local / "mr-build-new", local / "x"
    for folder in (old, young, other):
        folder.mkdir()
    for folder in (old, other):
        os.utime(folder, (time.time() - 90_000,) * 2)
    with runtime.local_build_env({}):
        pass
    assert sorted(p.name for p in local.iterdir()) == ["mr-build-new", "x"]


# --- every build uses it -----------------------------------------------------


def _recorder(monkeypatch, returncode=0):
    seen = []

    def run(cmd, **kw):
        folder = (kw.get("env") or os.environ)["TMPDIR"]
        seen.append((list(map(str, cmd)), folder, os.path.isdir(folder)))
        if "venv" in cmd:
            (Path(cmd[3]) / "bin").mkdir(parents=True)
        if "--target" in cmd:
            Path(cmd[cmd.index("--target") + 1]).mkdir(parents=True)
        return subprocess.CompletedProcess(cmd, returncode, "", "")

    monkeypatch.setattr(subprocess, "run", run)
    return seen


def test_the_conda_build_uses_it(disks, monkeypatch):
    local, _ = disks
    _free(monkeypatch, 60)
    seen = {}

    class _Child:
        returncode = 0

        async def communicate(self):
            return b"", b""

    async def spawn(*cmd, env, **kw):
        seen.update(env, exists=os.path.isdir(env["TMPDIR"]), cmd=cmd)
        return _Child()

    monkeypatch.setattr(entry.asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr(entry, "resolve_conda_binary", lambda: "mamba")
    inst = object.__new__(_ENTRY)
    inst._mark_env_complete = lambda name: None
    env = inst._mamba_env_vars()
    asyncio.run(inst._mamba_env_create("e", b"dependencies: []\n", env, wf="onnx"))
    assert seen["cmd"][1:3] == ("env", "create") and seen["exists"]
    assert Path(seen["TMPDIR"]).parent == local
    assert "shared" in seen["CONDA_ENVS_PATH"], "the environment itself is shared"
    assert list(local.iterdir()) == []


def test_the_cellpose3_build_uses_it(disks, monkeypatch):
    local, _ = disks
    _free(monkeypatch, 60)
    seen = _recorder(monkeypatch)
    object.__new__(_RUNTIME)._ensure_alt_venv("cellpose3")
    (folder, exists) = [(f, e) for cmd, f, e in seen if "install" in cmd][0]
    assert Path(folder).parent == local and exists


def test_the_nodeps_build_uses_it(disks, monkeypatch):
    local, _ = disks
    _free(monkeypatch, 60)
    seen = _recorder(monkeypatch)
    assert object.__new__(_RUNTIME)._ensure_nodeps_overlay()
    assert Path(seen[0][1]).parent == local and seen[0][2]


def test_only_a_build_inside_the_model_test_uses_it(disks, monkeypatch):
    """The runtime normally finds the environment ready. If it has to build one
    itself, that build uses the local disk; the model's own run does not."""
    local, shared = disks
    _free(monkeypatch, 60)
    seen = _recorder(monkeypatch)
    given = {"TMPDIR": str(shared)}
    runtime._run_conda(["mamba", "env", "create", "--name=e"], given)
    runtime._run_conda(["mamba", "run", "-n", "e", "bioimageio", "test"], given)
    assert Path(seen[0][1]).parent == local and seen[1][1] == str(shared)
