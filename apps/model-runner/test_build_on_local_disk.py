"""Environments are built with their temporary files on the node's own disk.

The replica's TMPDIR is on the app's shared folder. On a site whose file server
clock runs minutes ahead of the workers, a package that is compiled there fails:
meson and make see source files from the future ("Clock skew detected").
"""

import asyncio
import os
import signal
import subprocess
import sys
import threading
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


def test_an_old_folder_that_vanishes_does_not_decide_where_a_build_goes(
    disks, monkeypatch
):
    """Another build may remove its folder between our listing and our look."""
    local, _ = disks
    _free(monkeypatch, 60)
    real = Path.glob
    monkeypatch.setattr(Path, "glob", lambda p, x: [p / "mr-build-gone", *real(p, x)])
    with runtime.local_build_env({}) as env:
        assert Path(env["TMPDIR"]).parent == local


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


def _record_spawns(monkeypatch):
    """The processes that have really been started, as the code got them."""
    started, real = [], asyncio.create_subprocess_exec

    async def spawn(*args, **kw):
        started.append(await real(*args, **kw))
        return started[-1]

    monkeypatch.setattr(entry.asyncio, "create_subprocess_exec", spawn)
    return started


def test_a_cancelled_build_is_stopped_before_its_folder_goes(
    disks, monkeypatch, tmp_path
):
    """Real processes: a stand-in conda that starts a child of its own, as pip
    does. Neither may still run once the folder is gone."""
    local, _ = disks
    _free(monkeypatch, 60)
    pids = tmp_path / "pids"
    conda = tmp_path / "conda"
    conda.write_text(f"#!/bin/sh\nsleep 60 &\necho $$ $! > {pids}\nwait\n")
    conda.chmod(0o755)
    monkeypatch.setattr(entry, "resolve_conda_binary", lambda: str(conda))
    inst = object.__new__(_ENTRY)
    marked = []
    inst._mark_env_complete = marked.append

    def running(pid):
        try:
            return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
        except FileNotFoundError:
            return "gone"

    started = _record_spawns(monkeypatch)

    async def go():
        env = inst._mamba_env_vars()
        task = asyncio.create_task(inst._mamba_env_create("e", b"", env))
        while not (started and pids.exists() and pids.read_text().strip()):
            await asyncio.sleep(0.02)
        assert len(list(local.iterdir())) == 1
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    begun = time.time()
    asyncio.run(go())
    assert time.time() - begun < 30, "it waited for the build instead of stopping it"
    time.sleep(0.2)
    assert {running(p) for p in pids.read_text().split()} <= {"gone", "Z"}
    assert list(local.iterdir()) == [] and marked == []


@pytest.mark.parametrize("end", ["cancelled", "killed", "failed", "finished"])
def test_only_a_finished_build_is_taken_as_complete(disks, monkeypatch, tmp_path, end):
    """pip installs ``bioimageio.core`` before the packages that need it. A build
    that ends right after it leaves an environment that answers the old probe
    ("bioimageio is inside") and lacks the model's own packages."""
    _free(monkeypatch, 60)
    conda = tmp_path / "conda"
    last = {"failed": "exit 1", "finished": "exit 0"}.get(end, "sleep 60")
    conda.write_text(
        "#!/bin/sh\n"
        '[ "$1" = run ] && exit 0\n'  # the probe: bioimageio is found inside
        '[ "$2" = create ] || exit 0\n'
        'mkdir -p "$CONDA_ENVS_PATH/e/bin" && touch "$CONDA_ENVS_PATH/e/bin/bioimageio"\n'
        f"{last}\n"
    )
    conda.chmod(0o755)
    monkeypatch.setattr(entry, "resolve_conda_binary", lambda: str(conda))
    inst = object.__new__(_ENTRY)
    env = inst._mamba_env_vars()
    inside = Path(env["CONDA_ENVS_PATH"]) / "e" / "bin" / "bioimageio"
    started = _record_spawns(monkeypatch)

    async def go():
        task = asyncio.create_task(inst._mamba_env_create("e", b"", env))
        while not (started and inside.exists()):
            await asyncio.sleep(0.02)
        if end == "cancelled":
            task.cancel()
        if end != "killed":  # there, none of the replica's code runs any more
            await asyncio.gather(task, return_exceptions=True)
        fresh = object.__new__(_ENTRY)  # as a new replica sees it
        answer = await fresh._mamba_env_exists("e", env)
        if end == "killed":
            os.killpg(started[0].pid, signal.SIGKILL)
            await asyncio.gather(task, return_exceptions=True)
        return answer

    assert asyncio.run(go()) is (end == "finished")
    assert inst._building_mark("e").exists() is (end != "finished")


def test_an_environment_from_before_the_mark_is_still_accepted(disks, monkeypatch):
    inst = object.__new__(_ENTRY)
    env = inst._mamba_env_vars()
    (Path(env["CONDA_ENVS_PATH"]) / "old").mkdir()
    monkeypatch.setattr(entry, "resolve_conda_binary", lambda: "true")
    assert asyncio.run(inst._mamba_env_exists("old", env)) is True


def test_the_folder_is_made_and_removed_off_the_event_loop(disks, monkeypatch):
    """Removing what a build left can take seconds, and other callers wait on
    the same loop."""
    where = []

    class _Watched:
        def __enter__(self):
            where.append(threading.current_thread() is threading.main_thread())
            return {"TMPDIR": "x"}

        def __exit__(self, *exc):
            where.append(threading.current_thread() is threading.main_thread())

    monkeypatch.setattr(entry, "local_build_env", lambda env: _Watched())
    monkeypatch.setattr(entry, "resolve_conda_binary", lambda: "true")
    inst = object.__new__(_ENTRY)
    inst._mark_env_complete = lambda name: None
    asyncio.run(inst._mamba_env_create("e", b"", inst._mamba_env_vars()))
    assert where == [False, False]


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


def test_the_model_test_runs_its_conda_commands_that_way(disks, monkeypatch, tmp_path):
    """``_test`` as it is, around a stand-in for bioimageio.core that asks for a
    build and then for the model's own run."""
    local, shared = disks
    _free(monkeypatch, 60)
    seen = _recorder(monkeypatch)

    def test_description(rdf_path, runtime_env, run_command):
        run_command(["conda", "env", "create", "--name=e"])
        run_command(["conda", "run", "-n", "e", "bioimageio", "test"])
        return types.SimpleNamespace(model_dump=lambda mode: {"status": "passed"})

    core = types.ModuleType("bioimageio.core")
    core.test_description = test_description
    tests = types.ModuleType("bioimageio.core._resource_tests")
    tests.get_conda_env = None
    core._resource_tests = tests
    package = types.ModuleType("bioimageio")
    package.core = core
    for name, module in (
        ("bioimageio", package),
        ("bioimageio.core", core),
        ("bioimageio.core._resource_tests", tests),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr("importlib.metadata.version", lambda name: "1")
    monkeypatch.setattr(runtime, "resolve_conda_binary", lambda: "mamba")
    rdf = tmp_path / "rdf.yaml"
    rdf.write_text("")
    inst = object.__new__(_RUNTIME)
    inst._conda_list = lambda *a: ""
    assert inst._test(str(rdf), custom_environment=True) == {"status": "passed"}
    assert [Path(folder).parent == local for _, folder, _ in seen] == [True, False]
    assert seen[1][1] == str(shared)


# --- a file server whose clock runs ahead ------------------------------------

_SPEC = b"""name: null
channels: [conda-forge]
dependencies: [python=3.11, {pip: ["--no-binary=x", "x==1"]}]
"""


def _conda_on_a_fast_clock(tmp_path, monkeypatch, name="mamba"):
    """A stand-in conda whose files are dated five minutes ahead, and a pip step
    that refuses, as meson does, when the environment's python is. It keeps the
    files it was given."""
    conda = tmp_path / name
    conda.write_text(
        "#!/bin/sh\n"
        f'echo "$*" >> {tmp_path}/calls\n'
        f'echo "$TMPDIR" >> {tmp_path}/folders\n'
        "for last; do case $last in --file=*|/*) file=${last#--file=};; esac; done\n"
        f'cat "$file" > {tmp_path}/$1.given\n'
        'python="$CONDA_ENVS_PATH/e/bin/python"\n'
        'if [ "$2" = create ]; then\n'
        '  mkdir -p "${python%/*}" && touch -d "+5 minutes" "$python"\n'
        '  grep -q "x==1" "$file" || exit 0\n'  # conda runs pip itself
        "fi\n"
        'if [ -n "$(find "$python" -newermt now)" ]; then\n'
        '  echo "ERROR: Clock skew detected" >&2; exit 1\n'
        "fi\n"
    )
    conda.chmod(0o755)
    monkeypatch.setattr(entry, "resolve_conda_binary", lambda: str(conda))
    inst = object.__new__(_ENTRY)
    return inst, lambda: (tmp_path / "calls").read_text().splitlines()


@pytest.mark.parametrize("ahead, builds", [(0.0, False), (279.0, True)])
def test_a_package_that_checks_the_clock_is_built(
    disks, monkeypatch, tmp_path, ahead, builds
):
    """The first case is the control: in one step, the stand-in refuses."""
    _free(monkeypatch, 60)
    inst, calls = _conda_on_a_fast_clock(tmp_path, monkeypatch)
    monkeypatch.setattr(entry, "clock_ahead", lambda folder: ahead)
    build = inst._mamba_env_create("e", _SPEC, inst._mamba_env_vars(), wf="onnx")
    if not builds:
        with pytest.raises(entry.EnvBuildError, match="Clock skew"):
            asyncio.run(build)
        assert len(calls()) == 1, "where the clock is right, conda does it all"
        return
    asyncio.run(build)
    first, second = calls()
    assert (
        first.startswith("env create")
        and "x==1" not in (tmp_path / "env.given").read_text()
    )
    assert second.startswith("run -n e python -m pip install")
    assert (tmp_path / "run.given").read_text().split("\n") == ["--no-binary=x", "x==1"]
    assert asyncio.run(inst._mamba_env_exists("e", inst._mamba_env_vars()))


@pytest.mark.parametrize("name, upgrades", [("mamba", False), ("conda", True)])
@pytest.mark.parametrize("free_gb", [60, 1])
def test_the_pip_step_is_the_programs_own(
    disks, monkeypatch, tmp_path, name, upgrades, free_gb
):
    """The options the program would use itself, on the disk of the whole build,
    after the clock of the folder that holds the environments was read."""
    _free(monkeypatch, free_gb)
    local, shared = disks
    inst, calls = _conda_on_a_fast_clock(tmp_path, monkeypatch, name)
    asked = []
    monkeypatch.setattr(entry, "clock_ahead", lambda f: asked.append(f) or 279.0)
    env = inst._mamba_env_vars()
    asyncio.run(inst._mamba_env_create("e", _SPEC, env, wf="onnx"))
    assert ("-U" in calls()[1].split()) is upgrades
    assert asked == [Path(env["CONDA_ENVS_PATH"]).parent]
    first, second = (tmp_path / "folders").read_text().splitlines()
    assert first == second
    assert (Path(first).parent == local) is (free_gb == 60)
    assert not [p for d in disks for p in d.rglob("e.*")], "a file was left behind"


def test_a_failing_pip_step_is_a_failed_build(disks, monkeypatch, tmp_path):
    _free(monkeypatch, 60)
    inst, _ = _conda_on_a_fast_clock(tmp_path, monkeypatch)
    monkeypatch.setattr(entry, "clock_ahead", lambda folder: 279.0)
    monkeypatch.setattr(entry, "date_back", lambda folder: 0)
    env = inst._mamba_env_vars()
    with pytest.raises(entry.EnvBuildError, match="Clock skew"):
        asyncio.run(inst._mamba_env_create("e", _SPEC, env, wf="onnx"))
    assert not asyncio.run(inst._mamba_env_exists("e", env))


@pytest.mark.parametrize(
    "conda, expected",
    [
        ('"python=3.11"', ["python=3.11", "pip"]),
        ('"python", "pip>=24"', ["python", "pip>=24"]),
        ('"python", "conda-forge::pip"', ["python", "conda-forge::pip"]),
        ('"python", "pip-tools"', ["python", "pip-tools", "pip"]),
    ],
)
def test_the_conda_part_always_has_pip(conda, expected):
    import yaml

    first, pip = _ENTRY._split_pip(f"dependencies: [{conda}, {{pip: [a]}}]".encode())
    assert yaml.safe_load(first)["dependencies"] == expected and pip == ["a"]


def test_only_dates_in_the_future_are_changed(tmp_path):
    now = time.time()
    for name, offset in (("sub/new", 300), ("old", -5000)):
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_text("")
        os.utime(path, (now + offset,) * 2)
    (tmp_path / "link").symlink_to("/etc/hostname")
    os.utime(tmp_path / "link", (now + 300,) * 2, follow_symlinks=False)
    target = os.stat("/etc/hostname").st_mtime
    assert runtime.date_back(tmp_path) == 2
    assert os.stat(tmp_path / "sub" / "new").st_mtime < time.time()
    assert abs(os.stat(tmp_path / "old").st_mtime - (now - 5000)) < 1
    assert os.stat("/etc/hostname").st_mtime == target
    assert abs(runtime.clock_ahead(tmp_path)) < 1
