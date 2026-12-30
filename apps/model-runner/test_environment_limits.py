"""A model's own environment: one build has a limit, and what is ready waits for nobody."""

import asyncio
import os
import sys
import time
import types
from pathlib import Path

import pytest

import entry

_ENTRY = entry.EntryDeployment.func_or_class
_MB = 1024**2


@pytest.fixture
def builder(tmp_path, monkeypatch):
    """The real entry, with a conda that is a shell script and models of our own."""
    monkeypatch.setenv("HOME", str(tmp_path))
    e = object.__new__(_ENTRY)
    e._env_inuse, e._board = {}, None
    e._conda_env_cache_max_gb = 100
    e._conda_env_max_gb = 20 / 1024  # 20 MB
    e._CONDA_ENV_LOOK_S = 0.05
    e._env_build_lock = asyncio.Lock()
    e.vars = e._mamba_env_vars()

    def conda(does):
        script = tmp_path / "conda"
        script.write_text(f'#!/bin/sh\ncd "$CONDA_ENVS_PATH/e" || exit 1\n{does}\n')
        script.chmod(0o755)
        monkeypatch.setattr(entry, "resolve_conda_binary", lambda: str(script))

    async def no_cleaning(env_vars):
        pass

    monkeypatch.setattr(entry, "conda_cuda_version", lambda binary: None)
    e._CONDA_BUILD_LEAVES_GB = 0  # whatever the machine of the test has
    e._mamba_clean, e.conda = no_cleaning, conda
    e.build = lambda: e._mamba_env_create("e", b"dependencies: []\n", e.vars, wf="onnx")
    return e


# Two minutes and more when nobody stops it.
_GROWS = "for i in $(seq 6000); do head -c 200000 /dev/zero > f$i; sleep 0.02; done"


def test_a_build_that_grows_too_large_is_stopped_and_leaves_nothing(builder):
    builder.conda(_GROWS)
    with pytest.raises(entry.EnvBuildError, match="is larger than 0.0195312 GB"):
        asyncio.run(asyncio.wait_for(builder.build(), 45))
    assert not (builder._conda_envs_dir() / "e").exists()
    assert not builder._env_is_ready("e")


def test_files_that_go_while_they_are_counted_do_not_blind_the_look(builder, tmp_path):
    (tmp_path / "f").write_bytes(b"0" * 3_000_000)
    here, gone = tmp_path / "f", tmp_path / "gone"
    assert asyncio.run(builder._du_bytes(here, gone)) is None
    assert asyncio.run(builder._du_bytes(here, gone, changing=True)) >= 3_000_000
    asked, measure = [], builder._du_bytes

    async def recorded(*paths, changing=False):
        asked.append(changing)
        return await measure(*paths, changing=changing)

    builder._du_bytes = recorded
    builder.conda("sleep 1")
    asyncio.run(builder.build())
    assert asked[0] is True and asked[-1] is False


def test_the_packages_of_the_build_do_not_count_as_the_environment(builder):
    """They lie there twice: unpacked in the folder of the build, and installed."""
    write = "head -c 12000000 /dev/zero > f$i"
    builder.conda(
        f'mkdir "$CONDA_PKGS_DIRS"; i=1; {write}; cp f1 "$CONDA_PKGS_DIRS"; sleep 1'
    )
    asyncio.run(builder.build())
    assert builder._env_is_ready("e")


def test_the_packages_of_the_build_have_a_limit_too(builder):
    builder.conda('mkdir "$CONDA_PKGS_DIRS"; cd "$CONDA_PKGS_DIRS"; ' + _GROWS)
    with pytest.raises(entry.EnvBuildError, match="packages of more than 0.0390625 GB"):
        asyncio.run(asyncio.wait_for(builder.build(), 45))
    assert not (builder._conda_envs_dir() / "e").exists()


def test_a_build_ends_before_the_disk_is_full(builder):
    builder._CONDA_BUILD_LEAVES_GB = 10**9
    builder.conda("sleep 60")
    with pytest.raises(entry.EnvBuildError, match="more room .* than this server has"):
        asyncio.run(asyncio.wait_for(builder.build(), 30))
    assert not (builder._conda_envs_dir() / "e").exists()


def test_the_step_of_pip_is_watched_too(builder, monkeypatch):
    """Where the clock of the file server runs ahead, pip has a step of its own."""
    monkeypatch.setattr(entry, "clock_ahead", lambda folder: 60.0)
    monkeypatch.setattr(entry, "date_back", lambda folder: None)
    builder.conda(f'if [ "$1" = run ]; then {_GROWS}; fi')
    spec = b"dependencies: [python, {pip: [torch]}]\n"
    with pytest.raises(entry.EnvBuildError, match="is larger than 0.0195312 GB"):
        asyncio.run(
            asyncio.wait_for(
                builder._mamba_env_create("e", spec, builder.vars, wf="onnx"), 45
            )
        )


def test_a_look_that_is_cancelled_leaves_no_program(builder, tmp_path, monkeypatch):
    slow = tmp_path / "bin" / "du"
    slow.parent.mkdir()
    slow.write_text(f"#!/bin/sh\necho $$ > {tmp_path}/pid\nexec sleep 60\n")
    slow.chmod(0o755)
    monkeypatch.setenv("PATH", f"{slow.parent}{os.pathsep}{os.environ['PATH']}")

    async def go():
        look = asyncio.ensure_future(builder._du_bytes(tmp_path))
        while not (tmp_path / "pid").exists() or not (tmp_path / "pid").read_text():
            await asyncio.sleep(0.01)
        look.cancel()
        with pytest.raises(asyncio.CancelledError):
            await look
        await asyncio.sleep(0.2)

    asyncio.run(go())
    pid = int((tmp_path / "pid").read_text())
    stat = Path(f"/proc/{pid}/stat")
    assert not stat.exists() or stat.read_text().rsplit(")", 1)[1].split()[0] == "Z"


def test_the_next_build_works(builder):
    builder.conda(_GROWS)
    with pytest.raises(entry.EnvBuildError):
        asyncio.run(builder.build())
    builder.conda("head -c 5000000 /dev/zero > f")
    asyncio.run(builder.build())
    assert builder._env_is_ready("e")
    assert 5_000_000 <= builder._env_size("e") < 8 * _MB


def test_what_is_too_large_at_the_end_is_not_kept(builder):
    """Too quick for a look in between."""
    builder._CONDA_ENV_LOOK_S = 60
    builder.conda("head -c 30000000 /dev/zero > f")
    with pytest.raises(entry.EnvBuildError, match="is larger than 0.0195312 GB"):
        asyncio.run(builder.build())
    assert not (builder._conda_envs_dir() / "e").exists()


def test_a_build_that_fails_says_why_and_not_that_it_is_large(builder):
    builder.conda("echo no such package >&2; exit 3")
    with pytest.raises(entry.EnvBuildError, match="no such package"):
        asyncio.run(builder.build())


@pytest.mark.parametrize("value, limit", [("45", 45.0), (None, 30.0)])
def test_the_limit_is_a_setting(monkeypatch, value, limit):
    monkeypatch.delenv("CONDA_ENV_MAX_GB", raising=False)
    if value:
        monkeypatch.setenv("CONDA_ENV_MAX_GB", value)

    async def made():
        return _ENTRY(None)._conda_env_max_gb

    assert asyncio.run(made()) == limit


# --- room for all of them -------------------------------------------------------


def _put(builder, name, gb=None, age_days=0.0, finished=True):
    folder = builder._conda_envs_dir() / name
    folder.mkdir(parents=True)
    if finished:
        builder._mark_env_complete(name, None if gb is None else int(gb * 1024**3))
    os.utime(folder, (time.time() - age_days * 86400,) * 2)


def _there(builder):
    return sorted(p.name for p in builder._conda_envs_dir().iterdir())


def test_room_is_made_by_the_written_sizes(builder, monkeypatch):
    async def measured(*_, **__):
        raise AssertionError("the folder was measured")

    monkeypatch.setattr(builder, "_du_bytes", measured)
    for name, gb, age in (("a", 50, 3), ("b", 30, 2), ("c", 30, 1), ("d", 1, 9)):
        _put(builder, name, gb, age)
    asyncio.run(builder._evict_lru_if_over_budget(["d"], builder.vars))
    assert _there(builder) == ["b", "c", "d"]


def test_an_environment_without_a_size_counts_as_ten_gb(builder):
    """Those from before the sizes were written."""
    for i in range(12):
        _put(builder, f"old{i:02d}", age_days=20 - i, finished=i % 2 == 0)
    asyncio.run(builder._evict_lru_if_over_budget([], builder.vars))
    assert _there(builder) == [f"old{i:02d}" for i in range(2, 12)]


# --- what is ready waits for nobody ----------------------------------------------


@pytest.fixture
def two_models(builder, monkeypatch):
    """One model for each weight format, its environment named after it."""
    weights = types.SimpleNamespace(onnx="ready", torchscript="new")
    spec = types.ModuleType("bioimageio.spec")
    spec.load_description = lambda path: types.SimpleNamespace(weights=weights)
    monkeypatch.setitem(sys.modules, "bioimageio", types.ModuleType("bioimageio"))
    monkeypatch.setitem(sys.modules, "bioimageio.spec", spec)
    builder._compute_conda_env_name = lambda wf, model: (wf, b"")
    builder._python_cap_note = lambda wf: None

    def ask(only, job=None):
        return builder._prebuild_conda_envs("/m/rdf.yaml", "m", job, only=only)

    builder.ask = ask
    return builder


def test_a_ready_environment_does_not_wait_for_a_build(two_models):
    _put(two_models, "ready", 1, age_days=6)

    async def go():
        async with two_models._env_build_lock:  # somebody builds
            job = {"env_started_ts": None}
            names = await asyncio.wait_for(two_models.ask("onnx", job), 5)
            assert names == ["ready"] and job["env_started_ts"]
            assert two_models._inuse_env_names() == {"ready"}
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(two_models.ask("torchscript"), 0.05)

    asyncio.run(go())
    age = time.time() - (two_models._conda_envs_dir() / "ready").stat().st_mtime
    assert age < 60  # used now, so it is the last to go


def test_one_that_was_taken_since_it_was_chosen_is_not_removed(two_models):
    """The weekly removal chooses first and removes a moment later."""
    _put(two_models, "ready", 1, age_days=9)

    async def go():
        sweep = two_models._sweep_old_envs_if_due(two_models.vars)
        remove, taken = two_models._mamba_env_remove, []

        async def later(name, env_vars):
            taken.append(await two_models.ask("onnx"))
            await remove(name, env_vars)

        two_models._mamba_env_remove = later
        await sweep
        assert taken == [["ready"]]

    asyncio.run(go())
    assert two_models._env_is_ready("ready")


def test_one_that_nobody_uses_goes_after_a_week(two_models):
    _put(two_models, "ready", 1, age_days=9)
    asyncio.run(two_models._sweep_old_envs_if_due(two_models.vars))
    assert _there(two_models) == []
