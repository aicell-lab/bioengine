"""``infer(custom_environment=True)``: a model runs in the environment that it names."""

import asyncio
import os
import sys
import types
from pathlib import Path

import pytest
import yaml

import entry
import parts
import runtime

_ENTRY = entry.EntryDeployment.func_or_class
_RUNTIME = runtime.RuntimeDeployment.func_or_class

_OWN = {"source": "weights.pt", "dependencies": {"source": "environment.yaml"}}
_OLD = {"source": "weights.pt", "dependencies": "conda:environment.yaml"}
_NONE = {"source": "weights.pt"}


def _rdf(tmp_path, **weights):
    path = tmp_path / "rdf.yaml"
    path.write_text(yaml.safe_dump({"weights": weights}))
    return str(path)


# --- which weights --------------------------------------------------------------


@pytest.mark.parametrize("entry_of_weights", [_OWN, _OLD])
def test_the_weights_that_name_an_environment_are_taken(tmp_path, entry_of_weights):
    path = _rdf(tmp_path, onnx=_NONE, pytorch_state_dict=entry_of_weights)
    chosen = _ENTRY._own_environment_weights("m", path, None)
    assert chosen == "pytorch_state_dict"
    assert _ENTRY._own_environment_weights("m", path, chosen) == chosen


@pytest.mark.parametrize(
    "weights, asked, says",
    [
        ({"onnx": _NONE}, None, "names no environment of its own"),
        ({"onnx": _NONE, "torchscript": _OWN}, "onnx", "these do: torchscript"),
        ({"onnx": _OWN, "torchscript": _OWN}, None, "choose one with weights_format"),
    ],
)
def test_what_cannot_be_meant_is_said(tmp_path, weights, asked, says):
    with pytest.raises(ValueError, match=says):
        _ENTRY._own_environment_weights("m", _rdf(tmp_path, **weights), asked)


def test_a_server_without_conda_says_so_at_once(monkeypatch):
    monkeypatch.setattr(entry, "resolve_conda_binary", lambda: None)
    with pytest.raises(RuntimeError, match="none of mamba, conda"):
        _ENTRY._own_environment_possible("m")


def test_a_server_that_cannot_limit_a_build_says_so_at_once(monkeypatch):
    monkeypatch.setattr(entry, "resolve_conda_binary", lambda: "mamba")
    asked = []
    monkeypatch.setattr(entry, "may_run", lambda *a, **k: asked.append((a, k)))
    _ENTRY._own_environment_possible("bioimage-io/m")
    assert asked == [(("m",), {"build": True})]


# --- the entry, from the call to the runtime --------------------------------------


class _Package:
    latest_remote_modified = 5.0

    def __init__(self, source):
        self.source = source

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        return False


class _Entry:
    def __init__(self, source, fails=None):
        self._board = None
        self._inference_dir = None
        self._env_inuse, self._infer_jobs, self._test_jobs = {}, {}, {}
        self.calls, self.states, self.noted, self.built = [], [], [], []
        self.fails = fails
        self.model_cache = self
        self.package = _Package(source)
        for name in (
            "_execute_infer",
            "_update_infer_job",
            "_release_inuse_envs",
            "_acquire_inuse_envs",
            "_inuse_env_names",
            "_env_queue_position",
        ):
            setattr(self, name, getattr(_ENTRY, name).__get__(self))
        self._own_environment_weights = _ENTRY._own_environment_weights

    async def get_model_package(self, **_):
        return self.package

    async def _localize_files(self, *_):
        pass

    async def _persist_infer_job(self, job):
        self.states.append(job["state"])

    async def _prebuild_conda_envs(self, rdf_path, model_id, job, only):
        self.built.append(only)
        if self.fails == "build":
            raise RuntimeError("no such package")
        self._acquire_inuse_envs(["abc"])
        return ["abc"]

    async def _dispatch_predict(self, **call):
        self.calls.append(call)
        assert self._inuse_env_names() == ({"abc"} if self.built else set())
        if self.fails == "run":
            raise RuntimeError("ModuleNotFoundError: No module named 'x'")

    async def _note_unservable_environment(self, *a):
        self.noted.append(a)

    def infer(self, custom_environment, weights_format=None, model_id="m"):
        job = dict.fromkeys(
            "model_download_ts env_setup_ts running_ts completed_at env_started_ts "
            "run_started_ts result".split()
        )
        job.update(job_id="r", state="queued")
        asyncio.run(
            self._execute_infer(
                job=job,
                model_id=model_id,
                weights_format=weights_format,
                default_blocksize_parameter=None,
                sample_id="s",
                cache="reuse",
                overrides={},
                custom_environment=custom_environment,
            )
        )
        return job


def test_the_model_runs_in_its_environment(tmp_path):
    e = _Entry(_rdf(tmp_path, onnx=_NONE, torchscript=_OWN))
    job = e.infer(True)
    assert e.states == ["model_download", "env_setup", "running", "completed"]
    assert job["env_setup_ts"] is not None
    assert e.built == ["torchscript"]
    (call,) = e.calls
    assert call["python_env"] == "own:abc"
    assert call["weights_format"] == "torchscript"
    assert e._inuse_env_names() == set()


def test_without_it_nothing_is_built(tmp_path):
    e = _Entry(_rdf(tmp_path, torchscript=_OWN))
    e.infer(False)
    e.infer(False, model_id="famous-fish")
    assert e.states[:3] == ["model_download", "running", "completed"]
    assert not e.built
    assert [c["python_env"] for c in e.calls] == [None, "cellpose3"]


@pytest.mark.parametrize("fails", ["build", "run"])
def test_a_failure_gives_the_environment_back_and_blames_nobody(tmp_path, fails):
    """A package that is missing in the model's environment says nothing about ours."""
    e = _Entry(_rdf(tmp_path, torchscript=_OWN), fails)
    job = e.infer(True)
    assert job["state"] == "failed"
    assert e._inuse_env_names() == set()
    assert not e.noted


def test_but_a_failure_in_ours_is_still_noted(tmp_path):
    e = _Entry(_rdf(tmp_path, torchscript=_OWN), "run")
    e.infer(False)
    assert len(e.noted) == 1


def test_a_loaded_environment_is_in_use(tmp_path):
    """The model stays loaded after its call, and imports some packages only later."""
    e = _Entry("")
    e._board = parts.Board(tmp_path)
    e._board.write("x", python_env="own:abc")
    e._board.write("y", python_env="cellpose3")
    e._board.write("z")
    assert e._inuse_env_names() == {"abc"}


def test_tests_and_inferences_wait_for_the_same_build():
    e = _Entry("")
    base = {"state": "env_setup", "env_started_ts": None}
    e._test_jobs = {"t": {**base, "env_setup_ts": 1, "env_started_ts": 1}}
    first = {**base, "env_setup_ts": 2}
    second = {**base, "env_setup_ts": 3}
    e._infer_jobs = {"a": first, "b": second}
    assert e._env_queue_position(first) == 1
    assert e._env_queue_position(second) == 2


def _builder(monkeypatch, there):
    """The real pre-build, for a model with two weights that each name one."""
    weights = types.SimpleNamespace(onnx="o", torchscript="t")
    spec = types.ModuleType("bioimageio.spec")
    spec.load_description = lambda path: types.SimpleNamespace(weights=weights)
    monkeypatch.setitem(sys.modules, "bioimageio", types.ModuleType("bioimageio"))
    monkeypatch.setitem(sys.modules, "bioimageio.spec", spec)
    did = []

    class _Builder:
        _env_build_lock = asyncio.Lock()
        _prebuild_conda_envs = _ENTRY._prebuild_conda_envs
        _compute_conda_env_name = staticmethod(lambda wf, model: ("env-" + wf, b""))
        _python_cap_note = staticmethod(lambda wf: None)
        _mamba_env_vars = staticmethod(dict)
        _touch_env = staticmethod(lambda name: did.append("used " + name))
        _env_python_version = staticmethod(lambda name: "3.11")
        _acquire_inuse_envs = staticmethod(
            lambda names: did.append("taken " + " ".join(names))
        )

        async def _sweep_old_envs_if_due(self, env_vars):
            did.append("sweep")

        async def _evict_lru_if_over_budget(self, needed, env_vars):
            did.append("make room for " + " ".join(sorted(needed)))

        def _env_is_ready(self, name):
            return name in there

        async def _mamba_env_exists(self, name, env_vars):
            return name in there

        async def _mamba_env_create(self, name, *_, wf):
            did.append("build " + name)

    return _Builder(), did


def test_only_one_environment_is_built_for_an_inference(monkeypatch, tmp_path):
    b, did = _builder(monkeypatch, set())
    path = str(tmp_path / "m/rdf.yaml")
    assert asyncio.run(b._prebuild_conda_envs(path, "m", only="onnx")) == ["env-o"]
    assert [d for d in did if d.startswith("build")] == ["build env-o"]
    assert sorted(asyncio.run(b._prebuild_conda_envs(path, "m"))) == ["env-o", "env-t"]


def test_room_is_made_only_when_something_is_built(monkeypatch, tmp_path):
    """To measure the folder takes minutes at KTH, and would come before every image."""
    b, did = _builder(monkeypatch, {"env-t"})
    path = str(tmp_path / "m/rdf.yaml")
    assert asyncio.run(b._prebuild_conda_envs(path, "m", only="torchscript"))
    assert did == ["taken env-t", "used env-t"]
    did.clear()
    asyncio.run(b._prebuild_conda_envs(path, "m"))
    # What is there is marked as used before anything is removed.
    assert did[:4] == [
        "used env-t",
        "sweep",
        "make room for env-o env-t",
        "build env-o",
    ]


# --- the runtime ------------------------------------------------------------------


@pytest.fixture
def replica(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    r = object.__new__(_RUNTIME)
    r._ensure_nodeps_overlay = lambda: "/overlay"
    return r


def test_the_python_of_the_environment_runs_the_model(replica, tmp_path):
    python = tmp_path / ".bioengine-conda" / "envs" / "abc" / "bin" / "python"
    with pytest.raises(RuntimeError, match="send the image again"):
        replica._interpreter("own:abc")
    python.parent.mkdir(parents=True)
    python.write_text("")
    assert replica._interpreter("own:abc") == str(python)
    assert replica._interpreter(None) == sys.executable


def test_nothing_of_this_replica_leaks_into_it(replica, tmp_path, monkeypatch):
    for name in ("PYTHONPATH", "PYTHONHOME", "LD_LIBRARY_PATH"):
        monkeypatch.setenv(name, "/ours")
    env = replica._inference_child_env("own:abc")
    root = str(tmp_path / ".bioengine-conda" / "envs" / "abc")
    assert not {"PYTHONPATH", "PYTHONHOME", "LD_LIBRARY_PATH"} & set(env)
    assert env["PATH"].startswith(root + "/bin" + os.pathsep)
    assert (env["CONDA_PREFIX"], env["PYTHONNOUSERSITE"]) == (root, "1")
    assert replica._inference_child_env("cellpose3")["PYTHONPATH"] == "/ours"


def test_the_entry_and_the_runtime_mean_the_same_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    e = object.__new__(_ENTRY)
    expected = Path(e._conda_envs_dir()) / "abc" / "bin" / "python"
    assert runtime.own_environment_python("abc") == expected


def test_the_refusal_names_the_way():
    text = entry._unservable_environment_refusal("m", "No module named 'micro_sam'")
    assert "custom_environment=True to infer()" in text
