"""Pinning a model version: the cache key, the request params, the resolver,
and the id refusal that stops a version smuggled into ``model_id``.

The defect this guards: model-runner 2.11.29 had no way to choose a
model version, so a zoo update (idealistic-eagle 0.1.0 -> 0.2.0) silently
changed predictions, and ``get_model_rdf('idealistic-eagle?version=v0')``
returned the artifact's JSON record as an "RDF" with no version and no
weights, without raising.
"""

import asyncio
import inspect
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import entry  # noqa: E402
from model_cache.cache import (  # noqa: E402
    ModelCache,
    ModelVersionError,
    UnknownModelError,
    artifact_params,
)

_ENTRY_CLS = entry.EntryDeployment.func_or_class


# --- cache key and params ---------------------------------------------------


def test_an_unpinned_package_keeps_the_bare_alias_directory():
    """The layout every running replica reads. Changing it would re-download
    every cached model on the next roll."""
    assert ModelCache.package_key("idealistic-eagle") == "idealistic-eagle"
    assert ModelCache.package_key("idealistic-eagle", None) == "idealistic-eagle"


def test_two_versions_get_two_directories():
    v0 = ModelCache.package_key("idealistic-eagle", "v0")
    v1 = ModelCache.package_key("idealistic-eagle", "v1")
    assert v0 != v1
    assert v0 != ModelCache.package_key("idealistic-eagle")


def test_unpinned_params_are_unchanged():
    assert artifact_params(False) == {"stage": "false"}
    assert artifact_params(True) == {"stage": "true"}


def test_a_pinned_version_is_always_a_committed_one():
    """``stage=True`` with a version would ask for a staged draft that has no
    version name; the pin wins."""
    assert artifact_params(True, "v0") == {"stage": "false", "version": "v0"}


# --- resolver ---------------------------------------------------------------


class _Resp:
    def __init__(self, status, payload):
        self.status_code = status
        self._payload = payload
        self.text = json.dumps(payload)

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


class _FakeHypha(ModelCache):
    """The resolver's only collaborator is ``_get_url_with_retry``."""

    def __init__(self, versions, manifests, absent=False, rdfs=None):  # no disk
        self._versions = versions
        self._manifests = manifests
        self._absent = absent
        self._rdfs = rdfs or {}
        self.calls = []

    async def _get_url_with_retry(self, url, params):
        self.calls.append(dict(params))
        if self._absent:
            return _Resp(404, {"detail": "Artifact not found"})
        name = params.get("version")
        if url.endswith("/bioimageio.yaml"):
            return _Resp(404, {"detail": "no such file"})
        if url.endswith("/rdf.yaml"):
            rdf = self._rdfs.get(name, f"version: '{self._manifests.get(name)}'")
            resp = _Resp(200 if rdf else 503, {})
            resp.text = rdf
            return resp
        if name is None:
            return _Resp(200, {"versions": [{"version": v} for v in self._versions]})
        return _Resp(200, {"manifest": {"version": self._manifests[name]}})


EAGLE = dict(versions=["v0", "v1"], manifests={"v0": "0.1.0", "v1": "0.2.0"})


@pytest.mark.parametrize(
    "asked, name, rdf",
    [("v0", "v0", "0.1.0"), ("0.1.0", "v0", "0.1.0"), ("0.2.0", "v1", "0.2.0")],
)
def test_a_version_resolves_by_name_or_by_the_models_own_version(asked, name, rdf):
    got = asyncio.run(_FakeHypha(**EAGLE).resolve_version("idealistic-eagle", asked))
    assert got == {"hypha_version": name, "rdf_version": rdf}


def test_an_unknown_version_is_refused_and_lists_what_exists():
    """Never substituted: a silently different version is the defect."""
    with pytest.raises(ModelVersionError) as err:
        asyncio.run(_FakeHypha(**EAGLE).resolve_version("idealistic-eagle", "0.3.0"))
    assert "v0 (= 0.1.0;" in str(err.value) and "v1 (= 0.2.0;" in str(err.value)


def _rdf(version, sha):
    head = f"version: {version}\n" if version else ""
    return f"{head}weights:\n  torchscript: {{source: w.pt, sha256: {sha}}}\n"


#: Two published models as they are: the version in the manifest is not the one
#: in the RDF file that runs, and two versions may carry the same one.
RAT = dict(
    versions=["v0", "v2", "v3"],
    manifests={"v0": "1.2", "v2": "1.2", "v3": "1.2"},
    rdfs={
        "v0": _rdf(None, "899597423f00"),
        "v2": _rdf("'1.2'", "cf8dfed81300"),
        "v3": _rdf("'1.2'", "cf8dfed81300"),
    },
)
RHINO = dict(
    versions=["v0", "v1"],
    manifests={"v0": "0.1.1", "v1": "0.1.1"},
    rdfs={"v0": _rdf("0.1.0", "11d0b7939500"), "v1": _rdf("0.3.2", "5daa0ad85000")},
)


def _resolve(zoo, asked):
    return asyncio.run(_FakeHypha(**zoo).resolve_version("m", asked))


def test_a_version_carried_by_two_is_refused_with_both_named():
    """Even with the same weights: another file may differ."""
    with pytest.raises(ModelVersionError, match="ambiguous") as err:
        _resolve(RAT, "1.2")
    text = str(err.value)
    assert "v2 (= 1.2; weights sha256: torchscript cf8dfed813)" in text
    assert "v3 (= 1.2" in text and "v0" not in text


def test_the_rdf_file_decides_not_the_manifest():
    assert _resolve(RHINO, "0.3.2")["hypha_version"] == "v1"
    assert _resolve(RHINO, "0.1.0")["hypha_version"] == "v0"
    with pytest.raises(ModelVersionError, match="has no version '0.1.1'"):
        _resolve(RHINO, "0.1.1")


def test_a_version_name_is_exact_whatever_the_rdf_says():
    assert _resolve(RAT, "v0") == {"hypha_version": "v0", "rdf_version": None}
    assert _resolve(RAT, "v3") == {"hypha_version": "v3", "rdf_version": "1.2"}


def test_an_unreadable_version_blocks_a_match_it_might_contradict():
    zoo = {**RHINO, "rdfs": {**RHINO["rdfs"], "v0": ""}}
    with pytest.raises(ModelVersionError, match="v0 .RDF not readable"):
        _resolve(zoo, "0.3.2")
    assert _resolve(zoo, "v1")["hypha_version"] == "v1"


def test_an_unquoted_version_is_not_read_as_a_number():
    zoo = dict(versions=["v0"], manifests={}, rdfs={"v0": _rdf("1.10", "a")})
    assert _resolve(zoo, "1.10")["hypha_version"] == "v0"
    with pytest.raises(ModelVersionError):
        _resolve(zoo, "1.1")


# --- the public signatures --------------------------------------------------


@pytest.mark.parametrize(
    "method, before",
    [
        (
            "infer",
            "model_id inputs weights_format default_blocksize_parameter sample_id "
            "cache preprocessing postprocessing return_download_url",
        ),
        ("test", "model_id stage custom_environment cache"),
        ("get_model_rdf", "model_id stage"),
    ],
)
def test_positional_callers_from_before_the_pin_still_bind_the_same(method, before):
    names = list(inspect.signature(getattr(_ENTRY_CLS, method)).parameters)
    names = [n for n in names if n not in ("self", "context")]
    assert names == before.split() + ["model_version"]


# --- a pin reaches the model that runs --------------------------------------


class _Package:
    def __init__(self, root, version):
        self.package_path = root
        self.source = str(root / "rdf.yaml")
        self.latest_remote_modified = 1.0
        self.hypha_version = version

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


class _TwoVersions(_FakeHypha):
    """The resolver above, plus packages on disk: ``v1`` unless pinned."""

    def __init__(self, tmp_path):
        super().__init__(**EAGLE)
        self.root = tmp_path / "models"
        for name, version in EAGLE["manifests"].items():
            (self.root / name).mkdir(parents=True)
            (self.root / name / "rdf.yaml").write_text(
                f"version: {version}\nweights: {{}}\n"
            )

    async def get_model_package(self, *, version=None, **kw):
        return _Package(self.root / (version or "v1"), version or "v1")


class InferSelf:
    """Just enough of the entry to run ``infer()`` to the end without Ray."""

    def __init__(self, tmp_path, model_cache=None):
        self._inference_dir = tmp_path / "inference"
        self._infer_jobs = {}
        self.model_cache = model_cache or _TwoVersions(tmp_path)
        self.persisted = []
        self.ran = []

    def __getattr__(self, name):
        # As Python would bind it: a method to self, a staticmethod to nothing.
        attribute = inspect.getattr_static(_ENTRY_CLS, name)
        bind = getattr(type(attribute), "__get__", None)
        return bind(attribute, self, _ENTRY_CLS) if bind else attribute

    async def _read_rdf_for_preflight(self, model_id, **kw):
        return None, None

    async def _unservable_environment_error(self, model_id, rdf):
        return None

    async def _note_unservable_environment(self, *args):
        return None

    async def _localize_hf_weights(self, package, model_id):
        return None

    async def _persist_infer_job(self, job):
        self.persisted.append(json.dumps(job["provenance"], allow_nan=False))

    async def _dispatch_predict(self, request_id, **kw):
        self.ran.append(Path(kw["rdf_path"]).parent.name)


def call_infer(me, **kw):
    args = dict(
        weights_format=None,
        model_version=None,
        default_blocksize_parameter=None,
        sample_id="sample",
        cache="check",
        preprocessing=None,
        postprocessing=None,
        return_download_url=False,
    )
    args.update(kw)
    return _ENTRY_CLS.infer(me, **args)


def run_infer(me, **kw):
    """Submit, wait for the background task, return the job."""

    async def go():
        request_id = await call_infer(me, model_id="idealistic-eagle", **kw)
        await me._infer_jobs[request_id]["_task"]
        return me._infer_jobs[request_id]

    return asyncio.run(go())


@pytest.mark.parametrize("asked", ["v0", "0.1.0"])
def test_a_pinned_infer_runs_that_version_and_reports_it(tmp_path, asked):
    import numpy as np

    me = InferSelf(tmp_path)
    job = run_infer(me, inputs=np.zeros((2, 2)), model_version=asked)
    assert job["state"] == "completed", job["result"]
    assert me.ran == ["v0"], "the version that ran, not the one recorded"
    model = job["provenance"]["model"]
    assert (model["hypha_version"], model["rdf_version"]) == ("v0", "0.1.0")
    assert model["requested_version"] == asked


def test_an_unpinned_infer_runs_the_newest_and_names_it(tmp_path):
    import numpy as np

    me = InferSelf(tmp_path)
    model = run_infer(me, inputs=np.zeros((2, 2)))["provenance"]["model"]
    assert me.ran == ["v1"] and "hypha_version_reason" not in model
    assert (model["hypha_version"], model["rdf_version"]) == ("v1", "0.2.0")
    assert model["requested_version"] is None


@pytest.mark.parametrize(
    "asked, expected",
    [
        (dict(), "v1"),
        (dict(version="v0"), "v0"),
        (dict(cache="reuse", version="v0"), "v0"),
        (dict(cache="reuse"), None),
    ],
    ids=["newest", "pinned", "pinned-reuse", "reuse-did-not-look"],
)
def test_a_package_knows_which_version_it_is(tmp_path, asked, expected):
    class _Cache(ModelCache):
        def __init__(self):  # no super(): no network, no scan
            self.cache_dir, self.replica_id = tmp_path, "r"

        async def _get_url_with_retry(self, url, params):
            resp = _Resp(200, None)
            resp.text = json.dumps(
                {"manifest": {}, "versions": [{"version": "v0"}, {"version": "v1"}]}
            )
            return resp

        async def _create_package(self, *a, **kw):
            return None

        async def _get_latest_remote_modified_time(self, path):
            return 1.0

    (tmp_path / "m").mkdir()
    (tmp_path / "m@v0").mkdir()
    package = asyncio.run(
        _Cache().get_model_package("m", stage=False, allow_unpublished=False, **asked)
    )
    assert package.hypha_version == expected


def _run_test(tmp_path, pinned):
    from test_custom_env_refusal import _PASSING_REPORT, _Harness

    zoo = _TwoVersions(tmp_path)
    harness = _Harness(zoo.root / "v1" / "rdf.yaml", report=_PASSING_REPORT)
    harness.model_cache = zoo
    harness.uploads = []

    class _Artifacts:
        async def read(self, *a, **kw):
            versions = [{"version": "v0"}, {"version": "v1"}]
            return {"versions": versions, "manifest": {"status": "accepted"}}

    async def upload(model_id, stage, report):
        harness.uploads.append(model_id)
        return True

    async def may_publish(model_id, caller):
        return True

    harness.artifact_manager = _Artifacts()
    harness._upload_test_report = upload
    harness._caller_may_publish = may_publish
    harness._WEIGHTS_SHA_MEMO = _ENTRY_CLS._WEIGHTS_SHA_MEMO
    harness._served_model_identity = _ENTRY_CLS._served_model_identity.__get__(harness)

    async def go():
        resolved = await zoo.resolve_version("m", "v0") if pinned else None
        return await harness._execute_test(
            job=harness._new_test_job("idealistic-eagle", False),
            model_id="idealistic-eagle",
            stage=False,
            custom_environment=False,
            cache="skip",
            caller={},
            resolved_version=resolved,
            requested_version="v0" if pinned else None,
        )

    return harness, asyncio.run(go())


def test_a_pinned_test_runs_that_version_and_is_never_published(tmp_path):
    harness, report = _run_test(tmp_path, pinned=True)
    assert Path(harness.runtime.calls[0]["rdf_path"]).parent.name == "v0"
    assert report["provenance"]["model"]["hypha_version"] == "v0"
    assert harness.uploads == [] and report["published"] is False


def test_the_same_test_without_a_pin_is_published(tmp_path):
    """The control: without it, a harness that never publishes would pass."""
    harness, report = _run_test(tmp_path, pinned=False)
    assert Path(harness.runtime.calls[0]["rdf_path"]).parent.name == "v1"
    assert report["provenance"]["model"]["hypha_version"] == "v1"
    assert harness.uploads == ["idealistic-eagle"] and report["published"] is True


def test_an_unknown_model_is_reported_as_one():
    with pytest.raises(UnknownModelError):
        asyncio.run(
            _FakeHypha(**EAGLE, absent=True).resolve_version("no-such-model", "v0")
        )


# --- the id refusal ---------------------------------------------------------


class _Entry:
    _MODELS_WORKSPACE = "bioimage-io"


def _normalize(model_id):
    return _ENTRY_CLS._normalize_model_id(_Entry(), model_id)


@pytest.mark.parametrize(
    "bad",
    [
        "idealistic-eagle?version=v0",  # measured: returned an empty RDF, no error
        "idealistic-eagle:v0",
        "idealistic-eagle@v0",
        "idealistic-eagle#v0",
        "bioimage-io/idealistic-eagle?version=v0",
        "idealistic eagle",
    ],
)
def test_a_version_cannot_be_smuggled_into_the_model_id(bad):
    with pytest.raises(ValueError, match="model_version"):
        _normalize(bad)


@pytest.mark.parametrize(
    "good, expected",
    [
        ("affable-shark", "affable-shark"),
        ("bioimage-io/affable-shark", "affable-shark"),
        ("idealistic-eagle", "idealistic-eagle"),
    ],
)
def test_ordinary_ids_still_normalise(good, expected):
    """Control: the refusal must not touch a real alias."""
    assert _normalize(good) == expected


# --- test() takes a pin too -------------------------------------------------


class _TestSelf:
    """Just enough of the entry for ``test()`` to reach its version check."""

    _MODELS_WORKSPACE = "bioimage-io"

    def __init__(self, resolver):
        self.model_cache = resolver
        self.jobs = []

    def _normalize_model_id(self, model_id):
        return _ENTRY_CLS._normalize_model_id(self, model_id)

    def _new_test_job(self, model_id, custom_environment):  # pragma: no cover
        self.jobs.append(model_id)
        raise AssertionError("a refused pin must not queue a run")


def _call_test(self, **kw):
    args = dict(stage=False, custom_environment=False, cache="check", context=None)
    args.update(kw)
    return asyncio.run(_ENTRY_CLS.test(self, **args))


def test_a_pinned_test_refuses_stage_true_before_resolving_anything():
    fake = _FakeHypha(**EAGLE)
    me = _TestSelf(fake)
    with pytest.raises(ValueError, match="stage=True"):
        _call_test(me, model_id="idealistic-eagle", model_version="v0", stage=True)
    assert fake.calls == [] and me.jobs == []


def test_a_pinned_test_with_an_unknown_version_is_refused_before_queueing():
    me = _TestSelf(_FakeHypha(**EAGLE))
    with pytest.raises(ModelVersionError):
        _call_test(me, model_id="idealistic-eagle", model_version="9.9.9")
    assert me.jobs == []


# --- the record a caller reads back -----------------------------------------


def _progress(job):
    inst = object.__new__(_ENTRY_CLS)
    inst._stage_timeline = lambda _job: {}
    return _ENTRY_CLS._infer_job_progress(inst, job)


def _finished_job():
    job = _ENTRY_CLS._blank_infer_job(object.__new__(_ENTRY_CLS), "ij-t", "m", False)
    job.update(state="completed", run_started_ts=1.0, result={"output0": "u"})
    return job


def test_provenance_is_the_only_thing_added_to_what_a_caller_reads():
    """Existing callers must see no other change, and never find the record
    among the model's outputs."""
    job = _finished_job()
    assert job["provenance"] is None, "a recovered job is merged onto this skeleton"
    before = _progress(job)
    job["provenance"] = {"model": {"model_id": "m", "rdf_version": "0.1.0"}}
    after = _progress(job)
    assert after.pop("provenance") == {
        "model": {"model_id": "m", "rdf_version": "0.1.0"}
    }
    assert after == before
    # Pinned, because comparing the new code with itself would miss a second key.
    assert set(before) == set("state submitted_at completed_at result stages".split())
    assert "provenance" not in after["result"]


def test_the_record_survives_a_replica_replacement(tmp_path):
    """It is written with the job, so it must be JSON and must not be stripped."""
    job = _finished_job()
    job["provenance"] = {"model": {"model_id": "m", "weights": {"onnx": {}}}}
    inst = object.__new__(_ENTRY_CLS)
    inst._inference_dir = tmp_path
    _ENTRY_CLS._write_infer_job_file(inst, job)
    saved = json.loads((tmp_path / "ij-t" / _ENTRY_CLS._JOB_FILE_NAME).read_text())
    assert saved["provenance"] == job["provenance"]


def test_the_weights_hash_is_of_the_file_on_disk_not_the_declared_one(tmp_path):
    import hashlib
    import types

    (tmp_path / "w.pt").write_bytes(b"what is really there")
    (tmp_path / "rdf.yaml").write_text(
        "version: 0.2.0\nweights:\n"
        "  torchscript: {source: w.pt, sha256: declared}\n"
        "  onnx: {source: 'https://x/y.onnx', sha256: declared}\n"
    )
    package = types.SimpleNamespace(
        package_path=str(tmp_path), source=str(tmp_path / "rdf.yaml")
    )
    got = asyncio.run(
        _ENTRY_CLS._served_model_identity(object.__new__(_ENTRY_CLS), package)
    )
    real = hashlib.sha256(b"what is really there").hexdigest()
    assert got["rdf_version"] == "0.2.0"
    assert got["weights"]["torchscript"] == {
        "source": "w.pt",
        "sha256": real,
        "local": True,
    }
    assert got["weights"]["onnx"]["local"] is False
