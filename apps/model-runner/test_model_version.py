"""Pinning a model version: the cache key, the request params, the resolver,
and the id refusal that stops a version smuggled into ``model_id``.

The defect this guards: model-runner 2.11.29 had no way to choose a
model version, so a zoo update (idealistic-eagle 0.1.0 -> 0.2.0) silently
changed predictions, and ``get_model_rdf('idealistic-eagle?version=v0')``
returned the artifact's JSON record as an "RDF" with no version and no
weights, without raising.
"""

import asyncio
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

    def __init__(self, versions, manifests, absent=False):  # no super(): no disk
        self._versions = versions
        self._manifests = manifests
        self._absent = absent
        self.calls = []

    async def _get_url_with_retry(self, url, params):
        self.calls.append(dict(params))
        if self._absent:
            return _Resp(404, {"detail": "Artifact not found"})
        name = params.get("version")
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
    assert "v0 (= 0.1.0)" in str(err.value) and "v1 (= 0.2.0)" in str(err.value)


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
    assert "provenance" not in after["result"] and "model" not in after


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
