"""Pinning a model version: the cache key, the request params, the resolver,
and the id refusal that stops a version smuggled into ``model_id``.

Row 1559. The defect this guards: model-runner 2.11.29 had no way to choose a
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
