"""Two faults in how the runner reads a model's RDF, both reported by users.

**Defect 2 — documentation came back as None for models that have it.**
RDF 0.5 writes a file reference either as a bare path (``documentation:
README.md``) or as a mapping carrying a checksum (``{"source": "README.md",
"sha256": ...}``). ``get_model_documentation`` assumed the string. A mapping is
truthy, so it passed the ``if not doc_path`` guard and was then interpolated
into the file URL as a Python dict repr::

    .../files/{'source': 'MitoNet.md', 'sha256': 'd4f8dc02...'}

which is not a path to anything. The request 404s and the 404 branch returns
None, so a model that *has* documentation reports having none. Measured against
the live collection on 2026-11-29: 26 of the 185 published models use the
mapping shape, and all 26 fetch HTTP 200 once ``source`` is resolved out of it.

**Defect 4 — an unknown model id was reported as a download failure.**
``get_model_rdf``'s docstring has always promised ``ValueError: If model_id is
invalid or model not found``, but every failure raised ``RuntimeError: Failed to
download RDF from <url>``, which sends the reader to look at the network
instead of at their own string.

The discriminator is the 404 body, and getting it wrong in the other direction
would be worse than the original bug: an existing model legitimately 404s on
the first RDF name tried, because ``affable-shark`` is served from ``rdf.yaml``
and has no ``bioimageio.yaml`` at all (measured the same day). So "any 404"
must not be read as "unknown model" —
``test_a_missing_FILE_on_a_real_model_is_not_an_unknown_model`` is the arm that
holds that line, and it is the one that passes before the fix as well as after.

The two body strings below are copied from live responses rather than invented;
they are the whole basis for telling the faults apart.

**How to read this module against a tree that predates the fix.** Measured on
e6d5f480 with only this file added: 19 failed, 4 passed. Those numbers are not
the evidence, and quoting them as if they were would overstate the module:

* **18 of the 26** are unit arms on helpers and a type that do not exist there.
  They fail by absence, which says nothing about behaviour.
* **8 of the 26 discriminate**, because they run through one of the THREE paths
  into a model — ``get_model_rdf``, ``_check_model_published_status`` (which is
  ``infer``'s) and ``_fetch_file_list`` (which is ``test``'s) — or through
  ``get_model_package``, which is what ``infer`` and ``test`` actually call.
  They fail on what the old code *does*: the documentation URL carrying a dict
  repr, and the error paths that came back as ``Failed to download`` /
  ``Failed to fetch file list`` / ``Failed to download manifest``.
* **The 8 that pass are the controls**, and they are the reason the above is
  worth anything: a string documentation field, a declared documentation file
  that is genuinely missing, a missing *file* on a real model, a 500, one
  same-shaped control per cache path, and a genuine fetch failure reaching the
  caller AS a fetch failure. Each describes behaviour the old code already had
  correct, so a change that broke it would be caught here rather than shipped.

**Where to aim a new arm.** Twice this module guarded the method that DETECTS a
bad id while a generic ``except Exception`` one hop up relabelled the result, so
the caller still saw a download failure. Aim at ``get_model_package`` — the call
``infer`` and ``test`` make — not at the method that raises.

Plain pytest: no Ray, no network, no GPU.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pytest
import yaml

import entry
from model_cache import cache as cache_module

_ENTRY_CLS = entry.EntryDeployment.func_or_class


def _method_of(cls, name: str, instance):
    return getattr(cls, name).__get__(instance)


# --- the two 404 bodies, measured against hypha.aicell.io on 2026-11-29 -----
#
#   GET /bioimage-io/artifacts/1/files/rdf.yaml?stage=false
#   GET /bioimage-io/artifacts/affable-shark/files/nope.yaml?stage=false
#
# Same status code, different fault. Truncated only where the storage
# backend's detail repeats itself.

BODY_ARTIFACT_ABSENT = '{"detail":"Artifact not found"}'
BODY_FILE_ABSENT = (
    'File not found, details: {"Error": {"Code": "NoSuchKey", "Message": '
    '"The specified key does not exist.", "Key": '
    '"bioimage-io/artifacts/019362ed-0513-7ba3-96d6-b05ebc32fca7/v0/nope.yaml"}}'
)


class _Response:
    """The slice of ``httpx.Response`` these paths touch."""

    def __init__(self, status_code: int, text: str = "") -> None:
        self.status_code = status_code
        self.text = text

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class _Cache:
    """Serves a queued response per requested URL and records what was asked."""

    def __init__(self, by_name: Dict[str, _Response]) -> None:
        self._by_name = by_name
        self.urls: List[str] = []

    async def _get_url_with_retry(self, url: str, params=None) -> _Response:
        self.urls.append(url)
        for name, response in self._by_name.items():
            if url.endswith(name):
                return response
        return _Response(404, BODY_ARTIFACT_ABSENT)

    async def raise_unresolved_model_id(self, model_id: str):
        """The REAL one, so these arms keep asserting the real wording.

        Bound from ``ModelCache`` rather than reimplemented: the thing under
        test is which error the app raises for an id that does not resolve,
        and a stub would assert the stub. The workspace probe is forced to
        "cannot answer", which is what keeps this offline — a unit test must
        not depend on whether some workspace exists today.
        """
        cache = cache_module.ModelCache.__new__(cache_module.ModelCache)

        async def _no_answer(_workspace):
            return None

        cache._workspace_is_reachable = _no_answer
        return await cache_module.ModelCache.raise_unresolved_model_id(cache, model_id)


class _Entry:
    """An EntryDeployment stand-in carrying only what these methods read."""

    _MODELS_WORKSPACE = "bioimage-io"

    def __init__(self, by_name: Dict[str, _Response]) -> None:
        self.server_url = "https://hypha.example"
        self.model_cache = _Cache(by_name)
        self._normalize_model_id = _method_of(_ENTRY_CLS, "_normalize_model_id", self)
        # Bind the two helpers ONLY where the class has them, so this stand-in
        # is usable against a tree that predates them. Binding them
        # unconditionally made every case in this module die of AttributeError
        # on such a tree — including the three controls below, which are
        # supposed to describe behaviour that already works. A control that
        # cannot run is not a control, and it reported RED for a reason that
        # had nothing to do with what it tests.
        # NOTE the two groups are bound DIFFERENTLY and must stay apart.
        # ``_is_artifact_absent`` and ``_rdf_file_source`` are staticmethods,
        # so the plain attribute IS callable. The URL helpers are instance
        # methods: assigning them unbound drops ``self`` and every call fails
        # with "missing 1 required positional argument", which looks like a
        # signature change in the app rather than a mis-wired stand-in.
        for name in ("_is_artifact_absent", "_rdf_file_source"):
            impl = getattr(_ENTRY_CLS, name, None)
            if impl is not None:
                setattr(self, name, impl)
        # Added when model ids grew a workspace half: ``get_model_rdf`` builds
        # its URL through these rather than interpolating the public
        # workspace.
        for name in ("_artifact_file_url", "_qualified_model_id"):
            if getattr(_ENTRY_CLS, name, None) is not None:
                setattr(self, name, _method_of(_ENTRY_CLS, name, self))

    def get_model_rdf(self, **kwargs):
        return _method_of(_ENTRY_CLS, "get_model_rdf", self)(**kwargs)

    def get_model_documentation(self, **kwargs):
        return _method_of(_ENTRY_CLS, "get_model_documentation", self)(**kwargs)


def _rdf_response(rdf: Dict[str, Any]) -> _Response:
    return _Response(200, yaml.safe_dump(rdf))


# =========================================================================
# Defect 2 — resolving a file reference
# =========================================================================


def test_the_mapping_shape_resolves_to_its_source():
    """The shape that broke 26 published models."""
    field = {"source": "MitoNet.md", "sha256": "d4f8dc02" + "0" * 56}
    assert _ENTRY_CLS._rdf_file_source(field) == "MitoNet.md"


def test_the_string_shape_is_returned_unchanged():
    assert _ENTRY_CLS._rdf_file_source("documentation.md") == "documentation.md"


@pytest.mark.parametrize(
    "field",
    [
        None,
        {},
        {"sha256": "abc"},  # a mapping with no source at all
        {"source": {"nested": "object"}},  # a source that is not a path
        {"source": None},
        ["README.md"],  # a list is neither shape
        42,
    ],
    ids=[
        "absent",
        "empty_mapping",
        "mapping_without_source",
        "source_is_a_mapping",
        "source_is_None",
        "a_list",
        "an_int",
    ],
)
def test_anything_that_is_not_a_usable_path_resolves_to_None(field):
    """None is what the ``if not doc_path`` guard needs to see.

    A mapping without a usable ``source`` must NOT come back as a truthy
    object: that is exactly how the dict repr reached the URL.
    """
    assert _ENTRY_CLS._rdf_file_source(field) is None


@pytest.mark.asyncio
async def test_the_documentation_url_carries_the_source_not_a_dict_repr():
    """RED before the fix: the URL contained ``{'source': ...}``."""
    rdf = {
        "type": "model",
        "documentation": {"source": "MitoNet.md", "sha256": "d4f8dc02" + "0" * 56},
    }
    app = _Entry(
        {
            "rdf.yaml": _rdf_response(rdf),
            "MitoNet.md": _Response(200, "# MitoNet\nreal documentation\n"),
        }
    )
    text = await app.get_model_documentation(model_id="stupendous-sheep")

    assert text == "# MitoNet\nreal documentation\n"
    # Both RDF names are excluded, not just the one that answered: the loop
    # probes ``bioimageio.yaml`` first and that request is recorded too.
    doc_urls = [
        u
        for u in app.model_cache.urls
        if not u.endswith(("bioimageio.yaml", "rdf.yaml"))
    ]
    assert len(doc_urls) == 1, doc_urls
    assert doc_urls[0].endswith("/files/MitoNet.md"), doc_urls[0]
    # The specific pre-fix symptom, asserted directly: no part of the mapping
    # may survive into the path.
    assert "sha256" not in doc_urls[0]
    assert "source" not in doc_urls[0]


@pytest.mark.asyncio
async def test_a_string_documentation_field_still_works_unchanged():
    """Control: 159 of the 185 published models use this shape.

    Without it, a change that resolved nothing at all would still satisfy the
    arm above.
    """
    rdf = {"type": "model", "documentation": "documentation.md"}
    app = _Entry(
        {
            "rdf.yaml": _rdf_response(rdf),
            "documentation.md": _Response(200, "plain string path\n"),
        }
    )
    text = await app.get_model_documentation(model_id="affable-shark")

    assert text == "plain string path\n"
    assert any(u.endswith("/files/documentation.md") for u in app.model_cache.urls)


@pytest.mark.asyncio
async def test_a_declared_documentation_file_that_is_missing_still_returns_None():
    """The documented contract, kept deliberately rather than tightened.

    ``romantic-shark`` declares ``documentation.md`` and the artifact 404s on
    it — 1 of a 40-model sample. Raising here would turn a working zoo model
    into an error for every caller, including the website, so the method keeps
    its documented ``Optional[str]`` contract.
    """
    rdf = {"type": "model", "documentation": "documentation.md"}
    app = _Entry(
        {
            "rdf.yaml": _rdf_response(rdf),
            "documentation.md": _Response(404, BODY_FILE_ABSENT),
        }
    )
    assert await app.get_model_documentation(model_id="romantic-shark") is None


# =========================================================================
# Defect 4 — telling "no such model" from "no such file"
# =========================================================================


def test_an_absent_artifact_is_recognised_from_its_body():
    assert _ENTRY_CLS._is_artifact_absent(_Response(404, BODY_ARTIFACT_ABSENT)) is True


def test_a_missing_file_inside_a_real_artifact_is_NOT_an_absent_artifact():
    """The discriminator. Reading this 404 as "unknown model" would break
    every model served from ``rdf.yaml``."""
    assert _ENTRY_CLS._is_artifact_absent(_Response(404, BODY_FILE_ABSENT)) is False


@pytest.mark.parametrize(
    "response",
    [None, _Response(200, "fine"), _Response(500, "Artifact not found")],
    ids=["no_response", "a_200", "a_500_whose_body_happens_to_say_it"],
)
def test_only_a_404_can_mean_an_absent_artifact(response):
    assert _ENTRY_CLS._is_artifact_absent(response) is False


def test_the_body_match_is_case_insensitive():
    assert _ENTRY_CLS._is_artifact_absent(_Response(404, "ARTIFACT NOT FOUND")) is True


@pytest.mark.asyncio
async def test_an_unknown_model_id_raises_ValueError_and_blames_the_id():
    """RED before the fix: this raised ``RuntimeError: Failed to download``."""
    app = _Entry({})  # every URL answers artifact-absent
    with pytest.raises(ValueError) as excinfo:
        await app.get_model_rdf(model_id="1")

    message = str(excinfo.value)
    assert "Unknown model '1'" in message
    assert "search_models" in message
    # It must not send the reader to the network. Matched against the OLD
    # message specifically: a bare "failed to download" substring test matches
    # this message's own closing sentence, which says the opposite.
    assert "Failed to download RDF from" not in message


@pytest.mark.asyncio
async def test_a_missing_FILE_on_a_real_model_is_not_an_unknown_model():
    """The regression guard, and it passes before the fix as well as after.

    ``affable-shark`` has no ``bioimageio.yaml``; the loop's first request 404s
    with the file-absent body and the second succeeds. A fix that read any 404
    as an unknown model would refuse the most-used model in the zoo.
    """
    rdf = {"type": "model", "name": "affable-shark"}
    app = _Entry(
        {
            "bioimageio.yaml": _Response(404, BODY_FILE_ABSENT),
            "rdf.yaml": _rdf_response(rdf),
        }
    )
    assert await app.get_model_rdf(model_id="affable-shark") == rdf
    assert len(app.model_cache.urls) == 2, app.model_cache.urls


@pytest.mark.asyncio
async def test_a_real_model_with_no_RDF_under_either_name_is_its_own_error():
    """Neither an unknown model nor a transport failure."""
    app = _Entry(
        {
            "bioimageio.yaml": _Response(404, BODY_FILE_ABSENT),
            "rdf.yaml": _Response(404, BODY_FILE_ABSENT),
        }
    )
    with pytest.raises(FileNotFoundError) as excinfo:
        await app.get_model_rdf(model_id="rdf-less-model")

    message = str(excinfo.value)
    assert "rdf-less-model" in message
    assert "bioimageio.yaml" in message and "rdf.yaml" in message


@pytest.mark.asyncio
async def test_a_server_error_is_still_reported_as_a_download_failure():
    """Control: the RuntimeError path must survive for real transport faults,
    or the fix would have replaced one misleading message with another."""
    app = _Entry({"bioimageio.yaml": _Response(500, "upstream exploded")})
    with pytest.raises(RuntimeError) as excinfo:
        await app.get_model_rdf(model_id="affable-shark")

    assert "Failed to download RDF" in str(excinfo.value)
    assert not isinstance(excinfo.value, (ValueError, FileNotFoundError))


@pytest.mark.asyncio
async def test_a_fully_qualified_id_is_normalised_before_being_reported():
    """The error names the id the artifact endpoint was actually asked for."""
    app = _Entry({})
    with pytest.raises(ValueError) as excinfo:
        await app.get_model_rdf(model_id="bioimage-io/not-a-model")

    assert "not-a-model" in str(excinfo.value)
    assert "bioimage-io/not-a-model" not in str(excinfo.value)


# =========================================================================
# Defect 4 on the path infer() and test() ACTUALLY TAKE
#
# The first round of this change fixed `get_model_rdf` only. Neither `infer`
# nor `test` calls it: both reach a model through
# `ModelCache._check_model_published_status`, which asked for the ARTIFACT
# (not a file inside it) and turned every non-2xx — including the
# artifact-absent 404 — into "Failed to download manifest from <url>". The
# users who reported this were running inference end to end, so a mistyped
# model id still blamed the network on the one path they used.
#
# These arms are on the cache, so a fix that only ever touches the entry
# deployment cannot satisfy them.
# =========================================================================


class _StubCacheResponses:
    """Serves queued responses to ModelCache._get_url_with_retry."""

    def __init__(self, response: _Response) -> None:
        self._response = response
        self.urls: List[str] = []

    async def __call__(self, url: str, params=None) -> _Response:
        self.urls.append(url)
        return self._response


def _cache_with(response: _Response):
    """A ModelCache bare enough to call the published-status check on."""
    cache = cache_module.ModelCache.__new__(cache_module.ModelCache)
    cache._get_url_with_retry = _StubCacheResponses(response)
    return cache


@pytest.mark.asyncio
async def test_an_unknown_model_id_on_the_infer_path_blames_the_id():
    """RED before the fix: RuntimeError 'Failed to download manifest'."""
    cache = _cache_with(_Response(404, BODY_ARTIFACT_ABSENT))
    check = _method_of(cache_module.ModelCache, "_check_model_published_status", cache)
    with pytest.raises(ValueError) as excinfo:
        await check(model_id="1", stage=False)

    message = str(excinfo.value)
    assert "Unknown model '1'" in message
    assert "search_models" in message
    assert "Failed to download manifest" not in message


@pytest.mark.asyncio
async def test_a_real_transport_failure_on_the_infer_path_still_says_download():
    """Control: the RuntimeError path must survive for genuine faults, or the
    fix has swapped one misleading message for another."""
    cache = _cache_with(_Response(500, "upstream exploded"))
    check = _method_of(cache_module.ModelCache, "_check_model_published_status", cache)
    with pytest.raises(RuntimeError) as excinfo:
        await check(model_id="affable-shark", stage=False)

    assert "Failed to download manifest" in str(excinfo.value)
    assert not isinstance(excinfo.value, ValueError)


@pytest.mark.asyncio
async def test_a_missing_FILE_body_on_the_infer_path_is_not_an_unknown_model():
    """The same discriminator as on the RDF path: only the artifact-absent
    body means "no such model"."""
    cache = _cache_with(_Response(404, BODY_FILE_ABSENT))
    check = _method_of(cache_module.ModelCache, "_check_model_published_status", cache)
    with pytest.raises(RuntimeError) as excinfo:
        await check(model_id="affable-shark", stage=False)

    assert "Failed to download manifest" in str(excinfo.value)
    assert not isinstance(excinfo.value, ValueError)


def test_the_entry_predicate_DELEGATES_rather_than_copying(monkeypatch):
    """A pasted copy of the predicate must not satisfy this.

    Comparing the two results instead — `True is True` — would pass on a
    duplicated body, which is the exact drift the shared helper exists to
    prevent, so this arm patches and checks that the call FOLLOWS.

    So: replace the function the entry module resolves and assert the
    staticmethod FOLLOWS. Note the patch target is ``entry.is_artifact_absent``,
    not ``cache_module.is_artifact_absent``: entry does a ``from ... import``,
    which binds its own name, so patching the cache module would not be seen
    here and the arm would pass for the wrong reason.
    """
    sentinel = object()
    monkeypatch.setattr(entry, "is_artifact_absent", lambda _response: sentinel)
    assert _ENTRY_CLS._is_artifact_absent(_Response(404, BODY_ARTIFACT_ABSENT)) is (
        sentinel
    ), (
        "EntryDeployment._is_artifact_absent did not go through the shared "
        "function — it carries its own copy, so the two paths can drift"
    )


def test_one_wording_for_an_unknown_model_wherever_it_is_raised():
    from_cache = str(cache_module.unknown_model_error("zz"))
    assert "Unknown model 'zz'" in from_cache
    assert "search_models" in from_cache
    assert "Nothing failed to download." in from_cache


@pytest.mark.asyncio
async def test_an_unknown_model_id_on_the_TEST_path_blames_the_id():
    """``test()`` never reaches the published-status check.

    It calls ``get_model_package`` with ``allow_unpublished=True``, which skips
    that guard, so it lands in ``_fetch_file_list`` instead — where a mistyped
    id used to come back as ``Failed to fetch file list for model '1'``.
    """
    cache = _cache_with(_Response(404, BODY_ARTIFACT_ABSENT))
    fetch = _method_of(cache_module.ModelCache, "_fetch_file_list", cache)
    with pytest.raises(ValueError) as excinfo:
        await fetch(model_id="1", stage=True)

    message = str(excinfo.value)
    assert "Unknown model '1'" in message
    assert "Failed to fetch file list" not in message


@pytest.mark.asyncio
async def test_a_real_failure_on_the_TEST_path_still_says_fetch_failed():
    """Control: the same shape as the other two paths' controls."""
    cache = _cache_with(_Response(500, "upstream exploded"))
    fetch = _method_of(cache_module.ModelCache, "_fetch_file_list", cache)
    with pytest.raises(RuntimeError) as excinfo:
        await fetch(model_id="affable-shark", stage=False)

    assert "Failed to fetch file list" in str(excinfo.value)
    assert not isinstance(excinfo.value, ValueError)


# =========================================================================
# AIMED AT THE ENTRY POINT, not at the method that detects it.
#
# Guarding the detecting method is not enough and this is the third place it
# showed: `_fetch_file_list` raised the right error and `_create_package`'s
# `except Exception` relabelled it, so `test()` still reported
#
#     RuntimeError: Failed to fetch file list for model 1: Unknown model '1':
#     ... Nothing failed to download.
#
# — a message that blames the network in its first clause and denies it in its
# last. These arms call `get_model_package`, which is what `infer` and `test`
# actually call, so a fix that stops one hop short cannot satisfy them.
# =========================================================================


def _cache_for_package(response: _Response, cache_dir):
    """A ModelCache bare enough to call get_model_package on, with every
    network read answered by one canned response.

    ``cache_dir`` is required: get_model_package builds ``self.cache_dir /
    model_id`` before it reaches the fetch, so omitting it makes every arm here
    die of AttributeError — which looks like a failure of the code under test
    and is a failure of the stand-in.
    """
    cache = cache_module.ModelCache.__new__(cache_module.ModelCache)
    cache._get_url_with_retry = _StubCacheResponses(response)
    cache.cache_dir = cache_dir
    return cache


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "allow_unpublished", [False, True], ids=["infers_path", "tests_path"]
)
async def test_an_unknown_id_reaches_the_caller_as_a_ValueError(
    allow_unpublished, tmp_path
):
    """Both entry points, because they take different routes to the same id.

    allow_unpublished=False is infer's route (via the published-status check);
    True is test's (which skips that check and lands in the file-list fetch).
    """
    cache = _cache_for_package(_Response(404, BODY_ARTIFACT_ABSENT), tmp_path)
    get_pkg = _method_of(cache_module.ModelCache, "get_model_package", cache)

    with pytest.raises(ValueError) as excinfo:
        await get_pkg(model_id="1", stage=True, allow_unpublished=allow_unpublished)

    message = str(excinfo.value)
    assert "Unknown model '1'" in message
    # The wrapping is the defect, so assert the wrappers' own wording is absent.
    assert (
        "Failed to fetch file list" not in message
    ), "a wrapper relabelled the unknown-model error as a fetch failure"
    assert (
        "Failed to download" not in message
    ), "a wrapper relabelled the unknown-model error as a download failure"
    assert "Failed to download manifest" not in message


@pytest.mark.asyncio
async def test_the_unknown_model_error_is_a_ValueError_subclass():
    """The documented contract is ValueError; the subclass is for the wrappers.

    If it were a bare ValueError the wrappers could not re-raise it by type
    without also passing through every unrelated ValueError; if it were not a
    ValueError, get_model_rdf's documented contract would break.
    """
    err = cache_module.unknown_model_error("zz")
    assert isinstance(err, ValueError)
    assert type(err) is cache_module.UnknownModelError


@pytest.mark.asyncio
async def test_a_real_fetch_failure_still_reaches_the_caller_as_a_fetch_failure(
    tmp_path,
):
    """Control: the wrappers must keep doing their job for everything else."""
    cache = _cache_for_package(_Response(500, "upstream exploded"), tmp_path)
    get_pkg = _method_of(cache_module.ModelCache, "get_model_package", cache)

    with pytest.raises(RuntimeError) as excinfo:
        await get_pkg(model_id="affable-shark", stage=False, allow_unpublished=True)

    assert not isinstance(excinfo.value, ValueError)
    assert "Failed to" in str(excinfo.value)
