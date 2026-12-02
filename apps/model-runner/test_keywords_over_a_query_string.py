"""``search_models``' keywords filter was silently ignored over HTTP GET.

A GET query string cannot express a list. The HTTP route turns each query
parameter into a function kwarg, so ``?keywords=mitochondria`` reaches
``search_models`` as the bare string ``"mitochondria"`` where ``List[str]`` is
declared. Nothing is dropped in transit: an unrecognised parameter name raises
``TypeError``, and scalar ``limit`` demonstrably takes effect over HTTP.

The failure was silent because the artifact manager does not refuse a string.
Measured 2026-12-01 against the live collection:

    list(..., keywords=["mitochondria"], limit=5)
      -> hiding-blowfish, kind-seashell, shivering-raccoon, independent-shrimp, polite-pig
    list(..., keywords="mitochondria",   limit=5)
      -> affable-shark, impartial-shrimp, hiding-blowfish, humorous-owl, hiding-tiger

The second list is the UNFILTERED collection. So the filter matched everything,
the caller got HTTP 200 with a full result set, and nothing anywhere reported a
problem. Over HTTP the symptom was exact byte-identity:

    GET search_models?keywords=cellpose        200, 1160 bytes, sha256 4a958c9e...
    GET search_models (no keywords)            200, 1160 bytes, sha256 4a958c9e...
    GET search_models?keywords=zzzznotathing   200, 1160 bytes, identical again
    POST {"keywords": ["cellpose"]}            200, 2739 bytes, DIFFERENT

The impossible keyword is the control that settles it. A filter that were
merely permissive would still return something different from the unfiltered
set for a term matching nothing; byte-identity for both a real and an
impossible keyword means the parameter never reached the filter.

**How these arms discriminate.** ``_FakeArtifactManager`` reproduces the
measured behaviour above rather than an idealised one: handed a list it
filters, handed a string it returns everything. That is what makes
``test_an_impossible_keyword_returns_nothing_over_the_http_shape`` fail on a
tree without the fix for the SAME reason production did, instead of failing
merely because a helper is missing. The two arms that assert the manager's
received type are plumbing checks and would also fail on such a tree, but they
say less.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import entry  # noqa: E402

_ENTRY_CLS = entry.EntryDeployment.func_or_class


def _method_of(cls, name: str, instance):
    return getattr(cls, name).__get__(instance)


# The live collection's answer to keywords=["mitochondria"], limit=5, and to the
# unfiltered call. Copied from the measurement in the docstring, not invented.
# Tag sets, so the double matches a keyword against a model's TAGS exactly, the
# way the real collection does. Substring matching would make a comma-joined
# value like "nuclei,segmentation" fail for the wrong reason -- it has to fail
# because no model carries that as a single tag, which is what was measured
# live: ["nuclei","segmentation"] returns 5 models and ["nuclei,segmentation"]
# returns 0.
_TAGS = {
    "affable-shark": ["nuclei", "segmentation", "unet"],
    "chatty-frog": ["nuclei", "segmentation"],
    "kind-seashell": ["mitochondria", "seashell"],
    "hiding-blowfish": ["mitochondria", "em"],
    "impartial-shrimp": ["cells", "segmentation"],
}
_EVERYTHING = sorted(_TAGS)


class _FakeArtifactManager:
    """Behaves the way the real ``list()`` was measured to behave.

    Given a list of keywords it filters. Given a STRING it ignores the filter
    and returns the whole collection, which is the no-op that made this defect
    invisible. Given None it returns the whole collection, correctly.
    """

    def __init__(self):
        self.received = "<not called>"

    async def list(self, parent_id=None, filters=None, keywords=None, limit=None, **kw):
        self.received = keywords
        if isinstance(keywords, list):
            # A model matches only if it carries ALL the requested tags.
            # Measured live and ruled on #1215: the comma form is an AND, not an
            # OR -- nuclei alone returned 36, segmentation alone 130, and
            # "nuclei,segmentation" 31, the intersection, where the union would
            # be 135. A double that ORs would let a wrong implementation pass.
            names = [n for n in _EVERYTHING if all(k in _TAGS[n] for k in keywords)]
        else:
            # a str (or None) is ignored: the measured no-op that hid this bug
            names = list(_EVERYTHING)
        return [
            {"alias": n, "id": f"bioimage-io/{n}", "manifest": {"description": n}}
            for n in names[: (limit or 10)]
        ]


class _Entry:
    """An EntryDeployment stand-in carrying only what ``search_models`` reads.

    ``artifact_manager`` plus the two reads that gate and annotate a result.

    The runnable gate gives every alias a passing report, so no arm here comes
    back empty for a reason that has nothing to do with the keyword filter.
    It is expressed as report MANIFESTS rather than a ready-made id set because
    ``search_models`` now derives both the gate and its GPU-memory annotation
    from one listing; a stand-in that still answered only ``_runnable_model_ids``
    would be testing a seam the method no longer uses.

    The headroom read answers "no worker to size against", so every
    ``fits_here`` here is ``None``. That keeps this file about keywords: the
    GPU-memory behaviour has its own arms in
    ``test_gpu_memory_in_test_report.py``.
    """

    _INFERENCE_PASS_SCORE = _ENTRY_CLS._INFERENCE_PASS_SCORE
    # ``staticmethod()`` on purpose: the plain function a class body gets back
    # from a staticmethod descriptor would be rebound as an INSTANCE method,
    # so ``self`` would arrive where the annotation expects a report.
    _fits_here = staticmethod(_ENTRY_CLS._fits_here)
    # already bound to the real class; wrap so it is not rebound again
    _fit_reason = staticmethod(_ENTRY_CLS._fit_reason)

    def __init__(self):
        self.artifact_manager = _FakeArtifactManager()
        self._runnable_from_manifests = _method_of(
            _ENTRY_CLS, "_runnable_from_manifests", self
        )

    async def _report_manifests_by_alias(self):
        return {name: {"score": 99.0} for name in _EVERYTHING}

    async def _worker_gpu_headroom(self):
        return {"free_bytes": None, "unknown_nodes": False}


def _search(instance):
    return _method_of(_ENTRY_CLS, "search_models", instance)


@pytest.mark.asyncio
async def test_an_impossible_keyword_returns_nothing_over_the_http_shape():
    """The arm that matters: a keyword matching nothing must return nothing.

    This is the HTTP shape — a bare string, as a query string delivers it.
    Without the coercion the string reaches the manager, the manager ignores
    the filter, and this comes back with the full collection instead of empty,
    which is exactly the production symptom.
    """
    e = _Entry()
    out = await _search(e)(keywords="zzzznotathing", limit=5)
    assert out == [], f"expected no matches, got {[m.get('model_id') for m in out]}"


@pytest.mark.asyncio
async def test_a_real_keyword_filters_over_the_http_shape():
    """And a keyword that does match must not return the unfiltered set."""
    e = _Entry()
    out = await _search(e)(keywords="mitochondria", limit=5)
    ids = sorted(m.get("model_id") for m in out)
    assert ids == ["hiding-blowfish", "kind-seashell"], ids


@pytest.mark.asyncio
async def test_the_unfiltered_call_is_not_broken_by_the_coercion():
    """Negative control: without the fix this passes too, so it is not evidence
    for the fix. It is here to catch a coercion that mangles ``None``."""
    e = _Entry()
    out = await _search(e)(keywords=None, limit=5)
    assert len(out) == len(_EVERYTHING)
    assert e.artifact_manager.received is None


@pytest.mark.asyncio
async def test_a_bare_string_reaches_the_manager_as_a_list():
    """Plumbing: the manager must see a list, never the raw string."""
    e = _Entry()
    await _search(e)(keywords="mitochondria", limit=5)
    assert e.artifact_manager.received == ["mitochondria"], e.artifact_manager.received


@pytest.mark.asyncio
async def test_a_list_is_passed_through_untouched():
    """RPC and POST callers already send a list, and must be unaffected."""
    e = _Entry()
    await _search(e)(keywords=["mitochondria", "nuclei"], limit=5)
    assert e.artifact_manager.received == ["mitochondria", "nuclei"]


@pytest.mark.asyncio
async def test_the_fake_manager_really_ignores_a_string():
    """Control on the DOUBLE itself.

    If this fails, the fake no longer reproduces the measured no-op and the
    arms above would pass for the wrong reason — a fake that filtered strings
    correctly would make the fix look unnecessary.
    """
    m = _FakeArtifactManager()
    ignored = await m.list(keywords="zzzznotathing", limit=5)
    assert [x["alias"] for x in ignored] == _EVERYTHING  # the fake's own shape
    honoured = await m.list(keywords=["zzzznotathing"], limit=5)
    assert honoured == []
    # and a comma-joined value is NOT a tag anyone carries
    joined = await m.list(keywords=["nuclei,segmentation"], limit=5)
    assert joined == [], "a comma-joined tag must match nothing, as measured live"


@pytest.mark.asyncio
async def test_a_comma_separated_value_becomes_several_tags():
    """The form the published examples recommended, and the one a naive
    coercion breaks.

    Wrapping the whole string yields the single tag ``"nuclei,segmentation"``,
    which matches NOTHING: measured live, ``["nuclei","segmentation"]`` returns
    5 models and ``["nuclei,segmentation"]`` returns 0. So a wrapping fix moves
    this query from silently unfiltered to silently EMPTY, which is the same
    silent wrong-pool failure pointing the other way.
    """
    e = _Entry()
    out = await _search(e)(keywords="nuclei,segmentation", limit=5)
    assert e.artifact_manager.received == [
        "nuclei",
        "segmentation",
    ], e.artifact_manager.received
    ids = sorted(m.get("model_id") for m in out)
    # AND, so only the models carrying BOTH tags: impartial-shrimp has
    # segmentation but not nuclei, so it is correctly absent.
    assert ids == ["affable-shark", "chatty-frog"], ids


@pytest.mark.asyncio
async def test_whitespace_around_a_comma_is_stripped():
    """``?keywords=nuclei, segmentation`` is the natural thing to type.

    Measured live that stripping changes nothing: POST ``["nuclei"," segmentation"]``
    returns the same 5 models as the clean list, so the strip is safe rather
    than merely tidy.
    """
    e = _Entry()
    await _search(e)(keywords="nuclei, segmentation", limit=5)
    assert e.artifact_manager.received == ["nuclei", "segmentation"]


@pytest.mark.asyncio
async def test_an_all_separator_value_is_treated_as_no_filter():
    """``?keywords=`` or ``?keywords=,`` must not become a list of empties.

    ``[""]`` is not the same as no filter, and it is not what a caller means.
    """
    e = _Entry()
    out = await _search(e)(keywords=",", limit=5)
    assert e.artifact_manager.received is None
    assert len(out) == len(_EVERYTHING)
