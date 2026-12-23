"""``get_model_rdf`` answered HTTP 500 for models declaring an unbounded range.

The HTTP route's encoder refuses non-finite floats, so a model whose RDF
declares ``data_range: [-.inf, .inf]`` came back as::

    500 {"success":false,"detail":"ValueError: Out of range float values are not JSON compliant"}

while the identical call over RPC succeeded, because that transport carries
the value without complaint.

**The value is upstream and legitimate.** Measured 2026-12-01, the source
``rdf.yaml`` carries it literally — ``.inf`` is YAML's spelling of infinity,
which is why a grep for the word ``inf`` misses it::

    GET /bioimage-io/artifacts/loyal-parrot/files/rdf.yaml            200
      data_range: [-.inf, .inf]        (one input, one output)
    GET /bioimage-io/artifacts/conscientious-seashell/files/rdf.yaml  200
      data_range: [-.inf, .inf]        (one input, one output)

So nothing in this app introduces or corrupts it. A model author writes an
unbounded range; the app carries it; one of two transports cannot encode it.
Over HTTP, 4 of 8 sampled zoo models failed, and the split is exactly whether
the RDF declares such a range: the models that answered 200
(``affable-shark``, ``polite-pig``) have no ``data_range`` field at all.

**What the fix does.** Non-finite floats become ``None`` on EVERY transport,
not only on the HTTP route, so both return the same document for the same
call — diverging them would be the defect class being fixed. Every field
survives; what is lost is the distinction between "unbounded" and
"unspecified", which JSON cannot express either way.

**How these arms discriminate.** ``test_a_non_finite_rdf_survives_the_http_shaped_encoding``
encodes the returned document the way the HTTP route does,
``json.dumps(..., allow_nan=False)``, and that is what fails on a tree without
the fix — with the same ``ValueError`` the live service returned, not a
missing-helper error. ``test_finite_values_are_untouched`` passes either way
and is a control: it is here to catch a sanitiser that mangles ordinary
numbers, not to evidence the fix.
"""

import json
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import entry  # noqa: E402

_ENTRY_CLS = entry.EntryDeployment.func_or_class


def _method_of(cls, name: str, instance):
    return getattr(cls, name).__get__(instance)


# Trimmed from loyal-parrot's live rdf.yaml. The two data_range lines are
# verbatim, including YAML's ``.inf`` spelling, because they are the whole
# point of the module.
RDF_WITH_UNBOUNDED_RANGE = """\
name: TestModel
description: a model declaring an unbounded data range
format_version: 0.5.3
inputs:
  - id: raw
    data:
      type: float32
      range: [null, null]
    data_range: [-.inf, .inf]
outputs:
  - id: prob
    data_range: [-.inf, .inf]
weights:
  pytorch_state_dict:
    source: weights.pt
"""

RDF_ALL_FINITE = """\
name: FiniteModel
description: every number here is representable in JSON
format_version: 0.5.3
inputs:
  - id: raw
    data_range: [0.0, 1.0]
    scale: [1.0, 2.5, -3.25]
    halo: 8
    flag: true
outputs:
  - id: prob
    data_range: [-1.5, 1.5]
"""


class _Response:
    """Carries exactly what ``get_model_rdf`` calls on a response.

    ``raise_for_status`` matters: the method wraps the fetch in a broad
    ``except Exception`` that reports any failure as "Failed to download RDF",
    so a double missing this method fails the arms with a download error and
    looks indistinguishable from the code being broken.
    """

    def __init__(self, text):
        self.status_code = 200
        self.text = text

    def raise_for_status(self):
        return None


class _ModelCache:
    def __init__(self, text):
        self._text = text

    async def _get_url_with_retry(self, url, params=None):
        return _Response(self._text)


class _Entry:
    """An EntryDeployment stand-in carrying only what ``get_model_rdf`` reads."""

    def __init__(self, rdf_text):
        self.server_url = "https://example.invalid"
        self.model_cache = _ModelCache(rdf_text)

    def _normalize_model_id(self, model_id):
        """``(workspace, alias)`` since ids grew a workspace half.

        Delegates to the real splitter so this stand-in cannot drift from the
        rule the app applies.
        """
        cls = _ENTRY_CLS
        return cls._normalize_model_id(cls, model_id)

    def _qualified_model_id(self, workspace, alias):
        return f"{workspace}/{alias}"

    def _artifact_file_url(self, workspace, alias, filename):
        return f"{self.server_url}/{workspace}/artifacts/{alias}/files/{filename}"

    @staticmethod
    def _is_artifact_absent(response):
        return False


async def _rdf(text, model_id="bioimage-io/test-model"):
    e = _Entry(text)
    return await _method_of(_ENTRY_CLS, "get_model_rdf", e)(model_id=model_id)


def _encode_as_the_http_route_does(doc):
    """What the HTTP layer does, and the only thing that reproduces the 500.

    ``allow_nan=False`` is what raises
    ``ValueError: Out of range float values are not JSON compliant`` — the exact
    message the live service returned. Plain ``json.dumps`` would NOT fail here,
    because the stdlib emits a bare ``NaN``/``Infinity`` by default, so a test
    written without this flag would pass on the broken code too.
    """
    return json.dumps(doc, allow_nan=False)


@pytest.mark.asyncio
async def test_a_non_finite_rdf_survives_the_http_shaped_encoding():
    """The arm that matters: the returned document must be HTTP-encodable."""
    doc = await _rdf(RDF_WITH_UNBOUNDED_RANGE)
    _encode_as_the_http_route_does(doc)  # raises ValueError without the fix


@pytest.mark.asyncio
async def test_the_unbounded_range_becomes_null_and_the_field_survives():
    """Null, not dropped: a caller can still see a range was declared."""
    doc = await _rdf(RDF_WITH_UNBOUNDED_RANGE)
    assert doc["inputs"][0]["data_range"] == [None, None]
    assert doc["outputs"][0]["data_range"] == [None, None]
    assert "data_range" in doc["inputs"][0], "the field must not be dropped"


@pytest.mark.asyncio
async def test_finite_values_are_untouched():
    """Control. Passes without the fix too, so it is not evidence FOR the fix.

    It is here to catch a sanitiser that rounds, stringifies or drops ordinary
    numbers, and to pin that bools and ints are not treated as floats.
    """
    doc = await _rdf(RDF_ALL_FINITE)
    assert doc["inputs"][0]["data_range"] == [0.0, 1.0]
    assert doc["inputs"][0]["scale"] == [1.0, 2.5, -3.25]
    assert doc["outputs"][0]["data_range"] == [-1.5, 1.5]
    assert doc["inputs"][0]["halo"] == 8
    assert doc["inputs"][0]["flag"] is True
    _encode_as_the_http_route_does(doc)


@pytest.mark.asyncio
async def test_no_non_finite_float_remains_anywhere_in_the_document():
    """Belt and braces: walk the whole document rather than named fields.

    A fix that handled ``data_range`` by name would pass the arms above and
    still 500 on the next model that puts an infinity somewhere else.
    """
    doc = await _rdf(RDF_WITH_UNBOUNDED_RANGE)

    def non_finite(o, path=""):
        if isinstance(o, float) and not math.isfinite(o):
            return [path]
        if isinstance(o, dict):
            return [p for k, v in o.items() for p in non_finite(v, f"{path}.{k}")]
        if isinstance(o, list):
            return [p for i, v in enumerate(o) for p in non_finite(v, f"{path}[{i}]")]
        return []

    assert non_finite(doc) == []


def test_the_encoder_helper_really_can_fail():
    """Control on the CHECK itself.

    If ``_encode_as_the_http_route_does`` could not raise, every arm above
    would pass for the wrong reason.
    """
    with pytest.raises(ValueError):
        _encode_as_the_http_route_does({"x": float("inf")})
    # and plain json.dumps would NOT raise, which is why the flag is required
    assert json.dumps({"x": float("inf")}) == '{"x": Infinity}'
