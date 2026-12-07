"""The browser's click-to-mask decoder must come from the session whose encoder produced
the embedding.

Interactive annotation is two calls. ``compute_embedding`` encodes the picture and ALREADY
serves a fine-tuned session (``entry.py``: ``checkpoint = self._session_checkpoint(session_id)
if session_id else None``). ``get_onnx_model`` hands the browser the small decoder that turns
each click into a mask, and it takes no session at all: it reaches
``runtime.export_onnx(model_type, quantize)``, which reaches ``_export_onnx``, whose only
call to ``_ensure_model`` is the ONE of four in ``runtime.py`` that passes no checkpoint.

So a page that calls both decodes fine-tuned embeddings with base-model weights, and nothing
reports it. That is the defect. It bites hardest on the training variant whose entire purpose
is improving the click-to-mask step, because on that path the improved half never reaches the
browser.

Plain pytest: no GPU, no Ray cluster, no browser. ``_export_onnx`` is stubbed, so torch and
onnxruntime are never imported, and the two behavioural arms below are about CACHE IDENTITY
rather than model quality -- which is the half that can be decided without a device.

⚠ The cache is why this is not a one-line change. ``_onnx_cache``'s key is
``f"{model_type}:{quantize}"`` with no checkpoint component. Threading a checkpoint into the
export WITHOUT widening that key would serve one session's decoder to a different session, or
the base decoder to a session that asked for its own -- silently, and with the wrong answer
cached for every later caller. Arm 2 exists to catch exactly that, and arm 3 exists to catch
a "fix" that widens nothing and simply stops caching.
"""

from __future__ import annotations

import asyncio
import inspect
from pathlib import Path

import entry
import runtime


def _runtime_class():
    """``runtime.RuntimeApp`` is a Ray Serve ``Deployment`` once ``@bioengine.app`` has run,
    so its methods are not reachable through it; ``func_or_class`` is the wrapped class.
    """
    return runtime.RuntimeApp.func_or_class


def _entry_class():
    return entry.EntryApp.func_or_class


def _runtime_source() -> str:
    return (Path(__file__).parent / "runtime.py").read_text()


def _export_stub(record):
    """Stand in for ``_export_onnx``, recording every call and returning bytes that are
    DISTINCT per (model_type, checkpoint, quantize). Distinctness is the point: if the
    production code returns a cached value, the bytes come back equal and arm 2 reds."""

    def fake(model_type, quantize, checkpoint=None, *extra, **kw):
        record.append(
            {
                "model_type": model_type,
                "quantize": quantize,
                "checkpoint": checkpoint,
                "extra": extra,
                "kw": dict(kw),
            }
        )
        tag = f"{model_type}|{checkpoint}|{quantize}".encode()
        return b"ONNX:" + tag

    return fake


def _instance(monkeypatch, record):
    cls = _runtime_class()
    inst = object.__new__(cls)
    inst._onnx_cache = {}
    inst._gpu_lock = asyncio.Lock()
    monkeypatch.setattr(
        cls, "_export_onnx", staticmethod(_export_stub(record)), raising=True
    )
    return cls, inst


# ---------------------------------------------------------------- clause 1


def test_get_onnx_model_can_be_asked_for_a_session_decoder() -> None:
    """STRUCTURAL red, and it is structural on purpose.

    There is no assertion to fail today because there is no parameter to fail it: the
    signature cannot express the request at all. Reporting that as a failing assertion
    would misdescribe it, so the arm names the signature it needs and says why.
    """
    params = inspect.signature(_entry_class().get_onnx_model).parameters
    assert "session_id" in params, (
        "get_onnx_model takes no session_id, so a caller holding a fine-tuned session "
        "cannot ask for that session's prompt decoder. Its parameters are "
        f"{sorted(params)}; compute_embedding already accepts one, which is the "
        "asymmetry that produces mixed weights in the browser."
    )
    # CONTROL: the method this arm is about still exists and is the one entry exposes.
    assert callable(_entry_class().get_onnx_model), "CONTROL: get_onnx_model is gone"


def test_the_export_loads_the_session_checkpoint_before_exporting() -> None:
    """Clause 1's other half: the checkpoint has to REACH ``_ensure_model``.

    Asserted on source rather than by calling, because the real ``_export_onnx`` imports
    torch, onnxruntime and segment_anything -- a device-class dependency for a question
    that is about which argument is passed. Both halves carry controls, so a slice that
    stopped matching cannot read as clean.
    """
    src = _runtime_source()
    start = src.index("    def _export_onnx")
    # End at the NEXT method at class indentation, whichever comes first. Naming a
    # specific later method is what broke this arm once already: `_subprocess_env` sits
    # after BOTH `_export_onnx` and `export_onnx`, so the slice swallowed the public
    # wrapper too and the control below fired instead of the assertion. Derive the end.
    rest = src[start + len("    def _export_onnx") :]
    offsets = [
        o for o in (rest.find("\n    def "), rest.find("\n    async def ")) if o != -1
    ]
    end = start + len("    def _export_onnx") + (min(offsets) if offsets else len(rest))
    body = src[start:end]

    # CONTROLS first: a slice that silently became empty, or ran past the method, would
    # make the real assertion vacuous in one direction or the other.
    assert "SamOnnxModel" in body, "CONTROL: the slice is not _export_onnx's body"
    assert "async def export_onnx" not in body, (
        "CONTROL: the slice ran past _export_onnx into the public export_onnx wrapper, "
        "so a checkpoint found below might be the WRAPPER's and not the exporter's"
    )

    assert "_ensure_model(model_type, checkpoint" in body, (
        "_export_onnx calls _ensure_model without a checkpoint, so the decoder it "
        "exports is always the BASE model's. It is the only one of four _ensure_model "
        "call sites in runtime.py that passes no checkpoint -- the other three "
        "(infer, embedding, segmenter) all do."
    )


# ---------------------------------------------------------------- clause 2


def test_two_checkpoints_for_one_model_type_export_different_bytes(monkeypatch) -> None:
    """Clause 2. RED today because the cache key is ``model_type:quantize``: the second
    call is answered from the first call's entry, so the bytes come back equal and one
    session is served another session's decoder."""
    record: list = []
    cls, inst = _instance(monkeypatch, record)
    call = cls.export_onnx.__get__(inst)

    try:
        a = asyncio.run(
            call(
                model_type="vit_b_lm", quantize=True, checkpoint="/sessions/AAA/best.pt"
            )
        )
        b = asyncio.run(
            call(
                model_type="vit_b_lm", quantize=True, checkpoint="/sessions/BBB/best.pt"
            )
        )
    except TypeError as e:
        raise AssertionError(
            "export_onnx does not accept a checkpoint, so a per-session decoder cannot "
            f"be requested through the runtime at all: {e}"
        ) from None

    assert a != b, (
        "two different session checkpoints produced IDENTICAL decoder bytes for one "
        "model_type, so the cache served the first session's decoder to the second. "
        f"The export itself ran {len(record)} time(s) for two distinct checkpoints."
    )
    assert len(record) == 2, (
        "the export ran %d time(s) for two distinct checkpoints; the second was served "
        "from a cache entry that does not distinguish them" % len(record)
    )


# ---------------------------------------------------------------- clause 3


def test_a_request_with_no_session_still_gets_the_base_decoder_from_cache(
    monkeypatch,
) -> None:
    """The property that MUST SURVIVE this change.

    This is the arm that catches a "fix" which widens nothing and just disables
    caching. Exporting a decoder is expensive and is cached deliberately, so the
    session-less path has to keep both properties: the BASE decoder, and one export for
    two identical calls.
    """
    record: list = []
    cls, inst = _instance(monkeypatch, record)
    call = cls.export_onnx.__get__(inst)

    first = asyncio.run(call(model_type="vit_b_lm", quantize=True))
    second = asyncio.run(call(model_type="vit_b_lm", quantize=True))

    assert first == second, "two identical session-less calls returned different bytes"
    assert len(record) == 1, (
        "the session-less path exported %d time(s) for two identical calls, so the "
        "cache this change is required to leave alone has been lost" % len(record)
    )
    assert record[0]["checkpoint"] is None, (
        "a session-less request carried a checkpoint %r into the export, so the base "
        "decoder is no longer what a caller without a session receives"
        % (record[0]["checkpoint"],)
    )
