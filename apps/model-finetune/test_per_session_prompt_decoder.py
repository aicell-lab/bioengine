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

import ast
import asyncio
import inspect
import textwrap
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


def _ensure_model_arguments(body: str):
    """Every ``_ensure_model`` call in *body*, as the NAMES it was handed.

    Returns one tuple per call: positional arguments and keyword values that are plain
    names come out as those names, and anything else -- a constant, an attribute, a
    call -- comes out as the literal text ``<not a name>``. That is what distinguishes
    forwarding the parameter from passing `None` under the parameter's own keyword,
    which a substring match cannot do.
    """
    body = textwrap.dedent(body)
    tree = ast.parse(body)
    out = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = getattr(node.func, "attr", None) or getattr(node.func, "id", None)
        if name != "_ensure_model":
            continue
        names = []
        for arg in node.args:
            names.append(arg.id if isinstance(arg, ast.Name) else "<not a name>")
        for kw in node.keywords:
            names.append(
                kw.value.id if isinstance(kw.value, ast.Name) else "<not a name>"
            )
        out.append(tuple(names))
    return out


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

    # PARSED, not substring-matched. `_ensure_model(model_type, checkpoint=None)`
    # contains the substring `_ensure_model(model_type, checkpoint` and would have
    # satisfied the string form of this assertion while passing no checkpoint at all --
    # which is the defect itself, reported green. So read the argument.
    passed = _ensure_model_arguments(body)
    assert passed, (
        "_export_onnx makes no call to _ensure_model at all, so this arm has nothing "
        "to check; the export cannot be loading any model"
    )
    assert any(args == ("model_type", "checkpoint") for args in passed), (
        "_export_onnx calls _ensure_model without forwarding its own `checkpoint` "
        f"parameter -- the calls found pass {passed}. The decoder it exports is then "
        "always the BASE model's. It is the only one of four _ensure_model call sites "
        "in runtime.py that passed no checkpoint; the other three (infer, embedding, "
        "segmenter) all do."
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


# ---------------------------------------------------------------- clause 1, the ENTRY half
#
# Found in review: the runtime half was pinned and the entry half was not. Two mutants of
# `get_onnx_model` -- dropping `checkpoint=` from the `export_onnx` call, and replacing the
# `_session_checkpoint` lookup so `None` is always sent -- left every arm in this file and
# in the two capability files green. So the method could silently go back to serving the
# base decoder to a caller who asked for a session's, which is exactly today's defect.
#
# These arms call the real method with its collaborators stubbed, so what they assert is
# what the method DID, not what its source looks like.


def _entry_instance(monkeypatch, order, *, checkpoint="/sessions/S/best.pt"):
    """``EntryApp`` with everything `get_onnx_model` touches recorded rather than real.

    ``order`` receives one entry per collaborator call, in the order they happen, which
    is what lets an arm assert the gate runs BEFORE the checkpoint lookup -- the property
    the code's own comment claims and nothing pinned.
    """
    import training

    cls = _entry_class()
    inst = object.__new__(cls)
    sent = {}

    monkeypatch.setattr(entry, "_spec_for", lambda *a, **k: object(), raising=True)
    monkeypatch.setattr(entry, "_require_feature", lambda *a, **k: None, raising=True)

    async def _runtime_available(self, model_type):
        return None

    monkeypatch.setattr(cls, "_check_runtime_available", _runtime_available)

    def _gate(session_id, context):
        order.append(("gate", session_id, context))

    monkeypatch.setattr(training, "require_caller_may_mutate", _gate, raising=True)

    def _lookup(self, session_id):
        order.append(("lookup", session_id))
        return checkpoint

    monkeypatch.setattr(cls, "_session_checkpoint", _lookup)

    class _Runtime:
        async def export_onnx(self, **kwargs):
            order.append(("export", kwargs.get("checkpoint")))
            sent.update(kwargs)
            return b"ONNX"

    monkeypatch.setattr(cls, "_runtime_for", lambda self, model_type: _Runtime())
    return inst, sent


def test_a_session_decoder_request_SENDS_that_sessions_checkpoint(monkeypatch) -> None:
    """The arm the review found missing. Dropping `checkpoint=` from the export call, or
    never looking the checkpoint up, both leave every other arm green."""
    order: list = []
    inst, sent = _entry_instance(monkeypatch, order)

    out = asyncio.run(
        _entry_class().get_onnx_model(
            inst, model_type="vit_b_lm", quantize=True, session_id="S", context={}
        )
    )

    assert out == b"ONNX"
    assert sent.get("checkpoint") == "/sessions/S/best.pt", (
        f"the export was handed checkpoint={sent.get('checkpoint')!r}, so the decoder "
        "comes from the base model while the caller asked for a session's"
    )


def test_a_request_with_NO_session_sends_no_checkpoint(monkeypatch) -> None:
    """The other half of the same statement, and the one that keeps the open path open."""
    order: list = []
    inst, sent = _entry_instance(monkeypatch, order)

    # session_id is passed EXPLICITLY as None. Leaving it out would hand the method
    # its own `Field(None, ...)` default, a FieldInfo object, which is truthy -- so the
    # arm would take the session branch and pass for the wrong reason.
    asyncio.run(
        _entry_class().get_onnx_model(
            inst, model_type="vit_b_lm", quantize=True, session_id=None, context={}
        )
    )

    assert sent.get("checkpoint", "<absent>") is None, sent
    assert [step[0] for step in order] == ["export"], (
        f"a session-less request touched {[s[0] for s in order]}; it must neither gate "
        "nor look a checkpoint up, because there is no run to check a caller against"
    )


def test_the_GATE_runs_BEFORE_the_checkpoint_is_looked_up(monkeypatch) -> None:
    """The ordering the code comments claim, asserted.

    A refusal must say nothing about whether the session exists. Looking the checkpoint
    up first would leak exactly that: a caller who is not the owner would learn a session
    id is real by getting a different error for it. Nothing pinned the order, and swapping
    the two lines is an easy thing to do while tidying.
    """
    order: list = []
    inst, _sent = _entry_instance(monkeypatch, order)

    asyncio.run(
        _entry_class().get_onnx_model(
            inst, model_type="vit_b_lm", quantize=True, session_id="S", context={"x": 1}
        )
    )

    steps = [step[0] for step in order]
    assert steps == ["gate", "lookup", "export"], steps
    assert order[0] == ("gate", "S", {"x": 1}), (
        f"the gate was called as {order[0]!r}; it must receive the session id being "
        "asked for and the caller's context, or it judges the wrong thing"
    )


def test_a_REFUSED_caller_never_reaches_the_checkpoint_lookup(monkeypatch) -> None:
    """The consequence of that order, rather than the order itself.

    This is the arm that still holds if the implementation is restructured: a gate that
    raises must leave the lookup unreached, whatever shape the code takes.
    """
    order: list = []
    inst, _sent = _entry_instance(monkeypatch, order)
    import training

    def _refuse(session_id, context):
        order.append(("gate", session_id, context))
        raise PermissionError("not yours")

    monkeypatch.setattr(training, "require_caller_may_mutate", _refuse, raising=True)

    try:
        asyncio.run(
            _entry_class().get_onnx_model(
                inst, model_type="vit_b_lm", quantize=True, session_id="S", context={}
            )
        )
    except PermissionError:
        pass
    else:  # pragma: no cover - the gate is stubbed to raise
        raise AssertionError("the refusal did not propagate to the caller")

    assert [step[0] for step in order] == ["gate"], (
        f"a refused caller still reached {[s[0] for s in order]}; the error a session "
        "that does not exist produces would then differ from the error one that does, "
        "which tells an unauthorised caller whether it is real"
    )


# ---------------------------------------------------------------- the cache and TIME
#
# Raised in review as plausible and not run, confirmed here: the key held the checkpoint
# PATH, and `best.pt` is rewritten in place whenever validation improves. So a decoder
# exported while a session was still training stayed cached for the life of the replica
# while `compute_embedding` went on reloading the newest weights -- the mixed-weights
# pairing again, now between two fine-tuned states.


def _ckpt(tmp_path, name, payload):
    path = tmp_path / name
    path.write_bytes(payload)
    return str(path)


def test_a_REWRITTEN_checkpoint_at_the_same_path_exports_again(
    monkeypatch, tmp_path
) -> None:
    import os

    record: list = []
    cls, inst = _instance(monkeypatch, record)
    path = _ckpt(tmp_path, "best.pt", b"weights-1")
    call = cls.export_onnx.__get__(inst)

    first = asyncio.run(call(model_type="vit_b_lm", quantize=True, checkpoint=path))
    # A rewrite the way the trainer does it: same path, new contents. The explicit
    # mtime bump stands in for the clock, because a test that writes twice inside one
    # filesystem timestamp tick would pass for the wrong reason -- and `st_size` alone
    # would hide a rewrite that happened to keep the length.
    Path(path).write_bytes(b"weights-2")
    os.utime(path, ns=(1_000_000_000, 2_000_000_000))
    second = asyncio.run(call(model_type="vit_b_lm", quantize=True, checkpoint=path))

    assert len(record) == 2, (
        "the second request was served from cache even though the checkpoint had been "
        f"rewritten; exports={record}"
    )
    assert [c["checkpoint"] for c in record] == [path, path], (
        f"the two exports did not both carry {path!r}: {record}. The arm would also go "
        "green if the path had changed, which is not what is being asserted -- what is, "
        "is that ONE path with two contents is two cache entries."
    )
    # Deliberately no claim about `first` vs `second`. The stub derives its bytes from
    # the arguments, and both calls are handed the same path, so equal bytes here are an
    # artefact of the stub rather than a statement about the cache. Making the stub count
    # calls instead would make equal bytes impossible and so would void arm 2, whose
    # whole point is that a genuine cache hit returns the SAME bytes.
    assert first == second == b"ONNX:" + f"vit_b_lm|{path}|True".encode(), (
        first,
        second,
    )


def test_an_UNCHANGED_checkpoint_is_still_served_from_cache(
    monkeypatch, tmp_path
) -> None:
    """The control for the arm above, and the property it must not break. Keying on the
    file's identity has to leave a settled session's decoder cached -- otherwise every
    request re-exports and the fix has traded one defect for the cost the cache exists
    to avoid."""
    record: list = []
    cls, inst = _instance(monkeypatch, record)
    path = _ckpt(tmp_path, "best.pt", b"weights-1")
    call = cls.export_onnx.__get__(inst)

    first = asyncio.run(call(model_type="vit_b_lm", quantize=True, checkpoint=path))
    second = asyncio.run(call(model_type="vit_b_lm", quantize=True, checkpoint=path))

    assert len(record) == 1, f"an unchanged checkpoint exported twice: {record}"
    assert first == second


def test_two_sessions_whose_checkpoints_have_IDENTICAL_stats_stay_apart(
    monkeypatch, tmp_path
) -> None:
    """The stamp is ADDED to the key, not substituted for the path.

    Two sessions' `best.pt` files can easily share a size and -- after a copy, or inside
    one timestamp tick -- a modification time. If the stamp replaced the path rather than
    extending it, those two would collide and one session would be served the other's
    decoder, which is the original defect with extra steps.
    """
    import os

    record: list = []
    cls, inst = _instance(monkeypatch, record)
    (tmp_path / "A").mkdir()
    (tmp_path / "B").mkdir()
    a = _ckpt(tmp_path / "A", "best.pt", b"weights-A")
    b = _ckpt(tmp_path / "B", "best.pt", b"weights-B")
    for path in (a, b):
        os.utime(path, ns=(1_000_000_000, 2_000_000_000))
    assert os.stat(a).st_size == os.stat(b).st_size, "CONTROL: sizes must match"
    assert (
        os.stat(a).st_mtime_ns == os.stat(b).st_mtime_ns
    ), "CONTROL: mtimes must match"

    call = cls.export_onnx.__get__(inst)
    first = asyncio.run(call(model_type="vit_b_lm", quantize=True, checkpoint=a))
    second = asyncio.run(call(model_type="vit_b_lm", quantize=True, checkpoint=b))

    assert len(record) == 2, f"two sessions shared one cache entry: {record}"
    assert first != second


# ---------------------------------------------------------------- the RESIDENCY key
#
# Found in review round 2, and it is the half the bytes-cache fix missed. `export_onnx`'s
# key carried the checkpoint's stamp, so a rewritten `best.pt` correctly MISSED and asked
# for a re-export -- and the re-export went through `_ensure_model`, whose resident-model
# key was still `(model_type, path)`. So the load was a HIT, the stale weights were
# re-exported, and they were stored under the NEW stamp: a stale decoder behind a key that
# looks fresh, which is harder to see than no key at all. `_encode` reads the same
# residency, so the claim that the embedding side "goes on reloading the newest best.pt"
# was false for the same reason.
#
# These arms run the REAL `export_onnx`, the REAL `_checkpoint_stamp` and the REAL
# `_ensure_model`, with only micro-sam's loader and the ONNX conversion stood in for. The
# arms above cannot see this, because they replace `_export_onnx` whole and so never
# reach the loader at all -- which is exactly why the defect survived a round.


def _residency_instance(monkeypatch, loads):
    """``RuntimeApp`` with the real residency logic and a loader that READS THE FILE.

    The loader returning the checkpoint's own bytes is what makes these arms about
    weights rather than about call counts: a stale answer is detected as the WRONG
    CONTENT coming back, not as a number of loads being off by one.
    """
    import sys
    import types

    cls = _runtime_class()
    inst = object.__new__(cls)
    inst._onnx_cache = {}
    inst._gpu_lock = asyncio.Lock()
    inst._loaded_key = None
    inst._predictor = None
    inst._segmenter = None
    inst._loaded_model_type = None

    def _get_sam_model(checkpoint_path=None, **kw):
        loads.append(checkpoint_path)
        payload = Path(checkpoint_path).read_bytes()
        return types.SimpleNamespace(weights=payload), {"decoder_state": 1}

    def _get_predictor_and_segmenter(model_type=None, predictor=None, **kw):
        if predictor is None:
            loads.append(None)
            predictor = types.SimpleNamespace(weights=b"BASE")
        return predictor, object()

    util = types.ModuleType("micro_sam.util")
    util.get_sam_model = _get_sam_model
    monkeypatch.setitem(sys.modules, "micro_sam.util", util)
    mod = types.ModuleType("micro_sam.automatic_segmentation")
    mod.get_predictor_and_segmenter = _get_predictor_and_segmenter
    pkg = types.ModuleType("micro_sam")
    pkg.automatic_segmentation = mod
    monkeypatch.setitem(sys.modules, "micro_sam", pkg)
    monkeypatch.setitem(sys.modules, "micro_sam.automatic_segmentation", mod)

    monkeypatch.setattr(cls, "_device", lambda self: "cpu")

    # The real one calls gc and torch; the residency bookkeeping it also does is
    # reproduced here, because dropping `_loaded_key` is part of what is under test.
    def _release(self):
        self._predictor = None
        self._segmenter = None
        self._loaded_key = None

    monkeypatch.setattr(cls, "_release_model", _release)

    async def _seed(self, model_type):
        return None

    monkeypatch.setattr(cls, "_seed_generalist_base", _seed)

    # ONLY the ONNX conversion is stood in for. `_ensure_model` is the real one, and
    # the bytes are derived from the weights it hands back, so a residency hit on
    # stale weights shows up as stale BYTES.
    def _convert(self, model_type, quantize, checkpoint=None):
        predictor, _ = self._ensure_model(model_type, checkpoint)
        return b"ONNX-from:" + predictor.weights

    monkeypatch.setattr(cls, "_export_onnx", _convert)
    return cls, inst


def test_a_REWRITTEN_checkpoint_exports_the_NEW_weights_not_just_a_new_key(
    monkeypatch, tmp_path
) -> None:
    """The round-2 finding, as an arm.

    Before the residency key carried the stamp this returned ``b'ONNX-from:EPOCH-3'``
    twice with ONE load: two cache entries, two different stamps, the same stale
    weights. The bytes cache looked correct and was serving the wrong model.
    """
    import os

    loads: list = []
    cls, inst = _residency_instance(monkeypatch, loads)
    path = tmp_path / "best.pt"
    path.write_bytes(b"EPOCH-3")

    first = asyncio.run(
        cls.export_onnx.__get__(inst)(
            model_type="vit_b_lm", quantize=True, checkpoint=str(path)
        )
    )
    path.write_bytes(b"EPOCH-9-FINAL")
    os.utime(path, ns=(1_000_000_000, 2_000_000_000))
    second = asyncio.run(
        cls.export_onnx.__get__(inst)(
            model_type="vit_b_lm", quantize=True, checkpoint=str(path)
        )
    )

    assert first == b"ONNX-from:EPOCH-3", first
    assert second == b"ONNX-from:EPOCH-9-FINAL", (
        f"the second export returned {second!r}. The bytes cache missed and asked for a "
        "re-export, but the re-export was a residency HIT and re-exported the weights "
        "that were already loaded -- then stored them under the NEW stamp, so the "
        "staleness is now hidden behind a key that looks fresh."
    )
    assert loads == [str(path), str(path)], (
        f"the loader was called {len(loads)} time(s): {loads}. A rewritten checkpoint "
        "must be LOADED again, not just re-exported from the resident model."
    )


def test_an_UNCHANGED_checkpoint_does_NOT_reload_the_model(
    monkeypatch, tmp_path
) -> None:
    """The control for the arm above, and the property it must not break.

    Reloading a SAM encoder is seconds of GPU work, and the residency cache is why
    interactive annotation is usable at all. A fix that stamped the key with something
    that moves on every call -- a clock, a counter, `time.time()` -- would pass the arm
    above and destroy the thing the cache exists for, while every other arm in this
    file stayed green.
    """
    loads: list = []
    cls, inst = _residency_instance(monkeypatch, loads)
    path = tmp_path / "best.pt"
    path.write_bytes(b"EPOCH-3")
    call = cls.export_onnx.__get__(inst)

    asyncio.run(call(model_type="vit_b_lm", quantize=True, checkpoint=str(path)))
    # A SECOND model type, so the bytes cache misses and the load is actually
    # attempted -- otherwise this arm would be satisfied by the bytes cache alone and
    # would say nothing about residency.
    asyncio.run(call(model_type="vit_b_lm", quantize=False, checkpoint=str(path)))

    assert loads == [str(path)], (
        f"an unchanged checkpoint was loaded {len(loads)} times: {loads}. The stamp "
        "must identify the FILE, not the moment it was asked about."
    )


def test_the_resident_model_is_dropped_when_the_checkpoint_CHANGES(
    monkeypatch, tmp_path
) -> None:
    """A reload has to RELEASE first, or the replica holds two models' VRAM.

    `_ensure_model` calls `_release_model` on a key change, and that is what makes a
    reload safe on a GPU that fits one model. Asserted because the new third element in
    the key is a new way for a reload to be triggered, and a reload that skipped the
    release would show up only as an out-of-memory failure on a real device.
    """
    import os

    loads: list = []
    cls, inst = _residency_instance(monkeypatch, loads)
    released: list = []
    real_release = type(inst)._release_model

    def _counting_release(self):
        released.append(self._loaded_key)
        real_release(self)

    monkeypatch.setattr(cls, "_release_model", _counting_release)

    path = tmp_path / "best.pt"
    path.write_bytes(b"EPOCH-3")
    call = cls.export_onnx.__get__(inst)
    asyncio.run(call(model_type="vit_b_lm", quantize=True, checkpoint=str(path)))
    path.write_bytes(b"EPOCH-9-FINAL")
    os.utime(path, ns=(1_000_000_000, 2_000_000_000))
    asyncio.run(call(model_type="vit_b_lm", quantize=True, checkpoint=str(path)))

    assert len(released) == 2, f"releases: {released}"
    assert released[1] is not None, (
        "the second load did not release a resident model, so the replica held the "
        f"old weights and the new ones at once: {released}"
    )


def test_the_residency_key_and_the_BYTES_key_use_ONE_definition_of_a_checkpoint(
    monkeypatch,
) -> None:
    """Both keys call ``_checkpoint_stamp``; neither re-implements it.

    Two independent notions of "the same checkpoint" is how this defect happened in the
    first place -- one key was widened and the other was not. A structural arm, because
    the behavioural arms above would also pass if the two agreed by coincidence today
    and drifted tomorrow.
    """
    src = _runtime_source()
    calls = src.count("self._checkpoint_stamp(checkpoint)")
    assert calls >= 2, (
        f"_checkpoint_stamp is called {calls} time(s) with the checkpoint. Both the "
        "resident-model key in _ensure_model and the bytes key in export_onnx must use "
        "it: widening one alone makes the other serve a stale answer under a fresh key."
    )
    start = src.index("    def _ensure_model")
    rest = src[start:]
    end = min(
        o
        for o in (rest.find("\n    def ", 1), rest.find("\n    async def ", 1))
        if o != -1
    )
    body = rest[:end]
    assert (
        "SAM model" in body or "get_predictor_and_segmenter" in body
    ), "CONTROL: the slice is not _ensure_model's body"
    assert "self._checkpoint_stamp(checkpoint)" in body, (
        "_ensure_model's resident-model key does not carry the checkpoint's stamp, so a "
        "rewritten best.pt is a residency hit and the stale weights are re-exported"
    )
