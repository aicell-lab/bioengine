"""A base checkpoint this site cannot produce is refused BEFORE a GPU is taken.

Nothing in admission used to look at the base checkpoint. `start_training`
checked metrics, the tile size, the pool init and runtime availability;
`_runtime_for` raised only when the BACKEND was absent, which is a statement
about `MODEL_FINETUNE_BACKENDS` and says nothing about weights. The first thing
to consult the network about the base model ran inside the training worker --
`train_sam` with no `checkpoint_path` resolves it through micro-sam's own
registry at download time -- so the caller queued for the single GPU slot, got
it, and only then saw a download error.

TWO DIFFERENT WEIGHT SOURCES, and this is about the second. `RuntimeApp.
_zoo_weights` fetches pinned bioimage.io artifacts into a zoo cache for
INFERENCE, and `vit_t_em_organelles` is in that table -- so a probe aimed there
would look like evidence and pass while the training fetch still failed. The
training base model comes from micro-sam's own pooch registry, whose files land
under `<microsam_cachedir()>/models/<key>`, keyed by the model type for the
encoder and `<model_type>_decoder` for the AIS decoder.

THE CONTROL IS THE POINT OF HALF THESE CASES. A check that refused everything
would satisfy "an unavailable type is refused" perfectly, so every refusal case
here is paired with one that must still start.
"""

from __future__ import annotations

import ast
import inspect
import pathlib

import pytest

import training


def status(parts, error=None, model_type="vit_t_em_organelles"):
    return {"model_type": model_type, "parts": parts, "probe_error": error}


CACHED = {"cached": True, "reachable": None, "url": "https://example.invalid/x"}
FETCHABLE = {"cached": False, "reachable": True, "url": "https://example.invalid/x"}
UNREACHABLE = {"cached": False, "reachable": False, "url": "https://example.invalid/x"}
NO_URL = {"cached": False, "reachable": None, "url": None}


# ── refused, and the model type is named ────────────────────────────────────


@pytest.mark.parametrize(
    "parts",
    [
        {"encoder": UNREACHABLE, "decoder": UNREACHABLE},
        {"encoder": CACHED, "decoder": UNREACHABLE},
        {"encoder": UNREACHABLE, "decoder": CACHED},
        {"encoder": NO_URL, "decoder": CACHED},
    ],
    ids=["neither", "decoder-only", "encoder-only", "no-url"],
)
def test_a_part_this_site_cannot_produce_is_REFUSED(parts):
    """Every part must be obtainable, not just one.

    The decoder cases are not padding: the row was filed about a model type
    whose ENCODER is reachable and whose AIS decoder is not, and a check that
    looked only at the encoder would admit exactly that run.
    """
    msg = training.base_checkpoint_refusal("vit_t_em_organelles", status(parts))
    assert msg, f"{parts} was admitted"
    assert "vit_t_em_organelles" in msg, (
        "the refusal must NAME the model type — the caller's fix is to choose a "
        f"different one, and they cannot if it is not said: {msg!r}"
    )


def test_the_refusal_SAYS_NOTHING_WAS_STARTED():
    """The message has to distinguish itself from a mid-run failure, which is
    the thing this guard exists to stop being the user's experience."""
    msg = training.base_checkpoint_refusal(
        "vit_t_em_organelles", status({"encoder": UNREACHABLE})
    )
    assert "no GPU was claimed" in msg and "Nothing was started" in msg, msg


# ── the CONTROL: a type this site CAN produce still starts ──────────────────


@pytest.mark.parametrize(
    "parts",
    [
        {"encoder": CACHED, "decoder": CACHED},
        {"encoder": FETCHABLE, "decoder": FETCHABLE},
        {"encoder": CACHED, "decoder": FETCHABLE},
        {"encoder": CACHED},
    ],
    ids=["both-cached", "both-fetchable", "mixed", "encoder-only-published"],
)
def test_a_type_this_site_CAN_produce_is_ADMITTED(parts):
    """Without this, a check that refused everything would pass the refusal
    cases above and be indistinguishable from a working guard."""
    assert training.base_checkpoint_refusal("vit_b_lm", status(parts)) is None, parts


# ── it fails CLOSED on its own ignorance ────────────────────────────────────


@pytest.mark.parametrize(
    "bad",
    [
        status({}, error="ImportError: no module named micro_sam"),
        status({}),
        None,
        "not a mapping",
        status({"encoder": "unreadable"}),
    ],
    ids=["probe-error", "no-parts", "none", "not-a-dict", "part-not-a-dict"],
)
def test_an_UNANSWERABLE_probe_REFUSES_rather_than_admitting(bad):
    """ "I could not tell" has to behave like "not available here".

    Admitting the run when the check could not answer restores exactly the
    behaviour being removed: the caller waits for a slot and finds out later.
    """
    msg = training.base_checkpoint_refusal("vit_t_em_organelles", bad)
    assert msg, f"{bad!r} was admitted"
    assert "vit_t_em_organelles" in msg, msg


# ── and it runs BEFORE the GPU gate, pinned structurally ────────────────────


def _start_training_source():
    import entry

    cls = getattr(entry.EntryApp, "func_or_class", entry.EntryApp)
    return inspect.getsource(cls.start_training)


def test_the_PREFLIGHT_RUNS_BEFORE_THE_GPU_GATE():
    """Order is the whole claim of this row, so it is asserted rather than
    assumed. A call placed after the GPU gate would still refuse the run and
    every test above would still pass, while the caller kept paying the wait
    this change exists to remove.
    """
    src = inspect.cleandoc(_start_training_source())
    tree = ast.parse(src)
    names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            if isinstance(f, ast.Attribute):
                names.append((node.lineno, f.attr))
    order = [n for _, n in sorted(names)]
    assert "_refuse_unavailable_base_checkpoint" in order, (
        "start_training does not call the preflight at all; the guard is dead "
        f"code. Calls seen: {order}"
    )
    assert "_runtime_gpu_memory" in order, (
        "the GPU gate this is ordered against is gone — re-aim this test rather "
        f"than deleting it. Calls seen: {order}"
    )
    assert order.index("_refuse_unavailable_base_checkpoint") < order.index(
        "_runtime_gpu_memory"
    ), f"the preflight runs AFTER the GPU gate: {order}"


def test_the_preflight_is_SKIPPED_when_the_caller_brings_their_own_weights():
    """A caller supplying a checkpoint is not waiting on micro-sam's registry,
    so refusing them would refuse a run this site can actually do."""
    # Re-aimed with the trainer interface: which trainer has the
    # preflight is now the trainer spec's feature, not a model-type list in
    # entry.py, so the condition is pinned in its new spelling and the spec
    # half is pinned on the data it reads.
    import trainers

    src = _start_training_source()
    assert "if not init_checkpoint and trainer_spec.has(" in src, (
        "the preflight is no longer conditioned on the caller NOT supplying "
        "weights and on the trainer having the preflight feature"
    )
    assert "trainers.FEATURE_BASE_CHECKPOINT_PREFLIGHT" in src
    assert trainers.MICROSAM.has(trainers.FEATURE_BASE_CHECKPOINT_PREFLIGHT)
    # Cellpose has one of its own, see test_cellpose_weights.py.
    assert trainers.CELLPOSE.has(trainers.FEATURE_BASE_CHECKPOINT_PREFLIGHT)


def test_the_runtime_probe_NEVER_DOWNLOADS():
    """The cost this guard removes is a long wait, so a probe that downloaded
    the weights to find out would reproduce it."""
    src = pathlib.Path(pathlib.Path(__file__).parent / "runtime.py").read_text()
    i = src.index("async def base_checkpoint_status")
    body = src[i : src.index("\n    def _device", i)]
    for forbidden in ("pooch.retrieve", "fetch(", "urlretrieve", "get_sam_model"):
        assert forbidden not in body, (
            f"base_checkpoint_status calls {forbidden!r}, which downloads; the "
            "probe must only stat the cache and ask whether a URL answers"
        )
    assert "HEAD" in src, "the reachability probe no longer uses a HEAD request"


# ── the probe ITSELF, executed. Everything above this line runs on hand-built
#    dicts, and a review pointed out what that leaves open: a probe that
#    reported every part uncached and unreachable -- wrong path, wrong key, an
#    exception swallowed -- would pass every case above, because the ADMITTED
#    cases never went through it. Two real bugs were exactly that shape and
#    both survived. These execute the probe. ─────────────────────────────────


import asyncio
import http.server
import socket
import threading
import time
import types


def _runtime_cls():
    import runtime

    return getattr(runtime.RuntimeApp, "func_or_class", runtime.RuntimeApp)


def _stub_micro_sam(monkeypatch, cache_root, urls, keys):
    """A stand-in for `micro_sam.util` shaped like the pinned 1.8.11.

    `models()` there is `pooch.create(path=<cachedir>/models, registry, urls)`,
    so the stub exposes exactly `path`, `urls` and `registry` — the three the
    probe reads. Injected through sys.modules because micro-sam is a RUNTIME
    dependency and is not importable here at all.
    """
    reg = types.SimpleNamespace(
        path=str(cache_root), urls=dict(urls), registry={k: "xxh128:0" for k in keys}
    )
    mod = types.ModuleType("micro_sam.util")
    mod.models = lambda: reg
    pkg = types.ModuleType("micro_sam")
    pkg.util = mod
    monkeypatch.setitem(__import__("sys").modules, "micro_sam", pkg)
    monkeypatch.setitem(__import__("sys").modules, "micro_sam.util", mod)
    return reg


def test_a_CACHED_type_is_admitted_and_the_probe_TOUCHES_NO_NETWORK(
    tmp_path, monkeypatch
):
    """(a) Both parts on disk must admit, and must not ask the network at all —
    a cached model is the common case and paying a round trip for it would be
    a cost this guard is supposed to remove, not add."""
    import runtime

    models = tmp_path / "models"
    models.mkdir()
    for key in ("vit_b_lm", "vit_b_lm_decoder"):
        (models / key).write_bytes(b"weights")
    _stub_micro_sam(monkeypatch, models, {}, ("vit_b_lm", "vit_b_lm_decoder"))

    def _never(*a, **k):
        raise AssertionError("the probe went to the network for a CACHED model")

    monkeypatch.setattr(runtime, "_url_reachable", _never)
    st = asyncio.run(_runtime_cls().base_checkpoint_status(object(), "vit_b_lm"))
    assert st["probe_error"] is None, st
    assert set(st["parts"]) == {"encoder", "decoder"}, st
    assert all(p["cached"] for p in st["parts"].values()), st
    assert training.base_checkpoint_refusal("vit_b_lm", st) is None, st


def test_a_store_that_answers_HEAD_with_405_is_still_ADMITTED(tmp_path, monkeypatch):
    """(b) Some stores refuse HEAD and serve GET perfectly well. Treating that
    as unreachable would refuse a model this site can actually train, so the
    probe falls back to a 1-byte ranged GET — exercised here against a real
    server rather than asserted from the source."""

    class H(http.server.BaseHTTPRequestHandler):
        def do_HEAD(self):
            self.send_response(405)
            self.end_headers()

        def do_GET(self):
            self.send_response(206)
            self.send_header("Content-Range", "bytes 0-0/1")
            self.end_headers()
            self.wfile.write(b"x")

        def log_message(self, *a):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        models = tmp_path / "models"
        models.mkdir()
        _stub_micro_sam(
            monkeypatch,
            models,
            {"vit_b_lm": base + "/enc", "vit_b_lm_decoder": base + "/dec"},
            ("vit_b_lm", "vit_b_lm_decoder"),
        )
        st = asyncio.run(_runtime_cls().base_checkpoint_status(object(), "vit_b_lm"))
    finally:
        srv.shutdown()
    assert st["probe_error"] is None, st
    assert all(p["reachable"] is True for p in st["parts"].values()), st
    assert training.base_checkpoint_refusal("vit_b_lm", st) is None, st


def test_an_UNREACHABLE_store_is_REFUSED_with_the_unavailable_text(
    tmp_path, monkeypatch
):
    """(c) The case the row was filed for. A refused connection is used rather
    than a black hole so the test is fast and deterministic; the BUDGET under a
    black hole is the next test."""
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    dead = s.getsockname()[1]
    s.close()  # nothing listens here now -> connection refused, immediately

    models = tmp_path / "models"
    models.mkdir()
    base = f"http://127.0.0.1:{dead}"
    _stub_micro_sam(
        monkeypatch,
        models,
        {
            "vit_t_em_organelles": base + "/enc",
            "vit_t_em_organelles_decoder": base + "/dec",
        },
        ("vit_t_em_organelles", "vit_t_em_organelles_decoder"),
    )
    st = asyncio.run(
        _runtime_cls().base_checkpoint_status(object(), "vit_t_em_organelles")
    )
    assert st["probe_error"] is None, st
    assert all(p["reachable"] is False for p in st["parts"].values()), st
    msg = training.base_checkpoint_refusal("vit_t_em_organelles", st)
    assert msg and "cannot be trained at this site" in msg, msg
    assert "vit_t_em_organelles" in msg, msg


def test_the_probe_FITS_the_entry_budget_against_a_BLACK_HOLE(tmp_path, monkeypatch):
    """The arithmetic a review caught. Two parts, each up to two attempts: run
    sequentially that exceeded the entry's own timeout, so the caller's
    deadline fired first and the user was told the check "could not be
    checked" rather than that the weights are unavailable here — the wrong
    sentence for a host that silently drops packets.
    """
    import entry
    import runtime

    models = tmp_path / "models"
    models.mkdir()
    # 10.255.255.1 is unroutable: packets are dropped, not refused, so each
    # attempt costs its full timeout rather than failing fast.
    _stub_micro_sam(
        monkeypatch,
        models,
        {
            "vit_t_em_organelles": "http://10.255.255.1/enc",
            "vit_t_em_organelles_decoder": "http://10.255.255.1/dec",
        },
        ("vit_t_em_organelles", "vit_t_em_organelles_decoder"),
    )
    t0 = time.monotonic()
    st = asyncio.run(
        _runtime_cls().base_checkpoint_status(object(), "vit_t_em_organelles")
    )
    elapsed = time.monotonic() - t0
    budget = entry.BASE_CHECKPOINT_PREFLIGHT_TIMEOUT_S
    assert elapsed < budget, (
        f"the probe took {elapsed:.1f}s against a black hole, which does not fit "
        f"the entry's {budget}s budget — the caller's timeout fires first and the "
        f"refusal says 'could not be checked' instead of naming the weights"
    )
    assert all(p["reachable"] is False for p in st["parts"].values()), st
    msg = training.base_checkpoint_refusal("vit_t_em_organelles", st)
    assert msg and "cannot be trained at this site" in msg, msg


# ── the WIRING, which a review found was dead code ──────────────────────────


class _FakeRuntime:
    """Shaped like the composition handle, which is the point.

    `BioEngineRuntimeHandle.__getattr__` returns a bound method for ANY public
    name, so `getattr(runtime, "base_checkpoint_status", None)` is never None.
    A capability test written that way looks like it skips on an older replica
    and actually calls, fails, and refuses. This fake reproduces that: every
    attribute exists.
    """

    def __init__(self, caps, probe=None):
        self._caps = caps
        self._probe = probe

    async def ping(self):
        return {"status": "ok", "capabilities": list(self._caps)}

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)

        async def _call(*a, **k):
            if self._probe is None:
                raise AttributeError("'RuntimeApp' object has no attribute %r" % name)
            return self._probe(*a, **k)

        return _call


def _entry_instance(runtime_obj):
    import entry

    cls = getattr(entry.EntryApp, "func_or_class", entry.EntryApp)
    inst = object.__new__(cls)
    inst._enabled_backends = {"microsam", "cellpose"}
    inst.runtime = runtime_obj
    # NO LOGGER ATTRIBUTE IS SET HERE, DELIBERATELY. An earlier version of this
    # builder attached a stdlib logger to the instance, and that one line hid a
    # defect from all 21 arms in this file: `EntryApp` has no such attribute, so
    # the five logging calls the preflight used to make through `self` raised
    # `AttributeError` in production while every test here passed. The arms were
    # handing the subject an attribute it cannot have, so the suite was testing
    # a shape that does not exist. The module-level `logger` is what the other
    # 33 logging calls in `entry.py` use, and what the preflight uses now.
    #
    # Measured on a live KTH replica before the fix: the mirror seeded and
    # verified the weights, and then the call that LOGGED that success crashed
    # the run with `'EntryApp' object has no attribute 'logger'`.
    #
    # Leaving it off is what makes every arm below load-bearing for this. The
    # preflight logs on five paths, so any path reached through a non-existent
    # attribute now fails the arm that reaches it, instead of passing.
    return cls, inst


def test_an_OLDER_RUNTIME_SKIPS_rather_than_refusing_every_run():
    """A replica that does not advertise the probe must not stop training.

    During a rollout the entry can be newer than the runtime. This guard
    removes a late failure; it is not a safety boundary, so its absence has to
    restore the previous behaviour. A review measured that the first version
    did the opposite — `getattr` answered for a method that was not there, the
    call failed, and EVERY micro-sam run was refused.
    """
    cls, inst = _entry_instance(_FakeRuntime(caps=[], probe=None))
    asyncio.run(cls._refuse_unavailable_base_checkpoint(inst, "vit_b_lm"))


def test_a_runtime_that_ADVERTISES_the_probe_but_FAILS_it_REFUSES():
    """The other direction. Once a replica says it has the probe, a failure is
    a real failure and must not be mistaken for an old replica."""
    cls, inst = _entry_instance(
        _FakeRuntime(caps=["base_checkpoint_status"], probe=None)
    )
    with pytest.raises(ValueError) as exc:
        asyncio.run(cls._refuse_unavailable_base_checkpoint(inst, "vit_b_lm"))
    assert "vit_b_lm" in str(exc.value), exc.value


def test_an_unavailable_type_RAISES_naming_it():
    cls, inst = _entry_instance(
        _FakeRuntime(
            caps=["base_checkpoint_status"],
            probe=lambda mt: status({"encoder": UNREACHABLE}, model_type=mt),
        )
    )
    with pytest.raises(ValueError) as exc:
        asyncio.run(
            cls._refuse_unavailable_base_checkpoint(inst, "vit_t_em_organelles")
        )
    assert "vit_t_em_organelles" in str(exc.value), exc.value
    assert "no GPU was claimed" in str(exc.value), exc.value


def test_an_AVAILABLE_type_does_NOT_raise():
    """The control for the two above: a wiring that refused everything would
    pass both of them."""
    cls, inst = _entry_instance(
        _FakeRuntime(
            caps=["base_checkpoint_status"],
            probe=lambda mt: status(
                {"encoder": CACHED, "decoder": CACHED}, model_type=mt
            ),
        )
    )
    asyncio.run(cls._refuse_unavailable_base_checkpoint(inst, "vit_b_lm"))


# ── the guard must be WIRED to the real runtime, not just to a fake ─────────


def test_the_REAL_runtime_ADVERTISES_the_probe():
    """Every wiring test above builds a fake whose capabilities IT supplies, so
    none of them notices if the real runtime stops advertising the probe.

    A review measured the hole: setting `RUNTIME_CAPABILITIES = ()` left the
    whole suite byte-identically green while every micro-sam `start_training`
    silently took the "older runtime" skip and failed late again — the exact
    behaviour this guard exists to remove, switched off by a one-line edit.

    Renaming the method without updating the string, refactoring the tuple, or
    a `ping` rewrite that drops the key would all do the same.
    """
    import runtime

    cls = _runtime_cls()
    app = object.__new__(cls)
    app._loaded_model_type = None
    app._gpu_lock = asyncio.Lock()
    app.start_time = time.time()
    pong = asyncio.run(cls.ping(app))
    caps = pong.get("capabilities")
    assert caps, f"ping advertises no capabilities at all: {pong}"
    assert "base_checkpoint_status" in caps, (
        "the real runtime does not advertise base_checkpoint_status, so the "
        f"entry takes the older-runtime skip and the guard is off: {caps}"
    )


def test_every_ADVERTISED_capability_is_a_REAL_method():
    """The other direction of the same hole. A list that names a method which
    does not exist would have the entry call something absent and refuse every
    run — advertising is a promise, so it is checked against the class."""
    cls = _runtime_cls()
    import runtime

    for name in runtime.RUNTIME_CAPABILITIES:
        assert callable(
            getattr(cls, name, None)
        ), f"ping advertises {name!r}, which is not a method on the runtime"


def test_a_TIMED_OUT_probe_does_NOT_blame_micro_sam(monkeypatch):
    """A review found this sentence was a falsehood.

    The entry's timeout fallback used to build a part with `url: None`, and the
    decision renders that as "micro-sam publishes no URL for it" — which sends
    the reader to the registry when what actually happened is that THIS SITE
    could not get an answer in time. The failure is in the network here, not in
    micro-sam's publishing.
    """
    import entry

    monkeypatch.setattr(entry, "BASE_CHECKPOINT_PREFLIGHT_TIMEOUT_S", 0.2)

    async def _too_slow(*a, **k):
        await asyncio.sleep(5)

    class _Slow(_FakeRuntime):
        def __getattr__(self, name):
            if name == "base_checkpoint_status":
                return _too_slow
            return super().__getattr__(name)

    cls, inst = _entry_instance(_Slow(caps=["base_checkpoint_status"], probe=None))
    with pytest.raises(ValueError) as exc:
        asyncio.run(
            cls._refuse_unavailable_base_checkpoint(inst, "vit_t_em_organelles")
        )
    msg = str(exc.value)
    assert "vit_t_em_organelles" in msg, msg
    assert "publishes no URL" not in msg, (
        "a timeout is reported as micro-sam not publishing the weights, which "
        f"points the reader at the wrong system entirely: {msg}"
    )
    assert "did not answer within" in msg, msg


def test_start_training_REFUSES_WITHOUT_EVER_ASKING_FOR_THE_GPU(tmp_path, monkeypatch):
    """Round-1 item (d): the behavioural form of the ordering pin.

    The AST test asserts the CALL precedes the GPU gate in the source. This
    asserts the consequence a caller actually feels: on an unavailable model
    type, `_runtime_gpu_memory` is never awaited at all, so nothing queued for
    a slot before being told no.
    """
    import entry
    import training

    monkeypatch.setattr(training, "sessions_root", lambda: tmp_path)
    monkeypatch.setattr(training, "session_dir", lambda sid: tmp_path / sid)

    cls = getattr(entry.EntryApp, "func_or_class", entry.EntryApp)
    inst = object.__new__(cls)
    inst._enabled_backends = {"microsam", "cellpose"}
    # No logger attribute here either -- see `_entry_instance` for why.
    inst.runtime = _FakeRuntime(
        caps=["base_checkpoint_status"],
        probe=lambda mt: status({"encoder": UNREACHABLE}, model_type=mt),
    )

    asked = []

    async def _async_none(*a, **k):
        return None

    async def _async_pool(*a, **k):
        return None, None

    async def _gpu(*a, **k):
        asked.append(1)
        return {"available": False}

    inst._check_runtime_available = _async_none
    inst._resolve_pool_init = _async_pool
    inst._runtime_gpu_memory = _gpu

    with pytest.raises(ValueError) as exc:
        asyncio.run(
            cls.start_training(
                inst,
                train_images=[],
                train_labels=[],
                model_type="vit_t_em_organelles",
                context={"user": {"id": "u1", "is_anonymous": False}},
            )
        )
    assert "vit_t_em_organelles" in str(exc.value), exc.value
    assert asked == [], (
        "the GPU gate was asked even though the base checkpoint is "
        "unavailable — the caller queued for a slot before being told no"
    )


# ── the mirror fallback AT THE ADMISSION PATH ────────────────────────────────
#
# A review found the fallback had no production caller: the method existed and
# its own tests called it directly, so every method-level arm passed while a
# real run was still refused before the mirror was ever consulted. These arms
# drive `_refuse_unavailable_base_checkpoint` itself, which is the only thing
# that can tell "wired" from "written".


class _DispatchRuntime:
    """A fake runtime whose methods differ, and whose probe answer can CHANGE.

    The existing `_FakeRuntime` routes every attribute to one callable, which
    cannot express "the status says unreachable, then the mirror seeds, then
    the status says cached" -- and that transition is the whole behaviour under
    test.
    """

    def __init__(self, caps, handlers):
        self._caps = caps
        self._handlers = handlers
        self.calls = []

    async def ping(self):
        return {"status": "ok", "capabilities": list(self._caps)}

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)

        async def _call(*a, **k):
            self.calls.append(name)
            if name not in self._handlers:
                raise AttributeError("'RuntimeApp' object has no attribute %r" % name)
            return self._handlers[name](*a, **k)

        return _call


def _unreachable_parts(model_type):
    return {
        "model_type": model_type,
        "parts": {
            "encoder": {"cached": False, "reachable": False, "url": "https://up/e"},
            "decoder": {"cached": False, "reachable": False, "url": "https://up/d"},
        },
        "probe_error": None,
    }


def _cached_parts(model_type):
    return {
        "model_type": model_type,
        "parts": {
            "encoder": {"cached": True, "reachable": None, "url": None},
            "decoder": {"cached": True, "reachable": None, "url": None},
        },
        "probe_error": None,
    }


def test_the_ADMISSION_PATH_SEEDS_FROM_THE_MIRROR_then_ADMITS_the_run():
    """The arm the review asked for by name.

    Unreachable upstream and nothing cached: the old behaviour refuses here.
    With the fallback wired, the admission path seeds from the mirror,
    RE-PROBES, and admits.
    """
    state = {"seeded": False}

    def _status(model_type):
        return (
            _cached_parts(model_type)
            if state["seeded"]
            else _unreachable_parts(model_type)
        )

    def _ensure(model_type, **kw):
        state["seeded"] = True
        return {
            "model_type": model_type,
            "source": "mirror",
            "parts": {},
            "installed": [
                {"name": model_type, "sha256": "a" * 64, "bytes": 123},
                {"name": f"{model_type}_decoder", "sha256": "b" * 64, "bytes": 45},
            ],
            "unavailable": [],
            "error": None,
        }

    rt = _DispatchRuntime(
        caps=["base_checkpoint_status", "ensure_base_checkpoint"],
        handlers={"base_checkpoint_status": _status, "ensure_base_checkpoint": _ensure},
    )
    cls, inst = _entry_instance(rt)
    # Must NOT raise: this is the run being admitted.
    asyncio.run(cls._refuse_unavailable_base_checkpoint(inst, "vit_b_lm"))
    assert "ensure_base_checkpoint" in rt.calls, rt.calls
    # RE-PROBED rather than trusting the seeding result: the question is what
    # the cache now holds, and the probe is the only authority on that.
    assert rt.calls.count("base_checkpoint_status") >= 2, rt.calls


def test_a_fallback_that_INSTALLS_NOTHING_leaves_the_run_REFUSED():
    """Fail-closed. The cheap way to pass the arm above is to admit whenever the
    fallback was *attempted*, which would admit every run on a site where the
    mirror has nothing to offer."""

    def _ensure(model_type, **kw):
        return {
            "model_type": model_type,
            "source": "unavailable",
            "parts": {},
            "installed": [],
            "unavailable": [model_type],
            "error": None,
        }

    rt = _DispatchRuntime(
        caps=["base_checkpoint_status", "ensure_base_checkpoint"],
        handlers={
            "base_checkpoint_status": _unreachable_parts,
            "ensure_base_checkpoint": _ensure,
        },
    )
    cls, inst = _entry_instance(rt)
    with pytest.raises(ValueError):
        asyncio.run(cls._refuse_unavailable_base_checkpoint(inst, "vit_b_lm"))
    assert "ensure_base_checkpoint" in rt.calls, rt.calls


def test_a_fallback_that_RAISES_leaves_the_run_REFUSED_not_crashed():
    """A fence rejection arrives here as a plain RPC error. It must land as the
    ORIGINAL refusal -- a run admitted because the mirror blew up would be the
    worst of both."""

    def _ensure(model_type, **kw):
        raise RuntimeError("sha256 does not match the pinned ...")

    rt = _DispatchRuntime(
        caps=["base_checkpoint_status", "ensure_base_checkpoint"],
        handlers={
            "base_checkpoint_status": _unreachable_parts,
            "ensure_base_checkpoint": _ensure,
        },
    )
    cls, inst = _entry_instance(rt)
    with pytest.raises(ValueError):
        asyncio.run(cls._refuse_unavailable_base_checkpoint(inst, "vit_b_lm"))


def test_a_replica_that_does_NOT_advertise_the_fallback_is_not_asked_for_it():
    """The capability gate, in the direction that matters during a rollout: an
    older replica must not have a method it lacks called on it, because the
    handle answers for ANY public name and the call would fail at the far end."""
    rt = _DispatchRuntime(
        caps=["base_checkpoint_status"],  # no ensure_base_checkpoint
        handlers={"base_checkpoint_status": _unreachable_parts},
    )
    cls, inst = _entry_instance(rt)
    with pytest.raises(ValueError):
        asyncio.run(cls._refuse_unavailable_base_checkpoint(inst, "vit_b_lm"))
    assert "ensure_base_checkpoint" not in rt.calls, rt.calls


def test_an_UPSTREAM_REACHABLE_run_never_reaches_the_fallback_AT_THE_CALL_SITE():
    """Clause 3 at the real call site, not only in the method-level test.

    The review's point: "deNBI still uses upstream first" was true only because
    nothing called the fallback. Now that something does, the rule has to hold
    HERE -- a reachable part must be admitted without the mirror being asked.
    """

    def _reachable(model_type):
        return {
            "model_type": model_type,
            "parts": {
                "encoder": {"cached": False, "reachable": True, "url": "https://up/e"},
                "decoder": {"cached": True, "reachable": None, "url": None},
            },
            "probe_error": None,
        }

    rt = _DispatchRuntime(
        caps=["base_checkpoint_status", "ensure_base_checkpoint"],
        handlers={
            "base_checkpoint_status": _reachable,
            "ensure_base_checkpoint": lambda *a, **k: pytest.fail(
                "the mirror was consulted for a run upstream can serve"
            ),
        },
    )
    cls, inst = _entry_instance(rt)
    asyncio.run(cls._refuse_unavailable_base_checkpoint(inst, "vit_b_lm"))
    assert "ensure_base_checkpoint" not in rt.calls, rt.calls


def test_a_fallback_with_NOTHING_TO_DO_still_RE_PROBES_and_admits():
    """The round-2 defect: `installed: []` with no error is the GOOD outcome.

    `ensure_base_checkpoint` legitimately returns nothing installed when the
    state changed under the probe -- the file arrived between the probe and the
    fetch, or its own re-probe found the part cached after all. Keying the
    re-probe on `installed` kept the STALE refusal in exactly those cases, so a
    run whose weights ARE cached was refused saying "not cached here".
    """
    seq = {"n": 0}

    def _status(model_type):
        seq["n"] += 1
        # First answer refuses; by the second the file is there.
        return (
            _unreachable_parts(model_type)
            if seq["n"] == 1
            else _cached_parts(model_type)
        )

    def _ensure(model_type, **kw):
        # Nothing installed, no error: the disk re-check found the file had
        # arrived while we were asking.
        return {
            "model_type": model_type,
            "source": "cache",
            "parts": {},
            "installed": [],
            "unavailable": [],
            "error": None,
        }

    rt = _DispatchRuntime(
        caps=["base_checkpoint_status", "ensure_base_checkpoint"],
        handlers={"base_checkpoint_status": _status, "ensure_base_checkpoint": _ensure},
    )
    cls, inst = _entry_instance(rt)
    # Must NOT raise: the weights are cached by the time we ask again.
    asyncio.run(cls._refuse_unavailable_base_checkpoint(inst, "vit_b_lm"))
    assert rt.calls.count("base_checkpoint_status") >= 2, rt.calls


def test_a_fallback_that_reports_an_ERROR_does_NOT_re_probe():
    """The other side of the same condition. An error means the fallback could
    not establish anything, so the original refusal is the honest answer and a
    second probe would just be noise on the admission path."""

    def _ensure(model_type, **kw):
        return {
            "model_type": model_type,
            "source": "unavailable",
            "parts": {},
            "installed": [],
            "unavailable": [model_type],
            "error": "could not resolve mirror urls: ConnectionError: nope",
        }

    rt = _DispatchRuntime(
        caps=["base_checkpoint_status", "ensure_base_checkpoint"],
        handlers={
            "base_checkpoint_status": _unreachable_parts,
            "ensure_base_checkpoint": _ensure,
        },
    )
    cls, inst = _entry_instance(rt)
    with pytest.raises(ValueError):
        asyncio.run(cls._refuse_unavailable_base_checkpoint(inst, "vit_b_lm"))
    assert rt.calls.count("base_checkpoint_status") == 1, rt.calls


def test_the_preflight_NEVER_logs_through_SELF_because_EntryApp_HAS_NO_LOGGER():
    """`entry.py` must not reach a logger through `self`. Measured, not stylistic.

    `EntryApp` sets no `logger` attribute, so `self.logger.warning(...)` raises
    `AttributeError` the moment the line is reached. The preflight had five such
    calls and they shipped: on a live KTH replica the mirror seeded and verified
    the base checkpoint and then the call that LOGGED that success crashed the
    training run. Three of the five sat on paths whose documented job is to SKIP
    rather than stop training -- an older replica, and a transient ping failure
    -- so each one turned a deliberate tolerance into a crash.

    This is a SOURCE assertion on purpose, and it is the belt to the braces that
    `_entry_instance` provides. Removing the fake logger from the builder makes
    the behavioural arms catch any of the five paths they actually reach; this
    catches a sixth call added on a path no arm reaches, which is how the first
    five got in.

    The positive control matters: a scanner that silently matched nothing would
    pass this test forever. `entry.py` logs through the module-level `logger`
    dozens of times, so the control asserts the scan can see those.
    """
    import ast
    import pathlib

    src = pathlib.Path(__file__).with_name("entry.py").read_text()
    tree = ast.parse(src)

    through_self = []
    module_level = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Attribute):
            continue
        # `self.logger` -> Attribute(value=Name('self'), attr='logger')
        if node.attr == "logger" and isinstance(node.value, ast.Name):
            if node.value.id == "self":
                through_self.append(node.lineno)
        # `logger.warning` -> Attribute(value=Name('logger'), attr='warning')
        if isinstance(node.value, ast.Name) and node.value.id == "logger":
            module_level.append(node.lineno)

    assert len(module_level) >= 20, (
        "POSITIVE CONTROL FAILED: the scan found only %d module-level logger "
        "uses in entry.py, so it is not seeing logging calls at all and its "
        "silence about `self.logger` would mean nothing" % len(module_level)
    )
    assert not through_self, (
        "entry.py reaches a logger through `self` at line(s) %s. EntryApp has "
        "no `logger` attribute, so every one of those raises AttributeError "
        "when reached. Use the module-level `logger`." % through_self
    )


def test_a_RUNTIME_WHOSE_PING_RAISES_skips_the_preflight_WITHOUT_crashing():
    """Path 1 of the five logging sites: `ping()` itself fails.

    The guard treats this as a runtime problem and skips, rather than turning
    it into a training refusal -- `_check_runtime_available` has already said
    the runtime was reachable a moment ago. The skip is reached only by passing
    THROUGH a logging call, so before the fix this raised `AttributeError` and
    the deliberate tolerance became a crashed training call.

    No arm covered this path. A mutant restoring all five logging calls through
    `self` reddened three behavioural arms, not five, which is how I know.
    """

    class _PingRaises:
        async def ping(self):
            raise RuntimeError("ping timed out")

        def __getattr__(self, name):
            if name.startswith("_"):
                raise AttributeError(name)

            async def _call(*a, **k):
                raise AssertionError(
                    "nothing should be called after a failed ping, got %r" % name
                )

            return _call

    cls, inst = _entry_instance(_PingRaises())
    # Returns rather than raising: the run is admitted, not refused.
    asyncio.run(cls._refuse_unavailable_base_checkpoint(inst, "vit_b_lm"))


def test_a_RE_PROBE_that_RAISES_after_seeding_leaves_the_run_REFUSED_not_crashed():
    """Path 5 of the five: the post-seeding re-probe fails.

    The mirror seeded something, so the refusal has to be recomputed -- and if
    that recomputation cannot be done, the ORIGINAL refusal stands. Failing
    closed is the point: admitting the run because the re-check broke would
    restore exactly the late failure this guard removes.

    The surviving refusal must arrive as the refusal, NOT as an
    `AttributeError` from the logging call on the way to it. Both are
    exceptions, so the arm pins the type and the message rather than just
    asserting that something was raised.
    """
    calls = {"n": 0}

    def _status(model_type):
        calls["n"] += 1
        if calls["n"] == 1:
            return _unreachable_parts(model_type)
        raise RuntimeError("re-probe exploded")

    def _ensure(model_type, **kw):
        return {
            "model_type": model_type,
            "source": "mirror",
            "parts": {},
            "installed": [{"name": model_type, "sha256": "a" * 64, "bytes": 1}],
            "unavailable": [],
            "error": None,
        }

    runtime = _DispatchRuntime(
        caps=["base_checkpoint_status", "ensure_base_checkpoint"],
        handlers={
            "base_checkpoint_status": _status,
            "ensure_base_checkpoint": _ensure,
        },
    )
    cls, inst = _entry_instance(runtime)
    # PINS THE TYPE AND THE MESSAGE, which is what this arm's docstring claims
    # and what an earlier version of it did NOT do. It used
    # `pytest.raises(Exception)` plus "not an AttributeError", and a review
    # mutant -- a bare `raise` in the except around the re-probe, so a re-probe
    # failure CRASHES instead of keeping the refusal -- SURVIVED it. That is the
    # same defect this file exists to prevent: an arm asserting less than it
    # says. `ValueError` is what the refusal raises (entry.py), and the refusal
    # text names the model type, so `match` binds to the refusal specifically
    # rather than to any ValueError that happens by.
    with pytest.raises(ValueError, match="vit_b_lm") as ei:
        asyncio.run(cls._refuse_unavailable_base_checkpoint(inst, "vit_b_lm"))
    assert not isinstance(ei.value, AttributeError), (
        "the run was stopped by an AttributeError from a logging call, not by "
        "the refusal: %r" % (ei.value,)
    )
    # The phrase is COPIED FROM THE REAL MESSAGE, captured by running this arm,
    # not guessed. My first attempt asserted the word "refused", which does not
    # appear: the "neither cached nor reachable" branch says "cannot be trained
    # at this site: its base checkpoint is unavailable". Writing an assertion
    # from what I assumed the text said is the same mistake, one level along, as
    # writing a fixture from what I assumed the class had.
    assert "base checkpoint is unavailable" in str(ei.value), (
        "the surviving exception is a ValueError naming the model type but does "
        "not read as the base-checkpoint refusal: %r" % (ei.value,)
    )
    assert calls["n"] >= 2, "the re-probe was never attempted"


@pytest.mark.parametrize("card_mb, starts", [(12282, True), (11264, False)])
def test_a_card_with_12_GB_may_train_CELLPOSE_SAM_and_a_smaller_one_not(
    monkeypatch, card_mb, starts
):
    """Through start_training's own check. A training with all the app holds beside it
    peaked at 9,374 MB. 12,282 MB is what a card sold with 12 GB reports."""
    import entry
    import trainers

    cls = getattr(entry.EntryApp, "func_or_class", entry.EntryApp)
    inst = object.__new__(cls)
    inst._enabled_backends = {"microsam", "cellpose"}

    async def nothing(*a, **k):
        return None

    async def gpu(*a, **k):
        return {"available": True, "total_mb": card_mb, "device_name": "a card"}

    class _Beyond(Exception):
        """The card was accepted: the next step is reached."""

    def beyond(*a, **k):
        raise _Beyond

    inst._check_runtime_available = inst._refuse_unavailable_base_checkpoint = nothing
    inst._runtime_gpu_memory = gpu
    monkeypatch.setattr(entry.training_length, "training_images", beyond)
    with pytest.raises(_Beyond if starts else trainers.TrainingRequestRefused) as told:
        asyncio.run(
            cls.start_training(
                inst,
                train_images=["a.tif"],
                train_labels=["b.tif"],
                model_type="cpsam",
                context={"user": {"id": "u1", "is_anonymous": False}},
            )
        )
    if not starts:
        assert told.value.code == trainers.RefusalCode.INSUFFICIENT_GPU_MEMORY
        assert "11500 MB" in str(told.value) and "11264 MB" in str(told.value)
