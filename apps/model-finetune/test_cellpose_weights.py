"""Cellpose's starting weights: from its own site, checked, and with a clear word if not.

A site that Hugging Face refuses (429) could not use Cellpose-DINO at all: one try, and
"HTTP Error 429" as the only word to the user, after the images had been annotated.
"""

from __future__ import annotations

import hashlib
import io
import os
import subprocess
import sys
import threading
import types
import urllib.error
from pathlib import Path

import pytest

import base_checkpoint_mirror as bcm
import cellpose_weights as cw
import trainers
import training

BYTES = b"the weights" * 100
NAME = "cpdino"


@pytest.fixture
def site(tmp_path, monkeypatch):
    """A server with an empty model folder; ``site.answers`` is what the net gives."""
    models = types.ModuleType("cellpose.models")
    models.MODEL_DIR = tmp_path / "models"
    package = types.ModuleType("cellpose")
    package.models = models
    monkeypatch.setitem(sys.modules, "cellpose", package)
    monkeypatch.setitem(sys.modules, "cellpose.models", models)
    digest = hashlib.sha256(BYTES).hexdigest()
    monkeypatch.setitem(cw.PINS, NAME, (None, digest, len(BYTES)))
    out = types.SimpleNamespace(
        folder=models.MODEL_DIR, asked=[], slept=[], answers={}, ranged=[]
    )

    def urlopen(request, timeout):
        url = request if isinstance(request, str) else request.full_url
        host = cw._host(url)
        out.asked.append(host)
        out.ranged.append(not isinstance(request, str))
        given = out.answers[host]
        given = given.pop(0) if isinstance(given, list) else given
        if isinstance(given, Exception):
            raise given
        return io.BytesIO(given)

    monkeypatch.setattr(cw.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(cw.time, "sleep", out.slept.append)
    return out


HF = "huggingface.co"


def _http(code, reason="Too Many Requests", **headers):
    return urllib.error.HTTPError("u", code, reason, headers, None)


def test_the_file_comes_from_the_site_that_publishes_it(site):
    site.answers = {HF: BYTES}
    cw.ensure(NAME)
    assert (site.folder / NAME).read_bytes() == BYTES
    assert site.asked == [HF]


def test_a_file_that_is_here_is_not_fetched(site):
    site.folder.mkdir()
    (site.folder / NAME).write_bytes(BYTES)
    cw.ensure(NAME)
    assert site.asked == [] and cw.status(NAME)["cached"] is True
    assert site.asked == []


def test_half_a_file_is_not_the_file(site):
    site.folder.mkdir()
    (site.folder / NAME).write_bytes(BYTES[:50])
    site.answers = {HF: BYTES}
    assert cw.here(NAME) is False
    cw.ensure(NAME)
    assert (site.folder / NAME).read_bytes() == BYTES


def test_a_site_that_is_busy_is_asked_a_second_time(site):
    site.answers = {HF: [_http(429), BYTES]}
    cw.ensure(NAME)
    assert site.asked == [HF, HF] and len(site.slept) == 1
    assert (site.folder / NAME).read_bytes() == BYTES


@pytest.mark.parametrize("wrong", [b"x" * len(BYTES), BYTES + b"x"])
def test_WRONG_bytes_are_never_put_there(site, wrong):
    site.answers = {HF: wrong}
    with pytest.raises(cw.BaseWeightsUnavailable, match="other bytes than expected"):
        cw.ensure(NAME)
    # Another try gives the same bytes, so there is none.
    assert site.asked == [HF] and list(site.folder.iterdir()) == []


def test_the_error_says_WHO_refused_and_what_helps(site):
    site.answers = {HF: _http(429)}
    with pytest.raises(cw.BaseWeightsUnavailable) as e:
        cw.ensure(NAME)
    text = str(e.value)
    assert f"{HF} answered 429 (Too Many Requests)" in text and NAME in text
    assert "Choose another model" in text and "operator" in text
    assert site.asked == [HF, HF]


def test_a_download_that_BREAKS_OFF_is_tried_again(site):
    site.answers = {HF: [BYTES[:300], BYTES]}
    cw.ensure(NAME)
    assert site.asked == [HF, HF] and len(site.slept) == 1
    assert (site.folder / NAME).read_bytes() == BYTES
    (site.folder / NAME).unlink()
    site.answers = {HF: BYTES[:300]}
    with pytest.raises(cw.BaseWeightsUnavailable) as e:
        cw.ensure(NAME)
    assert f"broke off after 300 of {len(BYTES)} bytes" in str(e.value)
    assert "mirror" not in str(e.value) and list(site.folder.iterdir()) == []


def test_the_module_does_not_import_bioengine_in_a_NEW_process(tmp_path):
    """The training subprocess imports it. There, `import bioengine` takes the process for
    a new replica and can replace the app's source folder while the app runs."""
    (tmp_path / "cellpose").mkdir()
    (tmp_path / "cellpose" / "__init__.py").write_text("")
    models = tmp_path / "models"
    models.mkdir()
    (tmp_path / "cellpose" / "models.py").write_text(f"MODEL_DIR = {str(models)!r}")
    code = f"""
import sys, io
sys.path[:0] = [{str(tmp_path)!r}, {str(Path(cw.__file__).parent)!r}]
import hashlib, cellpose_weights as cw
digest = hashlib.sha256(b"abc").hexdigest()
cw.PINS["cpdino"] = (None, digest, 3)
cw.urllib.request.urlopen = lambda *a, **k: io.BytesIO(b"abc")
assert "huggingface.co" in cw.ensure("cpdino")   # fetched
assert cw.ensure("cpdino") is None               # here
assert cw.status("cpdino")["cached"]
print([m for m in sys.modules if m.split(".")[0] == "bioengine"])
"""
    env = {**os.environ, "BIOENGINE_APP_DIR": str(tmp_path / "app")}
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env=env
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "[]"


@pytest.mark.parametrize("other_error", [_http(404, "Not Found"), _http(403, "No")])
def test_a_plain_no_is_not_asked_again(site, other_error):
    site.answers = {HF: other_error}
    with pytest.raises(cw.BaseWeightsUnavailable, match=str(other_error.code)):
        cw.ensure(NAME)
    assert site.asked == [HF]


@pytest.mark.parametrize(
    "asked,pause", [("7", 7.0), ("3600", cw.MAX_PAUSE_S), ("Wed, 01 Jan", 15.0)]
)
def test_the_pause_is_the_one_asked_for_but_not_an_hour(asked, pause):
    assert cw._pause(_http(429, **{"Retry-After": asked})) == pause


def test_a_name_that_is_not_Cellposes_is_left_alone(site):
    cw.ensure("/some/checkpoint.pt")
    assert site.asked == []


def test_one_bad_moment_does_not_refuse_a_training(site):
    site.answers = {HF: [_http(429, **{"Retry-After": "60"}), b"x"]}
    assert cw.status(NAME)["reachable"] is True
    assert site.slept == [cw.PROBE_PAUSE_S], "not the minute it asked for"


def test_the_status_asks_for_one_byte_only(site):
    site.answers = {HF: b"x"}
    found = cw.status(NAME)
    assert found["cached"] is False and found["reachable"] is True
    assert site.ranged == [True] and not site.folder.exists()


def test_a_site_that_is_REFUSED_gets_the_reason_before_the_start(site):
    site.answers = {HF: _http(429)}
    refusal = training.base_checkpoint_refusal(NAME, {"parts": {NAME: cw.status(NAME)}})
    assert "answered 429" in refusal and "Nothing was started" in refusal
    site.answers = {HF: b"x"}
    found = {"parts": {NAME: cw.status(NAME)}}
    assert training.base_checkpoint_refusal(NAME, found) is None


def test_every_Cellpose_model_we_offer_is_pinned():
    for model_type in trainers.CELLPOSE.model_types:
        assert training.cellpose_base_model(model_type) in cw.PINS
    for _, digest, size in cw.PINS.values():
        assert len(digest) == 64 and size > 1e8


def test_the_pins_of_micro_SAM_do_not_let_a_Cellpose_file_through():
    _, digest, size = cw.PINS["cpdino-vitb"]
    bcm.check_digest("cpdino-vitb", digest, size, cw.PINS)
    with pytest.raises(bcm.MirrorVerificationError):
        bcm.check_digest("cpdino-vitb", digest, size)


# --- where the app uses it ---


class _Models:
    def __init__(self, log):
        self.log = log

    def CellposeModel(self, gpu, pretrained_model, use_bfloat16=True):
        self.log.append(("model", str(pretrained_model)))
        raise RuntimeError("far enough")


@pytest.fixture
def runtime(monkeypatch, site):
    import runtime_cellpose as rc

    log = []
    monkeypatch.setattr(cw, "ensure", lambda name: log.append(("ensure", name)))
    models = _Models(log)
    models.MODEL_DIR = site.folder
    monkeypatch.setitem(sys.modules, "cellpose.models", models)
    sys.modules["cellpose"].models = models
    cls = getattr(rc.CellposeRuntime, "func_or_class", rc.CellposeRuntime)
    one = cls.__new__(cls)
    one._loaded_key, one._model, one.log = None, None, log
    monkeypatch.setattr(cls, "_device", lambda self: "cpu")
    return one


def test_the_runtime_puts_them_there_BEFORE_Cellpose_looks(runtime, tmp_path):
    for load in (
        lambda: runtime._ensure_model(None, NAME),
        lambda: runtime._base_state_dict(NAME),
    ):
        runtime.log.clear()
        with pytest.raises(RuntimeError, match="far enough"):
            load()
        assert runtime.log == [("ensure", NAME), ("model", NAME)]
    own = tmp_path / "own.pt"
    own.write_bytes(b"w")
    runtime.log.clear()
    with pytest.raises(RuntimeError, match="far enough"):
        runtime._ensure_model(str(own), NAME)
    assert runtime.log == [("model", str(own))]


@pytest.mark.asyncio
async def test_a_network_that_says_NOTHING_is_named_in_time(runtime, monkeypatch):
    import time

    import entry

    assert cw.STATUS_BUDGET_S < entry.BASE_CHECKPOINT_PREFLIGHT_TIMEOUT_S
    monkeypatch.setattr(cw, "STATUS_BUDGET_S", 0.05)
    monkeypatch.setattr(cw, "status", lambda name: threading.Event().wait(0.5))
    begin = time.monotonic()
    found = await runtime.base_checkpoint_status(NAME)
    assert time.monotonic() - begin < 0.4
    refusal = training.base_checkpoint_refusal(NAME, found)
    assert f"{HF} gave no answer" in refusal


@pytest.mark.asyncio
async def test_the_runtime_names_the_models_it_cannot_get(runtime, monkeypatch):
    asked = []

    def status(name):
        asked.append(name)
        bad = name == NAME
        return {
            "cached": not bad,
            "reachable": False if bad else None,
            "url": None,
            "reason": "huggingface.co answered 429",
        }

    monkeypatch.setattr(cw, "status", status)
    assert runtime.base_weights_missing() == {}, "it never waits"
    await runtime._weights_look
    missing = runtime.base_weights_missing()
    assert list(missing) == [NAME] and "answered 429" in missing[NAME]
    assert len(asked) == len(trainers.CELLPOSE.model_types), "remembered"
    # An old answer is given at once, and a new look starts beside it. A bad answer is
    # old after a minute, a good one after ten.
    assert runtime.WEIGHTS_MISSING_TTL_S < runtime.WEIGHTS_REPORT_TTL_S
    runtime._weights_looked_at -= runtime.WEIGHTS_MISSING_TTL_S + 1
    first = runtime._weights_look
    assert runtime.base_weights_missing() == missing
    assert runtime._weights_look is not first
    await runtime._weights_look
    assert len(asked) == 2 * len(trainers.CELLPOSE.model_types)
    runtime._weights_missing = {}
    runtime._weights_looked_at -= runtime.WEIGHTS_MISSING_TTL_S + 1
    look = runtime._weights_look
    assert runtime.base_weights_missing() == {} and runtime._weights_look is look


def test_the_training_worker_puts_them_there_too():
    source = Path(cw.__file__).with_name("train_worker_cellpose.py").read_text()
    put = source.index("= cellpose_weights.ensure(base)")
    assert put < source.index("pretrained_model=base")


@pytest.mark.asyncio
async def test_the_list_of_models_says_it_BEFORE_an_annotation(monkeypatch):
    import entry

    pings = []

    class Runtime:
        def __init__(self, answer):
            self.answer = answer

        async def ping(self):
            pings.append(self.answer)
            if isinstance(self.answer, Exception):
                raise self.answer
            return {"store": {"writable": True}, **self.answer}

    async def gpu(self, backend):
        return {"available": True, "total_mb": 48000, "source": "detected"}

    cls = entry.EntryApp.func_or_class
    app = cls.__new__(cls)
    app._enabled_backends = {"microsam", "cellpose"}
    runtimes = {}
    monkeypatch.setattr(
        cls, "_runtime_for", lambda self, m: runtimes["cp" in m and "cellpose"]
    )
    monkeypatch.setattr(cls, "_gpu_view", gpu)
    monkeypatch.setattr(cls, "_training_parameter_schema", lambda self: [])

    async def said(cellpose):
        runtimes.update({"cellpose": Runtime(cellpose), False: Runtime({})})
        listed = (await app.get_training_capabilities())["models"]
        return {m["model_type"]: m for m in listed}

    models = await said({"base_weights_missing": {NAME: f"{HF} answered 429"}})
    assert models[NAME]["trainable"] is False
    assert models[NAME]["reason_code"] == "base_checkpoint_unavailable"
    assert "answered 429" in models[NAME]["reason"]
    assert models["cpsam"]["trainable"] is True
    assert models["vit_b_lm"]["trainable"] is True
    assert len(pings) == 2, "one call for each backend, as before"
    # It is there again; a runtime from before this answer; one that does not answer.
    for answer in ({"base_weights_missing": {}}, {}, RuntimeError("gone")):
        await said({"base_weights_missing": {NAME: "gone"}})
        assert (await said(answer))[NAME]["reason_code"] is None


@pytest.mark.asyncio
async def test_a_training_is_REFUSED_before_it_starts(runtime, monkeypatch):
    """The preflight of start_training, against the real runtime methods."""
    import entry

    cls = entry.EntryApp.func_or_class
    app = cls.__new__(cls)
    monkeypatch.setattr(cls, "_runtime_for", lambda self, m: runtime)
    runtime._gpu_lock = types.SimpleNamespace(locked=lambda: False)
    runtime.start_time = 0.0
    monkeypatch.setattr(type(runtime), "_store_report", lambda self: {})
    reason = "huggingface.co answered 429"
    gone = {"cached": False, "reachable": False, "url": "u", "reason": reason}
    monkeypatch.setattr(cw, "status", lambda name: gone)
    assert trainers.CELLPOSE.has(trainers.FEATURE_BASE_CHECKPOINT_PREFLIGHT)
    with pytest.raises(trainers.TrainingRequestRefused, match="answered 429") as e:
        await app._refuse_unavailable_base_checkpoint(NAME)
    assert trainers.refusal_code_of(e.value) == "base_checkpoint_unavailable"
    monkeypatch.setattr(cw, "status", lambda name: {**gone, "cached": True})
    await app._refuse_unavailable_base_checkpoint(NAME)
    pong = await runtime.ping()
    assert "base_checkpoint_status" in pong["capabilities"]
    assert isinstance(pong["base_weights_missing"], dict)
    await runtime._weights_look
