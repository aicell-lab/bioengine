"""``infer`` says so when a ``postprocessing`` setting had no effect.

An unknown key used to be dropped without a word, so a caller took the masks for
the result of a setting that was never applied. For a micro-SAM model the whole
dict was handed to micro-SAM's ``generate``, which does not know the argument.
"""

from __future__ import annotations

import numpy as np
import pytest

import entry
import trainers

NESTED = {"cellpose_flow_dynamics": {"flow_threshold": 0.8}}


def _take(spec, postprocessing):
    kwargs = {}
    return entry._take_postprocessing(spec, postprocessing, kwargs), kwargs


@pytest.mark.parametrize("nothing", [None, {}])
def test_no_postprocessing_is_no_warning(nothing):
    assert _take(trainers.CELLPOSE, nothing) == (None, {})


def test_known_keys_are_used_without_a_warning():
    post = {"flow_threshold": 0.8, "cellprob_threshold": -1, "niter": 200}
    assert _take(trainers.CELLPOSE, post) == (None, {"postprocessing": post})


@pytest.mark.parametrize("bad", [NESTED, {"min_size": 30}, {"flow_treshold": 0.1}])
def test_an_unknown_key_is_named_and_the_known_one_still_used(bad):
    warning, kwargs = _take(trainers.CELLPOSE, {"niter": 200, **bad})
    assert repr(next(iter(bad))) in warning and "'niter'" not in warning
    for key in trainers.CELLPOSE.postprocessing_keys:
        assert key in warning
    assert kwargs == {"postprocessing": {"niter": 200}}


def test_only_unknown_keys_leave_nothing_for_the_runtime():
    assert _take(trainers.CELLPOSE, NESTED)[1] == {}


@pytest.mark.parametrize("spec", [trainers.MICROSAM, trainers.MICROSAM_INTERACTIVE])
def test_micro_sam_gets_none_of_it_and_the_caller_hears_so(spec):
    warning, kwargs = _take(spec, {"flow_threshold": 0.8})
    assert "had no effect" in warning and "do not use it" in warning
    assert kwargs == {}


def test_an_external_trainer_gets_the_dict_as_sent():
    spec = trainers.TrainerSpec(name="other", model_types=("x",))
    assert _take(spec, NESTED) == (None, {"postprocessing": NESTED})


class _Runtime:
    """Stands in for a runtime; keeps what it was asked with."""

    async def evaluate(self, *, images, model_type, checkpoint, generate_kwargs):
        self.asked = generate_kwargs
        return [{"output": np.zeros((2, 2), "int32")} for _ in images]

    async def auto_segment_from_embedding(
        self, *, embeddings, model_type, checkpoint, generate_kwargs
    ):
        self.asked = generate_kwargs
        return [{"output": np.zeros((2, 2), "int32")} for _ in embeddings]


class _App:
    """The parts of the entry ``infer`` calls on its way to a runtime."""

    def __init__(self, package_type="cpsam"):
        self.runtime, self.package_type = _Runtime(), package_type
        self._registry = trainers.build_registry(
            handles={}, enabled={"microsam", "cellpose"}, environ={}
        )

    def _runtime_for(self, model_type):
        return self.runtime

    def _embedding_trainer(self, model_type, what):
        return self.runtime

    async def _check_runtime_available(self, model_type):
        return None

    async def _resolve_image(self, source):
        return source

    async def _resolve_embedding(self, source):
        return {"model_type": "vit_b_lm"}

    async def _fetch_model_package(self, model_id, token):
        return {"model_type": self.package_type, "weights_path": "w"}


async def _infer(monkeypatch, postprocessing, **kwargs):
    app = _App()
    monkeypatch.setattr(entry, "_trainer_registry", lambda _: app._registry)
    call = dict(
        input_arrays=[np.zeros((2, 2)), np.zeros((2, 2))],
        embeddings=None,
        model_type="cpsam",
        min_size=None,
        session_id=None,
        model_id=None,
        model_token=None,
    )
    call.update(kwargs)
    method = getattr(entry.EntryApp, "func_or_class", entry.EntryApp).infer
    method = getattr(method, "__wrapped__", method)
    out = await method(app, postprocessing=postprocessing, **call)
    return out, app.runtime.asked


WAYS = {
    "a built-in model": {},
    "an exported package": {"model_id": "a/b"},
    "an embedding": {"input_arrays": None, "embeddings": ["a", "b"]},
}


@pytest.mark.asyncio
@pytest.mark.parametrize("way", WAYS)
async def test_every_way_into_infer_warns_beside_each_mask(monkeypatch, way):
    out, asked = await _infer(monkeypatch, NESTED, **WAYS[way])
    assert len(out) == 2 and all("had no effect" in item["warning"] for item in out)
    assert all(item["output"].shape == (2, 2) for item in out)
    assert "postprocessing" not in asked


@pytest.mark.asyncio
async def test_a_good_call_is_answered_exactly_as_before(monkeypatch):
    out, asked = await _infer(monkeypatch, {"niter": 200})
    assert all(set(item) == {"output"} for item in out)
    assert asked == {"postprocessing": {"niter": 200}}
