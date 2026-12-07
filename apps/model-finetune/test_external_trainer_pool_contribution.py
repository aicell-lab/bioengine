"""A trainer plugged in through ``MODEL_FINETUNE_TRAINERS`` can say it supports
community-pool contribution, and one that does not is refused BY FEATURE.

Before this, ``parse_external`` hardcoded ``features`` to
``{automatic_segmentation}``, so no external trainer could declare anything, and
``contribute`` resolved the session's trainer with ``trainers.builtin_spec`` —
which answers None for every external trainer. The two together meant a plugin's
finished run was refused with the prose ``"contribute currently accepts cpsam
(cellpose) sessions only."``: no refusal code, no feature name, and an
instruction a plugin's operator cannot act on, since changing their model type to
cpsam would route the run to cellpose instead of to their trainer.

What the pool side accepts is a SEPARATE question and is deliberately still
cpsam-only here. ``test_a_declaring_trainer_gets_PAST_the_feature_gate`` pins
that seam: the feature gate lets a declaring external trainer through, and the
model-type gate behind it refuses it for the pool's own reason. Which keeps the
six live cpsam pools behaving as they do today while making the FIRST refusal
honest about what is missing.

No GPU, no torch, no live Hypha: the registry is built from the environment on
every call (``entry._trainer_registry``), so an external trainer is a
``monkeypatch.setenv`` away.
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

import trainers

_SESSION = "2026-12-07-101500"


#: One external trainer, with whatever features the arm wants it to declare.
def _config(features: Optional[List[str]] = None, name: str = "toy") -> str:
    item: Dict[str, Any] = {
        "name": name,
        "service": "lab-ws/toy-trainer",
        "model_types": [f"{name}-small", f"{name}-large"],
        "family": "toy",
        "size": "small",
    }
    if features is not None:
        item["features"] = features
    return json.dumps([item])


# ── 1. the declaration itself ────────────────────────────────────────────────


def test_an_external_trainer_can_DECLARE_pool_contribution():
    (spec,) = trainers.parse_external(_config(["pool_contribution"]))
    assert spec.has(trainers.FEATURE_POOL_CONTRIBUTION), sorted(spec.features)


def test_declaring_one_feature_does_not_take_the_ALWAYS_ON_one_away():
    """The declared list is unioned with the always-on set, not substituted for
    it. Substitution would be invisible in the arm above and would silently cost
    an external trainer ``evaluate``'s automatic segmentation."""
    (spec,) = trainers.parse_external(_config(["pool_contribution"]))
    assert spec.features == frozenset(
        {trainers.FEATURE_POOL_CONTRIBUTION, trainers.FEATURE_AUTOMATIC_SEGMENTATION}
    ), sorted(spec.features)


def test_CONTROL_a_trainer_that_declares_NOTHING_is_exactly_as_before():
    """The pre-change behaviour, so the arms above cannot pass by the key being
    ignored and every external trainer getting the feature."""
    (spec,) = trainers.parse_external(_config())
    assert spec.features == frozenset({trainers.FEATURE_AUTOMATIC_SEGMENTATION})
    assert not spec.has(trainers.FEATURE_POOL_CONTRIBUTION)


def test_declaring_the_always_on_feature_is_accepted_as_a_NO_OP():
    """Naming what is already true is not a configuration error."""
    (spec,) = trainers.parse_external(_config(["automatic_segmentation"]))
    assert spec.features == frozenset({trainers.FEATURE_AUTOMATIC_SEGMENTATION})


@pytest.mark.parametrize(
    "features, match",
    [
        # A bare string is iterable, so a `for f in declared` with no type check
        # would walk its characters and refuse with "unknown feature 'p'".
        ("pool_contribution", "must be a list of strings"),
        ([3], "must be a list of strings"),
        (["pool-contribution"], "unknown feature"),
        (["nope"], "unknown feature"),
        # Known features that an external trainer may NOT declare: each is
        # served by a trainer method a remote trainer does not implement.
        (["embedding"], "cannot declare"),
        (["onnx_decoder"], "cannot declare"),
        (["base_checkpoint_preflight"], "cannot declare"),
        (["pool_contribution", "embedding"], "cannot declare"),
    ],
)
def test_a_bad_features_declaration_is_REFUSED_at_configuration_time(features, match):
    with pytest.raises(trainers.TrainerConfigError, match=match):
        trainers.parse_external(_config(features))


def test_the_refusal_NAMES_what_may_be_declared():
    """An operator who guessed wrong has to be able to read the right answer out
    of the refusal; "cannot declare 'embedding'" alone does not say what can."""
    with pytest.raises(trainers.TrainerConfigError) as exc:
        trainers.parse_external(_config(["embedding"]))
    assert trainers.FEATURE_POOL_CONTRIBUTION in str(exc.value)
    assert trainers.FEATURE_AUTOMATIC_SEGMENTATION in str(exc.value)


def test_the_declarable_set_is_a_SUBSET_of_the_features_that_exist():
    """A typo in either constant would offer a feature nothing reads."""
    assert trainers.EXTERNAL_DECLARABLE <= set(trainers.FEATURES)
    assert trainers.EXTERNAL_ALWAYS <= set(trainers.FEATURES)
    assert not trainers.EXTERNAL_DECLARABLE & trainers.EXTERNAL_ALWAYS


# ── 2. what the annotate page reads ─────────────────────────────────────────


def _entry_class():
    import entry

    obj = entry.EntryApp
    cls = getattr(obj, "func_or_class", None) or obj
    assert isinstance(cls, type), "EntryApp is not reachable as a class"
    return entry, cls


class _PingRuntime:
    """A runtime that answers the two probes `get_training_capabilities` makes."""

    async def gpu_status(self, max_age_s=None):
        return {"available": True, "total_mb": 40000, "source": "detected"}

    async def store_status(self, max_age_s=None):
        return {"writable": True, "detail": "ok"}


def _caps_entry(cls):
    inst = cls.__new__(cls)
    rt = _PingRuntime()
    inst._enabled_backends = {"cellpose"}
    inst._runtime_for = lambda model_type=None: rt
    inst.declared_gpu_memory_mb = 40000
    inst.declared_gpu_device = "declared-for-test"
    inst._store_view_unreachable_at = {}
    return inst


async def _features_of(cls, backend: str) -> Dict[str, List[str]]:
    caps = await _caps_entry(cls).get_training_capabilities()
    return {
        m["model_type"]: m["features"]
        for m in caps["models"]
        if m["backend"] == backend
    }


@pytest.mark.asyncio
async def test_capabilities_report_the_declared_feature_for_EVERY_model_type(
    monkeypatch,
):
    entry, cls = _entry_class()
    monkeypatch.setattr(entry, "_TRAINING_ENV_ALLOWS", True)
    monkeypatch.setenv(trainers.ENV_TRAINERS, _config(["pool_contribution"]))
    by_type = await _features_of(cls, "toy")
    assert set(by_type) == {"toy-small", "toy-large"}, by_type
    for model_type, features in by_type.items():
        assert trainers.FEATURE_POOL_CONTRIBUTION in features, (model_type, features)


@pytest.mark.asyncio
async def test_CONTROL_capabilities_do_NOT_report_it_when_it_is_not_declared(
    monkeypatch,
):
    entry, cls = _entry_class()
    monkeypatch.setattr(entry, "_TRAINING_ENV_ALLOWS", True)
    monkeypatch.setenv(trainers.ENV_TRAINERS, _config())
    by_type = await _features_of(cls, "toy")
    assert by_type, "the external trainer did not reach the capabilities report"
    for model_type, features in by_type.items():
        assert trainers.FEATURE_POOL_CONTRIBUTION not in features, (
            model_type,
            features,
        )


# ── 3. the refusal `contribute` gives ───────────────────────────────────────


def _contribute_of(instance) -> Any:
    """The real ``contribute`` coroutine bound to a stub instance (``EntryApp``
    is a Ray Serve Deployment once ``@bioengine.app`` has run, so its methods
    are not reachable through it)."""
    import entry

    return entry.EntryApp.func_or_class.contribute.__get__(instance)


@pytest.fixture
def a_completed_session(monkeypatch: pytest.MonkeyPatch):
    """A COMPLETED session, trained by whichever backend the arm names.

    Built from the real ``training`` module rather than from an empty double, so
    an attribute ``contribute`` grows later is never silently absent — the
    failure mode that killed the end-to-end arm in
    ``test_pool_bootstrap_merge_e2e.py``. Authorisation is a no-op here and has
    its own arms in ``test_run_listing_per_caller.py``.
    """

    def _trained_by(backend: str, model_type: str = "toy-small") -> None:
        import training as _real_training

        mod = types.ModuleType("training")
        mod.__dict__.update(_real_training.__dict__)
        mod.get_status = lambda sid: {
            "status": "COMPLETED",
            "model_type": model_type,
            "n_epochs_completed": 2,
            "n_train_inputs": 5,
        }
        mod.session_backend = lambda sid: backend
        mod.read_training_params = lambda sid: {"model_type": model_type}
        mod.require_caller_may_mutate = lambda *_a, **_k: None
        monkeypatch.setitem(sys.modules, "training", mod)

    return _trained_by


async def _contribute(cls_instance) -> None:
    await _contribute_of(cls_instance)(
        session_id=_SESSION,
        pool_artifact_id="ws/cpsam-community-pool",
        pool_token="t",
        context=None,
    )


def _bare(cls):
    return cls.__new__(cls)


@pytest.mark.asyncio
async def test_contribute_is_refused_BY_FEATURE_when_the_trainer_does_not_declare_it(
    monkeypatch, a_completed_session
):
    """The code and the feature are what a page switches on; the prose is what
    an operator reads. Both are asserted: a refusal that carries the right
    sentence and no code is unreadable to a client, and one that carries the
    code with the wrong feature name sends an operator to the wrong setting."""
    entry, cls = _entry_class()
    monkeypatch.setenv(trainers.ENV_TRAINERS, _config())
    a_completed_session("toy")
    with pytest.raises(trainers.TrainingRequestRefused) as exc:
        await _contribute(_bare(cls))
    assert exc.value.code == trainers.RefusalCode.FEATURE_UNSUPPORTED, exc.value.code
    assert exc.value.feature == trainers.FEATURE_POOL_CONTRIBUTION, exc.value.feature
    text = str(exc.value)
    assert "toy" in text, text
    # The sentence it REPLACES. Naming cellpose told a plugin's operator to
    # change their model type, which would route the run away from their trainer.
    assert "cpsam (cellpose) sessions only" not in text, text


@pytest.mark.asyncio
async def test_a_declaring_trainer_gets_PAST_the_feature_gate(
    monkeypatch, a_completed_session
):
    """The positive control that makes the arm above about the FEATURE rather
    than about the trainer being external: the same external trainer, declaring
    the feature, is refused by the model-type gate behind it instead — the pool
    side, not the trainer side. Removing the feature check makes this arm pass
    for the wrong reason, which is why it asserts the refusal it reaches.

    And it asserts that refusal is CODED. This is the only refusal a trainer
    that legitimately declares the feature can reach, so an uncoded one here
    would reproduce, one check later, the exact defect the feature check above
    removes: capabilities advertise `pool_contribution`, a page offers
    `contribute`, and the user gets prose no client can branch on. The code
    must also be a DIFFERENT one from the feature refusal, because the cause is
    different — nothing is wrong with the trainer."""
    entry, cls = _entry_class()
    monkeypatch.setenv(trainers.ENV_TRAINERS, _config(["pool_contribution"]))
    a_completed_session("toy")
    with pytest.raises(trainers.TrainingRequestRefused) as exc:
        await _contribute(_bare(cls))
    assert (
        exc.value.code == trainers.RefusalCode.POOL_MODEL_TYPE_UNSUPPORTED
    ), exc.value.code
    assert exc.value.code != trainers.RefusalCode.FEATURE_UNSUPPORTED
    # No feature tag: the trainer HAS the feature, so naming one would send an
    # operator to fix a capability that is not missing.
    assert exc.value.feature is None, exc.value.feature
    text = str(exc.value)
    assert "cpsam" in text and "toy-small" in text, text
    # Still a ValueError, so any caller that caught the old refusal still does.
    assert isinstance(exc.value, ValueError)


@pytest.mark.asyncio
async def test_CONTROL_a_BUILT_IN_cellpose_cpdino_session_reaches_the_same_refusal(
    monkeypatch, a_completed_session
):
    """The rule "only a plugged-in trainer reaches the model-type check" is
    FALSE, and this case exists because it was believed and written down.

    The built-in cellpose trainer owns `cpsam`, `cpdino` AND `cpdino-vitb`
    (trainers.py, its BUILTINS spec) and declares `pool_contribution`, so a
    completed cellpose cpdino session passes the feature check and lands on the
    model-type check exactly as an external trainer does. Every other case in
    this file uses an external trainer, so none of them exercised a built-in
    reaching that line — the coverage hole that let the wrong rule stand.

    It also pins the one user-visible change on a built-in path: a cellpose
    cpdino session used to get uncoded prose here and now gets a code. Still
    refused before any pool I/O, and still a `ValueError`.
    """
    entry, cls = _entry_class()
    monkeypatch.delenv(trainers.ENV_TRAINERS, raising=False)
    a_completed_session("cellpose", model_type="cpdino")
    with pytest.raises(trainers.TrainingRequestRefused) as exc:
        await _contribute(_bare(cls))
    assert (
        exc.value.code == trainers.RefusalCode.POOL_MODEL_TYPE_UNSUPPORTED
    ), exc.value.code
    assert exc.value.feature is None, exc.value.feature
    text = str(exc.value)
    assert "cpsam" in text and "cpdino" in text, text
    assert isinstance(exc.value, ValueError)
    # The premise, asserted rather than assumed: this trainer really is a
    # built-in that declares the feature. If cellpose ever stopped owning a
    # non-cpsam type, this case would pass vacuously instead of saying so.
    spec = trainers.builtin_spec("cellpose")
    assert spec is not None and spec.builtin
    assert spec.has(trainers.FEATURE_POOL_CONTRIBUTION)
    assert "cpdino" in spec.model_types and "cpsam" in spec.model_types


@pytest.mark.asyncio
async def test_the_pool_refusal_survives_the_WIRE_and_is_documented(
    monkeypatch, a_completed_session
):
    """What a caller actually receives. An exception does not survive Hypha RPC,
    so `.code` is gone and the only thing left is the string — and a code the
    published enumeration does not list parses as None through
    `trainers.refusal_code_of`, which is the function the README tells a caller
    to use. Both halves are asserted, plus the README naming it: a code nothing
    documents is a code no consumer knows to handle."""
    entry, cls = _entry_class()
    monkeypatch.setenv(trainers.ENV_TRAINERS, _config(["pool_contribution"]))
    a_completed_session("toy")
    with pytest.raises(trainers.TrainingRequestRefused) as exc:
        await _contribute(_bare(cls))
    as_a_caller_sees_it = str(exc.value)
    assert (
        trainers.refusal_code_of(as_a_caller_sees_it)
        == trainers.RefusalCode.POOL_MODEL_TYPE_UNSUPPORTED
    )
    assert trainers.refusal_feature_of(as_a_caller_sees_it) is None
    code = trainers.RefusalCode.POOL_MODEL_TYPE_UNSUPPORTED
    assert code in trainers.REFUSAL_CODES
    readme = (Path(__file__).parent / "README.md").read_text()
    assert f"`{code}`" in readme, f"{code} is not documented in README.md"


@pytest.mark.asyncio
async def test_a_session_trained_by_an_UNREGISTERED_trainer_is_refused_as_such(
    monkeypatch, a_completed_session
):
    """Not a feature refusal: nothing was asked, because there is no trainer to
    ask. An operator who removed a trainer from the environment reads a
    different sentence than one whose trainer never offered pooling."""
    entry, cls = _entry_class()
    monkeypatch.delenv(trainers.ENV_TRAINERS, raising=False)
    a_completed_session("a-trainer-this-worker-has-never-heard-of")
    with pytest.raises(trainers.TrainerNotDeployed) as exc:
        await _contribute(_bare(cls))
    assert exc.value.code == trainers.RefusalCode.TRAINER_NOT_DEPLOYED
    assert exc.value.feature is None
    assert "a-trainer-this-worker-has-never-heard-of" in str(exc.value)


@pytest.mark.asyncio
async def test_CONTROL_a_cellpose_session_still_reaches_the_pool_side(
    monkeypatch, a_completed_session
):
    """cellpose declares ``pool_contribution`` as a built-in, so the general
    lookup must treat it exactly as the built-in-only lookup did. Reaching the
    runtime check is as far as this arm goes; the deposit itself is covered end
    to end in ``test_contribute_provenance.py`` and ``test_contribute_dedupe.py``.
    """
    entry, cls = _entry_class()
    monkeypatch.delenv(trainers.ENV_TRAINERS, raising=False)
    a_completed_session("cellpose", model_type="cpsam")
    inst = _bare(cls)
    reached: List[str] = []

    async def _check(model_type):
        reached.append(model_type)
        raise _PastEveryGate()

    inst._check_runtime_available = _check
    with pytest.raises(_PastEveryGate):
        await _contribute(inst)
    assert reached == ["cpsam"], reached


class _PastEveryGate(Exception):
    """Raised from the first collaborator after the gates, so reaching it proves
    every gate let the call through."""
