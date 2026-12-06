"""The training switch: training refused, serving untouched.

A serve-only site sets ``MODEL_FINETUNE_TRAINING=disabled`` on the worker, or
deploys the app with ``training_enabled=False``. Either one is enough. The
GPU runtimes stay composed and keep serving; only training is refused.

Each refusal test here has a CONTROL beside it, with the switch on, that has to
get PAST the gate. Without the control, a refusal test is passed by code that
cannot train for any reason at all, and that is the blunt fix this switch
must not become.
"""

from __future__ import annotations

import pytest

import training_switch
from training_switch import TrainingDisabled


# ── parsing the environment variable ────────────────────────────────────────


@pytest.mark.parametrize("raw", [None, "", "   "])
def test_UNSET_means_training_is_allowed(raw):
    """Unset must keep today's behaviour, so no existing worker changes."""
    assert training_switch.parse_env(raw) is True


@pytest.mark.parametrize(
    "raw", ["enabled", "ENABLED", " true ", "1", "yes", "on", "enable"]
)
def test_the_ON_spellings(raw):
    assert training_switch.parse_env(raw) is True


@pytest.mark.parametrize(
    "raw", ["disabled", "Disabled", " false", "0", "no", "off", "disable"]
)
def test_the_OFF_spellings(raw):
    assert training_switch.parse_env(raw) is False


@pytest.mark.parametrize(
    "raw", ["disabeld", "serve-only", "2", "${MODEL_FINETUNE_TRAINING}"]
)
def test_an_UNRECOGNISED_value_is_an_error_not_a_guess(raw):
    """A guess of "enabled" would let a serve-only site train on a typo. The
    last case is what an operator's startup config contains when it says
    ``${MODEL_FINETUNE_TRAINING}`` and the worker never set the variable."""
    with pytest.raises(ValueError) as exc:
        training_switch.parse_env(raw)
    assert training_switch.ENV_VAR in str(exc.value)


# ── combining the two halves: off wins ──────────────────────────────────────


def test_neither_half_set_ALLOWS_training():
    assert training_switch.refusal_reason(True, None) is None
    assert training_switch.refusal_reason(True, True) is None


def test_the_ENVIRONMENT_half_refuses_and_names_the_variable(monkeypatch):
    monkeypatch.setenv(training_switch.ENV_VAR, "disabled")
    msg = training_switch.refusal_reason(False, None)
    assert msg is not None
    assert "MODEL_FINETUNE_TRAINING='disabled'" in msg, msg
    assert "disabled on this worker" in msg, msg


def test_the_APPLICATION_half_refuses_and_names_the_argument():
    msg = training_switch.refusal_reason(True, False)
    assert msg is not None
    assert "training_enabled=False" in msg, msg
    # The environment did not refuse here, so the message must not say it did.
    assert "worker environment sets" not in msg, msg


def test_the_application_half_CANNOT_re_enable_a_serve_only_worker():
    """An operator who marked the worker serve-only expects it to stay that way."""
    assert training_switch.refusal_reason(False, True) is not None


def test_check_raises_a_PermissionError_subclass():
    with pytest.raises(TrainingDisabled) as exc:
        training_switch.check(True, False)
    assert isinstance(exc.value, PermissionError)


# ── the entry: start_training, the one surface callers can reach ────────────


def _entry_class():
    import entry

    obj = entry.EntryApp
    cls = getattr(obj, "func_or_class", None) or obj
    assert isinstance(cls, type), "EntryApp is not reachable as a class"
    return entry, cls


def _bare_entry(cls, training_enabled=None):
    inst = cls.__new__(cls)
    if training_enabled is not None:
        inst._training_enabled_arg = training_enabled
    return inst


async def _start(cls, inst):
    # Two starting checkpoints at once: the first check AFTER the gate refuses
    # that with a ValueError, so reaching it proves the gate let the call by.
    return await cls.start_training(
        inst,
        train_images=["a.npy"],
        train_labels=["a_label.npy"],
        init_checkpoint="https://example.org/w.pt",
        resume_session_id="2026-11-25-120001-00000001",
        context=None,
    )


@pytest.mark.asyncio
async def test_start_training_is_REFUSED_by_the_application_half():
    entry, cls = _entry_class()
    with pytest.raises(TrainingDisabled) as exc:
        await _start(cls, _bare_entry(cls, training_enabled=False))
    assert "training_enabled=False" in str(exc.value)


@pytest.mark.asyncio
async def test_start_training_is_REFUSED_by_the_environment_half(monkeypatch):
    entry, cls = _entry_class()
    monkeypatch.setattr(entry, "_TRAINING_ENV_ALLOWS", False)
    monkeypatch.setenv(training_switch.ENV_VAR, "disabled")
    with pytest.raises(TrainingDisabled) as exc:
        await _start(cls, _bare_entry(cls))
    assert training_switch.ENV_VAR in str(exc.value)


@pytest.mark.asyncio
async def test_CONTROL_with_the_switch_on_start_training_gets_PAST_the_gate(
    monkeypatch,
):
    entry, cls = _entry_class()
    monkeypatch.setattr(entry, "_TRAINING_ENV_ALLOWS", True)
    for arg in (None, True):
        with pytest.raises(ValueError) as exc:
            await _start(cls, _bare_entry(cls, training_enabled=arg))
        assert not isinstance(exc.value, TrainingDisabled)
        assert "at most one of" in str(exc.value), exc.value


def test_a_NON_BOOLEAN_deploy_argument_is_refused():
    """``"false"`` is truthy; accepting it would ALLOW training on a site that
    asked for the opposite. Raised before anything else in __init__."""
    entry, cls = _entry_class()
    with pytest.raises(TypeError) as exc:
        cls.__init__(cls.__new__(cls), training_enabled="false")
    assert "training_enabled" in str(exc.value)


# ── the status surface the page reads ───────────────────────────────────────


class _PingRuntime:
    async def ping(self):
        return {"status": "ok", "store": {"writable": True, "detail": "ok"}}

    async def store_status(self, max_age_s=None):
        return {"writable": True, "detail": "ok"}


def _caps_entry(cls, training_enabled):
    inst = _bare_entry(cls, training_enabled)
    rt = _PingRuntime()
    inst._enabled_backends = {"cellpose"}
    inst._runtime_for = lambda model_type=None: rt
    inst.declared_gpu_memory_mb = 40000
    inst.declared_gpu_device = "declared-for-test"
    inst._store_view_unreachable_at = {}
    return inst


@pytest.mark.asyncio
async def test_capabilities_report_EVERY_model_untrainable_with_the_reason():
    entry, cls = _entry_class()
    caps = await _caps_entry(cls, False).get_training_capabilities()
    assert caps["training_enabled"] is False
    assert "training_enabled=False" in caps["training_disabled_reason"]
    assert caps["models"]
    for m in caps["models"]:
        assert m["trainable"] is False, m
        assert m["reason"] == caps["training_disabled_reason"], m


@pytest.mark.asyncio
async def test_CONTROL_capabilities_with_the_switch_on_are_unchanged(monkeypatch):
    entry, cls = _entry_class()
    monkeypatch.setattr(entry, "_TRAINING_ENV_ALLOWS", True)
    caps = await _caps_entry(cls, None).get_training_capabilities()
    assert caps["training_enabled"] is True
    assert caps["training_disabled_reason"] is None
    cellpose = [m for m in caps["models"] if m["backend"] == "cellpose"]
    assert cellpose and all(m["trainable"] is True for m in cellpose), cellpose


# ── the runtimes refuse too, so a direct handle cannot bypass the entry ─────


class _ReachedTheStoreProbe(Exception):
    pass


def _runtime_classes():
    import runtime
    import runtime_cellpose

    out = []
    for mod, name in ((runtime, "RuntimeApp"), (runtime_cellpose, "CellposeRuntime")):
        obj = getattr(mod, name)
        cls = getattr(obj, "func_or_class", None) or obj
        assert isinstance(cls, type), f"{name} is not reachable as a class"
        out.append((name, cls))
    return out


def _bare_runtime(cls):
    inst = cls.__new__(cls)

    async def _probe(max_age_s=None):
        # The first thing train() did before the switch existed. Reaching it
        # means the gate let the call through.
        raise _ReachedTheStoreProbe()

    inst.store_status = _probe
    return inst


@pytest.mark.asyncio
@pytest.mark.parametrize("which", ["RuntimeApp", "CellposeRuntime"])
async def test_a_RUNTIME_refuses_train_when_the_environment_disables_it(
    monkeypatch, which
):
    monkeypatch.setenv(training_switch.ENV_VAR, "disabled")
    cls = dict(_runtime_classes())[which]
    with pytest.raises(TrainingDisabled) as exc:
        await cls.train(
            _bare_runtime(cls), session_id="s", model_type="cpsam", params={}
        )
    assert training_switch.ENV_VAR in str(exc.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("which", ["RuntimeApp", "CellposeRuntime"])
async def test_CONTROL_a_runtime_with_training_allowed_gets_PAST_the_gate(
    monkeypatch, which
):
    monkeypatch.delenv(training_switch.ENV_VAR, raising=False)
    cls = dict(_runtime_classes())[which]
    with pytest.raises(_ReachedTheStoreProbe):
        await cls.train(
            _bare_runtime(cls), session_id="s", model_type="cpsam", params={}
        )
