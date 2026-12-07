"""The capability report has to say WHICH optional features each trainer supports.

A page that offers fine-tuning reads ``get_training_capabilities`` before a user
annotates anything. It already learns whether a model can be trained on this
hardware. It cannot learn whether that model's trainer honours an ignore mask --
and honouring one is per trainer, not global: the micro-SAM path masks its decoder
loss and its validation metric, while the Cellpose path reduces its losses over
every pixel and has nowhere for a mask to go.

Without this the page has two bad options. Guess, and tell a user sparse
annotation is fine when their chosen trainer will quietly learn unannotated tissue
as background. Or say nothing, and let them find out at the Train button -- after
the annotation work is done, which is the moment the warning is worthless.

``training.TRAINER_FEATURES`` already holds the answer, positively declared. What
is missing is the one step that puts it in the payload the page actually reads.

⚠ THE REPORT IS DERIVED, NOT ENUMERATED, and that is the design. Listing features
per model type in the entry would mean a new feature in the trainer table shows up
in training and stays invisible to the page until somebody remembers to add a line
here. Arm 2 exists to fail that version: it compares the whole reported set
against the table rather than against a literal, so a feature added to the table
is reported with no edit to the entry at all.

Plain pytest: no Ray, no GPU, no cluster. The GPU and store views are stubbed,
which is what lets one run cover an enabled backend and a disabled one.
"""

from __future__ import annotations

import asyncio

import entry
import training


def _entry_class():
    """``entry.EntryApp`` is a Ray Serve ``Deployment`` once ``@bioengine.app`` has
    run, so its methods are not reachable through it; ``func_or_class`` is the
    wrapped class."""
    return entry.EntryApp.func_or_class


def _caps(monkeypatch, *, enabled=("microsam", "cellpose")):
    """Run ``get_training_capabilities`` with both GPU views answering "declared".

    The role lookup and the probes are replaced; ``TRAINER_FEATURES`` is NOT, and
    neither is the loop that builds a model record. Those are what is under test.
    """
    cls = _entry_class()
    inst = object.__new__(cls)
    inst._enabled_backends = set(enabled)
    inst.declared_gpu_memory_mb = 40000  # declared path: answers without a GPU
    inst.declared_gpu_device = None

    async def _declared(self, model_type=None):
        return {"source": "declared", "total_mb": 40000, "free_mb": 40000}

    async def _store_ok(self, backend):
        return {"writable": True}

    monkeypatch.setattr(cls, "_gpu_view", _declared, raising=False)
    monkeypatch.setattr(cls, "_backend_store_view", _store_ok, raising=False)
    monkeypatch.setattr(cls, "_training_parameter_schema", lambda self: [])
    monkeypatch.setattr(cls, "_training_refusal", lambda self: None, raising=False)
    return asyncio.run(cls.get_training_capabilities.__get__(inst)())


# ---------------------------------------------------------------- arm 1


def test_every_model_record_declares_its_trainers_features(monkeypatch) -> None:
    """The payload the page reads has to carry the feature set per model."""
    caps = _caps(monkeypatch)

    # CONTROLS first: without these a missing-key assertion below could pass
    # because there were no records, or because every record was one backend.
    assert caps.get("models"), "CONTROL: no model records at all — the call did nothing"
    backends = {m["backend"] for m in caps["models"]}
    assert backends == {"microsam", "cellpose"}, (
        f"CONTROL: expected records for both backends, got {sorted(backends)} — "
        "a one-backend run cannot tell a per-trainer answer from a global one"
    )

    missing = [m["model_type"] for m in caps["models"] if "features" not in m]
    assert not missing, (
        "these model records carry no 'features' key, so a page cannot ask which "
        "trainers honour an ignore mask and must either guess or stay silent: "
        f"{missing}"
    )


def test_the_two_trainers_do_not_report_the_same_features(monkeypatch) -> None:
    """The whole point is that this is PER TRAINER.

    A report that returned the same set for both would satisfy arm 1 and still be
    useless, because the distinction it exists to carry would be gone.
    """
    caps = _caps(monkeypatch)
    by_backend = {}
    for m in caps["models"]:
        by_backend.setdefault(m["backend"], set()).add(tuple(sorted(m["features"])))

    for backend, sets in by_backend.items():
        assert len(sets) == 1, (
            f"backend {backend!r} reported different feature sets for different "
            f"model types: {sets}. The declaration is per trainer, so this is "
            "either a per-model table nobody asked for or a bug"
        )

    micro = next(iter(by_backend["microsam"]))
    cell = next(iter(by_backend["cellpose"]))
    assert training.FEATURE_IGNORE_MASK in micro, (
        f"the micro-SAM trainer honours an ignore mask but reports {micro}"
    )
    assert training.FEATURE_IGNORE_MASK not in cell, (
        f"the Cellpose trainer cannot honour an ignore mask but reports {cell} — "
        "declaring a capability a trainer does not have is worse than silence, "
        "because the page would then promise it"
    )


# ---------------------------------------------------------------- arm 2


def test_the_reported_set_is_the_trainer_table_not_a_literal(monkeypatch) -> None:
    """DERIVED, not enumerated. This is the arm that fails a hand-written list.

    Compared against ``TRAINER_FEATURES`` itself rather than against
    ``{"ignore_mask"}``, so the next feature added to the table is reported with no
    edit here and no edit in the entry. A literal list in the entry passes every
    other arm in this file and fails this one.
    """
    caps = _caps(monkeypatch)
    for m in caps["models"]:
        expected = sorted(training.TRAINER_FEATURES.get(m["backend"], frozenset()))
        assert sorted(m["features"]) == expected, (
            f"{m['model_type']} ({m['backend']}) reports {sorted(m['features'])} but "
            f"its trainer declares {expected}; the report is not derived from the "
            "trainer table, so a feature added there stays invisible to the page"
        )
    # CONTROL: the table is non-trivial, so the loop above is not comparing
    # empty to empty for every record.
    assert any(
        training.TRAINER_FEATURES.get(b) for b in ("microsam", "cellpose")
    ), "CONTROL: TRAINER_FEATURES declares nothing, so this arm asserted nothing"


# ---------------------------------------------------------------- arm 3


def test_a_feature_is_declared_even_when_the_backend_is_not_deployed(
    monkeypatch,
) -> None:
    """A feature is a property of the TRAINER, not of this worker's hardware.

    A page asking "can this trainer honour sparse annotation" is asking about the
    trainer. Dropping the answer when the backend happens not to be deployed here
    would make the page's warning depend on which worker it reached, which is the
    kind of inconsistency nobody can debug from the outside. ``trainable`` already
    carries the hardware answer and is the right place for it.
    """
    caps = _caps(monkeypatch, enabled=("microsam",))
    cell = [m for m in caps["models"] if m["backend"] == "cellpose"]
    assert cell, "CONTROL: no cellpose records, so nothing was asserted"
    # CONTROL: this really is the not-deployed case.
    assert all(m["trainable"] is False for m in cell), (
        "CONTROL: cellpose reads trainable != False with the backend disabled, so "
        "this is not the not-deployed state this arm is about"
    )
    for m in cell:
        assert "features" in m, (
            f"{m['model_type']} dropped its 'features' key because its backend is "
            "not deployed on this worker, so the same question gets different "
            "answers from different workers"
        )


# ---------------------------------------------------------------- arm 4


def test_an_undeclared_backend_reports_an_empty_set_not_a_missing_key(
    monkeypatch,
) -> None:
    """"Cannot say" must read as an empty list, never as absent and never as true.

    ``TRAINER_FEATURES``' own docstring says a backend that is not listed is
    "cannot say", never "supported". An absent key and a false value are
    indistinguishable through ``.get()``, which is how a consumer ends up treating
    "we do not know" as "yes".
    """
    monkeypatch.setitem(training.TRAINER_FEATURES, "microsam", frozenset())
    caps = _caps(monkeypatch)
    micro = [m for m in caps["models"] if m["backend"] == "microsam"]
    assert micro, "CONTROL: no microsam records, so nothing was asserted"
    for m in micro:
        assert m.get("features", "<ABSENT>") == [], (
            f"{m['model_type']} reports {m.get('features', '<ABSENT>')!r} for a "
            "trainer that declares nothing; it must be an empty list so a caller "
            "cannot read absence as support"
        )
