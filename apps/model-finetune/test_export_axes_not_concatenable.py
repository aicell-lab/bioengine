"""Exporting a fine-tuned micro-SAM model must produce a package, not a validation error.

Every micro-SAM export failed, at every image size, on both of micro-SAM's paths:
the model description it builds is rejected by the RDF validator before any file
is written, so training finished and the download never appeared. Cellpose
exports were unaffected, which is why the feature looked healthy.

The cause is one field. ``concatenable`` is a flag on an input axis whose default
is ``"reproducible"``, and micro-SAM never sets it, so two separate validator
rules about concatenable axes bite:

* the automatic-instance-segmentation path declares the image's y/x minimum as
  the test image's own shape, and the rule demands the test tensor be *larger*
  than the minimum — equal by construction, unsatisfiable at any size;
* the interactive path declares five prompt tensors plus ``embeddings`` whose
  axes no output axis references, and the rule demands every concatenable input
  axis be referenced.

``export_worker`` now patches the axes micro-SAM builds to ``concatenable=False``
for the duration of the export, which is the remedy the validator itself names.

--- what each arm here is for ---

Arms 1-6 drive ``export_worker``'s shim against FAKE ``bioimageio.spec`` and
``micro_sam`` modules, so they run in the plain test environment, where neither
package is installed (both are runtime-only dependencies of the app). They pin
the mechanism: the default is injected, an explicit value is never overridden,
the patch is undone afterwards, and a spec or a shim that cannot carry the field
is refused with a stable code instead of exporting anyway.

Arm 7 is the one that pins the DEFECT rather than the mechanism, by building the
real description against the real ``bioimageio.spec``. It is skipped where that
package is absent — which includes CI — so it is not evidence unless you can see
it run. Measured by hand in an environment holding the app's pinned versions
(bioimageio.spec 0.5.15.0, bioimageio.core 0.12.0, micro-sam 1.8.11): unpatched
raises ``inputs[image].axes[y]: test_tensor axis size 64 must be larger than
minimum size 64 for concatenable='reproducible'`` — the production error text —
and the patched description constructs.
"""

from __future__ import annotations

import importlib
import sys
import types

import numpy as np
import pytest


# --------------------------------------------------------------------------
# fake bioimageio.spec / micro_sam, so the mechanism is testable anywhere
# --------------------------------------------------------------------------


class _FakeAxis:
    """Stands in for a pydantic axis model: records what it was built with."""

    model_fields = {"concatenable": "present"}

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.concatenable = kwargs.get("concatenable", "reproducible")


class _FakeSpaceInputAxis(_FakeAxis):
    pass


class _FakeIndexInputAxis(_FakeAxis):
    pass


class _FakeSpaceOutputAxis:
    """An OUTPUT axis: it has no ``concatenable`` field, and must be left alone."""

    model_fields: dict = {}

    def __init__(self, **kwargs):
        self.kwargs = kwargs


def _fake_spec_module(
    space=_FakeSpaceInputAxis, index=_FakeIndexInputAxis
) -> types.ModuleType:
    mod = types.ModuleType("bioimageio.spec.model.v0_5")
    mod.SpaceInputAxis = space
    mod.IndexInputAxis = index
    mod.SpaceOutputAxis = _FakeSpaceOutputAxis
    mod.AxisId = lambda v: v
    mod.ParameterizedSize = lambda **kw: ("parameterized", kw)
    mod.SENTINEL = object()  # something only forwarding can reach
    return mod


@pytest.fixture
def worker(monkeypatch):
    """``export_worker`` with fake spec and micro_sam modules importable."""
    spec_mod = _fake_spec_module()
    model_export = types.ModuleType("micro_sam.bioimageio.model_export")
    model_export.spec = spec_mod

    bioimageio = types.ModuleType("bioimageio")
    spec_pkg = types.ModuleType("bioimageio.spec")
    model_pkg = types.ModuleType("bioimageio.spec.model")
    micro_sam = types.ModuleType("micro_sam")
    msam_bio = types.ModuleType("micro_sam.bioimageio")
    msam_bio.model_export = model_export

    # One literal key per call, deliberately, rather than a loop over pairs: the
    # app's own rule against bare module doubles scans for ``sys.modules`` writes
    # and refuses a key it cannot resolve to a literal, because it cannot tell
    # whether such a key names one of this app's modules. A loop reads as
    # unverifiable and is flagged — correctly. Every name here is third-party and
    # exempt, and written this way the scan can see that.
    monkeypatch.setitem(sys.modules, "bioimageio", bioimageio)
    monkeypatch.setitem(sys.modules, "bioimageio.spec", spec_pkg)
    monkeypatch.setitem(sys.modules, "bioimageio.spec.model", model_pkg)
    monkeypatch.setitem(sys.modules, "bioimageio.spec.model.v0_5", spec_mod)
    monkeypatch.setitem(sys.modules, "micro_sam", micro_sam)
    monkeypatch.setitem(sys.modules, "micro_sam.bioimageio", msam_bio)

    ew = importlib.import_module("export_worker")
    return types.SimpleNamespace(ew=ew, spec=spec_mod, model_export=model_export)


# --------------------------------------------------------------------------
# arms 1-6: the mechanism
# --------------------------------------------------------------------------


def test_an_input_axis_built_by_micro_sam_comes_out_not_concatenable(worker):
    with worker.ew._input_axes_not_concatenable() as axes:
        patched = worker.model_export.spec
        y = patched.SpaceInputAxis(id=patched.AxisId("y"), size=("p", 64))
        obj = patched.IndexInputAxis(id=patched.AxisId("object"), size=("p", 1))

    assert y.concatenable is False, "the image axis is still concatenable"
    assert obj.concatenable is False, "the prompt index axis is still concatenable"
    assert axes.axes_defaulted == 2, (
        "the shim did not count both axes it defaulted, so the inertness "
        f"warning cannot be trusted either: {axes.axes_defaulted}"
    )


def test_a_concatenable_micro_sam_sets_itself_is_never_overridden(worker):
    with worker.ew._input_axes_not_concatenable() as axes:
        patched = worker.model_export.spec
        kept = patched.SpaceInputAxis(id="y", size=("p", 64), concatenable="applicable")

    assert kept.concatenable == "applicable", (
        "an explicit value from micro-sam was overwritten; the shim may only "
        "fill a gap"
    )
    assert axes.axes_defaulted == 0


def test_everything_other_than_an_input_axis_is_forwarded_untouched(worker):
    with worker.ew._input_axes_not_concatenable():
        patched = worker.model_export.spec
        out = patched.SpaceOutputAxis(id="y", size="ref")
        assert patched.SENTINEL is worker.spec.SENTINEL
    assert (
        "concatenable" not in out.kwargs
    ), "an output axis was given a concatenable flag it has no field for"


def test_the_spec_module_is_restored_even_when_the_export_raises(worker):
    before = worker.model_export.spec
    with pytest.raises(ValueError, match="boom"):
        with worker.ew._input_axes_not_concatenable():
            assert worker.model_export.spec is not before
            raise ValueError("boom")
    assert (
        worker.model_export.spec is before
    ), "the shim outlived the export, so an unrelated later caller would see it"


def test_a_spec_whose_axis_has_no_concatenable_field_is_refused(worker):
    class _NoField(_FakeAxis):
        model_fields: dict = {}

    worker.spec.IndexInputAxis = _NoField
    with pytest.raises(RuntimeError, match="export_axis_patch_unsupported"):
        with worker.ew._input_axes_not_concatenable():
            pass


def test_a_shim_that_stops_injecting_is_refused_before_the_export(worker):
    class _IgnoresTheKwarg(_FakeAxis):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.concatenable = "reproducible"  # swallows what it was told

    worker.spec.SpaceInputAxis = _IgnoresTheKwarg
    with pytest.raises(RuntimeError, match="export_axis_patch_unsupported"):
        with worker.ew._input_axes_not_concatenable():
            pass


def test_the_export_itself_runs_with_the_patch_active(worker, tmp_path, monkeypatch):
    """The arm that would catch the ``with`` block being dropped from ``main``.

    Everything around the export is faked, including ``export_sam_model`` itself
    — and the fake builds an input axis the way micro-sam does, from inside the
    call, so what is asserted is that an axis built DURING the export comes out
    non-concatenable. The six arms above would all stay green if ``main`` simply
    stopped using the context manager.
    """
    import training

    ew = worker.ew
    export_dir = tmp_path / "export"
    export_dir.mkdir()
    (export_dir / "request.json").write_text('{"name": "My Model"}')
    ckpt = tmp_path / "best.pt"
    ckpt.write_bytes(b"x")

    monkeypatch.setattr(
        training,
        "read_training_params",
        lambda s: {
            "model_type": "vit_b_lm",
            "train_images": ["img.tif"],
            "train_labels": ["lbl.tif"],
        },
    )
    monkeypatch.setattr(training, "checkpoint_path", lambda s: ckpt)
    monkeypatch.setattr(ew, "_load_array", lambda p: np.zeros((4, 4), dtype="uint8"))
    monkeypatch.setattr(
        ew, "_pick_label_with_two_instances", lambda paths: np.zeros((4, 4), "uint16")
    )

    seen = {}

    def fake_export_sam_model(output_path=None, **kwargs):
        model_export = sys.modules["micro_sam.bioimageio"].model_export
        axis = model_export.spec.SpaceInputAxis(id="y", size=("p", 64))
        seen["concatenable"] = axis.concatenable
        with __import__("zipfile").ZipFile(output_path, "w") as z:
            z.writestr(
                "rdf.yaml",
                "name: t\nweights:\n  pytorch_state_dict:\n    source: best.pt\n",
            )
            z.writestr("best.pt", "x")

    sys.modules["micro_sam.bioimageio"].export_sam_model = fake_export_sam_model

    core = types.ModuleType("bioimageio.core")
    core.test_model = lambda path: types.SimpleNamespace(
        status="passed", format=lambda: ""
    )
    monkeypatch.setitem(sys.modules, "bioimageio.core", core)

    ew.main("sess-1", str(export_dir))

    assert seen.get("concatenable") is False, (
        "an input axis built while the export was running was not forced to "
        f"concatenable=False: {seen!r} — is main still using the context manager?"
    )
    assert (export_dir / "export_result.json").exists()


# --------------------------------------------------------------------------
# arm 8: the defect itself, against the real validator
# --------------------------------------------------------------------------


def _real_ais_model_descr(spec, tmp_path, concatenable):
    """micro-sam's AIS description, in the shape that fails, built directly.

    Only the parts the two rules read are reproduced: the image input with an
    image-derived parameterized minimum, and the mask output whose y/x reference
    it. ``concatenable=None`` means "say nothing", which is what micro-sam does.
    """
    size = 64
    tmp_path.mkdir(parents=True, exist_ok=True)

    def _spread(shape):
        """Deterministic, and NOT constant: the validator refuses a test tensor
        whose values carry no spread, which would fail this arm for a reason
        that says nothing about concatenable axes."""
        n = int(np.prod(shape))
        return (np.arange(n, dtype="int64") % 251).astype("uint8").reshape(shape)

    np.save(tmp_path / "image.npy", _spread((1, 3, size, size)))
    np.save(tmp_path / "mask.npy", _spread((1, 2, 1, size, size)))
    weights = tmp_path / "weights.pt"
    weights.write_bytes(b"x")
    doc = tmp_path / "README.md"
    doc.write_text("# t\n")

    axis_kw = {} if concatenable is None else {"concatenable": concatenable}
    inputs = [
        spec.InputTensorDescr(
            id=spec.TensorId("image"),
            axes=[
                spec.BatchAxis(size=1),
                spec.ChannelAxis(channel_names=[spec.Identifier(c) for c in "RGB"]),
                spec.SpaceInputAxis(
                    id=spec.AxisId("y"),
                    size=spec.ParameterizedSize(min=size, step=1),
                    **axis_kw,
                ),
                spec.SpaceInputAxis(
                    id=spec.AxisId("x"),
                    size=spec.ParameterizedSize(min=size, step=1),
                    **axis_kw,
                ),
            ],
            test_tensor=spec.FileDescr(source=tmp_path / "image.npy"),
            data=spec.IntervalOrRatioDataDescr(type="uint8"),
        )
    ]
    outputs = [
        spec.OutputTensorDescr(
            id=spec.TensorId("masks"),
            axes=[
                spec.BatchAxis(size=1),
                spec.IndexOutputAxis(
                    id=spec.AxisId("object"), size=spec.DataDependentSize()
                ),
                spec.ChannelAxis(channel_names=[spec.Identifier("mask")]),
                spec.SpaceOutputAxis(
                    id=spec.AxisId("y"),
                    size=spec.SizeReference(
                        tensor_id=spec.TensorId("image"), axis_id=spec.AxisId("y")
                    ),
                ),
                spec.SpaceOutputAxis(
                    id=spec.AxisId("x"),
                    size=spec.SizeReference(
                        tensor_id=spec.TensorId("image"), axis_id=spec.AxisId("x")
                    ),
                ),
            ],
            data=spec.IntervalOrRatioDataDescr(type="uint8"),
            test_tensor=spec.FileDescr(source=tmp_path / "mask.npy"),
        )
    ]
    return spec.ModelDescr(
        name="t-ais",
        description="t",
        authors=[spec.Author(name="A B")],
        cite=[spec.CiteEntry(text="t", url="https://example.invalid")],
        license="CC-BY-4.0",
        documentation=spec.FileDescr(source=doc),
        inputs=inputs,
        outputs=outputs,
        weights=spec.WeightsDescr(
            torchscript=spec.TorchscriptWeightsDescr(
                source=weights, pytorch_version="2.1.0"
            )
        ),
    )


def test_the_real_validator_rejects_the_unpatched_description_and_accepts_the_patched(
    tmp_path,
):
    spec = pytest.importorskip(
        "bioimageio.spec.model.v0_5",
        reason="bioimageio.spec is a runtime-only dependency of this app",
    )

    with pytest.raises(Exception) as excinfo:
        _real_ais_model_descr(spec, tmp_path / "red", concatenable=None)
    assert "must be larger than minimum size" in str(excinfo.value), (
        "the unpatched description failed for some OTHER reason, so this arm is "
        f"not measuring the defect: {excinfo.value}"
    )

    green = _real_ais_model_descr(spec, tmp_path / "green", concatenable=False)
    assert green is not None
