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
from pathlib import Path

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
        # ...and micro-sam's self-test calls the prediction pipeline by the name
        # bioimageio.core 0.12.0 renamed away, so the fake export does too: this
        # is what fails if main stops entering the SECOND context manager.
        pipeline = sys.modules["bioimageio.core"].PredictionPipeline()
        seen["predict"] = pipeline.predict_sample_without_blocking(
            "a-sample", skip_preprocessing=True
        )
        with __import__("zipfile").ZipFile(output_path, "w") as z:
            # bioimageio.yaml, NOT rdf.yaml: that is the name micro-sam
            # actually writes, measured on a completed CPU export. The worker
            # used to hardcode rdf.yaml in two places, which turned a
            # successful export into a FileNotFoundError.
            z.writestr(
                "bioimageio.yaml",
                "name: t\nweights:\n  pytorch_state_dict:\n    source: best.pt\n",
            )
            z.writestr("best.pt", "x")

    sys.modules["micro_sam.bioimageio"].export_sam_model = fake_export_sam_model

    core = types.ModuleType("bioimageio.core")
    core.test_model = lambda path: types.SimpleNamespace(
        status="passed", format=lambda: ""
    )
    core.PredictionPipeline = _FakePipelineNewNameOnly
    monkeypatch.setitem(sys.modules, "bioimageio.core", core)

    ew.main("sess-1", str(export_dir))

    assert seen.get("concatenable") is False, (
        "an input axis built while the export was running was not forced to "
        f"concatenable=False: {seen!r} — is main still using the context manager?"
    )
    assert seen.get("predict", {}).get("sample") == "a-sample", (
        "the prediction-pipeline method micro-sam calls did not resolve while "
        f"the export was running: {seen!r} — is main still entering "
        "_prediction_pipeline_answers_to_micro_sams_name?"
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


# --------------------------------------------------------------------------
# arms 9-14: the SECOND upstream break — the renamed prediction-pipeline method
#
# bioimageio.core 0.12.0 renamed PredictionPipeline.predict_sample_without_blocking
# to predict_without_blocking, and micro-sam calls the old name (1.8.11 and 2.0.2
# alike, on both of 2.0.2's export paths). Clearing the validator is not enough:
# without this second shim the export dies in micro-sam's own _check_model and
# still writes no package. Arms 9-13 run anywhere, against a fake core.
# --------------------------------------------------------------------------


class _FakePipelineNewNameOnly:
    """``bioimageio.core`` 0.12.0's shape: only the NEW method name."""

    def predict_without_blocking(
        self,
        sample,
        skip_input_padding=False,
        skip_preprocessing=False,
        skip_postprocessing=False,
        skip_output_cropping=False,
    ):
        return {
            "sample": sample,
            "skip_input_padding": skip_input_padding,
            "skip_preprocessing": skip_preprocessing,
            "skip_postprocessing": skip_postprocessing,
        }


class _FakePipelineOldNameToo:
    """``bioimageio.core`` 0.11.0's shape: the name micro-sam calls is present."""

    def predict_sample_without_blocking(self, sample, **kwargs):
        return {"sample": sample, "kwargs": kwargs}


@pytest.fixture
def core(worker, monkeypatch):
    """``worker``, plus a fake ``bioimageio.core`` whose pipeline class is swappable."""
    core_mod = types.ModuleType("bioimageio.core")
    core_mod.PredictionPipeline = _FakePipelineNewNameOnly
    monkeypatch.setitem(sys.modules, "bioimageio.core", core_mod)
    return types.SimpleNamespace(ew=worker.ew, mod=core_mod)


def test_the_name_micro_sam_calls_resolves_only_inside_the_shim(core):
    """The arm that pins the defect's remedy: the old name is absent, then present."""
    pipeline = core.mod.PredictionPipeline
    assert not hasattr(pipeline, "predict_sample_without_blocking"), (
        "the fake core already has the old name, so this arm would pass without "
        "the shim doing anything"
    )

    with core.ew._prediction_pipeline_answers_to_micro_sams_name() as predict:
        assert predict.bound is True
        out = pipeline().predict_sample_without_blocking(
            "a-sample", skip_preprocessing=True, skip_postprocessing=True
        )

    assert out["sample"] == "a-sample"
    assert out["skip_preprocessing"] is True
    assert out["skip_postprocessing"] is True
    assert out["skip_input_padding"] is False, (
        "a keyword micro-sam did not pass came out set — the wrapper is binding "
        "arguments by position"
    )
    assert not hasattr(
        pipeline, "predict_sample_without_blocking"
    ), "the shim did not remove the name it bound"


def test_only_the_sample_may_be_passed_positionally(core):
    """0.12.0 moved ``skip_input_padding`` from fourth parameter to second.

    A caller that passed a flag positionally would silently get a DIFFERENT flag,
    which is the one way a pure rename can still produce a wrong export. micro-sam
    passes only ``sample`` positionally at all five of its call sites; this makes
    that a refusal rather than a convention.
    """
    with core.ew._prediction_pipeline_answers_to_micro_sams_name():
        with pytest.raises(TypeError):
            core.mod.PredictionPipeline().predict_sample_without_blocking(
                "a-sample", True
            )


def test_a_core_that_still_has_the_old_name_is_left_alone(core):
    core.mod.PredictionPipeline = _FakePipelineOldNameToo
    original = _FakePipelineOldNameToo.predict_sample_without_blocking

    with core.ew._prediction_pipeline_answers_to_micro_sams_name() as predict:
        assert predict.bound is False, "an unnecessary patch was applied"
        assert (
            _FakePipelineOldNameToo.predict_sample_without_blocking is original
        ), "the method micro-sam calls was replaced when it did not need to be"

    assert _FakePipelineOldNameToo.predict_sample_without_blocking is original


def test_a_core_with_neither_method_name_is_refused_before_the_export(core):
    class _Neither:
        pass

    core.mod.PredictionPipeline = _Neither
    with pytest.raises(RuntimeError, match="export_predict_rename_unsupported"):
        with core.ew._prediction_pipeline_answers_to_micro_sams_name():
            pass


def test_a_rename_that_also_dropped_a_keyword_is_refused(core):
    """A rename is only safe if the arguments survived it. This asserts the guard
    reads the signature rather than trusting the name."""

    class _DroppedAKeyword:
        def predict_without_blocking(self, sample, skip_preprocessing=False):
            return sample

    core.mod.PredictionPipeline = _DroppedAKeyword
    with pytest.raises(RuntimeError, match="export_predict_rename_unsupported"):
        with core.ew._prediction_pipeline_answers_to_micro_sams_name():
            pass
    assert not hasattr(_DroppedAKeyword, "predict_sample_without_blocking")


def test_the_name_is_restored_even_when_the_export_raises(core):
    with pytest.raises(ValueError):
        with core.ew._prediction_pipeline_answers_to_micro_sams_name():
            assert hasattr(
                core.mod.PredictionPipeline, "predict_sample_without_blocking"
            )
            raise ValueError("the export blew up")
    assert not hasattr(core.mod.PredictionPipeline, "predict_sample_without_blocking")


# --------------------------------------------------------------------------
# arms 15-16: micro-sam's OWN description builder, driven through the real shim
#
# Arm 8 above builds the failing description by hand, which pins the SPEC's rule
# and would stay green if the shim were deleted. These two call
# ``micro_sam.bioimageio.model_export._build_model_description`` — the function
# that actually builds what production validates — once with the shim and once
# without, on each of micro-sam's two paths. They need no checkpoint, no GPU and
# no model weights: the builder reads test tensors off disk and constructs, and
# construction is where the validation happens.
#
# Skipped where micro-sam and bioimageio.spec are absent, which includes CI, so
# they are not evidence unless you can see them run. Measured by hand in an
# environment holding the app's runtime pins (bioimageio.spec 0.5.15.0,
# bioimageio.core 0.12.0, micro-sam 1.8.11): both paths raise their production
# error unpatched and both construct patched.
# --------------------------------------------------------------------------


def _spread_bytes(shape, dtype):
    """Deterministic and NOT constant — see ``_real_ais_model_descr``."""
    n = int(np.prod(shape))
    return (np.arange(n, dtype="int64") % 251).astype(dtype).reshape(shape)


def _micro_sam_builder_kwargs(spec, tmp_path, size=64, nobj=2, npoint=2):
    """Exactly the arguments micro-sam's own export passes its description builder.

    Shapes come from the axes micro-sam declares: the image is batch/RGB/y/x, the
    prompts carry ``object`` and ``point`` index axes, mask prompts are fixed at
    256x256, and embeddings are 256 channels at 64x64.
    """
    tmp_path.mkdir(parents=True, exist_ok=True)
    paths = {}
    for key, shape, dtype in (
        ("image", (1, 3, size, size), "uint8"),
        ("box_prompts", (1, nobj, 4), "int64"),
        ("point_prompts", (1, nobj, npoint, 2), "int64"),
        ("point_labels", (1, nobj, npoint), "int64"),
        ("mask_prompts", (1, nobj, 1, 256, 256), "float32"),
        ("mask", (1, nobj, 1, size, size), "uint8"),
        ("score", (1, nobj, 1), "float32"),
        ("embeddings", (1, 256, 64, 64), "float32"),
    ):
        p = tmp_path / f"{key}.npy"
        np.save(p, _spread_bytes(shape, dtype))
        paths[key] = p

    weights = tmp_path / "weights.pt"
    weights.write_bytes(b"x")
    doc = tmp_path / "README.md"
    doc.write_text("# t\n")

    return dict(
        # At least five characters: the spec refuses a shorter name, which would
        # fail these arms for a reason that says nothing about concatenable axes.
        name="micro-sam export arm",
        input_paths={
            k: paths[k]
            for k in (
                "image",
                "box_prompts",
                "point_prompts",
                "point_labels",
                "mask_prompts",
            )
        },
        result_paths={k: paths[k] for k in ("mask", "score", "embeddings")},
        weight_descriptions=spec.WeightsDescr(
            torchscript=spec.TorchscriptWeightsDescr(
                source=weights, pytorch_version="2.1.0"
            )
        ),
        doc_path=doc,
        covers=[],
        extra_kwargs={},
    )


def _build_through_micro_sam(tmp_path, *, with_decoder, patched):
    """micro-sam's own builder, inside the real shim or outside it."""
    spec = pytest.importorskip(
        "bioimageio.spec.model.v0_5",
        reason="bioimageio.spec is a runtime-only dependency of this app",
    )
    model_export = pytest.importorskip(
        "micro_sam.bioimageio.model_export",
        reason="micro-sam is a runtime-only dependency of this app",
    )
    ew = importlib.import_module("export_worker")

    kwargs = _micro_sam_builder_kwargs(spec, tmp_path)
    kwargs["with_decoder"] = with_decoder
    if not patched:
        return model_export._build_model_description(**kwargs)
    with ew._input_axes_not_concatenable() as axes:
        descr = model_export._build_model_description(**kwargs)
    assert axes.axes_defaulted, (
        "micro-sam built no input axis through the shim, so this arm proves "
        "nothing about the fix — has micro-sam stopped resolving axes through "
        "model_export.spec?"
    )
    return descr


def test_micro_sams_automatic_path_is_rejected_unpatched_and_accepted_patched(
    tmp_path,
):
    with pytest.raises(Exception) as excinfo:
        _build_through_micro_sam(tmp_path / "red", with_decoder=True, patched=False)
    assert "must be larger than minimum size" in str(excinfo.value), (
        "micro-sam's automatic path failed for some OTHER reason, so this arm is "
        f"not measuring the defect: {excinfo.value}"
    )

    assert (
        _build_through_micro_sam(tmp_path / "green", with_decoder=True, patched=True)
        is not None
    )


def test_micro_sams_interactive_path_is_rejected_unpatched_and_accepted_patched(
    tmp_path,
):
    with pytest.raises(Exception) as excinfo:
        _build_through_micro_sam(tmp_path / "red", with_decoder=False, patched=False)
    assert "Concatenable input axes must be referenced" in str(excinfo.value), (
        "micro-sam's interactive path failed for some OTHER reason, so this arm "
        f"is not measuring the defect: {excinfo.value}"
    )

    assert (
        _build_through_micro_sam(tmp_path / "green", with_decoder=False, patched=True)
        is not None
    )


# --------------------------------------------------------------------------
# arms 17-20: the packaged description's FILENAME
#
# micro-sam writes bioimageio.yaml. Two of this worker's three readers used to
# hardcode rdf.yaml, so a completed export — package built, 123 MB of weights
# and test tensors on disk — was reported as FileNotFoundError on rdf.yaml.
# Measured on a CPU export of the automatic path, whose package held
# bioimageio.yaml and no rdf.yaml at all.
# --------------------------------------------------------------------------


def _package_with(tmp_path, name):
    pkg = tmp_path / "package"
    pkg.mkdir(parents=True)
    (pkg / name).write_text(
        "name: t\nweights:\n  pytorch_state_dict:\n    source: best.pt\n"
    )
    return pkg


@pytest.mark.parametrize("name", ["bioimageio.yaml", "rdf.yaml"])
def test_provenance_is_baked_under_either_description_name(worker, tmp_path, name):
    pkg = _package_with(tmp_path, name)
    worker.ew._bake_provenance(pkg, {"run": "r1"})
    import yaml

    baked = yaml.safe_load((pkg / name).read_text())
    assert baked["config"]["microsam_provenance"] == {"run": "r1"}


@pytest.mark.parametrize("name", ["bioimageio.yaml", "rdf.yaml"])
def test_the_gate_reads_the_description_under_either_name(
    worker, tmp_path, name, monkeypatch
):
    pkg = _package_with(tmp_path, name)
    seen = {}

    core = types.ModuleType("bioimageio.core")

    def _test_model(path):
        seen["path"] = Path(path)
        return types.SimpleNamespace(status="passed", format=lambda: "")

    core.test_model = _test_model
    monkeypatch.setitem(sys.modules, "bioimageio.core", core)

    worker.ew._test_model_gate(pkg)
    assert seen["path"] == pkg / name, (
        f"the gate was handed {seen.get('path')!r} rather than the description "
        "the package actually contains"
    )


def test_a_package_with_no_description_is_refused_and_says_what_is_there(
    worker, tmp_path
):
    pkg = tmp_path / "package"
    pkg.mkdir()
    (pkg / "weights.pt").write_bytes(b"x")
    with pytest.raises(FileNotFoundError, match="export_package_has_no_description"):
        worker.ew._rdf_path(pkg)
    try:
        worker.ew._rdf_path(pkg)
    except FileNotFoundError as exc:
        assert "weights.pt" in str(exc), (
            "the refusal does not name what the package holds, which is the "
            "whole reason it is easier to diagnose than a bare FileNotFoundError"
        )


def test_the_resume_filename_is_read_under_either_name_and_absent_is_not_fatal(
    worker, tmp_path
):
    for name in ("bioimageio.yaml", "rdf.yaml"):
        pkg = _package_with(tmp_path / name, name)
        assert worker.ew._resume_checkpoint_file(pkg) == "best.pt"

    empty = tmp_path / "empty" / "package"
    empty.mkdir(parents=True)
    assert worker.ew._resume_checkpoint_file(empty) is None
