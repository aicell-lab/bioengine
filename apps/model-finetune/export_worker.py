"""BioImage.IO export subprocess (upstream micro-sam ``export_sam_model``).

Launched by ``RuntimeApp.export_bioimageio`` as
``python export_worker.py <session_id> <export_dir>`` with ``CUDA_VISIBLE_DEVICES=""``
so it runs on CPU (no GPU contention with serving/training). Reads
``<export_dir>/request.json`` ({name, description, authors, license, provenance})
and builds a **standard combined SAM+decoder** BioImage.IO package — the
interactive prompt head *and* the AIS decoder in one ``{"model_state",
"decoder_state"}`` checkpoint, run without prompts for automatic instance
segmentation — from the session's ``best.pt`` via
``micro_sam.bioimageio.export_sam_model``. micro-sam 1.8.11 (PR #1348) emits the
image-only AIS RDF natively — image-derived y/x minima, the embeddings
``reproducibility_tolerance``, and an eval/CPU-deterministic self-test — so we
just unzip, optionally bake provenance into the packaged description's
``config`` (``bioimageio.yaml``, or ``rdf.yaml`` in an older package), gate the
result on ``bioimageio.core.test_model``, and re-zip; no package rewrite.

``license`` in the request is not honoured — ``export_sam_model`` hard-codes
CC-BY-4.0 on the RDF.

TWO things are NOT left to micro-sam, and without either of them no micro-sam
export produces a package at all, on either of micro-sam's two paths:

* the ``concatenable`` flag on the input axes it declares — see
  ``_input_axes_not_concatenable``, which keeps its description out of two
  validator rules that reject it before any file is written;
* the name of the prediction-pipeline method it calls — see
  ``_prediction_pipeline_answers_to_micro_sams_name``, which lets its own
  self-test run at all.

Both are local workarounds for upstream breaks, and both arrived from ONE
unpinned dependency upgrade: ``bioimageio.core`` 0.12.0 (2026-12-03) carries the
method rename and requires ``bioimageio.spec==0.5.15.0``, which is where the two
concatenable rules are new. ``core`` 0.11.0 requires ``spec==0.5.12.0``, where
neither rule exists, so pinning ``bioimageio.core<0.12`` would remove both
symptoms by reverting the validator for every other export in this app as well —
which is why it is not what either shim does.
"""

import contextlib
import json
import shutil
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import yaml

import training


def _load_array(path: str) -> np.ndarray:
    import imageio.v3 as iio

    ext = Path(str(path).split("?")[0]).suffix.lower()
    arr = np.load(path) if ext == ".npy" else iio.imread(path)
    return np.asarray(arr)


def _pick_label_with_two_instances(label_paths):
    """export_sam_model derives its decoder test data from label ids 1 and 2, so
    the label image must carry at least two instances; return the first that does."""
    for lp in label_paths:
        lbl = _load_array(lp)
        ids = np.unique(lbl)
        if ids[ids > 0].size >= 2:
            return lbl
    raise ValueError(
        "Export needs a training label with at least two instances to derive "
        "test data, but none of the session's labels qualify."
    )


def _authors(raw):
    from bioimageio.spec.model import v0_5 as m

    fields = ("name", "affiliation", "email", "github_user", "orcid")
    out = []
    for a in raw or []:
        kwargs = {k: a[k] for k in fields if a.get(k)}
        if kwargs.get("name"):
            out.append(m.Author(**kwargs))
    return out


# The packaged description's filename. ``bioimageio.yaml`` is what micro-sam
# actually writes — measured on a completed CPU export of the automatic path,
# whose package held ``bioimageio.yaml`` and no ``rdf.yaml`` — and ``rdf.yaml``
# is the older name still used by some packages. Both are accepted everywhere
# this worker reads the description, because assuming one of them is how an
# export that SUCCEEDED got reported as a failure.
_RDF_NAMES = ("bioimageio.yaml", "rdf.yaml")


def _rdf_path(pkg_dir: Path) -> Path:
    """The packaged description, under whichever of its two names is there."""
    for name in _RDF_NAMES:
        candidate = pkg_dir / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"export_package_has_no_description: none of {list(_RDF_NAMES)} is in "
        f"{pkg_dir}, which holds {sorted(p.name for p in pkg_dir.iterdir())}. "
        "micro-sam built a package this worker cannot read."
    )


def _bake_provenance(pkg_dir: Path, provenance) -> None:
    """Add ``config.microsam_provenance`` to the packaged RDF and re-zip so the
    download zip and the streamed package files stay identical."""
    rdf_path = _rdf_path(pkg_dir)
    rdf = yaml.safe_load(rdf_path.read_text())
    rdf.setdefault("config", {})["microsam_provenance"] = provenance
    rdf_path.write_text(yaml.safe_dump(rdf, sort_keys=False))


def _rezip(pkg_dir: Path, zip_path: Path) -> None:
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(pkg_dir.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(pkg_dir).as_posix())


def _slug(name: str) -> str:
    keep = "".join(c if c.isalnum() or c in "-_" else "-" for c in name.strip().lower())
    return "-".join(p for p in keep.split("-") if p) or "micro-sam"


# The input axes micro-sam declares are patched to ``concatenable=False`` before
# its description is built. Both of these are the ones the two failing checks
# read; nothing else is touched.
_PATCHED_INPUT_AXES = ("SpaceInputAxis", "IndexInputAxis")

_PATCH_INERT_NOTE = (
    "export_axis_patch_inert: micro-sam built no input axis through this "
    "worker's shim, so the concatenable default was not applied. This is NOT "
    "failed here on purpose: an unpatched description either validates (nothing "
    "was needed) or raises the upstream error (visible, and the same failure as "
    "before this workaround existed), so inertness cannot produce a package that "
    "is quietly wrong. It does mean the workaround is no longer load-bearing and "
    "should be re-checked against the installed micro-sam."
)


# The prediction-pipeline method micro-sam calls, and the name bioimageio.core
# 0.12.0 renamed it to. See ``_prediction_pipeline_answers_to_micro_sams_name``.
_MICRO_SAM_PREDICT = "predict_sample_without_blocking"
_CORE_PREDICT = "predict_without_blocking"

# Every keyword micro-sam passes that method, at any of its call sites. Asserted
# against the installed core before the old name is bound to the new method, so a
# rename that also changed the arguments is refused instead of exported wrongly.
_MICRO_SAM_PREDICT_KWARGS = (
    "sample",
    "skip_preprocessing",
    "skip_postprocessing",
    "skip_input_padding",
)

_PREDICT_RENAME_INERT_NOTE = (
    "export_predict_rename_inert: the installed bioimageio.core still has "
    f"PredictionPipeline.{_MICRO_SAM_PREDICT}, so nothing was bound. Not failed "
    "here on purpose, for the same reason as the axis shim: an export either "
    "runs (nothing was needed) or raises the upstream AttributeError (visible, "
    "and the same failure as before this workaround existed), so inertness "
    "cannot produce a package that is quietly wrong. It does mean this "
    "workaround is no longer load-bearing and should be re-checked against the "
    "installed bioimageio.core and micro-sam."
)


class _PredictPatch:
    """Whether the rename shim actually bound anything, for the inertness note."""

    def __init__(self):
        self.bound = False


class _NonConcatenableInputAxes:
    """A stand-in for the ``spec`` module micro-sam builds its axes with.

    Everything is forwarded to the real ``bioimageio.spec.model.v0_5`` except the
    two input-axis constructors, which get ``concatenable=False`` when the caller
    did not say. An explicit value from the caller always wins, so this can only
    fill a gap and never overrides a decision micro-sam actually made.
    """

    def __init__(self, real):
        self._real = real
        self.axes_defaulted = 0

    def __getattr__(self, name):  # everything we do not override
        return getattr(self._real, name)

    def _axis(self, name, args, kwargs):
        if "concatenable" not in kwargs:
            kwargs = dict(kwargs, concatenable=False)
            self.axes_defaulted += 1
        return getattr(self._real, name)(*args, **kwargs)

    def SpaceInputAxis(self, *args, **kwargs):  # noqa: N802 - mirrors spec's name
        return self._axis("SpaceInputAxis", args, kwargs)

    def IndexInputAxis(self, *args, **kwargs):  # noqa: N802 - mirrors spec's name
        return self._axis("IndexInputAxis", args, kwargs)


@contextlib.contextmanager
def _input_axes_not_concatenable():
    """Make micro-sam declare its input axes as NOT concatenable, while exporting.

    WITHOUT THIS NO MICRO-SAM EXPORT VALIDATES, on either of micro-sam's two
    paths, at any image size. ``concatenable`` is a field on an input axis whose
    default is ``"reproducible"``, and micro-sam never sets it, so every
    parameterized axis it declares is concatenable by default. Two separate rules
    about concatenable axes then reject the description inside
    ``spec.ModelDescr(...)``, before any package file exists:

    * The automatic-instance-segmentation path raises ``inputs[image].axes[y]:
      test_tensor axis size N must be larger than minimum size N for
      concatenable='reproducible'``. micro-sam sets the minimum to the test
      image's own shape on purpose, to stop the spec's size probes cropping
      instances — and that same image is the test tensor, so the two are equal by
      construction and no image size can satisfy it.
    * The interactive path raises ``Concatenable input axes must be referenced by
      an output axis size: [...]`` naming the prompt and embedding axes, which
      exist only on that path and which no output axis references.

    Both checks read ``axis.concatenable`` and nothing else, so turning it off is
    the whole fix, and the validator names that remedy itself ("Either set
    ``concatenable: false`` for these input axes"). It is also the honest
    statement about this model: SAM embeds a whole image, and a list of clicks is
    not something to tile over.

    This is a LOCAL WORKAROUND for an upstream defect, applied here because
    nothing we can pass to ``export_sam_model`` reaches the axes — they are built
    inside ``_build_model_description``, whose signature has no axis, minimum,
    halo or separate-test-image parameter.

    The patch is on ``model_export``'s module-level ``spec`` name rather than on
    the ``bioimageio.spec`` module itself, so no other importer of the spec can
    see it, and it is restored on the way out even if the export raises.
    """
    import bioimageio.spec.model.v0_5 as spec
    from micro_sam.bioimageio import model_export

    for name in _PATCHED_INPUT_AXES:
        cls = getattr(spec, name, None)
        fields = getattr(cls, "model_fields", None) or {}
        if "concatenable" not in fields:
            raise RuntimeError(
                f"export_axis_patch_unsupported: bioimageio.spec's {name} has no "
                "'concatenable' field, so this worker cannot keep micro-sam's "
                "description out of the validator's concatenable rules. Refusing "
                "before the export rather than failing later with an upstream "
                "error that says nothing about this."
            )

    shim = _NonConcatenableInputAxes(spec)
    # Prove the mechanism works on this spec version before relying on it: a
    # shim that silently stopped injecting would otherwise look identical to a
    # micro-sam that no longer needs it.
    probe = shim.SpaceInputAxis(
        id=spec.AxisId("y"), size=spec.ParameterizedSize(min=2, step=1)
    )
    if probe.concatenable is not False:
        raise RuntimeError(
            "export_axis_patch_unsupported: constructing an input axis through "
            f"this worker's shim left concatenable={probe.concatenable!r}, so the "
            "default is not reaching the axis."
        )
    shim.axes_defaulted = 0

    original = model_export.spec
    model_export.spec = shim
    try:
        yield shim
    finally:
        model_export.spec = original


@contextlib.contextmanager
def _prediction_pipeline_answers_to_micro_sams_name():
    """Let micro-sam call the prediction-pipeline method it was written against.

    SECOND upstream break, same symptom as the first: without this the export
    dies after the validator and still produces no package. ``bioimageio.core``
    0.12.0 renamed ``PredictionPipeline.predict_sample_without_blocking`` to
    ``predict_without_blocking``, and micro-sam calls the old name — five sites
    in ``bioimageio/model_export.py`` in 1.8.11, and also in BOTH export paths
    of 2.0.2, so no micro-SAM release currently published is compatible. micro-sam
    requires only ``bioimageio.core>=0.11`` with no upper bound, so a fresh
    resolve of this app's runtime takes 0.12.0 and every export raises
    ``AttributeError: 'PredictionPipeline' object has no attribute
    'predict_sample_without_blocking'`` inside micro-sam's ``_check_model``.

    It is a pure rename — same four keyword names, same return type — which is
    what makes binding the new implementation under the old name a sound remedy
    rather than a guess. What is NOT the same is the POSITIONAL ORDER:
    ``skip_input_padding`` is the second parameter in 0.12.0 and the fourth in
    0.11.0. micro-sam passes only ``sample`` positionally and everything else by
    keyword, at every one of its call sites, but a future caller that did not
    would silently get a different flag — so what is bound here is a wrapper that
    accepts ``sample`` positionally and REFUSES any further positional argument,
    turning that into a ``TypeError`` instead of a wrong export.

    Fails closed, like the axis shim: if neither name is present the export is
    refused before it starts, and if the installed core does not accept the
    keywords micro-sam passes it is refused too, rather than failing later with
    an upstream error that says nothing about this. The patch is on the class, so
    it reaches every pipeline micro-sam creates; it is removed on the way out
    even if the export raises; and if the installed core still HAS the old name
    nothing is patched at all and the inertness is reported.

    LOCAL WORKAROUND for an upstream defect. The alternative is pinning
    ``bioimageio.core<0.12``, which also reverts ``bioimageio.spec`` to 0.5.12.0
    — where the two concatenable rules the other shim works around do not exist
    at all — and so hides both defects for every other export in this app rather
    than fixing this one.
    """
    import inspect

    from bioimageio.core import PredictionPipeline

    shim = _PredictPatch()
    if hasattr(PredictionPipeline, _MICRO_SAM_PREDICT):
        # The installed core still has the name micro-sam calls: nothing to do.
        yield shim
        return

    new = getattr(PredictionPipeline, _CORE_PREDICT, None)
    if new is None:
        raise RuntimeError(
            "export_predict_rename_unsupported: bioimageio.core's "
            f"PredictionPipeline has neither {_MICRO_SAM_PREDICT!r} (the name "
            f"micro-sam calls) nor {_CORE_PREDICT!r} (the name it was renamed "
            "to), so this worker cannot make micro-sam's export reach a package. "
            "Refusing before the export rather than failing inside micro-sam "
            "with an AttributeError that says nothing about this."
        )

    params = inspect.signature(new).parameters
    missing = [k for k in _MICRO_SAM_PREDICT_KWARGS if k not in params]
    if missing:
        raise RuntimeError(
            "export_predict_rename_unsupported: bioimageio.core's "
            f"{_CORE_PREDICT} does not accept {missing} — the keyword "
            "arguments micro-sam passes it — so it is not the renamed method "
            "this shim assumes and binding it would export with the wrong "
            "arguments."
        )

    def _sample_only_positionally(self, sample, **kwargs):
        """``sample`` positionally, everything else by keyword — see above."""
        return new(self, sample, **kwargs)

    setattr(PredictionPipeline, _MICRO_SAM_PREDICT, _sample_only_positionally)
    if getattr(PredictionPipeline, _MICRO_SAM_PREDICT, None) is not (
        _sample_only_positionally
    ):
        raise RuntimeError(
            "export_predict_rename_unsupported: binding "
            f"{_MICRO_SAM_PREDICT!r} onto PredictionPipeline did not take, so "
            "micro-sam would still fail on the renamed method."
        )
    shim.bound = True
    try:
        yield shim
    finally:
        try:
            delattr(PredictionPipeline, _MICRO_SAM_PREDICT)
        except AttributeError:
            pass


def _test_model_gate(pkg_dir: Path) -> None:
    from bioimageio.core import test_model

    summary = test_model(_rdf_path(pkg_dir))
    if summary.status != "passed":
        raise RuntimeError("AIS export self-test failed:\n" + summary.format())


def main(session_id: str, export_dir: str) -> None:
    from micro_sam.bioimageio import export_sam_model

    t0 = time.time()
    export_path = Path(export_dir)
    request = json.loads((export_path / "request.json").read_text())
    name = request["name"]
    provenance = request.get("provenance")

    params = training.read_training_params(session_id)
    ckpt = training.checkpoint_path(session_id)
    if not ckpt.exists():
        raise FileNotFoundError(f"No checkpoint for session '{session_id}'.")

    model_type = params["model_type"]
    image = _load_array(params["train_images"][0])
    label_image = _pick_label_with_two_instances(params["train_labels"])

    export_kwargs = {}
    if request.get("description"):
        export_kwargs["description"] = request["description"]
    authors = _authors(request.get("authors"))
    if authors:
        export_kwargs["authors"] = authors

    zip_path = export_path / f"{_slug(name)}.zip"
    # Nested rather than one comma-separated `with`: both shims have to be active
    # for the whole export, and the two-statement form is the one every Python and
    # formatter this app runs under agrees about.
    with _input_axes_not_concatenable() as axes:
        with _prediction_pipeline_answers_to_micro_sams_name() as predict:
            export_sam_model(
                image=image,
                label_image=label_image,
                model_type=model_type,
                name=name,
                output_path=str(zip_path),
                checkpoint_path=str(ckpt),
                **export_kwargs,
            )
    if not axes.axes_defaulted:
        print(_PATCH_INERT_NOTE, flush=True)
    if not predict.bound:
        print(_PREDICT_RENAME_INERT_NOTE, flush=True)

    pkg_dir = export_path / "package"
    if pkg_dir.exists():
        shutil.rmtree(pkg_dir)
    pkg_dir.mkdir()
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(pkg_dir)

    if provenance:
        _bake_provenance(pkg_dir, provenance)
    _test_model_gate(pkg_dir)
    _rezip(pkg_dir, zip_path)

    files = [
        {"name": f.relative_to(pkg_dir).as_posix(), "size": f.stat().st_size}
        for f in sorted(pkg_dir.rglob("*"))
        if f.is_file()
    ]
    result = {
        "package_dir": str(pkg_dir),
        "zip": str(zip_path),
        "zip_size": zip_path.stat().st_size,
        "files": files,
        "total_bytes": sum(f["size"] for f in files),
        "model_type": model_type,
        "resume_checkpoint_file": _resume_checkpoint_file(pkg_dir),
        "build_seconds": round(time.time() - t0, 1),
    }
    (export_path / "export_result.json").write_text(json.dumps(result))
    print("EXPORT_OK", pkg_dir, flush=True)


def _resume_checkpoint_file(pkg_dir):
    """Filename of the package's pytorch weights — a combined
    ``{model_state, decoder_state}`` checkpoint that ``start_training`` can
    resume from via ``init_checkpoint``. Returned to the caller so it can offer
    'fine-tune from this export' without hardcoding a filename."""
    try:
        rdf_path = _rdf_path(pkg_dir)
    except FileNotFoundError:
        # Unchanged behaviour: this is a convenience field, so a package without
        # a description we can read yields no resume filename rather than
        # failing an export that otherwise succeeded. The gate above is where a
        # missing description is refused.
        return None
    rdf = yaml.safe_load(rdf_path.read_text())
    return rdf["weights"]["pytorch_state_dict"]["source"]


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
