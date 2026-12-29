"""@bioengine.app EntryDeployment — the public RPC surface of the model-runner.

The app provides bioimage.io model search, RDF/documentation retrieval,
RDF validation, end-to-end model testing, and inference. It delegates the
GPU-bound work (``predict`` and the heavy ``bioimageio.core.test_model``
call) to :class:`runtime.RuntimeDeployment` via the v0.6 type-hint composition.

The GPU runtime ships Cellpose-4 (Cellpose-SAM / Cellpose-DINO) and runs
those models natively. The older Cellpose-3 zoo models need an incompatible
Cellpose, so inference for them runs in a separate venv on the same GPU
deployment — see ``CELLPOSE3_MODELS`` and ``_python_env_for``.

Heavier helper modules:

* :mod:`model_cache.cache` — LRU cache of downloaded bioimage.io model
  packages, with on-disk markers for cross-replica coordination
* :mod:`model_cache.package` — per-use lock context manager around a
  cached package; the entry uses it via ``async with package: …`` to
  keep models from being evicted mid-inference
"""

import asyncio
import contextlib
import json
import logging
import os
import random
import re
import shutil
import signal
import stat
import tempfile
import time
import traceback
import uuid
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Set, Tuple, Union

import bioengine
import httpx
import math
import numpy as np
import yaml
from hypha_rpc import connect_to_server
from pydantic import Field

from bioengine import __version__

from model_cache import BioimageioPackage, ModelCache
from model_cache.cache import (
    AS_IT_IS,
    is_artifact_absent,
    public_addresses,
    unknown_model_error,
)
from parts import (
    ASK_AGAIN_S,
    ELSEWHERE,
    LIMIT_S,
    At,
    Board,
    Calls,
    identity,
)
from runtime import (
    CONDA_IMPLEMENTATIONS,
    LONGEST_RUN_S,
    OWN_ENVIRONMENT,
    SINGLE_INPUT_KEY,
    RuntimeDeployment,
    model_declares_own_environment,
    cap_open_python,
    clock_ahead,
    conda_cuda_version,
    date_back,
    limited_build,
    local_build_env,
    may_run,
    pin_bioimageio_conda_env,
    rdf_declares_own_environment,
    resolve_conda_binary,
    weights_with_own_environment,
    why_rights_stay,
)

logger = logging.getLogger("ray.serve")
logger.setLevel("INFO")


class EnvBuildError(RuntimeError):
    """A model's declared conda environment could not be BUILT.

    Raised by ``_mamba_env_create``. ``_execute_test`` reports it as an
    environment-build failure, which is a fact about the runner and the
    environment spec, not a verdict on the model (row 1687).
    """

    def __init__(self, message: str, *, weight_format: str, env_name: str):
        super().__init__(message)
        self.weight_format = weight_format
        self.env_name = env_name


SUPPORTED_FILES_TYPES = Literal[".npy", ".png", ".tiff", ".tif", ".jpeg", ".jpg"]

# Cellpose-3 zoo models. The runtime ships Cellpose 4, whose API these models'
# architectures do not survive, so ``infer`` runs them under a separate venv
# built from ``requirements-cellpose3.txt``. ``test`` needs no special handling
# because it already runs in each model's own conda environment.
#
# The list was copied from cellpose3-runner's ``SUPPORTED_MODELS``. That is
# PROVENANCE, not a route: this runner serves these aliases itself, and
# ``bioimage-io/cellpose3-runner`` does not answer on the public instance
# (`KeyError: 'Service not found: bioimage-io/*:cellpose3-runner@*'`, measured
# anonymously). Nothing a caller reads may send them there —
# ``test_cellpose3_route_in_served_docs.py`` fails if a served docstring does.
CELLPOSE3_MODELS = (
    "famous-fish",
    "happy-elephant",
    "merry-gorilla",
    "philosophical-panda",
    "thoughtful-chipmunk",
)


def _python_env_for(model_id: str) -> Optional[str]:
    """Name of the venv that can load this model, or ``None`` for the
    runtime's own.

    Keeping this a property of the *model id* rather than of a second Ray
    deployment is deliberate: one GPU deployment is one card by construction,
    and one ``_gpu_lock`` still serialises everything that touches the device.
    """
    if model_id.rsplit("/", 1)[-1] in CELLPOSE3_MODELS:
        return "cellpose3"
    return None


def _read_pip(name: str) -> List[str]:
    """Load a ``requirements-*.txt`` file next to this module.

    Same helper as ``runtime.py:_read_pip`` — duplicated instead of
    imported so each module is self-contained even if the composition
    graph changes.
    """
    text = (Path(__file__).parent / name).read_text()
    return [
        line.strip()
        for line in text.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


# How long the pre-queue RDF read may take before it is abandoned.
#
# Round-1 review of #1074 and #1103 independently raised the same cost: this read
# goes through ``model_cache._get_url_with_retry``, so a slow Hypha would add its
# whole retry budget to the call.
#
# The description comes from the copy here when the model was looked at within the
# last minute (``ModelCache.fresh_copy``): the run then uses that same copy, so the
# pre-check and the run are about the same version. Otherwise it is asked for, and
# that is bounded: the check is an optimisation over failing later, so abandoning
# it costs only the early refusal, and the run proceeds as it would without it.
_PREFLIGHT_RDF_TIMEOUT_S = 5.0

# One retry, deliberately SHORTER than the first attempt.
#
# The first read is the one expected to succeed; the retry exists only to survive
# a transient — a dropped connection, a momentary artifact-manager stall — without
# turning the pre-check into a second multi-second wait on every call that was
# going to fail anyway. 5.0 + 1.5 bounds the worst case at ~6.5 s, which is what a
# caller pays before an UNCHECKED job is queued. Measured at idle the read takes
# 0.57-1.40 s, so neither bound is near the normal path.
#
# Why retry at all rather than fail closed: what makes this read fail is still
# unidentified (#1074). A retry mitigates the transient case without refusing work
# the model would have accepted, and ``checks_skipped.error`` below is what will
# finally name the cause from production.
_PREFLIGHT_RDF_RETRY_TIMEOUT_S = 1.5


def _read_whole_tiff(buffer: BytesIO) -> Optional[np.ndarray]:
    """The pixels of a TIFF that the usual reader would lose a part of, or None.

    imageio reads a TIFF with Pillow. Of several pages (channels or slices) that is
    the first one, without a word; two interleaved channels are an error; and colours
    of 16 bits become 8. Every other TIFF is left to Pillow, which knows palettes and
    inverted grey values.
    """
    import tifffile

    try:
        with tifffile.TiffFile(buffer) as tif:
            image, page = tif.series[0], tif.pages[0]
            samples, kind = page.samplesperpixel, page.photometric.name
            if kind not in ("MINISBLACK", "RGB"):
                return None
            deep_colour = samples in (3, 4) and page.dtype != np.uint8
            one = image.size == page.size  # a stack may stand under one page header
            if one and samples in (1, 3, 4) and not deep_colour:
                return None
            pixels, axes = image.asarray(), image.axes
    except Exception:  # a compression that tifffile cannot decode here
        return None
    if "S" in axes:
        return np.moveaxis(pixels, axes.index("S"), -1)
    # A stack that nobody labelled says "C" as well, so at most 8, and fewer than the
    # image is wide and high. Older copies of the annotation page have the channels
    # last already, whatever their label says.
    if axes == "CYX" and pixels.shape[0] <= min(8, *pixels.shape[1:]):
        return np.moveaxis(pixels, 0, -1)
    return pixels


def _decode_image(buffer: BytesIO, ext: str) -> np.ndarray:
    """All pixels of an image file; channels last, the slices of a stack first."""
    if ext == ".npy":
        return np.load(buffer)
    if ext in (".tif", ".tiff"):
        pixels = _read_whole_tiff(buffer)
        if pixels is not None:
            return pixels
    import imageio.v3 as iio

    return iio.imread(buffer)


class NonDictRDF(Exception):
    """The RDF read RETURNED, but not as a mapping — so nothing was read.

    Round-1 review found the hole this closes: an exception is not the only way
    the pre-check read can come back useless. ``get_model_rdf`` parses the body
    with ``yaml.safe_load``, and an empty 200 body parses to ``None`` without
    raising. Both pre-checks are guarded on ``isinstance(model_rdf, dict)``, so a
    ``None`` skipped BOTH of them and recorded nothing — the exact silence this
    issue exists to remove, reached by a different door.

    Raised inside the attempt loop rather than returned, so a non-mapping is
    retried and recorded on precisely the same path as a timeout. The class name
    is what lands in ``checks_skipped.error``, which is how this cause will be
    told apart from an exception in production.
    """


# How long a dispatched inference may sit at the RUNTIME ROUTER — not having
# reached any replica — before the entry stops waiting and refuses it.
#
# This bounds the one wait that is safe to bound. ``predict_from_disk`` stamps
# ``runtime_received_at`` before its venv build and before the GPU lock, so
# while that marker is absent no replica has begun any work and abandoning the
# call destroys nothing. Once the marker exists the wait is NOT bounded here:
# the request may legitimately be building a multi-gigabyte alternate venv or
# queued behind another prediction on ``_gpu_lock``, and 22-126 s per predict is
# normal. Killing those would turn a slow queue into failed work.
#
# 10 minutes: long enough that an ordinary burst drains (the runtime takes up to
# ~126 s per predict and queues 60), short enough that a caller learns the
# service is saturated instead of polling a job that reports ``running``
# indefinitely. Without this bound the router retries placement without limit,
# and the job's own state reads ``running`` throughout.
_ROUTING_DEADLINE_S = 600.0

# How often the dispatch watchdog looks for the received marker.
_ROUTING_POLL_S = 5.0


def _busy_retry_later_error(request_id: str, waited_s: float) -> RuntimeError:
    """The refusal a caller gets when a request never reached a replica.

    Separate and named so the message is one string rather than one per call
    site, and so a test can assert the caller-visible wording without driving
    Ray. The wording has to say three things: that nothing ran, that the cause
    is saturation rather than the model or the input, and that retrying is the
    right response.
    """
    return RuntimeError(
        f"Runtime busy, retry later: request {request_id!r} waited "
        f"{waited_s:.0f}s for a free inference replica and never reached one, "
        f"so no inference was attempted. The model and the input were not at "
        f"fault. Retry when the service is less busy; "
        f"get_status() reports the current queue depth."
    )


def _nulled_non_finite(value: Any) -> Any:
    """Replace non-finite floats with ``None``, keeping every field in place.

    JSON has no representation for NaN or +/-Infinity, and the HTTP route's
    encoder refuses them outright: a model whose RDF declares an unbounded
    range came back as
    ``500 ValueError: Out of range float values are not JSON compliant``,
    while the same call over RPC succeeded because that transport carries the
    value fine.

    The value is legitimate and upstream. Measured 2026-12-01, the source
    ``rdf.yaml`` of the failing models carries it literally::

        data_range: [-.inf, .inf]

    ``.inf`` is YAML's spelling of infinity, so nothing in this app introduces
    or corrupts it: a model author writes an unbounded range, the app carries
    it, and one of the two transports cannot encode it. Models that answer 200
    over HTTP have no ``data_range`` field at all.

    ``None`` is applied on EVERY transport rather than only on the HTTP route,
    so the two transports return the same document for the same call --
    diverging them would be the very class of defect this change is fixing.
    The field survives, so a caller can still see that a range was declared;
    what it loses is the distinction between "unbounded" and "unspecified",
    which JSON cannot express either way.

    A bool is not a float here (``isinstance(True, float)`` is False), and an
    int is left alone, so only genuine non-finite floats are touched. A tuple
    becomes a list, which is what YAML would have produced anyway.
    """
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _nulled_non_finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_nulled_non_finite(v) for v in value]
    return value


def _declared_axis_sizes(input_spec: Dict[str, Any]) -> Optional[List[Dict[str, Any]]]:
    """Normalise ONE RDF input entry into a per-axis size description.

    Returns a list, one entry per declared axis, in axis order::

        {"id": "y", "fixed": 512}            # must be exactly 512
        {"id": "y", "min": 64, "step": 16}   # min + n*step, n >= 0
        {"id": "b", "any": True}             # nothing declared, or not parseable

    or ``None`` when the entry cannot be read at all — which is the signal to
    check NOTHING rather than to guess.

    Both spec formats are handled because the Zoo serves both, and reading one
    through the other's shape is how a previous regression made six Zoo models
    unreachable:

    * **0.4** carries a STRING ``axes`` ("bcyx") plus a separate ``shape``, which
      is either a fixed list ``[1, 1, 512, 512]`` or ``{"min": [...],
      "step": [...]}``. A ``step`` of 0 means that axis is fixed at ``min``.
    * **0.5** carries ``axes`` as a LIST of objects, each with its own ``size``:
      an int (fixed), ``{"min":, "step":}``, or a REFERENCE to another tensor's
      axis (``{"axis_id":, "tensor_id":}``), which this cannot resolve and
      therefore reports as unconstrained.
    """
    axes = input_spec.get("axes")
    if axes is None:
        return None

    # ---- 0.5: a list of axis objects, each carrying its own size ----
    if isinstance(axes, list):
        out: List[Dict[str, Any]] = []
        for axis in axes:
            if not isinstance(axis, dict):
                return None
            aid = str(axis.get("id") or axis.get("type") or "?")
            aspace = axis.get("type") == "space"
            size = axis.get("size")
            channels = axis.get("channel_names")
            if size is None and axis.get("type") == "channel" and channels:
                if isinstance(channels, list):
                    out.append({"id": aid, "fixed": len(channels), "named": True})
                    continue
            if isinstance(size, bool):
                return None
            if isinstance(size, int):
                out.append({"id": aid, "fixed": int(size), "space": aspace})
            elif isinstance(size, dict) and "min" in size and "step" in size:
                try:
                    out.append(
                        {
                            "id": aid,
                            "min": int(size["min"]),
                            "step": int(size["step"]),
                            "space": aspace,
                        }
                    )
                except (TypeError, ValueError):
                    return None
            else:
                # Absent, or a reference to another tensor's axis: unconstrained
                # as far as this check is concerned.
                out.append({"id": aid, "any": True, "space": aspace})
        return out

    # ---- 0.4: string axes + a separate shape ----
    if isinstance(axes, str):
        ids = list(axes)
        shape = input_spec.get("shape")
        if isinstance(shape, list):
            if len(shape) != len(ids):
                return None
            try:
                return [
                    {"id": i, "fixed": int(sz), "space": i not in ("b", "c", "i")}
                    for i, sz in zip(ids, shape)
                ]
            except (TypeError, ValueError):
                return None
        if isinstance(shape, dict) and "min" in shape:
            mins = shape.get("min")
            steps = shape.get("step")
            if not isinstance(mins, list) or len(mins) != len(ids):
                return None
            if steps is not None and (
                not isinstance(steps, list) or len(steps) != len(ids)
            ):
                return None
            out = []
            try:
                for idx, aid in enumerate(ids):
                    lo = int(mins[idx])
                    st = int(steps[idx]) if steps is not None else 0
                    # step 0 is how 0.4 spells "this axis is fixed at min".
                    sp = aid not in ("b", "c", "i")
                    out.append(
                        {"id": aid, "fixed": lo, "space": sp}
                        if st == 0
                        else {"id": aid, "min": lo, "step": st, "space": sp}
                    )
            except (TypeError, ValueError):
                return None
            return out
        # Axes are known but no shape is declared: axis COUNT is still checkable.
        return [{"id": i, "any": True, "space": i not in ("b", "c", "i")} for i in ids]

    return None


def _error_of(job: dict) -> Optional[str]:
    """The error of a job that has failed or was cancelled, else ``None``. Beside
    ``result``, where ``{"error": ...}`` looks like an output of that name."""
    if job["state"] not in ("failed", "cancelled"):
        return None
    return str((job["result"] or {}).get("error") or job["state"])


def _cause_of(exc: BaseException) -> str:
    """An error for the caller: what went wrong first, without the frames of the
    program that Ray wraps around it. The log has those."""
    while type(exc).__name__.startswith("RayTaskError"):
        cause = getattr(exc, "cause", None)
        if not isinstance(cause, Exception) or cause is exc:
            break
        exc = cause
    return str(exc) or type(exc).__name__


def _nearest_valid_sizes(lo: int, step: int, n: int) -> List[int]:
    """The valid sizes either side of ``n`` on the ``lo + k*step`` grid."""
    if n <= lo:
        return [lo]
    k = (n - lo) // step
    below = lo + k * step
    return [below] if below == n else [below, below + step]


def _rdf_is_cellpose(model_rdf):
    """Mirror of runtime.py's ``_is_cellpose`` against the RAW RDF dict.

    runtime.py reads a LOADED descriptor (`descr.outputs[*].postprocessing`);
    `infer` only has the parsed YAML, so the same question is asked of the dict.
    Used to FAIL OPEN, so a false negative merely restores the old behaviour for
    one model while a false positive would refuse nothing — the safe direction.
    """
    for output in model_rdf.get("outputs") or []:
        if not isinstance(output, dict):
            continue
        for op in output.get("postprocessing") or []:
            if isinstance(op, dict):
                ident = str(op.get("id") or op.get("name") or "")
            else:
                ident = str(op)
            if "cellpose" in ident.lower():
                return True
    return False


_AXIS_NAMES = {"b": "batch", "c": "channel", "i": "index", "t": "time"}


def _axis_problem(extent: int, axis: Dict[str, Any], label: str) -> Optional[str]:
    """What is wrong with one axis of an input, or ``None``."""
    if axis.get("any"):
        return None
    if "fixed" in axis:
        # A fixed SPACE axis is only a problem when the input is too
        # SMALL: core tiles a LARGER one correctly, which is why
        # runtime.py's fixed-extent branch refuses only `too_small`.
        # Round-1 review: refusing any mismatch here would reject every
        # Cellpose-SAM image over 256 px — a regression that already has
        # an arm named after it in test_halo_skip_path.py. Whether a
        # larger input is nonetheless unreturnable is the OUTPUT's
        # question, and is the output-representability check's, not
        # this one's.
        wanted = int(axis["fixed"])
        if extent == wanted or (axis.get("space") and extent > wanted):
            return None
        return (
            f"Input {label!r} axis {axis['id']!r} is {extent}, but the model "
            f"declares a fixed {wanted}. Valid size: {wanted}."
        )
    lo, step = int(axis["min"]), int(axis["step"])
    if extent >= lo and (extent - lo) % step == 0:
        return None
    nearest = " or ".join(str(o) for o in _nearest_valid_sizes(lo, step, extent))
    return (
        f"Input {label!r} axis {axis['id']!r} is {extent}, which is not on the "
        f"model's grid (min {lo}, step {step}). Nearest valid size: {nearest}."
    )


def _axes_in_words(declared: List[Dict[str, Any]]) -> str:
    """'batch, channel = 1, y = 64 + n*16, x = 64 + n*16'"""
    words = []
    for axis in declared:
        name = _AXIS_NAMES.get(axis["id"], axis["id"])
        if "fixed" in axis:
            more = " or larger" if axis.get("space") else ""
            name += f" = {axis['fixed']}{more}"
        elif "min" in axis:
            name += f" = {axis['min']} + n*{axis['step']}"
        words.append(name)
    return ", ".join(words)


def _order_that_fits(shape, declared: List[Dict[str, Any]]) -> Optional[List[int]]:
    """Which axis of ``shape`` is which declared one, if only the channel axis is
    in another place. ``None`` when it is not, or when that cannot be said."""
    places = [i for i, a in enumerate(declared) if a["id"] in ("c", "channel")]
    if len(places) != 1 or "fixed" not in declared[places[0]]:
        return None
    wanted, channels = places[0], int(declared[places[0]]["fixed"])
    if shape[wanted] == channels:
        return None
    others = [i for i in range(len(declared)) if i != wanted]
    first = next((n for n, i in enumerate(others) if declared[i].get("space")), None)
    if first is None:
        return None
    for place in {first, len(others)} - {wanted}:  # before the image, or at the end
        rest = [i for i in range(len(shape)) if i != place]
        small = [i for i, d in zip(rest, others) if declared[d].get("space")]
        if shape[place] == channels and all(shape[i] > channels for i in small):
            order = dict(zip(others, rest)) | {wanted: place}
            return [order[i] for i in range(len(declared))]
    return None


def _how_to_correct(shape, declared: List[Dict[str, Any]]) -> str:
    """What was sent, what the model wants, and how to get from one to the other."""
    text = (
        f" You sent shape {tuple(int(n) for n in shape)}. The model wants "
        f"{len(declared)} axes in this order: {_axes_in_words(declared)}."
    )
    if len(shape) != len(declared):
        return text
    order = _order_that_fits(shape, declared)
    if order:
        text += (
            f" The channel axis seems to be in the wrong place: "
            f"numpy.transpose(image, {tuple(order)}) puts it right."
        )
        shape = [shape[i] for i in order]
    pads = []
    for extent, axis in zip(shape, declared):
        if not _axis_problem(int(extent), axis, ""):
            continue
        if axis.get("named") and axis["fixed"] == 1:
            continue  # taken as several images
        if not axis.get("space"):
            name = _AXIS_NAMES.get(axis["id"], axis["id"])
            wanted = axis["fixed"] if "fixed" in axis else axis["min"]
            text += f" The {name} axis has to be {wanted} long, not {int(extent)}."
        else:
            size = (
                axis.get("fixed")
                or _nearest_valid_sizes(
                    int(axis["min"]), int(axis["step"]), int(extent)
                )[-1]
            )
            pads.append(f"{axis['id']} from {int(extent)} to {int(size)}")
    if pads:
        text += (
            f" {'Then pad' if order else 'Pad'} {', '.join(pads)}, and crop the "
            "output back."
        )
    return text


def _axes(tensor: Dict[str, Any]) -> list:
    """The axes of an input or output: objects in format 0.5, letters in 0.4."""
    return list(tensor.get("axes") or [])


def _kind_of_output(manifest: Dict[str, Any]) -> str:
    """What a model returns, as far as its description says it: ``"labels"`` (one
    number for each object), ``"maps"`` (values for each pixel, for example a
    probability or a restored image) or ``"unknown"``."""
    outputs = [o for o in manifest.get("outputs") or [] if isinstance(o, dict)]
    steps = " ".join(
        str(op.get("id") or op.get("name")) if isinstance(op, dict) else str(op)
        for o in outputs
        for op in o.get("postprocessing") or []
    )
    if "cellpose_flow_dynamics" in steps or "stardist_postprocessing" in steps:
        return "labels"
    names = [str(o.get("id") or o.get("name") or "").lower() for o in outputs]
    if len(names) == 1:
        if re.search(r"(^|_)labels$", names[0]):
            return "labels"
        # Some call the raw values of a network "masks". Those have channels.
        axes = [a.get("type") if isinstance(a, dict) else a for a in _axes(outputs[0])]
        if names[0] == "masks" and axes and not {"c", "channel"} & set(axes):
            return "labels"
    if not names or any(re.search(r"label|mask", name) for name in names):
        return "unknown"
    for o in outputs:
        kinds = [a.get("type") if isinstance(a, dict) else a for a in _axes(o)]
        data = o.get("data") if isinstance(o.get("data"), dict) else {}
        kind = str(o.get("data_type") or data.get("type") or "float32")
        binary = "binarize" in steps
        if sum(k in ("space", "x", "y", "z") for k in kinds) < 2:
            return "unknown"
        if not (kind.startswith("float") or binary):
            return "unknown"  # whole numbers may be labels, or may not
    return "maps"


def _declared_inputs(model_rdf: Dict[str, Any], arrays: Dict[str, "np.ndarray"]):
    """The name, the shape and the declared axes of every array that can be
    matched to an input of the model. The others are left alone."""
    inputs = model_rdf.get("inputs")
    if not isinstance(inputs, list) or not inputs:
        return

    # One unnamed array against a single-input model is the common case; match
    # by position. Anything else matches by the input's declared id/name, and a
    # key this cannot place is left alone.
    def _spec_for(key: str) -> Optional[Dict[str, Any]]:
        if len(inputs) == 1 and (len(arrays) == 1 or key == SINGLE_INPUT_KEY):
            return inputs[0] if isinstance(inputs[0], dict) else None
        for spec in inputs:
            if not isinstance(spec, dict):
                continue
            if key in (spec.get("id"), spec.get("name")):
                return spec
        return None

    for key, array in arrays.items():
        shape, spec = getattr(array, "shape", None), _spec_for(key)
        declared = _declared_axis_sizes(spec) if spec and shape is not None else None
        if declared is not None:
            yield spec.get("id") or spec.get("name") or key, shape, declared


def _missing_channels_error(
    model_rdf: Dict[str, Any], arrays: Dict[str, "np.ndarray"]
) -> Optional[str]:
    """Refuse an image that has no axis as long as the model has channels.

    bioimageio.core looks for the declared axes in every order, and adds missing
    ones of length 1. So an image fails for its channels, whatever its order and
    however it is cut into blocks, if there are several and none of its axes has
    that length. With one channel, (1, 3, y, x) is taken as three images."""
    for label, shape, declared in _declared_inputs(model_rdf, arrays):
        for axis in declared:
            if axis["id"] not in ("c", "channel") or axis.get("fixed", 1) == 1:
                continue
            if int(axis["fixed"]) not in [int(n) for n in shape]:
                return (
                    f"Input {label!r} has no axis with the {axis['fixed']} channels "
                    f"that the model declares." + _how_to_correct(shape, declared)
                )
    return None


def _input_fit_error(
    model_rdf: Dict[str, Any], arrays: Dict[str, "np.ndarray"]
) -> Optional[str]:
    """Why these arrays cannot fit this model, or ``None`` if they might.

    ``infer`` used to queue any array it could decode and only discover a
    shape mismatch after the model download and the queue wait — measured at
    334 s for a 2-D ``.npy`` sent to a 4-axis model, which spends a screening
    batch to learn something knowable up front. The model's declared input sizes
    are in the RDF, which is a small YAML next to the weights, so the answer is
    available before anything is enqueued.

    FAILS OPEN, deliberately and in every unclear case: a missing RDF field, an
    unrecognised spec layout, a size that is a reference to another tensor, a
    name this cannot match to a declared input — all return ``None``, meaning
    "queue it and let the runtime decide". A pre-check that guesses would refuse
    work the model would in fact have accepted, which is strictly worse than the
    slow failure it replaces. The only refusals are ones this can show.
    """
    for label, shape, declared in _declared_inputs(model_rdf, arrays):
        if len(shape) != len(declared):
            axis_ids = ",".join(str(a["id"]) for a in declared)
            return (
                f"Input {label!r} has {len(shape)} axes {tuple(shape)}, but the "
                f"model declares {len(declared)} ({axis_ids}). Reshape the array "
                f"to {len(declared)} axes before submitting — a singleton batch "
                f"or channel axis is usually what is missing."
            ) + _how_to_correct(shape, declared)

        for extent, axis in zip(shape, declared):
            if axis.get("named"):  # see _missing_channels_error
                continue
            problem = _axis_problem(int(extent), axis, label)
            if problem:
                return problem + _how_to_correct(shape, declared)
    return None


def _fixed_output_extents(output_spec):
    """Spatial axes of ONE RDF output entry that are declared at a FIXED size.

    Returns ``{axis_id: extent}`` for axes whose size cannot grow with the input,
    or ``None`` when the entry cannot be read.

    A DERIVED output is not fixed and must not appear here. In 0.4 that is
    ``shape: {reference_tensor, scale, offset}`` — the output tracks the input,
    so a larger input simply yields a larger output. In 0.5 it is a size that is
    a ParameterizedSize or a reference to another tensor's axis. Reporting
    either as fixed would refuse work that works.
    """
    axes = output_spec.get("axes")

    if isinstance(axes, list):  # 0.5
        fixed = {}
        for axis in axes:
            if not isinstance(axis, dict):
                return None
            if axis.get("type") != "space":
                continue
            size = axis.get("size")
            if isinstance(size, bool):
                return None
            if isinstance(size, int):
                fixed[str(axis.get("id") or "?")] = int(size)
            # dicts are {min,step} or a tensor reference: NOT fixed, skip.
        return fixed

    if isinstance(axes, str):  # 0.4
        shape = output_spec.get("shape")
        if isinstance(shape, dict):
            # reference_tensor/scale/offset: derived from the input, not fixed.
            return {}
        if isinstance(shape, list):
            ids = list(axes)
            if len(shape) != len(ids):
                return None
            out = {}
            for aid, extent in zip(ids, shape):
                if aid in ("b", "c", "i"):  # batch/channel/index are not spatial
                    continue
                try:
                    out[aid] = int(extent)
                except (TypeError, ValueError):
                    return None
            return out
        return {}

    return None


def _unrepresentable_output_error(model_rdf, arrays):
    """Why this model cannot RETURN a result for these inputs, or ``None``.

    #1074. A model whose OUTPUT spatial extent is fixed cannot return more than
    that extent, however large the input is. bioimageio.core still tiles the
    input and predicts every block — measured 12/12 blocks for a 768x1024 input
    to a fixed-256 model — and then writes all of them into an output canvas
    sized from the declared output, so all but one block is discarded and the
    call reports success. The caller gets a correct-looking measurement of 8% of
    their image.

    Refusing here spends none of that GPU. This is a DIFFERENT question from
    "does the input fit the model's input grid": a 768x1024 input to a 256 model
    is perfectly on-grid, and only the OUTPUT makes it unreturnable.

    FAILS OPEN on anything it cannot read, for the same reason as every other
    pre-check here: refusing work the model would have handled is worse than the
    silent crop it replaces.
    """
    outputs = model_rdf.get("outputs")
    inputs = model_rdf.get("inputs")
    if not isinstance(outputs, list) or not outputs:
        return None
    if not isinstance(inputs, list) or not inputs:
        return None

    # Which spatial extents did the caller actually supply? Positional against
    # the single-input case only; anything ambiguous is left alone.
    if len(inputs) != 1 or len(arrays) != 1:
        return None
    input_spec = inputs[0]
    if not isinstance(input_spec, dict):
        return None
    in_axes = input_spec.get("axes")
    array = next(iter(arrays.values()))
    shape = getattr(array, "shape", None)
    if shape is None:
        return None

    # Map the supplied extents onto the input's declared spatial axis ids.
    if isinstance(in_axes, list):
        ids = [str(a.get("id") or "?") for a in in_axes if isinstance(a, dict)]
        kinds = [a.get("type") for a in in_axes if isinstance(a, dict)]
    elif isinstance(in_axes, str):
        ids = list(in_axes)
        kinds = ["space" if c not in ("b", "c", "i") else c for c in in_axes]
    else:
        return None
    if len(ids) != len(shape):
        return None
    supplied = {
        aid: int(extent)
        for aid, kind, extent in zip(ids, kinds, shape)
        if kind == "space"
    }
    if not supplied:
        return None

    # The INPUT's own declared extents decide whether tiling happens at all, and
    # that is the difference between a crop and a model simply answering in its
    # declared output shape. Round-1 review fed every single-input model on
    # bioimage.io its own declared minimum and found 8 that this refused while
    # the runtime handles them fine -- ambitious-sloth (fixed 1235x1425 in,
    # fixed 244x284 out), six micro-sam models (parameterized input beside a
    # fixed 64x64 embeddings output) and witty-whale (fixed 800x1067 in, 28x28
    # mask out). Each FITS WHOLE, takes the unblocked path, and returns exactly
    # the shape it declares. Nothing is discarded.
    declared_in = _fixed_output_extents(input_spec)
    if declared_in is None:
        return None

    for spec in outputs:
        if not isinstance(spec, dict):
            continue
        fixed = _fixed_output_extents(spec)
        if not fixed:
            continue
        label = spec.get("id") or spec.get("name") or "output"
        for aid, cap in fixed.items():
            got = supplied.get(aid)
            if got is None or got <= cap:
                continue
            # ONLY the blocked path discards tiles. runtime.py routes there when
            # every space axis is FIXED and the input does not fit whole
            # (_all_space_axes_fixed -> predict_sample_with_blocking). If this
            # axis is parameterized, or the input is within its declared extent,
            # core never blocks it and the fixed output beside it is legitimate.
            in_fixed = declared_in.get(aid)
            if in_fixed is None or got <= in_fixed:
                continue
            return (
                f"This model's output {label!r} is declared at a fixed "
                f"{aid}={cap}, so it cannot return more than {cap} along that "
                f"axis — but the input supplies {got}. The server would predict "
                f"the whole image in tiles and then return only one {cap}-wide "
                f"piece of it, reporting success. Submit tiles of "
                f"{in_fixed} — the model's own declared input size — and "
                f"assemble the results yourself, so they cover what you sent."
            )
    return None


#: Python's own wording for "this environment does not have that package". The
#: two failures this exists for arrive as a ``RuntimeError`` from the inference
#: child wrapping a stderr tail, so the match is on the tail, not on an
#: exception type: ``stupendous-sheep`` -> ``No module named 'empanada'`` and
#: ``naked-rabbit`` -> ``No module named 'sam3'``, each the package the model's
#: own declared environment exists to supply.
#:
#: Deliberately NARROW. Anything this does not match is not recorded and not
#: refused, so an OOM, a shape error, a CUDA fault or a timeout leaves the
#: model exactly as callable as before. The cost of a miss is one slow failure;
#: the cost of a false positive is a model refused up front until it is
#: re-uploaded, which is much worse.
_DEPENDENCY_ERROR_MARKERS = ("ModuleNotFoundError:", "ImportError:")

#: Cap on the quoted error. The stderr tail the inference child wraps can be
#: 800 characters of traceback on one line; the refusal quotes the error, not
#: the traceback.
_DEPENDENCY_ERROR_MAX_CHARS = 300


def _dependency_error_in(text: Optional[str]) -> Optional[str]:
    """The first import/dependency error in ``text``, or ``None``.

    Returns the error itself, not a boolean, because the refusal message has to
    quote the error the user would otherwise have waited 14-38 s to see.

    Two shapes, because both occur. A real traceback puts the error on its own
    last line; the inference child's wrapper folds its stderr tail into one
    ``RuntimeError`` message, so the marker is mid-string there. The first
    branch handles the first shape exactly; the second scans the raw string
    and stops at the next newline or at
    :data:`_DEPENDENCY_ERROR_MAX_CHARS`.

    A ``ModuleNotFoundError`` raised while *writing* the result (a missing
    optional encoder, say) is not distinguishable here and would be recorded
    too; that is accepted, because the record is keyed to the model version and
    a re-upload clears it.
    """
    if not text:
        return None
    text = str(text)
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith(_DEPENDENCY_ERROR_MARKERS):
            return stripped[:_DEPENDENCY_ERROR_MAX_CHARS]
    starts = [text.find(marker) for marker in _DEPENDENCY_ERROR_MARKERS]
    starts = [s for s in starts if s >= 0]
    if not starts:
        return None
    start = min(starts)
    end = text.find("\n", start)
    tail = text[start:] if end < 0 else text[start:end]
    return tail.strip()[:_DEPENDENCY_ERROR_MAX_CHARS]


def _unservable_environment_refusal(model_id: str, dependency_error: str) -> str:
    """The refusal ``infer`` raises for a model this runner cannot serve.

    Names the four things the user needs and no fewer: that the
    model declares its own environment, that ``infer`` serves in the default
    one rather than that one, the dependency error actually observed, and the
    supported way to exercise the model anyway. An opaque server-side crash
    14-38 s into the call is what this replaces, so dropping any of the four
    puts the user back where they started with a faster error.
    """
    return (
        f"Cannot run inference on '{model_id}' here: the model declares its own "
        f"conda environment (a 'dependencies' entry on its weights), and "
        f"model-runner serves infer() in this runner's DEFAULT environment, not "
        f"in the one the model declares. Running it in the default environment "
        f"fails with: {dependency_error}. This is a limitation of this runner's "
        f"environment, not a fault in the model. To run it in the environment it "
        f"declares, pass custom_environment=True to infer() (or to test()). The first "
        f"time that environment is built, which can take many minutes."
    )


@bioengine.app(
    num_cpus=1,
    memory_mb=4 * 1024,
    pip=_read_pip("requirements-entry.txt"),
    max_ongoing_requests=10,
    # 200, not 30: with 100 participants each holding one in-flight submit plus gated
    # status polls, a 30-deep queue DROPS the excess with
    # ``BackPressureError: Request dropped due to backpressure`` rather than making it
    # wait. Measured 2026-11-10 on production KTH: 24 of 100 requests were dropped here
    # once the proxy admission cap was raised past this deployment's own capacity
    # (10 ongoing + 30 queued = 40). RuntimeDeployment sets no ``max_queued_requests``
    # at all, so raising this one does not merely move the drop downstream. A queued
    # request holds a file-path string on the upload route, not a decoded image, so the
    # depth costs bookkeeping rather than memory against this deployment's 4 GiB.
    max_queued_requests=200,
    autoscaling_config={
        "min_replicas": 1,
        "initial_replicas": 1,
        "max_replicas": 1,
        "target_ongoing_requests": 1,
    },
    health_check_period_s=30.0,
    health_check_timeout_s=30.0,
    graceful_shutdown_timeout_s=300.0,
    graceful_shutdown_wait_loop_s=2.0,
)
class EntryDeployment:
    """
    Ray Serve deployment for bioimage.io model operations.

    Handles model downloading, caching, validation, testing, and inference
    with cross-replica coordination and atomic filesystem operations.

    Concurrency Design:
    - Uses atomic filesystem operations (mkdir, rename) for replica coordination
    - Download markers prevent duplicate downloads across replicas
    - Access tracking (.last_access files) prevents eviction of active models
    - LRU eviction with retry logic handles cache space management
    - Context managers ensure proper access time tracking during model usage
    - Graceful error handling for filesystem race conditions and I/O errors
    """

    # === Conda env cache tuning ===
    #
    # Custom-environment tests build conda envs on the shared PVC
    # ``$HOME/.bioengine-conda/envs/``. Envs are ~5-10 GB apiece; a
    # given model has up to 3 (one per framework family: torch,
    # onnx, tensorflow) — models that declare multiple torch weight
    # formats (pytorch_state_dict + torchscript) can have more.
    # ``CONDA_ENV_CACHE_MAX_GB`` (env var, default 30) is the soft
    # ceiling for all of them together, ``CONDA_ENV_MAX_GB`` (default 30)
    # the hard one for a single build.
    # Minimum 30 so a single 3-env model always fits without evicting
    # envs it itself needs.
    _CONDA_ENV_CACHE_MIN_GB = 30
    _CONDA_ENV_MAX_AGE_DAYS = 7  # weekly age-based sweep
    # Counted for an environment whose size is not written beside it: it is older than
    # that, and to measure it takes minutes on a network disk.
    _CONDA_ENV_UNKNOWN_GB = 10
    # The hard limit for one environment, set from ``CONDA_ENV_MAX_GB``.
    _conda_env_max_gb = 30.0
    # Its packages lie in a folder of the build's own as well, on another disk mostly, so
    # that folder may take this many times the limit. It is gone after the build.
    _CONDA_BUILD_FACTOR = 2
    # And a build ends when the disk of that folder has less than this left.
    _CONDA_BUILD_LEAVES_GB = 10
    # Pause between two looks at the size of an environment that is being built. A look
    # itself takes a minute and more for a large one on a network disk, and what is
    # written meanwhile can go over the limit.
    _CONDA_ENV_LOOK_S = 10.0

    # Test reports are published to per-model child artifacts under this
    # collection. Writes require the app token to be scoped to this
    # workspace; otherwise reports are cached locally but not published.
    _TEST_REPORTS_WORKSPACE = "bioimage-io"
    _TEST_REPORTS_COLLECTION = "bioimage-io/test-reports"
    # How long an untrustworthy report is allowed to stand in for a real one.
    # Short enough that consecutive nightlies always re-derive it, long enough
    # that a persistent node fault cannot turn a burst of calls into an
    # unbounded retry loop.
    _UNTRUSTWORTHY_RETRY_FLOOR_S = 6 * 3600

    # Workspace the model artifacts live in. Artifact URLs hardcode it, so
    # ``_normalize_model_id`` strips it back off a fully-qualified model_id.
    _MODELS_WORKSPACE = "bioimage-io"
    _MODELS_COLLECTION = "bioimage-io/bioimage.io"
    # Grants that authorize editing an artifact. '@' (every authenticated user)
    # carries read/list/create/draft only and must never authorize a publish.
    _WRITE_GRANTS = ("rw", "rw+", "*", "a")

    # Test outcome mapped to a numeric quality score, surfaced on the
    # published test-report artifact's manifest for ranking.

    # Score at which a published test report says inference passed:
    # 1 (valid format) + 2 (default-env inference). See
    # ``_compute_report_score``.
    _INFERENCE_PASS_SCORE = 3.0

    #: How long a worker GPU-headroom read is reused. ``search_models`` is a
    #: browse path, so it must not make a worker RPC per call; occupancy that
    #: is a few seconds stale only ever affects an advisory annotation.
    _GPU_HEADROOM_TTL_SEC = 30.0

    # Async infer-request registry TTL — how long a completed/failed
    # infer job stays retrievable after completion before being swept.
    # Bounds both the in-memory record and the on-disk request dir that
    # backs it, whether or not the caller ever polls.
    _INFER_JOBS_TTL_SEC = 3600
    #: WHERE THE RPC TRANSPORT STOPS SENDING A MESSAGE WHOLE.
    #:
    #: Read out of ``hypha_rpc`` 0.21.40, the version this app pins:
    #: ``CHUNK_SIZE = 1024 * 256`` and a message is sent in one piece only
    #: while the package is ``<= CHUNK_SIZE + 1024``. The package itself is
    #: ``msgpack.packb(main_message) + msgpack.packb(extra_data)``.
    #:
    #: The rule agrees with the measurement, taken through
    #: ``get_infer_status`` on a CPU-only instance:
    #:
    #:     encoded ~262,467 bytes -> returns in 0.04 s
    #:     encoded ~263,486 bytes -> never returns (>60 s)
    #:     the same bytes over HTTP            -> 0.09 s
    #:
    #: Above it an answer goes in several messages. That the caller never got it was
    #: probably his client, hypha_rpc 0.1.12: 0.20.47 and newer take 16 MB (2026-12-28).
    _RPC_WHOLE_MESSAGE_MAX_BYTES = 1024 * 256 + 1024  # CHUNK_SIZE + 1024 = 263,168

    #: Headroom for the two framings ``_encoded_progress_size`` cannot see.
    #: It packs the progress dict; the wire also carries
    #: ``msgpack.packb(main_message)`` and the ``{"args": [...]}`` wrapper
    #: around the return, and ``main_message`` holds the workspace, client and
    #: callback ids, whose lengths vary per connection.
    #:
    #: MEASURED 2026-12-02 against ``hypha_rpc`` 0.21.40:
    #:
    #:     observed ids on the live instance -> 182 + 20 = 202 bytes
    #:     long workspace, session callback
    #:       and a ``parent`` field           -> 355 + 20 = 375 bytes
    #:
    #: This is bounded from BOTH sides, so it is not free to round up:
    #: below ~375 a long-id connection stalls, and above ~753 the documented
    #: tutorial result (262,415 encoded) stops being sent inline. 512 sits in
    #: that window with slack either way, and
    #: ``test_the_frame_margin_covers_the_real_frame_without_evicting_the_tutorial``
    #: fails if it is moved out of it.
    _RPC_OUTER_FRAME_MARGIN_BYTES = 512

    #: A result up to this size is in the answer itself when the image came as an
    #: array, and not a link. hypha-rpc 0.20.47 and newer take an answer in several
    #: messages (measured 2026-12-28 through the public server: 4 MB in 0.5 s, against
    #: 0.9 s for a link and its file). JSON over HTTP can neither send an array nor
    #: receive one, so its callers send an address or a path. (HTTP with msgpack can
    #: do both.)
    _DIRECT_RESULT_MAX_BYTES = 4 * 1024 * 1024

    # How long a presigned result URL lives. MEASURED 2026-12-01 against
    # ``public/s3-storage``: ``get_file(file_path=..., use_proxy=True)`` returns a
    # SigV4 link with ``X-Amz-Expires=3600``. It is NOT a default this app can
    # override -- passing ``ttl`` to ``get_file`` is REJECTED by the service, unlike
    # ``put_file`` which does take one. So this number mirrors the service and must
    # not be read as a setting.
    _RESULT_URL_TTL_SEC = 3600
    # Re-mint this long before expiry rather than exactly at it, so a caller that
    # fetches a URL it has just been handed does not race the deadline.
    _RESULT_URL_RESIGN_MARGIN_SEC = 300

    # Per-request scratch on the app's shared PVC-backed HOME. EntryDeployment
    # writes ``input/<key>.npy`` here on ``infer()`` receipt so large
    # images don't sit in RAM through the queue+download wait; RuntimeDeployment
    # reads inputs from the same directory, deletes them, writes outputs
    # to ``output/<key>.npy``, and records state timestamps in
    # ``state.json``. Kept in sync with ``RuntimeDeployment._INFERENCE_DIR_NAME``.
    _INFERENCE_DIR_NAME = ".model-runner-inference"
    # Kept in sync with ``RuntimeDeployment._PARTS_DIR_NAME``.
    _PARTS_DIR_NAME = ".model-runner-parts"
    # Set in ``_async_init``. Without it Ray Serve chooses the replica.
    _board: Optional[Board] = None

    # What this runner has LEARNED it cannot serve: one record per model,
    # written the first time an ``infer`` run fails on a missing dependency in
    # the default environment, read before queueing the next one.
    # On the app's PVC-backed HOME rather than in memory so the
    # lesson survives a replica replacement, and so two Entry replicas do not
    # each have to learn it from a user's failed call.
    #
    # Each record carries the model package's ``latest_remote_modified``, and a
    # refusal fires only when the CURRENT value still equals the recorded one.
    # That is what makes a re-upload clear the record without anything having
    # to delete it: the new upload moves ``last_modified``, the key stops
    # matching, and the model gets a fresh chance.
    _UNSERVABLE_FILE_NAME = ".model-runner-unservable.json"
    # One entry per broken model, so the natural size is the handful of zoo
    # models whose declared environment supplies something this runtime lacks
    # (2 of 198 as measured). The cap is a backstop against a pathological
    # caller inventing model ids, not a working limit; the oldest records are
    # dropped first.
    _UNSERVABLE_RECORD_LIMIT = 200
    # How long a published report's ``inference_check`` is reused rather than
    # re-fetched. The pre-check runs on every ``infer`` and the report body is
    # ~50 KB; the field only changes when someone re-runs ``test`` on the
    # model, so a stale read costs one more slow failure and a fresh read on
    # every call costs 50 KB per inference.
    _INFERENCE_CHECK_MEMO_TTL_S = 300.0

    # Durable per-request record written alongside that request's data.
    # ``$HOME`` is per-app, not per-replica, so these outlive the replica
    # that wrote them and ``_recover_infer_jobs`` rebuilds the in-memory
    # registry from them at startup. Without this, scaling the Entry tier
    # to zero and back discards results of inferences that already ran.
    #
    # This inherits the assumption above: a replica that comes back on a
    # different node must read what the previous one wrote, so the app's
    # HOME has to be on storage shared by every node the deployment can
    # land on. The entry→runtime input/output handoff already requires
    # that; recovery just makes the dependency outlive a single request.
    _JOB_FILE_NAME = "job.json"

    def __init__(
        self,
        runtime: RuntimeDeployment,
        cache_size_in_gb: float = 50.0,
    ) -> None:
        self.runtime = runtime

        # Set Hypha server and workspace
        self.server_url = "https://hypha.aicell.io"
        # No token is allowed: the client then connects anonymously and the
        # app runs in public read-only mode (search / RDF / validate / test /
        # infer on public models via inline ndarray or public-URL inputs). The
        # anonymous workspace is read-only, so ``get_upload_url`` and test-report
        # publishing are unavailable — see ``_async_init`` and ``get_upload_url``.
        self._hypha_token = os.getenv("HYPHA_TOKEN") or None

        # Conda env cache soft ceiling
        raw = os.getenv("CONDA_ENV_CACHE_MAX_GB", str(self._CONDA_ENV_CACHE_MIN_GB))
        try:
            configured = float(raw)
        except ValueError as exc:
            raise RuntimeError(
                f"CONDA_ENV_CACHE_MAX_GB must be a number, got {raw!r}"
            ) from exc
        if configured < self._CONDA_ENV_CACHE_MIN_GB:
            raise RuntimeError(
                f"CONDA_ENV_CACHE_MAX_GB={configured} is below the minimum "
                f"of {self._CONDA_ENV_CACHE_MIN_GB} GB — a single model with 3 "
                f"framework-family envs (torch, onnx, tensorflow) at ~10 GB "
                f"apiece would evict envs it itself needs."
            )
        self._conda_env_cache_max_gb = configured
        raw = os.getenv("CONDA_ENV_MAX_GB", str(self._conda_env_max_gb))
        try:
            self._conda_env_max_gb = float(raw)
        except ValueError as exc:
            raise RuntimeError(
                f"CONDA_ENV_MAX_GB must be a number, got {raw!r}"
            ) from exc

        # Serializes ``mamba env create`` so only one custom-env test
        # can be building conda envs at a time on THIS replica. Two
        # concurrent solves would compete for memory + fight over
        # mamba's package cache locks. Cache-hit path
        # (all envs already exist) is fast; the lock is uncontended
        # in the common case.
        self._env_build_lock = asyncio.Lock()

        # Refcount of conda envs currently needed by a live test (env name →
        # number of in-flight tests using it). Env-build (this replica,
        # ``_env_build_lock``) is decoupled from the GPU run (RuntimeDeployment
        # ``_gpu_lock``), so a second test's prebuild could otherwise evict an
        # env the first test is still running against. Eviction + the weekly
        # sweep read this under ``_env_build_lock`` and never remove an env
        # with a positive count.
        self._env_inuse: Dict[str, int] = {}

        # Async test-run registry. Every ``test()`` call schedules a
        # background job keyed by an opaque run id (``tj-<hex12>``);
        # values track state, step timestamps and (on completion) the
        # test report. Purely in-memory per replica; runs from a killed
        # replica just disappear and ``get_test_status`` raises
        # KeyError for them.
        self._test_jobs: Dict[str, dict] = {}
        self._test_jobs_ttl_sec: int = 24 * 3600

        # Async infer-request registry — same shape as ``_test_jobs``.
        # Keyed by opaque request id (``ij-<hex12>``); each value
        # tracks state, step timestamps and (once completed) the
        # in-memory result cached after its first successful poll.
        # Unlike ``_test_jobs`` this one is only a cache: every record is
        # mirrored to ``<request_id>/job.json`` on the app's shared HOME
        # and rebuilt from there in ``_async_init``, so a replica
        # replacement (autoscaling to zero and back) does not lose it.
        self._infer_jobs: Dict[str, dict] = {}
        # Filled in ``_async_init`` — HOME isn't guaranteed to be the
        # final PVC path until then.
        self._inference_dir: Optional[Path] = None
        # Same: the file holding what this runner has learned it cannot serve.
        # ``None`` until ``_async_init``, and every reader treats ``None`` as
        # "nothing recorded" so an un-inited replica queues work as before.
        self._unservable_path: Optional[Path] = None
        # Per-replica memo of the published reports' default-environment
        # ``inference_check``: ``{alias: (monotonic_expiry, check | None)}``.
        # In memory on purpose — it is a cache of a public file, so losing it
        # on a replica swap costs one re-fetch.
        self._inference_check_memo: Dict[str, tuple] = {}
        # Per-report-artifact locks serialize concurrent uploads to the
        # same ``test-report-<model>`` artifact (a published and a staged
        # test of one model would otherwise race on its single staging area).
        self._report_locks: Dict[str, asyncio.Lock] = {}
        # Both set in ``_async_init`` once the connected identity is known.
        self._test_reports_writable: bool = False
        self._is_anonymous: bool = False

        # Replica identifier for logging.
        try:
            from ray import serve as _serve

            _ctx = _serve.get_replica_context()
            self.replica_id = _ctx.replica_tag
        except Exception:
            self.replica_id = "unknown"

        # Set up model cache
        self.model_cache = ModelCache(
            cache_size_in_gb=cache_size_in_gb,
            replica_id=self.replica_id,
        )

        logger.info(
            f"🚀 {self.__class__.__name__} initialized with models directory: "
            f"{self.model_cache.cache_dir} (cache_size={self.model_cache.cache_size_bytes / (1024*1024*1024):.3f} GB)"
        )
        logger.info(
            f"🐍 Conda env cache: max {self._conda_env_cache_max_gb:.0f} GB, "
            f"age sweep every {self._CONDA_ENV_MAX_AGE_DAYS} days"
        )

    # === BioEngine App Method - will be called when the deployment is started ===

    @bioengine.async_init
    async def _async_init(self) -> None:
        connect_config = {"server_url": self.server_url}
        if self._hypha_token:
            connect_config["token"] = self._hypha_token
        self.hypha_client = await connect_to_server(connect_config)
        # Both handles are resolved once here and cached for the replica's whole
        # life. A proxy pinned to a client id the server later forgets is not
        # `None`, so `_health` below (which pings `hypha_client`, not these)
        # keeps reporting healthy while every call hangs to its method timeout.
        #
        # `repeatable` names only the methods that are safe to re-send after a
        # call that MAY already have landed; a failure that provably never left
        # the process is replayed for every method whether or not it is named.
        # So the staged-write sequence (`edit`/`create`/`commit`/`remove_file`,
        # used around :3092-3143) still gets the hang fixed by being unnamed,
        # and gives up only the retry on an ambiguous failure — which is
        # today's behaviour.
        #
        # `put_file` is excluded here even though it IS named for s3-storage
        # below: against the artifact manager it writes, while against s3 it
        # only mints a presigned URL. The worker draws the same line for the
        # same service (`_RETRY_SAFE_READS` in `bioengine/apps/manager.py`).
        #
        # One known difference from that worker-side wrapper: it suppresses the
        # view count on a retried read, this one does not, so a re-sent `read`
        # or `list` counts the artifact view twice.
        self.artifact_manager = await bioengine.reconnecting_service(
            self.hypha_client,
            "public/artifact-manager",
            repeatable=("read", "list", "list_files", "get_file"),
            logger=logger,
        )
        self.s3_controller = await bioengine.reconnecting_service(
            self.hypha_client,
            "public/s3-storage",
            repeatable=("put_file", "get_file"),
            logger=logger,
        )
        logger.info(f"Connected to Hypha Server at {self.server_url}")

        # Per-request scratch directory on the shared PVC. Any request dir
        # found here was written by a replica that is gone, so its records
        # are adopted into this replica's registry rather than reaped.
        self._inference_dir = Path(os.environ["HOME"]) / self._INFERENCE_DIR_NAME
        self._inference_dir.mkdir(parents=True, exist_ok=True)
        self._board = Board(Path(os.environ["HOME"]) / self._PARTS_DIR_NAME)
        self._calls = Calls()
        self._unservable_path = Path(os.environ["HOME"]) / self._UNSERVABLE_FILE_NAME
        await asyncio.to_thread(self._recover_infer_jobs)

        # Reports are published under the app's own token. Publishing
        # requires that token to carry at least read-write scope on the
        # test-reports workspace (``rw`` or ``a``); ``r`` or absent means
        # no publish. The startup app gets the bioimage-io workspace token
        # injected; manual deploys must pass it via ``--hypha-token``.
        # Otherwise reports are cached + returned only.
        user = dict(self.hypha_client.config.user or {})
        self._is_anonymous = bool(user.get("is_anonymous"))
        scope = dict(user.get("scope") or {})
        workspace_perms = dict(scope.get("workspaces") or {})
        token_permission = workspace_perms.get(self._TEST_REPORTS_WORKSPACE)
        self._test_reports_writable = token_permission in ("rw", "a")
        limits = await asyncio.to_thread(self._limits_in_force)
        for part, state in limits.items():
            if state != "in force":
                logger.warning(
                    f"⚠️ No limits for models here ({part}): {state}. Only models "
                    "named in MODELS_WITHOUT_LIMITS are accepted for it."
                )
        if self._is_anonymous:
            logger.warning(
                "⚠️ No HYPHA_TOKEN — connected anonymously in PUBLIC READ-ONLY "
                "mode. Search / RDF / validate / test / infer on public models "
                "work with inline ndarray or public-URL inputs, but get_upload_url "
                "(S3 upload) and test-report publishing are unavailable. Redeploy "
                "with --hypha-token for full functionality."
            )
        elif self._test_reports_writable:
            logger.info(
                f"📤 Test reports will be published to '{self._TEST_REPORTS_COLLECTION}'."
            )
        else:
            logger.warning(
                f"⚠️ App token lacks read-write scope on workspace "
                f"'{self._TEST_REPORTS_WORKSPACE}' (permission={token_permission!r}) — "
                f"test reports will be cached and returned but NOT published to "
                f"'{self._TEST_REPORTS_COLLECTION}'."
            )

    # === Ray Serve Health Check Method - will be called periodically to check the health of the deployment ===

    @bioengine.health_check
    async def _health_check(self) -> None:
        # Hypha connectivity: a failure here means we cannot serve at all.
        await self.hypha_client.echo("ping")

    # === Internal Helper Methods ===

    def _get_bioimageio_versions(self) -> Dict[str, str]:
        """
        Return the identities the test cache invalidates on: the installed
        ``bioimageio.core`` and ``bioimageio.spec`` versions.

        The bioengine version and the model-runner artifact version are
        deliberately NOT invalidation keys — a framework or runner upgrade
        should reuse an otherwise-current report. Both are still recorded in
        ``test_report['env']`` (see ``_stamp_runtime_versions_in_test_env``).
        """
        from importlib.metadata import PackageNotFoundError, version

        package_names = ["bioimageio.core", "bioimageio.spec"]
        versions: Dict[str, str] = {}

        for package_name in package_names:
            try:
                versions[package_name] = version(package_name)
            except PackageNotFoundError:
                versions[package_name] = "not-installed"

        logger.debug(f"📦 Bioimage.io package versions: {versions}")
        return versions

    def _report_is_current(
        self,
        report: dict,
        package,
        current_versions: Dict[str, str],
        custom_environment: bool,
    ) -> bool:
        """Whether ``report`` can be reused instead of re-running the test.

        A report is current when it ran in the requested environment mode,
        the model files have not changed since it was produced (same
        ``latest_remote_modified``) and every tracked runtime package matches
        the installed version. Same criteria used for the on-disk
        ``.test_cache.json`` and the collection fallback.

        ``custom_environment`` must be the *effective* mode (after the
        no-``environment.yaml`` downgrade in ``_execute_test``), not the raw
        request — otherwise a downgraded custom request would never match its
        own standard report. Reports written before ``test_environment``
        existed are treated as standard.
        """
        requested = "custom" if custom_environment else "standard"
        if report.get("test_environment", "standard") != requested:
            return False
        if report.get("latest_remote_modified") != package.latest_remote_modified:
            return False
        report_versions = {
            str(row[0]): str(row[1])
            for row in report.get("env", [])
            if isinstance(row, (list, tuple))
            and len(row) >= 2
            and str(row[0]) in current_versions
        }
        return all(
            report_versions.get(name) == installed
            for name, installed in current_versions.items()
        )

    def _stamp_runtime_versions_in_test_env(
        self, test_report: dict, current_versions: Dict[str, str]
    ) -> dict:
        """Upsert runtime-identity rows in ``test_report['env']``.

        Records the ``bioimageio.core``/``.spec`` the RuntimeApp
        orchestrated the test under (``current_versions``), plus the
        bioengine and model-runner versions the report was produced under.

        ``bioimageio.core``/``.spec`` are the cache-invalidation keys and
        the versions the frontend renders. Upstream stamps ``env`` from the
        orchestrating interpreter, so a standard-env run already carries
        both; but an ``as-described`` custom-env run drops the
        ``bioimageio.core`` row (the outer summary is built by
        ``build_description`` and only merges ``details`` back from the
        in-env subprocess) and reports only the orchestrator's
        ``bioimageio.spec``. Backfill both here from the installed versions
        so every report — standard or custom — is keyed and displayed
        identically. bioengine and model-runner are NOT cache-invalidation
        keys; they are stamped for downstream consumers (e.g. bioimage.io
        CI) that read them from the published report.
        """
        rows = [
            ("bioimageio.core", current_versions.get("bioimageio.core", "unknown")),
            ("bioimageio.spec", current_versions.get("bioimageio.spec", "unknown")),
            ("bioengine", __version__),
            (
                "bioimage-io/model-runner",
                os.environ.get("HYPHA_ARTIFACT_VERSION", "unknown"),
            ),
            # Provenance, so a verdict is not mis-triaged as a runner
            # regression when another site disagrees. Read from the report body
            # rather than probed here, so the value survives caching.
            (
                "replica_accelerator",
                str(test_report.get("replica_accelerator") or "unknown"),
            ),
            ("worker", os.environ.get("BIOENGINE_WORKER_SERVICE_ID", "unknown")),
        ]

        env = test_report.get("env")
        if not isinstance(env, list):
            env = []
        else:
            env = list(env)

        for name, version_value in rows:
            row_index: Optional[int] = None
            for i, row in enumerate(env):
                if (
                    isinstance(row, (list, tuple))
                    and len(row) >= 1
                    and str(row[0]) == name
                ):
                    row_index = i
                    break

            new_row = [name, version_value, "", ""]
            if row_index is None:
                env.append(new_row)
            else:
                existing_row = env[row_index]
                if isinstance(existing_row, tuple):
                    existing_row = list(existing_row)
                while len(existing_row) < 4:
                    existing_row.append("")
                existing_row[1] = version_value
                env[row_index] = existing_row

        test_report["env"] = env
        return test_report

    # === Subprocess env hardening ===

    _SENSITIVE_ENV_NEEDLES = ("TOKEN", "SECRET", "PASSWORD", "CREDENTIAL", "API_KEY")

    def _safe_subprocess_env(self) -> Dict[str, str]:
        """Return ``os.environ`` minus obviously-sensitive entries.

        Test subprocesses (bioimageio CLI, mamba, the standard-env
        ``sys.executable -c`` wrapper) don't need the RuntimeDeployment's
        Hypha credentials. Denylist any env-var name containing
        ``TOKEN`` / ``SECRET`` / ``PASSWORD`` / ``CREDENTIAL`` /
        ``API_KEY`` — covers ``HYPHA_TOKEN``,
        ``BIOENGINE_ARTIFACT_TOKEN``, ``BIOIMAGE_IO_TOKEN``, and any
        generic cloud credentials leaking through. Everything else
        (``PATH``, ``HOME``, ``TMPDIR``, ``PYTHONPATH``, ``LANG``,
        ``CUDA_VISIBLE_DEVICES``, ``BIOENGINE_APP_DIR``,
        ``HYPHA_ARTIFACT_VERSION`` — anything the bioengine bootstrap
        or the bioimageio CLI needs to identify itself) is
        preserved.
        """
        return {
            k: v
            for k, v in os.environ.items()
            if not any(needle in k.upper() for needle in self._SENSITIVE_ENV_NEEDLES)
        }

    def _mamba_env_vars(self) -> Dict[str, str]:
        """Scrubbed env with mamba's env-prefix + package cache
        redirected to the replica's writable HOME.

        A conda implementation's default env prefix and package cache
        (``$CONDA_PREFIX/envs/``, ``~/.mamba/pkgs``)
        are not writable cross-replica inside the Ray worker pod. HOME is
        set by ``bioengine._app.replica_init`` to
        ``<app_dir>/home/`` on the app's PVC, which is
        cross-replica RWX under the bioengine layout, so envs built
        by EntryDeployment are visible to RuntimeDeployment on the same path.

        This used to cite ``/home/ray/anaconda3/envs/``, the
        ``rayproject/ray`` layout no image this repo builds has (myco #0527).
        """
        env_vars = self._safe_subprocess_env()
        mamba_root = self._conda_root_dir()
        (mamba_root / "envs").mkdir(parents=True, exist_ok=True)
        (mamba_root / "pkgs").mkdir(parents=True, exist_ok=True)
        env_vars["CONDA_ENVS_PATH"] = str(mamba_root / "envs")
        env_vars["CONDA_PKGS_DIRS"] = str(mamba_root / "pkgs")
        return env_vars

    # === Conda env pre-creation for custom_environment tests ===

    # === Conda env cache housekeeping (sweep + LRU eviction) ===

    def _conda_root_dir(self) -> Path:
        return Path(os.environ["HOME"]) / ".bioengine-conda"

    def _conda_envs_dir(self) -> Path:
        return self._conda_root_dir() / "envs"

    async def _du_bytes(self, *paths: Any, changing: bool = False) -> Optional[int]:
        """Compact wrapper around ``du -skc``, for all paths together.

        Walking a 10 GB tree with Python's ``rglob`` + ``stat`` takes
        several seconds; ``du`` finishes in ~100 ms. Returns ``None``
        when the size could not be measured — a fork failure, a
        non-zero ``du``, or unparseable output — so a caller cannot
        mistake "could not measure" for "empty". ``changing``: files may go while
        they are counted, as in a build, and the sum of the others is good enough.
        """
        try:
            proc = await asyncio.create_subprocess_exec(
                "du",
                "-skc",
                *map(str, paths),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                stdout, _ = await proc.communicate()
            finally:
                with contextlib.suppress(ProcessLookupError):  # cancelled: end it too
                    proc.kill()
            if proc.returncode != 0 and not changing:
                return None
            return int(stdout.decode().splitlines()[-1].split()[0]) * 1024
        except Exception:
            return None

    async def _mamba_clean(self, env_vars: Dict[str, str]) -> None:
        """Drop package tarballs and packages no env still links to.

        conda hardlinks package files from ``pkgs/`` into each env, so
        removing an env frees almost nothing until the now-unreferenced
        packages go too. Best-effort; never raises.

        A no-op when no conda implementation is installed: there is then no
        package cache to clean, and spawning a missing binary would only log a
        confusing ``FileNotFoundError`` from the housekeeping path (#0527).
        """
        conda_bin = resolve_conda_binary()
        if conda_bin is None:
            return
        try:
            proc = await asyncio.create_subprocess_exec(
                conda_bin,
                "clean",
                "--packages",
                "--tarballs",
                "--yes",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env_vars,
            )
            _, stderr = await proc.communicate()
            if proc.returncode != 0:
                logger.warning(
                    f"⚠️ Failed to clean the conda package cache: "
                    f"{stderr.decode(errors='replace').strip()[:300]}"
                )
        except Exception as e:
            logger.warning(f"⚠️ Failed to clean the conda package cache: {e}")

    async def _mamba_env_remove(self, env_name: str, env_vars: Dict[str, str]) -> None:
        """Remove an environment. Best-effort — logs warnings on failure but
        never raises, since the caller (sweep + LRU eviction) shouldn't fail the
        whole test call because one stale env couldn't be reaped.

        The files only, without conda: that would run the scripts that packages
        bring for their removal, with the rights of this process.
        """
        if self._env_is_ready(env_name) and env_name in self._inuse_env_names():
            return  # taken since it was chosen
        try:
            self._finished_mark(env_name).unlink(missing_ok=True)
            env_dir = self._conda_envs_dir() / env_name
            await asyncio.to_thread(shutil.rmtree, env_dir)
            logger.info(f"🧹 Removed conda env {env_name}")
        except FileNotFoundError:
            pass
        except OSError as e:
            logger.warning(f"⚠️ Could not remove conda env {env_name}: {e}")

    def _touch_env(self, env_name: str) -> None:
        """Bump the env directory's mtime so LRU tracks actual use
        (mamba's ``run -n <env>`` only reads, so mtime wouldn't
        move otherwise).
        """
        try:
            env_dir = self._conda_envs_dir() / env_name
            if env_dir.exists():
                os.utime(env_dir, None)
        except OSError as e:
            logger.debug(f"could not touch env {env_name}: {e}")

    def _acquire_inuse_envs(self, names: List[str]) -> None:
        """Mark envs as in use for the duration of a test. Call under
        ``_env_build_lock`` so eviction/sweep (which read the counter under
        the same lock) can never race an acquire.
        """
        for name in names:
            self._env_inuse[name] = self._env_inuse.get(name, 0) + 1

    def _release_inuse_envs(self, names: List[str]) -> None:
        """Release envs once a test no longer needs them. Synchronous (never
        awaits), so it can't interleave with a locked eviction read; no lock
        needed.
        """
        for name in names:
            remaining = self._env_inuse.get(name, 0) - 1
            if remaining > 0:
                self._env_inuse[name] = remaining
            else:
                self._env_inuse.pop(name, None)

    def _inuse_env_names(self) -> set:
        """Env names with a live test using them (positive refcount)."""
        used = {name for name, count in self._env_inuse.items() if count > 0}
        try:  # a model stays loaded after its last call, and its packages are read late
            loaded = self._board.read().values() if self._board else ()
        except OSError:
            loaded = ()
        for part in loaded:
            env = part.get("python_env") or ""
            if env.startswith(OWN_ENVIRONMENT):
                used.add(env[len(OWN_ENVIRONMENT) :])
        return used

    async def _sweep_old_envs_if_due(self, env_vars: Dict[str, str]) -> None:
        """Age-based sweep: at most once per ``_CONDA_ENV_MAX_AGE_DAYS``.

        Uses a ``.last-sweep`` marker file next to the envs dir.
        First call on a fresh replica also runs (marker missing).
        """
        marker = self._conda_envs_dir().parent / ".last-sweep"
        now = time.time()
        try:
            age_hours = (now - marker.stat().st_mtime) / 3600.0
        except FileNotFoundError:
            age_hours = float("inf")
        if age_hours < self._CONDA_ENV_MAX_AGE_DAYS * 24:
            return

        cutoff = now - self._CONDA_ENV_MAX_AGE_DAYS * 86400
        envs_dir = self._conda_envs_dir()
        if not envs_dir.exists():
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.touch()
            return

        in_use = self._inuse_env_names()
        candidates = []
        for entry in envs_dir.iterdir():
            if not entry.is_dir() or entry.name in in_use:
                continue
            try:
                if entry.stat().st_mtime < cutoff:
                    candidates.append(entry.name)
            except FileNotFoundError:
                continue
        if candidates:
            logger.info(
                f"🧹 Weekly conda env sweep: removing "
                f"{len(candidates)} env(s) older than "
                f"{self._CONDA_ENV_MAX_AGE_DAYS} days"
            )
            await asyncio.gather(
                *(self._mamba_env_remove(name, env_vars) for name in candidates)
            )
        # Unconditional: most orphaned packages belong to envs that were removed
        # long ago, so gating this on the sweep finding a candidate would leave
        # them stranded forever.
        await self._mamba_clean(env_vars)
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.touch()

    async def _evict_lru_if_over_budget(
        self,
        protected: List[str],
        env_vars: Dict[str, str],
    ) -> None:
        """LRU eviction: while the cache on disk exceeds
        ``_conda_env_cache_max_gb``, remove the least-recently-used
        env that isn't protected. Protected = ``protected`` (the envs the
        current test needs) plus every env a concurrently running test is
        using (``_inuse_env_names``), so a running test never loses its env.

        Adds up the sizes written at the builds. To measure the folder took 7
        minutes on the network disk of a cluster (47 GB, 2026-12-29).
        """
        envs_dir = self._conda_envs_dir()
        if not envs_dir.exists():
            return
        max_bytes = int(self._conda_env_cache_max_gb * 1024**3)
        cleaned = False
        # ``_mamba_env_remove`` is best-effort and never raises, so an env
        # that refuses to go must not be chosen again — the loop would
        # otherwise retry it forever.
        tried: set = set()

        while True:
            total = sum(
                self._env_size(entry.name)
                for entry in envs_dir.iterdir()
                if entry.is_dir()
            )
            if total <= max_bytes:
                return

            logger.info(
                f"🧹 Conda cache at {total / 1024**3:.1f} GB > "
                f"{self._conda_env_cache_max_gb:.0f} GB ceiling"
            )
            # Unreferenced packages cost nothing to lose, so reclaim them
            # before evicting an env somebody may want again.
            if not cleaned:
                cleaned = True
                await self._mamba_clean(env_vars)
                continue

            protected_set = set(protected) | self._inuse_env_names() | tried
            candidates = []
            for entry in envs_dir.iterdir():
                if not entry.is_dir() or entry.name in protected_set:
                    continue
                try:
                    candidates.append((entry.stat().st_mtime, entry.name))
                except FileNotFoundError:
                    continue
            if not candidates:
                logger.warning(
                    f"⚠️ Conda cache is {total / 1024**3:.1f} GB and no env is "
                    "still evictable — the rest are protected, in use, or "
                    "already failed to remove."
                )
                return

            _, victim = min(candidates)
            tried.add(victim)
            await self._mamba_env_remove(victim, env_vars)
            await self._mamba_clean(env_vars)

    # === Async test-job registry ===

    def _sweep_expired_test_jobs(self) -> None:
        """Drop finished jobs older than ``_test_jobs_ttl_sec``.

        Runs opportunistically on each new job creation — cheaper than a
        background task and good enough for a low-traffic registry.
        """
        now = time.time()
        expired = [
            jid
            for jid, j in self._test_jobs.items()
            if j.get("completed_at") is not None
            and (now - j["completed_at"]) > self._test_jobs_ttl_sec
        ]
        for jid in expired:
            self._test_jobs.pop(jid, None)

    def _new_test_job(self, model_id: str, custom_environment: bool) -> dict:
        """Create a job record and return it. Sweeps expired jobs on the
        way in.
        """
        self._sweep_expired_test_jobs()
        job_id = f"tj-{uuid.uuid4().hex[:12]}"
        now = time.time()
        job = {
            "job_id": job_id,
            "model_id": model_id,
            "custom_environment": custom_environment,
            # Step timestamps surfaced through the shared progress
            # schema. ``env_setup_ts`` only ever fires when
            # ``custom_environment=True``; the other two fire for every
            # run.
            "model_download_ts": None,
            "env_setup_ts": None,
            "running_ts": None,
            # Execution-start timestamps (position #0 reached), distinct
            # from the ``*_ts`` queue-entry marks above. ``env_started_ts``
            # is stamped when the env-build lock is acquired;
            # ``run_started_ts`` when the GPU run actually starts.
            "env_started_ts": None,
            "run_started_ts": None,
            "state": "queued",
            "started_at": now,
            "completed_at": None,
            # For a test run this holds the full test report on
            # success, ``{"error": str}`` on failure, or None while
            # still running.
            "result": None,
            # Background asyncio.Task handle, set right after the job is
            # created so ``cancel_request`` can cancel it. Never surfaced
            # in the progress dict.
            "_task": None,
        }
        self._test_jobs[job_id] = job
        return job

    def _update_test_job(
        self,
        job: dict,
        *,
        state: Optional[str] = None,
        result: Optional[dict] = None,
    ) -> None:
        """Idempotent state update. Stamps the matching step timestamp
        when transitioning into ``model_download`` / ``env_setup`` /
        ``running`` and records ``completed_at`` on terminal states.
        """
        if state is not None:
            job["state"] = state
            now = time.time()
            if state == "model_download" and job["model_download_ts"] is None:
                job["model_download_ts"] = now
            elif state == "env_setup" and job["env_setup_ts"] is None:
                job["env_setup_ts"] = now
            elif state == "running" and job["running_ts"] is None:
                job["running_ts"] = now
            if state in ("completed", "failed", "cancelled"):
                job["completed_at"] = now
        if result is not None:
            job["result"] = result

    def _env_queue_position(self, job: dict) -> Optional[int]:
        """0-based position in the env-build queue, or None when the job
        is not currently in the ``env_setup`` stage.

        The single ``_env_build_lock`` serializes conda-env prebuild across
        test runs, so this is a real FIFO queue: 0 = building now, N = N
        env-setup jobs ahead of this one. Rank by the BUILD signal
        (``env_started_ts``, stamped when the lock is acquired), NOT raw
        entry order (``env_setup_ts``): the asyncio lock isn't always
        granted in entry order, so the job actually building must be the
        one reported at position 0 — keeping the position consistent with
        the ``env_setup`` start timestamp (start set iff position 0).
        Tests and inferences wait in the same queue.
        """
        if job["state"] != "env_setup":
            return None
        # The job holding the build lock (env_started_ts set) is building
        # now → position 0. A still-waiting job counts the current builder
        # plus any earlier-queued waiter ahead of it.
        if job["env_started_ts"] is not None:
            return 0
        ts = job["env_setup_ts"]
        ahead = 0
        for other in (*self._test_jobs.values(), *self._infer_jobs.values()):
            if other["state"] != "env_setup":
                continue
            if other["env_started_ts"] is not None:
                ahead += 1  # the current builder
            elif (
                other["env_setup_ts"] is not None
                and ts is not None
                and other["env_setup_ts"] < ts
            ):
                ahead += 1  # an earlier-queued waiter
        return ahead

    def _run_queue_position(self, job: dict) -> Optional[int]:
        """0-based position in the combined test+infer GPU queue, or None
        when the job is not currently in the ``running`` stage.

        Position 0 means the job is actually executing on a GPU replica,
        identified by a live execution start (``run_started_ts`` — infer
        reads ``runtime_started_at`` from state.json, test lazy-stamps at
        the front of the queue). Test and infer share one ``_gpu_lock``
        per replica and the runtime autoscales to 2 replicas, so up to 2
        jobs execute at once and BOTH report 0 — that's why position is
        keyed on "is it running", not on dispatch rank. A job still waiting
        for a lock counts every executing job plus every earlier-dispatched
        waiter ahead of it (ordered by ``running_ts``), so the first waiter
        behind two busy replicas is #2. This keeps the invariant that a
        start timestamp exists iff position == 0.
        """
        if job["state"] != "running":
            return None
        if job["run_started_ts"] is not None:
            return 0
        ts = job["running_ts"]
        ahead = 0
        for registry in (self._test_jobs, self._infer_jobs):
            for other in registry.values():
                if other["state"] != "running":
                    continue
                if other["run_started_ts"] is not None:
                    ahead += 1  # actively executing on a replica, ahead of us
                elif (
                    other["running_ts"] is not None
                    and ts is not None
                    and other["running_ts"] < ts
                ):
                    ahead += 1  # dispatched before us, also waiting for a lock
        return ahead

    def _stage_timeline(self, job: dict) -> dict:
        """Per-stage ``{start, end[, queue_position]}`` timeline, shared by
        the test and infer progress dicts.

        Each stage's ``start`` is the *execution* start — the moment it
        reaches queue position #0 and actually begins (env-build lock
        acquired / GPU run started), not when it joined the queue. So
        ``start`` is None while a stage is still queued (position > 0), and
        set once it runs. A stage's ``end`` is the next stage's queue-entry
        mark, falling back to ``completed_at`` once terminal.
        ``model_download`` carries no ``queue_position`` — distinct models
        download concurrently, so it is never queued.
        """
        download_ts = job["model_download_ts"]
        env_entry_ts = job["env_setup_ts"]
        run_entry_ts = job["running_ts"]
        done_ts = job["completed_at"]
        run_start = job["run_started_ts"]
        if run_start is None and job["state"] in ("completed", "failed", "cancelled"):
            # A run that finished before any poll caught it at position #0
            # never got a live execution stamp; fall back to its GPU-queue
            # entry mark so a terminal stage still reports a start.
            run_start = run_entry_ts
        run_position = self._run_queue_position(job)
        waits = job["state"] == "running" and run_start is None
        waiting = {"others_first_max_s": LIMIT_S} if waits else {}
        return {
            "model_download": {
                "start": download_ts,
                "end": env_entry_ts or run_entry_ts or done_ts,
            },
            "env_setup": {
                "start": job["env_started_ts"],
                "end": run_entry_ts or done_ts,
                "queue_position": self._env_queue_position(job),
            },
            "run": {
                "start": run_start,
                "end": done_ts,
                "queue_position": run_position,
                **waiting,
            },
        }

    def _job_progress(self, job: dict) -> dict:
        """Return the progress dict for a test run.

        Schema is shared with ``_infer_job_progress`` so both endpoints
        speak the same shape — a monotonic timeline bracketed by
        ``submitted_at`` / ``completed_at``:

        * ``state`` — current job state (``queued``, ``model_download``,
          ``env_setup``, ``running``, ``completed``, ``failed``,
          ``cancelled``).
        * ``submitted_at`` — unix ts when the run was accepted (queued).
        * ``completed_at`` — unix ts when the run finished (result ready
          or failed), recorded server-side at completion so the elapsed
          time is accurate regardless of poll cadence; None until then.
        * ``result`` — the test report on success, ``{"error": str}``
          on failure, else None.
        * ``stages`` — per-stage ``{start, end[, queue_position]}`` map for
          model_download / env_setup / run. See ``_stage_timeline``.
        """
        # Lazy-stamp the run execution-start the first time this job is
        # observed at GPU-queue position #0. The test path has no runtime
        # state.json (infer reads ``runtime_started_at`` instead), so the
        # entry records the moment it sees the run reach the front. With 2
        # replicas this can only see the front runner: a second test running
        # concurrently on the other replica stays at #1 (no start) until the
        # first frees — invariant-preserving (no start above #0) but it
        # under-reports the rare co-running second test. Infer has a real
        # per-replica signal (state.json) and reports both at #0.
        if (
            job["run_started_ts"] is None
            and job["state"] == "running"
            and self._run_queue_position(job) == 0
        ):
            job["run_started_ts"] = time.time()
        return {
            "state": job["state"],
            "submitted_at": job["started_at"],
            "completed_at": job["completed_at"],
            "result": job["result"],
            "error": _error_of(job),
            "stages": self._stage_timeline(job),
        }

    # === Async infer-job registry ===

    def _sweep_expired_infer_jobs(self) -> None:
        """Drop finished infer jobs older than ``_INFER_JOBS_TTL_SEC``
        AND clean up any lingering on-disk request dir. Runs
        opportunistically on each new job creation.
        """
        now = time.time()
        expired = [
            rid
            for rid, j in self._infer_jobs.items()
            if j.get("completed_at") is not None
            and (now - j["completed_at"]) > self._INFER_JOBS_TTL_SEC
        ]
        for rid in expired:
            self._infer_jobs.pop(rid, None)
            if self._inference_dir is not None:
                request_dir = self._inference_dir / rid
                try:
                    shutil.rmtree(request_dir, ignore_errors=True)
                except OSError:
                    pass

    def _blank_infer_job(
        self, request_id: str, model_id: str, return_download_url: bool
    ) -> dict:
        """An infer-job record in its initial state.

        Also the skeleton a persisted record is merged onto in
        ``_load_infer_job_file``, so every field a poll reads exists even
        if the file on disk predates it.
        """
        now = time.time()
        job = {
            "job_id": request_id,
            "model_id": model_id,
            "return_download_url": return_download_url,
            # The image came as an array, so the caller can take one too.
            "sent_as_array": False,
            # Step timestamps that surface in the progress dict.
            # ``env_setup`` is set for infer only with ``custom_environment``.
            "model_download_ts": None,
            "env_setup_ts": None,
            "running_ts": None,
            # Execution-start timestamps (position #0 reached).
            # ``run_started_ts`` is filled from the runtime's
            # ``runtime_started_at`` marker.
            "env_started_ts": None,
            "run_started_ts": None,
            "state": "queued",
            "started_at": now,
            "completed_at": None,
            # Holds the inference result dict on success or
            # ``{"error": str}`` on failure. Materialized from disk on
            # the FIRST successful poll after completion; subsequent
            # polls read this cached value until the job TTL sweeps it.
            "result": None,
            # Only meaningful once ``state == "completed"``: True once a
            # poll on THIS replica has read the outputs into ``result``.
            # Not persisted — a fresh replica re-reads them off disk.
            "_result_materialized": False,
            # A result of some MB is read again for each poll, not kept in memory:
            # jobs live for an hour.
            "_result_on_disk": False,
            # NOT underscore-prefixed, deliberately: ``_write_infer_job_file`` strips
            # every key starting with ``_``, and these two must SURVIVE a replica
            # replacement. The underscore marks per-replica state (``_task``,
            # ``_result_materialized``); these describe durable S3 objects. They do
            # not leak to callers because ``_infer_job_progress`` builds an explicit
            # dict rather than returning the record.
            # ``{output_key: s3 file_path}`` once the outputs have been
            # materialised as download URLs. Kept so a later poll can RE-MINT an
            # expired URL without re-uploading the array: minting is a pure
            # signature over a path (``_get_download_url``).
            "result_url_paths": None,
            # When the URLs currently in ``result`` were minted, so staleness is a
            # subtraction rather than a guess.
            "result_urls_minted_at": None,
            # Set ONLY when BOTH pre-checks were skipped because ``infer``'s
            # preflight could not read the RDF; ``None`` on every other path, and
            # ``_infer_job_progress`` omits the key entirely when it is falsy, so a
            # normal poll's payload is byte-identical to before.
            #
            # NOT underscore-prefixed, for the reason given above: it must SURVIVE a
            # replica replacement. The caller polling after a replacement is exactly
            # the caller who needs to know their job was never checked.
            "checks_skipped": None,
            # Background asyncio.Task handle for ``cancel_request``. Never
            # surfaced in the progress dict.
            "_task": None,
        }
        return job

    def _new_infer_job(self, model_id: str, return_download_url: bool) -> dict:
        """Create an infer-job record, register it and return it. Sweeps
        expired jobs on the way in.
        """
        self._sweep_expired_infer_jobs()
        request_id = f"ij-{uuid.uuid4().hex[:12]}"
        job = self._blank_infer_job(request_id, model_id, return_download_url)
        self._infer_jobs[request_id] = job
        return job

    def _write_infer_job_file(self, job: dict) -> None:
        """Mirror ``job`` to ``<request_id>/job.json``, atomically via
        rename so a concurrent recovery never reads a half-written file.

        ``result`` is written only when it is JSON-safe — an error dict or
        the presigned-URL form. An ndarray result is not duplicated here:
        it already exists as ``output/*.npy``, which the next poll on a
        fresh replica re-materializes.
        """
        request_dir = self._inference_dir / job["job_id"]
        request_dir.mkdir(parents=True, exist_ok=True)
        record = {k: v for k, v in job.items() if not k.startswith("_")}
        result = record.get("result")
        if not (
            isinstance(result, dict)
            and all(isinstance(v, str) for v in result.values())
        ):
            record["result"] = None
        tmp = request_dir / f"{self._JOB_FILE_NAME}.tmp"
        tmp.write_text(json.dumps(record))
        tmp.replace(request_dir / self._JOB_FILE_NAME)

    async def _persist_infer_job(self, job: dict) -> None:
        """``_write_infer_job_file`` off the event loop, best-effort.

        A record that cannot be written costs durability, not the
        inference — the in-memory registry still serves this replica.
        """
        if self._inference_dir is None:
            return
        try:
            await asyncio.to_thread(self._write_infer_job_file, job)
        except OSError as e:
            logger.warning(
                f"⚠️ Could not persist the record for request "
                f"{job['job_id']!r}: {e} — it will not survive a replica "
                f"replacement."
            )

    def _load_infer_job_file(self, request_dir: Path) -> Optional[dict]:
        """Parse ``<request_dir>/job.json`` into a job record, or None if
        there is no readable record for this directory.
        """
        try:
            record = json.loads((request_dir / self._JOB_FILE_NAME).read_text())
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(record, dict) or record.get("job_id") != request_dir.name:
            return None
        job = self._blank_infer_job(
            request_dir.name,
            str(record.get("model_id", "unknown")),
            bool(record.get("return_download_url")),
        )
        for key in job:
            if not key.startswith("_") and key in record:
                job[key] = record[key]
        # A persisted result is the whole result; an absent one means the
        # outputs are still on disk and the next poll must read them.
        job["_result_materialized"] = job["result"] is not None
        return job

    def _adopt_unfinished_infer_job(self, job: dict, request_dir: Path) -> None:
        """Give a terminal state to a request whose driver task died with
        its replica, and persist it.

        If the runtime recorded ``runtime_completed_at`` and left outputs
        behind, the inference itself succeeded and only the bookkeeping
        was lost — adopt it as ``completed`` so the next poll materializes
        those outputs. Otherwise nothing is collectable and the caller is
        owed an error rather than a request that never leaves ``running``.
        """
        try:
            state = json.loads((request_dir / "state.json").read_text())
            runtime_completed_at = state.get("runtime_completed_at")
        except (OSError, json.JSONDecodeError, AttributeError):
            runtime_completed_at = None
        output_dir = request_dir / "output"
        try:
            has_outputs = any(p.suffix == ".npy" for p in output_dir.iterdir())
        except OSError:
            has_outputs = False

        if runtime_completed_at is not None and has_outputs:
            job["state"] = "completed"
            job["completed_at"] = float(runtime_completed_at)
            job["result"] = None
        else:
            job["state"] = "failed"
            job["completed_at"] = time.time()
            job["result"] = {
                "error": (
                    f"The Entry replica running request {job['job_id']!r} was "
                    f"replaced before the inference finished, so it cannot be "
                    f"resumed. Resubmit via infer()."
                )
            }
            shutil.rmtree(request_dir / "input", ignore_errors=True)
            shutil.rmtree(output_dir, ignore_errors=True)
        self._write_infer_job_file(job)

    def _recover_infer_jobs(self) -> None:
        """Rebuild ``_infer_jobs`` from the ``job.json`` files a previous
        replica left on the shared HOME. Called once from ``_async_init``.

        The Entry tier runs a single replica, so every request dir present
        at startup belongs to a replica that is gone and nothing in flight
        can be resumed — ``_adopt_unfinished_infer_job`` closes those out.
        Records past the TTL and dirs with no readable record are removed.
        """
        now = time.time()
        recovered = 0
        discarded = 0
        try:
            request_dirs = sorted(
                p for p in self._inference_dir.iterdir() if p.is_dir()
            )
        except OSError:
            return

        for request_dir in request_dirs:
            job = self._load_infer_job_file(request_dir)
            if job is None:
                shutil.rmtree(request_dir, ignore_errors=True)
                discarded += 1
                continue
            if job["state"] not in ("completed", "failed", "cancelled"):
                self._adopt_unfinished_infer_job(job, request_dir)
            completed_at = job["completed_at"]
            if completed_at is None or (now - completed_at) > self._INFER_JOBS_TTL_SEC:
                shutil.rmtree(request_dir, ignore_errors=True)
                discarded += 1
                continue
            self._infer_jobs[job["job_id"]] = job
            recovered += 1

        if recovered or discarded:
            logger.info(
                f"♻️ Recovered {recovered} inference request(s) from a previous "
                f"replica, discarded {discarded} expired or unreadable one(s)."
            )

    def _update_infer_job(
        self,
        job: dict,
        *,
        state: Optional[str] = None,
        result: Optional[dict] = None,
    ) -> None:
        """Idempotent state update for infer jobs — same semantics as
        ``_update_test_job`` (auto-stamp step timestamps, set
        ``completed_at`` on terminal states).

        In-memory only; the caller persists with ``_persist_infer_job``.
        """
        if state is not None:
            job["state"] = state
            now = time.time()
            if state == "model_download" and job["model_download_ts"] is None:
                job["model_download_ts"] = now
            elif state == "env_setup" and job["env_setup_ts"] is None:
                job["env_setup_ts"] = now
            elif state == "running" and job["running_ts"] is None:
                job["running_ts"] = now
            if state in ("completed", "failed", "cancelled"):
                job["completed_at"] = now
        if result is not None:
            job["result"] = result

    def _read_runtime_state_file(self, request_id: str) -> Optional[dict]:
        """Read ``<request_id>/state.json`` and return the parsed dict,
        or None if the file doesn't exist yet.

        Runtime writes ``state.json`` three times, and which keys are present
        is itself the signal:

        * ``runtime_received_at`` only — a replica has the request but has not
          started it (building a venv, or queued on ``_gpu_lock``). Written
          before any slow work, so its ABSENCE means the request is still at
          the router and no replica has touched it.
        * plus ``runtime_started_at`` — the GPU lock is held and work has begun.
          Entry uses this to refine the reported ``running`` timestamp to the
          moment GPU work actually started.
        * plus ``runtime_completed_at`` — outputs are written.
        """
        if self._inference_dir is None:
            return None
        state_file = self._inference_dir / request_id / "state.json"
        try:
            content = state_file.read_text()
        except (FileNotFoundError, IsADirectoryError):
            return None
        except OSError as e:
            logger.debug(f"Could not read state.json for {request_id}: {e}")
            return None
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            # Runtime writes atomically via rename, so a torn read is
            # only possible between .tmp creation and rename. Treat as
            # "not ready yet" — next poll will succeed.
            return None

    def _infer_job_progress(self, job: dict) -> dict:
        """Return the progress dict for an infer request.

        Same schema as ``_job_progress`` (test): ``state`` plus a monotonic
        timeline bracketed by ``submitted_at`` / ``completed_at`` and the
        per-stage ``stages`` map. ``env_setup`` is None without
        ``custom_environment``.
        """
        # Fill the run execution-start from ``state.json`` on the shared
        # PVC. Once the runtime has acquired ``_gpu_lock`` for this request
        # it writes ``runtime_started_at`` — the true "start of GPU work",
        # kept distinct from ``running_ts`` (the dispatch mark used for
        # queue ordering).
        if job["run_started_ts"] is None and job["state"] not in (
            "queued",
            "model_download",
            "completed",
            "failed",
            "cancelled",
        ):
            state_file = self._read_runtime_state_file(job["job_id"])
            if state_file and "runtime_started_at" in state_file:
                job["run_started_ts"] = float(state_file["runtime_started_at"])

        # Fallback: a fast infer can finish (and have its request dir swept)
        # before a poll catches ``runtime_started_at`` in state.json, leaving
        # a position-0 (executing) job with no start. Lazy-stamp it the first
        # time it's observed at the front of the GPU queue — mirrors the test
        # path (``_job_progress``) so a running job always carries a start and
        # a queued one (position > 0) never does. Not while a replica has it and says
        # that it has not started: the GPU may wait for the caller of its loaded model.
        if (
            job["run_started_ts"] is None
            and job["state"] == "running"
            and self._run_queue_position(job) == 0
            and self._runtime_phase(job["job_id"]) != "received"
        ):
            job["run_started_ts"] = time.time()

        progress = {
            "state": job["state"],
            "submitted_at": job["started_at"],
            "completed_at": job["completed_at"],
            "result": job["result"],
            "error": _error_of(job),
            "stages": self._stage_timeline(job),
        }
        # TOP LEVEL, and only when something actually WAS skipped.
        #
        # Never inside ``result``: ``result`` is the model's own output (or an
        # ``{"error": str}`` dict), and a caller unpacking it by output-tensor name
        # must not meet a field describing the REQUEST. Omitted rather than set to
        # None so the overwhelmingly common payload is unchanged and a caller can
        # test presence rather than value. ``.get`` because a job record persisted
        # before this field existed is merged onto the skeleton on recovery.
        if job.get("checks_skipped"):
            progress["checks_skipped"] = job["checks_skipped"]
        return progress

    # === Conda env name computation (matches bioimageio.core) ===

    def _compute_conda_env_name(self, wf, model: str) -> tuple:
        """Return ``(env_name, encoded_yaml)`` for a weight-format entry.

        This is a MECHANICAL REPRODUCTION of the env-name algorithm inline
        in ``bioimageio.core 0.10.4`` at
        ``src/bioimageio/core/_resource_tests.py:425-435``:

            conda_env = get_conda_env(entry=wf)
            conda_env.name = None
            dumped_env = conda_env.model_dump(mode="json", exclude_none=True)
            env_io = StringIO()
            write_yaml(dumped_env, file=env_io)
            encoded_env = env_io.getvalue().encode()
            env_name = hashlib.sha256(encoded_env).hexdigest()

        Bit-identical hashes are load-bearing: the whole point of
        pre-building envs on EntryDeployment is that ``test_description``
        on RuntimeDeployment finds an env with the SAME name and skips its
        own ``mamba env create`` step. If any of the four upstream
        primitives changes (a new pydantic dump mode, a different YAML
        flow style, added metadata fields), the two silently diverge
        and every custom-env test starts paying the cold-build cost
        again. This function is the anchor — if hashes stop matching,
        this is the file to update.

        Reuses the helpers ``bioimageio.spec`` exports:
        ``get_conda_env``, ``write_yaml``, ``BioimageioCondaEnv``. The
        hash calculation itself has no upstream export — it is inline
        in ``_test_in_env`` — hence this local helper.

        ``pin_bioimageio_conda_env`` pins ``bioimageio.core``/``.spec`` to
        the installed versions; the RuntimeApp applies the identical pin
        (by wrapping ``get_conda_env``) before the same hash, so both sides
        still agree and the pre-built env is reused.
        """
        from io import StringIO
        import hashlib

        from bioimageio.spec import get_conda_env
        from bioimageio.spec._internal.io_utils import write_yaml

        versions = self._get_bioimageio_versions()
        conda_env = pin_bioimageio_conda_env(
            get_conda_env(entry=wf),
            versions["bioimageio.core"],
            versions["bioimageio.spec"],
            model=model,
        )
        conda_env.name = None
        dumped_env = conda_env.model_dump(mode="json", exclude_none=True)
        buf = StringIO()
        write_yaml(dumped_env, file=buf)
        encoded = buf.getvalue().encode()
        env_name = hashlib.sha256(encoded).hexdigest()
        return env_name, encoded

    # === Conda env pre-creation for custom_environment tests ===

    @staticmethod
    def _model_declares_custom_env(rdf_path: str) -> bool:
        """Whether the model declares its own environment —
        :func:`runtime.model_declares_own_environment`, kept under this name
        because that is what the conda pre-build call sites read.

        **Delegation, not a copy.** The same question is asked in three places
        — this pre-build decision, the ``declares_own_environment`` field every
        test report now carries, and the ``infer`` refusal that tells a user
        their model declares an environment this runner does not serve in — and
        a refusal is entitled to make that claim only if all three answer it
        identically. Two implementations of a predicate a public error message
        quotes is how the report came to assert something it had not checked
        in a public error message.
        """
        return model_declares_own_environment(rdf_path)

    async def _prebuild_conda_envs(
        self,
        rdf_path: str,
        model_id: str,
        job: Optional[dict] = None,
        only: Optional[str] = None,
    ) -> List[str]:
        """CPU-side, non-blocking pre-creation of every conda env the
        model needs for ``custom_environment=True`` tests.

        Returns the env names this test needs, each marked in use so
        eviction/sweep won't reap them. The caller MUST pass the returned
        list to ``_release_inuse_envs`` once ``runtime.test`` returns.

        ``only`` one weight format: an inference runs one, a test all of them.

        Runs entirely on this EntryDeployment replica (no GPU held). Loads
        the model description, walks the present weight formats,
        computes each weight format's ``BioimageioCondaEnv`` spec
        via ``bioimageio.spec.get_conda_env``, and hashes the dumped
        YAML with SHA256 — matching ``bioimageio.core 0.10.4``'s
        env-name algorithm exactly so the pre-created envs are the
        same names ``test_description`` looks for on the RuntimeDeployment
        side.

        Each ``mamba env create`` is spawned via
        ``asyncio.create_subprocess_exec`` — a real async subprocess
        awaited through the event loop, so this call NEVER blocks
        the loop, no matter how long mamba takes. Multiple weight
        formats' envs build **concurrently** via ``asyncio.gather``
        rather than sequentially — a model with pytorch+onnx envs
        finishes in one env's wall-clock time, not two.

        Existence check runs first (also parallel) so already-cached
        envs on the PVC are skipped instantly — first call to a
        given model is slow, subsequent calls are near-free.
        """
        from bioimageio.spec import load_description

        # Load description off-loop — file I/O + validation.
        descr = await asyncio.to_thread(load_description, rdf_path)

        # Enumerate present weight formats. Skip ``tensorflow_js``
        # because ``bioimageio.core`` explicitly rejects testing
        # it; skip anything the descr doesn't carry at all (v0.4
        # pydantic-v2 raises AttributeError on missing fields, so
        # guard with getattr default).
        weight_formats = [
            "pytorch_state_dict",
            "torchscript",
            "keras_hdf5",
            "onnx",
            "tensorflow_saved_model_bundle",
            "keras_v3",
        ]
        env_specs: List[tuple] = []  # (wf, env_name, encoded_yaml)
        # What the report says about each env: its name, whether its python
        # bound was capped, and (once it exists) the python it resolved to.
        env_meta: Dict[str, dict] = {}
        if job is not None:
            job["custom_env"] = env_meta
        for wf_name in weight_formats:
            wf = getattr(descr.weights, wf_name, None)
            if not wf or only not in (None, wf_name):
                continue
            env_name, encoded = self._compute_conda_env_name(
                wf, Path(rdf_path).resolve().parent.name
            )
            env_specs.append((wf_name, env_name, encoded))
            env_meta[wf_name] = {
                "env_name": env_name,
                "python_cap": self._python_cap_note(wf),
                "python": None,
            }

        if not env_specs:
            logger.info(f"🐍 No custom conda envs to prebuild for '{model_id}'.")
            return []

        env_vars = self._mamba_env_vars()
        needed_env_names = [name for _, name, _ in env_specs]

        # What is there is not kept waiting for the build of somebody else. No ``await``
        # between the look and the mark: a removal looks at the marks in the same way,
        # so it comes before both or after both.
        if all(self._env_is_ready(name) for name in needed_env_names):
            self._acquire_inuse_envs(needed_env_names)
            if job is not None and job["env_started_ts"] is None:
                job["env_started_ts"] = time.time()
            for name in needed_env_names:
                self._touch_env(name)
            for meta in env_meta.values():
                meta["python"] = self._env_python_version(meta["env_name"])
            logger.info(f"✅ The conda env(s) of '{model_id}' are there.")
            return needed_env_names

        # ``_env_build_lock`` serializes env-build across concurrent
        # ``test()`` and ``infer()`` calls on this Entry replica.
        async with self._env_build_lock:
            # Lock acquired ⇒ this job is now at env-queue position #0 and
            # the build actually begins; stamp the execution-start.
            if job is not None and job["env_started_ts"] is None:
                job["env_started_ts"] = time.time()

            logger.info(
                f"🐍 Prebuild: checking {len(env_specs)} conda env(s) for "
                f"'{model_id}' ({[wf for wf, _, _ in env_specs]})"
            )
            exists_results = await asyncio.gather(
                *(self._mamba_env_exists(name, env_vars) for _, name, _ in env_specs)
            )

            to_create = [
                (wf, name, enc)
                for (wf, name, enc), exists in zip(env_specs, exists_results)
                if not exists
            ]
            cached = [wf for (wf, _, _), e in zip(env_specs, exists_results) if e]
            if cached:
                logger.info(f"✅ Reusing cached conda env(s) for {cached}.")

            if to_create:
                # Make room only now: an environment that is there needs none. Those
                # of this model are marked as used first, so that neither step
                # removes one.
                for (_, name, _), exists in zip(env_specs, exists_results):
                    if exists:
                        self._touch_env(name)
                await self._sweep_old_envs_if_due(env_vars)
                await self._evict_lru_if_over_budget(needed_env_names, env_vars)
                logger.info(
                    f"🐍 Building {len(to_create)} missing conda env(s) concurrently: "
                    f"{[wf for wf, _, _ in to_create]}"
                )
                await asyncio.gather(
                    *(
                        self._mamba_env_create(name, enc, env_vars, wf=wf)
                        for wf, name, enc in to_create
                    )
                )
                logger.info(
                    f"✅ Prebuilt {len(to_create)} conda env(s) for '{model_id}'."
                )

            # Bump mtime on every env this test uses (cached or
            # just built) so subsequent LRU eviction treats them as
            # "recently used" — mamba's ``run -n <env>`` only reads,
            # so mtime wouldn't move otherwise.
            for name in needed_env_names:
                self._touch_env(name)
            for meta in env_meta.values():
                meta["python"] = self._env_python_version(meta["env_name"])

            # Mark in use before releasing the lock so a concurrent test's
            # eviction (which also holds the lock) can't reap these while the
            # GPU run below is using them. The caller MUST release via
            # ``_release_inuse_envs`` once ``runtime.test`` returns.
            self._acquire_inuse_envs(needed_env_names)

        return needed_env_names

    def _python_cap_note(self, wf) -> Optional[str]:
        """Whether ``pin_bioimageio_conda_env`` capped this env's python, in
        words for the report; ``None`` when the env bounds python itself or
        the declaration cannot be read."""
        try:
            from bioimageio.spec import get_conda_env

            deps = (
                get_conda_env(entry=wf)
                .model_dump(mode="python")
                .get("dependencies", [])
            )
            return cap_open_python([d for d in deps if not isinstance(d, dict)])[1]
        except Exception:
            return None

    def _env_python_version(self, env_name: str) -> Optional[str]:
        """The python version installed in a built env, read from its
        ``conda-meta`` record (no subprocess); ``None`` if not found."""
        try:
            meta = self._conda_envs_dir() / env_name / "conda-meta"
            for f in meta.glob("python-[0-9]*.json"):
                info = f.lstat()
                if stat.S_ISREG(info.st_mode) and info.st_size < 16 * 1024**2:
                    return json.loads(f.read_text()).get("version")
        except Exception:
            return None
        return None

    def _finished_mark(self, env_name: str) -> Path:
        """Exists once a build has succeeded. Beside the environment, where the
        build itself cannot write. An environment without it is built again,
        also one from before builds were limited to their own folder."""
        return self._conda_root_dir() / f".built-{env_name}"

    def _mark_env_complete(self, env_name: str, size: Optional[int] = None) -> None:
        self._finished_mark(env_name).write_text("" if size is None else str(size))

    def _env_size(self, env_name: str) -> int:
        """Bytes of an environment, as measured when it was built."""
        try:
            return int(self._finished_mark(env_name).read_text())
        except (OSError, ValueError):
            return self._CONDA_ENV_UNKNOWN_GB * 1024**3

    def _building_mark(self, env_name: str) -> Path:
        """Exists from before a build starts until it has finished.

        Beside the environments, not inside, where a package could remove it.
        What a cancelled build or a killed replica leaves can hold ``bioimageio`` and still lack the model's own packages, so without
        this it would pass for an environment from before the marker existed.
        """
        return self._conda_root_dir() / f".building-{env_name}"

    async def _mamba_env_exists(self, env_name: str, env_vars: Dict[str, str]) -> bool:
        """True only for a *complete* env, one whose build succeeded here.

        An interrupted ``mamba env create`` leaves a directory with a working
        ``python`` but no ``bioimageio``, and ``mamba run -n <env>`` only
        *prepends* the env to PATH, so the missing binary falls through to the
        serving runtime's ``bioimageio``: the model is silently tested against
        the wrong stack and still reported as ``test_environment=custom``.
        """
        return self._env_is_ready(env_name)

    def _env_is_ready(self, env_name: str) -> bool:
        return (
            self._finished_mark(env_name).exists()
            and not self._building_mark(env_name).exists()
            and (self._conda_envs_dir() / env_name).is_dir()
        )

    @staticmethod
    def _explain_env_create_failure(stderr_text: str) -> Optional[str]:
        """Say what a git credential prompt in a conda build actually proves.

        git only reaches this prompt after the remote answered with a 401, so
        the message names neither of the two causes that produce it.
        """
        import re

        match = re.search(r"could not read Username for '(https://[^'/]+)", stderr_text)
        if not match or "git clone" not in stderr_text:
            return None
        host = match.group(1).split("//", 1)[1]
        # Only github's /archive/<sha>.tar.gz shape is offered: gitlab, gitea
        # and bitbucket each differ, and none has appeared in an incident.
        suggestion = (
            f":\n    <package> @ https://{host}/<org>/<repo>/archive/"
            f"<sha>.tar.gz#sha256=<digest>"
            if host == "github.com"
            else "."
        )
        return (
            f"{host} answered but demanded credentials, and this worker has no "
            f"git credentials and cannot prompt for any, so a git dependency in "
            f"this environment could not be cloned. This happens when the "
            f"repository or one of its submodules is private or misspelled, or "
            f"when something on this network intercepts git-over-HTTPS. If the "
            f"repository is public, depend on a pinned source archive over "
            f"plain HTTPS instead, which needs no git transport{suggestion}"
        )

    @staticmethod
    def _split_pip(yaml_bytes: bytes) -> Tuple[bytes, List[str]]:
        """An environment file without its pip section, and that section's lines."""
        spec = yaml.safe_load(yaml_bytes) or {}
        pip_lines: List[str] = []
        rest = []
        for dep in spec.get("dependencies") or []:
            if isinstance(dep, dict) and "pip" in dep:
                pip_lines += [str(line) for line in dep["pip"] or []]
            else:
                rest.append(dep)
        # conda adds pip itself for a pip section; that section is gone now.
        names = [re.split(r"[\s=<>!~\[]", str(d).split("::")[-1])[0] for d in rest]
        if pip_lines and "pip" not in names:
            rest.append("pip")
        return yaml.safe_dump({**spec, "dependencies": rest}).encode(), pip_lines

    @staticmethod
    async def _run_build(
        cmd: List[str], env: Dict[str, str], too_large: Any = None
    ) -> Tuple[int, bytes]:
        """Run one step of a build: its exit code and the end of its stderr.

        ``too_large()`` ends when the build has to be stopped for its size.
        """
        with tempfile.TemporaryFile() as errors:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=errors,
                env=env,
                start_new_session=True,
            )
            late = b""
            waits = [asyncio.ensure_future(proc.wait())]
            if too_large:
                waits.append(asyncio.ensure_future(too_large()))
            try:
                done, _ = await asyncio.wait(
                    waits, timeout=LONGEST_RUN_S, return_when=asyncio.FIRST_COMPLETED
                )
                if not done:
                    late = b"\nThe build was stopped, it took more than an hour."
                elif waits[0] not in done:
                    await waits[1]  # its own error, if it has one
            finally:
                for wait in waits[1:]:
                    wait.cancel()
                # Also when the test is cancelled: end the build and everything
                # it started before its folder is removed. The mark of an
                # unfinished build stays, so the next test discards the
                # half-built environment.
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)
                await proc.wait()
            errors.seek(max(0, errors.seek(0, os.SEEK_END) - 4 * 1024**2))
            return proc.returncode, errors.read() + late

    async def _mamba_env_create(
        self,
        env_name: str,
        yaml_bytes: bytes,
        env_vars: Dict[str, str],
        wf: str = "",
    ) -> None:
        """Non-blocking ``mamba env create`` from encoded YAML bytes.

        Writes the env spec to a tempfile (mamba only accepts
        ``--file=<path>``, not stdin) and awaits the child. On non-zero
        exit, raises either a translated explanation or the last ~1 KB of
        the child's stderr.

        Raises a named error, rather than ``FileNotFoundError: 'mamba'`` from
        the spawn, when no conda implementation is installed (#0527).
        ``_execute_test`` refuses the whole call before reaching here; this
        keeps the precondition stated at the spawn site too.
        """

        conda_bin = resolve_conda_binary()
        if conda_bin is None:
            raise RuntimeError(
                f"cannot build the conda env for weight format {wf!r}: none of "
                f"{list(CONDA_IMPLEMENTATIONS)} is installed in this replica's "
                "image, so custom_environment=True cannot be served here"
            )

        building = self._building_mark(env_name)
        building.parent.mkdir(parents=True, exist_ok=True)
        building.touch()
        self._finished_mark(env_name).unlink(missing_ok=True)
        # Reached only when ``_mamba_env_exists`` said no, so any directory
        # still sitting here is a failed build — clear it so mamba starts
        # from scratch rather than layering onto a partial prefix.
        env_dir = self._conda_envs_dir() / env_name
        if env_dir.exists():
            logger.warning(
                f"🧹 Discarding incomplete conda env {env_name} before rebuild"
            )
            await self._mamba_env_remove(env_name, env_vars)

        logger.info(f"🐍 {conda_bin} env create ({wf!r}) → {env_name}")
        most = self._conda_env_max_gb * 1024**3
        grown: List[str] = []

        async def too_large() -> None:
            while not grown:
                await asyncio.sleep(self._CONDA_ENV_LOOK_S)
                if (await self._du_bytes(env_dir, changing=True) or 0) > most:
                    grown.append("environment")
                elif (
                    own
                    and (await self._du_bytes(own, changing=True) or 0)
                    > most * self._CONDA_BUILD_FACTOR
                ):
                    grown.append("build")
                elif own and (
                    shutil.disk_usage(own).free < self._CONDA_BUILD_LEAVES_GB * 1024**3
                ):
                    grown.append("disk")

        create = [conda_bin, "env", "create", "--yes", f"--name={env_name}"]
        ahead = await asyncio.to_thread(clock_ahead, building.parent)
        first, pip_lines = self._split_pip(yaml_bytes) if ahead > 1 else (b"", [])
        # In a thread: removing what a build left behind can take seconds.
        build = local_build_env(env_vars)
        build_env = await asyncio.to_thread(build.__enter__)
        own = None
        try:
            # One folder for all the build writes besides the environment.
            # The packages go there too, not to those of other builds:
            # installing one runs its code, and could change what the next
            # environment is made of. So an environment depends on nothing
            # but its description, and models with the same one can share it.
            own = await asyncio.to_thread(
                tempfile.mkdtemp, prefix="build-", dir=build_env.get("TMPDIR")
            )
            build_env = {
                **build_env,
                **{name: own for name in ("HOME", "TMPDIR", "TMP", "TEMP")},
                "CONDA_PKGS_DIRS": f"{own}/packages",
                "RES_OPTIONS": "use-vc",
            }
            # Ray's own modules. They do not belong into a model's environment,
            # and pip stops at a folder that it may not read.
            for name in ("PYTHONPATH", "VIRTUAL_ENV"):
                build_env.pop(name, None)
            cuda = await asyncio.to_thread(conda_cuda_version, conda_bin)
            if cuda:
                build_env["CONDA_OVERRIDE_CUDA"] = cuda
            env_dir.mkdir(parents=True, exist_ok=True)
            limited = limited_build(conda_bin, [env_dir, own])
            create = [*limited, *create]
            # In that folder, because mamba puts its list for pip beside it.
            spec = Path(own, "conda.yaml")
            await asyncio.to_thread(spec.write_bytes, first or yaml_bytes)
            create.append(f"--file={spec}")
            if not pip_lines:
                returncode, stderr = await self._run_build(create, build_env, too_large)
            else:
                # The file server's clock runs ahead, so the python that conda
                # has just installed is dated in the future, and a package that
                # pip compiles with meson refuses to build. So: conda's part,
                # then the dates, then pip's part, with the options that the
                # program would have used itself. Only conda upgrades (-U);
                # with mamba that would replace what its own part installed.
                logger.info(
                    f"🕒 Files here are dated {ahead:.0f} s ahead; building "
                    f"{env_name} in two steps."
                )
                pip_part = Path(own, "pip.txt")
                await asyncio.to_thread(pip_part.write_text, "\n".join(pip_lines))
                returncode, stderr = await self._run_build(create, build_env, too_large)
                if returncode == 0:
                    await asyncio.to_thread(date_back, env_dir)
                    returncode, stderr = await self._run_build(
                        limited
                        + [conda_bin, "run", "-n", env_name, "python", "-m", "pip"]
                        + ["install", "--no-input", "-r", str(pip_part)]
                        + (["-U"] if Path(conda_bin).name == "conda" else []),
                        build_env,
                        too_large,
                    )
        finally:
            if own:
                await asyncio.to_thread(shutil.rmtree, own, ignore_errors=True)
            await asyncio.to_thread(build.__exit__, None, None, None)
        size = None if grown or returncode != 0 else await self._du_bytes(env_dir)
        if (size or 0) > most:
            grown.append("environment")
        if grown:
            await self._mamba_env_remove(env_name, env_vars)
            limit = f"{self._conda_env_max_gb:g} GB"
            what = {
                "environment": f"is larger than {limit}",
                "build": "needs packages of more than "
                f"{self._conda_env_max_gb * self._CONDA_BUILD_FACTOR:g} GB for its build",
                "disk": "needs more room for its build than this server has now",
            }[grown[0]]
            raise EnvBuildError(
                f"The environment that the {wf!r} weights name {what}. The limit of "
                f"this server for one environment is {limit}. Its build was stopped, "
                "and nothing of it is kept.",
                weight_format=wf,
                env_name=env_name,
            )
        if returncode != 0:
            text = (stderr or b"").decode(errors="replace")
            # Match on the FULL stderr, not the tail below: a noisy build
            # pushes the git line out of the last kilobyte.
            explanation = self._explain_env_create_failure(text)
            raise EnvBuildError(
                f"mamba env create failed for weight format "
                f"{wf!r} (env {env_name}): {explanation or text[-1000:]}",
                weight_format=wf,
                env_name=env_name,
            )
        self._mark_env_complete(env_name, size)
        building.unlink(missing_ok=True)
        logger.info(f"✅ Built conda env for {wf!r}: {env_name}")

    # === Files that a description names elsewhere (package preparation) ===

    # The programs that load a model have no network connection, so every file
    # they need is fetched here first, and the local RDF is pointed at the copy.
    # That was so before for closed files on huggingface.co, with the read-only
    # token of this process, which the program never sees. Same shape as
    # ``_prebuild_conda_envs``: EntryDeployment prepares artifacts on the shared
    # PVC-backed HOME, the RuntimeDeployment subprocess consumes them.
    _HF_WEIGHTS_DIRNAME = ".hf_weights"
    # For one model, all such files together. The published ones name one file of
    # at most 1.2 GB.
    _LARGEST_DOWNLOAD = 20 * 1024**3
    _MOST_DOWNLOADS = 100

    @staticmethod
    def _sha256_file(path: Path) -> str:
        import hashlib

        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()

    @staticmethod
    async def _public_addresses(url: "httpx.URL") -> List[str]:
        return await public_addresses(url)

    async def _ask(
        self, client: "httpx.AsyncClient", url: "httpx.URL", headers: Dict[str, str]
    ) -> "httpx.Response":
        """Ask the address that was checked. With the name, the connection would
        look it up again, and its owner could answer with an inner one then. The
        server still gets the name, and its certificate has to be for it."""
        from urllib.request import getproxies, proxy_bypass

        proxies = getproxies()
        if (proxies.get("https") or proxies.get("all")) and not proxy_bypass(url.host):
            raise ValueError(
                "this server reaches the internet only through a proxy, which would "
                "look the name up again. Put the file into the model itself"
            )
        problem: Exception = ValueError("the name has no address")
        for number in await self._public_addresses(url):
            request = client.build_request(
                "GET",
                url.copy_with(host=number),
                headers={**headers, "Host": url.netloc.decode()},
                extensions={"sni_hostname": url.raw_host.decode()},
            )
            try:
                return await client.send(request, stream=True)
            except (httpx.ConnectError, httpx.ConnectTimeout) as e:
                problem = e
        raise problem

    def _too_large(self) -> str:
        most = self._LARGEST_DOWNLOAD
        most = f"{most / 1024**3:.0f} GB" if most >= 1024**3 else f"{most} bytes"
        return f"the files this model names by address have more than {most} together"

    async def _stream_download(self, url: str, dest: Path, left: int) -> None:
        """Stream a (potentially multi-GB) file to ``dest`` off the loop, unless it
        has more than ``left`` bytes.

        Never holds the whole body in memory — chunks are written through
        ``aiofiles`` so the event loop stays responsive during the download.
        """
        import aiofiles

        token = os.getenv("HF_READ_TOKEN")
        timeout = httpx.Timeout(60.0, connect=20.0, read=300.0)
        # With a transport of its own, the client uses no proxy.
        async with httpx.AsyncClient(
            timeout=timeout, transport=httpx.AsyncHTTPTransport(), headers=AS_IT_IS
        ) as client:
            next_url = httpx.URL(url)
            for _ in range(10):
                headers = {}
                if token and next_url.host == "huggingface.co":
                    headers["Authorization"] = f"Bearer {token}"
                resp = await self._ask(client, next_url, headers)
                try:
                    if resp.is_redirect:
                        next_url = next_url.join(resp.headers["location"])
                        continue
                    resp.raise_for_status()
                    if int(resp.headers.get("content-length", 0)) > left:
                        raise ValueError(self._too_large())
                    async with aiofiles.open(dest, "wb") as f:
                        async for chunk in resp.aiter_bytes(chunk_size=1024 * 1024):
                            left -= len(chunk)
                            if left < 0:
                                raise ValueError(self._too_large())
                            await f.write(chunk)
                    return
                finally:
                    await resp.aclose()
            raise ValueError("too many redirects")

    async def _ensure_file(
        self,
        url: str,
        local_path: Path,
        expected_sha: Optional[str],
        model_id: str,
        left: int,
    ) -> int:
        """``url`` at ``local_path``, with the sha256 that the description gives and
        at most ``left`` bytes. Returns its size."""
        if await asyncio.to_thread(local_path.exists):
            if (
                not expected_sha
                or await asyncio.to_thread(self._sha256_file, local_path)
                == expected_sha
            ):
                logger.info(f"✅ Reusing {local_path.name} for '{model_id}'")
                return local_path.stat().st_size
            await asyncio.to_thread(local_path.unlink, True)

        await asyncio.to_thread(
            lambda: local_path.parent.mkdir(parents=True, exist_ok=True)
        )
        tmp = local_path.with_name(f"{local_path.name}.{uuid.uuid4().hex[:8]}.partial")
        host = httpx.URL(url).host
        logger.info(f"📥 Downloading {local_path.name} for '{model_id}' from {host}")
        try:
            await asyncio.wait_for(self._stream_download(url, tmp, left), 3600)
            if expected_sha:
                actual = await asyncio.to_thread(self._sha256_file, tmp)
                if actual != expected_sha:
                    raise ValueError(
                        f"its sha256 is {actual}, the description says {expected_sha}"
                    )
            await asyncio.to_thread(tmp.rename, local_path)
            return local_path.stat().st_size
        except Exception as e:
            why = str(e) or type(e).__name__
            if isinstance(e, httpx.HTTPStatusError):
                why = f"it answered {e.response.status_code} {e.response.reason_phrase}"
                if e.response.status_code in (401, 403) and host == "huggingface.co":
                    why += "; a closed file needs HF_READ_TOKEN on this server"
            raise RuntimeError(
                f"Model '{model_id}' needs the file {local_path.name!r} from {host}, "
                f"and it could not be fetched: {why}. The model itself was not run."
            ) from e
        finally:
            await asyncio.to_thread(tmp.unlink, True)

    @staticmethod
    def _files_elsewhere(rdf: dict) -> List[Tuple[Any, Any, Optional[str]]]:
        """Every place in an RDF that names a file by address and is needed to
        run the model: the container, the key in it, and the sha256 beside it."""
        found = []

        def walk(item):
            if isinstance(item, dict):
                source = item.get("source")
                if isinstance(source, str) and re.match(r"https?://", source):
                    found.append((item, "source", item.get("sha256")))
                item = list(item.values())
            if isinstance(item, list):
                for value in item:
                    walk(value)

        for part in ("weights", "inputs", "outputs"):
            walk(rdf.get(part))
        for part in ("test_inputs", "test_outputs"):  # format 0.4
            names = rdf.get(part)
            for i, name in enumerate(names if isinstance(names, list) else []):
                if isinstance(name, str) and re.match(r"https?://", name):
                    found.append((names, i, None))
        return found

    @staticmethod
    def _remove_files_not_in(folder: Path, names: Set[str]) -> None:
        """An update of a model keeps the folder, so without this the files of all
        its versions would add up. An unfinished file may belong to another
        replica that fetches it now; that takes an hour at most."""
        for file in folder.glob("*") if folder.is_dir() else ():
            with contextlib.suppress(FileNotFoundError):
                unfinished = file.name.endswith(".partial")
                if unfinished and time.time() - file.stat().st_mtime < 7200:
                    continue
                if file.is_dir() and not file.is_symlink():
                    shutil.rmtree(file, ignore_errors=True)
                elif file.name not in names:
                    file.unlink()

    async def _localize_files(self, package, model_id: str) -> None:
        """Fetch the files that the cached RDF names by address, and point it at
        the copies (see the section comment above). Raises when one is missing.

        No-op for models without such a file. Idempotent — the files persist
        under a dot-dir the cache's file-delete step ignores, so a re-run only
        re-downloads after a real package refresh.
        """
        import aiofiles

        rdf_path = Path(package.source)
        try:
            async with aiofiles.open(rdf_path, "r") as f:
                content = await f.read()
            rdf = await asyncio.to_thread(yaml.safe_load, content)
        except (OSError, yaml.YAMLError) as e:
            logger.warning(f"⚠️ Could not read the RDF of '{model_id}': {e}")
            return
        if not isinstance(rdf, dict):
            return

        places = self._files_elsewhere(rdf)
        if not places:
            return
        folder = package.package_path / self._HF_WEIGHTS_DIRNAME
        names: Dict[str, str] = {}  # of an address: the file
        for container, key, _ in places:
            url = container[key]
            name = url.split("?")[0].split("#")[0].rstrip("/").rsplit("/", 1)[-1]
            name = re.sub(r"[^\w.\-]", "_", name).lstrip(".") or "file"
            name = re.sub(r"\.partial$", "_partial", name)  # ours, while fetching
            if url not in names:
                while name in names.values():  # two files may have the same name
                    name = f"{len(names)}-{name}"
                names[url] = name
        if len(names) > self._MOST_DOWNLOADS:
            raise RuntimeError(
                f"Model '{model_id}' names {len(names)} files by address, and at most "
                f"{self._MOST_DOWNLOADS} are fetched. Put them into the model itself."
            )
        await asyncio.to_thread(self._remove_files_not_in, folder, set(names.values()))
        # What is there already counts first: the author chooses the order.
        sizes = await asyncio.to_thread(
            lambda: {
                name: (folder / name).stat().st_size
                for name in names.values()
                if (folder / name).exists()
            }
        )
        for container, key, sha256 in places:
            url = container[key]
            path = folder / names[url]
            others = sum(size for name, size in sizes.items() if name != path.name)
            left = self._LARGEST_DOWNLOAD - others
            if left < 0:
                raise RuntimeError(f"Model '{model_id}': {self._too_large()}.")
            size = await self._ensure_file(url, path, sha256, model_id, left)
            sizes[path.name] = size
            container[key] = f"{self._HF_WEIGHTS_DIRNAME}/{path.name}"

        rewritten = await asyncio.to_thread(yaml.safe_dump, rdf, sort_keys=False)
        async with aiofiles.open(rdf_path, "w") as f:
            await f.write(rewritten)
        logger.info(f"📥 {len(names)} file(s) of '{model_id}' are local now.")

    async def _get_download_url(self, file_path: str) -> str:
        # Temporary S3 file path — resolve to a presigned download URL
        try:
            download_url = await self.s3_controller.get_file(
                file_path=file_path, use_proxy=True
            )
            return download_url
        except Exception as e:
            raise RuntimeError(
                f"Failed to get download URL for temporary file '{file_path}': {e}"
            ) from e

    async def _load_image_from_source(self, source: str) -> np.ndarray:
        """
        Load an image from a URL or a temporary S3 file path into a numpy array.

        Accepts either:
        - A direct HTTP/HTTPS URL (fetched as-is), or
        - A temporary file path returned by ``get_upload_url`` (resolved to a
          presigned S3 download URL via BioEngine S3 storage).

        The file content is decoded based on the file extension.

        Args:
            source: Direct URL (``http://…`` / ``https://…``) or temporary
                    file path returned by ``get_upload_url``

        Returns:
            np.ndarray: NumPy array containing the image data

        Raises:
            FileNotFoundError: If the remote resource does not exist or has expired
            ValueError: If the file extension is not supported
        """
        # Check file extension for supported formats
        ext = Path(
            source.split("?")[0]
        ).suffix.lower()  # strip query string for URL sources
        if ext not in SUPPORTED_FILES_TYPES.__args__:
            raise ValueError(
                f"Unsupported file extension '{ext}' in source '{source}'. "
                f"Supported extensions: {SUPPORTED_FILES_TYPES.__args__}"
            )

        logger.info(f"📥 Loading image from source '{source}'...")

        if source.startswith(("http://", "https://")):
            # Direct URL — fetch without S3 indirection
            download_url = source
        else:
            download_url = await self._get_download_url(source)

        # Download file content
        response = await self.model_cache._get_url_with_retry(download_url, params=None)

        if response.status_code == 404:
            raise FileNotFoundError(f"Source '{source}' does not exist or has expired.")
        try:
            response.raise_for_status()
        except Exception as e:
            raise FileNotFoundError(f"Failed to download source '{source}': {e}") from e

        # Parse and load based on file extension
        try:
            buffer = BytesIO(response.content)
            array = await asyncio.to_thread(_decode_image, buffer, ext)
        except Exception as e:
            raise ValueError(
                f"Failed to parse image from source '{source}': {e}"
            ) from e

        logger.info(
            f"✅ Loaded image from '{source}': shape={array.shape}, dtype={array.dtype}"
        )
        return array

    async def _upload_array_for_result(self, array: np.ndarray) -> Tuple[str, str]:
        """Upload one array and return ``(download_url, file_path)``.

        ``_save_array_to_temp_file`` returns only the URL and discards the path,
        which is fine for a one-shot conversion but makes re-minting impossible.
        The path is what lets a later poll hand out a fresh URL for the SAME
        object instead of re-uploading it.
        """
        upload_info = await self.get_upload_url(file_type=".npy")
        file_path = upload_info["file_path"]
        buffer = BytesIO()
        np.save(buffer, array)
        response = await self.model_cache.client.put(
            upload_info["upload_url"], data=buffer.getvalue()
        )
        response.raise_for_status()
        url = await self._get_download_url(file_path)
        return url, file_path

    async def _fail_infer_result(self, job: dict, error: str) -> None:
        """End a computed job as failed: its result cannot reach the caller, and the
        next poll would find the same."""
        job["state"] = "failed"
        job["result"] = {"error": error}
        job["_result_materialized"] = True
        await self._persist_infer_job(job)
        logger.error(f"❌ Request {job['job_id']!r}: {error}")

    async def _resign_result_urls_if_stale(self, job: dict) -> None:
        """Re-mint the result's download URLs when they are at or near expiry.

        Materialising once is not enough on its own: a presigned URL dies after
        ``_RESULT_URL_TTL_SEC`` and a job polled later would otherwise be handed a
        URL that 403s, with nothing in the payload saying why.

        **This is a LIVE production state, not a hypothetical.** An earlier version
        of this docstring claimed the opposite, reasoning that the job is swept at
        ``completed_at + _INFER_JOBS_TTL_SEC`` before its URL expires. That is
        wrong: ``_sweep_expired_infer_jobs`` is called ONLY from
        ``_new_infer_job``, and ``get_infer_status`` checks no TTL at all. So on an
        idle service -- no further ``infer()`` calls -- a completed job stays
        pollable indefinitely while its URL dies an hour after minting. Without
        this re-mint such a poll hands back a URL that 403s, with nothing in the
        payload saying why.

        The margin window, ``mint + TTL - margin`` onwards, is reachable even when
        a new submit does sweep.
        """
        paths = job.get("result_url_paths")
        minted = job.get("result_urls_minted_at")
        if not paths or minted is None:
            return
        age = time.time() - minted
        if age < (self._RESULT_URL_TTL_SEC - self._RESULT_URL_RESIGN_MARGIN_SEC):
            return
        logger.info(
            f"🔁 Re-minting {len(paths)} result URL(s) for request "
            f"{job['job_id']!r}: the previous set is {age:.0f}s old against a "
            f"{self._RESULT_URL_TTL_SEC}s lifetime."
        )
        refreshed = {k: await self._get_download_url(fp) for k, fp in paths.items()}
        job["result"] = refreshed
        job["result_urls_minted_at"] = time.time()
        await self._persist_infer_job(job)

    async def _save_array_to_temp_file(self, array: np.ndarray) -> str:
        """
        Save a NumPy array to a temporary ``.npy`` file in S3 and return a presigned download URL.

        The array is serialised with ``numpy.save`` and uploaded to BioEngine S3 storage using a
        presigned upload URL obtained from ``get_upload_url``. The file is given a 1-hour TTL.

        Args:
            array: NumPy array to save

        Returns:
            str: Presigned download URL for the uploaded ``.npy`` file (valid for 1 hour)

        Raises:
            RuntimeError: If saving the array to a temporary file fails
        """
        try:
            upload_info = await self.get_upload_url(file_type=".npy")
            logger.info(
                f"💾 Saving array (shape: {array.shape}, dtype: {array.dtype}) "
                f"to temporary file '{upload_info['file_path']}'..."
            )
            buffer = BytesIO()
            np.save(buffer, array)
            await self.model_cache.client.put(
                upload_info["upload_url"], data=buffer.getvalue()
            )
            logger.info(
                f"✅ Array saved to temporary file '{upload_info['file_path']}'"
            )

            download_url = await self._get_download_url(upload_info["file_path"])
        except Exception as e:
            raise RuntimeError(f"Failed to save array to temporary file: {e}") from e

        return download_url

    # === Exposed BioEngine App Methods - all methods decorated with @bioengine.method will be exposed as API endpoints ===
    # Note: Parameter type hints and docstrings will be used to generate the API documentation.

    @bioengine.method
    async def get_status(self) -> Dict[str, Union[str, bool, Dict[str, int]]]:
        """Report which capabilities this deployment actually has, and how
        much work is in flight.

        The runner degrades gracefully by connected identity: a tokenless
        (anonymous) deploy can only read public models and run inference on
        inline/URL inputs, while full functionality (S3 upload, test-report
        publishing) needs a token with read-write scope on the bioimage-io
        workspace. Deployers verify a runner is fully functional by asserting
        ``test_reports_writable`` here. Artifact/version identity is NOT
        returned — read that from the worker's ``get_app_status`` instead.

        ``limits`` says for running a model and for building its environment:
        ``"in force"``, or why this server cannot limit what they may reach. In
        that case only models named in ``MODELS_WITHOUT_LIMITS`` are accepted.

        ``queue`` is the service-level backlog, counted by what each unfinished
        job is waiting on. Read it instead of the worker's ``get_load`` when
        asking "is the runner busy": ``get_load`` reports the proxy's semaphore
        occupancy, which stays near 0 through a full inference backlog because
        every call to this service returns in milliseconds. In particular
        ``queue["waiting_to_route"]`` counts jobs dispatched to the inference
        runtime that no replica has taken yet — work that no metric counted,
        while each job reported ``running`` regardless.

        ``gpus`` names for each GPU the loaded ``model`` (``None``: none) and the number
        of ``calls`` given to it. A GPU holds one model, and to load another one takes
        10 to 30 s and more. A call goes to the GPU that has its model. Calls for the
        loaded model go before a waiting call for another one, but not for longer than
        ``others_first_max_s`` seconds after that call has come.
        """
        return {
            "workspace": self.hypha_client.config.workspace,
            "is_anonymous": self._is_anonymous,
            "s3_upload_available": not self._is_anonymous,
            "test_reports_writable": self._test_reports_writable,
            "queue": self._queue_snapshot(),
            "limits": self._limits_in_force(),
            "gpus": await self._loaded_models(),
            "others_first_max_s": LIMIT_S,
        }

    @staticmethod
    def _limits_in_force() -> Dict[str, str]:
        """Whether models run with fewer rights here, or why that is not possible."""
        return {
            part: why_rights_stay(build) or "in force"
            for part, build in (("run", False), ("environment build", True))
        }

    async def _runnable_model_ids(self) -> Set[str]:
        """Model aliases a BioEngine runner can actually serve.

        The per-model artifacts under ``test-reports`` are written by this
        runner as it tests, so they track the current runtime. They cannot
        vouch for the Cellpose models older than Cellpose 4: those need the
        incompatible Cellpose-3 environment, so they score below the pass
        mark here however healthy they are. They are added back from
        ``CELLPOSE3_MODELS`` — the same list ``infer`` uses to pick the venv
        it runs them in.
        """
        return self._runnable_from_manifests(await self._report_manifests_by_alias())

    def _runnable_from_manifests(self, manifests: Dict[str, dict]) -> Set[str]:
        """The runnable set, given manifests already fetched.

        One definition, two callers: this method and ``search_models``, which
        holds the same listing for its ``gpu_memory`` annotation. Duplicating
        the threshold would let the filter and the browse path disagree.
        """
        runnable = {
            alias
            for alias, manifest in manifests.items()
            if (manifest.get("score") or 0) >= self._INFERENCE_PASS_SCORE
        }
        return runnable | set(CELLPOSE3_MODELS)

    async def _report_manifests_by_alias(self) -> Dict[str, dict]:
        """Every test report's manifest, keyed by MODEL alias.

        Split out of ``_runnable_model_ids`` so a caller that needs both the
        runnable set and another manifest field — ``search_models`` needs
        ``gpu_memory`` — pays for one listing instead of two.
        """
        prefix = "test-report-"
        reports = await self.artifact_manager.list(
            parent_id=self._TEST_REPORTS_COLLECTION, limit=1000, stage=False
        )
        manifests = {}
        for report in reports:
            alias = report.get("alias") or ""
            if alias.startswith(prefix):
                manifests[alias[len(prefix) :]] = report.get("manifest") or {}
        return manifests

    @staticmethod
    def _as_bytes(value) -> Optional[int]:
        """A GPU byte count, or ``None`` when the worker reports a sentinel.

        ``used_gpu_memory`` is the string ``"NA"`` on an idle node — measured
        on two of KTH's three GPU nodes. Arithmetic on that raises
        ``TypeError`` inside a search, so every read goes through here.
        ``bool`` is excluded deliberately: it is an ``int`` subclass and a
        stray ``True`` would become 1 byte.
        """
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        return int(value)

    async def _worker_gpu_headroom(self) -> Dict[str, Any]:
        """Free VRAM on the largest SINGLE device this worker has.

        Never the cluster total: a model runs on ONE device, so summing three
        16 GiB cards would call a 20 GiB model a fit when no card can hold it.

        Reads the populated ``*_gpu_memory`` BYTE fields. ``total_vram_mb`` and
        ``used_vram_mb`` sit beside them and read 0 on every node of both live
        clusters (filed separately), so a filter built on those computes "0
        free" and marks everything as not fitting.

        Returns ``{"free_bytes": int|None, "unknown_nodes": bool}``.
        ``unknown_nodes`` is true when some GPU node's occupancy could not be
        read, which is what turns a "does not fit" into "cannot tell".
        """
        now = time.time()
        cached = getattr(self, "_gpu_headroom_cache", None)
        if cached and now - cached[0] < self._GPU_HEADROOM_TTL_SEC:
            return cached[1]

        result = {"free_bytes": None, "unknown_nodes": False}
        service_id = os.environ.get("BIOENGINE_WORKER_SERVICE_ID")
        if not service_id:
            # The public instance is not asked to size anybody's hardware.
            self._gpu_headroom_cache = (now, result)
            return result
        try:
            # ONE budget over both calls. ``get_service`` was previously
            # unbounded, so a browse call could stall on a worker RPC before
            # even reaching the status timeout.
            async def _read():
                worker = await self.hypha_client.get_service(service_id)
                return await worker.get_status()

            status = await asyncio.wait_for(_read(), timeout=20)
            nodes = ((status or {}).get("ray_cluster") or {}).get("nodes") or {}
            items = nodes.values() if isinstance(nodes, dict) else nodes
            best = None
            for node in items:
                if not isinstance(node, dict):
                    continue
                total = self._as_bytes(node.get("total_gpu_memory"))
                if not total:
                    # The head node legitimately reports 0 GPUs; it is not a
                    # GPU node with nothing free.
                    continue
                # ``total_gpu_memory`` is a per-NODE SUM over that node's cards
                # (``proxy_actor`` adds ``memoryTotal`` across ``node["gpus"]``,
                # and says so: "Anything that wants a GPU size must divide
                # total_gpu_memory"). So on a multi-GPU node it is NOT a device
                # size, and reading it as one would do exactly what the
                # cluster-total rule forbids — three 16 GiB cards would look
                # like one 48 GiB card and a 20 GiB model would "fit".
                #
                # Dividing by the count is not a fix either: the cards may be
                # different sizes (a live single-machine case reports 2048 and
                # 24576 MiB on one node), and the average is a size no card
                # has. ``used`` is summed the same way, so one card's free
                # memory is genuinely not derivable from this payload. Unknown
                # is the only honest answer.
                gpu_count = node.get("total_gpu")
                if not isinstance(gpu_count, (int, float)) or isinstance(
                    gpu_count, bool
                ):
                    result["unknown_nodes"] = True
                    continue
                if gpu_count > 1:
                    result["unknown_nodes"] = True
                    continue
                used = self._as_bytes(node.get("used_gpu_memory"))
                if used is None:
                    # Occupancy unknown. Excluding it can only SHRINK the
                    # estimate, which would manufacture a false "does not fit".
                    result["unknown_nodes"] = True
                    continue
                free = max(total - used, 0)
                if best is None or free > best:
                    best = free
            result["free_bytes"] = best
        except Exception as e:
            logger.warning(f"⚠️ Could not read this worker's GPU headroom: {e}")
            result = {"free_bytes": None, "unknown_nodes": True}
        self._gpu_headroom_cache = (now, result)
        return result

    @staticmethod
    def _fits_here(gpu_memory, headroom: Dict[str, Any]) -> Optional[bool]:
        """Three-valued on purpose: ``True``, ``False`` or ``None`` = unknown.

        Unknown is never rendered as ``False``. A model with no measurement,
        a CPU-only measurement, or a worker whose headroom could not be read
        stays visible and unjudged — the caller decides, this only annotates.
        """
        if not isinstance(gpu_memory, dict):
            return None
        if gpu_memory.get("mode") != "cuda":
            return None
        peak_mb = gpu_memory.get("peak_mb")
        if not isinstance(peak_mb, (int, float)) or isinstance(peak_mb, bool):
            return None
        need = int(peak_mb * 1024 * 1024)
        free = headroom.get("free_bytes")
        if free is not None and need <= free:
            return True
        if headroom.get("unknown_nodes"):
            # A node whose occupancy we could not read might hold it.
            return None
        if free is None:
            return None
        return False

    @classmethod
    def _fit_reason(cls, gpu_memory, headroom: Dict[str, Any]) -> str:
        """Why a result is flagged the way it is.

        The request asked the runner to *say why* when a model is flagged, and
        a bare boolean does not. Phrased for a human reading a search result.
        """
        verdict = cls._fits_here(gpu_memory, headroom)
        free = headroom.get("free_bytes")
        free_mb = round(free / (1024 * 1024)) if free is not None else None
        if not isinstance(gpu_memory, dict) or not gpu_memory:
            return "no GPU memory has been measured for this model yet"
        if gpu_memory.get("mode") == "cpu":
            return "this model's last test ran on CPU, so it records no GPU requirement"
        peak = gpu_memory.get("peak_mb")
        if not isinstance(peak, (int, float)) or isinstance(peak, bool):
            return "this model's GPU measurement is incomplete"
        if verdict is True:
            return (
                f"needs about {round(peak)} MB and the largest single GPU here "
                f"has about {free_mb} MB free"
            )
        if verdict is False:
            return (
                f"needs about {round(peak)} MB but the largest single GPU here "
                f"has only about {free_mb} MB free"
            )
        if headroom.get("unknown_nodes"):
            return (
                f"needs about {round(peak)} MB; some GPUs here report an "
                "unknown size or occupancy, so this cannot be decided"
            )
        return (
            f"needs about {round(peak)} MB; this worker's free GPU memory "
            "could not be read"
        )

    @bioengine.method
    async def search_models(
        self,
        keywords: Optional[List[str]] = Field(
            None,
            description="Keywords a model must ALL match, e.g. ['nuclei', 'fluorescence']. Every "
            "further keyword narrows the result, and an empty list means that no model matched all "
            "of them. Use one or two single words; try synonyms ('nuclei', 'nucleus') in separate calls.",
        ),
        limit: Optional[int] = Field(
            10,
            description="Largest number of models to return. Use e.g. 200 to see all matches.",
        ),
        ignore_checks: Optional[bool] = Field(
            False,
            description="Whether to ignore bioengine inference checks and return all models (True) or only models that passed checks (False)",
        ),
    ) -> List[Dict[str, str]]:
        """
        Search for models in the bioimage.io collection.

        Returns a list of ``{model_id, name, description, tags, output,
        gpu_memory, fits_here, fits_here_reason}``. The order is not a ranking by
        quality or by fit to your images. ``description`` is the author's one line,
        and several models share the same one; ``name`` and ``tags`` tell them
        apart. ``output`` is ``"labels"`` (one number for each object), ``"maps"``
        (values for each pixel, for example a probability or a restored image) or
        ``"unknown"``, as far as the model's description says it.
        ``get_model_rdf(model_id)`` gives the input axes; read it before ``infer``.

        Results span every Cellpose generation, and all of them are served by
        THIS runner: the Cellpose-4 family (Cellpose-SAM, Cellpose-DINO) in the
        default environment, and Cellpose models older than Cellpose 4 in a
        second venv built from ``requirements-cellpose3.txt``. Any id
        returned here works with ``infer`` of this service, except that
        ``ignore_checks=True`` adds models that failed the check.

        The GPU-memory fields are advisory:

        ``gpu_memory``
            What the model's last test measured, or ``None`` if it has not
            been measured since this was introduced. ``None`` means UNKNOWN,
            not "needs nothing". Shape: ``mode`` (``"cuda"`` or ``"cpu"``),
            ``peak_mb`` (null on a CPU-only run — never 0), ``device_name``,
            ``device_total_mb``, ``measured_at``, ``framework``, ``method``,
            ``sample_interval_ms``, ``exclusive`` and ``upper_bound``. ``peak_mb``
            includes anything else that used the GPU during the test
            (``upper_bound: true``), and misses a spike shorter than
            ``sample_interval_ms``. It measures the model running its OWN declared
            test input, so it answers "can this model load and run its test
            case here", not "can it run MY image".

        ``fits_here``
            ``True``, ``False``, or ``None`` for unknown — whether the recorded
            peak fits the largest SINGLE GPU on the worker serving this call
            (never the cluster total: a model runs on one device). Unknown
            covers an unmeasured model, a CPU-only measurement, and a worker
            whose free memory could not be read. ``fits_here_reason`` says which,
            in words.

        Nothing is ever hidden on these grounds. A model that does not fit is
        flagged and still returned, because a removed row carries no reason.
        """
        # A GET query string cannot express a list: ``?keywords=mitochondria`` arrives as
        # the bare string ``"mitochondria"`` where ``List[str]`` is declared, because the
        # HTTP route turns each query parameter into a function kwarg. Nothing is dropped
        # in transit -- an unrecognised name raises TypeError, and scalar ``limit`` takes
        # effect over HTTP -- so the string really does reach this method.
        #
        # The artifact manager does NOT refuse it. Measured 2026-12-01 against the live
        # collection: ``list(..., keywords=["mitochondria"])`` returns a filtered set,
        # while ``list(..., keywords="mitochondria")`` returns the UNFILTERED collection.
        # So forwarding the string silently matched everything and the caller got a full
        # list back with HTTP 200 and no error anywhere.
        #
        # Coerce rather than refuse: ``keywords=mitochondria`` is the natural thing to
        # type in a URL, and refusing it would break the obvious call while fixing nothing
        # a caller wants.
        # Split on commas, do NOT wrap the whole string. The published curl
        # examples showed ``?keywords=nuclei,segmentation`` as the way to filter,
        # and wrapping that whole value produces the single tag
        # ``"nuclei,segmentation"``, which matches NOTHING. Measured against the
        # live collection, forwarding each form as a list:
        #
        #   ["nuclei", "segmentation"]   -> 5 models
        #   ["nuclei,segmentation"]      -> 0 models
        #   ["nuclei", " segmentation"]  -> 5 models   (so stripping is harmless)
        #
        # So wrapping would move the comma form from "silently unfiltered" to
        # "silently EMPTY" -- the same silent wrong-pool failure this is meant to
        # remove, pointing the other way.
        #
        # KNOWN LIMIT, not fixed here and not fixable in this method: a repeated
        # parameter, ``?keywords=nuclei&keywords=segmentation``, delivers only ONE
        # value to this function -- the LAST one, measured live 2026-12-01: that
        # query returns exactly the ``segmentation`` result, not the ``nuclei``
        # one. The other value is gone before the call, so the filter silently
        # uses a single tag. Callers wanting several tags over HTTP should use the
        # comma form, or POST/RPC with a real list.
        #
        # Also measured the same day, and worth knowing before reading the filter
        # as a widening one: the comma form is an AND. ``nuclei`` matches 36
        # models, ``segmentation`` 130, and ``nuclei,segmentation`` 31 -- exactly
        # the intersection, where the union is 135.
        if isinstance(keywords, str):
            parsed = [k.strip() for k in keywords.split(",")]
            parsed = [k for k in parsed if k]
            logger.info(
                f"🔍 Parsing keywords={keywords!r} into {parsed!r}: a GET query string "
                f"delivers a bare string where a list is declared."
            )
            keywords = parsed or None
        logger.info(f"🔍 Searching models with keywords={keywords}, limit={limit}")
        collection_id = "bioimage-io/bioimage.io"

        try:
            results = await self.artifact_manager.list(
                parent_id=collection_id,
                filters={"type": "model"},
                keywords=keywords,
                limit=1000,  # ``limit`` counts what is returned, see below
                stage=False,
            )

            # One listing serves both the runnable filter and the GPU-memory
            # annotation below.
            report_manifests = await self._report_manifests_by_alias()
            if not ignore_checks:
                runnable_models = self._runnable_from_manifests(report_manifests)

            # ANNOTATE, never hide. A model whose recorded peak exceeds this
            # worker's largest single GPU is flagged, not removed: a removed row
            # carries no reason, and "why is this model missing" has no answer a
            # caller can see. ``fits_here`` is three-valued — None means unknown,
            # which is the normal state for every model until it is re-tested.
            headroom = await self._worker_gpu_headroom()

            models = []
            for artifact in results:
                manifest = artifact["manifest"]
                alias = artifact["alias"]
                if not ignore_checks and alias not in runnable_models:
                    continue
                if limit is not None and len(models) >= limit:
                    break
                gpu_memory = (report_manifests.get(alias) or {}).get("gpu_memory")
                models.append(
                    {
                        "model_id": alias,
                        "name": manifest.get("name", ""),
                        "description": manifest.get("description", ""),
                        "tags": list(manifest.get("tags") or []),
                        "output": _kind_of_output(manifest),
                        "gpu_memory": (
                            gpu_memory if isinstance(gpu_memory, dict) else None
                        ),
                        "fits_here": self._fits_here(gpu_memory, headroom),
                        "fits_here_reason": self._fit_reason(gpu_memory, headroom),
                    }
                )

            logger.info(f"✅ Found {len(models)} models matching query.")
            return models

        except Exception as e:
            error_msg = f"Failed to search models: {e}"
            logger.error(f"❌ {error_msg}")
            raise RuntimeError(error_msg)

    @bioengine.method
    async def get_model_rdf(
        self,
        model_id: str = Field(
            ...,
            description="Unique identifier of the bioimage.io model, either the bare "
            "alias ('ambitious-ant') or fully qualified ('bioimage-io/ambitious-ant')",
        ),
        stage: Optional[bool] = Field(
            False,
            description="Whether to get RDF from the staged version of the model (True) or the committed version (False)",
        ),
    ) -> Dict[str, Union[str, int, float, List, Dict]]:
        """
        Retrieve the Resource Description Framework (RDF) metadata for a bioimage.io model.

        Read it before ``infer``. ``inputs[].axes`` gives the axis order, and the
        allowed sizes: an integer ``size`` is fixed, ``{min, step}`` allows
        min + n*step. In format 0.4, ``axes`` is a string such as ``"bcyx"`` and the
        sizes are in ``shape``. ``outputs[]`` gives the output channels and the
        postprocessing, which tell whether the model returns labels or maps.

        Returns:
            Dictionary containing the complete RDF metadata structure with nested
            configuration for inputs, outputs, preprocessing, postprocessing, and model weights

        Raises:
            ValueError: If model_id is invalid or model not found
            RuntimeError: If download fails
        """
        model_id = self._normalize_model_id(model_id)
        logger.info(f"📋 Downloading RDF for model '{model_id}' (stage={stage}).")

        # Prefer the new ``bioimageio.yaml`` name; fall back to legacy ``rdf.yaml``.
        response = None
        rdf_url = None
        for rdf_name in ("bioimageio.yaml", "rdf.yaml"):
            rdf_url = (
                f"{self.server_url}/bioimage-io/artifacts/{model_id}/files/{rdf_name}"
            )
            response = await self.model_cache._get_url_with_retry(
                rdf_url, params={"stage": str(stage).lower()}
            )
            if response.status_code == 404 and stage:
                # If staged version doesn't exist, try with stage=false
                logger.warning(
                    f"⚠️ Staged RDF not found for model '{model_id}', trying committed version..."
                )
                response = await self.model_cache._get_url_with_retry(
                    rdf_url, params={"stage": "false"}
                )
            if response.status_code != 404:
                break

        if self._is_artifact_absent(response):
            # The docstring has always promised ValueError for a model that is
            # not found; reporting it as a download failure sent readers to
            # look at the network instead of at their own model id.
            raise unknown_model_error(model_id)

        try:
            response.raise_for_status()
        except Exception as e:
            if response.status_code == 404:
                # The artifact exists, so this is a model published without an
                # RDF under either name — distinct from both faults above.
                raise FileNotFoundError(
                    f"Model '{model_id}' exists but carries neither "
                    "'bioimageio.yaml' nor 'rdf.yaml', so it has no RDF to read."
                ) from e
            raise RuntimeError(f"Failed to download RDF from {rdf_url}") from e

        model_rdf = await asyncio.to_thread(yaml.safe_load, response.text)
        # Non-finite floats are valid RDF and valid YAML but not valid JSON, and
        # the HTTP encoder rejects the whole response over them. Nulled here, in
        # the app, so both transports return the same document.
        model_rdf = _nulled_non_finite(model_rdf)

        logger.info(f"✅ Successfully downloaded RDF for model '{model_id}'.")
        return model_rdf

    @bioengine.method
    async def get_model_documentation(
        self,
        model_id: str = Field(
            ...,
            description="Unique identifier of the bioimage.io model, either the bare "
            "alias ('ambitious-ant') or fully qualified ('bioimage-io/ambitious-ant')",
        ),
        stage: Optional[bool] = Field(
            False,
            description="Whether to fetch documentation from the staged version (True) or committed version (False)",
        ),
    ) -> Optional[str]:
        """
        Retrieve the documentation text for a bioimage.io model.

        Reads the 'documentation' field from the model RDF. If the field is set,
        downloads the referenced file from the artifact and returns its content.

        Returns:
            The documentation file content as a string, or None if the
            'documentation' field is absent/None or the file does not exist.
        """
        model_id = self._normalize_model_id(model_id)
        rdf = await self.get_model_rdf(model_id=model_id, stage=stage)

        doc_path = self._rdf_file_source(rdf.get("documentation"))
        if not doc_path:
            logger.info(f"📄 No documentation field in RDF for model '{model_id}'.")
            return None

        doc_url = f"{self.server_url}/bioimage-io/artifacts/{model_id}/files/{doc_path}"
        logger.info(
            f"📄 Downloading documentation '{doc_path}' for model '{model_id}'."
        )

        response = await self.model_cache._get_url_with_retry(
            doc_url, params={"stage": str(stage).lower()}
        )

        if response.status_code == 404:
            logger.info(
                f"📄 Documentation file '{doc_path}' not found in artifact for model '{model_id}'."
            )
            return None

        try:
            response.raise_for_status()
        except Exception as e:
            logger.warning(
                f"⚠️ Failed to download documentation for model '{model_id}': {e}"
            )
            return None

        logger.info(f"✅ Successfully downloaded documentation for model '{model_id}'.")
        return response.text

    @bioengine.method
    async def validate(
        self,
        rdf_dict: Dict[str, Union[str, int, float, List, Dict]] = Field(
            ..., description="Complete RDF dictionary structure to validate"
        ),
        known_files: Optional[Dict[str, str]] = Field(
            None,
            description="Mapping of relative file paths to their content hashes for validating file references within the RDF",
        ),
    ) -> Dict[str, Union[bool, str]]:
        """
        Validate a model Resource Description Framework (RDF) against bioimage.io specifications.

        Returns:
            Validation result containing:
            - success: Boolean indicating overall validation status
            - details: Detailed validation report with specific issues or confirmation

        Note:
            This method performs format validation only (perform_io_checks=False).
            File existence is not verified unless known_files mapping is provided.
        """
        from bioimageio.spec import ValidationContext, validate_format

        logger.info(
            f"🔬 Validating RDF (known_files: {len(known_files or {})} files)..."
        )

        ctx = ValidationContext(perform_io_checks=False, known_files=known_files or {})
        summary = await asyncio.to_thread(validate_format, rdf_dict, context=ctx)

        result = {
            "success": summary.status == "valid-format",
            "details": summary.format(),
        }

        logger.info(f"✅ RDF validation {'passed' if result['success'] else 'failed'}.")
        return result

    def _normalize_model_id(self, model_id: str) -> str:
        """Accept both ``affable-shark`` and ``bioimage-io/affable-shark``.

        Artifact URLs built downstream already carry the workspace, so a
        fully-qualified id would repeat it and 404 as a bare "File not found".
        """
        prefix = f"{self._MODELS_WORKSPACE}/"
        return model_id[len(prefix) :] if model_id.startswith(prefix) else model_id

    @staticmethod
    def _rdf_file_source(field: Any) -> Optional[str]:
        """Resolve an RDF file-reference field to the path it points at.

        RDF 0.5 writes a file reference either as a bare path string
        (``documentation: README.md``) or as a mapping carrying a checksum
        (``{"source": "README.md", "sha256": "..."}``). Both shapes are live in
        the zoo today. A mapping is truthy and formats as a Python dict repr,
        so reading the field directly passes an ``if not field`` guard and then
        asks the artifact for a filename made out of that repr, which 404s.

        Returns None when the field is absent, None, or neither shape.
        """
        if isinstance(field, dict):
            source = field.get("source")
            return source if isinstance(source, str) else None
        return field if isinstance(field, str) else None

    @staticmethod
    def _is_artifact_absent(response: Optional[httpx.Response]) -> bool:
        """Say whether a 404 means "no such model" rather than "no such file".

        Delegates to ``model_cache.cache`` so this deployment and the cache
        agree by construction. The cache needs the same question twice over,
        because neither ``infer`` nor ``test`` goes through ``get_model_rdf``:
        ``infer`` reaches a model via ``_check_model_published_status`` and
        ``test`` via ``_fetch_file_list``. A second copy of the predicate here
        is how those paths would drift apart.
        """
        return is_artifact_absent(response)

    @bioengine.method(context=True)
    async def test(
        self,
        model_id: str = Field(
            ...,
            description="Unique identifier of the bioimage.io model to test, either the "
            "bare alias ('ambitious-ant') or fully qualified ('bioimage-io/ambitious-ant')",
        ),
        stage: Optional[bool] = Field(
            False,
            description="Whether to test the staged version of the model (True) or the committed version (False). The report is published to the matching slot: staged/ or published/.",
        ),
        custom_environment: Optional[bool] = Field(
            None,
            description="If True, run the test inside the conda environment declared by the model's own weights description (``bioimageio.core`` ``runtime_env='as-described'``, backed by ``mamba`` or ``conda`` for env creation; the env is cached on the shared PVC and LRU-evicted under a size ceiling, not removed per call). Requires one of those to be installed in the deployed image: where neither is, the call is refused with an error saying so and no test report is produced, rather than returning a failed report that looks like a verdict on the model. If False, run in the model-runner RuntimeDeployment's own venv — the same interpreter that serves inference. If left None (default), inherit the environment of the model's prior report for the matching slot (staged report for stage=True, published for stage=False) — so a model last tested in its custom env is re-tested in the custom env automatically — falling back to False when no prior report exists.",
        ),
        cache: Literal["skip", "check", "reuse"] = Field(
            "check",
            description="Model-cache policy: "
            "'check' (default) verifies the cached package "
            "against upstream on every test (``infer`` does so once a minute) "
            "and re-downloads if stale, also re-checking "
            "cached test-report currency; 'skip' forces a complete re-download "
            "and bypasses cached test results; 'reuse' trusts the local cache "
            "as-is with no freshness round-trip. A cached report that records a "
            "run which did not happen is re-derived regardless of this setting.",
        ),
        context=None,
    ) -> str:
        """
        Schedule comprehensive model testing and return a run id immediately.

        Testing (``bioimageio.core.test_description``) runs as a background
        job. This call returns right away with just the ``test_run_id``
        string; poll ``get_test_status(test_run_id)`` for the shared
        progress dict and, once the run finishes, the full report
        in ``result``::

            "tj-…"  # the returned test_run_id
            # then poll get_test_status(test_run_id) →
            # {"state": "running", "submitted_at": 1735689590.0,
            #  "completed_at": 1735689645.0, "result": {...test_report...},
            #  "stages": {...}}

        Caching behavior:
        - Cached test reports are locally stored at ``<model_package>/.test_cache.json``.
        - Cached results are reused only when ``cache != "skip"`` AND the model
            package has not changed (same ``latest_remote_modified``) AND the cached
            ``test_report['env']`` versions for ``bioimageio.core`` and
            ``bioimageio.spec`` match the currently installed versions AND the
            report's ``test_environment`` matches the environment requested for
            this run — a standard run never reuses a custom-env report, or
            vice versa.
        - When the local cache is absent (evicted / fresh package download),
            the published report in the ``bioimage-io/test-reports`` collection
            is reused instead — subject to the same currency check — and the
            local cache is warmed from it. This survives package eviction and
            replica restarts without re-running the test.
        - ``cache="skip"`` forces a complete model package re-download,
            bypasses cached test results, and runs a fresh test.
        - A cached report carrying ``report_is_trustworthy: False`` records a
            run that did not really happen, so it is never served as the answer
            once it is older than six hours — the test is re-run instead. This
            overrides ``cache="reuse"`` on purpose: ``reuse`` asks for speed,
            and refusing to stand behind a non-run is a correctness rule.

        Environment mode:
        - ``custom_environment=False``: the test runs in the
            RuntimeDeployment's own venv — the same interpreter that will serve
            ``infer()``. That venv ships Cellpose 4; Cellpose models older than
            Cellpose 4 need the incompatible Cellpose-3 runtime and only test
            green with ``custom_environment=True``.
        - ``custom_environment=True``: the test runs inside the conda
            environment declared by the model's own weights description
            (``bioimageio.core`` ``runtime_env="as-described"``). The env is
            cached on the shared PVC (LRU-evicted under a size ceiling, not
            removed per call) and protected from eviction while in use.
        - ``custom_environment=None`` (default): inherit the environment of the
            model's prior report for the matching slot (the staged report when
            ``stage=True``, the published report when ``stage=False``) — a model
            last tested ``custom`` re-tests ``custom``, otherwise ``standard``.
            Falls back to False when no prior report exists for that slot.

        Report publishing:
        - The report is published to the dedicated
            ``bioimage-io/test-report-<model-id>`` artifact under the
            ``bioimage-io/test-reports`` collection — ``staged/test_report.json``
            when ``stage=True`` else ``published/test_report.json`` — using the
            app's own bioimage-io workspace token. Model contributors have no
            write access to that collection; reports are world-readable.
        - Every report embeds ``latest_remote_modified`` (the model artifact's
            last file-change time) so consumers can tell whether a report is
            current with the artifact.
        - If the app token is not scoped to the ``bioimage-io`` workspace,
            publishing is skipped — the report is still cached locally and
            returned via ``get_test_status``.
        """
        model_id = self._normalize_model_id(model_id)

        # Resolve the default (None) env from the model's prior report for the
        # matching slot: a model last tested in its custom env re-tests custom,
        # else standard. Staged reads never influence a published run and vice
        # versa. No prior report → standard (False).

        if custom_environment is None:
            model_alias = model_id.rsplit("/", 1)[-1]
            prior_report = await self._read_published_report(model_alias, stage)
            custom_environment = (prior_report or {}).get(
                "test_environment"
            ) == "custom"

        # Publishing is authorized by the CALLER's identity; the write itself
        # still uses the app's own bioimage-io token. Authorization and
        # authorship stay separate, so a report can only ever be written by a
        # run this service performed.
        caller = dict((context or {}).get("user") or {})

        job = self._new_test_job(model_id, custom_environment)

        async def _bg_execute():
            try:
                report = await self._execute_test(
                    job=job,
                    model_id=model_id,
                    stage=stage,
                    custom_environment=custom_environment,
                    cache=cache,
                    caller=caller,
                )
                self._update_test_job(job, state="completed", result=report)
            except Exception as exc:
                logger.error(
                    f"❌ Test run {job['job_id']} for '{model_id}' failed: {exc}"
                )
                # The status answer repeats it in ``error``, see ``_error_of``.
                error = {"error": _cause_of(exc)}
                self._update_test_job(job, state="failed", result=error)

        job["_task"] = asyncio.create_task(_bg_execute())
        return job["job_id"]

    async def _execute_test(
        self,
        job: dict,
        model_id: str,
        stage: bool,
        custom_environment: bool,
        cache: str,
        caller: Optional[Dict[str, Any]] = None,
    ) -> dict:
        """Run the full test pipeline for a scheduled run and return the report.

        Advances ``job`` state through ``model_download`` → ``env_setup`` →
        ``running`` and publishes the report to the ``bioimage-io/test-reports``
        collection on completion. Raising here marks the run ``failed``; a test
        that runs but fails validation instead returns a report with
        ``status="failed"``.
        """
        import aiofiles

        logger.info(
            f"🧪 Testing model '{model_id}' (run {job['job_id']}, stage={stage}, "
            f"cache={cache}, custom_environment={custom_environment})."
        )

        # Publish-report invariant, enforced at the boundary: a stage=False
        # (published) test requires a committed version and a public status —
        # draft/in-review/in-revision never yield a published report even if a
        # committed version somehow exists.
        if not stage:
            model_alias = model_id.rsplit("/", 1)[-1]
            model_artifact = await self.artifact_manager.read(
                f"{self._TEST_REPORTS_WORKSPACE}/{model_alias}", silent=True
            )
            status = (model_artifact.get("manifest") or {}).get("status")
            if not model_artifact.get("versions") or status in (
                "draft",
                "in-review",
                "in-revision",
            ):
                raise RuntimeError(
                    f"Cannot test '{model_id}' as published (stage=False): the "
                    f"model must have a committed version and a public status "
                    f"(got versions={bool(model_artifact.get('versions'))}, "
                    f"status={status!r}). Use stage=True to test staged edits."
                )

        self._update_test_job(job, state="model_download")
        # Get model package with access tracking
        package = await self.model_cache.get_model_package(
            model_id=model_id,
            stage=stage,
            allow_unpublished=True,
            cache=cache,
        )

        # Silent fallback: models that declare no custom env yaml (no
        # ``dependencies.source`` on any weight format) get an
        # auto-generated framework-default env from bioimageio.spec
        # which is often unsolvable (mkl↔old-pytorch conflict on
        # pytorch_state_dict, etc.). Treat ``custom_environment=True``
        # as a no-op in that case rather than surfacing a mamba solver
        # error. Update the job flag too so the queue_position math
        # matches actual behaviour (only real custom-env runs queue).
        if custom_environment and not await asyncio.to_thread(
            self._model_declares_custom_env, package.source
        ):
            logger.info(
                f"🔁 '{model_id}' has no environment.yaml on any weight "
                f"format — falling back to standard environment "
                f"(custom_environment ignored)."
            )
            custom_environment = False
            job["custom_environment"] = False

        # Refuse a custom-env run this image cannot serve, instead of letting
        # it fail as a verdict on the model (myco #0527).
        #
        # Without this, the first thing to happen is
        # ``FileNotFoundError: 'mamba'`` from the env build below — inside the
        # ``try`` that turns any exception into a *fallback test report*:
        # ``status="failed"``, ``name="bioimageio format validation"``, the
        # traceback as its one unnamed detail. That object is shaped like a
        # verdict on the model and is not one. It is already kept out of the
        # collection and the cache by ``report_is_trustworthy=False``, but it
        # is still what the caller is handed and what the UI renders.
        #
        # Deliberately AFTER the downgrade above, so the check runs on the
        # *effective* mode: a model declaring no environment.yaml falls back to
        # standard and must keep working on an image with no conda at all.
        # Also before ``_prebuild_conda_envs``, so nothing is spent on an env
        # solve that cannot start.
        if custom_environment and resolve_conda_binary() is None:
            raise RuntimeError(
                f"Cannot test '{model_id}' with custom_environment=True: this "
                f"model-runner image installs none of "
                f"{list(CONDA_IMPLEMENTATIONS)}, so the conda environment the "
                f"model declares cannot be built. This is a limitation of the "
                f"deployment, not a fault in the model — no test was run and "
                f"no report was produced. Re-run with "
                f"custom_environment=False to test in the serving runtime's "
                f"own environment."
            )

        # Use context manager to track access and prevent eviction during test
        async with package:
            logger.info(f"📍 Model source for '{model_id}': {package.source}")

            # Package preparation: fetch what the RDF names by address and point
            # it at the copies; the programs that load a model have no network.
            await self._localize_files(package, model_id)
            test_report: Optional[dict] = None
            tested_at: Optional[float] = None
            should_run_test = True
            should_cache_report = True
            # Distinct from ``should_cache_report``, which also goes False on a
            # disk-cache hit — that report is trustworthy, just already written.
            report_is_trustworthy = True
            # A loaded-but-stale local report means the model or env changed,
            # so the collection report is stale too — skip the fallback then.
            local_report_stale = False

            # Check for cached test results
            test_report_path = package.package_path / ".test_cache.json"
            current_versions = self._get_bioimageio_versions()

            if cache != "skip" and await asyncio.to_thread(test_report_path.exists):
                try:
                    async with aiofiles.open(test_report_path, "r") as f:
                        content = await f.read()
                        cached_data = await asyncio.to_thread(json.loads, content)

                    cached_report = cached_data["test_report"]
                    # An untrustworthy report records that our test did not
                    # really run, so it must not settle in as the model's
                    # standing answer — re-derive it instead. Bounded by the
                    # retry floor so a persistent fault cannot re-test on every
                    # call. Deliberately overrides an explicit ``cache="reuse"``:
                    # reuse is a speed request, this is a correctness rule.
                    retry_untrustworthy = (
                        cached_report.get("report_is_trustworthy") is False
                        and time.time() - float(cached_report.get("tested_at") or 0.0)
                        > self._UNTRUSTWORTHY_RETRY_FLOOR_S
                    )
                    if not retry_untrustworthy and self._report_is_current(
                        cached_report, package, current_versions, custom_environment
                    ):
                        logger.info(
                            f"💾 Model '{model_id}' unchanged since last test, using cached results."
                        )
                        test_report = cached_report
                        tested_at = test_report["tested_at"]
                        should_run_test = False
                        should_cache_report = False
                    else:
                        local_report_stale = True
                        cached_remote_modified = cached_data["latest_remote_modified"]
                        if package.latest_remote_modified != cached_remote_modified:
                            logger.info(
                                f"🔄 Model '{model_id}' has been updated, re-running tests "
                                f"(cached: {cached_remote_modified}, current: {package.latest_remote_modified})"
                            )
                        else:
                            logger.info(
                                f"🔄 Model '{model_id}' unchanged but test environment changed, re-running tests."
                            )
                except (json.JSONDecodeError, KeyError, OSError, IOError) as e:
                    logger.warning(
                        f"⚠️ Failed to load cached test results for '{model_id}': {e}. Running fresh test."
                    )

            # Fall back to the published report in the collection when the
            # local cache is absent (evicted / fresh package download).
            if should_run_test and cache != "skip" and not local_report_stale:
                model_alias = model_id.rsplit("/", 1)[-1]
                published = await self._read_published_report(model_alias, stage)
                if published and self._report_is_current(
                    published, package, current_versions, custom_environment
                ):
                    logger.info(
                        f"💾 Reusing published test report for '{model_id}' from "
                        f"'{self._TEST_REPORTS_COLLECTION}'."
                    )
                    test_report = published
                    tested_at = test_report["tested_at"]
                    should_run_test = False
                    should_cache_report = True

            # Run the test unless we already accepted a cached result
            if should_run_test:
                tested_at = time.time()
                needed_envs: List[str] = []
                try:
                    # For ``custom_environment=True``: build every conda
                    # env the model needs on THIS EntryDeployment replica
                    # first — Entry is CPU-only, so a ~10-min mamba
                    # solve doesn't hold the GPU-bound RuntimeDeployment
                    # replica. Multiple envs (one per weight format)
                    # are built concurrently. RuntimeDeployment then invokes
                    # ``bioimageio.core.test_description`` which does
                    # its own env-existence check (``mamba run -n
                    # <hash> python --version``) and finds the envs
                    # already present on the shared PVC-backed HOME,
                    # so ``mamba env create`` is a no-op there and the
                    # RuntimeDeployment only spends time on the actual test
                    # inference. If HOME is NOT shared cross-replica
                    # for some reason, RuntimeDeployment falls through to
                    # its normal env-create flow — graceful degrade
                    # to pre-1.10.0 behavior with no correctness gap.
                    if custom_environment:
                        # Before the wait for a build that would not be allowed.
                        alias = model_id.rsplit("/", 1)[-1]
                        await asyncio.to_thread(may_run, alias, True)
                        self._update_test_job(job, state="env_setup")
                        needed_envs = await self._prebuild_conda_envs(
                            rdf_path=package.source,
                            model_id=model_id,
                            job=job,
                        )

                    self._update_test_job(job, state="running")
                    test_report = await self._test_on_a_part(
                        rdf_path=package.source,
                        custom_environment=custom_environment,
                        python_env=_python_env_for(model_id),
                    )
                    logger.info(f"✅ Model test completed for '{model_id}'.")

                    # A completed run that would wipe out a model's passing
                    # public verdict is re-run once before we believe it. A
                    # transient node fault almost never repeats; a genuinely
                    # broken model always does. Only the drop to score 0 is
                    # retried — that is the transition that tarnishes the
                    # collection, and partial score changes are far more likely
                    # to be real. If the second run fails too we publish it, but
                    # do not trust it as the cached answer: a wedged GPU node
                    # fails both attempts identically.
                    if self._compute_report_score(test_report) == 0.0:
                        prior = await self._read_published_report(
                            model_id.rsplit("/", 1)[-1], stage
                        )
                        if prior and self._compute_report_score(prior) > 0.0:
                            logger.warning(
                                f"⚠️ Test of '{model_id}' would drop a passing "
                                "published verdict to zero — re-running once "
                                "before publishing."
                            )
                            test_report = await self._test_on_a_part(
                                rdf_path=package.source,
                                custom_environment=custom_environment,
                                python_env=_python_env_for(model_id),
                            )
                            if self._compute_report_score(test_report) == 0.0:
                                report_is_trustworthy = False
                                logger.warning(
                                    f"⚠️ Re-run of '{model_id}' failed too; "
                                    "publishing it but not caching it as the "
                                    "model's standing answer."
                                )
                            else:
                                logger.info(
                                    f"✅ Re-run of '{model_id}' passed — the "
                                    "first failure was not the model."
                                )
                except Exception as e:
                    error_traceback = traceback.format_exc()
                    logger.warning(
                        f"⚠️ Model test failed for '{model_id}': {str(e)}. Generating fallback report."
                    )
                    should_cache_report = False
                    report_is_trustworthy = False

                    # Load RDF from package for fallback report
                    try:
                        async with aiofiles.open(package.source, "r") as f:
                            rdf_content = await f.read()
                            rdf = await asyncio.to_thread(yaml.safe_load, rdf_content)
                            artifact_type = rdf.get("type")
                    except Exception as rdf_error:
                        logger.error(
                            f"⚠️ Failed to load RDF for fallback report: {rdf_error}"
                        )
                        artifact_type = None

                    # Generate fallback test report
                    #! WARNING: Ensure that bioimageio.core and bioimageio.spec versions are the same in the EntryDeployment and RuntimeDeployment environments
                    test_report = {
                        "name": "bioimageio format validation",
                        "source_name": package.source,
                        "id": model_id,
                        "type": artifact_type,
                        "format_version": current_versions.get(
                            "bioimageio.spec", "unknown"
                        ),
                        "status": "failed",
                        "details": [{"errors": [{"msg": error_traceback}]}],
                        "env": [
                            [
                                "bioimageio.core",
                                current_versions.get("bioimageio.core", "unknown"),
                                "",
                                "",
                            ],
                            [
                                "bioimageio.spec",
                                current_versions.get("bioimageio.spec", "unknown"),
                                "",
                                "",
                            ],
                        ],
                        "saved_conda_list": "",
                    }

                    if isinstance(e, EnvBuildError):
                        # Say what failed in words a contributor can act on:
                        # the environment could not be built, which is not a
                        # verdict on the model (row 1687).
                        meta = dict(
                            (job.get("custom_env") or {}).get(e.weight_format) or {}
                        )
                        test_report["environment_build"] = {
                            "status": "failed",
                            "weight_format": e.weight_format,
                            "env_name": e.env_name,
                            "python_cap": meta.get("python_cap"),
                            "error": str(e)[-2000:],
                        }
                        test_report["details"] = [
                            {
                                "name": "environment build",
                                "status": "failed",
                                "errors": [
                                    {
                                        "msg": (
                                            "The model's declared environment could not "
                                            "be built, so the model itself was NOT "
                                            "tested. This is an environment-build "
                                            f"failure, not a model failure: {e}"
                                        )
                                    }
                                ],
                            },
                            {"errors": [{"msg": error_traceback}]},
                        ]
                    logger.warning(
                        f"⚠️ Generated fallback test report for '{model_id}' due to test error."
                    )
                finally:
                    # Release conda envs once the GPU run is done (success or
                    # failure) so eviction can reclaim them again.
                    self._release_inuse_envs(needed_envs)

                # Inside ``if should_run_test`` on purpose: a cache hit must keep
                # the provenance of the run that produced it, not be relabelled
                # with whichever replica served the cache.
                test_report = self._stamp_runtime_versions_in_test_env(
                    test_report, current_versions
                )

                # Add tested_at timestamp to the test report so the report is self-contained.
                test_report["tested_at"] = tested_at

                # Label which environment the test actually ran in. Uses the
                # possibly-downgraded ``custom_environment`` (a model that
                # declares no environment.yaml falls back to standard above),
                # so the label reflects reality, not just the request.
                test_report["test_environment"] = (
                    "custom" if custom_environment else "standard"
                )
                # Per weight format: the env it ran in, the python that env
                # resolved to, and whether an open python bound was capped.
                if custom_environment and job.get("custom_env"):
                    test_report["custom_env"] = job["custom_env"]

                # Tags the RUN, not the verdict — ``status`` already carries the
                # verdict. False means "the test did not really happen here",
                # which keeps the report out of the collection and out of the
                # cache's answer slot.
                test_report["report_is_trustworthy"] = report_is_trustworthy

            # Record the model artifact's last file-change time in the report
            # so consumers can tell whether a stored report is current with the
            # artifact. Set on both the fresh and the cached path.
            test_report["latest_remote_modified"] = package.latest_remote_modified

            # ``id`` is optional in an RDF, so core emits null for models that
            # omit it and consumers keyed on the field drop the whole report.
            # Stamp it from the identity we were called with; the bare alias is
            # what core writes when the RDF does carry one.
            test_report["id"] = model_id.rsplit("/", 1)[-1]

            # Persist to disk for fresh successful runs and for reports
            # reused from the collection, so the next run loads from disk
            # instead of re-fetching the report from the collection.
            if should_cache_report:
                try:
                    cache_data = {
                        "test_report": test_report,
                        "latest_remote_modified": package.latest_remote_modified,
                        "custom_environment": custom_environment,
                    }
                    async with aiofiles.open(test_report_path, "w") as f:
                        await f.write(json.dumps(cache_data, indent=2))
                    logger.info(f"💾 Test report cached for model '{model_id}'")
                except (OSError, IOError) as e:
                    logger.warning(
                        f"⚠️ Failed to cache test report for '{model_id}': {e}"
                    )

            # The fallback report records that our own test run died, not that
            # the model is broken. Publishing it would overwrite the model's
            # durable public verdict with an artefact of our infrastructure.
            published = False
            if not report_is_trustworthy:
                logger.warning(
                    f"⚠️ Not publishing the fallback report for '{model_id}': "
                    "the test did not run, so it is not a verdict on the model."
                )
            elif not await self._caller_may_publish(model_id, caller):
                logger.info(
                    f"🔒 Not publishing the report for '{model_id}': caller "
                    f"{self._caller_label(caller)} has no write grant on the "
                    f"model or on '{self._MODELS_COLLECTION}'. The report is "
                    "returned to the caller regardless."
                )
            else:
                published = await self._upload_test_report(model_id, stage, test_report)
            test_report["published"] = published

        return test_report

    async def _read_published_report(
        self, model_alias: str, stage: bool
    ) -> Optional[dict]:
        """Fetch the published test report for a model from the collection.

        The report artifact is world-readable, so this is a plain HTTP GET
        of the committed file — no artifact-manager RPC. Slot-aware:
        ``staged/test_report.json`` when ``stage=True`` else
        ``published/test_report.json``. Returns ``None`` when the artifact
        or slot does not exist yet, so callers fall through to a fresh test.
        """
        slot = "staged" if stage else "published"
        url = (
            f"{self.server_url}/{self._TEST_REPORTS_WORKSPACE}/artifacts/"
            f"test-report-{model_alias}/files/{slot}/test_report.json"
        )
        try:
            response = await self.model_cache._get_url_with_retry(url, params=None)
            if response.status_code != 200:
                return None
            return response.json()
        except Exception:
            return None

    def _compute_report_score(self, test_report: dict) -> float:
        """Nested ranking score for a published model's test report.

        0 unless the format is valid; then +1 (valid format), +2 on top of
        that when the default-environment inference check passed, +4 on top
        of THAT when reproducibility passed, plus metadata completeness
        (0..1). Tier gaps exceed the max metadata bonus, so a higher tier
        always outranks a lower one.

        Each tier presupposes the one below it, and the code enforces that:
        +4 is granted only together with +2. A score at or above
        ``_INFERENCE_PASS_SCORE`` is what ``search_models`` offers as
        runnable, and +2 is the tier that attests "model-runner's default
        environment served this model". A reproducibility pass alone,
        possibly in an environment the model declared for itself, does not
        attest that.

        An ``inference_check`` that did not pass earns nothing, whatever the
        reason. ``skipped`` is worth exactly what ``failed`` is: a skip
        attests nothing about whether the runner can serve the model. The
        same holds for ``unavailable`` and for a report without the field.
        """
        status = test_report.get("status")
        if status not in ("valid-format", "passed"):
            return 0.0
        score = 1.0
        inference_check = test_report.get("inference_check") or {}
        if inference_check.get("status") == "passed":
            score += 2.0
            if status == "passed":
                score += 4.0
        try:
            score += float(test_report.get("metadata_completeness") or 0.0)
        except (TypeError, ValueError):
            pass
        return score

    async def _thumbnail_covers(
        self, model_alias: str, covers: list, stage: bool
    ) -> list:
        """Swap each cover for its thumbnail sibling when the model artifact
        ships one: ``<cover-stem>.thumbnail.<ext>`` (jpg/jpeg preferred over
        png), e.g. ``cover.png`` → ``cover.thumbnail.jpg``. Non-string covers
        and covers without a thumbnail are kept as-is. Returns the covers
        unchanged on any error — a report upload must never fail over cover
        cosmetics.
        """
        try:
            files = await self.artifact_manager.list_files(
                f"{self._TEST_REPORTS_WORKSPACE}/{model_alias}",
                version=("stage" if stage else None),
            )
            names = {(f.get("name") if isinstance(f, dict) else f) for f in files}
            resolved = []
            for cover in covers:
                if not isinstance(cover, str):
                    resolved.append(cover)
                    continue
                stem = cover.rsplit(".", 1)[0] if "." in cover else cover
                thumb = next(
                    (
                        c
                        for c in (
                            f"{stem}.thumbnail.jpg",
                            f"{stem}.thumbnail.jpeg",
                            f"{stem}.thumbnail.png",
                        )
                        if c in names
                    ),
                    cover,
                )
                resolved.append(thumb)
            return resolved
        except Exception as e:
            logger.warning(
                f"⚠️ Thumbnail cover resolution failed for '{model_alias}': {e}"
            )
            return covers

    @staticmethod
    def _caller_label(caller: Optional[Dict[str, Any]]) -> str:
        c = caller or {}
        return repr(c.get("parent") or c.get("id") or c.get("email") or "anonymous")

    @staticmethod
    def _caller_identities(caller: Optional[Dict[str, Any]]) -> List[str]:
        """Every identity a caller may be granted under, most stable first.

        ``id`` is a per-token account (``blossom-account-33066105``) for a
        generated token and only equals the login identity for a direct
        browser login. ``parent`` carries the underlying login
        (``github|49943582``) that minted the token, which is what artifact
        permissions are keyed on — so a token-based caller such as the
        nightly matches on ``parent`` and never on ``id``.
        """
        c = caller or {}
        return [v for v in (c.get("parent"), c.get("id"), c.get("email")) if v]

    async def _caller_may_publish(
        self, model_id: str, caller: Optional[Dict[str, Any]]
    ) -> bool:
        """True when the caller may overwrite this model's public verdict.

        Authorized by a write grant on EITHER the model artifact (uploader,
        developer) or the models collection (bioimage.io reviewers and
        maintainers), so a reviewer stays authorized for a model whose
        per-model permission mirror has not synced.

        Anonymous callers and callers holding only ``'*': 'r'`` or the ``'@'``
        authenticated-user grant get their test run and their report returned;
        only the publish is skipped.

        NOTE the consequence for token scoping: ``parent`` is the human, so a
        token minted for one workspace still publishes here if that human has
        the grant. Workspace-scoping a token does not bound what it can reach
        through this app. Tightening that means also requiring
        ``_MODELS_WORKSPACE`` in the caller's scope, which would lock out any
        caller holding a personal-workspace token — check the nightly first.
        """
        identities = self._caller_identities(caller)
        if not identities:
            return False

        # A caller with read-write on the whole workspace can edit any artifact
        # in it, which no per-artifact permissions dict is obliged to restate.
        workspaces = ((caller or {}).get("scope") or {}).get("workspaces") or {}
        if workspaces.get(self._MODELS_WORKSPACE) in ("rw", "a"):
            return True

        model_alias = model_id.rsplit("/", 1)[-1]
        for artifact_id in (
            f"{self._MODELS_WORKSPACE}/{model_alias}",
            self._MODELS_COLLECTION,
        ):
            try:
                artifact = await self.artifact_manager.read(artifact_id, silent=True)
            except Exception:
                continue
            permissions = (artifact.get("config") or {}).get("permissions") or {}
            if any(
                permissions.get(identity) in self._WRITE_GRANTS
                for identity in identities
            ):
                return True
        return False

    async def _upload_test_report(
        self, model_id: str, stage: bool, test_report: dict
    ) -> None:
        """Publish ``test_report`` to the per-model artifact under the
        ``bioimage-io/test-reports`` collection.

        Writes ``staged/test_report.json`` when ``stage=True`` else
        ``published/test_report.json``, using the app's own workspace token.
        Skipped (report still cached + returned) when the app token is not
        scoped to the ``bioimage-io`` workspace. A per-artifact lock serializes
        a published and a staged upload for the same model so they don't race
        on the artifact's single staging area. Failures are logged and
        swallowed — the report is already cached and returned regardless.
        """
        if not self._test_reports_writable:
            return False

        model_alias = model_id.rsplit("/", 1)[-1]
        report_artifact_id = f"{self._TEST_REPORTS_WORKSPACE}/test-report-{model_alias}"
        slot = "staged" if stage else "published"
        file_path = f"{slot}/test_report.json"

        lock = self._report_locks.setdefault(report_artifact_id, asyncio.Lock())
        async with lock:
            try:
                try:
                    artifact = await self.artifact_manager.read(
                        report_artifact_id, silent=True
                    )
                    manifest = dict(artifact.get("manifest") or {})
                except Exception:
                    manifest = None

                # Skip a redundant commit when the stored report is identical
                # (same ``tested_at`` — e.g. a cache-hit re-run).
                if manifest is not None:
                    try:
                        existing_url = await self.artifact_manager.get_file(
                            report_artifact_id, file_path=file_path
                        )
                        existing = (
                            await self.model_cache._get_url_with_retry(
                                existing_url, params=None
                            )
                        ).json()
                        if float(existing.get("tested_at", -1.0)) == float(
                            test_report.get("tested_at", 0.0)
                        ):
                            logger.info(
                                f"ℹ️ {slot} test report for '{model_alias}' is up to "
                                f"date; skipping upload."
                            )
                            return True
                    except Exception:
                        pass

                # Mirror the model's identifying metadata from the bioimage.io
                # collection so the test-reports collection is self-describing,
                # and record whether the model currently has a committed public
                # version (a non-empty ``versions`` list). Fail closed to
                # unpublished on a read error.
                model_meta = {}
                model_is_published = False
                model_confirmed_unpublished = False
                try:
                    model_artifact = await self.artifact_manager.read(
                        f"{self._TEST_REPORTS_WORKSPACE}/{model_alias}", silent=True
                    )
                    model_is_published = bool(model_artifact.get("versions"))
                    model_confirmed_unpublished = not model_is_published
                    model_manifest = model_artifact.get("manifest") or {}
                    for key in (
                        "name",
                        "id",
                        "description",
                        "id_emoji",
                        "tags",
                        "covers",
                    ):
                        if key in model_manifest:
                            model_meta[key] = model_manifest[key]
                except Exception as e:
                    logger.warning(
                        f"⚠️ Could not copy model metadata for '{model_alias}': {e}"
                    )

                if "covers" in model_meta:
                    model_meta["covers"] = await self._thumbnail_covers(
                        model_alias, model_meta["covers"], stage
                    )

                if manifest is None:
                    manifest = await self._create_report_artifact(
                        report_artifact_id, model_alias, model_meta
                    )
                else:
                    manifest.update(model_meta)

                if not stage:
                    manifest["score"] = self._compute_report_score(test_report)
                    # Peak GPU memory, beside ``score``, so the website reads it
                    # from the manifest it already lists rather than fetching a
                    # file per model. Written only when the runtime actually
                    # measured it: an ABSENT key means unknown, which is the
                    # normal state for every model until it is next tested, and
                    # unknown is not zero. A stale measurement is never left
                    # behind — if this run could not measure, the old value is
                    # dropped rather than silently re-attributed to new code.
                    gpu_memory = test_report.get("gpu_memory")
                    if isinstance(gpu_memory, dict):
                        manifest["gpu_memory"] = gpu_memory
                    else:
                        manifest.pop("gpu_memory", None)

                # Type the report from the model's CURRENT published state — a
                # non-empty ``versions`` list, matching the website's
                # ``isPublished = versions.length > 0`` and the public grid's
                # ``type == published-model`` filter. Written whenever the model
                # read succeeds so it self-heals both ways: it stays
                # ``published-model`` across a staged re-test of a still-published
                # model (``versions`` keeps its committed entries while staging),
                # and drops back to ``staged-model`` once the model is
                # unpublished. Keying on the presence of a published report file
                # instead would strand the report at ``published-model`` after an
                # unpublish, since that file is never removed — leaking a phantom
                # card onto the grid. On a read error the type is left untouched
                # (neither state is confirmed); the next successful upload heals.
                edit_kwargs = {"manifest": manifest, "stage": True}
                if model_is_published:
                    edit_kwargs["type"] = "published-model"
                elif model_confirmed_unpublished:
                    edit_kwargs["type"] = "staged-model"
                await self.artifact_manager.edit(report_artifact_id, **edit_kwargs)
                # A model with no committed version keeps no published report:
                # published uploads are blocked upstream, so a leftover published
                # file is never overwritten and would strand the report on the
                # public grid. Drop it (idempotent) only when the model read
                # positively confirmed an empty ``versions`` — never on a read
                # error, which must not destroy a real published report.
                if model_confirmed_unpublished:
                    try:
                        await self.artifact_manager.remove_file(
                            report_artifact_id,
                            file_path="published/test_report.json",
                        )
                    except Exception:
                        pass
                upload_url = await self.artifact_manager.put_file(
                    report_artifact_id, file_path=file_path
                )
                async with httpx.AsyncClient(timeout=30) as client:
                    response = await client.put(
                        upload_url, data=json.dumps(test_report)
                    )
                    response.raise_for_status()
                await self.artifact_manager.commit(report_artifact_id)
                logger.info(
                    f"📤 Published {slot} test report for '{model_alias}' to "
                    f"'{report_artifact_id}'."
                )
                return True
            except Exception as e:
                logger.warning(
                    f"⚠️ Failed to publish test report for '{model_alias}' to "
                    f"'{report_artifact_id}': {e}"
                )
                return False

    async def _create_report_artifact(
        self, report_artifact_id: str, model_alias: str, manifest: dict
    ) -> dict:
        """Create the per-model report artifact under the test-reports
        collection, tolerating a concurrent creator by re-reading on failure.

        ``manifest`` carries the model's identifying metadata copied by the
        caller; a minimal name is substituted only when that copy came back
        empty, since the artifact manager requires a non-empty manifest.
        Returns the manifest the artifact was created with.
        """
        manifest = dict(manifest) or {"name": f"test-report-{model_alias}"}
        try:
            await self.artifact_manager.create(
                parent_id=self._TEST_REPORTS_COLLECTION,
                alias=f"test-report-{model_alias}",
                type="staged-model",
                manifest=manifest,
            )
            logger.info(f"🆕 Created report artifact '{report_artifact_id}'.")
        except Exception:
            # A concurrent call likely created it first; confirm it now exists,
            # else re-raise so the caller logs a real failure.
            await self.artifact_manager.read(report_artifact_id, silent=True)
        return manifest

    @bioengine.method
    async def get_test_status(
        self,
        test_run_id: str = Field(
            ...,
            description="Run id returned by ``test()``.",
        ),
    ) -> Dict[str, Union[str, float, dict, None]]:
        """Return the shared progress dict for a test run.

        Response shape (same schema as ``get_infer_status``)::

            {
              "state":          str,          # queued / model_download / env_setup /
                                              # running / completed / failed / cancelled
              "submitted_at":   float,        # ts when the run was queued
              "completed_at":   float | None, # ts when finished, None until then
              "result":         dict | None,  # test report on success,
                                              # {"error": str} on failure
              "error":          str | None,   # the same error, or None
              "stages": {                     # per-stage timeline + queue position
                "model_download": {"start": float|None, "end": float|None},
                "env_setup": {"start": float|None, "end": float|None,
                              "queue_position": int|None},  # single-slot env-build queue
                "run":       {"start": float|None, "end": float|None,
                              "queue_position": int|None},  # combined test+infer GPU queue
              },
            }

        ``queue_position`` inside a stage is non-None only while the job is
        in that stage: 0 = executing or next, N = N jobs ahead (up to 2 GPU jobs
        may run at once, so ``run`` can drop 2→0). It counts by arrival. While a
        job waits for the GPU, ``run`` has ``others_first_max_s`` too: for so many
        seconds at most, later calls for the loaded model go first.

        Runs are held for 24 hours after completion, then dropped. The
        registry is per-Entry replica and in-memory — a run started on
        one replica is unknown to others, and replica restarts drop
        everything.
        """
        job = self._test_jobs.get(test_run_id)
        if job is None:
            if test_run_id.startswith("ij-"):
                raise KeyError(
                    f"{test_run_id!r} is the id of an inference. Use "
                    f"get_infer_status(request_id={test_run_id!r})."
                )
            raise KeyError(
                f"Unknown test_run_id {test_run_id!r}. Runs live in-memory per "
                f"Entry replica and expire 24 hours after completion. Start a "
                f"fresh run via test()."
            )
        return self._job_progress(job)

    @bioengine.method
    async def cancel_request(
        self,
        request_id: str = Field(
            ...,
            description="Id returned by ``test()`` (``tj-…``) or ``infer()`` (``ij-…``).",
        ),
    ) -> Dict[str, Union[str, bool]]:
        """Cancel a pending or in-flight ``test()`` / ``infer()`` request.

        Best-effort: cancels the background orchestration task and marks the
        request ``cancelled`` (a terminal state, ``result={"error":
        "cancelled"}``). A GPU call already dispatched to RuntimeDeployment is
        not force-killed — it runs to completion on the replica and its result
        is discarded; the test path's conda-env hold is released by its
        ``finally`` and the infer path's staged inputs are deleted here.

        Routing is by id prefix (``tj-`` test, ``ij-`` infer). An already
        finished request is a no-op (``cancelled: False``). Unknown ids raise
        ``KeyError`` — test runs live in-memory per Entry replica, infer
        requests are backed by shared storage, and both expire after their
        TTL.

        Returns ``{"request_id", "state", "cancelled"}``.
        """
        if request_id.startswith("tj-"):
            registry = self._test_jobs
        elif request_id.startswith("ij-"):
            registry = self._infer_jobs
        else:
            registry = (
                self._test_jobs if request_id in self._test_jobs else self._infer_jobs
            )
        job = registry.get(request_id)
        if job is None:
            raise KeyError(
                f"Unknown request_id {request_id!r}. An inference is kept for "
                f"{self._INFER_JOBS_TTL_SEC // 60} minutes after completion, a test "
                f"for 24 hours or until the service restarts."
            )

        if job["state"] in ("completed", "failed", "cancelled"):
            return {
                "request_id": request_id,
                "state": job["state"],
                "cancelled": False,
            }

        task = job.get("_task")
        if task is not None and not task.done():
            task.cancel()

        is_infer = registry is self._infer_jobs
        update = self._update_infer_job if is_infer else self._update_test_job
        if is_infer and self._inference_dir is not None:
            await asyncio.to_thread(
                shutil.rmtree,
                str(self._inference_dir / request_id),
                ignore_errors=True,
            )
        update(job, state="cancelled", result={"error": "cancelled"})
        if is_infer:
            # After the purge, so the dir it re-creates holds only the record.
            await self._persist_infer_job(job)

        logger.info(f"🛑 Cancelled request {request_id!r}.")
        return {"request_id": request_id, "state": "cancelled", "cancelled": True}

    @bioengine.method
    async def get_upload_url(
        self,
        file_type: SUPPORTED_FILES_TYPES = Field(
            ...,
            description='File type for the upload. Supported types: ".npy" (NumPy array), ".png" (PNG image), ".tiff"/".tif" (TIFF image), ".jpeg"/".jpg" (JPEG image)',
        ),
    ) -> Dict[str, str]:
        """
        Request a presigned upload URL for uploading an input image to temporary storage.

        Creates a unique temporary file in BioEngine S3 storage with a 1-hour TTL.
        Upload the file to the returned URL via an HTTP PUT request, then pass the
        returned ``file_path`` as the ``inputs`` parameter of the ``infer`` endpoint.

        Returns:
            Dictionary containing:
            - upload_url: Presigned URL for uploading the file via HTTP PUT
            - file_path: Unique temporary file path to reference the uploaded file

        Example::
            import httpx, imageio.v3 as iio, io

            result = await model_runner_service.get_upload_url(file_type=".png")
            buf = io.BytesIO()
            iio.imwrite(buf, image, extension=".png")
            async with httpx.AsyncClient() as client:
                await client.put(result["upload_url"], content=buf.getvalue())
            request_id = await model_runner_service.infer(
                model_id="...", inputs=result["file_path"]
            )
            # infer returns an id, not the output: poll get_infer_status(request_id)
        """
        if self._is_anonymous:
            raise RuntimeError(
                "Upload is unavailable: this model-runner was deployed without a "
                "HYPHA_TOKEN and runs in public read-only mode. Pass an ndarray or "
                "a public image URL to infer() directly, or redeploy the runner "
                "with --hypha-token to enable S3 uploads."
            )

        unique_id = str(uuid.uuid4())
        file_path = f"temp/{unique_id}{file_type}"

        logger.info(f"📤 Requesting presigned upload URL for '{file_path}'...")

        try:
            upload_url = await self.s3_controller.put_file(
                file_path=file_path,
                ttl=3600,  # 1-hour TTL
            )
        except Exception as e:
            raise RuntimeError(
                f"Failed to get upload URL for temporary file '{file_path}': {e}"
            ) from e

        logger.info(f"✅ Presigned upload URL generated for '{file_path}'.")
        return {"upload_url": upload_url, "file_path": file_path}

    async def _rdf_for_preflight(self, model_id: str) -> Any:
        """The description from the copy here, if that was looked at a moment ago."""

        def read() -> Any:
            folder = self.model_cache.fresh_copy(model_id.rsplit("/", 1)[-1])
            for name in ("bioimageio.yaml", "rdf.yaml") if folder else ():
                if (folder / name).is_file():
                    # What cannot be read here is asked for instead.
                    with contextlib.suppress(OSError, ValueError, yaml.YAMLError):
                        return yaml.safe_load((folder / name).read_text("utf-8"))
                    break
            return None

        rdf = await asyncio.to_thread(read)
        if isinstance(rdf, dict):
            return rdf
        return await self.get_model_rdf(model_id=model_id)

    async def _read_rdf_for_preflight(self, model_id: str) -> tuple:
        """Read the RDF the two ``infer`` pre-checks share. Returns
        ``(model_rdf, checks_skipped)``.

        ``model_rdf`` is ``None`` when it could not be read, which is what makes
        both pre-checks skip themselves — they are each guarded on
        ``isinstance(model_rdf, dict)``. ``checks_skipped`` is ``None`` unless
        BOTH attempts failed, in which case it is the record the caller is owed.

        "Failed" includes RETURNING A NON-MAPPING, not only raising: the guards
        downstream test for a dict, so anything else is a skipped check wearing
        the costume of a successful read. See ``NonDictRDF``.

        Separate from ``infer`` so the retry and the record are testable without
        standing up storage, a runtime handle and a queue: the behaviour that
        regressed is entirely in here.
        """
        model_rdf = None
        attempts = 0
        started = time.monotonic()
        for attempt_timeout in (
            _PREFLIGHT_RDF_TIMEOUT_S,
            _PREFLIGHT_RDF_RETRY_TIMEOUT_S,
        ):
            attempts += 1
            try:
                model_rdf = await asyncio.wait_for(
                    self._rdf_for_preflight(model_id),
                    timeout=attempt_timeout,
                )
                if not isinstance(model_rdf, dict):
                    # NOT a successful read. Both pre-checks test for a dict, so
                    # returning this would skip them exactly as a timeout does,
                    # and silently. Clear it first: the final ``return`` below
                    # must never hand a non-mapping back.
                    bad_type = type(model_rdf).__name__
                    model_rdf = None
                    raise NonDictRDF(f"the RDF read returned {bad_type}, not a mapping")
                return model_rdf, None
            except Exception as rdf_error:
                elapsed = time.monotonic() - started
                logger.warning(
                    f"⚠️ RDF pre-check read for '{model_id}' failed on attempt "
                    f"{attempts} after {elapsed:.2f}s: "
                    f"{type(rdf_error).__name__}: {rdf_error}"
                )
                # A transient the retry survives leaves NOTHING behind: the checks
                # did run, so the caller has nothing to be told.
                if attempts == 1:
                    continue
                logger.warning(
                    f"⚠️ Could not read the RDF for '{model_id}' before queueing, "
                    f"so neither the input fit nor the output extent was "
                    f"pre-checked: {type(rdf_error).__name__} after {attempts} "
                    f"attempts in {elapsed:.2f}s"
                )
                return None, {
                    # BOTH names, because one failed read skips both checks.
                    "checks": ["input_fit", "output_extent"],
                    "reason": "rdf_unreadable",
                    # The exception CLASS only. A message can carry a URL and
                    # this field is public.
                    "error": type(rdf_error).__name__,
                    "attempts": attempts,
                    "seconds": round(elapsed, 2),
                }
        # Unreachable: the loop either returns or exhausts into the branch above.
        return model_rdf, None

    # === Models this runner cannot serve in its default environment =========
    #
    # Two sources, one refusal. The test report is the authoritative one: every
    # report written by this version of the app carries an ``inference_check``
    # measured in the DEFAULT environment, for custom-environment models too,
    # so ``failed`` there is a measurement that the runner cannot serve the
    # model. The LEARNED RECORD covers the models whose published reports
    # PREDATE that change and still read ``skipped`` — the first ``infer`` that
    # fails on a missing dependency writes it, and later calls are refused up
    # front. Both are needed: the report only becomes truthful about a given
    # model once someone re-runs ``test`` on it.
    #
    # BOTH are gated on the model declaring its own environment, read off the
    # RDF by the one definition in ``runtime``. That is not decoration: the
    # refusal TELLS the user their model declares an environment this runner
    # does not serve in, and a message that says so about a model that declares
    # nothing is a false claim — the same flag-vs-model confusion that put
    # "model declares its own environment" into reports for models that did not
    # not. It also bounds the blast radius: a transient import failure in
    # the runtime itself can only ever be recorded against a model whose own
    # declaration explains it.
    #
    # EVERY path FAILS OPEN. An unreadable RDF, an unreachable report, an
    # unparseable record file and an uninitialised replica all queue the job
    # exactly as before. A refusal that fires on a guess withholds work the
    # runner would have completed, which is strictly worse than the slow
    # failure it replaces.

    def _load_unservable_records(self) -> Dict[str, dict]:
        """Everything this runner has learned it cannot serve, by model id.

        Synchronous file read, called through ``asyncio.to_thread``. Returns
        ``{}`` for every failure mode there is — no file yet, a half-written
        file, a file holding something that is not an object — because the
        alternative is refusing to serve anything over a corrupt cache of a
        refusal.
        """
        if self._unservable_path is None:
            return {}
        try:
            with open(self._unservable_path, "r") as f:
                data = json.load(f)
        except (OSError, ValueError):
            return {}
        if not isinstance(data, dict):
            return {}
        return {k: v for k, v in data.items() if isinstance(v, dict)}

    def _write_unservable_record(
        self, model_id: str, remote_modified: float, dependency_error: str
    ) -> None:
        """Record that ``model_id`` at ``remote_modified`` failed on a missing
        dependency in the default environment.

        Read-modify-write, written to a sibling temp file and ``os.replace``d
        into place, so a reader never sees a half-written file and a replica
        killed mid-write leaves the previous contents intact.

        Two Entry replicas writing concurrently is last-writer-wins on the
        whole file, so one of them can lose a record. That is deliberate: the
        loser is re-learned by the next failed call on that model, and the
        alternative — a lock file on a shared PVC, which must then be made
        robust against a replica that dies holding it — buys a guarantee this
        does not need.
        """
        if self._unservable_path is None:
            return
        records = self._load_unservable_records()
        records[model_id] = {
            "latest_remote_modified": remote_modified,
            "error": dependency_error,
            "recorded_at": time.time(),
            # The environment that failed is THIS runner version's. See
            # ``_unservable_environment_error``.
            "runner_version": os.environ.get("HYPHA_ARTIFACT_VERSION"),
        }
        if len(records) > self._UNSERVABLE_RECORD_LIMIT:
            ordered = sorted(
                records.items(), key=lambda kv: kv[1].get("recorded_at") or 0.0
            )
            records = dict(ordered[-self._UNSERVABLE_RECORD_LIMIT :])
        tmp_path = self._unservable_path.with_name(self._unservable_path.name + ".tmp")
        try:
            with open(tmp_path, "w") as f:
                json.dump(records, f)
            os.replace(tmp_path, self._unservable_path)
        except OSError as e:
            logger.warning(
                f"⚠️ Could not record '{model_id}' as unservable in the default "
                f"environment ({e}); the next call will have to learn it again."
            )

    async def _published_remote_modified(self, model_id: str) -> float:
        """The version of the package the SERVER publishes now, or ``0.0``.

        Fetched, not read off the local cache. The record is keyed on the
        version that failed, and the only way to learn that a re-upload has
        replaced it is to ask the server: the local ``.file_metadata.json`` is
        refreshed only by a download, and a refused call never downloads --
        so a check against the local copy refuses the fixed version for as
        long as the old one stays cached (review round 1 on #1102, finding 1).

        ``0.0`` means unknown, and every caller treats it as "do not refuse":
        a record can only be acted on when it is known to describe the
        version that is published now.
        """
        try:
            return float(await self.model_cache.remote_package_version(model_id))
        except Exception as e:
            logger.warning(
                f"⚠️ Could not read the published package version for "
                f"'{model_id}' ({type(e).__name__}: {e}); not consulting the "
                f"unservable record."
            )
            return 0.0

    async def _published_inference_check(self, model_id: str) -> Optional[dict]:
        """The published report's default-environment ``inference_check``, with the
        version of the model that it is about as ``latest_remote_modified``.

        ``None`` when there is no published report, when it carries no such
        field, or when the fetch failed — all of which mean "nothing measured",
        not "measured and fine".

        Memoised for ``_INFERENCE_CHECK_MEMO_TTL_S`` because this runs on the
        ``infer`` hot path and the report body is ~50 KB, while the answer
        changes only when someone re-runs ``test`` on the model.
        """
        alias = model_id.rsplit("/", 1)[-1]
        now = time.monotonic()
        cached = self._inference_check_memo.get(alias)
        if cached is not None and cached[0] > now:
            return cached[1]
        try:
            report = await self._read_published_report(alias, stage=False)
        except Exception as e:
            logger.warning(
                f"⚠️ Could not read the published report for '{model_id}' "
                f"({type(e).__name__}: {e}); not pre-checking its environment."
            )
            return None
        check = (report or {}).get("inference_check")
        if isinstance(check, dict):
            about = report.get("latest_remote_modified")
            check = {**check, "latest_remote_modified": about}
        else:
            check = None
        self._inference_check_memo[alias] = (
            now + self._INFERENCE_CHECK_MEMO_TTL_S,
            check,
        )
        return check

    async def _unservable_environment_error(
        self, model_id: str, model_rdf: Optional[dict]
    ) -> Optional[str]:
        """Why ``infer`` cannot serve this model here, or ``None``.

        The report is consulted first and wins both ways: a measured
        ``passed`` in the default environment clears any learned record, since
        a measurement of the model running beats a remembered failure of it.
        """
        if not rdf_declares_own_environment(model_rdf):
            return None

        check = await self._published_inference_check(model_id)
        status = (check or {}).get("status")
        if status == "failed":
            # Refuse only on a DEPENDENCY error, the same rule D1 records by.
            # The refusal says "this runner's environment lacks something the
            # model needs"; a check that failed by timing out, running out of
            # memory or being killed measured nothing of the kind, and naming
            # it as an environment limitation would refuse a model this runner
            # can serve, with a false reason, until someone re-tests it
            # (review round 1 on #1102, finding 2). Such a report is treated
            # like any other non-measurement and falls through to the record.
            dependency_error = _dependency_error_in((check or {}).get("error"))
            if dependency_error is not None:
                about = check.get("latest_remote_modified")
                # A report without a version is from before reports named it.
                if about is None or about == await self._published_remote_modified(
                    model_id
                ):
                    return _unservable_environment_refusal(model_id, dependency_error)
                # The author has published another version since, or it cannot be
                # read: this report says nothing about it.
        elif status == "passed":
            # Measured to run here. Nothing learned may override that.
            return None

        records = await asyncio.to_thread(self._load_unservable_records)
        record = records.get(model_id)
        if not record:
            # The common case pays for no network round-trip.
            return None
        remote_modified = await self._published_remote_modified(model_id)
        if not remote_modified:
            return None
        if record.get("latest_remote_modified") != remote_modified:
            return None
        # A record describes the default environment of the runner version
        # that learned it. HOME outlives a redeploy, so without this a record
        # learned before a fix that SUPPLIES the missing module (row 1651:
        # empanada for stupendous-sheep) refused the model for ever on the
        # fixed runner. A record from another version (or one written before
        # this field existed) measured a different environment: not acted on,
        # and the next failed call on this version re-learns it if it still
        # applies.
        if record.get("runner_version") != os.environ.get("HYPHA_ARTIFACT_VERSION"):
            return None
        return _unservable_environment_refusal(
            model_id, str(record.get("error") or "a missing dependency")
        )

    @staticmethod
    def _own_environment_possible(model_id: str) -> None:
        """Say at once when this server cannot build the environment of a model."""
        if resolve_conda_binary() is None:
            raise RuntimeError(
                f"This server has none of {', '.join(CONDA_IMPLEMENTATIONS)}, so it "
                f"cannot build the environment that {model_id!r} names. Leave "
                "custom_environment out, or use a server that has one."
            )
        may_run(model_id.rsplit("/", 1)[-1], build=True)

    @staticmethod
    def _own_environment_weights(
        model_id: str, rdf_path: str, weights_format: Optional[str]
    ) -> str:
        """The weight format that ``infer`` runs in the environment that it names."""
        named = weights_with_own_environment(rdf_path)
        if not named:
            raise ValueError(
                f"The model {model_id!r} names no environment of its own. Leave "
                "custom_environment out."
            )
        if weights_format:
            if weights_format in named:
                return weights_format
            raise ValueError(
                f"The {weights_format!r} weights of {model_id!r} name no environment of "
                f"their own; these do: {', '.join(named)}."
            )
        if len(named) > 1:
            raise ValueError(
                f"Several weights of {model_id!r} name an environment of their own: "
                f"{', '.join(named)}. Please choose one with weights_format."
            )
        return named[0]

    async def _note_unservable_environment(
        self, model_id: str, rdf_path: Optional[str], remote_modified: float, error: str
    ) -> None:
        """Learn from a failed ``infer`` run, when there is anything to learn.

        Records nothing unless ALL THREE hold: the failure carries an
        import/dependency error, the model declares its own environment, and a
        package version is known to key the record to. Any other failure — an
        OOM, a shape error, a CUDA fault, a timeout — leaves the model exactly
        as callable as it was.
        """
        dependency_error = _dependency_error_in(error)
        if dependency_error is None or not remote_modified:
            return
        if not rdf_path or not await asyncio.to_thread(
            model_declares_own_environment, rdf_path
        ):
            return
        await asyncio.to_thread(
            self._write_unservable_record,
            model_id,
            remote_modified,
            dependency_error,
        )
        logger.warning(
            f"📝 Recorded '{model_id}' as unservable in this runner's default "
            f"environment ({dependency_error}). Later infer() calls on this "
            f"version are refused up front; a re-upload clears the record."
        )

    @bioengine.method
    async def infer(
        self,
        model_id: str = Field(
            ...,
            description="Unique identifier of the published bioimage.io model, either the "
            "bare alias ('ambitious-ant') or fully qualified ('bioimage-io/ambitious-ant')",
        ),
        inputs: Union[np.ndarray, Dict[str, Union[np.ndarray, str]], str] = Field(
            ...,
            description="Input data as numpy array, dictionary mapping input names to arrays/strings, or a single string. "
            "Accepted string formats: a direct HTTP/HTTPS URL (fetched as-is) or a temporary file path returned by "
            "``get_upload_url`` (resolved via S3 storage). "
            "The array must have every axis the model declares, in the declared order, and an allowed size on each: "
            "read ``inputs[].axes`` (and ``shape``) of ``get_model_rdf`` first. No axis is added and nothing is resized, so a "
            "2-D image usually needs a batch and a channel axis. The order differs between models: (batch, channel, y, x) "
            "for many, (batch, y, x, channel) for StarDist. Pad the image to an allowed size and crop the output back. "
            "Models with a cellpose_* postprocessing step tile a larger image themselves, so send it whole. "
            "The model's declared preprocessing is applied here, so do not repeat it. "
            "For single-input models, provide a np.ndarray or a string. "
            "For multi-input models, provide a dict with input names as keys; each value may be a np.ndarray or a string.",
        ),
        weights_format: Optional[str] = Field(
            None,
            description='Preferred model weights format ("pytorch_state_dict", "torchscript", "onnx", "tensorflow_saved_model"). If None, automatically selects best available.',
        ),
        default_blocksize_parameter: Optional[int] = Field(
            None,
            description="Override default tiling block size for memory management. Larger values use more memory but may be faster. Only applicable for models supporting tiled inference.",
        ),
        sample_id: Optional[str] = Field(
            "sample",
            description="Identifier for this inference request, used for logging and debugging",
        ),
        cache: Literal["skip", "check", "reuse"] = Field(
            "check",
            description="Model-cache policy: "
            "'check' (default) verifies the cached package against upstream, "
            "a warm model too, and re-downloads if stale, but at most once a "
            "minute for each model: for up to one minute after a new version is "
            "published the answer may still come from the version before. Use "
            "'skip' to be sure of the newest version (``test`` always looks). "
            "'skip' forces a complete re-download and reload even if "
            "the model is warm; 'reuse' trusts the local cache and any warm "
            "model as-is with no freshness round-trip.",
        ),
        preprocessing: Optional[Dict[str, Optional[dict]]] = Field(
            None,
            description="Per-request overrides of the model's declared "
            "preprocessing, as {op_id: {kwarg: value}} (e.g. "
            '{"scale_range": {"min_percentile": 1.0, "max_percentile": 99.0}}). '
            "A value of None drops the op instead of patching it. Applied to an "
            "in-memory copy of the RDF; the published artifact is never "
            "modified. An op id the model does not declare is an error.",
        ),
        postprocessing: Optional[Dict[str, Optional[dict]]] = Field(
            None,
            description="Per-request overrides of the model's declared "
            "postprocessing, same form as ``preprocessing`` (e.g. "
            '{"cellpose_flow_dynamics": {"flow_threshold": 0.4, '
            '"cellprob_threshold": 0.0, "min_size": 15}}). Dropping an op with '
            "None returns the model's raw output — "
            '{"cellpose_flow_dynamics": None} yields Cellpose-4 flow fields.',
        ),
        custom_environment: Optional[bool] = Field(
            False,
            description="If True, the model runs in the conda environment that its own "
            "weights name, and not in the one of this runner. Most models run without "
            "it, also those that name one: use it when infer says that a package is "
            "missing, for example \"No module named 'sam3'\". The first use builds that "
            "environment, which can take many minutes (state 'env_setup'); it is then "
            "kept, also for test(custom_environment=True). An error when the model "
            "names no environment.",
        ),
        return_download_url: Optional[bool] = Field(
            False,
            description="If True, each array in the output is saved to a .npy file in S3 and the output value is a presigned download URL (str) instead of the raw np.ndarray. The URL is valid for 1 hour and is RE-SIGNED automatically if you poll after it expires, so a long-lived poll loop keeps working. "
            "RECOMMENDED FOR HTTP CALLERS: a raw ndarray cannot be JSON-encoded, so over the HTTP route an inline array result fails to encode; this flag is the documented way to get a result you can fetch. The service cannot tell an HTTP caller from an RPC one, so it cannot do this for you. "
            "Left False, a result of up to 4 MB comes back as arrays when the image was sent as an array, and a larger one as URLs. When the image was sent as an address or a file path, the limit is one RPC message, about 260 kB. "
            "A Model Runner deployed without a token (`is_anonymous` in get_status) cannot give URLs: there True is refused, and a result over the limit makes the request `failed`.",
        ),
    ) -> str:
        """
        Submit an inference request and return a ``request_id`` immediately.

        The return value is the id, a string such as ``"ij-…"``, and never the
        output. Poll ``get_infer_status(request_id)`` until ``state`` is
        ``completed``, ``failed`` or ``cancelled``. On ``completed``, ``result`` is
        ``{output_key: array or download URL}``; on ``failed`` it is
        ``{"error": message}``. Submit one request per image; several may be
        submitted before the first has finished.

        The output is what the model's RDF declares, and that is not always a
        label mask. Some models return labels, 0 for background: their output is
        named ``labels`` or ``masks``, or declares ``cellpose_flow_dynamics``.
        Others return probability, boundary, distance or flow maps, and the caller
        turns those into objects; ``get_model_documentation`` often says how.

        Every Cellpose generation runs here, with the same arguments. Models
        older than Cellpose 4 run in a second environment, built from
        ``requirements-cellpose3.txt`` and chosen automatically by model id.

        A request is kept for 1 hour after completion, also across a restart of
        the service.

        **How array outputs come back depends on their size,** and on how the image
        came. When it was sent as an array, a result of up to 4 MB comes back as
        ``{output_key: np.ndarray}``, and a larger one as ``{output_key: presigned
        download URL}``. When it was sent as an address or a file path, the limit is
        one RPC message, about 260 kB, because a caller over plain HTTP cannot be
        given an array. So whoever sends an array and asks for the result over plain
        HTTP has to pass ``return_download_url=True``. A client older than hypha-rpc 0.20.47 may wait for ever for an
        answer above 260 kB: update it, or pass ``return_download_url=True``.

        ``return_download_url=True`` returns URLs at ANY size, and is the
        documented path for an HTTP caller: over HTTP an inline ndarray cannot
        be JSON-encoded, and the service cannot tell an HTTP caller from an RPC
        one, so it cannot choose this for you. It also decides whether the
        ``.npy`` files are kept: left False they are kept, so a URL (when size
        forced one) is a convenience over a result that still exists; set True
        they are deleted and the presigned files are the only copy.

        A URL lives one hour from minting. Poll again to get a fresh one: a poll
        at or near expiry re-mints without re-uploading.

        A Model Runner deployed without a token (``is_anonymous`` in
        ``get_status``) cannot give URLs: a result over the limit makes the
        request ``failed``, and ``return_download_url=True`` is refused.

        Raises:
            ValueError: if ``model_id`` is a URL, the resolved
                inputs are empty / not decodeable, or URLs are asked of a Model
                Runner without a token.
            FileNotFoundError: if a URL / temporary file path is
                provided but the resource does not exist or has expired.
        """
        model_id = self._normalize_model_id(model_id)
        if return_download_url and self._is_anonymous:
            raise ValueError(
                "return_download_url=True needs a Model Runner that was deployed with "
                "a token, and this one was not. Leave it out: a result of up to 4 MB "
                "comes back directly when the image is sent as an array."
            )
        logger.info(f"🤖 Queuing inference for model '{model_id}'...")

        sent = inputs.values() if isinstance(inputs, dict) else [inputs]
        sent_as_array = any(isinstance(one, np.ndarray) for one in sent)

        # Resolve any URL or temporary file path strings to numpy
        # arrays BEFORE handing off — matches the user's spec ("save
        # the image the moment it's received") and surfaces broken
        # URLs to the caller synchronously instead of hiding them in
        # the background task.
        if isinstance(inputs, str):
            inputs = await self._load_image_from_source(inputs)
        elif isinstance(inputs, dict):
            resolved: Dict[str, np.ndarray] = {}
            for key, value in inputs.items():
                if isinstance(value, str):
                    resolved[key] = await self._load_image_from_source(value)
                else:
                    resolved[key] = value
            inputs = resolved

        # Normalize to Dict[str, np.ndarray] so the on-disk layout has
        # one file per input key. A bare ndarray is the "single unnamed
        # input" case: stage it under a sentinel key so the runtime can
        # hand it to bioimageio.core as a bare array, letting core map it
        # to the model's sole input member id. Inventing a real-looking
        # key here (e.g. "input") breaks every model whose input member
        # id differs — v0.4 models key on the input's ``name`` (e.g.
        # "input0"), so a hardcoded "input" is rejected as unexpected.
        if isinstance(inputs, np.ndarray):
            inputs = {SINGLE_INPUT_KEY: inputs}
        if not isinstance(inputs, dict) or not inputs:
            raise ValueError(
                "``inputs`` must resolve to a non-empty dict of numpy arrays."
            )
        for key, value in inputs.items():
            if not isinstance(value, np.ndarray):
                raise ValueError(
                    f"Input {key!r} did not resolve to a numpy array (got "
                    f"{type(value).__name__})."
                )

        # Two pre-checks, one RDF read. The first refuses an input that cannot FIT
        # this model; the second refuses an input whose result this model cannot
        # RETURN. The
        # declared sizes live in the RDF, a small YAML beside the weights, so both
        # share a single HTTP GET rather than the model download plus the queue wait
        # that used to precede the same refusal - measured at 334 s for a 2-D array
        # sent to a 4-axis model. Without the output half, a fixed-output model still
        # tiles and predicts the whole image - 12/12 blocks for 768x1024 against a
        # fixed-256 model - then discards all but one tile and reports success.
        #
        # EVERY half fails OPEN. An RDF this cannot fetch, and an RDF whose layout
        # neither helper can read, queue the job exactly as before: a pre-check that
        # refuses on a guess would reject work the model would have accepted, which
        # is worse than the slow failure it replaces.
        #
        # Failing open is still right, but it USED TO BE SILENT: the caller got a
        # request id and, later, a result that no pre-check had ever looked at, with
        # nothing in the payload saying so. Measured on ``serious-lobster`` at
        # (1,1,768,768): 3 of 445 oversized inputs were accepted and returned a
        # (1,2,256,256) crop, all three inside one ~5-minute window. So the read is
        # retried once, and when BOTH attempts fail the fact is recorded on the job
        # and surfaced by ``get_infer_status`` as ``checks_skipped``.
        if cache == "skip":  # everything anew, the description too
            self.model_cache.forget(model_id.rsplit("/", 1)[-1])
        model_rdf, checks_skipped = await self._read_rdf_for_preflight(model_id)
        if isinstance(model_rdf, dict) and not (
            default_blocksize_parameter is not None or _rdf_is_cellpose(model_rdf)
        ):
            # Both of these route the run through BLOCKED prediction, where core
            # builds on-grid blocks and pads, so an off-grid whole-image size is
            # not a model error and must not be refused here. Round-1 review:
            # without this, a Cellpose-DINO image of 1000x1000 - tiled at 384
            # today - was refused with "Nearest valid size: 496 or 512".
            fit_error = _input_fit_error(model_rdf, inputs)
        else:
            fit_error = None
        if isinstance(model_rdf, dict):
            # No kind of run can make up channels that were not sent.
            fit_error = fit_error or _missing_channels_error(model_rdf, inputs)
            if fit_error:
                logger.info(
                    f"⛔ Refusing inference for '{model_id}' before queueing: "
                    f"{fit_error}"
                )
                raise ValueError(fit_error)
        if isinstance(model_rdf, dict):
            output_error = _unrepresentable_output_error(model_rdf, inputs)
            if output_error:
                logger.info(
                    f"⛔ Refusing inference for '{model_id}' before queueing: "
                    f"{output_error}"
                )
                raise ValueError(output_error)

        # A third pre-check, on the same RDF read: this runner's default
        # environment cannot supply what the model's own declared environment
        # exists to supply, so the run would reach the inference child and die
        # there on an import -- measured at 14.4 s for stupendous-sheep and
        # 38.5 s for naked-rabbit, after the queue wait, with the cause buried
        # in a wrapped stderr tail. Refusing here costs none of
        # that and names what the user can do instead.
        # In the environment of the model itself that is no reason.
        unservable_error = None
        if custom_environment:
            self._own_environment_possible(model_id)
        else:
            unservable_error = await self._unservable_environment_error(
                model_id, model_rdf
            )
        if unservable_error:
            logger.info(
                f"⛔ Refusing inference for '{model_id}' before queueing: "
                f"{unservable_error}"
            )
            raise ValueError(unservable_error)

        job = self._new_infer_job(
            model_id=model_id, return_download_url=bool(return_download_url)
        )
        job["sent_as_array"] = sent_as_array
        # Attach BEFORE the first persist, so a replica replaced between here and
        # the caller's first poll still serves the fact that nothing was checked.
        if checks_skipped:
            job["checks_skipped"] = checks_skipped
        request_id = job["job_id"]
        request_dir = self._inference_dir / request_id
        input_dir = request_dir / "input"
        input_dir.mkdir(parents=True, exist_ok=True)
        await self._persist_infer_job(job)

        # Write inputs as uncompressed .npy — spec is speed over disk
        # space. ``np.save`` writes atomically (single ``open`` +
        # ``write``), and the runtime only touches this dir after we
        # dispatch, so no partial-read race.
        def _save_inputs() -> None:
            for key, arr in inputs.items():
                np.save(str(input_dir / f"{key}.npy"), arr)

        await asyncio.to_thread(_save_inputs)
        logger.info(
            f"💾 Staged {len(inputs)} input tensor(s) for request "
            f"{request_id!r} at {input_dir}"
        )

        # Kick off the background task. Any exception it raises is
        # captured onto the job record — never propagates up through
        # the asyncio task's default exception handler.
        job["_task"] = asyncio.create_task(
            self._execute_infer(
                job=job,
                model_id=model_id,
                weights_format=weights_format,
                default_blocksize_parameter=default_blocksize_parameter,
                sample_id=sample_id,
                cache=cache,
                custom_environment=bool(custom_environment),
                overrides={
                    "preprocessing": preprocessing or {},
                    "postprocessing": postprocessing or {},
                },
            )
        )
        return request_id

    async def _dispatch_predict(self, request_id: str, **call_kwargs) -> None:
        """Call the runtime, bounding only the wait for a free replica.

        Replaces a bare ``await self.runtime.predict_from_disk(...)``, which had
        no deadline in front of a router that had no queue limit — so a request
        the runtime could not place was retried for ever while the job's own
        state said ``running``. Two different saturation signals are turned into
        the same caller-visible refusal:

        * ``BackPressureError`` — the router's queue is full (it now has a
          finite ``max_queued_requests``), raised promptly on dispatch.
        * no ``runtime_received_at`` within ``_ROUTING_DEADLINE_S`` — the
          request was admitted to the queue but never assigned.

        **Only the pre-assignment wait is bounded.** The runtime stamps
        ``runtime_received_at`` before its venv build and before ``_gpu_lock``,
        so while the marker is absent no replica has started work and giving up
        cannot discard any. The moment the marker appears this stops watching
        and waits as long as the prediction takes: a venv build or a queue
        behind another predict is slow, not stuck, and failing it would convert
        a slow queue into lost work.

        If a call we abandoned were somehow assigned afterwards,
        ``predict_from_disk`` checks the input directory FIRST — before it
        stamps any marker, builds any venv or takes the GPU lock — and raises
        ``FileNotFoundError``. So it cannot resurrect a job this already failed,
        and it spends nothing finding that out.

        The directory's absence is NOT the guarantee, and must not be reasoned
        from: the failure path removes the request dir and then re-creates it,
        because persisting the failed record calls ``mkdir(parents=True)``. That
        is why the input check has to be explicit rather than implied.
        """
        try:
            from ray.serve.exceptions import BackPressureError
        except ImportError:  # pragma: no cover - older Ray without the class

            class BackPressureError(Exception):  # type: ignore[no-redef]
                """Never raised; keeps the except clause well-typed."""

        started = time.time()
        # ``request_id`` is a NAMED parameter of this method, so it is NOT in
        # ``call_kwargs`` and must be forwarded explicitly. Omitting it called
        # ``predict_from_disk`` without its required first argument — a
        # TypeError on every inference. No arm caught that until one asked the
        # runtime what it had RECEIVED, because the test double accepted
        # ``**kwargs`` and inspected nothing.
        model = identity(call_kwargs)
        part = await self._choose_part(model)
        call = asyncio.ensure_future(
            self._send_to(
                part,
                lambda runtime, **only_on: runtime.predict_from_disk(
                    request_id=request_id, **only_on, **call_kwargs
                ),
            )
        )
        try:
            while True:
                done, _ = await asyncio.wait({call}, timeout=_ROUTING_POLL_S)
                if part:
                    part = self._really_on(part, request_id, model)
                if done:
                    break
                # A replica has it: stop bounding, however long it now takes.
                if self._runtime_has_received(request_id):
                    break
                waited = time.time() - started
                if waited > _ROUTING_DEADLINE_S:
                    logger.warning(
                        f"⏳ Request {request_id!r} never reached an inference "
                        f"replica in {waited:.0f}s (runtime saturated); "
                        f"refusing it instead of waiting indefinitely."
                    )
                    call.cancel()
                    raise _busy_retry_later_error(request_id, waited)
            return await call
        except BackPressureError as exc:
            raise _busy_retry_later_error(request_id, time.time() - started) from exc
        finally:
            if part:
                self._calls.done(part, model)
            if not call.done():
                call.cancel()

    # === Which GPU replica takes a call ===

    async def _choose_part(self, model: Optional[str]) -> Optional[str]:
        """The replica that shall take a call, counted as given to it.

        ``None`` when no replica has written its name: Ray Serve then chooses, as it
        did before.
        """
        if self._board is None:
            return None
        try:
            parts = await asyncio.to_thread(self._board.read)
        except OSError as e:
            logger.warning(f"Could not read which models are loaded: {e}")
            return None
        part = self._calls.choose(parts, model)
        self._calls.given(part, model)
        return part

    async def _send_to(self, part: Optional[str], send: Any) -> Any:
        """``send`` a call to the chosen replica, or to any when there is none.

        For Ray Serve the name is a wish: when many calls come at once, some reach
        another replica, which would throw out its model for them. It hands them back,
        and they are sent again. A replica that is gone or full is no error: in the end
        any other one takes the call.
        """
        for pause in ASK_AGAIN_S if part else ():
            answer = await send(At(self.runtime, part), only_on=part)
            if not (isinstance(answer, str) and answer == ELSEWHERE):
                return answer
            await asyncio.sleep(pause)
        return await send(self.runtime)

    def _really_on(self, part: str, request_id: str, model: str) -> str:
        """The replica that has the request, when it is not the chosen one."""
        real = (self._read_runtime_state_file(request_id) or {}).get("part")
        if real is None or real == part:
            return part
        self._calls.moved(part, real, model)
        return real

    async def _test_on_a_part(self, **call_kwargs) -> dict:
        """``runtime.test``, counted like an inference. It leaves no model loaded."""
        part = await self._choose_part(None)
        try:
            return await self._send_to(
                part, lambda runtime, **only_on: runtime.test(**only_on, **call_kwargs)
            )
        finally:
            if part:
                self._calls.done(part, None)

    async def _loaded_models(self) -> List[Dict[str, Any]]:
        """For ``get_status``: the model that each GPU replica has loaded."""
        if self._board is None:
            return []
        try:
            parts = await asyncio.to_thread(self._board.read)
        except OSError:
            return []
        return [
            {"model": state.get("model"), "calls": self._calls.open(part)}
            for part, state in sorted(parts.items())
        ]

    def _queue_snapshot(self) -> Dict[str, int]:
        """Service-level counts of unfinished work, split by what it waits on.

        What this adds: per JOB, a caller can already tell waiting from
        running (``queue_position`` is 0 iff a start timestamp exists). Per
        SERVICE there was no number at all. ``get_load`` is not this app's — it
        is the worker proxy's semaphore occupancy — and it reads ~0 while this
        backlog grows, because ``infer`` returns a request id at once and
        ``get_infer_status`` answers in milliseconds. So the proxy is genuinely
        idle while the runtime is saturated, and nothing reported the latter.

        ``waiting_to_route`` is the count a retry storm shows up in:
        dispatched to the runtime, no replica has taken it yet.

        Only infer jobs are classified by the runtime marker. Test jobs never
        write ``state.json`` — they stamp their start in-process — so asking the
        filesystem about one would read "absent" and miscount it as unrouted.
        """
        counts = {
            "queued": 0,
            "downloading_model": 0,
            "building_env": 0,
            "waiting_to_route": 0,
            "waiting_for_gpu": 0,
            "running_on_gpu": 0,
        }
        for registry, is_infer in ((self._infer_jobs, True), (self._test_jobs, False)):
            for job in registry.values():
                state = job["state"]
                if state in ("completed", "failed", "cancelled"):
                    continue
                if state == "queued":
                    counts["queued"] += 1
                elif state == "model_download":
                    counts["downloading_model"] += 1
                elif state == "env_setup":
                    counts["building_env"] += 1
                elif state == "running":
                    if not is_infer:
                        # A test job writes no state.json — it stamps its start
                        # in-process — so the filesystem cannot answer for it and
                        # its own lazily-filled field is all there is.
                        if job["run_started_ts"] is not None:
                            counts["running_on_gpu"] += 1
                        else:
                            counts["waiting_for_gpu"] += 1
                    else:
                        phase = self._runtime_phase(job["job_id"])
                        if phase == "started":
                            counts["running_on_gpu"] += 1
                        elif phase == "received":
                            counts["waiting_for_gpu"] += 1
                        else:
                            counts["waiting_to_route"] += 1
        counts["unfinished"] = sum(
            counts[k]
            for k in (
                "queued",
                "downloading_model",
                "building_env",
                "waiting_to_route",
                "waiting_for_gpu",
                "running_on_gpu",
            )
        )
        return counts

    def _runtime_phase(self, request_id: str) -> str:
        """Where this request is, from ONE read of its ``state.json``.

        ``"unrouted"`` — no marker: still at the router, no replica has it.
        ``"received"``  — a replica has it but the GPU lock is not held yet
                          (it may be building an alternate venv, or queued).
        ``"started"``   — ``runtime_started_at`` is written: GPU work has begun.

        Read here rather than from ``job["run_started_ts"]`` because that field
        is filled LAZILY, only when a caller polls ``get_infer_status``. A job
        nobody is polling — which is exactly the orphaned-backlog case this work
        is about — keeps ``run_started_ts is None`` however long it has been
        running, so a snapshot keyed on it reports ``running_on_gpu == 0`` while
        the GPU is busy. One state-file read answers all three phases, so this
        costs no more than the previous two-way check.
        """
        state = self._read_runtime_state_file(request_id) or {}
        if "runtime_started_at" in state:
            return "started"
        if "runtime_received_at" in state:
            return "received"
        return "unrouted"

    def _runtime_has_received(self, request_id: str) -> bool:
        """True once a runtime replica has taken this request.

        Kept as the name ``_dispatch_predict`` asks with, and now derived from
        ``_runtime_phase`` so there is a single reader of the marker file.
        """
        return self._runtime_phase(request_id) != "unrouted"

    async def _execute_infer(
        self,
        job: dict,
        model_id: str,
        weights_format: Optional[str],
        default_blocksize_parameter: Optional[int],
        sample_id: Optional[str],
        cache: str,
        overrides: Dict[str, Dict[str, Optional[dict]]],
        custom_environment: bool = False,
    ) -> None:
        """Background inference driver — model download → runtime dispatch.

        Mirrors ``_execute_test`` for the infer path. State transitions:

        * ``queued`` → ``model_download`` (ts stamped)
        * → ``env_setup`` (only with ``custom_environment``)
        * → ``running`` (entry timestamp — the true ``runtime_started_at``
          is filled lazily on poll from ``state.json``)
        * → ``completed`` on success (result NOT read here; the first
          poll after completion reads outputs off disk)
        * → ``failed`` on any exception; the on-disk request dir is
          cleaned up so we don't leak files.
        """

        request_id = job["job_id"]
        # Captured as the package becomes known so the ``except`` below can key
        # a learned refusal to the version that actually failed. Both stay
        # ``None`` when the failure happened before the download, and
        # ``_note_unservable_environment`` records nothing without them.
        failed_rdf_path: Optional[str] = None
        failed_remote_modified: float = 0.0
        own_env: Optional[str] = None
        needed_envs: List[str] = []
        try:
            self._update_infer_job(job, state="model_download")
            await self._persist_infer_job(job)
            package = await self.model_cache.get_model_package(
                model_id=model_id,
                stage=False,
                allow_unpublished=False,
                cache=cache,
            )
            async with package:
                logger.info(
                    f"📍 Model source for request {request_id!r}: "
                    f"{package.source} "
                    f"(latest_remote_modified: {package.latest_remote_modified})"
                )
                failed_rdf_path = package.source
                failed_remote_modified = package.latest_remote_modified

                # Package preparation, as in ``_execute_test``.
                await self._localize_files(package, model_id)

                if custom_environment:
                    weights_format = await asyncio.to_thread(
                        self._own_environment_weights,
                        model_id,
                        package.source,
                        weights_format,
                    )
                    self._update_infer_job(job, state="env_setup")
                    await self._persist_infer_job(job)
                    needed_envs = await self._prebuild_conda_envs(
                        rdf_path=package.source,
                        model_id=model_id,
                        job=job,
                        only=weights_format,
                    )
                    own_env = OWN_ENVIRONMENT + needed_envs[0]

                # Move to ``running`` before the RPC. The RPC itself
                # may queue at the runtime router; the poll refines
                # ``running_ts`` from the state.json marker, and
                # ``_dispatch_predict`` bounds the time it may spend there.
                self._update_infer_job(job, state="running")
                await self._persist_infer_job(job)
                await self._dispatch_predict(
                    request_id=request_id,
                    rdf_path=package.source,
                    weights_format=weights_format,
                    default_blocksize_parameter=default_blocksize_parameter,
                    sample_id=sample_id,
                    remote_modified=package.latest_remote_modified,
                    force_reload=(cache == "skip"),
                    overrides=overrides,
                    python_env=own_env or _python_env_for(model_id),
                )

            self._update_infer_job(job, state="completed")
            # Persist BEFORE logging success: from here on the outputs are
            # on disk and the record that points at them must be too, or a
            # replica replacement in the gap loses a finished inference.
            await self._persist_infer_job(job)
            logger.info(f"✅ Inference completed for request {request_id!r}.")
        except Exception as exc:
            logger.error(f"❌ Infer run {request_id!r} for '{model_id}' failed: {exc}")
            # Learn from this one, if there is anything to learn: a model that
            # declares its own environment and died on a missing dependency in
            # ours is refused up front next time instead of costing another
            # caller the queue wait. Guarded so a fault in the
            # bookkeeping cannot change what the caller is told about their own
            # run, which is already decided.
            try:
                if not custom_environment:  # that says nothing about our environment
                    await self._note_unservable_environment(
                        model_id, failed_rdf_path, failed_remote_modified, str(exc)
                    )
            except Exception as note_error:  # pragma: no cover - defensive
                logger.warning(
                    f"⚠️ Could not record the environment failure for "
                    f"'{model_id}': {type(note_error).__name__}: {note_error}"
                )
            # Clean up any staged on-disk data — we don't want it
            # sitting around after failure.
            if self._inference_dir is not None:
                await asyncio.to_thread(
                    shutil.rmtree,
                    str(self._inference_dir / request_id),
                    ignore_errors=True,
                )
            self._update_infer_job(
                job, state="failed", result={"error": _cause_of(exc)}
            )
            # Re-creates the request dir holding nothing but ``job.json``,
            # so the caller still gets the error after a replica swap
            # instead of a bare "unknown request_id".
            await self._persist_infer_job(job)
        finally:
            self._release_inuse_envs(needed_envs)

    def _encoded_progress_size(self, job: dict) -> int:
        """Bytes the status response actually packs to, for THIS job.

        Measured, not estimated. Earlier versions of this compared raw
        ``nbytes`` and then a hand-calibrated estimate; both were wrong in a
        direction that left a band of results sitting inline and never coming
        back, which is the failure this conversion exists to prevent. Every
        calibration constant removed here is one that cannot be wrong.

        ``hypha_rpc`` packs the payload with msgpack, and an ndarray crosses as
        ``{_rtype, _rvalue, _rshape, _rdtype}`` -- the shape the app's own
        frontend decodes. Packing the real progress dict with those
        substitutions therefore measures what the caller will receive, leaving
        only the outer frame (``_RPC_OUTER_FRAME_MARGIN_BYTES``) unmeasured
        because its ids vary per connection.
        """
        import msgpack

        def _wire(obj):
            if isinstance(obj, np.ndarray):
                return {
                    "_rtype": "ndarray",
                    "_rvalue": obj.tobytes(),
                    "_rshape": list(obj.shape),
                    "_rdtype": str(obj.dtype),
                }
            if isinstance(obj, dict):
                return {k: _wire(v) for k, v in obj.items()}
            if isinstance(obj, (list, tuple)):
                return [_wire(v) for v in obj]
            return obj

        return len(
            msgpack.packb(_wire(self._infer_job_progress(job)), use_bin_type=True)
        )

    _NO_OUTPUTS = (
        "The result of this request is not there: the model wrote none, or its files "
        "were removed. Please send the image again."
    )
    #: Pause before a result is sent to the storage a second and last time.
    _UPLOAD_AGAIN_AFTER_S = 2.0

    def _read_outputs(self, request_id: str) -> Dict[str, np.ndarray]:
        """The arrays that the runtime has written for a request."""
        folder = self._inference_dir / request_id / "output"
        files = sorted(folder.glob("*.npy")) if folder.is_dir() else ()
        return {file.stem: np.load(str(file)) for file in files}

    async def _materialize_infer_result(self, job: dict) -> None:
        """Read outputs off disk, apply ``return_download_url`` conversion
        if requested, and cache the result on the job. Called at most once
        per replica per job — guarded by ``job["_result_materialized"]``.

        The ``output/*.npy`` files are NOT deleted here: they are the only
        durable copy of an ndarray result, and a replica replaced before
        the TTL sweep would otherwise leave a finished inference with
        nothing to return. Presigned URLs go into ``job.json`` instead, so
        on that path the arrays are dropped as soon as they are uploaded.
        """
        request_id = job["job_id"]
        output_dir = self._inference_dir / request_id / "output"
        outputs = await asyncio.to_thread(self._read_outputs, request_id)
        if not outputs:
            # An error rather than an empty success.
            await self._fail_infer_result(job, self._NO_OUTPUTS)
            return

        # WHEN A RESULT BECOMES URLS, AND WHY THE SIZE DECIDES IT.
        #
        # A small array result crosses the RPC transport today and callers rely
        # on it — the app's own frontend decodes ndarrays, and so does the
        # tutorial. So small results are left EXACTLY as they were: inline,
        # unchanged, not a URL. An earlier version of this code converted
        # unconditionally and justified it with "no working caller is changed",
        # which was false: it broke the shipped UI, the notebook and the README.
        #
        # A result above one RPC message goes into the answer only when the image came
        # as an array, see ``_DIRECT_RESULT_MAX_BYTES``. Everybody else gets a link, as
        # before: he may be a caller over plain HTTP.
        #
        # ``return_download_url=True`` still forces URLs whatever the size —
        # that is the documented request, and it stays the reliable path for an
        # HTTP caller, which cannot be detected from inside the service (the
        # transport is not reported: ``connection_type`` reads "websocket" for
        # both routes).
        # MEASURE the inline candidate rather than estimating it. Pack the
        # progress dict the caller would receive and compare it against the
        # transport's own cut. A calibrated estimate was wrong twice: first by
        # ignoring the per-output header, then by undercounting the envelope by
        # ~207 bytes, and each time a band of results stayed inline and then
        # never came back. One msgpack of a few hundred kB, once per job on the
        # first poll, removes the whole class of error.
        raw_bytes = sum(int(a.nbytes) for a in outputs.values())
        job["result"] = outputs  # the candidate, as a caller would see it

        #: What the ENCODED progress dict may come to and still be sent whole.
        budget = self._RPC_WHOLE_MESSAGE_MAX_BYTES - self._RPC_OUTER_FRAME_MARGIN_BYTES
        # Pack ONLY when the packing can change the answer. msgpack never makes
        # an ndarray smaller, so `raw_bytes > budget` already settles it, and a
        # caller that asked for URLs is getting them whatever the size. Packing
        # anyway would copy the whole result twice -- once in ``tobytes()``, once
        # in ``packb`` -- on this event loop, which on a 4 GB replica serving
        # `max_ongoing_requests=10` means a 256 MB result blocks every status
        # poll for ~0.5 s and adds ~0.7 GB of transient memory, for an answer
        # already in hand. Measured 2026-12-02. Past the short-circuit the
        # candidate is at most `budget` bytes, so the pack is sub-millisecond.
        encoded_whole: Optional[int] = None
        if job["return_download_url"] or raw_bytes > budget:
            over_threshold = raw_bytes > budget
        else:
            encoded_whole = self._encoded_progress_size(job)
            over_threshold = encoded_whole > budget
        size_note = (
            f"{raw_bytes} raw bytes"
            if encoded_whole is None
            else f"{raw_bytes} raw bytes, {encoded_whole} encoded"
        )
        if not job["return_download_url"] and not over_threshold:
            # Today's behaviour, byte for byte: the arrays go back inline.
            job["result"] = outputs
            job["_result_materialized"] = True
            await self._persist_infer_job(job)
            logger.info(
                f"📤 Materialized {len(outputs)} output(s) inline for request "
                f"{request_id!r} ({size_note}, at or under the {budget}-byte "
                f"budget for one whole RPC message)."
            )
            return

        direct = self._DIRECT_RESULT_MAX_BYTES if job["sent_as_array"] else 0
        if raw_bytes <= direct and not job["return_download_url"]:
            job["result"] = None
            job["_result_on_disk"] = job["_result_materialized"] = True
            job["_just_read"] = outputs
            await self._persist_infer_job(job)
            logger.info(
                f"📤 The result of request {request_id!r} goes into the answer "
                f"({size_note})."
            )
            return

        if over_threshold and not job["return_download_url"]:
            logger.info(
                f"🔗 The result of request {request_id!r} is {size_note}, over the "
                f"limit of {direct or budget} bytes for an answer: links instead."
            )
        if self._is_anonymous:
            await self._fail_infer_result(
                job,
                f"The result is too large to be sent directly ({raw_bytes} bytes, the "
                f"limit is about {direct or budget}), and this Model Runner cannot give a "
                f"download link because it was deployed without a token. Send a "
                f"smaller image, or deploy it with --hypha-token.",
            )
            return
        converted: Dict[str, str] = {}
        url_paths: Dict[str, str] = {}
        for attempt in (1, 2):
            try:
                for key, array in outputs.items():
                    if key not in converted:
                        url, file_path = await self._upload_array_for_result(array)
                        converted[key] = url
                        url_paths[key] = file_path
                break
            except Exception as e:
                if attempt == 1:  # a moment without the storage is no failure
                    await asyncio.sleep(self._UPLOAD_AGAIN_AFTER_S)
                    continue
                await self._fail_infer_result(
                    job,
                    f"The result was computed, but it could not be stored for "
                    f"download: {type(e).__name__}: {e}. Please send the image again.",
                )
                return
        job["result"] = converted
        job["result_url_paths"] = url_paths
        job["result_urls_minted_at"] = time.time()
        job["_result_materialized"] = True
        await self._persist_infer_job(job)
        if job["return_download_url"]:
            # The caller asked for URLs; the presigned files are the durable copy.
            await asyncio.to_thread(shutil.rmtree, str(output_dir), ignore_errors=True)

        logger.info(
            f"📤 Materialized {len(outputs)} output(s) for request " f"{request_id!r}."
        )

    @bioengine.method
    async def get_infer_status(
        self,
        request_id: str = Field(
            ...,
            description="Request id returned by ``infer()``.",
        ),
    ) -> Dict[str, Union[str, float, dict, None]]:
        """Return the shared progress dict for an infer request.

        Response shape (same schema as ``get_test_status``)::

            {
              "state":          str,          # queued / model_download / env_setup /
                                              # running / completed / failed / cancelled
              "submitted_at":   float,        # ts when the request was queued
              "completed_at":   float | None, # ts when finished, None until then
              "result":         dict | None,  # inference dict on success,
                                              # {"error": str} on failure
              "error":          str | None,   # the same error, or None
              "stages": {                     # per-stage timeline + queue position
                "model_download": {"start": float|None, "end": float|None},
                "env_setup": {"start": float|None, "end": float|None,
                              "queue_position": int|None},  # with custom_environment
                "run":       {"start": float|None, "end": float|None,
                              "queue_position": int|None},  # combined test+infer GPU queue
              },
              # PRESENT ONLY when the pre-checks were skipped -- see below.
              "checks_skipped": {
                "checks":   ["input_fit", "output_extent"],
                "reason":   "rdf_unreadable",
                "error":    str,    # exception CLASS name, not its message
                "attempts": int,
                "seconds":  float,  # total across attempts
              },
            }

        Stop polling when ``state`` is ``completed``, ``failed`` or ``cancelled``.
        The key is ``state``; there is no ``status`` key. After a failure or a
        cancellation ``error`` is the message, and otherwise it is ``None``.
        ``result`` is ``{"error": message}`` then, which has the form of an output.

        **While a request waits for the GPU**, ``stages["run"]`` has
        ``others_first_max_s`` too: a GPU holds one model, and for so many seconds at
        most, later requests for the loaded model go before this one. So
        ``queue_position``, which counts by arrival, can stay the same for a while.
        Then its own model is loaded, which takes 10 to 30 s and more.

        ``checks_skipped`` is **absent** on the normal path and is never nested
        inside ``result``. ``infer`` checks before queueing that the input fits
        the model and that the model can return a result for an input of that
        size. Both checks read the model's RDF. If it cannot be read, in two
        attempts, the job is queued unchecked and this key records that.

        **When it is present**, an output smaller than the input is possible and
        is not flagged: an oversized input to a fixed-output model comes back
        cropped, e.g. (1,1,768,768) as (1,2,256,256). Compare the returned shape
        with the input's.

        **When it is absent**, the RDF was read. That does not promise that both
        checks ran: the image size is not checked for blocked prediction (an
        explicit ``default_blocksize_parameter``, or a Cellpose model; the channels
        are), and the output check passes any model that does not have exactly one
        input.

        ``result`` holds EITHER the arrays or download URLs, decided by size:

        * **up to 4 MB, when the image was sent as an array** -- the arrays, as
          ``{output_key: np.ndarray}``. When it was sent as an address or a file
          path, they have to fit into one RPC message, which holds up to
          263,168 bytes with its frame.
        * **larger** -- ``{output_key: presigned download URL}``, one ``.npy`` file
          per output (HTTP GET, then ``np.load``).
        * ``return_download_url=True`` on submit -- URLs at ANY size, and the
          ``.npy`` files are then dropped because the URLs are the durable copy.
          This is the documented path for an HTTP caller, where an inline
          ndarray cannot be JSON-encoded at all. The service cannot detect the
          caller's transport, so it cannot choose this for you. That holds as well
          when the image was sent as an array and only this question comes over
          plain HTTP: without the flag, a result of up to 4 MB is answered
          with an error 500 (a larger one is links anyway).

        **A Model Runner deployed without a token** (``is_anonymous`` in
        ``get_status``) cannot give URLs. There a result over the limit
        makes the request ``failed``, and an HTTP caller cannot fetch
        arrays at all.

        Each URL is valid for one hour from minting. A poll at or near expiry
        re-mints the URLs for the same objects, so a later poll is handed a
        working URL rather than an expired one, and no array is uploaded twice.
        A result can be asked for again until one hour after completion.

        Requests are backed by the app's shared storage, so a request
        survives the Entry replica that ran it — including the replica
        replacement an autoscale to zero and back performs. Unknown ids
        raise ``KeyError``.
        """
        job = self._infer_jobs.get(request_id)
        if job is None:
            if request_id.startswith("tj-"):
                raise KeyError(
                    f"{request_id!r} is the id of a test. Use "
                    f"get_test_status(test_run_id={request_id!r})."
                )
            raise KeyError(
                f"Unknown request_id {request_id!r}. Requests expire "
                f"{self._INFER_JOBS_TTL_SEC // 60} minutes after completion. "
                f"Start a fresh request via infer()."
            )

        # The first poll after completion decides how the result is handed over. A
        # ``failed`` state already has its error, so there is nothing to do.
        # One poll at a time: two that send the same result could end differently.
        async with job.setdefault("_handing_over", asyncio.Lock()):
            if job["state"] == "completed" and not job["_result_materialized"]:
                await self._materialize_infer_result(job)

            # A result materialised on an earlier poll carries URLs with a finite
            # lifetime. Hand out fresh ones rather than expired ones.
            await self._resign_result_urls_if_stale(job)

            arrays = job.pop("_just_read", None)
            if job["_result_on_disk"] and arrays is None:
                arrays = await asyncio.to_thread(self._read_outputs, request_id)
                if not arrays:
                    job["_result_on_disk"] = False
                    await self._fail_infer_result(job, self._NO_OUTPUTS)

        progress = self._infer_job_progress(job)
        if arrays:
            progress["result"] = arrays
        return progress
