"""GPU runtime for bioimage.io model inference.

The runtime is the GPU half of the model-runner app. ``EntryDeployment`` keeps a
type-hint reference to ``RuntimeDeployment`` so the v0.6 composition graph wires
them together; ``EntryDeployment`` then calls ``await self.runtime.ping()`` /
``await self.runtime.predict_from_disk(...)`` /
``await self.runtime.test(...)`` to delegate the heavy work. Inputs and
outputs for ``predict_from_disk`` stream through the shared PVC-backed
inference dir instead of over the RPC, so large arrays don't sit in RAM
while the request queues on ``_gpu_lock``.

Module-level imports stay deliberately lightweight (just stdlib +
bioengine) so the introspection task can load this file with only the
BioEngine baseline runtime_env. Heavy deps (``bioimageio.core``,
``careamics``, ``cellpose``, ``torch``, ``tensorflow``, …) are installed
by the ``@bioengine.app(pip=REQUIREMENTS)`` declaration and imported
inside method bodies (or, for prediction, inside the child process).
"""

import asyncio
import concurrent.futures
import contextlib
import functools
import json
import logging
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import (
    Callable,
    Dict,
    Iterable,
    Iterator,
    List,
    Literal,
    Optional,
    TypeVar,
    Union,
)

import bioengine

from parts import ELSEWHERE, Board, Turns, identity, model_name

logger = logging.getLogger("ray.serve")
logger.setLevel("INFO")

# Filename key under which EntryDeployment.infer stages a bare (single, unnamed)
# input array. On read-back the runtime unwraps it to a bare array so
# bioimageio.core maps it to the model's sole input member id itself,
# rather than us guessing a member id that differs across spec versions.
SINGLE_INPUT_KEY = "__single_input__"


# Resident inference child: loads the model once from its argv identity,
# then loops handling predict requests (input_dir/output_dir/sample_id on
# stdin) until stdin closes. Responses (ready / ok / error) go on a private
# ``pass_fds`` pipe so chatty framework stdout can never be mis-parsed as a
# protocol message. Large arrays stay on disk — never over the pipe.
_WARM_CHILD_SCRIPT = r"""
import ctypes, json, os, signal, sys
from pathlib import Path
import numpy as np

# Kernel SIGKILLs this child the instant the parent replica dies — even
# mid-predict — so a VRAM-holding process can never be orphaned.
try:
    ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGKILL)
except Exception:
    pass

from bioimageio.core import create_prediction_pipeline, load_model_description
from bioimageio.core.digest_spec import create_sample_for_model
from bioimageio.spec.model.v0_5 import ParameterizedSize

rdf_path, load_params_path, resp_fd = sys.argv[1:4]
resp = os.fdopen(int(resp_fd), "w")


def _respond(obj):
    resp.write(json.dumps(obj) + "\n")
    resp.flush()


with open(load_params_path) as f:
    lp = json.load(f)
sys.path.insert(0, lp["app_dir"])
single_input_key = lp["single_input_key"]
default_blocksize_parameter = lp["default_blocksize_parameter"]
overrides = lp["overrides"]

# Tile size to aim for on loosely-sized Cellpose models, matching upstream
# cellpose's default for the DINO backbone (``models.py``: 256 for sam_vitl,
# else 384).
DINO_BLOCK_SIZE = 384


def _proc_id(op):
    return str(getattr(op, "id", None) or getattr(op, "name", ""))


def _apply_overrides(descr, overrides):
    # Per-request pre/postprocessing overrides. A dict patches the op's kwargs
    # on a deep copy of the description; ``None`` drops the op, which core can
    # only express as "skip this whole processing stage" — the declared tensor
    # shapes assume the ops ran, so a partial drop fails block reassembly.
    # Returns (description, skip_preprocessing, skip_postprocessing). The
    # artifact on disk is never touched; the copy lives only as long as this
    # child, which the parent evicts when the override set changes.
    pre = dict(overrides.get("preprocessing") or {})
    post = dict(overrides.get("postprocessing") or {})
    if not pre and not post:
        return descr, False, False

    declared = {"preprocessing": set(), "postprocessing": set()}
    for tensors, attr in (
        (descr.inputs, "preprocessing"),
        (descr.outputs, "postprocessing"),
    ):
        for tensor in tensors:
            for op in getattr(tensor, attr, None) or []:
                declared[attr].add(_proc_id(op))

    skip = {}
    for attr, updates in (("preprocessing", pre), ("postprocessing", post)):
        unknown = set(updates) - declared[attr]
        if unknown:
            raise ValueError(
                "model declares no " + attr + " op named: "
                + ", ".join(sorted(unknown))
            )
        dropped = {k for k, v in updates.items() if v is None}
        if dropped and dropped != set(updates):
            raise ValueError(
                "a request either patches or drops " + attr
                + " ops, not both: dropping one drops them all"
            )
        skip[attr] = bool(dropped)

    patched = descr.model_copy(deep=True)
    for tensors, updates, attr in (
        (patched.inputs, pre, "preprocessing"),
        (patched.outputs, post, "postprocessing"),
    ):
        if not updates or skip[attr]:
            continue
        for tensor in tensors:
            ops = getattr(tensor, attr, None) or []
            new_ops = list(ops)
            changed = False
            for i, op in enumerate(new_ops):
                op_id = _proc_id(op)
                if op_id not in updates:
                    continue
                kwargs = getattr(op, "kwargs", None)
                if kwargs is None:
                    raise ValueError(op_id + " takes no kwargs to override")
                new_ops[i] = op.model_copy(
                    update={"kwargs": kwargs.model_copy(update=updates[op_id])}
                )
                changed = True
            if changed:
                object.__setattr__(tensor, attr, type(ops)(new_ops))

    return patched, skip["preprocessing"], skip["postprocessing"]


def _is_cellpose(descr):
    for output in descr.outputs:
        for op in getattr(output, "postprocessing", None) or []:
            if "cellpose" in _proc_id(op).lower():
                return True
    return False


def _block_size_ns(descr, sample):
    # Cellpose-DINO declares y/x as ``min + n*step`` rather than a fixed size,
    # and core's default of n=10 would tile it at 144 px — well under the 384
    # the backbone expects. Capped at the sample's own extent, because core
    # rejects a block larger than the image. Empty for fixed-size Cellpose-SAM.
    #
    # Guarded for the same reason as the three siblings: the loop below
    # dereferences ``ipt.id`` on its own first line, and a spec-0.4 input
    # carries ``name`` instead, so a 0.4 descriptor would raise AttributeError
    # here rather than being declined. No valid 0.4 model can reach this call
    # today — ``_is_cellpose`` needs a cellpose POSTPROCESSING op and spec 0.4
    # admits a closed set of seven that does not include one (and has no
    # ``custom`` escape hatch), so the ``elif cellpose:`` site that calls this
    # is unreachable with a 0.4 descriptor. This is hardening against a later
    # caller, not a live crash. Empty is the right answer either way: there is
    # no parameterized-size axis to compute an ``n`` for on a descriptor whose
    # axes this code cannot read.
    if not _axes_are_objects(descr):
        return {}
    ns = {}
    for ipt in descr.inputs:
        member = sample.members.get(ipt.id)
        for axis in getattr(ipt, "axes", None) or []:
            if getattr(axis, "type", None) != "space":
                continue
            if not isinstance(axis.size, ParameterizedSize):
                continue
            extent = None if member is None else member.sizes.get(axis.id)
            target = min(DINO_BLOCK_SIZE, extent or DINO_BLOCK_SIZE)
            n = (target - axis.size.min) // axis.size.step
            ns[(ipt.id, axis.id)] = max(0, n)
    return ns


def _axes_are_objects(descr):
    # False for a bioimage.io spec 0.4 descriptor, True for 0.5.
    #
    # Every predicate below reads ``ipt.id`` and treats ``ipt.axes`` as a
    # sequence of axis OBJECTS carrying ``.type``, ``.id`` and ``.size``. A 0.4
    # input is shaped differently: it carries ``name`` instead of ``id``, its
    # ``axes`` is a STRING such as "bcyx", and the extents live in a separate
    # ``shape`` field. Reading a 0.4 input through the 0.5 shape does not fail
    # cleanly -- ``ipt.id`` raises AttributeError, and iterating the string
    # yields CHARACTERS, each of which has no ``.type``, so a loop that skips
    # non-space axes skips all four and returns its vacuous answer.
    #
    # So decline instead of guessing. Callers treat False as "cannot reason
    # about this", which is the answer that keeps a 0.4 model on the same
    # unblocked path it took before any of these predicates existed.
    for ipt in descr.inputs:
        if getattr(ipt, "id", None) is None:
            return False
        axes = getattr(ipt, "axes", None)
        # The ``str`` arm is LOAD-BEARING: do not delete it as redundant.
        # For a NON-empty string such as "bcyx" the loop below would also reject,
        # because iterating a string yields characters and a character has no
        # ``.type``. For the EMPTY string it would not: there are no characters, the
        # loop body never runs, and the guard would answer True -- reporting that a
        # 0.4 input carries 0.5 axis objects. Vacuous truth, in a predicate written to
        # stop exactly that. ``axes=""`` is the input that separates the two arms.
        if axes is None or isinstance(axes, str):
            return False
        for axis in axes:
            if not hasattr(axis, "type"):
                return False
    return True


def _fits_whole(descr, sample):
    # True when every space extent is already a size the model accepts and is
    # no larger than the block ``_block_size_ns`` targets, so there is nothing
    # to tile. A size kind we cannot reason about counts as not fitting, which
    # keeps the blocked path.
    #
    # The guard is FIRST because the loop below dereferences ``ipt.id`` on its
    # own first line, so a 0.4 descriptor raises there before any decision.
    if not _axes_are_objects(descr):
        return False
    for ipt in descr.inputs:
        member = sample.members.get(ipt.id)
        if member is None:
            return False
        for axis in getattr(ipt, "axes", None) or []:
            if getattr(axis, "type", None) != "space":
                continue
            extent = member.sizes.get(axis.id)
            if extent is None:
                return False
            if isinstance(axis.size, int):
                if extent != axis.size:
                    return False
            elif isinstance(axis.size, ParameterizedSize):
                if extent > DINO_BLOCK_SIZE:
                    return False
                if extent < axis.size.min:
                    return False
                if (extent - axis.size.min) % axis.size.step:
                    return False
            else:
                return False
    return True


def _all_space_axes_fixed(descr):
    # True when every space axis of every input declares an INT extent.
    #
    # This is the half of ``_fits_whole`` for which skipping the padding is
    # right. ``_fits_whole`` also accepts a ``ParameterizedSize`` axis that is
    # on-grid and no larger than ``DINO_BLOCK_SIZE``, and for such a model the
    # padding is the SPEC'S behaviour and not a defect: core pads by the
    # declared halo, the model sees that context, and the halo is cropped back
    # off the output. Skipping both for a parameterized model would hand back
    # uncropped border pixels the spec marks invalid, changing results for
    # models that already worked. A fixed extent cannot absorb a halo at all --
    # the padded tensor is simply the wrong size and the model refuses -- which
    # is why the two kinds are treated differently.
    #
    # The guard matters MORE here than in ``_fits_whole``, because this loop
    # does not raise on a 0.4 descriptor: it iterates the string "bcyx" as
    # characters, finds no ``.type`` on any of them, skips every one and returns
    # True -- claiming every space axis is fixed for a model whose axes it never
    # read. That routes a 0.4 model into the fixed-extent branch and into
    # ``_fixed_extent_too_small``, which then raises on ``ipt.id``.
    if not _axes_are_objects(descr):
        return False
    for ipt in descr.inputs:
        for axis in getattr(ipt, "axes", None) or []:
            if getattr(axis, "type", None) != "space":
                continue
            if not isinstance(axis.size, int):
                return False
    return True


def _fixed_extent_too_small(descr, sample):
    # A sentence naming the remedy when a FIXED-extent model is handed an input
    # SMALLER than it declares, or None.
    #
    # NB comments, not a docstring: this whole function lives inside the
    # ``_WARM_CHILD_SCRIPT`` raw string, and a triple-quoted docstring would
    # terminate that string and break runtime.py's own syntax.
    #
    # ONLY smaller, and the direction is the whole point. An input LARGER than a
    # fixed extent tiles correctly: bioimageio.core carves the halo OUT of the
    # block rather than adding it to it (``block_meta.py``: inner_size =
    # block_shape - sum(halo)), and ``get_io_sample_block_metas`` uses the
    # model's own fixed axis sizes as the block shape. So a fixed-256 model gets
    # 256-px tiles, which is exactly how the Cellpose path has always worked.
    # So refusing on ANY mismatch would be wrong, not merely conservative: a
    # fixed model CAN be tiled, and rejecting every Cellpose-SAM image over
    # 256 px is the cost of pretending otherwise.
    #
    # Smaller cannot be rescued the same way: there is no way to tile up to a
    # size the input does not have, and padding would make the tensor the wrong
    # size for the model. That case is a refusal.
    #
    # Guarded too, though ``_all_space_axes_fixed`` already gates the only call
    # site. Two independent guards because this function dereferences ``ipt.id``
    # on its first line: if a later change calls it from anywhere else, the
    # failure would be an AttributeError inside a helper whose whole job is to
    # produce a friendly message. There is no actionable sentence to offer about
    # axes this code cannot read, so the answer is None.
    if not _axes_are_objects(descr):
        return None
    for ipt in descr.inputs:
        member = sample.members.get(ipt.id)
        if member is None:
            continue
        for axis in getattr(ipt, "axes", None) or []:
            if getattr(axis, "type", None) != "space" or not isinstance(axis.size, int):
                continue
            extent = member.sizes.get(axis.id)
            if extent is not None and extent < axis.size:
                return (
                    "this model requires a fixed {axis}={need} and the input has "
                    "only {axis}={got}. A larger input is tiled automatically, but "
                    "a smaller one cannot be: there is nothing to tile up to. "
                    "Resize or pad the input to at least {need} on {axis}, or pick "
                    "a model whose {axis} axis is parameterized."
                ).format(axis=axis.id, need=axis.size, got=extent)
    return None


loaded_description = load_model_description(rdf_path)
# Cellpose models are tile-based with a halo, so a sample that needs tiling
# must run blocked: a plain unblocked call pads the whole sample by the halo
# and breaks the ViT positional embedding. A sample that already fits whole
# takes the unblocked path with padding switched off instead — see the
# dispatch below. Everything else keeps the historical behaviour — blocked
# only when the caller asked for a block size. How a model has to run is a
# property of the model, so the flag is read before the overrides get a chance
# to drop the op it is recognised by.
cellpose = _is_cellpose(loaded_description)
model_description, skip_pre, skip_post = _apply_overrides(
    loaded_description, overrides
)

# Passing ``default_blocksize_parameter=None`` explicitly would override
# core's own default with None, and a blocked predict whose per-axis ``ns``
# is empty (every axis fixed) then falls back to it and crashes.
blocksize_kwargs = (
    {"default_blocksize_parameter": default_blocksize_parameter}
    if default_blocksize_parameter
    else {}
)
pipeline = create_prediction_pipeline(
    model_description,
    weights_format=lp["weights_format"],
    **blocksize_kwargs,
)
pipeline.load()
_respond({"status": "ready"})

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    try:
        inputs = {}
        for entry in sorted(Path(req["input_dir"]).iterdir()):
            if entry.is_file() and entry.suffix == ".npy":
                inputs[entry.stem] = np.load(str(entry))
        if not inputs:
            raise ValueError("No .npy input files found under " + req["input_dir"])
        # A bare single input arrives under the sentinel key; hand it to core
        # as a bare array so it maps to the model's sole input member id.
        # Explicit multi/named inputs pass through as-is.
        sample_inputs = (
            inputs[single_input_key]
            if list(inputs) == [single_input_key]
            else inputs
        )
        sample = create_sample_for_model(
            pipeline.model_description,
            inputs=sample_inputs,
            sample_id=req["sample_id"],
        )
        skips = {
            "skip_preprocessing": skip_pre,
            "skip_postprocessing": skip_post,
        }
        # The ORDER of these branches is load-bearing, and the final ``else`` is
        # the one that surprises people (#1139). A spec-0.4 model that is not
        # Cellpose declines every branch above it: ``_fits_whole`` returns False
        # for 0.4 and ``_all_space_axes_fixed`` guards on 0.4 too, so neither of
        # the two middle branches can fire for it. It therefore reaches
        # ``predict_sample_without_blocking`` with padding ENABLED, which is why
        # an input the entry's off-grid pre-check refused may in fact have been
        # paddable — the pre-check reasons about the size the model declares, and
        # this path pads the outer boundary by the declared halo before the model
        # ever sees it. Routing such a model to blocking instead is NOT a fix:
        # ``predict_sample_with_blocking`` raises ``NotImplementedError`` for
        # ``v0_4.ModelDescr``, measured on ``discreet-rooster``.
        if default_blocksize_parameter:
            result = pipeline.predict_sample_with_blocking(sample, **skips)
        elif _fits_whole(pipeline.model_description, sample) and (
            cellpose or _all_space_axes_fixed(pipeline.model_description)
        ):
            # Nothing to tile, and the default path would still pad the outer
            # boundary by the declared halo. The skip flags are a matched pair:
            # cropping fires unconditionally and would remove a halo never added.
            #
            # The guard is deliberately NARROWER than ``_fits_whole`` alone. It
            # covers exactly the two cases where padding a sample that already
            # fits does harm:
            #   - Cellpose segments the padded border into extra cells.
            #   - A FIXED space extent cannot absorb a halo: the padded tensor is
            #     the wrong size and the model refuses outright, so a 256x256
            #     input to a fixed-256 model became 320x320 and was rejected,
            #     which is what made such models unreachable from every client.
            # It must NOT cover a parameterized non-Cellpose model, even though
            # ``_fits_whole`` accepts one that is on-grid and <= DINO_BLOCK_SIZE:
            # there the padding is the spec's own behaviour, the model gets the
            # halo as context and the halo is cropped back off. Skipping both for
            # such a model would return uncropped border pixels the spec marks
            # invalid and would silently change results for models that already
            # worked. The 384 cut-off inside ``_fits_whole`` is a Cellpose-DINO
            # block constant and carries no meaning for those models at all.
            result = pipeline.predict_sample_without_blocking(
                sample,
                skip_input_padding=True,
                skip_output_cropping=True,
                **skips,
            )
        elif cellpose:
            # Untouched on purpose. A Cellpose model that does not fit whole has
            # always tiled here, and that includes a FIXED-extent one such as
            # Cellpose-SAM: core carves the halo out of the block, so a fixed-256
            # model is fed 256-px tiles. Any fixed-extent refusal must therefore
            # sit AFTER this branch: placed before it, it rejects every
            # Cellpose-SAM image over 256 px. A too-small input on this path
            # still fails inside core rather than with an actionable message,
            # which is pre-existing and out of scope here.
            result = pipeline.predict_sample_with_blocking(
                sample,
                ns=_block_size_ns(pipeline.model_description, sample),
                **skips,
            )
        elif _all_space_axes_fixed(pipeline.model_description):
            # A non-Cellpose FIXED-extent model whose input does not fit whole.
            # The two directions are not symmetric:
            #   - LARGER tiles correctly, for the same reason the Cellpose path
            #     above does, so send it to blocking instead of letting the
            #     default path pad it and have the model refuse the padded size.
            #   - SMALLER cannot be tiled up to a size the input does not have.
            too_small = _fixed_extent_too_small(pipeline.model_description, sample)
            if too_small:
                raise ValueError(too_small)
            result = pipeline.predict_sample_with_blocking(sample, **skips)
        else:
            result = pipeline.predict_sample_without_blocking(sample, **skips)
        members = {
            str(key): member.data.data for key, member in result.members.items()
        }
        out = Path(req["output_dir"])
        out.mkdir(parents=True, exist_ok=True)
        for key, array in members.items():
            np.save(str(out / (key + ".npy")), array)
        _respond({"status": "ok"})
    except Exception as e:
        _respond({"status": "error", "message": repr(e)})

# The input was closed: give the model back and end, see ``end_program_at_rest``.
try:
    pipeline.unload()
except Exception as e:
    print("The model could not be given back:", repr(e), flush=True)
"""


_ARRAY_SHAPE_RE = re.compile(r"Array shape \((?P<shape>[^)]*)\) does not map to axes")
_AXIS_INFO_RE = re.compile(
    r"AxisInfo\(id='(?P<id>[^']*)', type='(?P<type>[^']*)', "
    r"size=AxisSize\(min=(?P<min>\d+|None), max=(?P<max>\d+|None), "
    r"step=(?P<step>\d+|None)\)\)"
)


def _axis_mismatch_hint(message: str) -> Optional[str]:
    """Turn bioimageio's axis ValueError into a sentence naming the remedy.

    The raw error is accurate and unactionable — it reprs the model's
    ``AxisInfo`` objects and leaves the caller to work out which axis is
    wrong and what to do. A participant hit exactly this in the 2026-11-11
    workshop with a grayscale image against Cellpose-SAM, whose channel
    axis is ``min=3, max=3`` (myco #0308).

    Returns ``None`` whenever anything is unrecognised, so an unparsed
    message falls through to the original text and is never made worse.

    The shape and the axis list are paired BY POSITION, so no axis is
    named when the two sequences have different lengths: bioimageio also
    tries permutations and singleton insertions, and pairing a 2-entry
    shape against 4 axes would name an axis at random. But "which axis"
    is only half the deliverable — the required sizes and the shape that
    arrived are still true on a rank mismatch, and that half is the
    actionable one. A grayscale file uploaded the ordinary way is exactly
    this case: ``imageio`` yields ``(H, W)`` and nothing between the
    upload and ``create_sample_for_model`` adds an axis, so the caller
    who prompted #0308 lands here rather than in the per-axis branch.
    """
    shape_m = _ARRAY_SHAPE_RE.search(message)
    if not shape_m:
        return None
    try:
        sizes = [
            int(part.strip())
            for part in shape_m.group("shape").split(",")
            if part.strip()
        ]
    except ValueError:
        return None

    axes = [
        (m.group("id"), m.group("type"), m.group("min"), m.group("max"))
        for m in _AXIS_INFO_RE.finditer(message)
    ]
    if not axes:
        return None

    wanted = ", ".join(
        (
            f"{a}={lo_ if lo_ != 'None' else 1}"
            if lo_ == hi_
            else f"{a}>={lo_ if lo_ != 'None' else 1}"
        )
        for a, _t, lo_, hi_ in axes
    )
    tail = (
        f" Required axis sizes: {wanted}; array shape given: "
        f"({', '.join(str(n) for n in sizes)}). Original error: {message}"
    )

    if len(axes) != len(sizes):
        missing = len(axes) - len(sizes)
        chan = [
            (i, int(lo_))
            for i, (a, _t, lo_, hi_) in enumerate(axes)
            if a == "channel" and lo_ == hi_ and lo_ != "None" and int(lo_) > 1
        ]
        remedy = ""
        # Only prescribe a concrete reshape when the axes the array is
        # missing are the LEADING ones — i.e. every axis it does supply is
        # a space axis. Otherwise the missing axes could be trailing and
        # ``arr[np.newaxis, ...]`` would put the data in the wrong place.
        if (
            missing > 0
            and chan
            and all(t == "space" for _a, t, _lo, _hi in axes[missing:])
        ):
            c_idx, c_n = chan[0]
            if c_idx < missing:
                news = ", ".join(["np.newaxis"] * missing)
                remedy = (
                    f" A single-channel (grayscale) image sent as a plain "
                    f"{len(sizes)}-D array carries no channel axis at all, and this "
                    f"model wants {c_n}. Add the missing leading axes and replicate "
                    f"the channel before calling infer, e.g. "
                    f"np.repeat(arr[{news}], {c_n}, axis={c_idx}), or supply a "
                    f"{c_n}-channel image."
                )
        return (
            f"the array has {len(sizes)} dimensions but this model declares "
            f"{len(axes)} axes, so no single axis can be named.{remedy}{tail}"
        )

    for idx, ((axis_id, _type, lo, hi), got) in enumerate(zip(axes, sizes)):
        low = int(lo) if lo != "None" else None
        high = int(hi) if hi != "None" else None
        if (low is not None and got < low) or (high is not None and got > high):
            break
    else:
        return None

    if low is not None and low == high:
        need = f"exactly {low}"
    elif high is None:
        need = f"at least {low}"
    else:
        need = f"between {low} and {high}"

    remedy = ""
    if axis_id == "channel" and got == 1 and low == high:
        remedy = (
            f" The image is single-channel (grayscale); this model wants "
            f"{low}. Replicate the channel before calling infer, e.g. "
            f"np.repeat(arr, {low}, axis={idx}) "
            f"for an array in this axis order, or supply a {low}-channel image."
        )
    return (
        f"the {axis_id!r} axis must be {need} but the array supplies {got}."
        f"{remedy}{tail}"
    )


def _read_pip(name: str) -> List[str]:
    """Load a ``requirements-*.txt`` file next to this module.

    Keeps the heavy pin list out of the ``@bioengine.app`` decorator so
    the deps look like a real requirements file — Dependabot / pip-audit
    can point at the file directly and PR diffs isolate dep bumps.
    """
    text = (Path(__file__).parent / name).read_text()
    return [
        line.strip()
        for line in text.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


#: Upper bound on ``pydantic`` inside an ``as-described`` custom env.
#:
#: ``bioimageio.spec`` 0.5.12.0 (the version ``bioimageio.core==0.11.0`` pins
#: exactly) calls the pydantic wrap handler as ``handler(value, info)`` in
#: ``_internal/io_packaging.py:package_file_descr_serializer`` — and the second
#: positional parameter of that handler is ``index_key``, not ``info``. The call
#: even carries a ``pyright: ignore[reportArgumentType]``. pydantic tolerated the
#: bogus argument through 2.13.x and VALIDATES it from 2.14.0, so every model
#: whose description carries a packaged ``FileDescr`` then fails format
#: validation with::
#:
#:     Error calling function `package_file_descr_serializer`:
#:     TypeError: 'index_key' is expected to be an integer or a string, got
#:     'SerializationInfo(...)'
#:
#: Measured 2026-11-14 on ``faithful-chicken``, one variable at a time, in the
#: model-runner image (python 3.11, spec 0.5.12.0 fixed): 2.12.5 OK, 2.13.0 OK,
#: 2.13.5 OK, **2.14.0 raises**, 2.14.3 raises. The standard runtime never hit
#: this only by luck — ``careamics==0.0.16`` requires ``pydantic<=2.12,>=2.11``
#: and so caps it there. A custom env has no careamics, declares only what the
#: model asks for, and therefore solved pydantic 2.14.3 from conda-forge.
#:
#: Upstream fixed the call site in ``bioimageio.spec`` 0.5.14.3 (``handler(value)``;
#: 0.5.14.2 and earlier are still affected), but that fix is UNREACHABLE here:
#: ``bioimageio.core==0.11.0`` requires ``bioimageio.spec==0.5.12.0`` exactly and
#: 0.11.0 is the newest core release. Drop this pin once a core release pairs with
#: spec >= 0.5.14.3.
#:
#: It is a LITERAL and not ``version("pydantic")`` on purpose. The two call sites
#: run in DIFFERENT deployments with different requirement files, and they must
#: produce the same env-name hash. Measured: the RuntimeApp env resolves pydantic
#: 2.12.0 (careamics-capped) while the EntryApp env resolves 2.14.3, so a derived
#: pin would make the two hashes disagree and no pre-built env would ever be
#: reused.
#:
#: HOW THIS PIN RETIRES, mechanically rather than by someone re-reading this block
#: (myco #0530). The condition above — "a core release that pairs with spec >=
#: 0.5.14.3" — is only reachable by moving ``bioimageio.core`` off 0.11.0 in
#: ``requirements-entry.txt`` and ``requirements-runtime.txt``, and
#: ``tests/apps/model-runner/test_custom_env_pydantic_pin.py`` FAILS the moment either
#: file does, naming this constant. So a core bump cannot land without someone being
#: told to check the spec pairing and delete this pin if the fix is in. Do not silence
#: that test by updating its constant: check the pairing first.
#:
#: The same test file also pins the OTHER two inputs to the env-name hash (myco
#: #0529): ``core_version`` and ``spec_version`` are parameters, not literals, and
#: each call site fills them from its own interpreter, so the hashes agree only while
#: both deployments install the same core.
CUSTOM_ENV_PYDANTIC_PIN = "pydantic<2.14"


#: Where environment builds keep their temporary files: the node's own disk.
LOCAL_BUILD_ROOT = "/tmp"
_BUILD_DIR_PREFIX = "mr-build-"
#: Below this the node could run full, which stops every pod on it.
_MIN_LOCAL_FREE_GB = 30.0


@contextlib.contextmanager
def local_build_env(env: Dict[str, str]) -> Iterator[Dict[str, str]]:
    """``env`` for a build, with its temporary folder on the node's own disk.

    The replica's ``TMPDIR`` is on the app's shared folder. A package compiled
    there gets its file times from the file server, and where that clock runs
    ahead, meson and make refuse source files "from the future".

    Falls back to ``env`` as it is when the local disk is short or not usable.
    The folder is removed afterwards. One that a killed replica left behind is
    removed by a later build, after a day.
    """
    root, folder = Path(LOCAL_BUILD_ROOT), None
    try:
        for old in root.glob(_BUILD_DIR_PREFIX + "*"):
            # One at a time: another build may just be removing its folder, and
            # cleaning must never decide where this build goes.
            with contextlib.suppress(OSError):
                if time.time() - old.stat().st_mtime > 86400:
                    shutil.rmtree(old, ignore_errors=True)
        free = shutil.disk_usage(root).free / 1024**3
        if free >= _MIN_LOCAL_FREE_GB:
            folder = tempfile.mkdtemp(prefix=_BUILD_DIR_PREFIX, dir=root)
        else:
            logger.warning(
                f"⚠️ [build] Only {free:.1f} GB free on the local disk; building in "
                f"{env.get('TMPDIR')} instead."
            )
    except OSError as e:
        logger.warning(
            f"⚠️ [build] The local disk cannot be used ({type(e).__name__}); "
            f"building in {env.get('TMPDIR')} instead."
        )
    if folder is None:
        yield dict(env)
        return
    try:
        yield {**env, "TMPDIR": folder, "TMP": folder, "TEMP": folder}
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def clock_ahead(folder: Path) -> float:
    """By how many seconds files written to ``folder`` are dated in the future."""
    with tempfile.NamedTemporaryFile(dir=folder, prefix=".clock-") as probe:
        return os.stat(probe.name).st_mtime - time.time()


def date_back(folder: Path) -> int:
    """Give every file under ``folder`` that is dated in the future a date just
    past. Says how many there were. Links themselves, never their targets."""
    past = time.time() - 1

    def one(path: str) -> int:
        try:
            if os.lstat(path).st_mtime <= past:
                return 0
            os.utime(path, (past, past), follow_symlinks=False)
            return 1
        except OSError:
            return 0

    paths = (os.path.join(d, name) for d, _, names in os.walk(folder) for name in names)
    with concurrent.futures.ThreadPoolExecutor(16) as pool:  # a network disk
        return sum(pool.map(one, paths))


# --- programs that run model code ------------------------------------------------

_STARTER = Path(__file__).with_name("fewer_rights.py")

#: More than this of a program's output or report is not read.
_MOST_TEXT = 64 * 1024 * 1024


#: The longest one test of a model, one inference or one step of a build may take.
LONGEST_RUN_S = 3600.0

#: Ray ends one of its own workers at 0.95.
_ALMOST_FULL = 0.9

#: More than this in the results of one inference is not taken.
_MOST_RESULTS = 8 * 1024**3


@functools.lru_cache(maxsize=1)
def _most_memory() -> int:
    """How much memory a model's program may use: three quarters of what this
    container has, so that the model ends and not the server."""
    sizes = [os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")]
    for name in ("memory.max", "memory/memory.limit_in_bytes"):
        with contextlib.suppress(OSError, ValueError):
            sizes.append(int(Path("/sys/fs/cgroup", name).read_text()))
    return min(sizes) * 3 // 4


def _look_at_group(group: int) -> int:
    """The memory all processes of a group hold. On the way, mark each as the
    first to end when memory runs out: a program can take that mark off itself."""
    total = 0
    for folder in Path("/proc").iterdir():
        if folder.name.isdigit():
            with contextlib.suppress(OSError, IndexError, ValueError):
                after_name = (folder / "stat").read_text().rsplit(")", 1)[1].split()
                if int(after_name[2]) == group:
                    (folder / "oom_score_adj").write_text("1000")
                    status = (folder / "status").read_text()
                    for kind in ("RssAnon:", "RssShmem:"):
                        total += int(status.split(kind)[1].split()[0]) * 1024
    return total


def _share_of_memory_used(cgroup: Path = Path("/sys/fs/cgroup")) -> float:
    """How full this container is, whoever uses it and however it is counted.
    What the kernel can drop at any time, files it has read, does not count."""
    for used, most, details, dropped in (
        ("memory.current", "memory.max", "memory.stat", "inactive_file"),
        (
            "memory/memory.usage_in_bytes",
            "memory/memory.limit_in_bytes",
            "memory/memory.stat",
            "total_inactive_file",
        ),
    ):
        with contextlib.suppress(OSError, ValueError, KeyError):
            limit = int((cgroup / most).read_text())
            if limit < 2**60:  # version 1 says a huge number for "no limit"
                lines = (cgroup / details).read_text().splitlines()
                files = int(dict(line.split() for line in lines)[dropped])
                return (int((cgroup / used).read_text()) - files) / limit
    with contextlib.suppress(OSError, ValueError, KeyError):
        lines = Path("/proc/meminfo").read_text().splitlines()
        sizes = {line.split(":")[0]: int(line.split()[1]) for line in lines}
        return 1 - sizes["MemAvailable"] / sizes["MemTotal"]
    return 0.0


class _Watch:
    """Ends a model's program that uses too much memory or takes too long.

    Also when the container is almost full, whatever the reason: a program can
    hold memory in ways that are not counted as its own, and the kernel might
    end the server instead of the model."""

    def __init__(
        self,
        process: "subprocess.Popen",
        pause_s: float = 0.1,
        gpu: Optional[Callable[[], Optional[str]]] = None,
        gpu_every_s: float = 60.0,
    ):
        self.process, self.reason, self._pause_s = process, None, pause_s
        self.begin()
        threading.Thread(target=self._look, daemon=True).start()
        if gpu:
            look = threading.Thread(
                target=self._look_at_gpu, args=(gpu, gpu_every_s), daemon=True
            )
            look.start()

    def begin(self) -> None:
        """A new task starts: count its time from now."""
        self._began = time.monotonic()
        self._until = self._began + LONGEST_RUN_S

    def rest(self) -> None:
        """Nothing to do for now; waiting is not limited."""
        self._until = float("inf")

    def resting(self) -> bool:
        return self._until == float("inf")

    def _look_at_gpu(self, gpu: Callable[[], Optional[str]], every_s: float) -> None:
        """A program can wait for ever for a GPU that is broken, without an error."""
        due = every_s
        while self.process.poll() is None and not self.reason:
            began = self._began
            if self._until == float("inf") or time.monotonic() - began < due:
                if time.monotonic() - began < every_s:
                    due = every_s  # another task
                time.sleep(min(1.0, every_s / 10))
                continue
            due = time.monotonic() - began + every_s
            broken = gpu()
            # The task may have ended while the GPU was asked.
            if broken and self._began == began and self._until != float("inf"):
                # ``_look`` sees it and ends the program.
                self.reason = f"the GPU of this server does not work: {broken}"

    def _look(self) -> None:
        looks = 0
        while self.process.poll() is None:
            # Ten times a second at the container, which is one small file; once
            # a second at every process of the group.
            if time.monotonic() > self._until:
                self.reason = f"it took more than {LONGEST_RUN_S / 60:.0f} minutes"
            elif _share_of_memory_used() > _ALMOST_FULL:
                self.reason = "the server had almost no memory left"
            elif looks % 10 == 0 and _look_at_group(self.process.pid) > _most_memory():
                gigabytes = _most_memory() / 1024**3
                self.reason = f"it used more than {gigabytes:.0f} GB of memory"
            if self.reason:
                logger.warning(f"⚠️ Ended the program of a model: {self.reason}")
                return end_group(self.process)
            looks += 1
            time.sleep(self._pause_s)

    def note(self) -> str:
        return f"\nThe model was stopped: {self.reason}." if self.reason else ""


@functools.lru_cache(maxsize=2)
def why_rights_stay(build: bool = False) -> Optional[str]:
    """Why a program cannot be started with fewer rights here; ``None`` if it can."""
    import subprocess

    read = [sys.prefix, sys.base_prefix]
    wanted = json.dumps({"read": read, "write": [], "build": build})
    command = [sys.executable, "-I", "-S", str(_STARTER), wanted]
    done = subprocess.run(
        [*command, sys.executable, "-c", "pass"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if done.returncode == 0:
        return None
    return done.stderr.strip()[-300:] or f"exit code {done.returncode}"


def may_run(model_id: str, build: bool = False) -> bool:
    """Whether the program of this model, or the build of its environment, gets
    fewer rights. Raises where that is not possible, unless the operator of the
    server has named the model in ``MODELS_WITHOUT_LIMITS`` (``*`` for all)."""
    problem = why_rights_stay(build)
    if not problem:
        return True
    named = os.environ.get("MODELS_WITHOUT_LIMITS", "").split(",")
    if not {"*", model_id} & {name.strip().rsplit("/", 1)[-1] for name in named}:
        raise RuntimeError(
            f"This server cannot limit what the {'packages' if build else 'code'} of "
            f"a model may reach, so it does not run {model_id!r} ({problem}). It "
            f"needs Linux {'6.7' if build else '5.13'} or newer on a 64-bit x86 "
            "processor, and a container that allows Landlock. Its operator can allow "
            "models by name in the setting MODELS_WITHOUT_LIMITS."
        )
    logger.warning(f"⚠️ {model_id} runs with all rights of this server: {problem}")
    return False


@functools.lru_cache(maxsize=2)
def conda_cuda_version(conda_bin: str) -> Optional[str]:
    """The CUDA version that conda finds on this machine, ``None`` without one.

    conda chooses the packages by it, with or without support for the GPU. A
    limited build cannot see the GPU, so ask before and tell the build, with
    ``CONDA_OVERRIDE_CUDA``. This runs no code of a model.
    """
    try:
        done = subprocess.run(
            [conda_bin, "info", "--json"], capture_output=True, text=True, timeout=60
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        logger.warning(f"⚠️ {conda_bin} did not say which CUDA it finds: {e}")
        return None
    # mamba writes "__cuda=13.0=0", conda ["__cuda", "13.0", "0"].
    found = re.search(r'__cuda[="\s,]+(\d+(?:\.\d+)*)', done.stdout)
    return found.group(1) if found else None


def limited_build(
    conda_bin: str, write: Iterable[object], read: Iterable[object] = ()
) -> List[str]:
    """What to put before a command that installs packages, so that it changes
    only ``write`` and connects only to port 443, and 53 for names. UDP is closed,
    so set ``RES_OPTIONS=use-vc`` in its environment: names are then asked for
    over TCP. Empty where that cannot be set, see ``may_run``."""
    if why_rights_stay(True):
        return []
    conda_folder = Path(shutil.which(conda_bin) or conda_bin).resolve().parent.parent
    wanted = {
        "read": [str(p) for p in (sys.base_prefix, conda_folder, *read)],
        "write": [str(p) for p in write],
        "build": True,
    }
    return [sys.executable, "-I", "-S", str(_STARTER), json.dumps(wanted)]


def end_group(process: "subprocess.Popen") -> None:
    """End a program started with ``start_new_session``, and all it started."""
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(process.pid, signal.SIGKILL)
    process.wait()


#: How long a program without work may take to end by itself.
_END_S = 10.0


def end_program_at_rest(process: "subprocess.Popen") -> None:
    """Close the input of a program that waits for its next task, so that it gives
    the GPU back and ends by itself. One that does not is ended like any other."""
    began = time.monotonic()
    with contextlib.suppress(OSError, ValueError):
        process.stdin.close()
    try:
        code = process.wait(_END_S)
        took = f"{time.monotonic() - began:.1f} s, exit code {code}"
        by = "by itself" if code >= 0 else "by force"
        logger.info(f"👋 The program of a model ended {by} in {took}")
    except Exception:  # subprocess.TimeoutExpired
        logger.warning(f"⚠️ The program of a model did not end in {_END_S:.0f} s")
    end_group(process)  # also what it has started


#: Put before every script that loads a model. ``bioimageio.spec`` asks GitHub
#: whether an author's name exists. It accepts that this takes too long, but not
#: that there is no connection, so say the first.
_NO_NETWORK = """
try:
    import httpx
    _get = httpx.get
    def _get_or_time_out(*args, **kwargs):
        try:
            return _get(*args, **kwargs)
        except httpx.TransportError as e:
            raise httpx.ConnectTimeout(str(e)) from e
    httpx.get = _get_or_time_out
except ImportError:
    pass
"""

#: Published models whose own code downloads a file when they load, which it no
#: longer can: the name it looks for, the address of a zip with it, its sha256.
_DOWNLOADS_OF_MODELS = {
    "happy-elephant": (
        "cellpose_nuclei_model",
        "https://github.com/ai4life-opencalls/oc-1-project-11/raw/"
        "f483eff3c07886d6df647e0c12a50cf2c695e2f9/resources/trained_models/"
        "cellpose_nuclei_model.zip",
        "745def6cea87723d22f458c26688513d421808d92a1dd4a907cd64a872c46a03",
    )
}


def _fetch_for(model_id: str, folder: Path) -> None:
    """Put the file this model would download into ``folder``. It is kept for the
    next time."""
    import hashlib
    import io
    import urllib.request
    import zipfile

    if model_id not in _DOWNLOADS_OF_MODELS:
        return
    name, url, expected = _DOWNLOADS_OF_MODELS[model_id]
    kept = Path(os.environ["HOME"]) / ".model-runner-downloads" / expected
    try:
        if not kept.exists():
            with urllib.request.urlopen(url, timeout=120) as answer:
                data = answer.read()
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"{url} is not the file that was reviewed")
            kept.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=kept.parent, delete=False) as new:
                new.write(zipfile.ZipFile(io.BytesIO(data)).read(name))
            os.replace(new.name, kept)
        shutil.copyfile(kept, folder / name)
    except Exception as e:
        raise RuntimeError(
            f"{model_id} needs the file {name!r} from {url}, and it could not be "
            f"fetched: {e}. Try again later."
        ) from e


class _ModelProgram:
    """A program that runs model code: what it may touch, and its own folder.

    It reads the interpreter, the model's files and ``given``, and changes only
    ``own``. Links cannot be made there, so what it leaves behind can be read
    without being led to another file.
    """

    def __init__(
        self, rdf_path: str, gpu: Optional[Callable[[], Optional[str]]] = None
    ):
        self.gpu = gpu
        self.model_folder = Path(rdf_path).resolve().parent
        self.limited = may_run(self.model_folder.name)
        self.root = Path(tempfile.mkdtemp(prefix="mr-model-")).resolve()
        self.given, self.own = self.root / "given", self.root / "own"
        for folder in (self.given, self.own / "home", self.own / "tmp"):
            folder.mkdir(parents=True)
        try:
            _fetch_for(self.model_folder.name, self.own)
        except BaseException:
            self.close()
            raise

    def environment(self, env: Dict[str, str]) -> Dict[str, str]:
        """``env`` with every place for caches and temporary files in ``own``."""
        home, tmp = str(self.own / "home"), str(self.own / "tmp")
        env = {k: v for k, v in env.items() if not k.startswith("XDG_")}
        env.pop("BIOIMAGEIO_CACHE_PATH", None)
        return {**env, "HOME": home, "TMPDIR": tmp, "TMP": tmp, "TEMP": tmp}

    def command(
        self,
        command: List[str],
        env: Dict[str, str],
        read: Iterable[object] = (),
        keep_fds: Iterable[int] = (),
        model_env: Optional[Dict[str, str]] = None,
    ) -> List[str]:
        if not self.limited:
            return command
        wanted = {
            "read": [
                *(sys.prefix, sys.base_prefix, str(_STARTER.parent)),
                *(p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p),
                *(str(p) for p in (*read, self.model_folder, self.given)),
            ],
            "write": [str(self.own)],
            "keep_fds": list(keep_fds),
            "env": model_env or {},
        }
        starter = [sys.executable, "-I", "-S", str(_STARTER), json.dumps(wanted)]
        return [*starter, *command]

    def run(
        self,
        command: List[str],
        env: Dict[str, str],
        read: Iterable[object] = (),
        timeout: Optional[float] = None,
        model_env: Optional[Dict[str, str]] = None,
    ) -> "subprocess.CompletedProcess":
        """Like ``subprocess.run`` with captured text, of which the end is kept.

        ``model_env`` is added to the program's environment by the starter, once
        the limits hold."""
        import subprocess

        env = self.environment(env)
        with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
            process = subprocess.Popen(
                self.command(command, env, read, model_env=model_env),
                env=env,
                cwd=self.own,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=err,
                start_new_session=True,
            )
            watch = _Watch(process, gpu=self.gpu)
            try:
                process.wait(timeout)
            finally:
                end_group(process)
            texts = []
            for stream in (out, err):
                size = stream.seek(0, os.SEEK_END)
                stream.seek(max(0, size - 1024 * 1024))
                texts.append(stream.read().decode(errors="replace"))
            texts[1] += watch.note()
        return subprocess.CompletedProcess(command, process.returncode, *texts)

    def report(self, path: Path) -> dict:
        """A JSON file the program wrote into its own folder."""
        if path.stat().st_size > _MOST_TEXT:
            raise RuntimeError("The model's test wrote a report that is too large.")
        return json.loads(path.read_text())

    def give(self, folder: str) -> Path:
        """Let the program read the files of ``folder``; no copy if it can be."""
        given = Path(tempfile.mkdtemp(dir=self.given))
        for file in Path(folder).iterdir():
            try:
                os.link(file, given / file.name)
            except OSError:
                shutil.copyfile(file, given / file.name)
        return given

    def take(self, folder: Path, target: str) -> None:
        """Copy the arrays the program wrote to ``target``. A copy, because the
        program still runs and could change a file after it was looked at."""
        Path(target).mkdir(parents=True, exist_ok=True)
        left = _MOST_RESULTS
        for name in sorted(p.name for p in folder.iterdir() if p.suffix == ".npy"):
            # Neither follows a link nor waits for the other end of a pipe.
            flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
            try:
                fd = os.open(folder / name, flags)
            except OSError as e:
                raise RuntimeError(f"The model left no plain file at {name!r}.") from e
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                os.close(fd)
                raise RuntimeError(f"The model left no plain file at {name!r}.")
            with open(fd, "rb") as source:
                if source.read(6) != b"\x93NUMPY":
                    raise RuntimeError(f"The model left no array at {name!r}.")
                source.seek(0)
                with open(Path(target) / name, "wb") as copy:
                    while part := source.read(min(left + 1, 16 * 1024**2)):
                        left -= len(part)
                        if left < 0:
                            gigabytes = _MOST_RESULTS / 1024**3
                            raise RuntimeError(
                                f"The results are larger than {gigabytes:.0f} GB."
                            )
                        copy.write(part)

    def close(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)

    def __enter__(self) -> "_ModelProgram":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _alt_venv_dirname(name: str, requirements: bytes) -> str:
    """Directory name of an alternate inference venv, keyed on its requirements.

    The venv lives on the shared HOME and is reused for as long as its ``.ready``
    marker exists. Keyed on the name alone, a venv built from an older
    requirements file was reused FOREVER: fixing the file (#1502, a pydantic
    bound) changed nothing on any HOME that already held a broken venv. Keyed on
    the requirements, a changed set builds a new venv beside the old one, and a
    warm child still running from the old directory is never pulled out from
    under itself. ``_remove_superseded_venvs`` removes the old directory later.

    Only the requirement lines count: comments, blank lines and surrounding
    whitespace are dropped before hashing, so editing the file's prose does not
    force a multi-gigabyte rebuild on every HOME.
    """
    import hashlib

    lines = []
    for raw in requirements.decode("utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if line:
            lines.append(line)
    digest = hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()
    return f"{name}-{digest[:12]}"


#: How long an environment that was replaced is kept. A day, because a replica of the
#: release before may still run from it, and the release may be taken back.
_KEEP_OLD_VENVS_S = 86400.0


def _remove_superseded_venvs(target: Path, name: str) -> None:
    """Remove the environments that ``target`` has replaced, each several GB.

    The day counts from when another environment is first used beside them: that
    leaves a mark, and using the marked one again takes its mark away."""
    try:
        for old in target.parent.glob(f"{name}*"):
            if old == target or not (old.name == name or old.name[len(name)] == "-"):
                continue
            mark = old / ".replaced"
            if not mark.exists():
                mark.touch()
            elif time.time() - mark.stat().st_mtime > _KEEP_OLD_VENVS_S:
                # Renamed first: nobody finds half an environment that says ready.
                old.rename(old.with_name(f".old-{old.name}"))
                logger.info(f"🧹 [{name}] Removing the old environment {old.name}")
        for old in target.parent.glob(f".old-{name}*"):
            shutil.rmtree(old, ignore_errors=True)
    except OSError as e:  # the other replica does the same at the same time
        logger.info(f"🧹 [{name}] Old environments are left for later: {e}")


def _is_pydantic_req(dep) -> bool:
    """True if ``dep`` pins the ``pydantic`` distribution itself.

    Matches the exact name only, so ``pydantic-core`` and ``pydantic-settings``
    are left alone — they are resolved by whatever ``pydantic`` is chosen, and a
    model that names one explicitly should keep its own constraint.
    """
    if not isinstance(dep, str):
        return False
    name = dep.split("::", 1)[-1].strip()
    for sep in (" ", "=", "<", ">", "!", "~", "["):
        name = name.split(sep, 1)[0]
    return name.lower() == "pydantic"


#: Conda implementations a ``custom_environment=True`` test can be driven
#: through, in preference order. ``mamba`` first for the libmamba solver;
#: ``conda`` accepts the same ``env create`` / ``env remove`` / ``run -n`` /
#: ``list -n`` / ``clean`` arguments this app passes, so either satisfies us.
#: ``micromamba`` is deliberately absent — it takes ``create`` rather than
#: ``env create`` and would need its own argv shapes, so claiming support for
#: it here would be untested.
CONDA_IMPLEMENTATIONS = ("mamba", "conda")


def resolve_conda_binary() -> Optional[str]:
    """Name of the first conda implementation on PATH, or ``None`` if neither is.

    ``custom_environment=True`` is the only feature that needs one: it shells
    out to build the model's declared env and to run ``bioimageio test``
    inside it. **No image this repo builds installs one** —
    ``docker/worker.Dockerfile`` and ``docker/model-runner.Dockerfile`` are
    both ``FROM python:3.11-slim``, and measured in
    ``ghcr.io/aicell-lab/bioengine-worker:0.16.112`` all three of ``conda``,
    ``mamba`` and ``micromamba`` are absent (myco #0527). The code predates
    that: it was written against a ``rayproject/ray`` base, which ships
    anaconda at ``/home/ray/anaconda3`` — still visible in the recorded
    output of ``tutorial_model_runner.ipynb``, where ``conda list`` reports
    ``mamba 2.5.0`` in that prefix.

    So resolve rather than assume. Returning ``None`` lets the caller refuse
    the call naming what is missing, instead of spawning a binary that is not
    there and rendering the resulting ``FileNotFoundError`` as a failed
    validation report about the model.
    """
    for name in CONDA_IMPLEMENTATIONS:
        if shutil.which(name):
            return name
    return None


#: Exclusive upper bound put on a custom env's ``python`` when the env leaves
#: it open (``python``, ``python>=3.11``) or does not name python at all.
#:
#: Measured 2026-12-22 (row 1687): conda-forge's newest python is 3.15, so an
#: open bound solved to 3.15. ``fill-voids`` (pulled by cellpose) and the
#: ``pydantic-core`` that ``CUSTOM_ENV_PYDANTIC_PIN`` selects (2.46.5) publish
#: no cp315 wheels, pip fell back to building them from source, and the runner
#: image has no C++ compiler. So a model that declared nothing wrong failed to
#: build its environment.
#:
#: 3.13 (exclusive) means 3.12, the newest minor the zoo's common stacks all
#: ship wheels for: tensorflow 2.16 stops at 3.12, while torch, pydantic-core
#: 2.46.5 and fill-voids go further. Whether a spec is capped is decided by what
#: it ADMITS (see ``cap_open_python``): any spec that admits nothing at or above
#: the cap (an exact or minor-level pin under it, ``<3.12``) is returned
#: byte-identical, so its env-name hash stays the same. A spec whose own upper
#: end lies above the cap (``>=3.10,<3.14``, ``<=3.13``) IS capped and its hash
#: changes.
CUSTOM_ENV_PYTHON_CAP = "3.13"


def _python_dep_parts(dep) -> Optional[tuple]:
    """``(name_part, spec, bracket)`` when ``dep`` is the conda ``python``
    package, else None.

    ``name_part`` keeps a channel qualifier (``conda-forge::python``). ``spec``
    is the version spec, from either the plain form (``python>=3.11``,
    ``python 3.10.*``) or the bracket form (``python[version='>=3.11']``);
    ``bracket`` says which form it came from, so a rewrite keeps the form.
    """
    if not isinstance(dep, str):
        return None
    chan, sep, bare = dep.rpartition("::")
    m = re.match(r"^\s*python(?![\w.-])\s*(.*)$", bare)
    if not m:
        return None
    rest = m.group(1).strip()
    b = re.match(r"^\[\s*version\s*=\s*['\"]?([^'\"\]]*)['\"]?\s*\]$", rest)
    if b:
        return (chan + sep + "python", b.group(1).strip(), True)
    if rest.startswith("["):
        return None  # another bracket key: not ours to reinterpret
    return (chan + sep + "python", rest, False)


def _vtuple(text: str) -> Optional[tuple]:
    parts = text.strip().split(".")
    try:
        return tuple(int(p) for p in parts)
    except ValueError:
        return None


def _vcmp(a: tuple, b: tuple) -> int:
    n = max(len(a), len(b))
    a = a + (0,) * (n - len(a))
    b = b + (0,) * (n - len(b))
    return (a > b) - (a < b)


def _clause_admits(clause: str, v: tuple) -> Optional[bool]:
    """Whether conda version clause ``clause`` admits version ``v``; ``None``
    when the clause is not understood (the caller then leaves the env alone)."""
    clause = clause.strip()
    if clause in ("", "*", "=*", "==*"):
        return True
    m = re.match(r"^(>=|<=|==|!=|~=|>|<|=)?\s*([0-9][0-9.]*)(\.\*|\*)?$", clause)
    if not m:
        return None
    op, ver, star = m.group(1) or "", m.group(2).rstrip("."), m.group(3)
    t = _vtuple(ver)
    if t is None:
        return None
    prefix = v[: len(t)] == t
    if op in ("", "=") or (op == "==" and star):
        return prefix  # fuzzy: "3.10", "=3.10", "3.10.*", "=3"
    if op == "==":
        return _vcmp(v, t) == 0
    if op == "!=":
        return not prefix if star else _vcmp(v, t) != 0
    if op == "~=":
        return _vcmp(v, t) >= 0 and v[: len(t) - 1] == t[:-1]
    c = _vcmp(v, t)
    return {">=": c >= 0, ">": c > 0, "<=": c <= 0, "<": c < 0}[op]


def _spec_admits(spec: str, v: tuple) -> Optional[bool]:
    """Conda version spec: ``|`` is OR, ``,`` is AND (``,`` binds tighter)."""
    any_true = False
    for alt in spec.split("|"):
        ok = True
        for clause in alt.split(","):
            r = _clause_admits(clause, v)
            if r is None:
                return None
            ok = ok and r
        any_true = any_true or ok
    return any_true


#: Versions a spec is probed with: every 3.x minor from 3.0 to 3.30 at patch
#: 0, 5 and 99, plus 4.0.0. "Open" means the spec admits one at or above the
#: cap; "satisfiable under the cap" means it admits one below it.
_PROBE_VERSIONS = [(3, m, p) for m in range(0, 31) for p in (0, 5, 99)] + [(4, 0, 0)]


def _python_spec_admits_cap(spec: str, cap_minor: int) -> tuple:
    """``(admits_at_or_above_cap, admits_below_cap)``, or ``(None, None)`` when
    the spec cannot be read.

    The probes are the fixed grid PLUS every version literal written in the
    spec, so an exact pin like ``==3.13.2`` is seen even though the grid only
    holds patches 0, 5 and 99 (review round 2). No invented neighbours: a
    "3.12.100" probe would call ``>3.12.99`` satisfiable under the cap and cap
    it into a spec no real python meets.
    """
    above = below = False
    extra = []
    for lit in re.findall(r"\d+(?:\.\d+)+", spec):
        t = _vtuple(lit)
        if t:
            extra.append(t)
    for v in _PROBE_VERSIONS + extra:
        r = _spec_admits(spec, v)
        if r is None:
            return None, None
        if r and (v[0] > 3 or v[1] >= cap_minor):
            above = True
        if r and v[0] == 3 and v[1] < cap_minor:
            below = True
    return above, below


def cap_open_python(dependencies: List) -> tuple:
    """``(dependencies, note)`` with an open python bound capped below
    :data:`CUSTOM_ENV_PYTHON_CAP`; ``note`` is ``None`` when nothing applies.

    "Open" is decided by what the spec ADMITS, not by its syntax (review
    round 1 on row 1687): ``python``, ``>=3.11``, ``>=3.10,<4``, ``~=3.10``,
    ``=3``, ``3.*``, ``=*`` and the bracket form all admit 3.13+ and are
    capped. A spec that admits nothing at or above the cap (``=3.11``,
    ``==3.10.4``, ``3.10.*``, ``<3.12``) is returned byte-identical, so its
    env-name hash and its cached build are unchanged.

    A spec that admits NOTHING below the cap (``>=3.13``) is left alone: capping
    it would make the env unsolvable. The note then says the requested minimum
    is above the supported cap, so a build failure there is legible (lead
    ruling, row 1687). A spec this cannot read is left alone with no note.
    An env naming no python gets ``python<cap`` (conda would solve newest).
    """
    cap = CUSTOM_ENV_PYTHON_CAP
    cap_minor = int(cap.split(".")[1])
    out: List = []
    note = None
    seen = False
    for dep in dependencies:
        parts = _python_dep_parts(dep)
        if parts is None:
            out.append(dep)
            continue
        seen = True
        name, spec, bracket = parts
        above, below = _python_spec_admits_cap(spec, cap_minor)
        if not above:  # None (unreadable) or bounded under the cap
            out.append(dep)
            continue
        if "|" in spec:
            # Alternatives are not rewritten: "(=3.12|3.13),<3.13" is rejected
            # by micromamba ('Version spec "" is an incorrect expression') while
            # the original solves (review round 2). Left as declared, said so.
            out.append(dep)
            note = (
                f"python bound {dep!r} admits a python at or above the supported "
                f"cap (<{cap}) but uses alternatives ('|'), which are not "
                "rewritten; left unchanged"
            )
            continue
        if not below:
            out.append(dep)
            kind = (
                "requests a minimum"
                if re.search(r"(^|[ ,])>", spec)
                else "pins a python"
            )
            note = (
                f"python bound {dep!r} {kind} at or above the supported cap "
                f"(<{cap}); left unchanged, so the env may resolve a python some "
                "packages publish no wheels for"
            )
            continue
        trivial = spec.strip() in ("", "*", "=*", "==*")
        # Measured: micromamba solves "python~=3.10,<3.13" to 3.15.3 (it does
        # not combine "~=" with a following clause), while ">=3.10,<3.13"
        # gives 3.12.16. An open "~=X.Y" admits ">=X.Y" within 3.x, and the cap
        # is tighter than its own upper end, so ">=" is the same set here.
        spec = re.sub(r"~=\s*", ">=", spec)
        if trivial:
            capped = f"<{cap}"
        else:
            capped = f"{spec},<{cap}"
        if bracket:
            new = f"{name}[version='{capped}']"
        else:
            # "python 3.*" keeps its space: "python3.*" is a different name.
            sep = "" if capped[0] in "<>=!~" else " "
            new = f"{name}{sep}{capped}"
        out.append(new)
        note = f"python bound {dep!r} was open; capped to {new!r}"
    if not seen:
        out.insert(0, f"python<{cap}")
        note = f"no python was declared; added 'python<{cap}'"
    return out, note


#: Places whose packages are the same for everybody who names them.
_COMMON_CHANNELS = (
    "conda-forge defaults nodefaults main r bioconda pytorch nvidia anaconda"
).split()
_COMMON_INDEXES = ("https://pypi.org/", "https://download.pytorch.org/")


def _is_fixed(requirement: str) -> bool:
    """Whether a pip line means the same whoever writes it, and whenever: a
    package by name from a common index, or an address with a hash. One line,
    one thing: what is not recognised counts as not fixed."""
    if not requirement.isprintable():
        return False  # a line break makes two lines of it
    line = re.sub(r"(^|\s+)#.*$", "", requirement).strip()  # a comment, as pip does
    name = r"[A-Za-z0-9][\w.\-]*(\[[\w,.\- ]*\])?"
    index = "|".join(re.escape(url) for url in _COMMON_INDEXES)
    kinds = (
        name + r"\s*([<>=!~(][\w.*+!<>=~,() ]*)?(;[\w.\-<>=!~'\"() ]*)?",
        name + r" *@ *https://[^\s#]+#sha256=[0-9a-f]{64}",
        name + r" *@ *git\+https://[^\s@#]+@[0-9a-f]{40}",
        r"--pre|--no-deps|--prefer-binary",
        r"(--no-binary|--only-binary)[ =][\w.,:\-]+",
        rf"(--index-url|--extra-index-url|--find-links|-i|-f)[ =]({index})(?!.*\.\.)[\w./\-+]*",
    )
    return any(re.fullmatch(kind, line) for kind in kinds)


def may_share_environment(conda_env: dict) -> bool:
    """Whether two models with this description may use one environment.

    Not if it points to something its author can change afterwards, or that is
    next to it: a local path, an address without a hash, a channel or an index
    of their own.
    """
    channels = conda_env.get("channels") or []
    for item in conda_env.get("dependencies") or []:
        if isinstance(item, dict):
            if set(item) != {"pip"} or not all(map(_is_fixed, item["pip"])):
                return False
            continue
        # A name and a version. In brackets it could name a channel again.
        channel, _, package = item.rpartition("::")
        channels = [*channels, *([channel] if channel else [])]
        if not re.fullmatch(r"[A-Za-z0-9_][\w.\-]*[\w.*+!<>=~,| \-]*", package):
            return False
    return all(channel in _COMMON_CHANNELS for channel in channels)


def pin_bioimageio_conda_env(
    conda_env, core_version: str, spec_version: str, model: str
):
    """Return ``conda_env`` with ``bioimageio.core``/``.spec`` pinned to the
    given versions in its pip section, and ``pydantic`` bounded; the model's
    other deps are untouched.

    An ``as-described`` custom env otherwise solves ``bioimageio.core>=0.9.4``
    fresh from conda-forge, so the harness the test actually runs under drifts
    from the RuntimeApp's own core/spec. Pinning makes a custom-env test run
    against the same core/spec a standard-env run uses. Applied identically by
    the RuntimeApp (wrapping ``get_conda_env`` while ``test_description`` builds
    each weight format's env) and the EntryApp pre-build
    (``_compute_conda_env_name``) so both derive the SAME env-name hash and the
    pre-built env is reused instead of cold-rebuilt. ``==`` on core also
    suppresses the upstream ``>=0.9.4`` floor; ``.spec`` is never touched by
    normalization.

    ``pydantic`` is bounded by :data:`CUSTOM_ENV_PYDANTIC_PIN` for the same
    reason the other two are pinned: it is part of the harness, not the model.
    Pinned core/spec with a freely-solved pydantic is not a reproducible harness
    — see that constant for the measured break and why the bound is a literal.

    The env ``name`` is dropped so the hash depends only on channels +
    dependencies: two models declaring the same deps (even under different
    ``environment.yaml`` names) resolve to the same env and share it. If they may
    not (``may_share_environment``), a comment with the ``model``'s name makes the
    description, and so the hash, its own.
    """
    from bioimageio.spec.conda_env import BioimageioCondaEnv

    data = conda_env.model_dump(mode="python")
    data["name"] = None
    kept: List = []
    pip: List[str] = []
    for dep in data.get("dependencies", []):
        if isinstance(dep, dict) and "pip" in dep:
            pip = list(dep["pip"])
            continue
        bare = dep.split("::", 1)[-1] if isinstance(dep, str) else dep
        if isinstance(bare, str) and (
            bare.startswith("bioimageio.core") or bare.startswith("bioimageio.spec")
        ):
            continue
        # A conda-level ``pydantic`` would be solved by conda and would defeat
        # the pip bound below, so it goes too.
        if _is_pydantic_req(dep):
            continue
        kept.append(dep)

    own = [] if may_share_environment(data) else [f"# only for {model}"]
    kept, _ = cap_open_python(kept)

    pip = [
        p
        for p in pip
        if not (p.startswith("bioimageio.core") or p.startswith("bioimageio.spec"))
        and not _is_pydantic_req(p)
    ]
    pip += [
        f"bioimageio.core=={core_version}",
        f"bioimageio.spec=={spec_version}",
        CUSTOM_ENV_PYDANTIC_PIN,
        *own,
    ]
    kept.append({"pip": pip})
    data["dependencies"] = kept
    return BioimageioCondaEnv.model_validate(data)


#: How often the peak-GPU-memory sampler polls NVML while a test runs. A spike
#: shorter than this is invisible to it, which is why ``peak_mb`` is published
#: as a LOWER BOUND with this interval beside it in the same field.
_GPU_SAMPLE_INTERVAL_MS = 250

#: Recorded in the field so a later, better measurement can be told apart from
#: this one without a schema version negotiation.
_GPU_MEASUREMENT_METHOD = "device-delta"


def _cuda_device_name() -> Optional[str]:
    """Name of CUDA device 0 — the card a child process inherits — or None.

    Read through ``libcuda`` rather than NVML on purpose. NVML enumerates in
    its own order, and ``CUDA_VISIBLE_DEVICES`` is interpreted by CUDA in
    CUDA's order (FASTEST_FIRST unless ``CUDA_DEVICE_ORDER=PCI_BUS_ID``, which
    nothing in Ray or this repo sets), so an NVML index names a different card
    from the one the model runs on whenever several GPUs are visible.

    Uses ``cuDeviceGetName`` only — no context is created, so this does not
    leave a primary CUDA context in a process whose design keeps CUDA in the
    children. Returns None rather than guessing when the driver is absent.
    """
    try:
        import ctypes

        lib = ctypes.CDLL("libcuda.so.1")
        if lib.cuInit(0) != 0:
            return None
        dev = ctypes.c_int()
        if lib.cuDeviceGet(ctypes.byref(dev), 0) != 0:
            return None
        buf = ctypes.create_string_buffer(256)
        if lib.cuDeviceGetName(buf, ctypes.c_int(len(buf)), dev) != 0:
            return None
        name = buf.value.decode(errors="replace").strip()
        return name or None
    except Exception:
        return None


def _declared_weight_formats(rdf_path: str) -> Optional[str]:
    """The weight formats the tested RDF declares, comma-joined.

    ``test_description`` loops over every declared weight format, so a
    multi-format model legitimately exercises several and a single-valued
    answer would be a guess about which one produced the peak. Returns
    ``None`` rather than inventing a value when the RDF cannot be read.
    """
    try:
        import yaml

        with open(rdf_path, "r") as f:
            data = yaml.safe_load(f)
        weights = (data or {}).get("weights") or {}
        names = sorted(str(k) for k in weights.keys())
        return ",".join(names) or None
    except Exception:
        return None


def rdf_declares_own_environment(rdf: Optional[dict]) -> bool:
    """True iff any weight-format entry declares an authored dependency file,
    in either spec dialect.

    **This is the one definition of "the model declares its own environment",
    and it is a question about the MODEL, not about the caller.** Both
    deployments read it: ``RuntimeDeployment`` stamps the answer onto every
    test report, and ``EntryDeployment`` uses it to decide whether a
    ``custom_environment=True`` test can mean anything and whether an
    ``infer`` refusal is entitled to say the model declares an environment of
    its own. Deciding it from the caller's ``custom_environment`` flag instead
    made the report assert a false claim about any model tested with the flag
    set that declares no dependency file.

    The RDF is read as raw YAML rather than through ``bioimageio.spec``, so
    both dialects appear verbatim and BOTH must be handled:

    * v0.5 — ``dependencies: {source: environment.yaml, ...}``
    * v0.4 — ``dependencies: "conda:environment.yaml"``, a
      ``"<manager>:<path>"`` string

    Matching only the v0.5 mapping silently denied every v0.4 model its
    declared environment: 9 of the zoo's models use the string form
    (7 ``conda:environment.yaml``, 1 ``conda:dependencies.yaml``, 1
    ``pip:./requirements.txt``). ``stupendous-sheep`` is one, which is why a
    ``custom_environment=True`` test on it came back stamped
    ``test_environment=standard`` in ~90s, too fast to have solved an env.

    When False, ``bioimageio.spec.get_conda_env`` builds a framework-default
    env from the framework name alone. Those defaults are frequently
    unsolvable in practice — the classic example is ``pytorch_state_dict``
    without deps, where ``mkl==2024.*`` is pinned against ``pytorch<1.14``
    which requires ``mkl<2023``. ``_execute_test`` uses this to force
    ``custom_environment=False`` silently rather than surfacing a confusing
    mamba-solve failure to the caller.
    """
    weights = (rdf or {}).get("weights") or {}
    if not isinstance(weights, dict):
        return False
    for wf in weights.values():
        if not isinstance(wf, dict):
            continue
        deps = wf.get("dependencies")
        if isinstance(deps, dict) and deps.get("source"):
            return True
        # v0.4: "<manager>:<path>". Require a non-empty path so a bare
        # "conda:" does not read as a declaration.
        if isinstance(deps, str) and deps.partition(":")[2].strip():
            return True
    return False


def weights_with_own_environment(rdf_path: str) -> List[str]:
    """The weight formats of an RDF on disk that name an environment, in its order."""
    import yaml

    with open(rdf_path, "r") as f:
        weights = (yaml.safe_load(f) or {}).get("weights") or {}
    return [
        name
        for name, entry in weights.items()
        if rdf_declares_own_environment({"weights": {name: entry}})
    ]


def own_environment_python(name: str) -> Path:
    """The Python of an environment that the entry has built for a model."""
    envs = Path(os.environ["HOME"]) / ".bioengine-conda" / "envs"
    return envs / name / "bin" / "python"


#: ``python_env`` of a call names an environment of the model itself with this in front.
OWN_ENVIRONMENT = "own:"


def model_declares_own_environment(rdf_path: str) -> bool:
    """:func:`rdf_declares_own_environment` for an RDF still on disk.

    Unreadable or unparseable answers False — the same direction every other
    RDF-derived guard in this bundle fails: a model whose RDF cannot be read
    is not accused of declaring anything.
    """
    try:
        import yaml

        with open(rdf_path, "r") as f:
            rdf = yaml.safe_load(f)
    except Exception:
        return False
    return rdf_declares_own_environment(rdf if isinstance(rdf, dict) else None)


class _PeakGpuMemorySampler:
    """GPU memory a model test used, as a delta over the REPLICA'S OWN reader.

    **The reader is passed in, and it must be the replica's CUDA reader.**
    ``RuntimeDeployment`` already holds a ``CudaMemorySampler``
    (``bioengine/_app/gpu_memory.py``): ``cuMemGetInfo`` on CUDA device 0 of
    the replica's own ordering. Two reasons that is the only correct source
    here, both learned the hard way:

    1. **NVML's index is not CUDA's index.** ``CUDA_VISIBLE_DEVICES`` is read
       by CUDA in its own order, which is FASTEST_FIRST unless
       ``CUDA_DEVICE_ORDER=PCI_BUS_ID`` — and nothing in Ray or this repo sets
       that (0 hits). Resolving the variable as an NVML index therefore watches
       a DIFFERENT card from the one the child runs on whenever more than one
       GPU is visible, and publishes a 0 that looks like a measurement.
    2. **NVML's ``memoryUsed`` is untrue on the clusters this is for.** This
       repo already documents it: on vGPU C-series time-slicing the guest's
       NVML value latches stale readings (an idle GPU reporting ~14 GiB) and
       carries a fixed offset, which is why ``cuMemGetInfo`` was introduced
       (#160, naming KTH A40-16C and deNBI). A latched reading makes the delta
       ~0 — the same false zero, on exactly the hardware the feature targets.

    **A zero delta is NOT a measurement.** A model that ran on a GPU never used
    zero bytes, so a zero means the measurement missed it. That is unknown, and
    unknown is written as NO field — never as ``0``, which a fit check would
    read as "needs no GPU memory" and wave onto any card.

    **Every number is an UPPER BOUND.** The reader is device-wide, so anything
    else on the card during the run is inside the rise. The replica itself
    always holds a CUDA context, so a "quiet card" cannot be established from
    inside; rather than claim an exclusivity that cannot be checked, the field
    reports ``exclusive: null`` and ``upper_bound: true`` always. An upper bound
    is the safe direction for "does it fit?" — it can hide a model that would
    have fitted, never recommend one that will not.

    **Also a lower bound in time**: a spike shorter than the sampling interval
    is invisible, so the interval travels with the number.

    **``mode="cpu"`` means no GPU is assigned to this replica**, read the way
    ``_get_accelerator_name`` reads it, and nothing else.
    """

    def __init__(
        self,
        reader=None,
        device_name: Optional[str] = None,
        interval_ms: int = _GPU_SAMPLE_INTERVAL_MS,
    ):
        #: callable -> (used_bytes, total_bytes) device-wide, from the
        #: replica's own CUDA context. None means nothing can be measured.
        self._reader = reader
        self._device_name = device_name
        self.interval_ms = int(interval_ms)
        self._stop = None
        self._thread = None
        self._baseline_used = None
        self._peak_used = None
        self._device_total = None
        self._usable = False
        self._error = None

    @staticmethod
    def _assigned_device() -> str:
        """What Ray gave this replica. Empty means no GPU at all."""
        return os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()

    def start(self) -> "_PeakGpuMemorySampler":

        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._loop, name="gpu-delta-sampler", daemon=True
        )
        self._thread.start()
        return self

    def stop(self) -> None:
        """Idempotent, so a ``finally`` may call it after a normal stop."""
        if self._stop is not None:
            self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=10)
            self._thread = None

    def __enter__(self) -> "_PeakGpuMemorySampler":
        return self.start()

    def __exit__(self, *exc) -> bool:
        self.stop()
        return False

    def _prime(self) -> bool:
        """Take the BEFORE reading. Split from ``_loop`` so the measurement can
        be driven a step at a time in a test without a thread."""
        if self._reader is None:
            self._error = "this replica has no CUDA memory reader"
            return False
        try:
            used, total = self._reader()
        except Exception as e:
            self._error = f"the CUDA reader failed: {e}"
            return False
        self._baseline_used = int(used)
        self._peak_used = int(used)
        self._device_total = int(total)
        self._usable = True
        return True

    def _tick(self) -> None:
        try:
            used, _total = self._reader()
        except Exception:
            return
        used = int(used)
        if self._peak_used is None or used > self._peak_used:
            self._peak_used = used

    def _loop(self) -> None:
        if not self._assigned_device():
            return
        if not self._prime():
            return
        try:
            while True:
                if self._stop.wait(self.interval_ms / 1000.0):
                    break
                self._tick()
        except Exception as e:
            self._error = f"sampling failed: {e}"

    def result(self, framework: Optional[str] = None) -> Optional[dict]:
        """The ``gpu_memory`` field, or ``None`` to write no field at all.

        ``None`` means NOT MEASURED and must be written as an ABSENT key —
        never as zero, and never as ``mode="cpu"``.
        """
        measured_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        if not self._assigned_device():
            return {
                "mode": "cpu",
                "peak_mb": None,
                "device_name": None,
                "device_total_mb": None,
                "measured_at": measured_at,
                "framework": framework,
                "method": _GPU_MEASUREMENT_METHOD,
                "sample_interval_ms": self.interval_ms,
                "exclusive": None,
                "upper_bound": False,
            }
        if not self._usable or self._baseline_used is None:
            logger.info(
                "\u2139\ufe0f [test] GPU memory not measured "
                f"({self._error or 'the device could not be read'}); "
                "the report will carry no gpu_memory field."
            )
            return None
        delta = max((self._peak_used or 0) - self._baseline_used, 0)
        if delta <= 0:
            # A model that ran on a GPU never used zero bytes, so this is the
            # measurement missing it -- an unreadable card, a latched reading,
            # or a run shorter than one sample. Unknown, not 0.
            logger.info(
                "\u2139\ufe0f [test] GPU memory delta was zero on a GPU replica; "
                "recording it as unmeasured rather than as 0 MB."
            )
            return None
        return {
            "mode": "cuda",
            "peak_mb": round(delta / (1024 * 1024), 1),
            "device_name": self._device_name,
            "device_total_mb": (
                round(self._device_total / (1024 * 1024), 1)
                if self._device_total
                else None
            ),
            "measured_at": measured_at,
            "framework": framework,
            "method": _GPU_MEASUREMENT_METHOD,
            "sample_interval_ms": self.interval_ms,
            # Device-wide reader + the replica's own context: a quiet card
            # cannot be established from in here, so exclusivity is unknown
            # and the number is always conservative.
            "exclusive": None,
            "upper_bound": True,
        }


#: Run in a FRESH process, because that is what fails. On 2026-12-18 one of three
#: production GPUs broke after its replica had started: the CUDA context the
#: replica already held kept answering, while every new inference child died in
#: ``t.to(device)`` with "CUDA error: out of memory" on a GPU that was almost
#: empty. ctypes, not torch, so it answers in well under a second.
#: Exit 0: usable. 3: not usable, reason on stdout. 4: cannot tell (no driver).
_GPU_PROBE_SCRIPT = """
import ctypes, sys
try:
    c = ctypes.CDLL("libcuda.so.1")
except OSError as e:
    print(f"libcuda.so.1 not loadable: {e}"); sys.exit(4)
dev, ctx = ctypes.c_int(), ctypes.c_void_p()
def ck(name, rc):
    if rc:
        print(f"{name} failed with CUDA error {rc}"); sys.exit(3)
ck("cuInit", c.cuInit(0))
ck("cuDeviceGet", c.cuDeviceGet(ctypes.byref(dev), 0))
rc = c.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev)
if rc == 2:  # out of memory: from here nobody can see whether it is full
    print("cuCtxCreate failed with CUDA error 2"); sys.exit(5)
ck("cuCtxCreate", rc)
free, total = ctypes.c_size_t(), ctypes.c_size_t()
def free_mb():
    # Not the driver's count (NVML): on a virtual GPU that can be hours old.
    ck("cuMemGetInfo", c.cuMemGetInfo_v2(ctypes.byref(free), ctypes.byref(total)))
    return free.value >> 20
def close():
    # Give back what was taken before the end, not by the end.
    ck("cuCtxDestroy", c.cuCtxDestroy_v2(ctx))
def take(mb):
    ptr = ctypes.c_uint64()
    rc = c.cuMemAlloc_v2(ctypes.byref(ptr), ctypes.c_size_t(mb << 20))
    if rc == 2 and free_mb() < mb + 512:
        close(); print("the GPU is full"); sys.exit(0)
    ck(f"cuMemAlloc of {mb} MiB after {taken} MiB, with {free.value >> 20} MiB free,", rc)
    ck("cuMemsetD8", c.cuMemsetD8_v2(ptr, ctypes.c_ubyte(1), ctypes.c_size_t(mb << 20)))
most = free_mb() * 3 // 4
taken = 0
take(64)
# Not all of it: another program may take some in the meantime.
while "much" in sys.argv and taken + 512 <= most:
    take(512)
    taken += 512
ck("cuCtxSynchronize", c.cuCtxSynchronize())
close()
"""

#: Text in a child's error that makes the GPU itself a suspect.
_GPU_SUSPECT_MARKERS = (
    "the gpu of this server does not work",
    "out of memory",
    "cuda error",
    "no cuda-capable device",
    "cuda unknown error",
    "cuda driver initialization failed",
    "no cuda gpus are available",
)


#: More than this is enough to open a GPU; it takes 0.3 to 0.5 GB.
_MB_TO_OPEN_A_GPU = 1536
#: How long the look at the GPU may take. On a healthy one it is 0.2 s.
_GPU_PROBE_S = 30.0


T = TypeVar("T")


def _answer_in_time(ask: Callable[[], T], seconds: float) -> Optional[T]:
    """``ask()``, or ``None`` when it takes too long. Its thread is then left behind:
    a call that hangs in the driver of a GPU can not be ended."""
    answer: List[T] = []
    thread = threading.Thread(target=lambda: answer.append(ask()), daemon=True)
    thread.start()
    thread.join(seconds)
    return answer[0] if answer else None


def _probe_gpu(
    attempts: int = 2,
    pause_s: float = 3.0,
    much: bool = True,
    free_mb: Optional[Callable[[], int]] = None,
) -> Optional[str]:
    """Why a new process cannot use this replica's GPU, or ``None``.

    ``much``: it takes three quarters of the memory that the GPU calls free, because one
    that is going gave 5 GB and refused the next 0.8 GB with 10 GB free (2026-12-29).
    Not while a model runs, which may need that memory.

    ``free_mb``: asked when the GPU cannot be opened for want of memory. A full GPU is
    a healthy one, and only who has it open already can see which it is. Without it,
    as beside a model that runs, there is no verdict then.

    A replica is only ever taken out of service on a failure the driver reported, or
    when it gave no answer at all, and only when that was so ``attempts`` times.
    ``None`` also when the probe cannot tell (no driver).

    The process has the rights of a model's program. If a driver needs more than
    that, the replica says so here; the models would only run on the processor.
    """
    import subprocess
    import sys

    command = [sys.executable, "-c", _GPU_PROBE_SCRIPT, *(["much"] if much else [])]
    if not why_rights_stay():
        wanted = {"read": [sys.prefix, sys.base_prefix], "write": []}
        starter = [sys.executable, "-I", "-S", str(_STARTER), json.dumps(wanted)]
        command = [*starter, *command]
    reason = None
    for i in range(attempts):
        if i:
            time.sleep(pause_s)
        try:
            process = subprocess.Popen(
                command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True
            )
        except OSError as e:
            logger.warning(f"⚠️ [gpu] Probe could not be started: {e}")
            return None
        try:
            said, _ = process.communicate(timeout=_GPU_PROBE_S)
        except subprocess.TimeoutExpired:
            # Not waited for: a process that hangs in the driver may never end.
            process.kill()
            reason = f"it gave no answer for {_GPU_PROBE_S:.0f} s"
            logger.warning(f"⚠️ [gpu] {reason}")
            continue
        reason = said.strip()[:200]
        if process.returncode == 5 and free_mb:
            free = _answer_in_time(free_mb, _GPU_PROBE_S)
            if free is not None and free < _MB_TO_OPEN_A_GPU:
                return None
            reason += f", although {'?' if free is None else free} MiB are free"
        elif process.returncode != 3:
            return None
    return reason


def _venv_build_failed_check(python_env: Optional[str]) -> dict:
    """``inference_check`` for a test whose alternate venv could not be built.

    The smoke test was NOT run, so this records no measurement of the model.
    The message is fixed text on purpose: a pip build failure's stderr can
    contain ``ModuleNotFoundError:`` (a failed sdist build), and the report path
    refuses ``infer`` on any dependency marker in this field. Quoting the build
    error would publish a one-off build failure as "the runner's environment
    lacks a module" and refuse a servable model for everyone (review round 3 on
    #1102). The full error is in the replica log.
    """
    return {
        "status": "failed",
        "error": (
            f"inference smoke test not run: the {python_env} venv this model is "
            "served in could not be built on this replica (see the replica log)"
        ),
    }


@bioengine.app(
    num_cpus=1,
    gpu_memory_mb=-1,
    memory_mb=12 * 1024,
    pip=_read_pip("requirements-runtime.txt"),
    # ``max_ongoing_requests=10`` intentionally lets requests queue at
    # the replica's asyncio queue behind ``_gpu_lock``. Ray Serve's
    # autoscaler only counts ongoing requests that reached a replica
    # (not those waiting at the router), so keeping this at 1 would
    # hide backlog and never trigger scale-up. With 10 and the internal
    # lock, the router forwards up to 10 concurrent RPCs per replica
    # and the lock serialises GPU work — autoscaler observes queue
    # depth. Precedent: apps/cell-image-search/main.py uses the same
    # pattern with max_ongoing_requests=10 and target=3.
    max_ongoing_requests=10,
    # Finite, deliberately. An absent ``max_queued_requests`` is Ray Serve's
    # unbounded sentinel (-1): the router accepts every dispatch and retries
    # placement for ever, logging "Failed to route request after 50 attempts
    # over 22.89s. Retrying." Measured on a production cluster after the
    # concurrent workload driving it was cut from 16 sessions to 2: the runtime
    # kept rejecting 341-700 requests a minute for at least 8 minutes while
    # completing 4-11, and no metric counted the waiting work.
    #
    # WHY 20 AND NOT MORE, with the arithmetic written out because a round
    # number here is a claim about waiting time:
    #   * throughput is 2 replicas serialised on ``_gpu_lock`` at 22-126 s per
    #     predict, so the cluster retires 2 predicts per 22-126 s;
    #   * up to ``max_ongoing_requests`` x replicas = 20 requests are already AT
    #     the replicas holding the received marker, and those are exempt from
    #     the entry's routing deadline;
    #   * so a request admitted to THIS queue waits for those 20 to drain
    #     first: 10 x 22-126 s = 220-1260 s before it can even be assigned.
    # At the fast end a 20-deep queue is fully inside the entry's 600 s
    # deadline ((20+20)/2 x 22 = 440 s). At the slow end nothing queued here can
    # start within it, whatever the depth — which is the point: the DEADLINE is
    # the guarantee, and the DEPTH only decides how quickly a request that
    # cannot be served learns so. An immediate ``BackPressureError`` turned into
    # "busy, retry later" is strictly more useful to a caller than the same
    # answer after ten minutes of waiting, so the queue is kept shallow enough
    # that admission is close to a promise.
    #
    # The entry's own cap stays deeper (200) deliberately: a refusal here
    # reaches the caller as a failed job carrying a reason, while a drop at the
    # entry loses a request id the caller is already holding.
    max_queued_requests=20,
    autoscaling_config={
        "min_replicas": 1,
        "initial_replicas": 1,
        "max_replicas": 2,
        # Scale up when >3 ongoing per replica — with 1 replica and
        # 4 ongoing (1 running + 3 queued behind the lock), metric
        # 4/1 > 3 triggers a scale-up to 2. Then 4/2 = 2 ≤ 3 → stay.
        "target_ongoing_requests": 3.0,
        "metrics_interval_s": 2.0,
        "look_back_period_s": 10.0,
        # 10 min after the last scale-up condition clears before
        # scaling down — avoids thrashing on bursty traffic.
        "downscale_delay_s": 600,
        "upscale_delay_s": 0.0,
    },
    health_check_period_s=30.0,
    health_check_timeout_s=30.0,
    # Bumped from 120s: with ``max_ongoing_requests=10`` a full backlog
    # may need several minutes to drain through the lock-serialised
    # GPU work before the replica exits cleanly.
    graceful_shutdown_timeout_s=300.0,
    graceful_shutdown_wait_loop_s=2.0,
)
class RuntimeDeployment:
    """GPU-resident bioimage.io model executor."""

    # Per-request scratch on the app's shared PVC-backed HOME. EntryDeployment
    # writes ``input/<key>.npy`` here on ``infer()`` receipt; this app
    # reads inputs from disk, deletes the input dir, writes outputs to
    # ``output/<key>.npy``, and records step timestamps in
    # ``state.json``. Kept in sync with ``EntryDeployment._INFERENCE_DIR_NAME``.
    _INFERENCE_DIR_NAME = ".model-runner-inference"
    # Which model each replica has loaded; the entry reads it to choose one.
    _PARTS_DIR_NAME = ".model-runner-parts"
    # The resident child, see ``__init__``.
    _warm: Optional[dict] = None
    # When a model last failed here with an error of the GPU; 0 after one that did not.
    _failed_at: float = 0.0
    # Name of this replica on that board. ``None`` until it is known.
    _part: Optional[str] = None

    def __init__(self) -> None:
        # Serialises GPU work — predict + test both acquire this lock
        # so only one request touches the GPU at a time even when
        # ``max_ongoing_requests=10`` lets multiple RPCs reach the
        # replica. That extra queue is intentional: Ray Serve's
        # autoscaler needs to see it to scale up.
        # Calls for the loaded model go first, see ``parts.Turns``.
        self._gpu_lock = Turns()
        # Only the entry talks to other services. This part runs models.
        for name in ("HYPHA_TOKEN", "HF_READ_TOKEN"):
            os.environ.pop(name, None)
        # One resident inference child, reused for consecutive predicts of
        # the SAME model and evicted (killed → VRAM reclaimed) only on a
        # model switch / test / error / teardown. ``None`` when no child is
        # resident. Guarded entirely by ``_gpu_lock``. See ``_spawn_warm``.
        self._warm = None
        # Set to the driver's reason once a load failure is traced to the GPU.
        # Read by the health check; never cleared, the replica is replaced.
        self._gpu_unusable: Optional[str] = None
        # Route bioimageio.spec + bioimageio.core log messages through
        # loguru. Their loggers are ``logger.disable()``-d by default
        # (standard convention for libraries), so per-weight-format
        # progress, conda subprocess spawns, and the like never surface
        # in the replica's stderr otherwise. Enabling once at replica
        # init is idempotent.
        try:
            from loguru import logger as _loguru_logger

            _loguru_logger.enable("bioimageio")
        except Exception as e:
            logger.warning(f"Could not enable bioimageio loguru sink: {e}")

    def _inference_dir(self) -> Path:
        """Base directory for per-request input/output/state files."""
        return Path(os.environ["HOME"]) / self._INFERENCE_DIR_NAME

    @staticmethod
    def _write_state_file(state_path: Path, state: Dict[str, float]) -> None:
        """Write ``state.json`` atomically via rename so the entry
        never observes a half-written file when polling.
        """
        tmp = state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(state))
        tmp.replace(state_path)

    # === GPU fitness ===

    @bioengine.async_init
    async def _refuse_an_unusable_gpu(self) -> None:
        """Do not come into service on a GPU a new process cannot use."""
        if getattr(self, "_bioengine_has_gpu", False):
            reason = await asyncio.to_thread(_probe_gpu)
            if reason:
                raise RuntimeError(f"This replica's GPU is not usable: {reason}")
        try:
            await self._announce()
        except Exception as e:
            # The entry then leaves the choice to Ray Serve, as before.
            logger.warning(f"Calls cannot be sent to this replica by name: {e}")

    async def _announce(self) -> None:
        """Let the entry send a call to exactly this replica.

        Ray Serve can prefer the replicas that hold a certain model. The "model" that
        this replica names is itself.
        """
        from ray import serve

        part = serve.get_replica_context().replica_id.unique_id

        @serve.multiplexed(max_num_models_per_replica=1)
        async def named(part: str) -> str:
            return part

        await named(part)
        self._named, self._part = named, part
        await asyncio.to_thread(self._write_board)

    def _write_board(
        self,
        model: Optional[str] = None,
        used: float = 0,
        python_env: Optional[str] = None,
    ) -> None:
        """Say which model is loaded here. Without arguments: the same as before."""
        if self._part is None:
            return
        if used:
            self._on_board = {
                "model": model,
                "model_key": self._gpu_lock.loaded,
                "used": used,
                # The entry does not remove an environment that is loaded.
                "python_env": python_env,
            }
            if model:
                self._failed_at = 0.0
        try:
            board = Board(Path(os.environ["HOME"]) / self._PARTS_DIR_NAME)
            if self._gpu_unusable:
                board.remove(self._part)
            else:
                board.write(
                    self._part,
                    **getattr(self, "_on_board", {}),
                    failed_at=self._failed_at,
                )
        except OSError as e:
            logger.warning(f"Could not write which model is loaded: {e}")

    @bioengine.health_check
    async def _report_an_unusable_gpu(self) -> None:
        """Fail once a load failure has been traced to the GPU, so Ray Serve
        stops routing here and replaces the replica. Reads a flag only: the
        probe itself runs where the failure happened, not every 30 s."""
        await asyncio.to_thread(self._write_board)
        if self._gpu_unusable:
            raise RuntimeError(
                f"This replica's GPU is not usable: {self._gpu_unusable}"
            )

    def _raise_if_condemned(self) -> None:
        """Refuse work once this replica's GPU is known to be unusable.

        Checked right after taking ``_gpu_lock``: Ray Serve goes on routing here
        until several health checks in a row have failed, and requests may
        already be waiting on the lock. Each would load a model only to fail.
        """
        if self._gpu_unusable:
            raise RuntimeError(
                "The GPU of the replica that took this request is not usable "
                f"({self._gpu_unusable}). This is a fault of the server, not of "
                "the model or the input. The replica has been taken out of "
                "service; please submit the request again."
            )

    def _free_gpu_mb(self) -> Optional[Callable[[], int]]:
        """The free memory as this replica sees it, which has the GPU open."""
        sampler = getattr(self, "_bioengine_gpu_sampler", None)
        if sampler is None:
            return None

        def ask() -> int:
            try:
                used, total = sampler.sample()
            except RuntimeError as e:
                logger.warning(f"⚠️ [gpu] It does not say what is free: {e}")
                return _MB_TO_OPEN_A_GPU  # no reason to call it full
            return (total - used) >> 20

        return ask

    def _gpu_look(self) -> Optional[Callable[[], Optional[str]]]:
        """What asks after the GPU while a model's program runs, if there is one."""
        if not getattr(self, "_bioengine_has_gpu", False):
            return None

        def look() -> Optional[str]:
            reason = _probe_gpu(much=False)
            if reason:
                # At once, not when the program has ended: one that is stuck in the
                # driver cannot be ended, and nothing after it would ever run.
                self._gpu_unusable = reason
                logger.error(f"❌ [gpu] Taking this replica out of service: {reason}")
            return reason

        return look

    def _raise_if_gpu_unusable(self, error_text: Optional[str] = None) -> None:
        """After a child failed: is it the GPU, and not the model?

        ``error_text`` is what the child said; without a word about the GPU in
        it nothing is probed. ``None`` probes whatever the failure was.

        Called once the child is gone, so its own memory is free again. A model
        that is really too big leaves a GPU that passes the probe, and the
        caller raises its usual error. Blocking; every caller is in a thread.
        """
        if not getattr(self, "_bioengine_has_gpu", False):
            return
        self._raise_if_condemned()  # found while the program ran
        if error_text is not None and not any(
            m in error_text.lower() for m in _GPU_SUSPECT_MARKERS
        ):
            return
        reason = _probe_gpu(free_mb=self._free_gpu_mb())
        if reason is None:
            if error_text is not None:  # it was an error of the GPU all the same
                self._failed_at = time.time()
                self._write_board()
            return
        self._gpu_unusable = reason
        logger.error(f"❌ [gpu] Taking this replica out of service: {reason}")
        self._raise_if_condemned()

    # === Liveness ===

    @bioengine.method
    async def ping(self) -> str:
        """Fast liveness probe used by EntryDeployment before every GPU-bound method."""
        return "pong"

    # === Memory accounting (used by test/predict log lines) ===

    def _get_memory_usage(self) -> tuple:
        """Return current ``(cpu_bytes, gpu_bytes)`` for this process."""
        import psutil

        cpu_mem = psutil.Process().memory_info().rss
        gpu_mem = 0
        try:
            import pynvml

            pynvml.nvmlInit()
            try:
                device_count = pynvml.nvmlDeviceGetCount()
                for i in range(device_count):
                    handle = pynvml.nvmlDeviceGetHandleByIndex(i)
                    info = pynvml.nvmlDeviceGetMemoryInfo(handle)
                    gpu_mem += info.used
            finally:
                pynvml.nvmlShutdown()
        except (ImportError, Exception):
            pass
        return cpu_mem, gpu_mem

    def _conda_list(self, env_names, env_vars, program=None, read=()) -> str:
        """Packages in the environment(s) the test actually ran in.

        Upstream leaves ``saved_conda_list`` to a lazy property that shells
        ``conda list`` with no target, so it reports whichever env is active in
        the serializing process — for us the replica's base anaconda, which
        contains none of the model's dependencies.

        ``test_description`` builds one env per weight format, so a multi-format
        model legitimately has several; all are listed rather than picking one.

        ``program`` lists a model's own environment: mamba starts the python in
        it to ask for the pip packages, and that is the model's code.
        """
        import subprocess
        import sys

        def _run(cmd):
            if program:
                proc = program.run(cmd, env_vars, read, timeout=300)
            else:
                proc = subprocess.run(
                    cmd, capture_output=True, text=True, env=env_vars, check=False
                )
            if proc.returncode != 0:
                return f"`{' '.join(cmd)}` exited with {proc.returncode}"
            return proc.stdout

        try:
            if env_names:
                # Reached only from the custom-env path, which has already
                # refused if nothing resolves — but this writes a *provenance*
                # field, so say so plainly rather than spawning a missing
                # binary and reporting its errno as the model's environment.
                conda_bin = resolve_conda_binary()
                if conda_bin is None:
                    return (
                        "could not list the model's environment: none of "
                        f"{list(CONDA_IMPLEMENTATIONS)} is installed in this "
                        "replica's image"
                    )
                # Each ``conda list`` already opens with its own
                # "# packages in environment at <path>:" line, so that doubles as
                # the section delimiter — nothing needs inventing.
                return "\n\n".join(
                    _run([conda_bin, "list", "-n", name]) for name in sorted(env_names)
                )
            return _run([sys.executable, "-m", "pip", "list", "--format=freeze"])
        except Exception as e:
            return f"Failed to list packages: {e}"

    def _get_accelerator_name(self) -> str:
        """Name of the accelerator visible to THIS replica, or ``cpu``.

        Reads CUDA_VISIBLE_DEVICES before touching NVML: NVML enumerates every
        device injected into the container, so a CPU-only replica would
        otherwise name a GPU it cannot use. Deliberately not torch —
        ``get_device_name`` calls ``_lazy_init`` and leaves a primary CUDA
        context in a process whose whole design is to keep CUDA in child
        processes.
        """
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        if not visible:
            return "cpu"
        # NAME THE CARD THROUGH CUDA, NOT THROUGH AN NVML INDEX.
        #
        # This used to resolve CUDA_VISIBLE_DEVICES' first entry as an NVML
        # index. That is wrong whenever more than one GPU is visible: CUDA
        # reads the same variable in ITS OWN order, which is FASTEST_FIRST
        # unless CUDA_DEVICE_ORDER=PCI_BUS_ID, and nothing in Ray or this repo
        # sets that. Measured on a three-GPU host: with CUDA_VISIBLE_DEVICES=0
        # the child ran on an RTX 3090 while this named a Quadro P400 — so the
        # report paired a 2 GB card's name with a 24 GB card's memory.
        #
        # ``cuDeviceGet(0)`` is CUDA's device 0 under the same ordering the
        # child inherits, so the name matches the card every other number in
        # the report describes. A UUID form needs no lookup at all.
        name = _cuda_device_name()
        if name:
            return name
        first = visible.split(",")[0].strip()
        if first.startswith(("GPU-", "MIG-")):
            # Unambiguous on its own, and NVML can resolve it by UUID without
            # the index mapping above.
            try:
                import pynvml

                pynvml.nvmlInit()
                try:
                    handle = pynvml.nvmlDeviceGetHandleByUUID(first.encode())
                    raw = pynvml.nvmlDeviceGetName(handle)
                    return raw.decode() if isinstance(raw, bytes) else str(raw)
                finally:
                    pynvml.nvmlShutdown()
            except Exception as e:
                logger.warning(f"⚠️ Could not resolve accelerator name by UUID: {e}")
        # Deliberately NOT falling back to the index lookup: a wrong card's
        # name is worse than no name, by the same rule the memory field uses.
        return "unknown"

    # === Subprocess env hardening ===

    _SENSITIVE_ENV_NEEDLES = ("TOKEN", "SECRET", "PASSWORD", "CREDENTIAL", "API_KEY")

    def _safe_subprocess_env(self) -> Dict[str, str]:
        """Return ``os.environ`` minus obviously-sensitive entries.

        Test subprocesses (bioimageio CLI, mamba) don't need the
        RuntimeDeployment's Hypha credentials. Denylist any env-var name
        containing ``TOKEN`` / ``SECRET`` / ``PASSWORD`` /
        ``CREDENTIAL`` / ``API_KEY`` — covers ``HYPHA_TOKEN``,
        ``BIOENGINE_ARTIFACT_TOKEN``, ``BIOIMAGE_IO_TOKEN``, and any
        generic cloud credentials leaking through. Everything else
        (``PATH``, ``HOME``, ``TMPDIR``, ``PYTHONPATH``, ``LANG``,
        ``CUDA_VISIBLE_DEVICES``, ``BIOENGINE_APP_DIR``,
        ``HYPHA_ARTIFACT_VERSION``) is preserved.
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
        (``$CONDA_PREFIX/envs/``, ``~/.mamba/pkgs``) are not writable
        cross-replica inside the Ray worker pod. HOME is
        set by ``bioengine._app.replica_init`` to
        ``<app_dir>/home/`` on the app's PVC, which is
        cross-replica RWX under the bioengine layout, so envs built
        by EntryDeployment are visible to this RuntimeDeployment on the same
        path.

        This used to cite ``/home/ray/anaconda3/envs/`` as the prefix being
        redirected away from. That is the ``rayproject/ray`` layout and no
        image this repo builds has it (myco #0527) — the redirect is still
        needed, just not for that reason.
        """
        env_vars = self._safe_subprocess_env()
        mamba_root = Path(os.environ["HOME"]) / ".bioengine-conda"
        (mamba_root / "envs").mkdir(parents=True, exist_ok=True)
        (mamba_root / "pkgs").mkdir(parents=True, exist_ok=True)
        env_vars["CONDA_ENVS_PATH"] = str(mamba_root / "envs")
        env_vars["CONDA_PKGS_DIRS"] = str(mamba_root / "pkgs")
        return env_vars

    # === Testing ===

    def _test(
        self,
        rdf_path: str,
        custom_environment: bool = False,
    ) -> dict:
        """Run ``bioimageio.core.test_description`` in a subprocess.

        **Both paths spawn a subprocess.** The point is GPU / CUDA
        context isolation: PyTorch caches allocator arenas inside
        its Python process's CUDA context and does not release them
        across calls even after ``torch.cuda.empty_cache()``. Running
        the model in the RuntimeDeployment's own process therefore leaves
        multi-GB of VRAM pinned across tests. Testing in a child
        process side-steps this — the OS reclaims the entire context
        (and all its VRAM) when the subprocess exits, no matter what
        state the model left behind.

        ``custom_environment=False`` (default):
            Spawn ``sys.executable -c <script>`` where the script
            imports ``test_description`` and runs it with
            ``runtime_env="currently-active"``. The child inherits
            the replica's venv via ``sys.executable`` + Ray's
            virtualenv layout, so the same package pins are in
            effect — this is the environment ``infer()`` will use in
            production. See ``_run_bioimageio_test_subprocess``.

        ``custom_environment=True``:
            Delegates to
            ``test_description(runtime_env="as-described")`` which
            already shells out through ``run_command`` (env create,
            env exec, ``bioimageio test`` inside the env). We rewrite
            ``conda`` on the first arg to whatever
            ``resolve_conda_binary()`` found — ``mamba`` when present,
            for the faster libmamba solver, else ``conda`` itself.
            **Neither is guaranteed:** this used to claim "both binaries
            ship in the replica image at ``/home/ray/anaconda3/bin/``",
            which was true of the ``rayproject/ray`` base and is false of
            every image this repo builds (myco #0527). So the branch
            raises up front when neither resolves, rather than spawning a
            missing binary. Envs are pre-built and
            cached on the shared PVC by the EntryDeployment (LRU eviction under
            a size ceiling), so this side normally finds them present
            and does not create or remove them.

        Enabling ``loguru`` output for the ``bioimageio`` namespace
        (spec + core) at replica init makes conda subprocess spawns
        and per-weight-format progress visible in the replica's
        stderr.
        """
        import subprocess

        if not Path(rdf_path).exists():
            raise FileNotFoundError(f"RDF not found: {rdf_path}")

        try:
            if not custom_environment:
                report = self._run_bioimageio_test_subprocess(rdf_path)
                if isinstance(report, dict):
                    # Overwritten post-hoc rather than assigned pre-dump: the
                    # summary is serialized in the child process, so the lazy
                    # property has already fired by the time we see the dict.
                    report["saved_conda_list"] = self._conda_list(
                        None, self._safe_subprocess_env()
                    )
                return report

            # custom_environment=True: run inside the model's declared
            # conda env via mamba. Env creation is now owned by the
            # EntryDeployment (``_prebuild_conda_envs``) so this replica's
            # GPU isn't held during a multi-minute mamba solve.
            # ``bioimageio.core.test_description(runtime_env="as-described")``
            # still does its own existence probe
            # (``mamba run -n <hash> python --version``) — that lands
            # on the PVC-backed HOME that Entry populated → env
            # found → mamba env create is skipped → straight to the
            # actual ``bioimageio test`` subprocess.
            #
            # Envs are cached across calls in
            # ``$HOME/.bioengine-conda/envs/`` so a second test of
            # the same model reuses the same env in seconds. No
            # auto-cleanup here — Entry decides lifecycle.
            #
            # Refuse before spawning anything. ``test_description`` shells out
            # to the conda implementation for its own env probe, so with none
            # installed the first thing that happens is
            # ``FileNotFoundError: 'mamba'`` from deep inside the call — which
            # the EntryDeployment then renders as a ``status="failed"``
            # *validation report about the model*, carrying the traceback as its
            # single unnamed detail. The model is not what failed. The
            # EntryDeployment refuses this call earlier (``_execute_test``);
            # this guard covers a direct ``runtime.test`` caller and keeps the
            # precondition stated where it is actually needed (myco #0527).
            conda_bin = resolve_conda_binary()
            if conda_bin is None:
                raise RuntimeError(
                    "custom_environment=True needs a conda implementation on "
                    f"PATH to build the model's declared environment, and none "
                    f"of {list(CONDA_IMPLEMENTATIONS)} is installed in this "
                    "replica's image. This is a limitation of the image, not a "
                    "fault in the model: re-run with custom_environment=False "
                    "to test in the serving runtime's own environment, or "
                    "deploy on a worker image that ships one."
                )

            from bioimageio.core import test_description

            mamba_env_vars = self._mamba_env_vars()

            solved_env_names = set()
            program = _ModelProgram(rdf_path, self._gpu_look())
            summary = program.own / "tests"
            conda_program = Path(shutil.which(conda_bin) or conda_bin)
            may_read = [conda_program.resolve().parent.parent]

            def mamba_run_command(args):
                args = list(args)
                if args and args[0] == "conda":
                    args[0] = conda_bin
                # core passes its own "conda run -n <hash> ..." through here, so
                # this is the only place the solved env's name is visible to us.
                if "-n" in args and args.index("-n") + 1 < len(args):
                    solved_env_names.add(args[args.index("-n") + 1])
                logger.info(f"🐍 [conda] running: {' '.join(args)}")
                envs = Path(mamba_env_vars["CONDA_ENVS_PATH"])
                read = [*may_read, *(envs / name for name in solved_env_names)]
                model_env = None
                if program.limited and args[1:3] == ["run", "-n"]:
                    # Its variables first, then the program itself without conda
                    # in between: only the process that was started, not its
                    # children, may use its own folder in /proc, as CUDA must.
                    write = (
                        "import json, os; json.dump(dict(os.environ), open('env', 'w'))"
                    )
                    asked = [*args[:4], "python", "-c", write]
                    if program.run(asked, mamba_env_vars, read).returncode == 0:
                        model_env = program.report(program.own / "env")
                        args = args[4:]
                        if args[0] == "bioimageio":
                            main = "from bioimageio.core.__main__ import main\nmain()"
                            args = ["python", "-c", _NO_NETWORK + main, *args[1:]]
                proc = program.run(args, mamba_env_vars, read, model_env=model_env)
                for report in summary.rglob("*.json"):
                    if report.stat().st_size > _MOST_TEXT:
                        report.unlink()
                # Route child stdio through the replica logger — a
                # compact tail is enough to diagnose mamba failures
                # without flooding the log ring with libmamba trace
                # lines.
                if proc.stdout:
                    for line in proc.stdout.rstrip().splitlines()[-20:]:
                        logger.info(f"[mamba:stdout] {line}")
                if proc.stderr:
                    for line in proc.stderr.rstrip().splitlines()[-20:]:
                        logger.info(f"[mamba:stderr] {line}")
                if proc.returncode != 0:
                    raise subprocess.CalledProcessError(
                        proc.returncode,
                        args,
                        output=proc.stdout,
                        stderr=proc.stderr,
                    )

            # Deliberately omit ``expected_type`` here — the ``bioimageio
            # test`` CLI in some model envs does not recognise
            # ``--expected-type=<type>``, and ``test_description`` would
            # otherwise pass it into the subprocess and fail with
            # ``unrecognized arguments: --expected-type=model``. We know
            # ``model_id`` resolves to a model artifact (the
            # ``bioimage-io/model-runner`` service is scoped to models),
            # so losing the type assertion is not a real gap.
            #
            # Pin ``bioimageio.core``/``.spec`` in every weight-format env to
            # this replica's installed versions so the custom-env test runs
            # against the same harness a standard-env test does — rather than
            # whatever conda-forge resolves ``>=0.9.4`` to. ``test_description``
            # loops weight formats internally and calls the module-level
            # ``get_conda_env`` per format; wrap that name so each env is
            # pinned while the model's own deps stay as declared. The
            # EntryApp pre-build applies the identical pin, so the env-name
            # hash still matches and the pre-built env is reused. Safe to
            # patch the module global here: ``_test`` is the process's only
            # ``get_conda_env`` caller and runs serialized under ``_gpu_lock``.
            from importlib.metadata import version
            import bioimageio.core._resource_tests as _rt

            core_version = version("bioimageio.core")
            spec_version = version("bioimageio.spec")
            _orig_get_conda_env = _rt.get_conda_env

            def _pinned_get_conda_env(*, entry):
                return pin_bioimageio_conda_env(
                    _orig_get_conda_env(entry=entry),
                    core_version,
                    spec_version,
                    model=program.model_folder.name,
                )

            _rt.get_conda_env = _pinned_get_conda_env
            try:
                validation_summary = test_description(
                    rdf_path,
                    runtime_env="as-described",
                    run_command=mamba_run_command,
                    working_dir=summary,
                )
                # Assign BEFORE model_dump so the lazy ``conda_list`` property never
                # fires; overwriting afterwards would let it run first.
                envs = Path(mamba_env_vars["CONDA_ENVS_PATH"])
                read = [*may_read, *(envs / name for name in solved_env_names)]
                validation_summary.saved_conda_list = (
                    self._conda_list(solved_env_names, mamba_env_vars, program, read)
                    if solved_env_names
                    else "could not determine the model's environment"
                )
            finally:
                _rt.get_conda_env = _orig_get_conda_env
                program.close()
            return validation_summary.model_dump(mode="json")
        except Exception as e:
            logger.error(f"❌ Model test failed: {str(e)}")
            raise

    def _run_bioimageio_test_subprocess(self, rdf_path: str) -> dict:
        """Run ``test_description(runtime_env="currently-active")`` in a
        child Python process and return the summary dict.

        We spawn via ``sys.executable`` so the child lands in the same
        Ray-managed virtualenv as this replica (same package pins),
        then drive ``test_description`` via a small inline script. The
        subprocess writes the ``ValidationSummary`` model-dump to a
        JSON temp file and we read that back — round-tripping through
        JSON keeps the data flat and avoids any cross-process
        cloudpickle. RDF path and output path are passed as
        ``argv[1:]`` so the script has no interpolated string content
        (safe against filenames with quotes / backslashes).
        """
        import json
        import subprocess
        import sys
        import tempfile

        script = (
            "import json, sys\n"
            f"sys.path.insert(0, {str(Path(__file__).parent)!r})\n"
            "from bioimageio.core import test_description\n"
            "rdf_path, out_path = sys.argv[1], sys.argv[2]\n"
            "summary = test_description(\n"
            "    rdf_path, expected_type='model', runtime_env='currently-active'\n"
            ")\n"
            "with open(out_path, 'w') as f:\n"
            "    json.dump(summary.model_dump(mode='json'), f)\n"
        )

        with _ModelProgram(rdf_path, self._gpu_look()) as program:
            summary_path = str(program.own / "summary.json")
            logger.info(
                f"🐍 [test] Spawning bioimageio subprocess for CUDA "
                f"context isolation: {sys.executable} -c <inline> "
                f"{rdf_path} {summary_path}"
            )
            result = program.run(
                [
                    sys.executable,
                    "-c",
                    _NO_NETWORK + script,
                    str(rdf_path),
                    summary_path,
                ],
                self._inference_child_env(None),
            )
            # Route child stdio through the replica's logger so
            # bioimageio's own log lines (progress, per-weight-format
            # status) surface here — without this, replica stderr is
            # silent about what the child actually did.
            if result.stdout:
                for line in result.stdout.rstrip().splitlines()[-40:]:
                    logger.info(f"[test:stdout] {line}")
            if result.stderr:
                for line in result.stderr.rstrip().splitlines()[-40:]:
                    logger.info(f"[test:stderr] {line}")

            summary_file = Path(summary_path)
            if not summary_file.exists():
                raise RuntimeError(
                    f"bioimageio test subprocess exited with code "
                    f"{result.returncode} without producing a summary "
                    f"(stderr tail: {(result.stderr or '')[-500:]!r})"
                )
            return program.report(summary_file)

    async def test(
        self,
        rdf_path: str,
        custom_environment: bool = False,
        python_env: Optional[str] = None,
        only_on: Optional[str] = None,
    ) -> Union[dict, str]:
        """Test model inference. ``only_on``: as in ``predict_from_disk``.

        When ``custom_environment=False`` (default), the test runs in
        the currently-active RuntimeDeployment venv — same interpreter that
        serves inference. Fast, and validates what the caller will
        actually use.

        When ``custom_environment=True``, the test runs inside the
        conda environment declared by the model's weights description
        (``bioimageio.core`` ``runtime_env="as-described"``). Env
        creation uses ``mamba`` (via a swapping ``run_command``); envs
        are pre-built and cached on the shared PVC by the EntryDeployment
        (LRU-evicted under a size ceiling), not removed per call.

        ``python_env`` names the venv ``infer()`` serves this model in (the
        entry's ``_python_env_for``), and the default-environment inference
        smoke test runs under that same interpreter. Without it the smoke
        test would measure a venv ``infer()`` never uses for the model: the
        Cellpose-3 models fail to import under the runtime's Cellpose 4, the
        report records an ``ImportError``, and the report-path refusal then
        refuses a model ``infer()`` serves (live D3 run on #1102,
        famous-fish).
        """
        if only_on and only_on != self._part:
            return ELSEWHERE
        # Build the alternate venv BEFORE taking the lock, as ``infer`` does:
        # a multi-gigabyte build touches no GPU and must not hold it. A failed
        # build is NOT retried: the smoke test resolves its interpreter through
        # ``_ensure_alt_venv`` too, and would rebuild (up to ~50 min of pip)
        # while holding the card (review round 3 on #1102). The smoke test is
        # skipped instead and recorded as not run (``_venv_build_failed_check``).
        venv_build_failed = False
        if python_env:
            try:
                await asyncio.to_thread(self._ensure_alt_venv, python_env)
            except Exception as e:
                venv_build_failed = True
                logger.warning(
                    f"⚠️ [test] Building the {python_env} venv for the "
                    f"inference smoke test failed; the smoke test is skipped: {e}"
                )
        # GPU serialisation: ``max_ongoing_requests=10`` allows requests
        # to queue at the replica so the autoscaler sees them, but only
        # one may hold the GPU at a time.
        async with self._gpu_lock.turn():
            self._raise_if_condemned()
            cpu_before, gpu_before = self._get_memory_usage()
            logger.info(
                f"📊 [test] Memory before: CPU: {cpu_before / (1024 * 1024):.2f} MB, "
                f"GPU: {gpu_before / (1024 * 1024):.2f} MB"
            )

            # The test child assumes a clean CUDA context. Evict any
            # resident warm inference child first so its VRAM is reclaimed
            # before the test subprocess loads the model — otherwise a
            # warm model would contend for VRAM with the tested one on a
            # time-sliced GPU (no per-replica VRAM isolation).
            if self._warm is not None:
                logger.info("🔄 [test] Evicting warm inference child before test")
            await asyncio.to_thread(self._evict_warm)
            self._gpu_lock.loaded = None
            await asyncio.to_thread(self._write_board, None, time.time())

            # Peak GPU memory is sampled across BOTH child runs below — the
            # test subprocess and the default-env inference smoke test. The
            # smoke test is the one that mirrors what ``infer()`` serves, so
            # excluding it would under-report the number a user needs to size a
            # card. The warm child was evicted just above, so the descendant
            # set is quiet before sampling starts. ``finally`` rather than a
            # ``with`` over this whole block only because the block is large;
            # either way the thread must not outlive a raising test.
            # The reader MUST be the replica's own CUDA sampler: it reads the
            # card the child actually inherits, and it is truthful on the vGPU
            # profiles where NVML's memoryUsed latches (#160).
            _cuda = getattr(self, "_bioengine_gpu_sampler", None)
            gpu_sampler = _PeakGpuMemorySampler(
                reader=(_cuda.sample if _cuda is not None else None),
                device_name=self._get_accelerator_name(),
            ).start()
            try:
                # Run the sync ``_test`` in a thread so it doesn't block
                # this replica's asyncio loop. ``_test`` blocks on
                # ``subprocess.run`` / ``check_call`` (bioimageio subprocess
                # for the standard path, mamba env-create + ``bioimageio
                # test`` inside the env for the custom path). A multi-minute
                # mamba env build would otherwise starve Ray Serve's health
                # probes on this replica. ``asyncio.to_thread`` keeps
                # ``ping()`` responsive for the duration of the subprocess
                # wait (ping isn't guarded by the lock).
                test_report = await asyncio.to_thread(
                    self._test, rdf_path, custom_environment
                )

                # Extend the report with a default-environment inference
                # smoke test: run the model on its own example input in THIS
                # replica's active venv (not the model's declared conda env)
                # to confirm it actually runs where infer() will serve it.
                # Fully guarded — any failure is recorded as a report field,
                # never propagated, so it cannot fail the test itself.
                #
                # IT RUNS FOR EVERY MODEL, including one that declares its own
                # conda environment. It used to be SKIPPED for those, on the
                # reasoning that "a model that declares its own environment
                # does so because the runner venv lacks its dependencies, so
                # this check would fail on an import every time and report
                # nothing about the model". That reasoning is refuted
                # by measurement: of the 12 published zoo models
                # that declare an environment and carried the skip, 10 run in
                # the default environment anyway — four measured directly
                # (famous-fish, happy-elephant, merry-gorilla,
                # thoughtful-chipmunk, all completed) and six covered by
                # standard-environment test reports from 2026-09-01 that
                # passed. Only stupendous-sheep (empanada) and naked-rabbit
                # (sam3) actually fail. So the declaration predicts nothing
                # about the default environment, and skipping the one check
                # that would have told them apart is what let the runner
                # offer a model it cannot serve and then crash 14-38 s into
                # the call.
                #
                # The field answers "can model-runner serve this model", which
                # is a question about the pair (model, this runtime) and is
                # DISTINCT from "is this model sound", the question a check in
                # the model's declared environment answers. They are
                # two fields, not one; this one is always the DEFAULT
                # environment, whatever ``custom_environment`` was.
                if venv_build_failed:
                    inference_check = _venv_build_failed_check(python_env)
                else:
                    try:
                        inference_check = await asyncio.to_thread(
                            self._run_inference_smoke_test,
                            rdf_path,
                            python_env,
                        )
                    except Exception as e:  # pragma: no cover - defensive backstop
                        inference_check = {
                            "status": "failed",
                            "error": f"inference smoke-test harness error: {e}",
                        }
            except Exception:
                # Raises in place of the model's error if the GPU is the cause.
                await asyncio.to_thread(self._raise_if_gpu_unusable)
                raise
            finally:
                gpu_sampler.stop()

            # A failed report is a verdict on the model that may be published. On
            # a broken GPU there is no verdict: raise, and the entry publishes
            # nothing. Probed whatever the failure says, because each framework
            # words a dead GPU differently and the probe costs a healthy one
            # under a second.
            if (
                inference_check.get("status") == "failed"
                or not isinstance(test_report, dict)
                or test_report.get("status") != "passed"
            ):
                await asyncio.to_thread(self._raise_if_gpu_unusable)

            if isinstance(test_report, dict):
                test_report["inference_check"] = inference_check
                # Read off the RDF, never off ``custom_environment``: the flag
                # is what the caller asked for, this field is a claim about the
                # model, and a refusal message downstream quotes it.
                test_report["declares_own_environment"] = (
                    model_declares_own_environment(rdf_path)
                )
                test_report["replica_accelerator"] = self._get_accelerator_name()
                # Absent when it could not be measured — never 0, which would
                # read as "needs no GPU memory", and never "cpu", which would
                # claim a measurement that did not happen.
                gpu_memory = gpu_sampler.result(
                    framework=_declared_weight_formats(rdf_path)
                )
                if gpu_memory is not None:
                    test_report["gpu_memory"] = gpu_memory
                    logger.info(
                        f"📊 [test] Peak GPU memory ({gpu_memory['mode']}): "
                        f"{gpu_memory['peak_mb']} MB on "
                        f"{gpu_memory['device_name'] or 'no device'}"
                    )

            cpu_after, gpu_after = self._get_memory_usage()
            logger.info(
                f"📊 [test] Memory after: CPU: {cpu_after / (1024 * 1024):.2f} MB, "
                f"GPU: {gpu_after / (1024 * 1024):.2f} MB"
            )
            return test_report

    def _run_inference_smoke_test(
        self,
        rdf_path: str,
        python_env: Optional[str] = None,
    ) -> dict:
        """Run the model on its own declared test input under the interpreter
        ``infer()`` serves it with (``_interpreter(python_env)``: the replica's
        active venv, or the named alternate venv) and report whether it
        produced output.

        A *runs-at-all* check in the default env — distinct from the
        reproducibility test, which may run in the model's declared conda
        env and also checks output correctness. Runs in an isolated child
        process (CUDA-context cleanup) with a hard timeout so a hung model
        cannot pin the GPU lock. Returns ``{"status": "passed", "error":
        None}`` or ``{"status": "failed", "error": str}``; never raises.
        """
        import subprocess
        import sys

        script = (
            "import sys\n"
            f"sys.path.insert(0, {str(Path(__file__).parent)!r})\n"
            "from bioimageio.core import load_model_description, create_prediction_pipeline\n"
            "from bioimageio.core.digest_spec import get_test_inputs\n"
            "descr = load_model_description(sys.argv[1])\n"
            "pipeline = create_prediction_pipeline(descr)\n"
            "pipeline.load()\n"
            "sample = get_test_inputs(descr)\n"
            # Padding by the output halo grows the input, which a model declaring a
            # fixed input size cannot accept. The two flags are a matched pair:
            # cropping fires unconditionally and would remove a halo never added.
            "pipeline.predict_sample_without_blocking(\n"
            "    sample, skip_input_padding=True, skip_output_cropping=True\n"
            ")\n"
            "print('SMOKE_OK')\n"
        )
        try:
            interpreter = self._interpreter(python_env)
            with _ModelProgram(rdf_path, self._gpu_look()) as program:
                result = program.run(
                    [interpreter, "-c", _NO_NETWORK + script, rdf_path],
                    self._inference_child_env(python_env),
                    [Path(interpreter).parent.parent],
                    timeout=600,
                )
        except subprocess.TimeoutExpired:
            return {"status": "failed", "error": "inference smoke test timed out"}
        except Exception as e:  # pragma: no cover - defensive
            return {
                "status": "failed",
                "error": f"could not launch inference smoke test: {e}",
            }

        if result.stdout:
            for line in result.stdout.rstrip().splitlines()[-20:]:
                logger.info(f"[smoke:stdout] {line}")
        if result.stderr:
            for line in result.stderr.rstrip().splitlines()[-20:]:
                logger.info(f"[smoke:stderr] {line}")
        if result.returncode == 0 and "SMOKE_OK" in (result.stdout or ""):
            return {"status": "passed", "error": None}
        stderr_tail = (result.stderr or "")[-800:]
        return {
            "status": "failed",
            "error": f"inference failed (returncode={result.returncode}): {stderr_tail}",
        }

    # === Prediction ===

    def _spawn_warm(
        self,
        key: tuple,
        rdf_path: str,
        load_params: Dict[str, object],
        python_env: Optional[str] = None,
    ) -> None:
        """Spawn a resident inference child that loads the model once and
        then serves predict requests until stdin closes.

        A child process is the only framework-agnostic way to guarantee
        the model's VRAM is fully reclaimed on eviction: the OS tears
        down the entire CUDA context on exit, releasing torch's caching
        allocator, TensorFlow's greedy whole-GPU grab, and onnxruntime's
        CUDA arena no matter what state the model left behind. Reusing
        the child across consecutive predicts of the *same* model keeps
        the loaded weights resident (no per-call ``pipeline.load()``);
        eviction on a model switch reclaims that VRAM before the next
        model loads.

        Blocks until the child signals the model finished loading, so the
        first predict never races the load and the cold-start cost is
        paid here (under ``_gpu_lock``). Stores the live child on
        ``self._warm``.
        """
        import collections
        import subprocess
        import tempfile

        interpreter = self._interpreter(python_env)
        env = self._inference_child_env(python_env)
        program = _ModelProgram(rdf_path, self._gpu_look())
        env = program.environment(env)
        r_fd, w_fd = os.pipe()
        tail = collections.deque(maxlen=40)
        lp_path = str(program.given / "load_params.json")
        with open(lp_path, "w") as f:
            json.dump(load_params, f)

        logger.info(f"🐍 [predict] Spawning resident inference child for {rdf_path}")
        command = [
            interpreter,
            "-c",
            _NO_NETWORK + _WARM_CHILD_SCRIPT,
            rdf_path,
            lp_path,
            str(w_fd),
        ]
        proc = subprocess.Popen(
            program.command(command, env, [Path(interpreter).parent.parent], [w_fd]),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            pass_fds=(w_fd,),
            env=env,
            cwd=program.own,
            start_new_session=True,
            text=True,
            errors="replace",
        )
        os.close(w_fd)
        resp = os.fdopen(r_fd, "r")

        def _drain() -> None:
            for line in iter(lambda: proc.stdout.readline(65536), ""):
                line = line.rstrip()
                tail.append(line)
                logger.info(f"[predict:child] {line}")

        reader = threading.Thread(target=_drain, daemon=True)
        reader.start()

        self._warm = {
            "proc": proc,
            "key": key,
            "lock": threading.Lock(),
            "stdin": proc.stdin,
            "resp": resp,
            "reader": reader,
            "tail": tail,
            "program": program,
            "watch": _Watch(proc, gpu=self._gpu_look()),
        }

        ready = resp.readline(_MOST_TEXT)
        if not ready or json.loads(ready).get("status") != "ready":
            # After the eviction, which waits for the reader: the child's last
            # lines, often the error itself, may not have been read before.
            note = self._warm["watch"].note()
            self._evict_warm()
            tail_str = "\n".join(tail)[-800:] + note
            self._raise_if_gpu_unusable(tail_str)
            if "out of memory" in tail_str.lower():
                raise RuntimeError(f"CUDA out of memory during inference: {tail_str}")
            raise RuntimeError(
                f"Inference child failed to load model (stderr tail: {tail_str!r})"
            )
        self._warm["watch"].rest()

    def _send_predict(
        self,
        input_dir: str,
        output_dir: str,
        sample_id: str,
    ) -> None:
        """Send one predict request to the resident child and wait for its
        result. On child crash or error the child is evicted (a poisoned
        CUDA context is never reused) and the same ``RuntimeError`` the
        one-shot path used to raise is surfaced for the entry to handle.
        """
        warm = self._warm
        program = warm["program"]
        given = program.give(input_dir)
        made = program.own / "out" / given.name
        req = {
            "input_dir": str(given),
            "output_dir": str(made),
            "sample_id": sample_id,
        }
        warm["watch"].begin()
        try:
            warm["stdin"].write(json.dumps(req) + "\n")
            warm["stdin"].flush()
        except (BrokenPipeError, OSError):
            line = ""
        else:
            line = warm["resp"].readline(_MOST_TEXT)
        warm["watch"].rest()

        if not line:
            self._evict_warm()  # first: it waits for the child's last lines
            tail_str = "\n".join(warm["tail"])[-800:] + warm["watch"].note()
            self._raise_if_gpu_unusable(tail_str)
            if "out of memory" in tail_str.lower():
                raise RuntimeError(f"CUDA out of memory during inference: {tail_str}")
            raise RuntimeError(
                f"Inference child exited during prediction (stderr tail: {tail_str!r})"
            )

        resp = json.loads(line)
        if resp.get("status") != "ok":
            message = resp.get("message", "")
            self._evict_warm()
            self._raise_if_gpu_unusable(message)
            if "out of memory" in message.lower():
                raise RuntimeError(f"CUDA out of memory during inference: {message}")
            hint = _axis_mismatch_hint(message)
            if hint:
                raise RuntimeError(f"Inference failed: {hint}")
            raise RuntimeError(f"Inference failed: {message}")
        try:
            program.take(made, output_dir)
        finally:
            shutil.rmtree(given, ignore_errors=True)
            shutil.rmtree(made, ignore_errors=True)

    async def _to_its_end(self, work: Callable[..., None], *args: object) -> None:
        """``work`` with the program of a model, in a thread. When the call is
        cancelled in the middle of a load or a run, its program is ended, and the GPU
        is only given on when the thread is through and the program has gone. The
        thread would otherwise read the answer to the next call, or start a program
        that nobody knows of. A program that has answered stays for the next call."""
        thread = asyncio.ensure_future(asyncio.to_thread(work, *args))
        try:
            await asyncio.shield(thread)
        except asyncio.CancelledError:
            killed = False
            while not thread.done():
                warm = self._warm
                if warm is not None and not warm["watch"].resting():
                    killed = True
                    with contextlib.suppress(ProcessLookupError, PermissionError):
                        os.killpg(warm["proc"].pid, signal.SIGKILL)
                await self._whatever_comes(thread, 0.05)
            if not thread.cancelled() and thread.exception():
                logger.info("🛑 [predict] The call was cancelled, its program ended")
            tidy = asyncio.ensure_future(asyncio.to_thread(self._after_cancel, killed))
            while not tidy.done():
                await self._whatever_comes(tidy)
            raise

    @staticmethod
    async def _whatever_comes(task: asyncio.Future, seconds: float = 1.0) -> None:
        """Wait for ``task``, also when the call is cancelled once more."""
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.wait({task}, timeout=seconds)

    def _after_cancel(self, killed: bool) -> None:
        if killed:  # with much memory it takes a while to go
            self._evict_warm()
        if self._warm is None:
            self._gpu_lock.loaded = None
            self._write_board(None, time.time())

    def __del__(self) -> None:
        """Ray Serve calls this when it replaces the replica, after the last call.
        Without it the kernel would end the child together with the replica."""
        self._evict_warm()

    def _evict_warm(self) -> None:
        """End the resident inference child and reap it — reclaiming its VRAM.
        Without work it is asked to end by itself; in the middle of a load or a
        run it is killed. Safe to call when no child is resident.

        Nobody returns from here before the child has gone. When the call that
        wanted another model is cancelled, its thread goes on, and the next call
        or ``__del__`` waits for it.
        """
        warm = self._warm
        if warm is None:
            return
        warm["ending"] = True  # not to be used again, see ``predict_from_disk``
        with warm["lock"]:
            if self._warm is not warm:
                return
            try:
                self._end_warm(warm)
            finally:
                self._warm = None

    @staticmethod
    def _end_warm(warm: dict) -> None:
        proc = warm["proc"]
        end = end_program_at_rest if warm["watch"].resting() else end_group
        try:
            end(proc)
        except Exception:
            pass
        for stream in ("stdin", "resp"):
            try:
                warm[stream].close()
            except Exception:
                pass
        reader = warm.get("reader")
        if reader is not None:
            reader.join(timeout=5)
        program = warm.get("program")
        if program is not None:
            program.close()

    def _interpreter(self, python_env: Optional[str]) -> str:
        """Python that runs the inference child.

        ``None`` means the replica's own venv. A named env is a separate venv
        built on first use from ``requirements-<name>.txt``: Cellpose 3 and 4
        are one distribution name at two versions and cannot share a
        site-packages, so the only way to serve both from one GPU deployment
        is to run one of them under a different interpreter. Swapping the
        interpreter keeps ``pass_fds`` and the whole warm-child protocol
        intact, which wrapping the spawn in ``mamba run`` would not.
        """
        import sys

        if not python_env:
            return sys.executable
        return self._ensure_alt_venv(python_env)

    def _ensure_alt_venv(self, name: str) -> str:
        """Path to ``name``'s venv python on the shared HOME, building it once.

        Built in place rather than staged-then-renamed: a venv bakes its own
        absolute path into ``pyvenv.cfg`` and its console scripts, so moving
        it breaks it. A ``.ready`` marker written only after the install
        succeeds is what makes a half-built directory detectable, and an
        ``flock`` keeps two replicas — which share this HOME — from building
        into the same directory at once.

        An environment that a model names itself is not built here: the entry has
        built it before the call.
        """
        import fcntl
        import shutil
        import subprocess
        import sys

        if name.startswith(OWN_ENVIRONMENT):
            python = own_environment_python(name[len(OWN_ENVIRONMENT) :])
            if python.exists():
                return str(python)
            raise RuntimeError(
                "The environment of this model is not there any more. Please send the "
                "image again, then it is built anew."
            )

        req = Path(__file__).parent / f"requirements-{name}.txt"
        if not req.exists():
            raise RuntimeError(f"no requirements file for python_env {name!r}")

        root = Path(os.environ.get("HOME", "/tmp")) / ".model-runner-envs"
        root.mkdir(parents=True, exist_ok=True)
        target = root / _alt_venv_dirname(name, req.read_bytes())
        python = target / "bin" / "python"
        if (target / ".ready").exists():
            (target / ".replaced").unlink(missing_ok=True)
            threading.Thread(
                target=_remove_superseded_venvs, args=(target, name), daemon=True
            ).start()
            return str(python)

        with open(root / f".{name}.lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if (target / ".ready").exists():
                return str(python)
            if target.exists():
                logger.warning(f"🧹 [{name}] Removing a half-built venv at {target}")
                shutil.rmtree(target, ignore_errors=True)
            logger.info(f"🐍 [{name}] Building inference venv at {target} (first use)")
            # Timeouts, because an install that never returns would otherwise
            # leave every later request waiting on this lock forever. A torch
            # wheel is gigabytes, so the install budget is generous.
            try:
                # No --system-site-packages: inheriting the replica's venv is
                # what would put the wrong Cellpose on the path.
                subprocess.run(
                    [sys.executable, "-m", "venv", str(target)],
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=300,
                )
                with local_build_env(dict(os.environ)) as env:
                    subprocess.run(
                        # Not ``bin/pip``: under a path too long for a ``#!`` line that
                        # script is a shell launcher which does not quote the path,
                        # and a personal workspace's name puts a ``|`` in it.
                        [str(python), "-m", "pip", "install", "-r", str(req)],
                        check=True,
                        capture_output=True,
                        text=True,
                        timeout=2700,
                        env=env,
                    )
            except subprocess.TimeoutExpired as e:
                shutil.rmtree(target, ignore_errors=True)
                raise RuntimeError(
                    f"building the {name} inference venv timed out after "
                    f"{e.timeout:.0f}s; no model needing it can run until a "
                    f"later request rebuilds it"
                ) from e
            except subprocess.CalledProcessError as e:
                shutil.rmtree(target, ignore_errors=True)
                raise RuntimeError(
                    f"building the {name} inference venv failed: "
                    f"{(e.stderr or '')[-800:]}"
                ) from e
            (target / ".ready").write_text("")
            logger.info(f"✅ [{name}] Inference venv ready at {target}")
        return str(python)

    def _ensure_nodeps_overlay(self) -> Optional[str]:
        """Directory of ``requirements-runtime-nodeps.txt``, installed once with
        ``--no-deps``, or ``None`` when there is nothing to install or it could
        not be built.

        These are packages whose DECLARED dependencies cannot be resolved
        against the runtime's pins (empanada-dl declares ``numpy==1.22``) but
        whose imported code needs nothing the runtime lacks. They go into a
        separate ``--target`` directory on the shared HOME, keyed on the
        requirement lines like the alternate venvs, rather than into the
        replica's venv: the venv is Ray's shared runtime_env and is not this
        deployment's to modify.

        FAILS OPEN. A failed build logs and returns ``None``; every model that
        does not import these packages runs exactly as before, and one that
        does fails the way it did before this existed.
        """
        import fcntl
        import shutil
        import subprocess
        import sys

        req = Path(__file__).parent / "requirements-runtime-nodeps.txt"
        if not req.exists():
            return None
        cached = getattr(self, "_nodeps_overlay", None)
        if cached is not None:
            return cached or None
        root = Path(os.environ.get("HOME", "/tmp")) / ".model-runner-envs"
        target = root / _alt_venv_dirname("nodeps", req.read_bytes())
        try:
            root.mkdir(parents=True, exist_ok=True)
            if not (target / ".ready").exists():
                with open(root / ".nodeps.lock", "w") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    if not (target / ".ready").exists():
                        if target.exists():
                            shutil.rmtree(target, ignore_errors=True)
                        logger.info(
                            f"📦 [nodeps] Installing --no-deps overlay at {target}"
                        )
                        with local_build_env(dict(os.environ)) as env:
                            subprocess.run(
                                [
                                    sys.executable,
                                    "-m",
                                    "pip",
                                    "install",
                                    "--no-deps",
                                    "--target",
                                    str(target),
                                    "-r",
                                    str(req),
                                ],
                                check=True,
                                capture_output=True,
                                text=True,
                                timeout=600,
                                env=env,
                            )
                        (target / ".ready").write_text("")
                        logger.info(f"✅ [nodeps] Overlay ready at {target}")
        except Exception as e:
            err = getattr(e, "stderr", None) or str(e)
            logger.warning(
                f"⚠️ [nodeps] Could not build the --no-deps overlay ({type(e).__name__}: "
                f"{str(err)[-500:]}); models that need it will fail as before."
            )
            shutil.rmtree(target, ignore_errors=True)
            self._nodeps_overlay = ""
            return None
        self._nodeps_overlay = str(target)
        return self._nodeps_overlay

    def _inference_child_env(self, python_env: Optional[str]) -> Dict[str, str]:
        """Environment of an inference child: the scrubbed env, plus the
        ``--no-deps`` overlay on ``PYTHONPATH`` when the child runs in the
        DEFAULT environment. An alternate venv (``python_env``) gets nothing
        added: its interpreter is a different stack, and the overlay was
        measured against this one.

        APPENDED to ``PYTHONPATH``, not prepended, so the overlay can only
        supply a module the environment lacks and never shadow one it has.
        """
        env = self._safe_subprocess_env()
        if (python_env or "").startswith(OWN_ENVIRONMENT):
            # Nothing of this replica's Python: another version, other packages. The
            # rest is what ``conda activate`` would set for a program in it.
            for name in ("PYTHONPATH", "PYTHONHOME", "LD_LIBRARY_PATH"):
                env.pop(name, None)
            root = own_environment_python(python_env[len(OWN_ENVIRONMENT) :]).parents[1]
            env["PYTHONNOUSERSITE"] = "1"
            env["CONDA_PREFIX"] = str(root)
            env["PATH"] = f"{root / 'bin'}{os.pathsep}{env.get('PATH', '')}"
            return env
        if python_env:
            return env
        overlay = self._ensure_nodeps_overlay()
        if overlay:
            existing = env.get("PYTHONPATH")
            env["PYTHONPATH"] = (
                f"{existing}{os.pathsep}{overlay}" if existing else overlay
            )
        return env

    async def predict_from_disk(
        self,
        request_id: str,
        rdf_path: str,
        weights_format: Optional[str] = None,
        default_blocksize_parameter: Optional[int] = None,
        sample_id: str = "sample",
        remote_modified: Optional[str] = None,
        force_reload: bool = False,
        overrides: Optional[Dict[str, Dict[str, Optional[dict]]]] = None,
        python_env: Optional[str] = None,
        only_on: Optional[str] = None,
    ) -> Optional[str]:
        """Read inputs from disk, run inference in a subprocess, write
        outputs to disk.

        ``only_on`` names the replica the call is meant for. Any other one does nothing
        and answers ``ELSEWHERE``.

        Called by ``EntryDeployment._execute_infer`` after it has staged
        ``<inference_dir>/<request_id>/input/<key>.npy`` on the shared
        PVC. This method:

        0. Writes ``state.json`` with ``runtime_received_at`` immediately,
           before the venv build and before the lock, so the entry can
           distinguish "still at the router" (no file) from "a replica has
           it" (file present). The entry bounds only the former.
        1. Acquires ``self._gpu_lock`` so only one request runs on the
           GPU at a time — the extra RPCs sitting on the lock are what
           the Ray Serve autoscaler measures.
        2. Adds ``runtime_started_at`` to ``state.json`` so the
           entry can distinguish "still queued at runtime" from
           "actively running" when computing ``queue_position``.
        3. Runs the model in a resident child process (``_spawn_warm`` /
           ``_send_predict``) which reads the inputs, predicts, and
           writes ``output/<key>.npy``. The child is reused for
           consecutive predicts of the same model (identity ``key``
           below) and evicted — reclaiming all of the model's VRAM
           regardless of framework — on a model switch.
        4. Deletes the input dir and records ``runtime_completed_at``.

        The entry's poll (``get_infer_status``) reads the outputs off
        disk and deletes the request dir after the caller collects them.
        """
        if only_on and only_on != self._part:
            return ELSEWHERE
        request_dir = self._inference_dir() / request_id
        input_dir = request_dir / "input"
        output_dir = request_dir / "output"
        state_file = request_dir / "state.json"

        # Check the input FIRST — before the marker, the venv build and the GPU
        # lock. A request the entry has already given up on has had its record
        # re-persisted, which re-creates the request dir, so the directory
        # existing proves nothing; the INPUT is what distinguishes a live request
        # from an abandoned one. Checking here means a late-assigned call costs a
        # stat and nothing else: no marker to confuse the entry's snapshot, no
        # multi-gigabyte venv build, no GPU lock taken for work that cannot run.
        if not await asyncio.to_thread(input_dir.is_dir):
            raise FileNotFoundError(
                f"Input directory missing for request {request_id!r}: {input_dir}"
            )

        # Stamp "a replica has this request" BEFORE anything slow — before the
        # venv build and before the GPU lock. This is what lets the entry bound
        # the one wait that is safe to bound: with no ``runtime_received_at``,
        # the request is still at the ROUTER and no replica has begun any work
        # on it, so abandoning it can destroy nothing. Once this exists the
        # request is a replica's, and the entry must not time it out — it may be
        # legitimately building a multi-gigabyte alternate venv below, or
        # waiting on ``_gpu_lock`` behind another prediction.
        #
        # The same dict is carried through the two later writes so neither drops
        # this key.
        state: Dict[str, object] = {"runtime_received_at": time.time()}
        if self._part:
            state["part"] = self._part
        await asyncio.to_thread(self._write_state_file, state_file, state)

        # Build the alternate venv BEFORE taking the lock. It touches no GPU,
        # and a multi-gigabyte pip install held under ``_gpu_lock`` would
        # stall every other request on this replica for its whole duration.
        if python_env:
            await asyncio.to_thread(self._ensure_alt_venv, python_env)

        same_model = identity(
            {
                "rdf_path": rdf_path,
                "remote_modified": remote_modified,
                "weights_format": weights_format,
                "default_blocksize_parameter": default_blocksize_parameter,
                "overrides": overrides,
                "python_env": python_env,
            }
        )
        async with self._gpu_lock.turn(same_model):
            self._raise_if_condemned()
            cpu_before, gpu_before = self._get_memory_usage()
            logger.info(
                f"📊 [predict] Memory before: CPU: {cpu_before / (1024 * 1024):.2f} MB, "
                f"GPU: {gpu_before / (1024 * 1024):.2f} MB"
            )

            # Signal to the entry that this request has left the
            # (Ray Serve replica-side) queue and is now on the GPU.
            # Written before any expensive work so the ``running``
            # timestamp reflects the true start. Updates the dict stamped
            # above rather than replacing it, so ``runtime_received_at``
            # survives — the entry reads both to tell "still at the router"
            # from "a replica has it but the GPU is busy".
            state["runtime_started_at"] = time.time()
            await asyncio.to_thread(self._write_state_file, state_file, state)

            if not await asyncio.to_thread(input_dir.is_dir):
                raise FileNotFoundError(
                    f"Input directory missing for request {request_id!r}: "
                    f"{input_dir}"
                )
            if not await asyncio.to_thread(Path(rdf_path).exists):
                raise FileNotFoundError(f"RDF not found: {rdf_path}")

            logger.info(
                f"🚀 Starting prediction for model at {rdf_path} with "
                f"weights_format={weights_format}"
            )
            # Identity of the resident child. ``remote_modified`` is the
            # cache's own staleness token (entry passes
            # ``package.latest_remote_modified``): a genuine model update
            # changes it → key mismatch → evict + reload, so the warm
            # pipeline can never outlive a cache refresh.
            # ``overrides`` patch the model description the pipeline is built
            # from, so they belong in the identity: a changed override set must
            # reload rather than silently reuse a differently-configured child.
            key = (
                rdf_path,
                remote_modified,
                weights_format,
                default_blocksize_parameter,
                json.dumps(overrides or {}, sort_keys=True),
                python_env,
            )
            # ``force_reload`` (entry passes it for cache="skip") bypasses reuse
            # so a byte-identical re-download — which leaves ``remote_modified``
            # unchanged, hence the key unchanged — still reloads the model.
            warm = self._warm
            reuse = (
                warm is not None
                and not warm.get("ending")
                and warm["proc"].poll() is None
                and warm["key"] == key
                and not force_reload
            )
            if reuse:
                logger.info(f"♻️ [predict] Reusing warm inference child for {rdf_path}")
            else:
                if warm is not None:
                    reason = (
                        "forced reload (cache=skip)"
                        if force_reload
                        else (
                            "model switch"
                            if warm["key"] != key
                            else "warm child exited"
                        )
                    )
                    logger.info(
                        f"🔄 [predict] Evicting warm child ({reason}) before "
                        f"loading {rdf_path}"
                    )
                self._gpu_lock.loaded = None
                await asyncio.to_thread(self._evict_warm)
                # Before the load, which can take minutes: the environment is in use
                # from now on, also when the caller cancels.
                await asyncio.to_thread(
                    self._write_board, None, time.time(), python_env
                )
                load_params: Dict[str, object] = {
                    "weights_format": weights_format,
                    "default_blocksize_parameter": default_blocksize_parameter,
                    "single_input_key": SINGLE_INPUT_KEY,
                    "overrides": overrides or {},
                    "app_dir": str(Path(__file__).parent),
                }
                await self._to_its_end(
                    self._spawn_warm, key, rdf_path, load_params, python_env
                )
                self._gpu_lock.loaded = same_model
            try:
                await self._to_its_end(
                    self._send_predict,
                    str(input_dir),
                    str(output_dir),
                    sample_id,
                )
            except Exception:
                if self._warm is None:  # the child is gone, and the model with it
                    self._gpu_lock.loaded = None
                    await asyncio.to_thread(self._write_board, None, time.time())
                raise

            # Free the input images now the child has consumed them.
            await asyncio.to_thread(shutil.rmtree, str(input_dir), ignore_errors=True)

            cpu_after, gpu_after = self._get_memory_usage()
            logger.info(
                f"📊 [predict] Memory after: CPU: {cpu_after / (1024 * 1024):.2f} MB, "
                f"GPU: {gpu_after / (1024 * 1024):.2f} MB"
            )

            await asyncio.to_thread(
                self._write_board, model_name(rdf_path), time.time(), python_env
            )
            state["runtime_completed_at"] = time.time()
            await asyncio.to_thread(self._write_state_file, state_file, state)
