"""Cellpose (cpsam / cpdino) BioImage.IO export subprocess.

Launched by ``CellposeRuntime.export_bioimageio`` as
``python export_worker_cellpose.py <session_id> <export_dir>`` with
``CUDA_VISIBLE_DEVICES=""`` so it runs on CPU (no GPU contention with
serving/training). Reads ``<export_dir>/request.json`` and the session's
fine-tuned cellpose checkpoint (``<session>/models/model``), then hand-rolls a
BioImage.IO ``pytorch_state_dict`` package around ``cellpose_model.py``'s
``CellposeSAMWrapper`` (bundled as ``model.py``); the wrapper builds the CPSAM or
CPDINO backbone from the session's ``model_type``.

Two deliberate departures from ``apps/cellpose-finetuning``'s exporter:
  * ``output_sample.npy`` is a **real forward pass** of the wrapper (CPU,
    float32), not the ground-truth annotation — so the package self-validates.
  * we run ``bioimageio.core.test_model`` on the built package, in a process that
    cannot import this app, and **fail the export** unless it passes. The RDF kwargs therefore bake ``gpu=False,
    use_bfloat16=False`` for a deterministic CPU reproduction (integer masks →
    exact match). GPU serving of the checkpoint bypasses this RDF entirely
    (``CellposeRuntime`` loads the weights via ``CellposeModel`` directly).

This exporter **publishes nothing** — the entry streams the package into a draft
artifact the caller owns.
"""

import itertools
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Dict, List

import numpy as np
import yaml

import training

HERE = Path(__file__).parent


def _load_array(path: str) -> np.ndarray:
    import imageio.v3 as iio

    ext = Path(str(path).split("?")[0]).suffix.lower()
    arr = np.load(path) if ext == ".npy" else iio.imread(path)
    return np.asarray(arr)


def _to_chw3(image: np.ndarray) -> np.ndarray:
    """Coerce an image to (3, H, W) float32. Missing channels are empty, as in the
    training: a grayscale image is (g, 0, 0)."""
    img = np.asarray(image)
    if img.ndim == 2:
        img = img[None]
    if img.ndim == 3:
        if not img.shape[0] < min(img.shape[1:]):
            img = np.transpose(img, (2, 0, 1))  # HWC -> CHW
        img = img[:3]
        empty = np.zeros((3 - img.shape[0], *img.shape[1:]), img.dtype)
        img = np.concatenate([img, empty], axis=0)
    else:
        raise ValueError(f"Unsupported image ndim {img.ndim} (shape {img.shape}).")
    return img.astype(np.float32)


def _all_grayscale(train_images) -> bool:
    """Were ALL images of the training grayscale? It stops at the first that is not. An
    unreadable one makes it False: then nothing is assumed."""
    images = list(train_images or [])
    try:
        return bool(images) and all(
            np.squeeze(_load_array(i)).ndim == 2 for i in images
        )
    except Exception as e:
        print(f"the channels of a training image could not be read: {e}", flush=True)
        return False


def _wrapper_kwargs(params, model_type, diam_mean) -> dict:
    """What the package's model is built with: here for its sample, and in its rdf.yaml by
    whoever loads it. ONE dict for both, so that they cannot differ."""
    return {
        "model_type": model_type,
        "diam_mean": float(diam_mean),
        "cp_batch_size": 8,
        "channels": [0, 0],
        "flow_threshold": 0.4,
        "cellprob_threshold": 0.0,
        "stitch_threshold": 0.0,
        "estimate_diam": False,
        "normalize": True,
        "do_3D": False,
        # CPU + float32 so bioimageio.core reproduces the packaged
        # output_sample deterministically; GPU serving bypasses the RDF.
        "gpu": False,
        "use_bfloat16": False,
        "trained_on_grayscale": _all_grayscale(params.get("train_images")),
    }


def _center_crop(chw: np.ndarray, size: int = 256) -> np.ndarray:
    """Center-crop to <=size on H and W to bound CPU test cost while keeping cell
    scale (so the reproduced masks are representative)."""
    _, h, w = chw.shape
    ch, cw = min(size, h), min(size, w)
    top, left = (h - ch) // 2, (w - cw) // 2
    return chw[:, top : top + ch, left : left + cw]


# How many forward passes the sample search may spend on crops, and below on whole
# images, before giving up. Each is a CPU cellpose pass (seconds to tens of seconds), so
# this bounds the extra build time a hard session can cost.
SAMPLE_MAX_CROPS = 6
# Tries kept for whole images. Without them, the crops of four large images used up
# every try, and the whole image, which a network can need, was never looked at.
SAMPLE_MAX_WHOLE = 2
SAMPLE_MAX_TRIES = SAMPLE_MAX_CROPS + SAMPLE_MAX_WHOLE
# How many training images the search reads labels from. Labels are read only to
# place crops; the search stops at the first crop whose mask is non-empty.
SAMPLE_MAX_IMAGES = 20
# The longest side of a crop, or of a whole image, that a CPU pass may be given.
SAMPLE_MAX_SIDE = 1024


def _object_windows(label_hw: np.ndarray, size: int = 256, per_image: int = 2):
    """Crop windows ``(top, left, h, w)`` centred on annotated objects.

    Only objects whose bounding box fits inside a ``size`` crop are used, so the
    crop holds at least one whole cell and a correct model has something to
    find in it. Windows are clamped to the image and ordered by the object's
    distance from the image centre, which keeps the choice deterministic.
    """
    lab = np.asarray(label_hw)
    if lab.ndim != 2:
        lab = np.squeeze(lab)
    if lab.ndim != 2:
        return []
    h, w = lab.shape
    ch, cw = min(size, h), min(size, w)
    ids = [int(i) for i in np.unique(lab) if i != 0]
    found = []
    for i in ids:
        ys, xs = np.nonzero(lab == i)
        if ys.size == 0:
            continue
        if ys.max() - ys.min() + 1 > ch or xs.max() - xs.min() + 1 > cw:
            continue
        cy, cx = (ys.min() + ys.max()) / 2.0, (xs.min() + xs.max()) / 2.0
        top = int(min(max(round(cy - ch / 2.0), 0), h - ch))
        left = int(min(max(round(cx - cw / 2.0), 0), w - cw))
        found.append(((cy - h / 2.0) ** 2 + (cx - w / 2.0) ** 2, top, left))
    found.sort()
    windows = []
    for _, top, left in found:
        win = (top, left, ch, cw)
        if win not in windows:
            windows.append(win)
        if len(windows) >= per_image:
            break
    return windows


def _large_object_windows(label_hw, size: int = 256, largest: int = SAMPLE_MAX_SIDE):
    """Crop windows for an image whose objects are all larger than ``size``.

    For the object nearest to the image centre: first a ``size`` crop on its
    edge, on the side with the most room, so that it shows object AND
    background; then the whole object with a margin, if that is at most
    ``largest`` on each side (larger ones would take minutes on the CPU).
    """
    lab = np.squeeze(np.asarray(label_hw))
    if lab.ndim != 2:
        return []
    h, w = lab.shape
    boxes = []
    for i in (int(i) for i in np.unique(lab) if i != 0):
        ys, xs = np.nonzero(lab == i)
        y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
        off = ((y0 + y1 - h) / 2.0) ** 2 + ((x0 + x1 - w) / 2.0) ** 2
        boxes.append((off, i, y0, y1, x0, x1))
    if not boxes:
        return []
    _, i, y0, y1, x0, x1 = min(boxes)
    # (room outside the object, a pixel on that side of it)
    ys, xs = np.nonzero(lab == i)
    sides = (
        (y0, y0, np.median(xs[ys == y0])),
        (h - 1 - y1, y1, np.median(xs[ys == y1])),
        (x0, np.median(ys[xs == x0]), x0),
        (w - 1 - x1, np.median(ys[xs == x1]), x1),
    )
    _, cy, cx = max(sides, key=lambda side: side[0])
    ch, cw = min(size, h), min(size, w)
    edge = (
        int(min(max(round(float(cy) - ch / 2.0), 0), h - ch)),
        int(min(max(round(float(cx) - cw / 2.0), 0), w - cw)),
        ch,
        cw,
    )
    my, mx = (y1 - y0 + 1) // 8, (x1 - x0 + 1) // 8
    top, left = int(max(y0 - my, 0)), int(max(x0 - mx, 0))
    bottom, right = int(min(y1 + 1 + my, h)), int(min(x1 + 1 + mx, w))
    whole = (top, left, bottom - top, right - left)
    return [edge] + ([whole] if max(whole[2:]) <= largest else [])


def _crop_candidates(train_images, train_labels, size, large, given):
    """Yield ``(description, chw_crop)`` sample candidates, cheapest first.

    The first candidate is the historical one -- the centre crop of the first
    training image -- so a session that exported before still exports the same
    test tensors. The rest are crops centred on annotated objects of the
    session's own training labels. A centre crop can fall entirely inside one
    large cell (measured on an EM kidney session: 256 px inside a cell, mask
    all zero), and a zero output is refused by bioimageio.spec ("Output values
    are too small for reliable testing"), so the label-guided crops are what
    make such a session exportable at all.

    Then come the images in which EVERY object is larger than a crop, such as
    one organoid that fills the field (``_large_object_windows``).

    *large* gets those images, and *given* the windows of them that were yielded.
    """
    images = list(train_images or [])
    labels = list(train_labels or [])
    if not images:
        return
    yield "centre crop of train image 0", _center_crop(
        _to_chw3(_load_array(images[0])), size
    )
    for k, (img_path, lab_path) in enumerate(
        zip(images[:SAMPLE_MAX_IMAGES], labels[:SAMPLE_MAX_IMAGES])
    ):
        try:
            lab = _load_array(lab_path)
        except Exception as e:  # an unreadable label only skips this image
            print(f"sample search: label {k} unreadable: {e}", flush=True)
            continue
        windows = _object_windows(lab, size)
        if not windows:
            large.append((k, img_path, lab))
            continue
        chw = _to_chw3(_load_array(img_path))
        for top, left, ch, cw in windows:
            if chw.shape[1:] != np.squeeze(lab).shape:
                break  # image and label disagree; do not guess an alignment
            yield (
                f"train image {k}, object crop at y={top} x={left}",
                chw[:, top : top + ch, left : left + cw],
            )
    for k, img_path, lab in large:
        chw = _to_chw3(_load_array(img_path))
        if chw.shape[1:] != np.squeeze(lab).shape:
            continue
        for top, left, ch, cw in _large_object_windows(lab, size):
            given.add((k, (top, left, ch, cw)))
            yield (
                f"train image {k}, {ch} x {cw} crop of a large object at y={top} x={left}",
                chw[:, top : top + ch, left : left + cw],
            )


def _sample_candidates(train_images, train_labels, size: int = 256):
    """The crops of ``_crop_candidates``, SAMPLE_MAX_CROPS at most, and then up to
    SAMPLE_MAX_WHOLE whole images in which every object is larger than a crop."""
    large, given = [], set()
    yield from itertools.islice(
        _crop_candidates(train_images, train_labels, size, large, given),
        SAMPLE_MAX_CROPS,
    )
    whole_images = 0
    for k, img_path, lab in large:
        whole = (0, 0) + np.squeeze(lab).shape
        if max(whole) > SAMPLE_MAX_SIDE or (k, whole) in given:
            continue
        chw = _to_chw3(_load_array(img_path))
        if chw.shape[1:] != whole[2:]:
            continue
        yield f"the whole train image {k}", chw
        whole_images += 1
        if whole_images == SAMPLE_MAX_WHOLE:
            return


def _pick_sample(candidates, forward, max_tries: int = SAMPLE_MAX_TRIES):
    """Run ``forward`` on candidates until one yields a non-empty mask.

    Returns ``(description, input_chw, output)`` where ``output`` is the
    float32 ``(1, H, W)`` array ``forward`` returned. Raises a plain
    ``RuntimeError`` naming every crop tried when none finds an object, instead
    of letting the package reach the spec check with an all-zero test tensor.
    """
    tried = []
    for desc, chw in candidates:
        if len(tried) >= max_tries:
            break
        out = np.asarray(forward(chw[None].astype(np.float32)), dtype=np.float32)
        n = len(np.unique(out)) - (1 if (out == 0).any() else 0)
        tried.append(f"{desc}: {n} objects")
        print(f"sample search: {tried[-1]}", flush=True)
        if n > 0:
            return desc, chw, out
    raise RuntimeError(
        "Could not find a test sample on which the model segments anything, so "
        "the package would carry an all-zero test output, which BioImage.IO "
        f"refuses. Tried {len(tried)} crop(s): " + "; ".join(tried)
    )


def _cite():
    return [
        {
            "text": "Stringer, C., Wang, T., Michaelos, M. et al. Cellpose: a generalist "
            "algorithm for cellular segmentation. Nat Methods 18, 100–106 (2021).",
            "doi": "10.1038/s41592-020-01018-x",
        },
        {
            "text": "Pachitariu, M., Stringer, C. Cellpose 2.0: how to train your own "
            "model. Nat Methods 19, 1634–1641 (2022).",
            "doi": "10.1038/s41592-022-01663-4",
        },
    ]


def _authors(raw):
    fields = ("name", "affiliation", "email", "github_user", "orcid")
    out = []
    for a in raw or []:
        author = {k: a[k] for k in fields if a.get(k)}
        if author.get("name"):
            out.append(author)
    return out or [{"name": "BioEngine user"}]


# Cellpose cuts an image into its own tiles and joins the flows before it separates
# the objects, so the whole image goes in at once. A fixed size made the consumer cut
# the image instead, and a fixed OUTPUT size made every image above it fail.
ANY_SIZE = {"min": 16, "step": 1}


def _same_as_input(axis: str) -> dict:
    return {"tensor_id": "input", "axis_id": axis}


# Run in a process of its own, see _check_outside_the_app.
_OUTSIDE_CHECK = """
import importlib.util, json, os, sys
import numpy as np
import yaml

rdf, names = sys.argv[1], json.loads(sys.argv[2])
seen = [n for n in names if importlib.util.find_spec(n)]
if seen:
    raise SystemExit(f"this check can see the app's own modules {seen}, so it proves nothing")

from bioimageio.core import create_prediction_pipeline, load_model_description, test_model
from bioimageio.core.digest_spec import create_sample_for_model

summary = test_model(rdf)
if summary.status != "passed":
    try:
        # The reasons themselves: the formatted report is long, and its end says little.
        detail = "\\n".join(
            f"{d.name}: {e.msg}"
            for d in summary.details
            if d.status != "passed"
            for e in d.errors
        )
    except Exception:
        detail = ""
    detail = detail or summary.format()
    raise SystemExit(f"bioimageio test_model did not pass (status={summary.status}):\\n{detail[:2500]}")

descr = load_model_description(rdf)
sample = np.load(os.path.join(os.path.dirname(rdf), "input_sample.npy"))
h, w = sample.shape[-2:]
H, W = max(h, 256) + 64, max(w, 256) + 32
image = np.pad(sample, ((0, 0), (0, 0), (0, H - h), (0, W - w)), mode="wrap")
with create_prediction_pipeline(descr) as pipeline:
    result = pipeline.predict_sample_without_blocking(
        create_sample_for_model(descr, inputs=image, sample_id="larger")
    )
(out,) = result.members.values()
if tuple(out.data.shape) != (1, H, W):
    raise SystemExit(f"an image of {H} x {W} px came back as {tuple(out.data.shape)}")


# That the network took the image does not say that the PACKAGE allows it: this call
# ignores the declared sizes, and a consumer goes by them.
def allows(size, n, given):
    if isinstance(size, dict) and "min" in size:
        return n >= size["min"] and (n - size["min"]) % size["step"] == 0
    if isinstance(size, dict) and set(size) == {"tensor_id", "axis_id"}:
        return n == given.get((size["tensor_id"], size["axis_id"]))
    return n == size


with open(rdf, encoding="utf-8") as f:
    declared = yaml.safe_load(f)
used, given = {"y": H, "x": W}, {}
for tensor in declared["inputs"] + declared["outputs"]:
    for axis in tensor["axes"]:
        n = used.get(axis.get("id"))
        if n is None:
            continue
        if not allows(axis["size"], n, given):
            raise SystemExit(
                f"the package declares {axis['id']} of '{tensor['id']}' as "
                f"{axis['size']}, which does not allow an image of {H} x {W} px"
            )
        given[(tensor["id"], axis["id"])] = n
if len(given) != 4:
    raise SystemExit(f"y and x of one input and one output expected, found {sorted(given)}")
print("OUTSIDE_OK", H, W, int(out.data.max()))
"""


def _check_outside_the_app(rdf: Path, timeout: float = 1800.0) -> str:
    """Load and run the package where none of the app's files can be imported.

    The check used to run in this process, next to the app's modules. A package that
    imported one of them passed here and loaded nowhere else, for a month. So it runs
    in a new process, from an empty folder and without the app on the path, and it
    also runs one image that is larger than the sample and not square, and holds that
    image and its result against the sizes the package declares. Raises with
    the reason when anything fails: an export must not be READY then.
    """
    app = HERE.resolve()
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "CUDA_VISIBLE_DEVICES": ""}
    path = [
        p
        for p in env.pop("PYTHONPATH", "").split(os.pathsep)
        if p and Path(p).resolve() != app
    ]
    if path:
        env["PYTHONPATH"] = os.pathsep.join(path)
    own = sorted(p.stem for p in app.glob("*.py"))
    with tempfile.TemporaryDirectory() as empty:
        done = subprocess.run(
            [sys.executable, "-c", _OUTSIDE_CHECK, str(rdf.resolve()), json.dumps(own)],
            cwd=empty,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    if done.returncode != 0 or "OUTSIDE_OK" not in done.stdout:
        raise RuntimeError(
            "the package does not work outside this app, so it is not offered: "
            f"{(done.stderr or done.stdout).strip()[-3000:]}"
        )
    return done.stdout.strip().splitlines()[-1]


#: The model types whose published weights are derived from DINOv3.
DINO_MODEL_TYPES = ("cpdino", "cpdino-vitb")


def _license_files(model_type: str, pkg_dir: Path) -> List[Dict[str, str]]:
    """The attachments a package needs beside its licence. They follow the weights the
    training started from.

    Every Cellpose package states BSD-3-Clause, the licence of Cellpose. Cellpose-DINO is
    derived from DINOv3 as well, whose licence has to travel with every copy. The format
    of the library this app pins (bioimageio.spec 0.5.10) takes only SPDX names as a
    licence, and DINOv3 has none, so its text is attached and named in the documentation.
    From 0.5.12 on ``license`` may be a file itself; these packages can say it there then.
    """
    if model_type not in DINO_MODEL_TYPES:
        return []
    shutil.copy(str(HERE / "LICENSE-cellpose-dino.txt"), pkg_dir / "LICENSE.txt")
    return [{"source": "LICENSE.txt"}]


def _small_file(ckpt: Path, params: dict, pkg_dir: Path) -> List[Dict[str, str]]:
    """What a LoRA training learned, 22 MB, as an attachment: enough for somebody who has
    Cellpose-SAM, if the training began from it. After another start it would need that one
    too, so it stays with the session. The package works without it."""
    small = ckpt.with_name(training.LORA_FILE)
    if not small.exists() or params.get("checkpoint_path"):
        return []
    shutil.copy(str(small), pkg_dir / training.LORA_FILE)
    return [{"source": training.LORA_FILE}]


def _build_rdf(
    name,
    description,
    authors,
    license_id,
    diam_mean,
    provenance,
    model_type="cpsam",
    cell_diameters=None,
    wrapper_kwargs=None,
):
    import torch

    family = _family(model_type)
    desc = (
        f"Fine-tuned {family} model. {description}".strip()
        if description
        else f"Fine-tuned {family} model."
    )
    rdf = {
        "name": name,
        "description": desc,
        "authors": _authors(authors),
        "cite": _cite(),
        "license": license_id,
        "tags": ["Cellpose", family, "Cell Segmentation", "Segmentation", "Fine-tuned"],
        "version": "0.1.0",
        "format_version": "0.5.6",
        "type": "model",
        "id_emoji": "🔬",
        "documentation": "documentation.md",
        "inputs": [
            {
                "id": "input",
                "axes": [
                    {"type": "batch"},
                    {"type": "channel", "channel_names": ["r", "g", "b"]},
                    {"size": dict(ANY_SIZE), "id": "y", "type": "space"},
                    {"size": dict(ANY_SIZE), "id": "x", "type": "space"},
                ],
                "test_tensor": {"source": "input_sample.npy"},
            }
        ],
        "outputs": [
            {
                "id": "masks",
                "axes": [
                    {"type": "batch"},
                    {"size": _same_as_input("y"), "id": "y", "type": "space"},
                    {"size": _same_as_input("x"), "id": "x", "type": "space"},
                ],
                "test_tensor": {"source": "output_sample.npy"},
            }
        ],
        "weights": {
            "pytorch_state_dict": {
                "source": "model_weights.pth",
                "architecture": {
                    "source": "model.py",
                    "callable": "CellposeSAMWrapper",
                    "kwargs": wrapper_kwargs
                    or _wrapper_kwargs({}, model_type, diam_mean),
                },
                "pytorch_version": str(torch.__version__),
            }
        },
        "config": {
            "bioimageio": {
                "reproducibility_tolerance": [
                    {
                        "relative_tolerance": 0.01,
                        "absolute_tolerance": 0.001,
                        "mismatched_elements_per_million": 20,
                    },
                ]
            }
        },
    }
    if provenance:
        rdf["config"]["cellpose_provenance"] = provenance
    if cell_diameters:
        rdf["config"]["cellpose_training_diameters"] = {
            "min": round(float(cell_diameters["min"]), 2),
            "max": round(float(cell_diameters["max"]), 2),
            "median": round(float(cell_diameters["median"]), 2),
            "units": "pixels",
            "basis": "equivalent-circle diameter, 2*sqrt(area/pi), over training-label ROIs",
        }
    return rdf


def _family(model_type: str) -> str:
    return "Cellpose-DINO" if model_type in DINO_MODEL_TYPES else "Cellpose-SAM"


def _doc(
    name: str,
    session_id: str,
    diam_mean: float,
    model_type: str = "cpsam",
    grayscale: bool = False,
) -> str:
    license_text = "BSD-3-Clause (Cellpose license)."
    if model_type in DINO_MODEL_TYPES:
        license_text = (
            "BSD-3-Clause for Cellpose, and the DINOv3 License of Meta, because the "
            "starting weights are derived from DINOv3. Both texts are in `LICENSE.txt` "
            "and have to be passed on with the model."
        )
    channels = (
        "The model was trained on grayscale images. Give one as the first of the three "
        "channels, with the other two empty, or as three equal channels: both are the "
        "same to this package."
        if grayscale
        else "Give a color image as three channels. A grayscale image is the first "
        "channel, with the other two EMPTY: three equal channels are another input to "
        "Cellpose and can give worse masks."
    )
    return f"""# {name}

{_family(model_type)} model fine-tuned in BioEngine (session `{session_id}`).

## Model
- Architecture: {_family(model_type)} (Transformer), wrapped as `CellposeSAMWrapper`
- Mean diameter: {diam_mean} pixels
- Flow threshold: 0.4 · Cell-probability threshold: 0.0

## Usage
```python
import torch
from model import CellposeSAMWrapper

model = CellposeSAMWrapper(trained_on_grayscale={bool(grayscale)})
model.load_state_dict(torch.load("model_weights.pth"))
model.eval()
masks = model(input_tensor)  # (B, 3, H, W) -> (B, H, W) instance labels
```
{channels}

## License
{license_text}
"""


def _cover(pkg_dir: Path, input_chw: np.ndarray, mask_hw: np.ndarray) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    disp = np.transpose(input_chw, (1, 2, 0))
    if not disp[..., 1:].any():
        disp = np.repeat(disp[..., :1], 3, axis=2)  # grayscale, and not red
    # np.ptp(disp), not disp.ptp(): NumPy 2.0 removed the ndarray method, and
    # this app has runtimes on both majors, so the free function is the only
    # form correct in every environment the bundle ships into. This line USED to
    # call the method, which was correct only because this worker runs in the
    # cellpose runtime, which pins 1.26.4 — "correct by where it happens to run"
    # is the property that stops being true without the file changing.
    disp = (disp - disp.min()) / (np.ptp(disp) or 1.0)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 5))
    a1.imshow(disp)
    a1.set_title("input")
    a1.axis("off")
    a2.imshow(mask_hw, cmap="tab20")
    a2.set_title(f"{len(np.unique(mask_hw)) - 1} objects")
    a2.axis("off")
    plt.tight_layout()
    plt.savefig(pkg_dir / "cover.png", dpi=120, bbox_inches="tight")
    plt.close()


def main(session_id: str, export_dir: str) -> None:
    import torch

    t0 = time.time()
    export_path = Path(export_dir)
    request = json.loads((export_path / "request.json").read_text())
    name = request["name"]
    provenance = request.get("provenance")
    params = training.read_training_params(session_id)
    model_type = params.get("model_type", "cpsam")
    ckpt = training.checkpoint_path(session_id)
    if not ckpt.exists():
        raise FileNotFoundError(
            f"No cellpose checkpoint for session '{session_id}' at {ckpt}."
        )
    diam_mean = float(params.get("diam_mean", 30.0))

    pkg_dir = export_path / "package"
    if pkg_dir.exists():
        shutil.rmtree(pkg_dir)
    pkg_dir.mkdir(parents=True)
    license_files = _license_files(model_type, pkg_dir)

    shutil.copy(str(ckpt), pkg_dir / "model_weights.pth")
    license_files = [*license_files, *_small_file(ckpt, params, pkg_dir)]
    shutil.copy(str(HERE / "cellpose_model.py"), pkg_dir / "model.py")

    sys.path.insert(0, str(HERE))
    from cellpose_model import CellposeSAMWrapper

    wrapper_kwargs = _wrapper_kwargs(params, model_type, diam_mean)
    grayscale = wrapper_kwargs["trained_on_grayscale"]
    wrapper = CellposeSAMWrapper(**wrapper_kwargs)
    wrapper.load_state_dict(torch.load(str(ckpt), map_location="cpu"))
    wrapper.eval()

    def _forward(batch: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            out = wrapper(torch.from_numpy(batch).float())
        return out.detach().cpu().numpy().astype(np.float32)  # (1, H, W)

    sample_desc, input_chw, output_sample = _pick_sample(
        _sample_candidates(params.get("train_images"), params.get("train_labels")),
        _forward,
    )
    print(f"sample: {sample_desc}", flush=True)
    input_sample = input_chw[None].astype(np.float32)  # (1, 3, H, W)

    np.save(pkg_dir / "input_sample.npy", input_sample)
    np.save(pkg_dir / "output_sample.npy", output_sample)

    cell_diameters = (training.read_status(session_id) or {}).get("cell_diameters")
    rdf = _build_rdf(
        name,
        request.get("description", ""),
        request.get("authors"),
        "BSD-3-Clause",
        diam_mean,
        provenance,
        model_type=model_type,
        cell_diameters=cell_diameters,
        wrapper_kwargs=wrapper_kwargs,
    )
    if license_files:
        rdf["attachments"] = license_files
    (pkg_dir / "rdf.yaml").write_text(yaml.safe_dump(rdf, sort_keys=False))
    (pkg_dir / "documentation.md").write_text(
        _doc(name, session_id, diam_mean, model_type, grayscale)
    )
    try:
        _cover(pkg_dir, input_chw, output_sample[0])
    except Exception as e:  # cover is best-effort
        print(f"cover skipped: {e}", flush=True)

    print(_check_outside_the_app(pkg_dir / "rdf.yaml"), flush=True)

    zip_path = (
        export_path / f"{name.strip().lower().replace(' ', '-') or 'cellpose-sam'}.zip"
    )
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(pkg_dir.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(pkg_dir).as_posix())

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
        # Raw cellpose checkpoint, resumable via start_training(init_checkpoint=...).
        "resume_checkpoint_file": "model_weights.pth",
        "test_model_status": "passed",
        "build_seconds": round(time.time() - t0, 1),
    }
    (export_path / "export_result.json").write_text(json.dumps(result))
    print("EXPORT_OK", pkg_dir, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
