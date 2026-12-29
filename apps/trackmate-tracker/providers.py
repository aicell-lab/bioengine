"""Segmentation providers: where a frame's instance label mask comes from.

The tracker never segments anything itself. A provider turns one 2D image
into one 2D integer label mask, by calling another BioEngine service over
Hypha:

- ``model-runner``: any bioimage.io instance-segmentation model, by id.
- ``model-finetune``: a built-in, fine-tuned (``session_id``) or exported
  (``model_id``) model served by the model-finetune app.
- ``service``: any other Hypha service method that takes an image and
  returns a label mask.

The fourth input, precomputed masks, needs no provider: the caller passes
``mask=`` instead of ``image=``.
"""

from __future__ import annotations

import asyncio
import io
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np

PROVIDER_TYPES = ("model-runner", "model-finetune", "service")
DEFAULT_SERVICE_IDS = {
    "model-runner": "bioimage-io/model-runner",
    "model-finetune": "bioimage-io/model-finetune",
}
# How long to wait for one frame's segmentation before giving up.
DEFAULT_TIMEOUT_S = 300.0


def normalize_provider(spec: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Validate a provider spec and fill in defaults. ``None`` = masks only."""
    if spec is None:
        return None
    if not isinstance(spec, dict):
        raise ValueError(
            "segmentation must be a dict such as {'type': 'model-runner', 'model_id': '...'}"
        )
    spec = dict(spec)
    ptype = spec.get("type")
    if ptype not in PROVIDER_TYPES:
        raise ValueError(
            f"segmentation.type must be one of {PROVIDER_TYPES}, got {ptype!r}"
        )
    if ptype == "model-runner" and not spec.get("model_id"):
        raise ValueError(
            "segmentation.model_id is required for the model-runner provider"
        )
    if ptype == "service":
        for k in ("service_id", "method"):
            if not spec.get(k):
                raise ValueError(
                    f"segmentation.{k} is required for the service provider"
                )
    spec.setdefault("service_id", DEFAULT_SERVICE_IDS.get(ptype))
    spec.setdefault("kwargs", {})
    if not isinstance(spec["kwargs"], dict):
        raise ValueError("segmentation.kwargs must be a dict")
    spec.setdefault("output_key", None)
    spec.setdefault("output_channel", None)
    # model-runner only: shape the 2D frame to the model's declared input
    # (batch axis, channel count, padding to a valid size) and crop back.
    spec.setdefault("fit_input", True)
    spec.setdefault("timeout_s", DEFAULT_TIMEOUT_S)
    # For a model whose output is a probability or binary map rather than
    # instance labels: threshold it and label connected components.
    spec.setdefault("threshold", None)
    # Transport failures (a provider restart, a relay timeout) are retried this
    # many times per frame. Segmentation is a pure function of the image, so a
    # retry cannot change the result.
    spec.setdefault("retries", 2)
    return spec


def to_label_mask(arr: Any, threshold: Optional[float] = None) -> np.ndarray:
    """Squeeze a provider output to a 2D integer label mask."""
    a = np.asarray(arr)
    a = np.squeeze(a)
    if a.ndim != 2:
        raise ValueError(
            f"segmentation output must squeeze to 2D (Y, X), got shape {np.asarray(arr).shape}; "
            "pick the label output with segmentation.output_key"
        )
    if threshold is not None:
        from scipy import ndimage as ndi

        lab, _ = ndi.label(a > float(threshold))
        return lab.astype(np.int32)
    if np.issubdtype(a.dtype, np.integer) or a.dtype == bool:
        return a.astype(np.int32)
    if np.issubdtype(a.dtype, np.floating) and np.all(np.mod(a, 1) == 0):
        return a.astype(np.int32)
    raise ValueError(
        f"segmentation output has dtype {a.dtype} with non-integer values, so it is not an "
        "instance label mask; set segmentation.threshold to label a probability map, or choose "
        "a model that returns instance labels"
    )


def _fit_len(n: int, size: Any) -> int:
    """Smallest length >= n the axis accepts (fixed int, or {min, step})."""
    if isinstance(size, int):
        if size < n:
            raise ValueError(
                f"the model takes a fixed size of {size} along an axis where the image has {n}; "
                "tiling is not supported, choose a model with a flexible input size"
            )
        return size
    if isinstance(size, dict) and "min" in size:
        lo, step = int(size["min"]), int(size.get("step") or 0)
        if n <= lo:
            return lo
        if step <= 0:
            return n
        return lo + -(-(n - lo) // step) * step
    return n


def fit_to_axes(
    image: np.ndarray, axes: list, first_channel_only: bool = False
) -> np.ndarray:
    """Shape a 2D (Y, X) or (C, Y, X) image to a bioimage.io input's axes.

    Adds the batch axis, repeats a grayscale image over the channels the
    model declares, and pads y/x (reflect) up to the nearest size the model
    accepts. The caller crops the output back to the image size.

    ``first_channel_only``: a grayscale image goes into the first channel and
    the others stay empty, as Cellpose itself does. On some unstained cells the
    repeated image cost Cellpose-SAM and Cellpose-DINO 0.03 to 0.13 F1, while
    micro-SAM needs it (18 image sets, untouched models).
    """
    img = np.asarray(image)
    if img.ndim == 2:
        img = img[None]
    if img.ndim != 3:
        raise ValueError(
            f"image must be (Y, X) or (C, Y, X), got shape {np.asarray(image).shape}"
        )
    c, h, w = img.shape
    ids = [(a.get("id") or a.get("type")) for a in axes]
    if any(i in ("z",) for i in ids):
        raise ValueError("the model takes a z axis; this app tracks 2D+t only")
    by = {(a.get("id") or a.get("type")): a for a in axes}
    ty = _fit_len(h, by.get("y", {}).get("size"))
    tx = _fit_len(w, by.get("x", {}).get("size"))
    if (ty, tx) != (h, w):
        mode = "reflect" if ty - h < h and tx - w < w else "constant"
        img = np.pad(img, ((0, 0), (0, ty - h), (0, tx - w)), mode=mode)
    out_shape, src = [], img
    want_c = None
    for a in axes:
        k = a.get("id") or a.get("type")
        if k == "channel" or a.get("type") == "channel":
            names = a.get("channel_names")
            want_c = (
                len(names)
                if isinstance(names, list)
                else (a.get("size") if isinstance(a.get("size"), int) else c)
            )
    if want_c is not None and want_c != c:
        if c != 1:
            raise ValueError(f"the model takes {want_c} channels and the image has {c}")
        src = np.repeat(img, want_c, axis=0)
        if first_channel_only:
            src[1:] = 0
    parts = []
    for a in axes:
        k = a.get("id") or a.get("type")
        parts.append(
            "c"
            if (k == "channel" or a.get("type") == "channel")
            else "b" if (k == "batch" or a.get("type") == "batch") else k
        )
    arr = src.astype(np.float32)
    if "c" not in parts:
        arr = arr[0]
        layout = "yx"
    else:
        layout = "cyx"
    order = [p for p in parts if p in layout]
    arr = np.transpose(arr, [layout.index(p) for p in order])
    for i, p in enumerate(parts):
        if p not in layout:
            arr = np.expand_dims(arr, i)
    return arr


class SegmentationClient:
    """Calls the configured provider for one frame at a time."""

    def __init__(self, server, http):
        self._server = server
        self._http = http
        self._services: Dict[str, Any] = {}

    async def _service(self, service_id: str):
        svc = self._services.get(service_id)
        if svc is None:
            svc = await self._server.get_service(service_id)
            self._services[service_id] = svc
        return svc

    async def _fetch_array(self, url: str) -> np.ndarray:
        resp = await self._http.get(url)
        resp.raise_for_status()
        return np.load(io.BytesIO(resp.content), allow_pickle=False)

    async def segment(self, spec: Dict[str, Any], image: np.ndarray) -> np.ndarray:
        """Segment one frame. Transport failures are retried; bad output is not."""
        attempts = int(spec.get("retries", 2)) + 1
        for attempt in range(attempts):
            try:
                return await asyncio.wait_for(
                    self._segment(spec, image), timeout=float(spec["timeout_s"])
                )
            except (ValueError, KeyError, TypeError):
                raise  # the provider answered, and the answer is unusable: retrying cannot help
            except Exception:
                # A cached handle can go stale when the provider restarts, and a
                # large frame can time out in Hypha's message relay; drop the
                # handle and try again.
                self._services.pop(spec["service_id"], None)
                if attempt == attempts - 1:
                    raise
                await asyncio.sleep(1.0 + attempt)

    async def _segment(self, spec: Dict[str, Any], image: np.ndarray) -> np.ndarray:
        svc = await self._service(spec["service_id"])
        ptype = spec["type"]
        if ptype == "model-runner":
            out = await self._model_runner(svc, spec, image)
        elif ptype == "model-finetune":
            res = await svc.infer(input_arrays=[image], **self._finetune_kwargs(spec))
            if not isinstance(res, list) or not res:
                raise RuntimeError(
                    f"model-finetune returned {type(res).__name__}, expected a non-empty list"
                )
            out = res[0]
        else:
            fn = getattr(svc, spec["method"])
            out = await fn(image, **spec["kwargs"])
        return await self._pick(out, spec)

    @staticmethod
    def _finetune_kwargs(spec: Dict[str, Any]) -> Dict[str, Any]:
        kw = dict(spec["kwargs"])
        for k in (
            "model_type",
            "session_id",
            "model_id",
            "model_token",
            "min_size",
            "postprocessing",
        ):
            if spec.get(k) is not None:
                kw[k] = spec[k]
        return kw

    async def _input_axes(self, svc, model_id: str) -> Tuple[Optional[list], bool]:
        """The axes of the model's input, and whether it is a Cellpose model (see
        ``first_channel_only`` of fit_to_axes)."""
        key = f"rdf:{model_id}"
        if key not in self._services:
            rdf = await svc.get_model_rdf(model_id=model_id)
            ins = rdf.get("inputs") or []
            axes = (
                ins[0].get("axes")
                if len(ins) == 1 and isinstance(ins[0], dict)
                else None
            )
            self._services[key] = (
                (
                    axes
                    if isinstance(axes, list) and all(isinstance(a, dict) for a in axes)
                    else None
                ),
                "cellpose" in {str(t).lower() for t in rdf.get("tags") or []},
            )
        return self._services[key]

    async def _model_runner(self, svc, spec: Dict[str, Any], image: np.ndarray):
        h, w = np.squeeze(image).shape[-2:]
        x = image
        if spec.get("fit_input", True):
            axes, cellpose = await self._input_axes(svc, spec["model_id"])
            if axes is not None:
                x = fit_to_axes(np.squeeze(image), axes, first_channel_only=cellpose)
        request_id = await svc.infer(
            model_id=spec["model_id"], inputs=x, **spec["kwargs"]
        )
        delay = 0.05
        t_end = time.monotonic() + float(spec["timeout_s"])
        while True:
            st = await svc.get_infer_status(request_id)
            state = st.get("state")
            if state == "completed" or (
                st.get("result") is not None and state not in ("failed", "cancelled")
            ):
                result = st.get("result") or {}
                if isinstance(result, dict) and "error" in result and len(result) == 1:
                    raise RuntimeError(f"model-runner failed: {result['error']}")
                return (
                    {"__crop__": (h, w), **result}
                    if isinstance(result, dict)
                    else result
                )
            if state in ("failed", "cancelled"):
                err = (
                    (st.get("result") or {}).get("error")
                    if isinstance(st.get("result"), dict)
                    else None
                )
                raise RuntimeError(f"model-runner request {request_id} {state}: {err}")
            if time.monotonic() > t_end:
                raise TimeoutError(f"model-runner request {request_id} still {state}")
            await asyncio.sleep(delay)
            delay = min(delay * 1.5, 1.0)

    async def _pick(self, out: Any, spec: Dict[str, Any]) -> np.ndarray:
        """Find the label mask in a provider's return value."""
        key = spec.get("output_key")
        crop = None
        if isinstance(out, dict) and "__crop__" in out:
            out = dict(out)
            crop = out.pop("__crop__")
        if isinstance(out, dict):
            if key is not None:
                if key not in out:
                    raise KeyError(
                        f"segmentation output has no key {key!r}; keys: {sorted(out)}"
                    )
                val = out[key]
            else:
                cands = {
                    k: v
                    for k, v in out.items()
                    if isinstance(v, (np.ndarray, str, list))
                }
                # Prefer integer arrays (instance labels) when there are several outputs.
                ints = [
                    k
                    for k, v in cands.items()
                    if isinstance(v, np.ndarray) and np.issubdtype(v.dtype, np.integer)
                ]
                if len(cands) == 1:
                    val = next(iter(cands.values()))
                elif len(ints) == 1:
                    val = cands[ints[0]]
                elif "output" in out:
                    val = out["output"]
                elif "masks" in out:
                    val = out["masks"]
                else:
                    raise ValueError(
                        f"segmentation returned several outputs {sorted(out)}; choose one with segmentation.output_key"
                    )
        else:
            val = out
        if isinstance(val, str) and val.startswith(("http://", "https://")):
            val = await self._fetch_array(val)
        val = np.asarray(val)
        if spec.get("output_channel") is not None:
            val = np.squeeze(val)
            if val.ndim != 3:
                raise ValueError(
                    f"output_channel needs a (C, Y, X) output, got shape {val.shape}"
                )
            val = val[int(spec["output_channel"])]
        mask = to_label_mask(val, spec.get("threshold"))
        if crop is not None:
            if mask.shape[0] < crop[0] or mask.shape[1] < crop[1]:
                raise ValueError(
                    f"segmentation output {mask.shape} is smaller than the image {tuple(crop)}"
                )
            mask = mask[: crop[0], : crop[1]]
        return mask
