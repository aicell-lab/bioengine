"""Staging a label must not lose the ignore mask the entry had in hand.

``preflight_training_dataset`` stages by default, its docstring and the README
tell callers to feed the URLs it returns straight into ``start_training``, and
that is the route a page actually takes. On the way out every prepared label went
through ``np.save``, which writes a plain array -- so a label rasterised from a
GeoJSON carrying regions arrived back at training with no mask, every ignored
pixel trained as BACKGROUND, and nothing raised. ``preflight`` even reported the
pair ``ok=True`` with an instance count. That is the exact defect the ignore mask
exists to prevent, in its silent form, on the app's own documented default route.

WHY THESE ARMS GO THROUGH ``preflight_training_dataset`` AND NOT THE CODEC.
``training.encode_staged_label`` / ``decode_staged_label`` have direct unit arms
in ``test_ignore_mask.py``, and those passed while this defect was live: a codec
nothing calls carries nothing. What was missing is a case that crosses the file
boundary the app actually crosses, so these arms stage through the real
``preflight_training_dataset`` and read back through the real
``_resolve_label_array``. ONLY the object store is stubbed -- every method whose
interaction held the defect is the real one.

THE DENSE CASE IS A MUST-SURVIVE ARM, not an afterthought: a label with no mask
has to keep staging as a plain ``.npy``, because ``.npz`` is deliberately absent
from ``SUPPORTED_FILE_TYPES`` and every existing caller reads back what it staged.

Plain pytest: no Ray, no GPU, no network, no cluster.
"""

from __future__ import annotations

import json
import sys
import types
from io import BytesIO

import numpy as np
import pytest

import entry
import training

_BASE = "https://store.invalid/"


def _method_of(name: str, instance):
    """The real coroutine function off the Serve-wrapped class.

    ``entry.EntryApp`` is a ``ray.serve.deployment.Deployment`` once
    ``@bioengine.app`` has run, so its methods are not reachable through it.
    """
    return getattr(entry.EntryApp.func_or_class, name).__get__(instance)


# --- the stubbed object store ---------------------------------------------


class _Response:
    def __init__(self, content: bytes):
        self.content = content
        self.status_code = 200

    def raise_for_status(self) -> None:
        return None

    def json(self):
        return json.loads(self.content.decode())


class _Http:
    """The replica's HTTP client over an in-memory store, keyed without the
    presigned query string so a PUT and the later GET agree."""

    def __init__(self, store: dict):
        self._store = store

    async def put(self, url: str, content: bytes) -> _Response:
        self._store[url.split("?")[0]] = content
        return _Response(b"")

    async def get(self, url: str) -> _Response:
        key = url.split("?")[0]
        if key not in self._store:
            raise FileNotFoundError(key)
        return _Response(self._store[key])


class _Replica:
    """The entry replica with ONLY its object store replaced.

    ``preflight_training_dataset``, ``_save_staged_label_to_temp``,
    ``_save_npy_to_temp`` and ``_resolve_label_array`` are all the real methods.
    That is the point: the defect lived in how they fit together, not inside any
    one of them, so a suite that stubs any of them cannot see it.
    """

    def __init__(self, images: dict):
        self._images = images
        self.store: dict = {}
        self._http = _Http(self.store)
        self.uploads: list = []

    def __getattr__(self, name: str):
        """Anything this stub does not override is the REAL method, bound to self.

        Binding methods one at a time with ``_method_of`` is not enough: the real
        ``preflight_training_dataset`` looks ``self._resolve_label_array`` and
        ``self._save_staged_label_to_temp`` up on THIS object, so a stub that does not
        carry them makes every pair fail validation and the arm then reports a
        broken fixture rather than a lost mask.

        Delegating by name rather than listing the methods is also what keeps the
        pre-wiring baseline a FAILURE and not an error: where the entry stages
        through ``_save_npy_to_temp``, that is what gets resolved here, the plain
        ``.npy`` comes back without a mask, and the assertion that fails is the one
        about the mask.
        """
        attr = getattr(entry.EntryApp.func_or_class, name)
        return attr.__get__(self) if callable(attr) else attr

    async def _resolve_image(self, src):
        return self._images[src]

    async def get_upload_url(self, file_type: str) -> dict:
        path = f"temp/staged-{len(self.uploads)}{file_type}"
        self.uploads.append(path)
        return {"upload_url": f"{_BASE}{path}", "file_path": path}

    async def _get_download_url(self, file_path: str) -> str:
        # The real store hands back a presigned URL. Keeping a query string is
        # not decoration: `_resolve_label_array` has to find the suffix THROUGH
        # it, and a stub without one would not exercise that.
        return f"{_BASE}{file_path}?X-Amz-Signature=stub"

    async def _load_image_from_source(self, source: str, raw: bool = False):
        """Stubbed at the transport only, with the real signature.

        ``raw`` matters: the staged-bundle read goes through this method rather
        than straight to the HTTP client, which is what keeps the staged-source
        403/404 handling -- a presigned URL expires an hour after it is minted,
        and that path turns the expiry into a message saying so instead of a bare
        HTTP error. A stub without ``raw`` would make that call a TypeError.
        """
        data = self.store[source.split("?")[0]]
        return data if raw else np.load(BytesIO(data))


# --- fixtures --------------------------------------------------------------


def _region_geojson() -> dict:
    """One annotated object inside one annotated REGION.

    Everything outside the region is a pixel nobody looked at, so it has to reach
    training as IGNORED rather than as background.
    """
    return {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [
                        [[10, 10], [30, 10], [30, 30], [10, 30], [10, 10]]
                    ],
                },
            },
            {
                "type": "Feature",
                "properties": {"kind": training.REGION_KIND},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[0, 0], [64, 0], [64, 40], [0, 40], [0, 0]]],
                },
            },
        ],
    }


def _dense_label() -> np.ndarray:
    lbl = np.zeros((64, 64), dtype=np.uint16)
    lbl[10:20, 10:20] = 1
    lbl[30:40, 30:40] = 2
    return lbl


def _on_geojson() -> _Replica:
    """A replica whose one train label is a region-bearing GeoJSON in the store."""
    r = _Replica({"img": np.zeros((64, 64), dtype=np.uint8)})
    r.store[f"{_BASE}ann.geojson"] = json.dumps(_region_geojson()).encode()
    return r


def _on_dense_npy() -> _Replica:
    """A replica whose one train label is a dense `.npy` in the store."""
    r = _Replica({"img": np.zeros((64, 64), dtype=np.uint8)})
    buf = BytesIO()
    np.save(buf, _dense_label())
    r.store[f"{_BASE}dense.npy"] = buf.getvalue()
    return r


async def _stage(replica: _Replica, label_source: str) -> dict:
    return await _method_of("preflight_training_dataset", replica)(
        train_images=["img"], train_labels=[label_source]
    )


def _fake_tifffile():
    """``materialize_pairs`` writes TIFFs; this suite is about the mask, not IO.

    Mirrors the stand-in ``test_ignore_mask.py`` installs, so the two suites
    agree about what is and is not under test.
    """
    mod = types.ModuleType("tifffile")
    store: dict = {}
    mod.imwrite = lambda path, data, **kw: store.__setitem__(
        str(path), np.asarray(data)
    )
    mod.imread = lambda path: store[str(path)]
    return mod


# --- arm 1: the defect itself ---------------------------------------------


@pytest.mark.asyncio
async def test_a_staged_region_label_still_carries_its_ignore_mask() -> None:
    """RED before the wiring: the staged label came back a plain array."""
    r = _on_geojson()

    out = await _stage(r, f"{_BASE}ann.geojson")

    # CONTROLS first. Without these the mask assertion could pass on a pair that
    # was never staged, or on a label that never had a mask to lose.
    assert out["ok"] is True, f"CONTROL: preflight did not succeed: {out}"
    assert out.get("train_labels"), f"CONTROL: nothing was staged: {out}"
    direct = training.rasterize_geojson(_region_geojson(), 64, 64)
    ignored = training.ignore_mask_of(direct)
    assert ignored is not None and ignored.sum() > 0, (
        "CONTROL: this GeoJSON rasterises to no ignore mask, so the arm would "
        "assert nothing"
    )

    back = await _method_of("_resolve_label_array", r)(
        out["train_labels"][0], (64, 64)
    )

    mask = training.ignore_mask_of(back)
    assert mask is not None, (
        "the staged label lost its ignore mask crossing the file boundary, so "
        f"the {int(ignored.sum())} pixels nobody annotated will train as "
        "background and nothing will refuse"
    )
    assert np.array_equal(mask, ignored), (
        "the staged label's mask is not the one the entry rasterised"
    )
    assert np.array_equal(np.asarray(back), np.asarray(direct)), (
        "the labels themselves changed on the way through staging"
    )


# --- arm 2: polarity, which a present-but-inverted mask would pass ---------


@pytest.mark.asyncio
async def test_the_staged_mask_keeps_its_polarity() -> None:
    """A mask that survives INVERTED is worse than one that is lost: it would
    ignore everything annotated and train everything nobody looked at."""
    r = _on_geojson()

    out = await _stage(r, f"{_BASE}ann.geojson")
    back = await _method_of("_resolve_label_array", r)(
        out["train_labels"][0], (64, 64)
    )

    mask = training.ignore_mask_of(back)
    assert mask is not None, "CONTROL: no mask survived, so polarity is untestable"
    assert mask.any(), "CONTROL: the mask marks nothing ignored"
    labels = np.asarray(back)
    assert not mask[labels > 0].any(), (
        "pixels belonging to an annotated object are marked IGNORED, so the mask "
        "came back inverted"
    )


# --- arm 3: the must-survive dense case -----------------------------------


@pytest.mark.asyncio
async def test_a_label_with_no_mask_still_stages_as_a_plain_npy() -> None:
    """The arm that fails a change routing EVERY label through the bundle.

    ``.npz`` is deliberately not in ``SUPPORTED_FILE_TYPES``; a dense label has
    to keep staging exactly what it staged before.
    """
    r = _on_dense_npy()

    out = await _stage(r, f"{_BASE}dense.npy")

    assert out["ok"] is True, f"CONTROL: preflight did not succeed: {out}"
    assert training.ignore_mask_of(_dense_label()) is None, (
        "CONTROL: the dense fixture carries a mask, so this is not the dense case"
    )
    staged = out["train_labels"][0]
    assert staged.split("?")[0].endswith(".npy"), (
        f"a label with no ignore mask was staged as {staged!r}; the dense case "
        "must keep the plain .npy every existing caller reads"
    )
    back = await _method_of("_resolve_label_array", r)(staged, (64, 64))
    assert np.array_equal(np.asarray(back), _dense_label()), (
        "the dense label did not survive the staging round trip unchanged"
    )


# --- arm 4: a staged bundle missing its mask is refused, not read ----------


@pytest.mark.asyncio
async def test_a_staged_bundle_without_its_mask_is_refused_on_read() -> None:
    """Through ``_resolve_label_array``, not through the codec directly.

    Reading the labels alone out of a mask-carrying bundle is the silent failure
    in a new costume, so the read side has to refuse with the stable code.
    """
    r = _on_geojson()
    buf = BytesIO()
    np.savez(buf, labels=_dense_label())  # 'ignore' deliberately absent
    r.store[f"{_BASE}temp/broken.npz"] = buf.getvalue()

    with pytest.raises(training.IgnoreMaskRefused) as exc:
        await _method_of("_resolve_label_array", r)(
            f"{_BASE}temp/broken.npz?X-Amz-Signature=stub", (64, 64)
        )

    assert exc.value.code == training.REFUSAL_IGNORE_MASK_MISSING, (
        f"refused with {exc.value.code!r}, not the stable missing-mask code"
    )


# --- arm 5: end to end, the manifest the trainer reads --------------------


@pytest.mark.asyncio
async def test_the_staged_route_puts_the_run_in_ignore_mode(
    tmp_path, monkeypatch
) -> None:
    """The clause that matters: preflight(stage=True) -> the trainer's manifest.

    Arms 1 and 2 prove the mask survives the file. This one proves the TRAINER is
    told about it: ``materialize_pairs`` writes ``ignore_mask: true`` into the
    manifest the worker reads, which is what makes the loss and the validation
    metric exclude those pixels.
    """
    monkeypatch.setattr(training, "sessions_root", lambda: tmp_path / "sessions")
    monkeypatch.setitem(sys.modules, "tifffile", _fake_tifffile())
    r = _on_geojson()

    out = await _stage(r, f"{_BASE}ann.geojson")
    back = await _method_of("_resolve_label_array", r)(
        out["train_labels"][0], (64, 64)
    )

    sid = "2026-12-07-120000-abcdef12"
    training.session_dir(sid).mkdir(parents=True, exist_ok=True)
    manifest = training.materialize_pairs(
        sid, [(np.zeros((64, 64), np.float32), back)], None, 0.5, (32, 32)
    )

    # Deliberately NOT guarded by a "did a mask arrive" control. A vacuous pass
    # is impossible -- `ignore_mask` can only be true if one did -- so a control
    # here would only replace the end-to-end consequence with a statement about
    # the fixture, which is the weaker thing to measure.
    assert manifest.get("ignore_mask", "<ABSENT>") is True, (
        "the run's manifest says ignore_mask="
        f"{manifest.get('ignore_mask', '<ABSENT>')!r} after staging a region "
        "label (mask on the staged label: "
        f"{training.ignore_mask_of(back) is not None}), so the trainer would "
        "reduce its loss and its validation metric over pixels nobody annotated"
    )
