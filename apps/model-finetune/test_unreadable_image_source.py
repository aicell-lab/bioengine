"""A structured image source training cannot read must be REFUSED, not guessed at.

An image source arrives at `_resolve_image` as an array, a string, or a mapping
describing where the pixels live. One mapping is readable — an OME-Zarr region,
recognised by shape — and every other mapping fell through to `np.asarray`.

**`np.asarray` does not fail on a dict.** It returns a 0-d object array wrapping
it. That array then travelled the whole training path as if it were pixels, so a
dataset imported from remote image files trained to completion and reported
success, having learnt from one opaque Python object per image. Nothing in the
run said otherwise: no exception, no warning, and a checkpoint at the end.

WHAT THIS IS NOT. It does not read remote sources, and it does not choose
between refusing them and reading them — that routing is a separate decision.
It removes a THIRD behaviour neither of those wants. A loud refusal is strictly
better than a trained model nobody can tell is worthless, and no reading of the
routing question prefers the silent mis-read, which is why this does not wait
on it.

The arms split in two: the mapping shapes that must now refuse by name, and
four controls for the things that must keep working — a plain array, a list and
a tuple, a string path, and the readable OME-Zarr region itself. Without those
controls the refusal is satisfied by rejecting every non-array source, which
would break every existing caller.

Plain pytest, no network, no GPU, no Ray. `_resolve_image` reaches only
`ngff_region`, `self._load_image_from_source` and numpy, so the arms drive the
REAL coroutine bound to a stub instance.
"""

from __future__ import annotations

import numpy as np
import pytest

import ngff_region

STORE = "https://example.invalid/data.zarr"


def _entry_cls():
    """The class `@bioengine.app` wrapped, which is where the methods live."""
    import entry

    return getattr(entry.EntryApp, "func_or_class", entry.EntryApp)


class _Replica:
    """Just enough replica for `_resolve_image`. Records what it was asked for."""

    def __init__(self) -> None:
        self.loaded: list = []

    async def _load_image_from_source(self, source):
        self.loaded.append(source)
        return np.zeros((4, 4), dtype=np.uint8)


async def _resolve(replica, source):
    """The REAL `_resolve_image`, bound to the stub."""
    return await getattr(_entry_cls(), "_resolve_image")(replica, source)


# --- the three mapping shapes that must refuse -----------------------------


@pytest.mark.asyncio
async def test_a_remote_files_source_is_refused_instead_of_mis_read():
    """THE defect. A `files`-kind record is one URL per channel, not an image.

    Before this, the record became a 0-d object array and training ran on it.
    """
    r = _Replica()
    source = {
        "kind": "files",
        "urls": [f"{STORE}/c0.tif", f"{STORE}/c1.tif"],
    }

    with pytest.raises(ngff_region.UnreadableTrainingSource) as e:
        await _resolve(r, source)

    assert e.value.code == ngff_region.REFUSED_SOURCE_NOT_READABLE
    assert r.loaded == [], (
        f"the mapping was sent to the string loader: {r.loaded}. It is not a "
        "path, so that would be a different wrong answer, not a refusal"
    )


@pytest.mark.asyncio
async def test_the_refusal_names_the_kind_and_says_nothing_was_trained():
    """An operator has to be able to act on it without reading the source.

    The kind is what tells them WHICH source they have to replace; "nothing was
    trained" is what stops them hunting for a partially trained checkpoint.
    """
    r = _Replica()

    with pytest.raises(ngff_region.UnreadableTrainingSource) as e:
        await _resolve(r, {"kind": "files", "urls": []})

    text = str(e.value)
    assert ngff_region.REFUSED_SOURCE_NOT_READABLE in text, text
    assert "files" in text, f"the refusal does not name the kind: {text}"
    assert "nothing was trained" in text.lower(), text
    assert e.value.kind == "files"


@pytest.mark.asyncio
async def test_an_ngff_record_with_no_store_root_is_refused_too():
    """The second mapping shape, and the one most likely to look fine.

    `is_region_source` needs BOTH `kind="ngff"` and a non-empty `store_root`, so
    a record whose store_root is missing or blank is NOT readable and used to
    fall through to `np.asarray` exactly like an unknown kind. The refusal says
    which half is wrong, because "ngff is unsupported" would be false and would
    send an operator to change the thing that is already right.
    """
    r = _Replica()
    for store_root in (None, "", "   "):
        source = {"kind": "ngff", "store_root": store_root, "region": {}}
        with pytest.raises(ngff_region.UnreadableTrainingSource) as e:
            await _resolve(r, source)
        text = str(e.value)
        assert "store_root" in text, f"store_root={store_root!r}: {text}"
        assert e.value.kind == "ngff"


@pytest.mark.asyncio
async def test_a_mapping_with_no_kind_at_all_is_refused():
    """The case a fallback is least entitled to guess at."""
    r = _Replica()

    with pytest.raises(ngff_region.UnreadableTrainingSource) as e:
        await _resolve(r, {"path": "somewhere", "shape": [4, 4]})

    assert e.value.kind == ""
    assert "no 'kind' field" in str(e.value), str(e.value)


@pytest.mark.asyncio
async def test_the_refusal_redacts_the_caller_text_it_quotes():
    """This module's standing rule: every message it raises is redacted.

    The refusal quotes exactly one caller-supplied string, the `kind`, so that
    is the one place it could republish a credential. It does not quote
    `store_root` — which is why the arm cannot be written with a credentialled
    store: a record with a usable store_root is a READABLE region and never
    reaches the refusal at all.

    The rule is worth keeping even though today's message is narrow. A store
    credential travels as the path segment `/t/<credential>/`, is deliberately
    kept out of the artifact, and a refusal message ends up in the session
    status document, which is served by an endpoint taking no caller context. A
    presigned URL expires there; a store credential does not. Anyone widening
    this message to quote more of the record inherits the redaction already
    wrapping it, and this arm is what tells them it is load-bearing.
    """
    r = _Replica()
    kind = f"files/t/s3cr3t-token/{STORE}"

    with pytest.raises(ngff_region.UnreadableTrainingSource) as e:
        await _resolve(r, {"kind": kind})

    assert "s3cr3t-token" not in str(e.value), str(e.value)
    assert ngff_region.CREDENTIAL_PLACEHOLDER in str(e.value), str(e.value)


# --- controls: everything that must keep working ---------------------------


@pytest.mark.asyncio
async def test_an_array_is_returned_unchanged():
    """MUST SURVIVE. The commonest caller passes pixels directly."""
    r = _Replica()
    img = np.arange(16, dtype=np.uint8).reshape(4, 4)

    out = await _resolve(r, img)

    assert out is img, "the array was copied or converted"


@pytest.mark.asyncio
async def test_a_list_and_a_tuple_of_numbers_still_resolve():
    """MUST SURVIVE, and it is why the refusal tests `Mapping` and not
    "anything that is not an array or a string".

    A nested list IS a legitimate array-like and `np.asarray` handles it
    correctly, so the fallback stays. Refusing every non-array source would pass
    every arm above and break callers that work today.
    """
    r = _Replica()

    from_list = await _resolve(r, [[1, 2], [3, 4]])
    from_tuple = await _resolve(r, ((1, 2), (3, 4)))

    for out in (from_list, from_tuple):
        assert isinstance(out, np.ndarray) and out.shape == (2, 2), out
        assert out.dtype != object, f"resolved to an object array: {out.dtype}"


@pytest.mark.asyncio
async def test_a_string_source_still_routes_to_the_loader():
    """MUST SURVIVE. A URL or an artifact path is the other ordinary caller."""
    r = _Replica()

    out = await _resolve(r, "datasets/x/img-001.tif")

    assert r.loaded == ["datasets/x/img-001.tif"], r.loaded
    assert out.shape == (4, 4)


@pytest.mark.asyncio
async def test_the_readable_ome_zarr_region_is_not_caught_by_the_refusal(monkeypatch):
    """MUST SURVIVE, and it is the control that matters most.

    The readable mapping goes through `ngff_region.read_region` BEFORE the
    refusal. If the refusal were placed above that branch, or if it tested
    "is a mapping" without the region check having run first, this is the arm
    that catches it — and the symptom would be that remote OME-Zarr training,
    which works today, stops.
    """
    r = _Replica()
    seen: list = []

    def _read_region(source, layout):
        seen.append(dict(source))
        return np.ones((4, 4), dtype=np.uint8)

    monkeypatch.setattr(ngff_region, "read_region", _read_region)
    source = {
        "kind": "ngff",
        "store_root": STORE,
        "region": {"x": 0, "y": 0, "width": 4, "height": 4},
    }

    out = await _resolve(r, source)

    assert len(seen) == 1, f"read_region was not reached: {seen}"
    assert out.shape == (4, 4) and out.dtype == np.uint8


# --- why this was invisible ------------------------------------------------


def test_numpy_turns_a_mapping_into_a_zero_d_object_array_rather_than_failing():
    """The mechanism, asserted rather than asserted ABOUT.

    Green on both sides of the fix, deliberately: it is not a regression test,
    it is the evidence that the old fallback could not have reported this. If
    `np.asarray({...})` raised, there would have been no defect to fix, and the
    whole premise of this file would be wrong. It is cheap and it makes the
    claim checkable by someone who does not already believe it.
    """
    arr = np.asarray({"kind": "files", "urls": ["a", "b"]})

    assert arr.ndim == 0, f"expected a 0-d array, got shape {arr.shape}"
    assert arr.dtype == object
    # And this is what made it travel: it has a shape, a dtype and a size, so
    # nothing downstream that merely checks those can tell it from an image.
    assert arr.size == 1
