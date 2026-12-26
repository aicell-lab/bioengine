"""A structured image source training cannot read must be REFUSED, not guessed at.

An image source arrives at `_resolve_image` as an array, a string, or a mapping
describing where the pixels live. One mapping is readable — an OME-Zarr region,
recognised by shape — and every other mapping fell through to `np.asarray`.

**`np.asarray` does not fail on a dict.** It returns a 0-d object array wrapping
it, so resolution reported success for a source it had not read. The run then
failed FOUR LAYERS LOWER, in image normalisation, with a numpy type error naming
`dict` and nothing about a source, a kind, a URL or a channel.

So the cost of this is a MISATTRIBUTED FAILURE, not a wrongly trained model —
on the built-in trainers the run does die, and that is measured, not assumed.
Whoever reads that traceback is sent to look at image normalisation for a fault
lying entirely in which dataset they chose. For an EXTERNAL trainer not even
that much is established: `prepare_data` is delegated to the trainer's own
service, so the 0-d object array is serialised over RPC to third-party code and
this app's normalisation may never run. That is the second reason to refuse at
RESOLUTION, where the kind is still visible.

WHAT THIS IS NOT. It does not read remote sources, and it does not choose
between refusing them and reading them — that routing is a separate decision.
It removes a THIRD behaviour neither of those wants: an error that blames the
wrong layer. No reading of the routing question prefers it, which is why this
does not wait on the routing.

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

from collections.abc import Mapping
from types import MappingProxyType

import numpy as np
import pytest

import ngff_region

STORE = "https://example.invalid/data.zarr"


def _entry_cls():
    """The class `@bioengine.app` wrapped, which is where the methods live."""
    import entry

    return getattr(entry.EntryApp, "func_or_class", entry.EntryApp)


def _method(name):
    """A real method off the class, unwrapped past `@bioengine.method`."""
    attr = getattr(_entry_cls(), name)
    return getattr(attr, "__func__", attr)


class _Replica:
    """Just enough replica for `_resolve_image`. Records what it was asked for."""

    def __init__(self) -> None:
        self.loaded: list = []

    async def _load_image_from_source(self, source, volume=False):
        self.loaded.append(source)
        return np.zeros((4, 4), dtype=np.uint8)


class _PreflightReplica(_Replica):
    """A replica that can run the REAL preflight over the REAL `_resolve_image`.

    The existing preflight tests stub `_resolve_image` itself, which is right
    for what they assert and useless here: stubbing the thing under test would
    make these arms green whatever the resolver does. So this one keeps the
    real resolver and stubs only its two neighbours — the string loader and the
    label resolver — plus staging, which must never be reached by a refused
    pair.
    """

    def __init__(self) -> None:
        super().__init__()
        self.images: dict = {}
        self.labels: dict = {}
        self.staged: list = []

    async def _resolve_image(self, source):
        """The REAL resolver, bound here rather than stubbed.

        Without this the preflight dies with `no attribute '_resolve_image'`
        and the arms below go red having exercised nothing -- which is how the
        first draft of them failed, and it reads exactly like a real failure.
        """
        return await _resolve(self, source)

    async def _load_image_from_source(self, source, volume=False):
        self.loaded.append(source)
        if source in self.images:
            return self.images[source]
        raise FileNotFoundError(f"no such source: {source}")

    async def _resolve_label_array(self, source, shape):
        if source in self.labels:
            return self.labels[source]
        return _readable_pair()[1]

    async def _save_npy_to_temp(self, arr):
        self.staged.append(np.asarray(arr))
        return f"https://temp.invalid/staged-{len(self.staged)}.npy"


def _readable_pair(h=8, w=8):
    """An image and a 2-D integer label map with foreground, so a GOOD pair
    passes the preflight's own checks and the refusal is the only failure."""
    img = np.zeros((h, w), dtype=np.uint8)
    lbl = np.zeros((h, w), dtype=np.uint16)
    lbl[1:4, 1:4] = 1
    lbl[5:7, 5:7] = 2
    return img, lbl


async def _resolve(replica, source):
    """The REAL `_resolve_image`, bound to the stub."""
    return await getattr(_entry_cls(), "_resolve_image")(replica, source)


async def _preflight(replica, **kwargs):
    """The REAL `preflight_training_dataset`, bound to the stub."""
    return await _method("preflight_training_dataset")(replica, **kwargs)


# --- the three mapping shapes that must refuse -----------------------------


@pytest.mark.asyncio
async def test_a_remote_files_source_is_refused_instead_of_mis_read():
    """THE defect. A `files`-kind record is one URL per channel, not an image.

    Before this, the record became a 0-d object array, resolution reported
    success, and the run died further down naming `dict`.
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


@pytest.mark.asyncio
async def test_a_second_unknown_kind_is_named_just_the_same():
    """A kind nobody has implemented, and not the one the defect was found on.

    Written because the rest of the mapping arms happen to name `files`, `ngff`
    or no kind at all, so a refusal that hard-coded the two known strings would
    satisfy every one of them. This one carries a kind the app has never heard
    of and still has to be told what it was.
    """
    r = _Replica()

    with pytest.raises(ngff_region.UnreadableTrainingSource) as e:
        await _resolve(r, {"kind": "zarr-v9", "where": "elsewhere"})

    assert e.value.kind == "zarr-v9"
    assert "zarr-v9" in str(e.value), str(e.value)
    assert r.loaded == [], r.loaded


@pytest.mark.asyncio
async def test_a_files_source_says_why_it_cannot_be_read():
    """The clause asks the refusal to NAME multi-file assembly as the reason.

    Without this the message says only "training cannot read" it, which does
    not distinguish "this kind is not implemented yet" from "this record is
    malformed" — and those call for opposite actions from whoever reads it. The
    explanation used to live in a docstring, where no operator sees it.
    """
    r = _Replica()

    with pytest.raises(ngff_region.UnreadableTrainingSource) as e:
        await _resolve(r, {"kind": "files", "urls": [f"{STORE}/c0.tif"]})

    text = str(e.value)
    assert "channel" in text, f"the refusal does not say what a files source is: {text}"
    assert "not implemented" in text, text


@pytest.mark.asyncio
async def test_a_mapping_that_is_not_a_dict_still_gets_its_kind_named():
    """`_resolve_image` refuses any `Mapping`, so the message must read any
    `Mapping` too.

    These were two different types for one revision: the refusal was raised for
    a `Mapping` and the kind was read out of a `dict`, so a non-dict Mapping
    carrying a perfectly good kind was reported as having "no 'kind' field" —
    the by-name promise failing in the one case where naming it is all the
    caller has. A read-only proxy is the Mapping most likely to turn up for
    real, since that is what a frozen record looks like.
    """
    r = _Replica()
    source = MappingProxyType({"kind": "zarr-v9"})

    assert isinstance(source, Mapping) and not isinstance(source, dict)

    with pytest.raises(ngff_region.UnreadableTrainingSource) as e:
        await _resolve(r, source)

    assert e.value.kind == "zarr-v9", f"kind lost for a non-dict Mapping: {e.value!r}"
    assert "no 'kind' field" not in str(e.value), str(e.value)


# --- what a CALLER sees, which is the clause the helper arms cannot reach ---


@pytest.mark.asyncio
async def test_the_preflight_reports_the_refusal_against_the_pair_it_belongs_to():
    """DRIVEN THROUGH `preflight_training_dataset`, not through the helper.

    Every arm above calls `_resolve_image`. That is where the fix is, but it is
    not where anyone meets it: a refusal raised inside a background task could
    still reach a caller as a generic run failure, and then naming the kind
    would have bought nothing. The preflight is the route a caller uses to vet
    a dataset BEFORE committing to a run, so this is the arm that shows the
    name actually arrives.

    It also pins the batch contract: one unreadable source must not sink the
    other pair, because a dataset mixing readable and structured sources is
    exactly what the import route produces.
    """
    r = _PreflightReplica()
    good, label = _readable_pair()
    r.images["ok.tif"] = good
    unreadable = {"kind": "files", "urls": [f"{STORE}/c0.tif"]}

    result = await _preflight(
        r,
        train_images=["ok.tif", unreadable],
        train_labels=["lbl", "lbl"],
    )

    assert result["ok"] is False, result
    assert result["train_pair_ok"] == 1, result
    bad = [p for p in result["pairs"] if not p["ok"]]
    assert len(bad) == 1, result["pairs"]
    assert bad[0]["index"] == 1, bad[0]
    error = bad[0]["error"]
    # The TEXT assertions come first on purpose. They are about what the caller
    # is told, so they fail on unfixed code with that text in the message --
    # where naming the module constant first would fail on the symbol being
    # absent, before anything about the report had been examined.
    assert "files" in error, f"the caller is not told which kind: {error}"
    assert "channel" in error, f"the caller is not told why it cannot be read: {error}"
    assert ngff_region.REFUSED_SOURCE_NOT_READABLE in error, error


@pytest.mark.asyncio
async def test_the_preflight_report_does_not_republish_a_store_credential():
    """The report echoes the source it was given, so it is a second exit.

    BEYOND THE THREE CLAUSES, and found by writing the clause-2 arm above
    rather than by reasoning: the per-pair item sets `image` from the source
    itself, which for a structured source stringifies the whole record. So the
    refusal's own message was redacted while the credential sat one field away
    in the same returned dict. Measured before the fix, the item carried
    `store_root` with the token intact.

    It is NOT specific to the refusal — the same item is built before the
    resolver runs, so any pair that fails for any reason republished it. That
    is why the arm asserts on the whole item rather than on the error text, and
    why the source here is a credentialled OME-Zarr record: that is the shape a
    real credential arrives in, and `kind` — the only field the refusal quotes
    — would be an invented place to find one.
    """
    r = _PreflightReplica()
    _good, label = _readable_pair()
    r.labels["lbl"] = label
    credentialled = {
        "kind": "ngff",
        "store_root": f"https://store.invalid/t/s3cr3t-token/data.zarr",
    }

    result = await _preflight(r, train_images=[credentialled], train_labels=["lbl"])

    item = result["pairs"][0]
    assert item["ok"] is False, item
    blob = repr(item)
    assert "s3cr3t-token" not in blob, f"the report republished a credential: {blob}"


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


# --- the arm that is RED for a BEHAVIOURAL reason --------------------------


@pytest.mark.asyncio
async def test_resolution_never_reports_success_for_a_source_it_did_not_read():
    """Deliberately written so that UNFIXED code fails it on BEHAVIOUR.

    Every `pytest.raises(ngff_region.UnreadableTrainingSource)` arm above is
    red on unfixed code for a reason that has nothing to do with
    `_resolve_image`: the symbol does not exist there, so the failure happens
    while pytest evaluates the `raises` argument, before the code under test
    runs at all. That satisfies "red before the fix" to the letter and proves
    nothing about behaviour — the same red would appear if the fix were a bare
    `class UnreadableTrainingSource` and no check.

    This arm never names the new symbol unless an exception actually
    propagates. On unfixed code nothing raises, the `except` clause is never
    evaluated, and the assertion below fails saying resolution handed back a
    0-d object array. That is a statement about what the resolver DID.
    """
    r = _Replica()
    refused = False

    try:
        out = await _resolve(r, {"kind": "files", "urls": [f"{STORE}/c0.tif"]})
    except ngff_region.UnreadableTrainingSource:
        refused = True
        out = None

    if not refused:
        assert not (
            isinstance(out, np.ndarray) and out.dtype == object and out.ndim == 0
        ), (
            "resolution returned a 0-d object array wrapping the source record: "
            f"{out!r}. Nothing was read, but the caller was told it succeeded, "
            "and the run dies four layers lower naming only 'dict'."
        )
        assert False, f"a mapping source resolved to {out!r} instead of refusing"


# --- why this was invisible ------------------------------------------------


def test_numpy_turns_a_mapping_into_a_zero_d_object_array_rather_than_failing():
    """The mechanism, asserted rather than asserted ABOUT.

    Green on both sides of the fix, deliberately: it is not a regression test,
    it is the evidence that the old fallback could not have reported this AT
    RESOLUTION. If `np.asarray({...})` raised, resolution would already have
    named the source and there would be nothing here to fix, so the premise of
    this whole file turns on numpy's behaviour and is worth pinning rather than
    asserting in a comment.

    It does NOT claim nothing downstream raises — something does, in image
    normalisation, four layers lower and naming only `dict`. What it pins is
    why that happens: the object leaves here looking enough like an array to
    get that far.
    """
    arr = np.asarray({"kind": "files", "urls": ["a", "b"]})

    assert arr.ndim == 0, f"expected a 0-d array, got shape {arr.shape}"
    assert arr.dtype == object
    # And this is why it travels past resolution: it has a shape, a dtype and a
    # size, so nothing that merely checks those can tell it from an image. The
    # layer that does finally object is the one that tries to do ARITHMETIC on
    # it, which is both far away and unable to say what was really wrong.
    assert arr.size == 1
