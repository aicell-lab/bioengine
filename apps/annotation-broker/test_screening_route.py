"""The screening link end to end through the broker's own methods.

The capability's pure half is covered in ``test_screening_grant.py``. These are
the arms that only the route can answer, and they are mostly NEGATIVE, because
the whole value of a screening link is what it does NOT permit:

* a third image, not named in the link, is refused;
* another dataset's id is refused;
* the dataset LISTING never accepts a screening token at all;
* an expired link and a revoked link are refused DIFFERENTLY, which is the one
  thing the request asks for in so many words;
* minting needs `manager`, the same bar as changing who can see a dataset;
* the bearer token never reaches the stored document.

ONE THING THESE TESTS DELIBERATELY ESTABLISH ABOUT CLAUSE 1. "Listing the
dataset's images is refused" is true for a screening token because no listing
method accepts one -- asserted below by reading the signature rather than by
hoping. It is NOT a claim that a dataset's image list is otherwise secret: on a
PUBLIC dataset `get_dataset_index` already serves role `public` to an anonymous
visitor, and did so before screening existed. The screening token neither adds
nor removes that. What it adds is nothing, which is the point.

The fake artifact manager models staging rather than accepting every write, for
the reason recorded in ``test_save_after_commit.py``: a double that cannot
refuse cannot fail a test about where a write sits.
"""

from __future__ import annotations

import inspect
import time

import pytest

import broker_core as core
from test_broker_ngff import bk

ARTIFACT = "ws/ds"
OTHER_ARTIFACT = "ws/other"
LABEL = "l1"
IMAGES = ["img-001", "img-002", "img-003"]
GRANTED = ["img-001", "img-002"]
THIRD = "img-003"


class Am:
    def __init__(self):
        self.staged = True

    async def put_file(self, _artifact_id, file_path=None, **_kw):
        if isinstance(file_path, list):
            return {p: f"https://signed.invalid/put/{p}" for p in file_path}
        return f"https://signed.invalid/put/{file_path}"

    async def edit(self, artifact_id=None, stage=None, **_kw):
        if stage:
            self.staged = True

    async def get_file(self, artifact_id=None, file_path=None, stage=True, **_kw):
        return f"https://signed.invalid/read/{file_path}"


def _broker(monkeypatch, *, role="manager", user="u1", labels=None, metadata=None):
    """A broker whose only fakes are the store and the role lookup.

    `_authorise_image` -- the thing under test -- is NOT patched, and neither is
    any screening function. The role lookup is replaced because these tests are
    about the capability, not about role resolution, and it is replaced with
    something that can still REFUSE: patching it to always succeed would make
    every "minting needs manager" arm unfailable.

    `labels` is the dataset's label set. It defaults to the one label every
    other arm uses, and is overridable so a dataset with NO label can be built:
    that is a dataset an annotator cannot save into, and minting a link for one
    hands somebody a URL that fails at the end.

    `metadata` is the rest of the stored record, for the arms that care what a
    read of it hands back rather than only what it permits. It defaults to
    nothing, because every arm in this file is about permission and a record
    with an owner in it would only be scenery here.
    """
    b = bk.AnnotationBroker()
    am = Am()
    docs: dict = {}

    monkeypatch.setattr(b, "_canonical_id", lambda a: a)

    meta = dict(metadata) if metadata else {}
    meta["labels"] = [{"name": LABEL}] if labels is None else list(labels)

    def _metadata_or_raise(artifact_id):
        if artifact_id not in (ARTIFACT, OTHER_ARTIFACT):
            raise ValueError(f"Dataset '{artifact_id}' is not registered.")
        return meta

    def _require_role(context, artifact_id, minimum):
        _metadata_or_raise(artifact_id)
        if not core.role_at_least(role, minimum):
            raise PermissionError(
                f"User '{user}' has role '{role}' on '{artifact_id}'; "
                f"'{minimum}' or higher is required."
            )
        return meta, {"id": user, "email": f"{user}@example.org"}, role

    monkeypatch.setattr(b, "_metadata_or_raise", _metadata_or_raise)
    monkeypatch.setattr(b, "_require_role", _require_role)

    async def _image_manifest(_a, dims=None, require_stem=None):
        return {s: {"state": "local", "path": f"images/{s}.png"} for s in IMAGES}

    async def _image_entry(_a, stem):
        entries = await _image_manifest(_a)
        if stem not in entries:
            raise FileNotFoundError(f"Image '{stem}' is not in dataset '{_a}'.")
        return entries[stem]

    monkeypatch.setattr(b, "_image_manifest", _image_manifest)
    monkeypatch.setattr(b, "_image_entry", _image_entry)

    async def _read_json_file(_a, path, default=None):
        return docs.get((_a, path), default)

    async def _write_json_file(_a, path, data):
        if not am.staged:
            raise AssertionError("Artifact must be in staging mode.")
        docs[(_a, path)] = data

    monkeypatch.setattr(b, "_read_json_file", _read_json_file)
    monkeypatch.setattr(b, "_write_json_file", _write_json_file)
    monkeypatch.setattr(b, "_am", am)

    async def _ensure_staged(artifact_id, fn):
        return await fn()

    monkeypatch.setattr(b, "_ensure_staged", _ensure_staged)
    return b, docs


async def _mint(b, stems=None, **kw):
    return await bk.AnnotationBroker.mint_screening_link(
        b,
        artifact_id=ARTIFACT,
        image_stems=stems if stems is not None else GRANTED,
        context={"user": {"id": "u1"}},
        **kw,
    )


async def _image(b, stem, token, artifact_id=ARTIFACT):
    return await bk.AnnotationBroker.get_image_url(
        b,
        artifact_id=artifact_id,
        image_stem=stem,
        screening_token=token,
        context={"user": {"is_anonymous": True, "id": "http-anonymous"}},
    )


async def _save(b, stem, token, label=LABEL):
    return await bk.AnnotationBroker.get_save_urls(
        b,
        artifact_id=ARTIFACT,
        label=label,
        image_stem=stem,
        screening_token=token,
        context={"user": {"is_anonymous": True, "id": "http-anonymous"}},
    )


async def _finish(b, stem, token):
    return await bk.AnnotationBroker.mark_image_finished(
        b,
        artifact_id=ARTIFACT,
        image_stem=stem,
        screening_token=token,
        context={"user": {"is_anonymous": True, "id": "http-anonymous"}},
    )


async def _progress(b, screening_id):
    return await bk.AnnotationBroker.get_screening_progress(
        b,
        artifact_id=ARTIFACT,
        screening_id=screening_id,
        context={"user": {"id": "u1"}},
    )


async def _revoke(b, screening_id):
    return await bk.AnnotationBroker.revoke_screening_link(
        b,
        artifact_id=ARTIFACT,
        screening_id=screening_id,
        context={"user": {"id": "u1"}},
    )


# --- minting ---------------------------------------------------------------


@pytest.mark.asyncio
async def test_minting_returns_a_url_a_token_and_a_non_secret_handle(monkeypatch):
    b, _docs = _broker(monkeypatch)
    out = await _mint(b)
    assert out["token"] in out["url"]
    assert out["screening_id"] == core.screening_token_hash(out["token"])
    assert out["screening_id"] not in out["url"]
    assert out["image_stems"] == GRANTED
    assert out["annotator_id"].startswith(core.SCREENING_ANNOTATOR_PREFIX)


@pytest.mark.asyncio
async def test_the_token_never_reaches_the_stored_document(monkeypatch):
    b, docs = _broker(monkeypatch)
    out = await _mint(b)
    assert docs, "nothing was stored"
    blob = repr(docs)
    assert out["token"] not in blob
    assert out["screening_id"] in blob


@pytest.mark.asyncio
async def test_minting_needs_manager(monkeypatch):
    b, docs = _broker(monkeypatch, role="annotator")
    with pytest.raises(PermissionError):
        await _mint(b)
    assert not docs, "a refused mint still wrote a grant"


@pytest.mark.asyncio
async def test_minting_refuses_an_image_the_dataset_does_not_have(monkeypatch):
    b, docs = _broker(monkeypatch)
    with pytest.raises(ValueError) as e:
        await _mint(b, stems=["img-001", "nope"])
    assert "nope" in str(e.value)
    assert not docs, "a refused mint still wrote a grant"


@pytest.mark.asyncio
async def test_minting_refuses_an_empty_image_list(monkeypatch):
    b, docs = _broker(monkeypatch)
    with pytest.raises(ValueError):
        await _mint(b, stems=[])
    assert not docs


@pytest.mark.asyncio
async def test_minting_refuses_a_dataset_with_no_label(monkeypatch):
    """A link for a dataset with no label is a link that cannot save.

    Minting checks that every named image exists, for a reason the docstring
    states: a link naming an absent image would mint and then refuse the
    annotator, who cannot tell that from a bug. A dataset with no label is the
    SAME failure one step later -- the images are all there, the link opens, the
    annotator draws, and the save is refused. Refusing at mint time is the only
    moment anybody who can fix it is still holding the result.
    """
    b, docs = _broker(monkeypatch, labels=[])

    # CONTROL: the images are present, so nothing except the label set can be
    # what the refusal is about. Without this, a refusal from the existing
    # image check would read as this arm passing.
    known = await b._image_manifest(ARTIFACT)
    assert all(s in known for s in GRANTED), (
        "CONTROL: the fixture's images are missing, so a refusal below could be "
        f"the image check rather than the label check; manifest has {sorted(known)}"
    )

    with pytest.raises((ValueError, PermissionError)) as e:
        await _mint(b)
    assert core.SCREENING_REFUSED_NO_LABEL in str(e.value), (
        "minting a screening link for a dataset with NO label was refused "
        "without the stable code, so a page cannot tell this apart from any "
        f"other mint refusal: {e.value}"
    )
    assert not docs, "a refused mint still wrote a grant"


@pytest.mark.asyncio
async def test_the_no_label_refusal_has_a_sentence_a_page_can_show(monkeypatch):
    """The code is the contract, but the broker also carries the sentence.

    Every other screening refusal is in ``_SCREENING_REFUSAL_MESSAGES`` so a
    page need not invent its own wording. A new code that is not in that table
    returns None from ``screening_refusal_message`` and silently leaves the page
    with nothing to display, which is how a stable code ends up worse than the
    sentence it replaced.
    """
    msg = core.screening_refusal_message(core.SCREENING_REFUSED_NO_LABEL)
    assert isinstance(msg, str) and msg.strip(), (
        "the no-label code has no sentence in the refusal table, so a page that "
        f"branches on the code has nothing to show: {msg!r}"
    )
    assert (
        "label" in msg.lower()
    ), f"the sentence does not mention a label, so it does not say what to fix: {msg!r}"


@pytest.mark.asyncio
async def test_a_dataset_with_a_label_still_mints(monkeypatch):
    """MUST SURVIVE. The guard against a precondition that refuses everything.

    A fix that reads the label set wrongly -- or checks the wrong dataset --
    would refuse the ordinary case too, and every arm above that asserts a
    refusal would still be green. This is the one that notices.
    """
    b, docs = _broker(monkeypatch)
    out = await _mint(b)
    assert out["token"] in out["url"]
    assert docs, "an accepted mint wrote no grant"


@pytest.mark.asyncio
async def test_an_unknown_label_refusal_carries_a_stable_code(monkeypatch):
    """The refusal an annotator actually hits, once a bad link exists.

    This is the end state the arm above prevents, and it is reachable another
    way: the dataset HAS labels and the page asks for one it does not have. The
    refusal is correct; what it lacks is a code, so a page cannot distinguish
    "you picked a label that is gone" from any other save failure and shows the
    raw sentence.
    """
    b, _docs = _broker(monkeypatch)
    out = await _mint(b)
    with pytest.raises(ValueError) as e:
        await _save(b, GRANTED[0], out["token"], label="not-a-label")
    text = str(e.value)
    # CONTROL: this is the LABEL refusal and not some earlier one.
    assert "not-a-label" in text, (
        f"CONTROL: the refusal does not name the label asked for, so it is "
        f"probably not the label check: {text}"
    )
    assert core.REFUSED_UNKNOWN_LABEL in text, (
        "the unknown-label refusal carries no stable code, so a page can only "
        f"match its sentence: {text}"
    )


@pytest.mark.asyncio
async def test_an_over_long_lifetime_is_capped_and_says_so(monkeypatch):
    b, _docs = _broker(monkeypatch)
    out = await _mint(b, ttl_hours=24 * 365)
    assert out["capped"] is True
    # The remaining LIFETIME is the cap, so compare against now -- not against
    # the cap, which leaves `now` behind and passes for any expiry at all.
    remaining = out["expires_at"] - time.time()
    assert abs(remaining - core.SCREENING_GRANT_MAX_TTL_S) < 10, remaining


# --- clause 1: the two images, and not a third --------------------------


@pytest.mark.asyncio
async def test_a_granted_image_is_readable_with_the_token(monkeypatch):
    b, _docs = _broker(monkeypatch)
    out = await _mint(b)
    for stem in GRANTED:
        res = await _image(b, stem, out["token"])
        assert res["stem"] == stem


@pytest.mark.asyncio
async def test_a_third_image_is_refused_and_says_why(monkeypatch):
    b, _docs = _broker(monkeypatch)
    out = await _mint(b)
    with pytest.raises(PermissionError) as e:
        await _image(b, THIRD, out["token"])
    assert core.SCREENING_REFUSED_OUT_OF_SCOPE in str(e.value)


@pytest.mark.asyncio
async def test_another_dataset_is_refused_as_the_wrong_dataset(monkeypatch):
    """The dataset check refuses a grant that NAMES a different dataset.

    This arm has to build the one state the live route cannot reach, and that
    is the whole reason it is written this way. The grant document is read from
    the dataset being asked about, so pointing a dataset-A token at dataset B
    normally finds NO document and is refused as `unknown` -- see the arm
    below, which pins that. `unknown` is a fine answer and arguably the better
    one (it says nothing about whether the token exists elsewhere), but it
    exercises the LOOKUP, not the dataset comparison.

    So this copies the grant into the other dataset's store. Now the document
    IS found there and the only thing left to refuse on is the `artifact_id`
    the document itself names, which is what `screening_grant_refusal` is being
    asked about. The assertion is strict in BOTH directions: `wrong_dataset`
    must be present and `unknown` must be absent, so the arm cannot pass by
    falling back to a missing file.
    """
    b, docs = _broker(monkeypatch)
    out = await _mint(b)
    grant_path = core.screening_grant_path(out["token"])
    assert grant_path, "the token must have a well-formed grant path"
    stored = docs.get((ARTIFACT, grant_path))
    assert stored is not None, "minting must have written a grant for ARTIFACT"
    docs[(OTHER_ARTIFACT, grant_path)] = dict(stored)

    with pytest.raises(PermissionError) as e:
        await _image(b, "img-001", out["token"], artifact_id=OTHER_ARTIFACT)
    msg = str(e.value)
    assert core.SCREENING_REFUSED_WRONG_DATASET in msg, msg
    assert core.SCREENING_REFUSED_UNKNOWN not in msg, msg


@pytest.mark.asyncio
async def test_another_dataset_with_no_grant_of_its_own_is_refused_as_unknown(
    monkeypatch,
):
    """The LIVE shape of cross-dataset reuse, pinned as `unknown`.

    Measured against a real broker on a live worker: a token minted for one
    dataset, presented against another, is refused `screening_unknown` rather
    than `screening_wrong_dataset`, because grants live under the dataset they
    were minted for and there is simply no document to find. This arm exists so
    that behaviour is a decision on the record instead of an accident, and so
    that the arm above cannot quietly become the only cross-dataset coverage.
    """
    b, docs = _broker(monkeypatch)
    out = await _mint(b)
    grant_path = core.screening_grant_path(out["token"])
    assert (OTHER_ARTIFACT, grant_path) not in docs

    with pytest.raises(PermissionError) as e:
        await _image(b, "img-001", out["token"], artifact_id=OTHER_ARTIFACT)
    assert core.SCREENING_REFUSED_UNKNOWN in str(e.value), str(e.value)


@pytest.mark.asyncio
async def test_a_made_up_token_is_refused_as_unknown(monkeypatch):
    b, _docs = _broker(monkeypatch)
    await _mint(b)
    with pytest.raises(PermissionError) as e:
        await _image(b, "img-001", core.new_screening_token())
    assert core.SCREENING_REFUSED_UNKNOWN in str(e.value)


@pytest.mark.asyncio
async def test_a_malformed_token_is_refused_as_unknown_not_as_a_shape_error(
    monkeypatch,
):
    """A holder must not learn from the refusal whether the shape was right."""
    b, _docs = _broker(monkeypatch)
    await _mint(b)
    with pytest.raises(PermissionError) as e:
        await _image(b, "img-001", "much-too-short")
    assert core.SCREENING_REFUSED_UNKNOWN in str(e.value)


@pytest.mark.asyncio
async def test_no_listing_method_accepts_a_screening_token(monkeypatch):
    """Clause 1's other half, asserted on the signature rather than hoped for.

    This is the allow-list, mechanically: if somebody later adds a screening
    token to a listing method, this fails.
    """
    for name in (
        "get_dataset_index",
        "list_my_datasets",
        "list_public_datasets",
        "sync_image_manifest",
        "get_training_urls",
    ):
        fn = getattr(bk.AnnotationBroker, name)
        params = inspect.signature(fn).parameters
        assert "screening_token" not in params, name


@pytest.mark.asyncio
async def test_a_screening_token_cannot_change_the_label_set_or_sharing(monkeypatch):
    """The methods that mutate a dataset's shape take no token either."""
    for name in (
        "create_label",
        "delete_label",
        "update_sharing",
        "set_role",
        "remove_user",
        "set_public",
        "register_dataset",
        "delete_dataset_record",
        "mint_screening_link",
        "revoke_screening_link",
        "get_screening_progress",
    ):
        fn = getattr(bk.AnnotationBroker, name)
        assert "screening_token" not in inspect.signature(fn).parameters, name


# --- writing, and whose name it goes under ---------------------------------


@pytest.mark.asyncio
async def test_a_granted_image_can_be_annotated_through_the_link(monkeypatch):
    b, _docs = _broker(monkeypatch)
    out = await _mint(b)
    res = await _save(b, "img-001", out["token"])
    assert res["png_put_url"] and res["geojson_put_url"]


@pytest.mark.asyncio
async def test_the_annotation_is_attributed_to_the_links_own_identity(monkeypatch):
    """Not to nobody, and not to a real person."""
    b, _docs = _broker(monkeypatch)
    out = await _mint(b)
    res = await _save(b, "img-001", out["token"])
    folder = core.sanitize_user_id(out["annotator_id"])
    assert folder in res["png_put_url"]
    assert "user-None" not in res["png_put_url"]
    assert "user-anonymous" not in res["png_put_url"]
    assert "user-u1" not in res["png_put_url"]


@pytest.mark.asyncio
async def test_a_third_image_cannot_be_annotated(monkeypatch):
    b, _docs = _broker(monkeypatch)
    out = await _mint(b)
    with pytest.raises(PermissionError) as e:
        await _save(b, THIRD, out["token"])
    assert core.SCREENING_REFUSED_OUT_OF_SCOPE in str(e.value)


@pytest.mark.asyncio
async def test_without_a_token_an_anonymous_caller_is_still_refused(monkeypatch):
    """The existing rule is untouched: identity-less callers cannot annotate."""
    b, _docs = _broker(monkeypatch, role="none")
    with pytest.raises(PermissionError):
        await _save(b, "img-001", None)


# --- clause 2: 2 of 2 finished --------------------------------------------


@pytest.mark.asyncio
async def test_progress_starts_at_none_finished(monkeypatch):
    b, _docs = _broker(monkeypatch)
    out = await _mint(b)
    p = await _progress(b, out["screening_id"])
    assert (p["total"], p["finished"], p["complete"]) == (2, 0, False)
    assert p["pending"] == GRANTED
    assert p["usable"] is True


@pytest.mark.asyncio
async def test_finishing_both_images_reports_two_of_two(monkeypatch):
    b, _docs = _broker(monkeypatch)
    out = await _mint(b)
    for stem in GRANTED:
        await _finish(b, stem, out["token"])
    p = await _progress(b, out["screening_id"])
    assert (p["total"], p["finished"], p["complete"]) == (2, 2, True)
    assert p["pending"] == []
    assert sorted(p["finished_at"]) == GRANTED


@pytest.mark.asyncio
async def test_finishing_one_image_reports_one_of_two(monkeypatch):
    b, _docs = _broker(monkeypatch)
    out = await _mint(b)
    await _finish(b, "img-001", out["token"])
    p = await _progress(b, out["screening_id"])
    assert (p["finished"], p["complete"]) == (1, False)
    assert p["pending"] == ["img-002"]


@pytest.mark.asyncio
async def test_a_third_image_cannot_be_marked_finished(monkeypatch):
    b, _docs = _broker(monkeypatch)
    out = await _mint(b)
    with pytest.raises(PermissionError) as e:
        await _finish(b, THIRD, out["token"])
    assert core.SCREENING_REFUSED_OUT_OF_SCOPE in str(e.value)


@pytest.mark.asyncio
async def test_another_screenings_finished_image_does_not_count(monkeypatch):
    """Two links over overlapping images must not credit each other's work."""
    b, _docs = _broker(monkeypatch)
    one = await _mint(b, stems=["img-001", "img-002"])
    two = await _mint(b, stems=["img-001", "img-003"])
    await _finish(b, "img-001", one["token"])

    p_two = await _progress(b, two["screening_id"])
    assert p_two["finished"] == 0, "the other link's work was credited"
    p_one = await _progress(b, one["screening_id"])
    assert p_one["finished"] == 1


@pytest.mark.asyncio
async def test_progress_needs_manager(monkeypatch):
    b, _docs = _broker(monkeypatch)
    out = await _mint(b)
    b2, _ = _broker(monkeypatch, role="annotator")
    # the grant lives in b's store, so use b's own doc store via a manager mint
    with pytest.raises(PermissionError):
        await bk.AnnotationBroker.get_screening_progress(
            b2,
            artifact_id=ARTIFACT,
            screening_id=out["screening_id"],
            context={"user": {"id": "u2"}},
        )


@pytest.mark.asyncio
async def test_progress_refuses_an_unknown_screening_id(monkeypatch):
    b, _docs = _broker(monkeypatch)
    with pytest.raises(FileNotFoundError):
        await _progress(b, "a" * 64)


@pytest.mark.asyncio
async def test_progress_refuses_a_screening_id_that_is_not_one(monkeypatch):
    b, _docs = _broker(monkeypatch)
    with pytest.raises(ValueError):
        await _progress(b, "../manifest")


# --- clause 3: expired and revoked are DIFFERENT answers -------------------


@pytest.mark.asyncio
async def test_an_expired_link_is_refused_as_expired(monkeypatch):
    b, docs = _broker(monkeypatch)
    out = await _mint(b, ttl_hours=1)
    # Age the grant by rewriting its own recorded expiry, which is the only
    # thing the check reads. No clock is patched, so nothing else shifts.
    path = core.screening_grant_path(out["token"])
    docs[(ARTIFACT, path)]["expires_at"] = 1.0
    with pytest.raises(PermissionError) as e:
        await _image(b, "img-001", out["token"])
    msg = str(e.value)
    assert core.SCREENING_REFUSED_EXPIRED in msg
    assert core.SCREENING_REFUSED_REVOKED not in msg


@pytest.mark.asyncio
async def test_a_revoked_link_is_refused_as_revoked(monkeypatch):
    b, _docs = _broker(monkeypatch)
    out = await _mint(b)
    res = await _revoke(b, out["screening_id"])
    assert res["already_revoked"] is False
    with pytest.raises(PermissionError) as e:
        await _image(b, "img-001", out["token"])
    msg = str(e.value)
    assert core.SCREENING_REFUSED_REVOKED in msg
    assert core.SCREENING_REFUSED_EXPIRED not in msg


@pytest.mark.asyncio
async def test_the_two_refusals_do_not_read_the_same(monkeypatch):
    """Clause 3 in one assertion: the holder can tell which happened."""
    b, docs = _broker(monkeypatch)
    expired = await _mint(b, stems=["img-001"])
    docs[(ARTIFACT, core.screening_grant_path(expired["token"]))]["expires_at"] = 1.0
    revoked = await _mint(b, stems=["img-001"])
    await _revoke(b, revoked["screening_id"])

    msgs = []
    for out in (expired, revoked):
        with pytest.raises(PermissionError) as e:
            await _image(b, "img-001", out["token"])
        msgs.append(str(e.value))
    assert msgs[0] != msgs[1]
    assert core.SCREENING_REFUSED_EXPIRED in msgs[0]
    assert core.SCREENING_REFUSED_REVOKED in msgs[1]


@pytest.mark.asyncio
async def test_a_revoked_link_cannot_annotate_or_finish(monkeypatch):
    b, _docs = _broker(monkeypatch)
    out = await _mint(b)
    await _revoke(b, out["screening_id"])
    for call in (_save, _finish):
        with pytest.raises(PermissionError) as e:
            await call(b, "img-001", out["token"])
        assert core.SCREENING_REFUSED_REVOKED in str(e.value)


@pytest.mark.asyncio
async def test_revoking_is_idempotent_and_keeps_the_first_instant(monkeypatch):
    b, _docs = _broker(monkeypatch)
    out = await _mint(b)
    first = await _revoke(b, out["screening_id"])
    second = await _revoke(b, out["screening_id"])
    assert second["already_revoked"] is True
    assert second["revoked_at"] == first["revoked_at"]


@pytest.mark.asyncio
async def test_revoking_needs_manager(monkeypatch):
    b, _docs = _broker(monkeypatch)
    out = await _mint(b)
    b2, _ = _broker(monkeypatch, role="annotator")
    with pytest.raises(PermissionError):
        await bk.AnnotationBroker.revoke_screening_link(
            b2,
            artifact_id=ARTIFACT,
            screening_id=out["screening_id"],
            context={"user": {"id": "u2"}},
        )


@pytest.mark.asyncio
async def test_revoking_refuses_an_unknown_link(monkeypatch):
    b, _docs = _broker(monkeypatch)
    with pytest.raises(FileNotFoundError):
        await _revoke(b, "b" * 64)


@pytest.mark.asyncio
async def test_revoking_does_not_remove_the_grant(monkeypatch):
    """A tombstone, so 'revoked' stays distinguishable from 'never existed'."""
    b, docs = _broker(monkeypatch)
    out = await _mint(b)
    path = core.screening_grant_path(out["token"])
    await _revoke(b, out["screening_id"])
    assert (ARTIFACT, path) in docs
    assert docs[(ARTIFACT, path)]["revoked_at"] is not None


@pytest.mark.asyncio
async def test_progress_still_answers_after_revocation(monkeypatch):
    """The agent must still be able to see what was done before it withdrew."""
    b, _docs = _broker(monkeypatch)
    out = await _mint(b)
    await _finish(b, "img-001", out["token"])
    await _revoke(b, out["screening_id"])
    p = await _progress(b, out["screening_id"])
    assert p["finished"] == 1
    assert p["usable"] is False
    assert p["revoked_at"] is not None


@pytest.mark.asyncio
async def test_a_link_that_is_both_revoked_and_expired_reports_revoked(monkeypatch):
    """The precedence, through the route rather than only in the core.

    Measured as a gap: swapping the two checks in `screening_grant_refusal`
    reddened exactly ONE case, the core one, because every other arm pairs an
    expired-but-not-revoked grant with a revoked-but-not-expired one and so
    cannot see the order at all. This is the arm that can.
    """
    b, docs = _broker(monkeypatch)
    out = await _mint(b, stems=["img-001"])
    await _revoke(b, out["screening_id"])
    docs[(ARTIFACT, core.screening_grant_path(out["token"]))]["expires_at"] = 1.0

    with pytest.raises(PermissionError) as e:
        await _image(b, "img-001", out["token"])
    msg = str(e.value)
    assert core.SCREENING_REFUSED_REVOKED in msg, msg
    assert core.SCREENING_REFUSED_EXPIRED not in msg, msg
