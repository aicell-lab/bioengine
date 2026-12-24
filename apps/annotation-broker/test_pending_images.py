"""Images that wait in a mounted folder: who sees them, who can ask for them,
and what a page is asked to upload. Also the default colour of a label.

The role tests go through the real `_require_role` and a real record on disk,
because who is told a file name is the point of them.
"""

from __future__ import annotations

import json

import pytest

import broker_core as core
import pending_images as pi
from test_broker_ngff import bk

DS = "bioimage-io/ds"
PAGE, PAGE_2 = "page-00001", "page-00002"
OWNER = {"id": "github|1", "email": "owner@example.org"}
MANAGER = {"id": "github|2", "email": "m@example.org"}
ANNOTATOR = {"id": "github|3", "email": "a@example.org"}
STRANGER = {"id": "github|9", "email": "s@example.org"}
ANONYMOUS = {"id": "http-anonymous", "is_anonymous": True}


# ── the list itself ──────────────────────────────────────────────────────────


@pytest.fixture
def p():
    return pi.PendingImages()


def test_a_page_is_told_ONLY_names_it_has_listed(p):
    p.sync(DS, "u1", PAGE, ["a", "b"], 0)
    p.sync(DS, "u2", PAGE_2, ["c"], 0)
    for name in ("b", "c"):
        assert p.request(DS, "x", name, 1) is True
    with pytest.raises(ValueError, match=pi.REFUSED_NOT_WAITING):
        p.request(DS, "x", "secret", 1)
    assert p.requested_of(DS, "u1", PAGE, 2) == ["b"]
    assert p.requested_of(DS, "u2", PAGE_2, 2) == ["c"]


def test_a_name_held_by_two_pages_is_asked_of_ONE_and_moves_on_when_it_leaves(p):
    p.sync(DS, "u1", PAGE, ["a"], 0)
    p.sync(DS, "u2", PAGE_2, ["a"], 0)
    p.request(DS, "x", "a", 1)
    told = [p.requested_of(DS, "u1", PAGE, 1), p.requested_of(DS, "u2", PAGE_2, 1)]
    assert sorted(told) == [[], ["a"]]
    p.sync(DS, "u1", PAGE, [], 2)
    assert p.requested_of(DS, "u2", PAGE_2, 2) == ["a"]


def test_online_ENDS_two_minutes_after_the_last_call_and_the_name_STAYS(p):
    p.sync(DS, "u1", PAGE, ["a"], 0)
    assert p.sync(DS, "u1", PAGE, None, 50) is False
    assert p.listed(DS, [], 170) == {"a": True}
    assert p.listed(DS, [], 171) == {"a": False}
    assert p.request(DS, "x", "a", 171) is False
    assert p.open_requests(DS, 171) == [], "a request nobody can answer was kept"
    assert p.listed(DS, [], 50 + pi.FORGET_S + 1) == {}


def test_a_page_the_broker_does_not_know_is_asked_to_send_its_list_AGAIN(p):
    assert p.sync(DS, "u1", PAGE, None, 0) is True
    assert p.sync(DS, "u1", PAGE, ["a"], 1) is False
    assert p.sync(DS, "u1", PAGE, None, 2) is False


@pytest.mark.parametrize(
    "bad", ["short", "a" * 65, "page/00001", "page-00001\n", 7, None]
)
def test_a_page_id_of_another_form_is_refused(p, bad):
    with pytest.raises(ValueError, match="provider_id"):
        p.sync(DS, "u1", bad, ["a"], 0)


def test_somebody_else_cannot_END_or_REPLACE_a_list_by_using_its_id(p):
    p.sync(DS, "u1", PAGE, ["a"], 0)
    p.sync(DS, "u2", PAGE, [], 1)
    p.sync(DS, "u2", PAGE, ["z"], 1)
    assert p.listed(DS, [], 2) == {"a": True, "z": True}


def test_an_UPLOADED_image_is_no_longer_waiting_and_ends_its_request(p):
    p.sync(DS, "u1", PAGE, ["a", "b"], 0)
    p.request(DS, "x", "a", 0)
    assert p.listed(DS, ["a"], 1) == {"b": True}
    p.arrived(DS, ["a"])
    assert p.requested_of(DS, "u1", PAGE, 1) == []


def test_a_request_ENDS_after_two_minutes_unless_it_is_asked_again(p):
    p.sync(DS, "u1", PAGE, ["a", "b"], 0)
    p.request(DS, "x", "a", 0)
    p.request(DS, "x", "b", 0)
    for t in (50, 100, 125):
        p.sync(DS, "u1", PAGE, None, t)
        if t == 100:
            p.request(DS, "x", "b", t)
    assert p.requested_of(DS, "u1", PAGE, 125) == ["b"]


def test_asking_again_keeps_the_PLACE_in_the_queue(p):
    p.sync(DS, "u1", PAGE, ["a", "b"], 0)
    p.request(DS, "x", "b", 0)
    p.request(DS, "y", "a", 5)
    p.request(DS, "x", "b", 9)
    assert p.requested_of(DS, "u1", PAGE, 10) == ["b", "a"]


def test_one_user_cannot_queue_WITHOUT_LIMIT_and_others_still_can(p):
    names = [f"i{n}" for n in range(pi.MAX_OPEN_REQUESTS + 2)]
    p.sync(DS, "u1", PAGE, names, 0)
    for name in names[: pi.MAX_OPEN_REQUESTS]:
        p.request(DS, "x", name, 0)
    p.request(DS, "x", names[0], 1)  # asking again is not one more
    with pytest.raises(ValueError, match=pi.REFUSED_TOO_MANY_REQUESTS):
        p.request(DS, "x", names[-1], 1)
    assert p.request(DS, "y", names[-1], 1) is True
    p.arrived(DS, names[:1])
    assert p.request(DS, "x", names[-2], 2) is True


def test_the_list_is_BOUNDED_in_names_and_in_pages(p):
    with pytest.raises(ValueError, match=pi.REFUSED_TOO_MANY_NAMES):
        p.sync(DS, "u1", PAGE, [f"i{n}" for n in range(pi.MAX_NAMES + 1)], 0)
    for n in range(pi.MAX_PROVIDERS):
        p.sync(DS, "u1", f"page-1000{n}", ["a"], n)
    with pytest.raises(ValueError, match=pi.REFUSED_TOO_MANY_PROVIDERS):
        p.sync(DS, "u1", "page-20000", ["a"], 10)
    # A page that is gone gives its place away.
    p.sync(DS, "u1", "page-20000", ["b"], pi.ONLINE_S + 1)
    assert p.listed(DS, [], pi.ONLINE_S + 1) == {"a": True, "b": True}


@pytest.mark.parametrize(
    "bad", ["../a", "a/b", "", ".", "a\0", "a\nb", "x" * 201, 7, "a\n"]
)
def test_a_name_that_is_no_image_name_is_refused_and_keeps_the_old_list(p, bad):
    p.sync(DS, "u1", PAGE, ["cell 01", "img(1)"], 0)
    with pytest.raises(ValueError, match=pi.REFUSED_NAMES):
        p.sync(DS, "u1", PAGE, ["ok", bad], 1)
    assert set(p.listed(DS, [], 1)) == {"cell 01", "img(1)"}


def test_nothing_is_left_behind_for_a_dataset_nobody_uses(p):
    p.sync(DS, "u1", PAGE, ["a"], 0)
    p.request(DS, "x", "a", 0)
    p.sync(DS, "u1", PAGE, [], 1)
    p.sync("other", "u1", PAGE, None, 1)
    assert p._providers == {} and p._requests == {}


def test_a_CLOSED_page_is_forgotten_even_if_nobody_opens_its_dataset_again(p):
    p.sync("abandoned", "u1", PAGE, ["patient-7"], 0)
    p.request("abandoned", "x", "patient-7", 0)
    p.sync(DS, "u2", PAGE_2, ["a"], pi.FORGET_S + 1)
    assert set(p._providers) == {DS} and p._requests == {}


def test_what_is_kept_is_BOUNDED_over_all_datasets(p, monkeypatch):
    monkeypatch.setattr(pi, "MAX_NAMES_OF_USER", 4)
    monkeypatch.setattr(pi, "MAX_NAMES_TOTAL", 6)
    p.sync("d1", "u1", PAGE, ["a", "b"], 0)
    p.sync("d2", "u1", PAGE, ["a", "b"], 0)
    with pytest.raises(ValueError, match=pi.REFUSED_TOO_MANY_NAMES):
        p.sync("d3", "u1", PAGE, ["a"], 1)
    p.sync("d2", "u1", PAGE, ["b", "c"], 1)  # in place of its own old list
    p.sync("d3", "u2", PAGE, ["a", "b"], 2)
    with pytest.raises(ValueError, match=pi.REFUSED_TOO_MANY_NAMES):
        p.sync("d4", "u3", PAGE, ["a"], 2)
    # The page that is gone the longest makes room for one that is here.
    later = pi.ONLINE_S + 0.5
    p.sync("d4", "u3", PAGE, ["a"], later)
    assert set(p._providers) == {"d2", "d3", "d4"}


def test_the_NEXT_page_is_asked_when_the_first_one_does_not_deliver(p):
    p.sync(DS, "u1", PAGE, ["a"], 0)
    p.sync(DS, "u2", PAGE_2, ["a"], 0)
    p.request(DS, "x", "a", 0)
    asked = []
    for t in (0, pi.NEXT_PAGE_S - 1, pi.NEXT_PAGE_S, 2 * pi.NEXT_PAGE_S):
        p.sync(DS, "u1", PAGE, None, t)
        p.sync(DS, "u2", PAGE_2, None, t)
        p.request(DS, "x", "a", t)
        told = {
            u: p.requested_of(DS, u, i, t) for u, i in (("u1", PAGE), ("u2", PAGE_2))
        }
        assert sorted(told.values()) == [[], ["a"]]
        asked.append(next(u for u in told if told[u]))
    assert asked == ["u1", "u1", "u2", "u1"]


# ── the calls, by role ───────────────────────────────────────────────────────


@pytest.fixture
def broker(monkeypatch, tmp_path):
    monkeypatch.setattr(bk, "STATE_ROOT", tmp_path)
    meta = core.new_metadata(DS, OWNER)
    meta["public"] = True
    meta["labels"] = [{"name": "cells", "description": "d"}]
    core.set_user_role(meta, MANAGER, "manager")
    core.set_user_role(meta, ANNOTATOR, "annotator")
    core.write_metadata(meta, root=tmp_path)

    b = bk.AnnotationBroker()
    b.uploaded = {
        "done": {"state": "local", "path": "images/done.png", "width": 9, "height": 9}
    }

    b.reads = 0

    async def _image_manifest(a, dims=None, require_stem=None):
        """As the real one: kept, and read again when the image is missing."""
        kept = b._image_manifest_cache.get(a)
        if (
            kept is None
            or not core.is_cache_fresh(kept[0], ttl_s=bk.MANIFEST_CACHE_TTL_S)
            or (require_stem and require_stem not in kept[1])
        ):
            b.reads += 1
            b._image_manifest_cache[a] = (bk.time.time(), dict(b.uploaded))
        return b._image_manifest_cache[a][1]

    async def _none(*_a, **_k):
        return []

    async def _examples(*_a, **_k):
        return {}

    monkeypatch.setattr(b, "_image_manifest", _image_manifest)
    monkeypatch.setattr(b, "_list_files_safe", _none)
    monkeypatch.setattr(b, "_label_examples_by_name", _examples)

    class Am:
        async def get_file(self, **kw):
            return f"https://signed.invalid/{kw['file_path']}"

    async def _apply_permissions(*_a, **_k):
        return None

    monkeypatch.setattr(b, "_am", Am())
    monkeypatch.setattr(b, "_apply_permissions", _apply_permissions)
    # Looks again at every call. The pause has a test of its own.
    monkeypatch.setattr(bk, "PENDING_CHECK_S", 0)
    return b


def as_(user):
    return {"user": user}


async def _mount(b, stems=("patient-7", "x"), user=OWNER):
    return await b.sync_pending_images(DS, PAGE, list(stems), context=as_(user))


@pytest.mark.asyncio
async def test_an_annotator_sees_the_names_and_a_visitor_ONLY_THE_NUMBER(broker):
    await _mount(broker)
    seen = await broker.get_dataset_index(DS, context=as_(ANNOTATOR))
    assert seen["pending_images"] == [
        {"stem": "patient-7", "online": True},
        {"stem": "x", "online": True},
    ]
    assert [i["stem"] for i in seen["images"]] == [
        "done"
    ], "a waiting image counts as uploaded"

    visitor = await broker.get_dataset_index(DS, context=as_(ANONYMOUS))
    assert visitor["pending_count"] == 2
    assert "pending_images" not in visitor
    assert "patient-7" not in json.dumps(visitor)


@pytest.mark.asyncio
async def test_a_visitor_gets_the_SAME_ERROR_for_a_waiting_image_as_for_none(broker):
    await _mount(broker)
    errors = []
    for stem in ("patient-7", "patient-8"):
        with pytest.raises(FileNotFoundError) as exc:
            await broker.get_image_url(DS, stem, context=as_(ANONYMOUS))
        errors.append(str(exc.value).replace(stem, "?"))
    assert errors[0] == errors[1]
    for call in (
        broker.request_pending_image(DS, "patient-7", context=as_(ANONYMOUS)),
        broker.sync_pending_images(DS, PAGE, None, context=as_(ANONYMOUS)),
    ):
        with pytest.raises(PermissionError) as exc:
            await call
        assert "patient-7" not in str(exc.value)


@pytest.mark.asyncio
async def test_an_annotator_cannot_LIST_images_or_set_a_COLOUR(broker):
    with pytest.raises(PermissionError):
        await _mount(broker, user=ANNOTATOR)
    with pytest.raises(PermissionError):
        await broker.set_label_colour(DS, "cells", "#112233", context=as_(ANNOTATOR))
    assert (await _mount(broker, user=MANAGER))["requested"] == []


@pytest.mark.asyncio
async def test_a_request_reaches_the_page_and_the_UPLOAD_ends_it(broker):
    await _mount(broker)
    url = await broker.get_image_url(DS, "x", context=as_(ANNOTATOR))
    assert url == {"stem": "x", "kind": "pending", "online": True}
    asked = await broker.request_pending_image(DS, "x", context=as_(ANNOTATOR))
    assert asked == {"state": "pending", "online": True}
    beat = await broker.sync_pending_images(DS, PAGE, None, context=as_(OWNER))
    assert beat == {"requested": ["x"], "resend": False}

    broker.uploaded["x"] = {"state": "local", "path": "images/x.png"}
    beat = await broker.sync_pending_images(DS, PAGE, None, context=as_(OWNER))
    assert beat["requested"] == []
    url = await broker.get_image_url(DS, "x", context=as_(ANNOTATOR))
    assert url["kind"] == "file"
    again = await broker.request_pending_image(DS, "x", context=as_(ANNOTATOR))
    assert again["state"] == "uploaded"


@pytest.mark.asyncio
async def test_images_that_ARRIVED_free_the_callers_places_without_the_page_calling(
    broker,
):
    names = [f"i{n}" for n in range(pi.MAX_OPEN_REQUESTS + 1)]
    await _mount(broker, stems=names)
    for name in names[:-1]:
        await broker.request_pending_image(DS, name, context=as_(ANNOTATOR))
    broker.uploaded[names[0]] = {"state": "local", "path": f"images/{names[0]}.png"}
    asked = await broker.request_pending_image(DS, names[-1], context=as_(ANNOTATOR))
    assert asked["state"] == "pending"


@pytest.mark.asyncio
async def test_a_page_after_a_RESTART_is_asked_for_its_list(broker):
    beat = await broker.sync_pending_images(DS, PAGE, None, context=as_(OWNER))
    assert beat == {"requested": [], "resend": True}


@pytest.mark.asyncio
async def test_the_answers_todays_pages_read_are_UNCHANGED(broker):
    """`get_dataset_index` only gains keys, and nothing waiting is nothing new."""
    index = await broker.get_dataset_index(DS, context=as_(ANNOTATOR))
    assert set(index) == {
        "images",
        "embeddings",
        "labels",
        "my_annotations",
        "role",
        "pending_count",
        "pending_images",
    }
    assert index["labels"] == [{"name": "cells", "description": "d", "examples": []}]
    assert (index["pending_count"], index["pending_images"]) == (0, [])
    with pytest.raises(FileNotFoundError):
        await broker.get_image_url(DS, "nothing", context=as_(ANNOTATOR))


@pytest.mark.asyncio
async def test_WAITING_does_not_read_the_image_list_at_every_call(broker, monkeypatch):
    monkeypatch.setattr(bk, "PENDING_CHECK_S", 5)
    clock = {"now": 1000.0}
    monkeypatch.setattr(bk.time, "time", lambda: clock["now"])
    await _mount(broker)
    await broker.request_pending_image(DS, "x", context=as_(ANNOTATOR))
    before = broker.reads
    for _ in range(10):
        clock["now"] += 1
        await broker.get_image_url(DS, "x", context=as_(ANNOTATOR))
        await broker.sync_pending_images(DS, PAGE, None, context=as_(OWNER))
    assert broker.reads - before == 2
    broker.uploaded["x"] = {"state": "local", "path": "images/x.png"}
    clock["now"] += 5
    url = await broker.get_image_url(DS, "x", context=as_(ANNOTATOR))
    assert url["kind"] == "file"


async def _by_set_role(b):
    await b.set_role(DS, MANAGER, "annotator", context=as_(OWNER))


async def _by_remove_user(b):
    await b.remove_user(DS, MANAGER, context=as_(OWNER))


async def _by_the_share_dialog(b):
    await b.update_sharing(DS, remove=[MANAGER], context=as_(OWNER))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "take_away", [_by_set_role, _by_remove_user, _by_the_share_dialog]
)
async def test_the_list_of_a_manager_who_is_REMOVED_ends_and_others_send_theirs_again(
    broker, take_away
):
    await _mount(broker, stems=["patient-7"], user=MANAGER)
    await broker.sync_pending_images(DS, PAGE_2, ["x"], context=as_(OWNER))
    await take_away(broker)
    index = await broker.get_dataset_index(DS, context=as_(ANNOTATOR))
    assert index["pending_images"] == []
    with pytest.raises(PermissionError):
        await broker.sync_pending_images(DS, PAGE, None, context=as_(MANAGER))
    beat = await broker.sync_pending_images(DS, PAGE_2, None, context=as_(OWNER))
    assert beat["resend"] is True


@pytest.mark.asyncio
async def test_a_change_that_takes_NO_manager_away_keeps_the_lists(broker):
    await _mount(broker)
    await broker.set_role(DS, STRANGER, "annotator", context=as_(OWNER))
    await broker.update_sharing(DS, remove=[ANNOTATOR], context=as_(OWNER))
    index = await broker.get_dataset_index(DS, context=as_(MANAGER))
    assert len(index["pending_images"]) == 2


@pytest.mark.asyncio
async def test_an_image_that_was_DELETED_does_not_count_as_uploaded_for_ever(
    broker, monkeypatch
):
    monkeypatch.setattr(bk, "PENDING_CHECK_S", 5)
    clock = {"now": 1000.0}
    monkeypatch.setattr(bk.time, "time", lambda: clock["now"])
    monkeypatch.setattr(core.time, "time", lambda: clock["now"])
    broker._image_manifest_cache[DS] = (1000.0, {"x": {"state": "local"}})
    await _mount(broker)
    clock["now"] += 61
    await broker.sync_pending_images(DS, PAGE, None, context=as_(OWNER))
    asked = await broker.request_pending_image(DS, "x", context=as_(ANNOTATOR))
    assert asked["state"] == "pending"


@pytest.mark.asyncio
async def test_a_DELETED_dataset_leaves_no_names(broker):
    await _mount(broker)
    await broker.delete_dataset_record(DS, context=as_(OWNER))
    assert broker._pending._providers == {}


# ── the default colour of a label ────────────────────────────────────────────


@pytest.mark.asyncio
async def test_a_colour_is_SERVED_with_the_label_and_can_be_taken_back(broker):
    await broker.set_label_colour(DS, "cells", "#AABBcc", context=as_(MANAGER))
    index = await broker.get_dataset_index(DS, context=as_(ANONYMOUS))
    assert index["labels"][0]["colour"] == "#aabbcc"
    assert index["labels"][0]["description"] == "d"
    meta = await broker.set_label_colour(DS, "cells", None, context=as_(MANAGER))
    assert "colour" not in meta["labels"][0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad", ["red", "#abc", "#11223", "#112233;x", "#112233\n", "", 5]
)
async def test_anything_but_a_hex_colour_is_refused(broker, bad):
    with pytest.raises(ValueError, match=core.REFUSED_COLOUR):
        await broker.set_label_colour(DS, "cells", bad, context=as_(OWNER))
    with pytest.raises(Exception, match=core.REFUSED_UNKNOWN_LABEL):
        await broker.set_label_colour(DS, "nope", "#112233", context=as_(OWNER))
    assert "colour" not in core.read_metadata(DS, root=bk.STATE_ROOT)["labels"][0]
