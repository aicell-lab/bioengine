"""Deleting a label, the limit of eight, and the colour a label keeps.

A delete that met a committed artifact used to count the refused removal as a
failed file and carry on: the label left the dataset record while its folder,
and so the label itself on the pages, stayed.
"""

from __future__ import annotations

import pytest

import broker_core as core
from test_broker_ngff import bk


ARTIFACT = "ws/ds"
STAGE_ERROR = "Artifact must be in staging mode."


class FolderAm:
    """Files under one label folder, with Hypha's staged/committed rule."""

    def __init__(
        self, files, commit_before=(), broken=(), listing_fails=False, lost=()
    ):
        self.files = set(files)
        self.staged = True
        # A commit by another call arrives just before these removals.
        self.commit_before = list(commit_before)
        self.broken = set(broken)
        self.listing_fails = listing_fails
        # Removals that another call's running commit swallows, once each.
        self.lost = set(lost)
        self.marked = set()

    async def list_files(
        self, _artifact_id, dir_path="", stage=True, limit=1000, offset=0, **_kw
    ):
        if self.listing_fails:
            raise RuntimeError("storage unavailable")
        prefix = f"{dir_path}/"
        return [
            {"name": path[len(prefix) :], "type": "file"}
            for path in sorted(self.files)
            if path.startswith(prefix) and path not in self.marked
        ][offset : offset + min(limit, 1000)]

    async def remove_file(self, artifact_id=None, file_path=None, **_kw):
        if file_path in self.commit_before:
            self.commit_before.remove(file_path)
            self.staged = False
        if not self.staged:
            raise AssertionError(STAGE_ERROR)
        if file_path in self.broken:
            raise RuntimeError("no such object")
        self.marked.add(file_path)

    async def commit(self):
        swallowed = self.marked & self.lost
        self.lost -= swallowed
        self.files -= self.marked - swallowed
        self.marked = set()

    async def edit(self, artifact_id=None, stage=None, **_kw):
        self.staged = bool(stage)


def _broker(monkeypatch, tmp_path, am, labels):
    monkeypatch.setattr(bk, "STATE_ROOT", tmp_path)
    record = core.new_metadata(ARTIFACT, owner={"id": "u1", "email": "u1@example.org"})
    record["labels"] = [{"name": name, "description": ""} for name in labels]
    core.write_metadata(record, root=tmp_path)

    broker = bk.AnnotationBroker.__new__(bk.AnnotationBroker)
    broker._am = am
    monkeypatch.setattr(broker, "_canonical_id", lambda a: a)
    monkeypatch.setattr(
        broker,
        "_require_role",
        lambda context, artifact_id, minimum: (
            core.read_metadata(ARTIFACT, root=tmp_path),
            {"id": "u1"},
            "manager",
        ),
    )

    async def _no_sleep(_seconds):
        return None

    async def _ensure_staged(artifact_id, fn):
        async def restage():
            await am.edit(artifact_id=artifact_id, stage=True)

        return await core.ensure_staged(fn, restage, sleep=_no_sleep)

    async def _apply_permissions(artifact_id, meta):
        await am.commit()

    monkeypatch.setattr(broker, "_ensure_staged", _ensure_staged)
    monkeypatch.setattr(broker, "_apply_permissions", _apply_permissions)
    return broker


def _names(labels):
    return [label["name"] for label in labels]


FILES = ["label_cell/metadata.json", "label_cell/users.json"]


@pytest.mark.asyncio
async def test_a_commit_during_a_delete_does_not_leave_the_label_behind(
    monkeypatch, tmp_path
):
    am = FolderAm(FILES, commit_before=["label_cell/users.json"])
    broker = _broker(monkeypatch, tmp_path, am, ["cell"])

    result = await bk.AnnotationBroker.delete_label(
        broker, artifact_id=ARTIFACT, name="cell", context={}
    )

    assert am.files == set()
    assert result["failed_files"] == []
    assert result["labels"] == []


@pytest.mark.asyncio
async def test_a_file_that_cannot_be_removed_is_reported_once(monkeypatch, tmp_path):
    am = FolderAm(
        FILES,
        commit_before=["label_cell/users.json"],
        broken=["label_cell/metadata.json"],
    )
    broker = _broker(monkeypatch, tmp_path, am, ["cell"])

    result = await bk.AnnotationBroker.delete_label(
        broker, artifact_id=ARTIFACT, name="cell", context={}
    )

    assert result["failed_files"] == ["label_cell/metadata.json"]


@pytest.mark.asyncio
async def test_a_folder_that_cannot_be_listed_is_not_reported_as_deleted(
    monkeypatch, tmp_path
):
    am = FolderAm(FILES, listing_fails=True)
    broker = _broker(monkeypatch, tmp_path, am, ["cell"])

    result = await bk.AnnotationBroker.delete_label(
        broker, artifact_id=ARTIFACT, name="cell", context={}
    )

    assert result["failed_files"] == ["label_cell/"]


@pytest.mark.asyncio
async def test_deleting_a_label_keeps_the_colour_of_the_others(monkeypatch, tmp_path):
    am = FolderAm(FILES)
    broker = _broker(monkeypatch, tmp_path, am, ["cell", "nucleus", "debris"])

    result = await bk.AnnotationBroker.delete_label(
        broker, artifact_id=ARTIFACT, name="cell", context={}
    )

    colours = {l["name"]: l["colour_index"] for l in result["labels"]}
    assert colours == {"nucleus": 1, "debris": 2}


@pytest.mark.asyncio
async def test_a_removal_lost_to_another_commit_is_made_again(monkeypatch, tmp_path):
    am = FolderAm(FILES, lost=["label_cell/users.json"])
    broker = _broker(monkeypatch, tmp_path, am, ["cell"])

    result = await bk.AnnotationBroker.delete_label(
        broker, artifact_id=ARTIFACT, name="cell", context={}
    )

    assert am.files == set()
    assert result["failed_files"] == []


@pytest.mark.asyncio
async def test_a_retry_does_not_undo_a_sharing_change(monkeypatch, tmp_path):
    am = FolderAm(FILES, lost=["label_cell/users.json"])
    broker = _broker(monkeypatch, tmp_path, am, ["cell"])
    shared = []

    def _share(record):
        record["annotators"] = [{"id": "u2"}]

    def _unshare(record):
        record["annotators"] = []

    core.update_metadata(ARTIFACT, _share, root=tmp_path)

    async def _apply_permissions(artifact_id, meta):
        shared.append([a["id"] for a in meta["annotators"]])
        await am.commit()
        if len(shared) == 1:
            core.update_metadata(ARTIFACT, _unshare, root=tmp_path)

    monkeypatch.setattr(broker, "_apply_permissions", _apply_permissions)

    result = await bk.AnnotationBroker.delete_label(
        broker, artifact_id=ARTIFACT, name="cell", context={}
    )

    assert shared == [["u2"], []]
    assert result["annotators"] == []


@pytest.mark.asyncio
async def test_a_folder_larger_than_one_listing_page_is_emptied(monkeypatch, tmp_path):
    am = FolderAm([f"label_cell/{i:04d}.png" for i in range(2300)])
    broker = _broker(monkeypatch, tmp_path, am, ["cell"])

    result = await bk.AnnotationBroker.delete_label(
        broker, artifact_id=ARTIFACT, name="cell", context={}
    )

    assert am.files == set()
    assert result["failed_files"] == []


def test_eight_labels_are_accepted_and_the_ninth_is_refused():
    record = {"labels": []}
    for i in range(8):
        core.add_label(record, f"l{i}")
    assert [l["colour_index"] for l in record["labels"]] == list(range(8))

    with pytest.raises(ValueError, match="at most 8"):
        core.add_label(record, "l8")
    assert len(record["labels"]) == 8

    core.add_label(record, "l3")  # an existing label is still accepted


def test_a_new_label_takes_the_freed_colour():
    record = {"labels": []}
    for name in ("a", "b", "c"):
        core.add_label(record, name)
    core.remove_label(record, "b")
    core.add_label(record, "d")
    assert {l["name"]: l["colour_index"] for l in record["labels"]} == {
        "a": 0,
        "c": 2,
        "d": 1,
    }


def test_a_dataset_over_the_limit_keeps_its_labels_and_their_colours():
    record = {"labels": [{"name": f"l{i}"} for i in range(11)]}

    core.remove_label(record, "l2")

    assert _names(record["labels"]) == [f"l{i}" for i in range(11) if i != 2]
    colours = {l["name"]: l.get("colour_index") for l in record["labels"]}
    assert colours["l7"] == 7
    assert colours["l8"] == 2  # now among the first eight
    assert colours["l9"] is None
