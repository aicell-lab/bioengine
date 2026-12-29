"""Editable label descriptions and up to 3 example annotations per label.

The broker methods run for real against a REAL record on ``tmp_path`` and the
real ``_require_role``, so the role refusals here are the production checks,
not a stub that always answers "manager". Only the artifact manager is faked,
as an in-memory file store that keeps BYTES, so "unmarking touches no
annotation file" is asserted on the bytes themselves.
"""

from __future__ import annotations

import pytest

import broker_core as core
from test_broker_ngff import bk


ARTIFACT = "bioimage-io/examples-ds"
LABEL = "er"
OWNER = {"id": "owner-1", "email": "owner@example.org"}
MANAGER = {"id": "manager-1", "email": "manager@example.org"}
ANNOTATOR = {"id": "annotator-1", "email": "annotator@example.org"}
FOLDER = core.sanitize_user_id(ANNOTATOR["id"])


def ctx(user):
    return {"user": dict(user)}


class FileStoreAm:
    """In-memory artifact manager: path -> bytes, with PAGINATED listings.

    The page is capped at ``PAGE`` whatever limit is asked for, as the server
    may do, so a caller reading one page sees only the first ``PAGE`` entries.
    ``fail_page`` makes one (dir, page index) raise, for an incomplete read.
    """

    PAGE = 5

    def __init__(self):
        self.files: dict = {}
        self.fail_page: set = set()

    async def list_files(
        self, _artifact_id, dir_path="", stage=True, limit=1000, offset=0, **_kw
    ):
        page = min(limit, self.PAGE)
        if (dir_path, offset // page) in self.fail_page:
            raise RuntimeError("page broke")
        return (await self._everything(dir_path))[offset : offset + page]

    async def remove_file(self, artifact_id=None, file_path=None, **_kw):
        del self.files[file_path]

    async def _everything(self, dir_path):
        prefix = f"{dir_path}/" if dir_path else ""
        names, dirs = set(), set()
        for p in self.files:
            if not p.startswith(prefix):
                continue
            rest = p[len(prefix) :]
            if "/" in rest:
                dirs.add(rest.split("/", 1)[0])
            else:
                names.add(rest)
        return [{"name": d, "type": "directory"} for d in sorted(dirs)] + [
            {"name": n, "type": "file"} for n in sorted(names)
        ]

    async def get_file(self, artifact_id=None, file_path=None, stage=True, **_kw):
        return f"https://signed.invalid/read/{file_path}"

    async def edit(self, **_kw):
        return None


@pytest.fixture
def setup(monkeypatch, tmp_path):
    import json

    monkeypatch.setattr(bk, "STATE_ROOT", tmp_path)
    meta = core.new_metadata(ARTIFACT, OWNER)
    meta["managers"] = [MANAGER]
    meta["annotators"] = [ANNOTATOR]
    core.add_label(meta, LABEL, "old description")
    core.write_metadata(meta, root=tmp_path, expect_revision=None)

    b = bk.AnnotationBroker()
    am = FileStoreAm()
    monkeypatch.setattr(b, "_am", am)

    async def _read_json_file(_a, path, default=None):
        raw = am.files.get(path)
        return default if raw is None else json.loads(raw)

    async def _write_json_file(_a, path, data):
        am.files[path] = json.dumps(data).encode()

    async def _ensure_staged(_a, fn):
        return await fn()

    monkeypatch.setattr(b, "_read_json_file", _read_json_file)
    monkeypatch.setattr(b, "_write_json_file", _write_json_file)
    monkeypatch.setattr(b, "_ensure_staged", _ensure_staged)

    async def _no_acl(*_a, **_kw):
        return None

    monkeypatch.setattr(b, "_apply_permissions", _no_acl)
    am.files[core.label_metadata_path(LABEL)] = json.dumps(
        {"name": LABEL, "description": "old description", "created_at": "T0"}
    ).encode()
    return b, am, tmp_path


def save(am, stem, ts, folder=FOLDER, label=LABEL):
    base = f"{core.label_folder(label)}/{folder}/{stem}-{ts}"
    am.files[f"{base}.png"] = f"PNG {stem} {ts}".encode()
    am.files[f"{base}.geojson"] = f'{{"stem": "{stem}", "ts": "{ts}"}}'.encode()


def ts(i):
    return f"20261208-10000{i}"


async def mark(b, user, stem, t, folder=FOLDER):
    return await bk.AnnotationBroker.mark_label_example(
        b,
        artifact_id=ARTIFACT,
        label=LABEL,
        user_folder=folder,
        stem=stem,
        timestamp=t,
        context=ctx(user),
    )


async def unmark(b, user, stem, t, folder=FOLDER):
    return await bk.AnnotationBroker.unmark_label_example(
        b,
        artifact_id=ARTIFACT,
        label=LABEL,
        user_folder=folder,
        stem=stem,
        timestamp=t,
        context=ctx(user),
    )


async def index(b, user):
    return await bk.AnnotationBroker.get_dataset_index(
        b, artifact_id=ARTIFACT, context=ctx(user)
    )


# ---------------------------------------------------------------------------
# (a) update a label's description
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_manager_updates_the_description_in_the_record_and_the_file(setup):
    import json

    b, am, root = setup
    out = await bk.AnnotationBroker.update_label_description(
        b,
        artifact_id=ARTIFACT,
        name=LABEL,
        description="ER: endoplasmic reticulum",
        context=ctx(MANAGER),
    )
    assert out["labels"] == [
        {
            "name": LABEL,
            "description": "ER: endoplasmic reticulum",
            "colour_index": 0,
        }
    ]
    stored = core.read_metadata(ARTIFACT, root=root)
    assert stored["labels"][0]["description"] == "ER: endoplasmic reticulum"
    doc = json.loads(am.files[core.label_metadata_path(LABEL)])
    assert doc["description"] == "ER: endoplasmic reticulum"
    assert doc["created_at"] == "T0", "the edit must keep when the label was created"
    assert "updated_at" in doc


@pytest.mark.asyncio
async def test_an_annotator_cannot_update_a_description(setup):
    b, am, root = setup
    before = dict(am.files)
    with pytest.raises(PermissionError):
        await bk.AnnotationBroker.update_label_description(
            b,
            artifact_id=ARTIFACT,
            name=LABEL,
            description="hijacked",
            context=ctx(ANNOTATOR),
        )
    assert (
        core.read_metadata(ARTIFACT, root=root)["labels"][0]["description"]
        == "old description"
    )
    assert am.files == before


@pytest.mark.asyncio
async def test_updating_an_unknown_label_is_refused_and_creates_nothing(setup):
    b, _am, root = setup
    with pytest.raises(ValueError, match=core.REFUSED_UNKNOWN_LABEL):
        await bk.AnnotationBroker.update_label_description(
            b, artifact_id=ARTIFACT, name="mito", description="x", context=ctx(OWNER)
        )
    assert [l["name"] for l in core.read_metadata(ARTIFACT, root=root)["labels"]] == [
        LABEL
    ]


def test_an_oversized_description_is_refused_with_a_code():
    meta = {"labels": [{"name": LABEL, "description": ""}]}
    with pytest.raises(ValueError, match=core.REFUSED_DESCRIPTION_TOO_LONG):
        core.set_label_description(
            meta, LABEL, "x" * (core.MAX_LABEL_DESCRIPTION_CHARS + 1)
        )
    assert meta["labels"][0]["description"] == ""


# ---------------------------------------------------------------------------
# (b) mark / unmark examples
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_manager_marks_three_examples_and_the_fourth_is_refused(setup):
    import json

    b, am, _root = setup
    for i in range(4):
        save(am, f"slice{i}", ts(i))
    for i in range(3):
        out = await mark(b, MANAGER, f"slice{i}", ts(i))
        assert out["added"] is True
        assert len(out["examples"]) == i + 1
    with pytest.raises(ValueError, match=core.REFUSED_TOO_MANY_EXAMPLES):
        await mark(b, OWNER, "slice3", ts(3))
    stored = json.loads(am.files[core.label_examples_path(LABEL)])
    assert [e["stem"] for e in stored["examples"]] == ["slice0", "slice1", "slice2"]
    e = stored["examples"][0]
    assert e["png"] == f"label_{LABEL}/{FOLDER}/slice0-{ts(0)}.png"
    assert e["geojson"] == f"label_{LABEL}/{FOLDER}/slice0-{ts(0)}.geojson"
    assert e["marked_by"] == MANAGER["id"] and e["marked_at"]


@pytest.mark.asyncio
async def test_marking_the_same_save_twice_does_not_use_a_second_slot(setup):
    b, am, _root = setup
    save(am, "slice0", ts(0))
    assert (await mark(b, MANAGER, "slice0", ts(0)))["added"] is True
    again = await mark(b, MANAGER, "slice0", ts(0))
    assert again["added"] is False and len(again["examples"]) == 1


@pytest.mark.asyncio
async def test_an_annotator_cannot_mark_or_unmark(setup):
    b, am, _root = setup
    save(am, "slice0", ts(0))
    with pytest.raises(PermissionError):
        await mark(b, ANNOTATOR, "slice0", ts(0))
    assert core.label_examples_path(LABEL) not in am.files
    await mark(b, MANAGER, "slice0", ts(0))
    before = am.files[core.label_examples_path(LABEL)]
    with pytest.raises(PermissionError):
        await unmark(b, ANNOTATOR, "slice0", ts(0))
    assert am.files[core.label_examples_path(LABEL)] == before


@pytest.mark.asyncio
async def test_marking_a_save_that_does_not_exist_is_refused(setup):
    b, am, _root = setup
    # Only the png of this timestamp exists: half a save is not an annotation.
    save(am, "slice0", ts(0))
    del am.files[f"label_{LABEL}/{FOLDER}/slice0-{ts(0)}.geojson"]
    with pytest.raises(ValueError, match=core.REFUSED_ANNOTATION_NOT_FOUND):
        await mark(b, MANAGER, "slice0", ts(0))
    with pytest.raises(ValueError, match=core.REFUSED_ANNOTATION_NOT_FOUND):
        await mark(b, MANAGER, "never-saved", ts(1))
    assert core.label_examples_path(LABEL) not in am.files


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "folder,stem,t",
    [
        ("../label_x", "s", ts(0)),
        (FOLDER, "../../images/x", ts(0)),
        (FOLDER, "s", "now"),
    ],
)
async def test_a_target_that_could_aim_a_path_is_refused(setup, folder, stem, t):
    b, _am, _root = setup
    with pytest.raises(ValueError):
        await mark(b, MANAGER, stem, t, folder=folder)


@pytest.mark.asyncio
async def test_unmark_removes_the_entry_and_leaves_annotation_files_byte_identical(
    setup,
):
    import json

    b, am, _root = setup
    for i in range(2):
        save(am, f"slice{i}", ts(i))
        await mark(b, MANAGER, f"slice{i}", ts(i))
    annotation_files = {
        p: v for p, v in am.files.items() if p.endswith((".png", ".geojson"))
    }
    assert len(annotation_files) == 4

    out = await unmark(b, MANAGER, "slice0", ts(0))

    assert out["removed"] is True
    assert [e["stem"] for e in out["examples"]] == ["slice1"]
    stored = json.loads(am.files[core.label_examples_path(LABEL)])
    assert [e["stem"] for e in stored["examples"]] == ["slice1"]
    after = {p: v for p, v in am.files.items() if p.endswith((".png", ".geojson"))}
    assert after == annotation_files, "unmarking must not touch any annotation file"
    # The freed slot can be used again: the cap counts entries, not history.
    again = await unmark(b, MANAGER, "slice0", ts(0))
    assert again["removed"] is False


@pytest.mark.asyncio
async def test_a_failed_listing_refuses_rather_than_overwriting_the_examples(setup):
    """`_read_json_file` returns its default for a failed read too. If the
    read-modify-write trusted it, one bad read would replace three examples
    with one."""
    b, am, _root = setup
    for i in range(2):
        save(am, f"slice{i}", ts(i))
    await mark(b, MANAGER, "slice0", ts(0))
    before = am.files[core.label_examples_path(LABEL)]

    real_list = am.list_files

    async def flaky(artifact_id, dir_path="", **kw):
        if dir_path == core.label_folder(LABEL):
            raise RuntimeError("listing broke")
        return await real_list(artifact_id, dir_path=dir_path, **kw)

    am.list_files = flaky
    with pytest.raises(RuntimeError):
        await mark(b, MANAGER, "slice1", ts(1))
    assert am.files[core.label_examples_path(LABEL)] == before


# ---------------------------------------------------------------------------
# (c) examples in get_dataset_index, URLs on demand
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_index_returns_each_labels_examples(setup, monkeypatch):
    b, am, _root = setup

    async def _no_manifest(*_a, **_kw):
        return {}

    monkeypatch.setattr(b, "_image_manifest", _no_manifest)
    save(am, "slice0", ts(0))
    await mark(b, MANAGER, "slice0", ts(0))

    out = await index(b, ANNOTATOR)

    (lbl,) = out["labels"]
    assert lbl["name"] == LABEL and lbl["description"] == "old description"
    (ex,) = lbl["examples"]
    assert ex["stem"] == "slice0"
    assert ex["png"] == f"label_{LABEL}/{FOLDER}/slice0-{ts(0)}.png"
    assert ex["geojson"] == f"label_{LABEL}/{FOLDER}/slice0-{ts(0)}.geojson"
    assert "marked_by" not in ex, "an account id has no place in a page payload"


@pytest.mark.asyncio
async def test_a_label_with_no_examples_has_an_empty_list(setup, monkeypatch):
    b, _am, _root = setup

    async def _no_manifest(*_a, **_kw):
        return {}

    monkeypatch.setattr(b, "_image_manifest", _no_manifest)
    out = await index(b, MANAGER)
    assert out["labels"][0]["examples"] == []


@pytest.mark.asyncio
async def test_example_urls_cover_both_files(setup):
    b, am, _root = setup
    save(am, "slice0", ts(0))
    await mark(b, MANAGER, "slice0", ts(0))
    (u,) = await bk.AnnotationBroker.get_label_example_urls(
        b, artifact_id=ARTIFACT, label=LABEL, context=ctx(ANNOTATOR)
    )
    assert u["png_read_url"].endswith(f"slice0-{ts(0)}.png")
    assert u["geojson_read_url"].endswith(f"slice0-{ts(0)}.geojson")


# ---------------------------------------------------------------------------
# review round 1: pagination, delete leaves no dangling pointer, public view
# ---------------------------------------------------------------------------


def busy_folder(am, n):
    """An annotator folder with n other saves, sorting BEFORE the target."""
    for i in range(n):
        save(am, f"aaa{i:03d}", ts(0))


@pytest.mark.asyncio
async def test_a_save_past_the_first_listing_page_can_be_marked(setup):
    b, am, _root = setup
    busy_folder(am, 4)  # 8 files, so the target pair is on page 2
    save(am, "zzz", ts(1))
    out = await mark(b, MANAGER, "zzz", ts(1))
    assert out["added"] is True


@pytest.mark.asyncio
async def test_an_incomplete_listing_refuses_instead_of_answering_not_found(setup):
    b, am, _root = setup
    busy_folder(am, 4)
    save(am, "zzz", ts(1))
    am.fail_page.add((f"label_{LABEL}/{FOLDER}", 1))
    with pytest.raises(RuntimeError, match="whole annotator folder"):
        await mark(b, MANAGER, "zzz", ts(1))
    assert core.label_examples_path(LABEL) not in am.files


@pytest.mark.asyncio
async def test_examples_json_past_the_first_page_is_not_overwritten(setup):
    """The label folder holds one directory per annotator. With examples.json
    on page 2, a one-page read would call it absent and replace the list."""
    import json

    b, am, _root = setup
    save(am, "slice0", ts(0))
    save(am, "slice1", ts(1))
    await mark(b, MANAGER, "slice0", ts(0))
    for i in range(6):  # directories list first, pushing the files to page 2
        save(am, f"x{i}", ts(0), folder=f"user-other-{i}")
    await mark(b, MANAGER, "slice1", ts(1))
    stored = json.loads(am.files[core.label_examples_path(LABEL)])
    assert [e["stem"] for e in stored["examples"]] == ["slice0", "slice1"]


async def delete(b, user, stem, t, folder=FOLDER):
    return await bk.AnnotationBroker.delete_annotation(
        b,
        artifact_id=ARTIFACT,
        label=LABEL,
        user_folder=folder,
        stem=stem,
        timestamp=t,
        context=ctx(user),
    )


@pytest.mark.asyncio
async def test_deleting_a_marked_annotation_frees_its_example_slot(setup):
    import json

    b, am, _root = setup
    save(am, "slice0", ts(0))
    save(am, "slice1", ts(1))
    await mark(b, MANAGER, "slice0", ts(0))
    await mark(b, MANAGER, "slice1", ts(1))

    out = await delete(b, MANAGER, "slice0", ts(0))

    assert out["unmarked_example"] is True
    stored = json.loads(am.files[core.label_examples_path(LABEL)])
    assert [e["stem"] for e in stored["examples"]] == ["slice1"]
    assert f"label_{LABEL}/{FOLDER}/slice0-{ts(0)}.png" not in am.files


@pytest.mark.asyncio
async def test_a_delete_whose_examples_cannot_be_read_changes_nothing(setup):
    b, am, _root = setup
    save(am, "slice0", ts(0))
    await mark(b, MANAGER, "slice0", ts(0))
    before = dict(am.files)
    am.fail_page.add((core.label_folder(LABEL), 0))
    with pytest.raises(RuntimeError):
        await delete(b, MANAGER, "slice0", ts(0))
    assert am.files == before


@pytest.mark.asyncio
async def test_a_delete_of_an_unmarked_annotation_leaves_the_examples(setup):
    import json

    b, am, _root = setup
    save(am, "slice0", ts(0))
    save(am, "slice1", ts(1))
    await mark(b, MANAGER, "slice0", ts(0))
    out = await delete(b, MANAGER, "slice1", ts(1))
    assert out["unmarked_example"] is False
    stored = json.loads(am.files[core.label_examples_path(LABEL)])
    assert [e["stem"] for e in stored["examples"]] == ["slice0"]


@pytest.mark.asyncio
async def test_a_public_visitor_is_not_told_whose_folder_an_example_is_in(
    setup, monkeypatch
):
    b, am, root = setup

    async def _no_manifest(*_a, **_kw):
        return {}

    monkeypatch.setattr(b, "_image_manifest", _no_manifest)
    core.update_metadata(ARTIFACT, lambda r: {**r, "public": True}, root=root)
    save(am, "slice0", ts(0))
    await mark(b, MANAGER, "slice0", ts(0))
    anon = {"user": {"id": "http-anonymous", "is_anonymous": True}}

    out = await bk.AnnotationBroker.get_dataset_index(
        b, artifact_id=ARTIFACT, context=anon
    )

    assert out["role"] == "public"
    (ex,) = out["labels"][0]["examples"]
    assert ex == {"stem": "slice0", "timestamp": ts(0), "marked_at": ex["marked_at"]}
    with pytest.raises(PermissionError):
        await bk.AnnotationBroker.get_label_example_urls(
            b, artifact_id=ARTIFACT, label=LABEL, context=anon
        )
