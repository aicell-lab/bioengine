"""An upload must not alter any version that is already published.

Uploading an app with FEWER files than its newest version used to delete the missing files
from that newest version. The uploader stages with ``edit(version="new")`` and then listed the
artifact's files WITHOUT a version to find stale ones. Hypha answers that with the newest
committed version, and ``remove_file`` on a name that is not staged removes it from there.

``_Hypha`` below models what was measured against a live server in a throwaway workspace:

  * ``list_files`` with no version lists the newest COMMITTED version, also while staged, and
    ``version="stage"`` lists the stage; both return ONE directory level, and at most ``limit``
    entries (1000 unless asked otherwise) from ``offset`` on, without saying that it cut;
  * ``edit(version="new")`` starts an empty stage, but keeps the files of a stage that an
    earlier, failed upload left open;
  * ``remove_file`` removes a staged file from the stage only, and falls through to the newest
    committed version when the name is not staged.

``test_the_model_reproduces_the_damage`` drives that last point directly, so the model cannot
quietly become too kind to show the defect.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging

import httpx
import pytest

from bioengine.utils import artifact_utils
from bioengine.utils.artifact_utils import create_application_from_files


def _manifest(version: str) -> str:
    return (
        "name: My App\n"
        "id: my-app\n"
        'id_emoji: "🧪"\n'
        "description: a test app\n"
        "type: ray-serve\n"
        "entry: my_app.deployment:MyApp\n"
        "format_version: 0.6.0\n"
        f"version: {version}\n"
    )


class _Artifact:
    def __init__(self, artifact_id, versions):
        self.id = artifact_id
        self.config = {"permissions": {"*": "r"}}
        self.parent_id = "ws/applications"
        self.type = "application"
        self.versions = versions
        self.staging = None


class _Entry(dict):
    """Entries of the real client answer both ``entry["name"]`` and ``entry.name``."""

    __getattr__ = dict.__getitem__


class _Hypha:
    """The artifact manager and the file store behind its URLs, for one artifact."""

    def __init__(self):
        self.versions = {}  # version -> {path: bytes}, oldest first
        self.stage = None
        self.unreadable = set()  # (version, path) whose GET fails
        self.on_commit = None
        self.fail_put = set()
        self.put_calls = []
        self.announced = set()  # names that got a URL, sent or not
        self.on_put = lambda path: None

    # -- the surface the uploader calls
    async def read(self, artifact_id=None, version=None, **kw):
        versions = [
            {"version": v, "created_at": i} for i, v in enumerate(self.versions)
        ]
        artifact = _Artifact(artifact_id, versions)
        if version == "stage" and self.stage is not None:  # else it says None
            artifact.staging = [{"path": path} for path in sorted(self.announced)]
            artifact.staging.append({"_intent": "new_version"})
        return artifact

    async def edit(self, artifact_id=None, version=None, stage=None, **kw):
        assert version == "new" and stage is True
        if self.stage is None:
            self.stage, self.announced = {}, set()
        return _Artifact(artifact_id, [])

    async def list_files(
        self, artifact_id=None, dir_path=None, version=None, limit=1000, offset=0
    ):
        files = self._version(version)
        prefix = f"{dir_path}/" if dir_path else ""
        entries = {}
        for path, content in files.items():
            if path.startswith(prefix):
                name, _, rest = path[len(prefix) :].partition("/")
                entries[name] = (
                    {"name": name, "type": "directory"}
                    if rest
                    else {"name": name, "type": "file", "size": len(content)}
                )
        page = list(entries.values())[offset : offset + limit]
        return [_Entry(entry) for entry in page]

    async def put_file(self, artifact_id=None, file_path=None, **kw):
        self.put_calls.append(file_path)
        if self.stage is None:
            raise AssertionError("Artifact must be in staging mode.")
        if isinstance(file_path, list):  # One bad name, and there is no answer at all.
            if set(file_path) & set(self.fail_put):
                raise RuntimeError("upload stream reset")
            self.announced.update(file_path)
            return {path: f"mem://stage/{path}" for path in file_path}
        if file_path in self.fail_put:
            raise RuntimeError("upload stream reset")
        self.announced.add(file_path)
        return f"mem://stage/{file_path}"

    async def get_file(self, artifact_id=None, file_path=None, version=None, **kw):
        assert isinstance(file_path, list)
        return {path: f"mem://{version}/{path}" for path in file_path}

    async def remove_file(self, artifact_id=None, file_path=None, **kw):
        if self.stage is not None and file_path in self.announced | set(self.stage):
            self.announced.discard(file_path)
            self.stage.pop(file_path, None)
        else:
            self._version(None).pop(file_path, None)

    async def commit(self, artifact_id=None, version=None, **kw):
        if self.stage is None:
            raise AssertionError("Artifact must be in staging mode to commit.")
        for path in sorted(self.announced - set(self.stage)):
            raise FileNotFoundError(f"File '{path}' does not exist in the artifact.")
        self.versions[version], self.stage = self.stage, None
        if self.on_commit:
            self.on_commit()

    # -- the model
    def _version(self, version):
        if version == "stage":
            return self.stage or {}
        if version is None:
            version = list(self.versions)[-1]
        return self.versions[version]

    def hashes(self, version):
        return {
            path: hashlib.sha256(content).hexdigest()
            for path, content in self.versions[version].items()
        }


@pytest.fixture
def hypha(monkeypatch):
    server = _Hypha()

    class _Response:
        def __init__(self, content=None):
            self.content = content

        def raise_for_status(self):
            if self.content is None:
                raise RuntimeError("404 Not Found")

        async def aiter_bytes(self):
            yield self.content

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

    class _Client:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def put(self, url, data=None, content=None):
            body = content if content is not None else data
            path = url.removeprefix("mem://stage/")
            body = body.encode() if isinstance(body, str) else body
            # A URL goes on working after the commit: it points into that version.
            open_stage = server.stage is not None
            (server.stage if open_stage else server._version(None))[path] = body
            server.on_put(path)
            return _Response(b"")

        def stream(self, method, url):
            version, _, path = url.removeprefix("mem://").partition("/")
            if (version, path) in server.unreadable:
                return _Response(None)
            return _Response(server.versions[version].get(path))

    async def _no_wait(_seconds):
        return None

    monkeypatch.setattr(artifact_utils.httpx, "AsyncClient", _Client)
    monkeypatch.setattr(asyncio, "sleep", _no_wait)
    return server


async def _upload(server, version, **files):
    contents = {"manifest.yaml": _manifest(version), **files}
    return await create_application_from_files(
        artifact_manager=server,
        files=[{"name": n, "content": c, "type": "text"} for n, c in contents.items()],
        workspace="ws",
        user_id="someone",
        logger=logging.getLogger("test.upload"),
    )


V1 = {"app.py": "one", "weights.py": "two", "frontend/index.html": "three"}


@pytest.fixture
def published(hypha):
    """1.0.0, published, with a file in a subdirectory."""
    hypha.versions["1.0.0"] = {
        "manifest.yaml": _manifest("1.0.0").encode(),
        **{path: content.encode() for path, content in V1.items()},
    }
    return hypha


@pytest.mark.asyncio
async def test_the_model_reproduces_the_damage(published) -> None:
    """Positive control: removing an unstaged name damages the committed version."""
    await published.edit(artifact_id="ws/my-app", version="new", stage=True)
    await published.remove_file("ws/my-app", file_path="weights.py")

    assert "weights.py" not in published.versions["1.0.0"]


@pytest.mark.asyncio
async def test_a_smaller_upload_leaves_the_previous_version_whole(published) -> None:
    before = published.hashes("1.0.0")

    await _upload(published, "1.1.0", **{"app.py": "one, edited"})

    lost = set(before) - set(published.versions["1.0.0"])
    assert not lost, f"uploading 1.1.0 removed {sorted(lost)} from the PUBLISHED 1.0.0"
    assert published.hashes("1.0.0") == before
    assert set(published.versions["1.1.0"]) == {"manifest.yaml", "app.py"}


@pytest.mark.asyncio
async def test_leftovers_of_a_failed_upload_are_not_published(published) -> None:
    """The case where something IS stale, so "never remove anything" is not the fix.

    The failed attempt leaves ``weights.py`` and a nested file staged, both names 1.0.0 also
    has. The retry does not contain them: they must not reach 1.1.0, nor leave 1.0.0.
    """
    before = published.hashes("1.0.0")
    published.fail_put = {"app.py"}
    with pytest.raises(RuntimeError, match="app.py"):
        await _upload(published, "1.1.0", **V1)
    assert set(published.stage) == {
        "manifest.yaml",
        "weights.py",
        "frontend/index.html",
    }

    published.fail_put = set()
    await _upload(published, "1.1.0", **{"app.py": "one, edited"})

    assert set(published.versions["1.1.0"]) == {"manifest.yaml", "app.py"}
    assert published.hashes("1.0.0") == before


@pytest.mark.parametrize(
    "damage, expected",
    [
        (lambda v1: v1.pop("weights.py"), "1 missing (weights.py)"),
        (
            lambda v1: v1.update({"frontend/index.html": b"other"}),
            "1 with different content (frontend/index.html)",
        ),
        (lambda v1: v1.update({"new.py": b"x"}), "1 added (new.py)"),
    ],
    ids=["missing", "changed", "added"],
)
@pytest.mark.asyncio
async def test_a_previous_version_that_changed_fails_the_upload(
    published, damage, expected
) -> None:
    """Whatever alters it, the upload must not report success."""
    published.on_commit = lambda: damage(published.versions["1.0.0"])

    with pytest.raises(RuntimeError) as raised:
        await _upload(published, "1.1.0", **V1)

    text = str(raised.value)
    assert expected in text
    assert "'1.0.0'" in text and "'1.1.0' was published" in text


@pytest.mark.asyncio
async def test_an_outage_after_the_commit_is_unknown_not_damage(published) -> None:
    """Nothing was shown to have changed, and "restore those files" would send someone to
    overwrite files that are intact."""
    published.on_commit = lambda: published.unreadable.update(
        ("1.0.0", path) for path in published.versions["1.0.0"]
    )

    with pytest.raises(RuntimeError) as raised:
        await _upload(published, "1.1.0", **V1)

    text = str(raised.value)
    assert "UNKNOWN" in text and "'1.1.0' was published" in text
    assert "app.py" in text and "404 Not Found" in text
    assert "restore" not in text and "not what it was" not in text


@pytest.mark.parametrize("call", ["list_files", "get_file"])
@pytest.mark.parametrize("error", [TimeoutError(), ConnectionError()], ids=repr)
@pytest.mark.asyncio
async def test_an_outage_without_a_message_is_unknown_too(
    published, call, error
) -> None:
    """An exception can have an empty text, and that must not read as "no error"."""

    async def _down(*a, **kw):
        raise error

    published.on_commit = lambda: setattr(published, call, _down)

    with pytest.raises(RuntimeError) as raised:
        await _upload(published, "1.1.0", **V1)

    text = str(raised.value)
    assert "UNKNOWN" in text and type(error).__name__ in text
    assert "restore" not in text and "missing" not in text


@pytest.mark.asyncio
async def test_a_real_change_is_named_even_if_another_file_is_unreadable(
    published,
) -> None:
    def _damage():
        published.versions["1.0.0"].pop("weights.py")
        published.unreadable.add(("1.0.0", "app.py"))

    published.on_commit = _damage

    with pytest.raises(RuntimeError) as raised:
        await _upload(published, "1.1.0", **V1)

    text = str(raised.value)
    assert "1 missing (weights.py)" in text and "restored" in text
    assert "could not be read back: app.py" in text


@pytest.mark.asyncio
async def test_the_newest_of_several_versions_is_the_one_compared(published) -> None:
    """1.0.0 is older than the version an upload can reach, so watching it proves nothing."""
    published.versions["1.1.0"] = {
        "manifest.yaml": _manifest("1.1.0").encode(),
        "helper.py": b"h",
    }
    published.on_commit = lambda: published.versions["1.1.0"].pop("helper.py")

    with pytest.raises(RuntimeError, match=r"1 missing \(helper\.py\)"):
        await _upload(published, "1.2.0", **V1)


@pytest.mark.asyncio
async def test_more_leftovers_than_one_listing_returns_are_all_removed(
    published,
) -> None:
    """The server cuts a listing at 1000 entries and does not say so."""
    published.stage = {f"old/{i:04d}.py": b"x" for i in range(2300)}

    await _upload(published, "1.1.0", **{"app.py": "one, edited"})

    assert set(published.versions["1.1.0"]) == {"manifest.yaml", "app.py"}


@pytest.mark.asyncio
async def test_a_failed_read_back_says_the_new_version_is_published(published) -> None:
    """Otherwise the caller repeats the upload and is refused for reusing the version."""

    async def _down(*a, **kw):
        raise RuntimeError("listing timed out")

    published.on_commit = lambda: setattr(published, "list_files", _down)

    with pytest.raises(RuntimeError) as raised:
        await _upload(published, "1.1.0", **V1)

    text = str(raised.value)
    assert "'1.1.0' was published" in text and "UNKNOWN" in text
    assert "listing timed out" in text


@pytest.mark.asyncio
async def test_an_already_damaged_version_can_still_be_superseded(published) -> None:
    """A file unreadable BEFORE the upload is not something this upload did."""
    published.unreadable.add(("1.0.0", "weights.py"))

    await _upload(published, "1.1.0", **V1)

    assert "1.1.0" in published.versions


@pytest.mark.asyncio
async def test_an_unreadable_stage_stops_the_upload(published, monkeypatch) -> None:
    """Leftovers that cannot be listed cannot be removed, and would be published."""
    listing = published.list_files

    async def _list(artifact_id=None, version=None, **kw):
        if version == "stage":
            raise RuntimeError("listing timed out")
        return await listing(artifact_id, version=version, **kw)

    monkeypatch.setattr(published, "list_files", _list)

    with pytest.raises(RuntimeError, match="listing timed out") as raised:
        await _upload(published, "1.1.0", **V1)
    assert list(published.versions) == ["1.0.0"]
    assert "had opened a stage" in str(raised.value)


@pytest.mark.asyncio
async def test_a_concurrent_commit_during_the_read_is_not_called_an_open_stage(
    published, monkeypatch
) -> None:
    """Another uploader commits the id while this one reads. The message may only say what
    this upload did; whether a stage is open now is for the re-read to answer."""

    async def _taken(*a, **kw):
        await published.commit("ws/my-app", version="1.1.0")
        raise RuntimeError("get_file timed out")

    monkeypatch.setattr(published, "get_file", _taken)

    with pytest.raises(RuntimeError) as raised:
        await _upload(published, "1.1.0", **V1)

    text = str(raised.value)
    assert "had opened a stage" in text and "SOMETHING ELSE committed this id" in text
    assert "still OPEN" not in text and "uploading again uses it" not in text


@pytest.mark.asyncio
async def test_an_unreadable_previous_version_names_the_open_stage(
    published, monkeypatch
) -> None:
    """An open stage makes a pinned deploy resolve to the published version, so whoever gets
    this error has to be told that one was left behind."""

    async def _down(*a, **kw):
        raise RuntimeError("get_file timed out")

    monkeypatch.setattr(published, "get_file", _down)

    with pytest.raises(RuntimeError, match="get_file timed out") as raised:
        await _upload(published, "1.1.0", **V1)

    text = str(raised.value)
    assert "had opened a stage" in text
    assert "before any file was uploaded" in text
    assert list(published.versions) == ["1.0.0"]


def test_an_http_error_is_told_without_its_signed_url() -> None:
    request = httpx.Request("GET", "https://store.example/app.py?X-Amz-Signature=abc")
    response = httpx.Response(404, request=request)
    with pytest.raises(httpx.HTTPStatusError) as raised:
        response.raise_for_status()

    assert "X-Amz-Signature" in str(raised.value)  # what it would have shown
    assert artifact_utils._error_text(raised.value) == "HTTP 404"


@pytest.mark.asyncio
async def test_many_files_need_only_a_few_calls(published) -> None:
    """Each call costs the server about a second of CPU, whatever it asks for."""
    files = {f"data/{n}.txt": f"content {n}" for n in range(230)}
    await _upload(published, "1.1.0", **files)

    assert [len(call) for call in published.put_calls] == [100, 100, 31]
    stored = published.versions["1.1.0"]
    assert {name: stored[name].decode() for name in files} == files
    assert set(stored) == {"manifest.yaml", *files}


@pytest.mark.asyncio
async def test_a_url_is_not_asked_for_long_before_its_file_is_sent(
    published, monkeypatch
) -> None:
    monkeypatch.setattr("bioengine.utils.artifact_utils._BYTES_PER_PART", 1000)
    sizes = {"a": 700, "b": 400, "c": 5000, "d": 1, "e": 1}
    await _upload(published, "1.1.0", **{name: "x" * n for name, n in sizes.items()})

    parts = [["manifest.yaml", "a"], ["b"], ["c"], ["d", "e"]]
    assert published.put_calls == parts
    assert len(published.versions["1.1.0"]["c"]) == 5000


@pytest.mark.asyncio
async def test_the_file_that_is_refused_is_still_named(published) -> None:
    published.fail_put = {"bad.txt"}
    with pytest.raises(RuntimeError) as raised:
        await _upload(published, "1.1.0", **{"good.txt": "1", "bad.txt": "2"})

    assert "Failed to upload 1 file(s)" in str(raised.value)
    assert "Failed to get upload URL for 'bad.txt'" in str(raised.value)
    assert "good.txt" not in str(raised.value)
    assert "1.1.0" not in published.versions


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", ["mem://stage/one-url", {"manifest.yaml": None}])
async def test_a_server_without_this_form_is_asked_for_each_file(
    published, monkeypatch, answer
) -> None:
    one = published.put_file

    async def put_file(artifact_id=None, file_path=None, **kw):
        if isinstance(file_path, list):
            return answer
        return await one(artifact_id, file_path)

    monkeypatch.setattr(published, "put_file", put_file)
    await _upload(published, "1.1.0", **{"app.py": "one", "url": "two"})
    assert published.put_calls == ["manifest.yaml", "app.py", "url"]
    assert published.versions["1.1.0"]["app.py"] == b"one"


@pytest.mark.asyncio
@pytest.mark.parametrize("sent", [1, 5, 21])
async def test_nothing_is_sent_into_a_version_that_somebody_else_published(
    published, sent
) -> None:
    """Another client commits the same stage while this one still holds upload URLs."""
    count = []

    def commit_after(path):
        count.append(path)
        if len(count) == sent:
            published.announced = set(published.stage)  # it has sent all of its own
            published.versions["1.1.0"], published.stage = published.stage, None
            published.theirs = published.hashes("1.1.0")

    published.on_put = commit_after
    with pytest.raises(RuntimeError) as raised:
        await _upload(published, "1.1.0", **{f"f{n}.txt": "mine" for n in range(20)})

    assert len(count) == sent
    assert published.hashes("1.1.0") == published.theirs
    assert "COMMITTED BY SOMETHING ELSE" in str(raised.value)
    assert "1.1.0 appeared while this upload was running" in str(raised.value)


@pytest.mark.asyncio
async def test_an_upload_that_was_killed_does_not_block_the_next(published) -> None:
    """Hypha notes a file when it gives the URL, and commits nothing while one is missing."""

    class Killed(BaseException):
        pass

    def kill(path):
        raise Killed()

    published.on_put = kill
    with pytest.raises(Killed):
        await _upload(published, "1.1.0", **{f"f{n}.txt": "x" for n in range(20)})
    assert len(published.announced) == 21 and len(published.stage) == 1

    published.on_put = lambda path: None
    await _upload(published, "1.1.0", **{"other.txt": "y"})
    assert set(published.versions["1.1.0"]) == {"manifest.yaml", "other.txt"}
    assert set(published.versions["1.0.0"]) == {"manifest.yaml", *V1}


@pytest.mark.asyncio
async def test_a_file_is_not_sent_if_the_stage_cannot_be_read(published) -> None:
    """Not known is not open."""
    read = published.read

    async def no_answer(*args, **kwargs):
        raise TimeoutError()

    def lose(path):
        published.read = no_answer

    published.on_put = lose
    with pytest.raises(RuntimeError, match="Failed to upload 1 file"):
        await _upload(published, "1.1.0", **{"app.py": "one"})
    published.read = read
    assert list(published.stage) == ["manifest.yaml"]


@pytest.mark.asyncio
@pytest.mark.parametrize("what", ["published and staged again", "discarded"])
async def test_nothing_is_sent_when_the_stage_is_another_one(published, what) -> None:
    """The first leaves an open stage, the second no new version: each has one sign."""
    count = []

    def after_two(path):
        count.append(path)
        if len(count) == 2:
            if what != "discarded":
                published.versions["1.1.0"] = published.stage
            published.announced = set()
            published.stage = None if what == "discarded" else {}

    published.on_put = after_two
    with pytest.raises(RuntimeError, match="is no longer open for this upload"):
        await _upload(published, "1.1.0", **{f"f{n}.txt": "mine" for n in range(9)})
    assert len(count) == 2
