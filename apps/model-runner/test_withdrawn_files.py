"""The copy of a published model has the published files: not those of a draft that
somebody tests, and not those of a change that the author has taken back."""

import asyncio
import json
import sys
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from model_cache.cache import ModelCache  # noqa: E402


class _Zoo:
    """The zoo's server with one model: ``published`` and ``staged`` are its files
    as (content, date). ``fetched`` counts the files it has sent."""

    def __init__(self, published, staged=None):
        self.published, self.staged, self.fetched = published, staged, []

    def __call__(self, request):
        draft = request.url.params["stage"] == "true"
        files = self.staged if draft else self.published
        path = request.url.path.removeprefix("/bioimage-io/artifacts/m")
        # Nobody may have to compress weights for us.
        assert request.headers["accept-encoding"] == "identity"
        if files is None or (name := path.removeprefix("/files/")) not in ("", *files):
            return httpx.Response(404, json={"detail": "not found"})
        if not path:
            return httpx.Response(200, json={"manifest": {"status": "published"}})
        if name:
            self.fetched.append(name)
            return httpx.Response(200, content=files[name][0])
        return httpx.Response(
            200,
            json=[
                {"name": n, "type": "file", "size": len(c), "last_modified": date}
                for n, (c, date) in files.items()
            ],
        )


def _cache(home, zoo, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: home)
    client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **how: client(**how, transport=httpx.MockTransport(zoo)),
    )
    return ModelCache(cache_size_in_gb=1, replica_id="a")


async def _content(cache, stage=False, policy="check"):
    async with await cache.get_model_package("m", stage, True, policy) as package:
        folder = Path(package.source).parent
        assert folder.name == "m", "the program of a model is known by this name"
        files = {p.name: p.read_bytes() for p in folder.iterdir() if p.name[0] != "."}
        return files, package.latest_remote_modified, folder


_OLD = {"rdf.yaml": (b"id: m", 1.0), "out.npy": (b"published", 1.0)}
_DRAFT = {"rdf.yaml": (b"id: m # new", 5.0), "out.npy": (b"draft", 5.0)}


def _bytes(files):
    return {name: content for name, (content, _) in files.items()}


@pytest.mark.parametrize("draft_first", [True, False])
@pytest.mark.parametrize("draft", ["check", "skip", "reuse"])
@pytest.mark.parametrize("published", ["check", "skip", "reuse"])
def test_a_draft_and_the_published_model_never_meet(
    tmp_path, monkeypatch, draft_first, draft, published
):
    async def go():
        cache = _cache(tmp_path, _Zoo(_OLD, _DRAFT), monkeypatch)
        calls = [(True, draft), (False, published)] * 2
        for stage, policy in calls if draft_first else calls[1:]:
            files, date, folder = await _content(cache, stage, policy)
            assert files == _bytes(_DRAFT if stage else _OLD)
            assert date == (5.0 if stage else 1.0)
            (folder / ".test_cache.json").write_text("a report belongs to its folder")
        assert folder == tmp_path / "models" / "m"

    asyncio.run(asyncio.wait_for(go(), 20))


@pytest.mark.parametrize(
    "dates, fetched",
    [((5.0, 1.0), 2), ((1.0, 5.0), 2), ((5.0, 5.0), 1)],
    ids=["taken back", "changed", "the same"],
)
def test_the_copy_follows_the_published_files(tmp_path, monkeypatch, dates, fetched):
    """After a change is taken back, the files have their older dates again."""

    async def go():
        zoo = _Zoo({})
        cache = _cache(tmp_path, zoo, monkeypatch)
        for date in dates:
            zoo.published = {"rdf.yaml": (b"of %d" % date, date)}
            files, version, folder = await _content(cache)
            assert files == _bytes(zoo.published) and version == date
        assert len(zoo.fetched) == fetched
        kept = json.loads((folder / ".file_metadata.json").read_text())
        assert kept == {"rdf.yaml": dates[-1]}

    asyncio.run(asyncio.wait_for(go(), 20))
