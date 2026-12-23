"""A slow model download must not be deleted by the next request for that model.

Measured in production use: a 1.2 GB model at about 3.5 MB/s takes almost six
minutes. A second request for it declared the download dead after 240 s, deleted
its folder and started again; the first then failed on its missing folder, and
the next request began the same cycle.

A real ``ModelCache`` and a real HTTP client run here against a local server that
serves one file at a chosen pace. Only the time limits are shortened.
"""

import asyncio
import json
import sys
import time
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from model_cache import cache as cache_module  # noqa: E402
from model_cache.cache import ModelCache  # noqa: E402

CHUNK = b"x" * 20_000


class _Server:
    """Serves ``weights.pt`` in ``chunks`` pieces, ``pause`` seconds apart. With
    ``hang_after`` it sends that many pieces and then nothing more."""

    def __init__(self, chunks=10, pause=0.1, hang_after=None):
        self.chunks, self.pause, self.hang_after = chunks, pause, hang_after
        self.requests = 0
        self.handlers = set()

    async def __aenter__(self):
        self.server = await asyncio.start_server(self._serve, "127.0.0.1", 0)
        self.url = "http://127.0.0.1:%d" % self.server.sockets[0].getsockname()[1]
        return self

    async def __aexit__(self, *exc):
        self.server.close()
        for task in self.handlers:
            task.cancel()

    async def _serve(self, reader, writer):
        self.handlers.add(asyncio.current_task())
        try:
            await reader.readuntil(b"\r\n\r\n")
            self.requests += 1
            size = self.chunks * len(CHUNK)
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\n\r\n" % size)
            for i in range(self.chunks):
                if i == self.hang_after:
                    await asyncio.sleep(3600)
                writer.write(CHUNK)
                await writer.drain()
                await asyncio.sleep(self.pause)
            writer.close()
        except (ConnectionError, asyncio.IncompleteReadError):
            pass


def _cache(tmp_path, server, name, stale_after, max_wait=8.0):
    """One replica: its own ``ModelCache`` on the shared cache directory."""
    cache = object.__new__(ModelCache)  # no __init__: it scans the real HOME
    cache.cache_dir = tmp_path
    cache.cache_size_bytes = 10**9
    cache.replica_id = name
    cache.per_file_download_timeout = 60.0
    cache.timeout_threshold = stale_after
    cache.max_download_wait = max_wait

    class _Local(httpx.AsyncHTTPTransport):
        async def handle_async_request(self, request):
            request.url = httpx.URL(server.url + request.url.path)
            request.headers["host"] = "local"
            return await super().handle_async_request(request)

    cache.client = httpx.AsyncClient(transport=_Local(), timeout=60.0)

    async def files(model_id, stage=False):
        size = server.chunks * len(CHUNK)
        meta = {"name": "weights.pt", "type": "file", "size": size}
        return [{**meta, "last_modified": 1.0}]

    cache._fetch_file_list = files
    return cache


def _run(test):
    """A fault here tends to show as requests that wait for each other. Fail
    then, rather than hang the suite."""
    asyncio.run(asyncio.wait_for(test, 15))


def _complete(tmp_path, server):
    weights = tmp_path / "m" / "weights.pt"
    assert weights.stat().st_size == server.chunks * len(CHUNK)
    left = [p.name for p in tmp_path.iterdir() if p.name not in ("m", ".claims.lock")]
    assert left == [], "a marker or a temporary folder was left behind"
    return True


def test_a_growing_download_past_the_limit_is_waited_for(tmp_path):
    async def go():
        async with _Server(chunks=12, pause=0.25) as server:  # 3 s in all
            caches = [_cache(tmp_path, server, n, stale_after=1.0) for n in "abc"]
            first = asyncio.create_task(caches[0]._create_package("m", stage=False))
            await asyncio.sleep(0.3)
            await asyncio.gather(
                first, *(c._create_package("m", stage=False) for c in caches[1:])
            )
            assert server.requests == 1, "the model was downloaded once"
            assert _complete(tmp_path, server)

    _run(go())


def test_a_replica_that_starts_does_not_delete_a_growing_download(tmp_path):
    async def go():
        async with _Server(chunks=12, pause=0.25) as server:
            first = _cache(tmp_path, server, "a", stale_after=1.0)
            download = asyncio.create_task(first._create_package("m", stage=False))
            while not list(tmp_path.glob(".temp_*/weights.pt")):
                await asyncio.sleep(0.05)
            await asyncio.sleep(1.5)  # older than the limit, and still growing
            await _cache(tmp_path, server, "b", stale_after=1.0)._scan_cache_dir()
            await download
            assert _complete(tmp_path, server)

    _run(go())


def _abandoned(tmp_path, age):
    """What a process that died ``age`` seconds ago leaves behind."""
    import os

    started = time.time() - age
    marker = {"replica_id": "gone", "start_time": started, "model_id": "m"}
    (tmp_path / ".downloading_m.lock").write_text(json.dumps(marker))
    folder = tmp_path / f".temp_m_{int(started * 1000000)}"
    folder.mkdir()
    (folder / "weights.pt").write_bytes(b"half")
    for path in (folder / "weights.pt", folder):
        os.utime(path, (started, started))


def test_a_download_whose_process_is_gone_is_taken_over(tmp_path):
    """By one of several waiting requests; the others wait for that one."""

    async def go():
        async with _Server(chunks=4, pause=0.05) as server:
            _abandoned(tmp_path, age=60)
            caches = [_cache(tmp_path, server, n, stale_after=2.0) for n in "bcd"]
            await asyncio.gather(*(c._create_package("m", stage=False) for c in caches))
            assert server.requests == 1
            assert _complete(tmp_path, server)

    _run(go())


def test_a_download_that_stopped_growing_is_taken_over(tmp_path):
    async def go():
        async with _Server(chunks=6, pause=0.05, hang_after=3) as server:
            first = _cache(tmp_path, server, "a", stale_after=1.0)
            stuck = asyncio.create_task(first._create_package("m", stage=False))
            await asyncio.sleep(0.5)
            server.hang_after = None
            await _cache(tmp_path, server, "b", stale_after=1.0)._create_package(
                "m", stage=False
            )
            await stuck  # it stops, waits for "b" and has the model too
            assert server.requests == 2
            assert _complete(tmp_path, server)

    _run(go())


def test_the_wait_ends_with_an_error_that_says_what_is_happening(tmp_path):
    async def go():
        async with _Server(chunks=12, pause=0.25) as server:
            first = _cache(tmp_path, server, "a", stale_after=1.0)
            download = asyncio.create_task(first._create_package("m", stage=False))
            await asyncio.sleep(0.3)
            second = _cache(tmp_path, server, "b", stale_after=1.0, max_wait=1.5)
            with pytest.raises(RuntimeError, match="still being downloaded"):
                await second._create_package("m", stage=False)
            await download
            assert _complete(tmp_path, server), "the wait must not harm the download"

    _run(go())


def test_a_request_that_lost_its_claim_stops_and_waits(tmp_path):
    """The first process was only stuck. It wakes up while the request that took
    over is still downloading. It must leave that one's marker alone, must not
    download again, and gets the model from it."""

    async def go():
        async with _Server(chunks=12, pause=0.25) as server:
            first = _cache(tmp_path, server, "a", stale_after=1.0)
            marker = tmp_path / ".downloading_m.lock"
            second = seen = None
            real_renew, real_package = first._renew_claim, first._download_package

            def stuck(path, claim):
                # No growth until somebody else has taken over and is receiving.
                until = time.time() + 10
                while (
                    time.time() < until
                    and not (first._read_download_marker(marker) or {}).get(
                        "replica_id"
                    )
                    == "b"
                ):
                    time.sleep(0.05)
                time.sleep(0.5)
                return real_renew(path, claim)

            async def watched(*args):
                nonlocal seen
                try:
                    return await real_package(*args)
                finally:
                    held = first._read_download_marker(marker) or {}
                    seen = (held.get("replica_id"), second.done())

            first._renew_claim, first._download_package = stuck, watched
            lost = asyncio.create_task(first._create_package("m", stage=False))
            await asyncio.sleep(0.1)
            second = asyncio.create_task(
                _cache(tmp_path, server, "b", stale_after=1.0)._create_package(
                    "m", stage=False
                )
            )
            await asyncio.gather(lost, second)
            assert seen == ("b", False), "it ended while the new one was at work"
            assert server.requests == 1, "only the new one downloaded"
            assert _complete(tmp_path, server)

    _run(go())


@pytest.mark.parametrize("update", [False, True], ids=["new", "update"])
def test_a_slow_download_is_not_taken_for_dead_once_it_has_finished(tmp_path, update):
    """Between the move into place and the release of the claim there is no
    download folder left to look at. The release is held up here to hit that gap.
    Requests to the server do not show the fault: a second pass copies the files
    and downloads nothing. So the passes are counted."""
    if update:
        (tmp_path / "m").mkdir()
        (tmp_path / "m" / "weights.pt").write_bytes(b"old")
        meta = json.dumps({"weights.pt": 0.5})
        (tmp_path / "m" / ".file_metadata.json").write_text(meta)

    async def go():
        async with _Server(chunks=12, pause=0.25) as server:
            passes = []
            caches = [_cache(tmp_path, server, n, stale_after=1.0) for n in "ab"]

            def watch(cache):
                real_files, real_drop = cache._download_model_files, cache._drop_claim

                async def files(**kw):
                    passes.append(cache.replica_id)
                    return await real_files(**kw)

                def drop(marker, claim, *args):
                    if claim["replica_id"] == cache.replica_id:
                        time.sleep(0.6)
                    return real_drop(marker, claim, *args)

                cache._download_model_files, cache._drop_claim = files, drop

            for cache in caches:
                watch(cache)
            first = asyncio.create_task(caches[0]._create_package("m", stage=False))
            await asyncio.sleep(0.3)
            await asyncio.gather(first, caches[1]._create_package("m", stage=False))
            assert passes == ["a"]
            assert _complete(tmp_path, server)

    _run(go())


def test_a_download_that_finishes_while_it_is_being_judged_is_not_repeated(tmp_path):
    """The waiting request reads the claim, the download finishes and releases it,
    and only then does the request look for growth. It finds neither a folder nor
    a marker, which must not read as "dead"."""

    async def go():
        async with _Server(chunks=8, pause=0.25) as server:  # 2 s in all
            passes, begun = [], time.time()
            caches = [_cache(tmp_path, server, n, stale_after=1.0) for n in "ab"]
            marker = tmp_path / ".downloading_m.lock"
            real_look = ModelCache._last_growth

            def late_look(*paths):
                # From 1.3 s on, when only growth still speaks for the download.
                while time.time() - begun > 1.3 and marker.exists():
                    time.sleep(0.02)
                return real_look(*paths)

            caches[1]._last_growth = late_look
            for cache in caches:

                async def files(_real=cache._download_model_files, **kw):
                    passes.append(1)
                    return await _real(**kw)

                cache._download_model_files = files
            first = asyncio.create_task(caches[0]._create_package("m", stage=False))
            await asyncio.sleep(0.3)
            await asyncio.gather(first, caches[1]._create_package("m", stage=False))
            assert len(passes) == 1
            assert _complete(tmp_path, server)

    _run(go())


def test_a_folder_that_vanishes_while_it_is_listed_is_not_an_error(tmp_path):
    folder = tmp_path / "gone"
    folder.mkdir()
    marker = tmp_path / "marker"
    marker.write_text("x")

    class _Vanishing(type(folder)):
        def rglob(self, pattern):
            raise FileNotFoundError(str(self))

    when = marker.stat().st_mtime
    folder.rmdir()
    assert ModelCache._last_growth(marker, _Vanishing(folder)) == when
    assert ModelCache._last_growth(folder) == 0.0


def test_only_the_judged_claim_is_dropped(tmp_path):
    """Two requests can find the same claim dead. The slower one must not remove
    the claim that the faster one has made since."""
    cache = object.__new__(ModelCache)
    cache.cache_dir = tmp_path
    marker = tmp_path / ".downloading_m.lock"
    dead, new = {"start_time": 1.0}, {"start_time": 2.0}
    marker.write_text(json.dumps(dead))
    assert cache._drop_claim(marker, dead) is True and not marker.exists()
    marker.write_text(json.dumps(dead))
    judged_on = ModelCache._last_growth(marker) - 5
    assert cache._drop_claim(marker, dead, judged_on) is False, "renewed since"
    marker.write_text(json.dumps(new))
    assert cache._drop_claim(marker, dead) is False
    assert json.loads(marker.read_text()) == new


def test_a_full_cache_with_nothing_to_evict_is_retried(tmp_path):
    """The retry waits a random time, and ``random`` was never imported."""
    cache = object.__new__(ModelCache)
    cache.cache_size_bytes = 100
    looks = []

    async def full():
        looks.append(1)
        busy = {"model_id": "x", "size_bytes": 100, "is_locked": True}
        return [{**busy, "is_downloading": False, "last_access": 0}]

    cache._get_cached_models_info = full
    asyncio.run(cache._ensure_cache_space("m", 10, max_retries=2, retry_delay=0))
    assert len(looks) == 2


@pytest.fixture(autouse=True)
def _quick_polls(monkeypatch):
    """Poll ten times a second instead of every two seconds."""
    monkeypatch.setattr(cache_module, "DOWNLOAD_POLL_S", 0.1, raising=False)
