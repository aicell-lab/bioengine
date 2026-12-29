"""``cache="skip"`` fetches a model anew. Nobody who uses the model may notice.

Seen in production on 2026-12-29: the folder was removed at once, and a test that
ran at that moment ended with "No such file or directory". A healthy model was
reported as failed.
"""

import asyncio
import time

import pytest

from model_cache import cache as cache_module
from model_cache.package import BioimageioPackage
from test_slow_download import CHUNK, _cache, _run, _Server


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setattr(cache_module, "DOWNLOAD_POLL_S", 0.05)


def _replica(tmp_path, server, name="a"):
    cache = _cache(tmp_path, server, name, stale_after=5.0)
    cache.drafts, cache._looked_at = None, {}

    async def published(*args, **kwargs):
        pass

    cache._check_model_published_status = published
    return cache


def _whole(tmp_path, server):
    weights = tmp_path / "m" / "weights.pt"
    return weights.exists() and weights.stat().st_size == server.chunks * len(CHUNK)


def _left(tmp_path):
    return [p.name for p in tmp_path.iterdir() if p.name not in ("m", ".claims.lock")]


async def _use(tmp_path, server, package, seconds):
    """A run: it reads its files all the time, always of the same folder."""
    async with package:
        folder, end = (tmp_path / "m").stat().st_ino, time.monotonic() + seconds
        while time.monotonic() < end:
            assert _whole(tmp_path, server), "the files are gone in the middle of a run"
            assert (tmp_path / "m").stat().st_ino == folder, "another folder"
            await asyncio.sleep(0.01)
    return time.monotonic()


@pytest.mark.parametrize("cached", ["skip", "check"])
def test_a_run_keeps_its_files_while_another_fetches_them_anew(tmp_path, cached):
    """``check`` as well, when the author has changed a file."""

    async def go():
        async with _Server(chunks=4, pause=0.05) as server:
            user, other = _replica(tmp_path, server), _replica(tmp_path, server, "b")
            package = await user.get_model_package("m", False, False)
            run = asyncio.create_task(_use(tmp_path, server, package, 1.5))
            await asyncio.sleep(0.1)
            if cached == "check":
                files = other._fetch_file_list

                async def changed(*args, **kwargs):
                    return [{**f, "last_modified": 2.0} for f in await files(*args)]

                other._fetch_file_list = changed
            old = (tmp_path / "m").stat().st_ino
            await other.get_model_package("m", False, False, cache=cached)
            assert run.done() and await run <= time.monotonic(), "it waited for the run"
            assert (tmp_path / "m").stat().st_ino != old, "and then took its place"
            assert server.requests == 2 and _whole(tmp_path, server)
            assert _left(tmp_path) == []
            assert not list((tmp_path / "m").glob(".in_use_*"))

    _run(go())


def test_two_who_fetch_it_anew_at_once_both_get_whole_files(tmp_path):
    async def go():
        async with _Server(chunks=4, pause=0.05) as server:
            await _replica(tmp_path, server).get_model_package("m", False, False)

            async def one(name, later):
                await asyncio.sleep(later)
                cache = _replica(tmp_path, server, name)
                package = await cache.get_model_package("m", False, False, cache="skip")
                await _use(tmp_path, server, package, 0.6)

            # The second at the same moment, the third when the first has begun to use it.
            await asyncio.gather(one("b", 0), one("c", 0), one("d", 0.5))
            assert _whole(tmp_path, server) and _left(tmp_path) == []

    _run(go())


def test_who_waits_for_a_run_is_not_taken_for_dead(tmp_path):
    """Its download is complete and does not grow any more, for longer than the limit."""

    async def go():
        async with _Server(chunks=2, pause=0) as server:
            package = await _replica(tmp_path, server).get_model_package(
                "m", False, False
            )
            run = asyncio.create_task(_use(tmp_path, server, package, 2.5))
            await asyncio.sleep(0.05)
            others = [_replica(tmp_path, server, name) for name in "bc"]
            for cache in others:
                cache.timeout_threshold = 1.3
            await asyncio.gather(
                *(c.get_model_package("m", False, False, cache="skip") for c in others)
            )
            assert run.done() and server.requests == 2, "one of them did it for both"
            assert _whole(tmp_path, server) and _left(tmp_path) == []

    _run(go())


def test_everything_is_fetched_although_nothing_has_changed(tmp_path):
    async def go():
        async with _Server(chunks=2, pause=0) as server:
            cache = _replica(tmp_path, server)
            await cache.get_model_package("m", False, False)
            (tmp_path / "m" / ".test_cache.json").write_text("{}")
            (tmp_path / "m" / "weights.pt").write_bytes(b"broken")
            await cache.get_model_package("m", False, False, cache="skip")
            assert server.requests == 2 and _whole(tmp_path, server)
            assert not (tmp_path / "m" / ".test_cache.json").exists()

    _run(go())


def test_a_fetch_that_fails_leaves_the_old_copy(tmp_path):
    async def go():
        async with _Server(chunks=2, pause=0) as server:
            cache = _replica(tmp_path, server)
            await cache.get_model_package("m", False, False)

            async def fails(*args, **kwargs):
                raise OSError("no network")

            cache._download_file = fails
            with pytest.raises(RuntimeError, match="no network"):
                await cache.get_model_package("m", False, False, cache="skip")
            assert _whole(tmp_path, server) and _left(tmp_path) == []

    _run(go())


def test_it_does_not_wait_for_ever(tmp_path, monkeypatch):
    """The mark of the one who is still there goes along: his copy is not evicted."""
    monkeypatch.setattr(cache_module, "WAIT_FOR_USERS_S", 0.3)

    async def go():
        async with _Server(chunks=2, pause=0) as server:
            cache = _replica(tmp_path, server)
            package = await cache.get_model_package("m", False, False)
            async with package:
                began = time.monotonic()
                await cache.get_model_package("m", False, False, cache="skip")
                assert 0.3 <= time.monotonic() - began < 3
                assert (await cache._get_cached_models_info())[0]["is_locked"]
            assert not (await cache._get_cached_models_info())[0]["is_locked"]

    _run(go())


@pytest.mark.parametrize("age, locked, stays", [(5, 1, 1), (700, 0, 1), (90000, 0, 0)])
def test_the_marks_of_a_crash_go_after_a_day(tmp_path, age, locked, stays):
    async def go():
        async with _Server(chunks=1, pause=0) as server:
            cache = _replica(tmp_path, server)
            await cache.get_model_package("m", False, False)
            mark = tmp_path / "m" / f".in_use_gone_{int((time.time() - age) * 1e6)}"
            mark.touch()
            began = time.monotonic()
            if not locked:
                await cache.get_model_package("m", False, False, cache="skip")
                assert time.monotonic() - began < 2, "nobody waits for a crash"
                mark.touch()
            info = await cache._get_cached_models_info()
            assert info[0]["is_locked"] == bool(locked)
            assert mark.exists() == bool(stays)

    _run(go())


def test_the_mark_is_the_one_of_the_package(tmp_path):
    """Name and age are read in another file than they are written."""

    async def go():
        async with _Server(chunks=1, pause=0) as server:
            cache = _replica(tmp_path, server)
            package = await cache.get_model_package("m", False, False)
            assert isinstance(package, BioimageioPackage)
            async with package:
                ((_, age),) = cache._marks(tmp_path / "m")
                assert 0 <= age < 5

    _run(go())


def test_an_old_copy_that_cannot_be_removed_is_removed_later(tmp_path, monkeypatch):
    """On a network disk, while somebody still has a file of it open."""
    remove, stuck = cache_module.shutil.rmtree, [True]

    def rmtree(folder, *args, **kwargs):
        if stuck[0] and ".backup_" in str(folder):
            raise OSError(39, "Directory not empty", str(folder))
        remove(folder, *args, **kwargs)

    monkeypatch.setattr(cache_module.shutil, "rmtree", rmtree)

    async def go():
        async with _Server(chunks=2, pause=0) as server:
            cache = _replica(tmp_path, server)
            await cache.get_model_package("m", False, False)
            await cache.get_model_package("m", False, False, cache="skip")
            assert _whole(tmp_path, server) and server.requests == 2
            assert [name.split("_")[0] for name in _left(tmp_path)] == [".backup"]
            await cache._scan_cache_dir()
            assert len(_left(tmp_path)) == 1, "a start does not fail either"
            stuck[0] = False
            await cache._scan_cache_dir()
            assert _left(tmp_path) == []

    _run(go())


def test_the_old_copy_needs_no_room(tmp_path, monkeypatch):
    """The new one takes its place. Else a fetch waits a minute, or throws out others."""

    async def go():
        async with _Server(chunks=2, pause=0) as server:
            cache = _replica(tmp_path, server)
            for model in ("other", "m"):
                await cache.get_model_package(model, False, False)
            size = server.chunks * len(CHUNK)
            cache.cache_size_bytes = int(size * 2.5)
            began = time.monotonic()
            await cache.get_model_package("m", False, False, cache="skip")
            assert time.monotonic() - began < 3 and (tmp_path / "other").exists()
            cache.cache_size_bytes = int(size * 1.5)
            await cache.get_model_package("m", False, False, cache="skip")
            assert not (tmp_path / "other").exists() and _whole(tmp_path, server)

    _run(go())


def test_the_old_copy_may_be_gone_when_the_wait_is_over(tmp_path):
    """Another model needed its room as soon as nobody used it any more."""

    async def go():
        async with _Server(chunks=2, pause=0) as server:
            cache = _replica(tmp_path, server)
            await cache.get_model_package("m", False, False)

            async def wait(folder, renew_claim):
                await _replica(tmp_path, server, "b")._remove_package(folder)
                return []

            cache._wait_for_users = wait
            await cache.get_model_package("m", False, False, cache="skip")
            assert _whole(tmp_path, server) and _left(tmp_path) == []

    _run(go())
