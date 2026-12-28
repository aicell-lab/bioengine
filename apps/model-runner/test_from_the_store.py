"""Large files of a model come from the store behind the zoo, in pieces, and not
through the zoo's one server. When the store does not give them, the server does."""

import asyncio
import logging
import os
import sys
import time
import types
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import model_cache.cache as cache_module  # noqa: E402
from model_cache import ModelCache  # noqa: E402

_BIG = bytes(range(251)) * 5000  # 1.25 MB, no two pieces alike
_FILES = {"rdf.yaml": b"id: m", "weights.pt": _BIG, "scripted.pt": _BIG[::-1]}
_SECRET = "Signature=do-not-tell"


@pytest.fixture
def net(tmp_path, monkeypatch):
    net = types.SimpleNamespace(
        link=f"https://store.example.org/v0/{{}}?{_SECRET}",
        number="151.101.0.223",
        server=[],
        store=[],
        store_answers=None,
        silent=None,
        at_once=0,
        most=0,
        now=1000.0,
        files=dict(_FILES),
        date=1.0,
    )

    async def answer(request):
        assert request.headers["accept-encoding"] == "identity"
        url = request.url
        if url.host == "hypha.aicell.io":
            path = url.path.removeprefix("/bioimage-io/artifacts/m")
            if not path:
                return httpx.Response(200, json={"manifest": {"status": "published"}})
            name = path.removeprefix("/files/")
            if not name:
                files = [
                    {
                        "name": n,
                        "type": "file",
                        "size": len(c),
                        "last_modified": net.date,
                    }
                    for n, c in net.files.items()
                ]
                return httpx.Response(200, json=files)
            direct = url.params.get("use_proxy") == "false"
            net.server.append((name, "link" if direct else "file"))
            assert url.params["stage"] == "false"
            if direct and net.link:
                return httpx.Response(307, headers={"location": net.link.format(name)})
            return httpx.Response(200, content=net.files[name])
        if net.silent:
            await net.silent(request)
        name = url.path.rsplit("/", 1)[-1]
        first, last = map(int, request.headers["range"][6:].split("-"))
        net.store.append((name, first))
        number = len(net.store)
        net.at_once += 1
        net.most = max(net.most, net.at_once)
        await asyncio.sleep(0.01)
        net.at_once -= 1
        good = httpx.Response(
            206,
            content=net.files[name][first : last + 1],
            headers={
                "content-range": f"bytes {first}-{last}/{len(net.files[name])}",
                "etag": "1",
            },
        )
        return net.store_answers(good, number) if net.store_answers else good

    async def getaddrinfo(loop, host, port):
        return [(0, 0, 0, "", (net.number, port))]

    client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **how: client(**how, transport=httpx.MockTransport(answer)),
    )
    monkeypatch.setattr(asyncio.BaseEventLoop, "getaddrinfo", getaddrinfo)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(ModelCache, "_PIECE", 100_000)
    monkeypatch.setattr(cache_module, "monotonic", lambda: net.now)
    sleep = net.sleep = asyncio.sleep
    monkeypatch.setattr(cache_module.asyncio, "sleep", lambda s: sleep(min(s, 0.01)))
    return net


async def _fetch(cache, policy="check"):
    async with await cache.get_model_package("m", False, False, policy) as package:
        return {n: (package.package_path / n).read_bytes() for n in _FILES}


def _play(net, steps):
    async def go():
        await steps(ModelCache(cache_size_in_gb=1, replica_id="a"))

    asyncio.run(asyncio.wait_for(go(), 30))


def _through(net, how):
    return sorted(name for name, way in net.server if way == how)


def test_large_files_come_from_the_store_in_pieces(net):
    async def steps(cache):
        assert await _fetch(cache) == _FILES

    _play(net, steps)
    assert _through(net, "file") == ["rdf.yaml"], "no large file through the server"
    assert _through(net, "link") == ["scripted.pt", "weights.pt"]
    assert len(net.store) == len(set(net.store)) == 2 * 13
    assert net.most == ModelCache._PIECES_AT_ONCE, "both files together"


def _status(code):
    return lambda good, n: httpx.Response(code)


def _raise(error):
    def answer(good, n):
        raise error(f"no {_SECRET}")

    return answer


def _cut(good, n):
    if n == 20:
        return httpx.Response(206, content=good.content[:-1], headers=good.headers)
    return good


def _other_version(good, n):
    if n == 20:
        good.headers["etag"] = "2"
    return good


def _too_long(good, n):
    return httpx.Response(206, content=good.content + b"x", headers=good.headers)


def _elsewhere(good, n):
    return httpx.Response(302, headers={"location": "https://hypha.aicell.io/x"})


def _another_size(good, n):
    good.headers["content-range"] = "bytes 0-1/2"
    return good


@pytest.mark.parametrize(
    "change",
    [
        {"store_answers": _status(403)},
        {"store_answers": _status(200)},
        {"store_answers": _raise(httpx.ConnectError)},
        {"store_answers": _raise(httpx.ReadTimeout)},
        {"store_answers": _cut},
        {"store_answers": _too_long},
        {"store_answers": _elsewhere},
        {"store_answers": _other_version},
        {"store_answers": _another_size},
        {"number": "10.0.0.7"},
        {"link": f"http://store.example.org/{{}}?{_SECRET}"},
        {"link": None},
    ],
    ids="403 whole unreachable silent cut long redirect version size inside http none".split(),
)
def test_when_the_store_fails_the_server_gives_the_file(net, caplog, change):
    vars(net).update(change)
    caplog.set_level(logging.DEBUG)

    async def steps(cache):
        assert await _fetch(cache) == _FILES

    _play(net, steps)
    assert _through(net, "file")[0] == "rdf.yaml"
    assert "weights.pt" in _through(net, "file") or "scripted.pt" in _through(
        net, "file"
    )
    assert _SECRET not in caplog.text, "a signed address opens the file"


def test_a_store_that_failed_is_left_alone_for_a_while(net):
    net.store_answers = _status(503)

    async def steps(cache):
        await _fetch(cache)
        net.server.clear()
        net.now += 599
        assert await _fetch(cache, "skip") == _FILES
        assert _through(net, "link") == []
        net.store_answers = None
        net.server.clear()
        net.now += 2
        assert await _fetch(cache, "skip") == _FILES
        assert _through(net, "file") == ["rdf.yaml"]

    _play(net, steps)


def test_a_moment_without_connection_is_survived(net):
    def answer(good, n):
        if n in (3, 7, 8):
            raise httpx.ReadError("reset")
        return good

    net.store_answers = answer

    async def steps(cache):
        assert await _fetch(cache) == _FILES

    _play(net, steps)
    assert _through(net, "file") == ["rdf.yaml"]


def test_a_new_and_shorter_file_replaces_the_old_one(net):
    async def steps(cache):
        await _fetch(cache)
        net.files["weights.pt"], net.date = _BIG[500:], 2.0
        net.now += 61
        assert (await _fetch(cache))["weights.pt"] == _BIG[500:]

    _play(net, steps)


def test_a_disk_that_takes_only_a_part_gets_the_rest_too(net, monkeypatch):
    pwrite = os.pwrite
    monkeypatch.setattr(
        cache_module.os, "pwrite", lambda f, data, at: pwrite(f, data[:7001], at)
    )

    async def steps(cache):
        assert await _fetch(cache) == _FILES

    _play(net, steps)
    assert _through(net, "file") == ["rdf.yaml"]


def test_a_full_disk_is_an_error_and_no_file(net, monkeypatch):
    def full(f, data, at):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(cache_module.os, "pwrite", full)

    async def steps(cache):
        assert await _fetch(cache) == _FILES, "the server's way writes by itself"

    _play(net, steps)


class _Drops(httpx.AsyncByteStream):
    """A slow line: the data of a piece come in ten parts."""

    def __init__(self, content, seen):
        self.content, self.seen = content, seen

    async def __aiter__(self):
        part = len(self.content) // 10 + 1
        for i in range(0, len(self.content), part):
            yield self.content[i : i + part]
            await self.seen()


def test_what_arrives_is_on_the_disk_at_once(net, tmp_path):
    """Another request takes a file for dead that does not grow."""
    grown = []

    async def seen():
        await asyncio.sleep(0.005)
        for f in (tmp_path / "models").glob(".temp_*/weights.pt"):
            grown.append(sum(b != 0 for b in f.read_bytes()[::1000]))

    def slowly(good, n):
        return httpx.Response(
            206, stream=_Drops(good.content, seen), headers=good.headers
        )

    net.store_answers = slowly

    async def steps(cache):
        assert await _fetch(cache) == _FILES

    _play(net, steps)
    assert len(set(grown)) > 2 * 13, "not only when a piece is whole"


def test_a_file_that_waits_for_its_turn_shows_that_it_lives(net, tmp_path, monkeypatch):
    monkeypatch.setattr(ModelCache, "_SIGN_OF_LIFE_S", 0.01)

    async def steps(cache):
        for _ in range(cache._PIECES_AT_ONCE):
            await cache._pieces.acquire()  # by another model
        job = asyncio.ensure_future(_fetch(cache))
        while not (files := list((tmp_path / "models").glob(".temp_*/weights.pt"))):
            await asyncio.sleep(0.01)
        long_ago = time.time() - 9999
        os.utime(files[0], (long_ago, long_ago))
        await asyncio.sleep(0.01)
        await asyncio.sleep(0.01)
        for _ in range(100):
            if files[0].stat().st_mtime > long_ago + 1:
                break
            await asyncio.sleep(0.01)
        assert files[0].stat().st_mtime > long_ago + 1
        for _ in range(cache._PIECES_AT_ONCE):
            cache._pieces.release()
        assert await job == _FILES

    _play(net, steps)


@pytest.mark.parametrize("busy", [False, True], ids=["slow line", "long queue"])
def test_a_slow_download_is_not_taken_over(net, monkeypatch, caplog, busy):
    """Two replicas want one model, and it takes much longer than a request waits
    for a file that does not grow."""
    monkeypatch.setattr(cache_module, "DOWNLOAD_POLL_S", 0.05)
    monkeypatch.setattr(ModelCache, "_SIGN_OF_LIFE_S", 0.01)

    def slowly(good, n):
        drops = _Drops(good.content, lambda: net.sleep(0.05))
        return httpx.Response(206, stream=drops, headers=good.headers)

    if not busy:
        net.store_answers = slowly

    async def steps(first):
        second = ModelCache(cache_size_in_gb=1, replica_id="b")
        first.timeout_threshold = second.timeout_threshold = 0.4
        if busy:  # by another model, for some time
            for _ in range(first._PIECES_AT_ONCE):
                await first._pieces.acquire()
        jobs = [asyncio.ensure_future(_fetch(first))]
        await net.sleep(0.1)
        jobs.append(asyncio.ensure_future(_fetch(second)))
        if busy:
            await net.sleep(1.5)
            for _ in range(first._PIECES_AT_ONCE):
                first._pieces.release()
        assert await asyncio.gather(*jobs) == [_FILES, _FILES]

    _play(net, steps)
    assert "taking over" not in caplog.text
    assert len(net.store) == 2 * 13, "every piece was fetched once"


@pytest.mark.parametrize("error", [httpx.ConnectTimeout, httpx.ReadTimeout, None])
def test_a_store_that_never_answers_is_given_up_soon(net, monkeypatch, caplog, error):
    """150 pieces, two replicas; every try of a piece ends only after some time. The
    limits have the proportions of the real ones."""
    monkeypatch.setattr(cache_module, "DOWNLOAD_POLL_S", 0.05)
    monkeypatch.setattr(ModelCache, "_PIECE", len(_BIG) // 149)
    monkeypatch.setattr(ModelCache, "_STORE_SILENT_S", 0.3)

    async def silent(request):
        await net.sleep(0.1 if error is httpx.ConnectTimeout else 0.6)
        if error is None:
            await net.sleep(60)
        raise error("no answer")

    net.silent = silent

    async def steps(first):
        second = ModelCache(cache_size_in_gb=1, replica_id="b")
        first.timeout_threshold = second.timeout_threshold = 2.4
        assert await asyncio.gather(_fetch(first), _fetch(second)) == [_FILES, _FILES]

    began = time.monotonic()
    _play(net, steps)
    assert time.monotonic() - began < 2.4
    assert "taking over" not in caplog.text
    assert _through(net, "file") == sorted(_FILES)


def test_one_silence_is_enough_for_all_files(net, monkeypatch):
    monkeypatch.setattr(ModelCache, "_STORE_SILENT_S", 0.3)
    net.files.update({f"part{i}.pt": _BIG for i in range(8)})
    net.silent = lambda request: net.sleep(60)

    async def steps(cache):
        assert await _fetch(cache) == _FILES

    began = time.monotonic()
    _play(net, steps)
    assert time.monotonic() - began < 1.5, "not 0.3 s for each file"


def test_the_queue_is_no_silence(net, monkeypatch):
    """Other files hold all places for longer than the store may be silent."""
    monkeypatch.setattr(ModelCache, "_STORE_SILENT_S", 0.2)

    async def steps(cache):
        for _ in range(cache._PIECES_AT_ONCE):
            await cache._pieces.acquire()
        job = asyncio.ensure_future(_fetch(cache))
        await net.sleep(0.6)
        for _ in range(cache._PIECES_AT_ONCE):
            cache._pieces.release()
        assert await job == _FILES

    _play(net, steps)
    assert _through(net, "file") == ["rdf.yaml"]


def test_nothing_is_written_after_the_file_is_closed(net, monkeypatch):
    """Its number may belong to another file by then."""
    is_open, late = set(), []
    os_open, os_close, pwrite = os.open, os.close, os.pwrite

    def opened(*how):
        number = os_open(*how)
        is_open.add(number)
        return number

    def closed(number):
        is_open.discard(number)
        os_close(number)

    def written(number, data, at):
        time.sleep(0.02)
        if number not in is_open:
            late.append(at)
            return len(data)
        return pwrite(number, data, at)

    monkeypatch.setattr(cache_module.os, "open", opened)
    monkeypatch.setattr(cache_module.os, "close", closed)
    monkeypatch.setattr(cache_module.os, "pwrite", written)
    net.store_answers = _cut

    async def steps(cache):
        assert await _fetch(cache) == _FILES
        await net.sleep(0.2)

    _play(net, steps)
    assert late == []
