"""Large files of a model come from the store behind the zoo, in pieces, and not
through the zoo's one server. When the store does not give them, the server does."""

import asyncio
import logging
import sys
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
    sleep = asyncio.sleep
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
        {"store_answers": _other_version},
        {"store_answers": _another_size},
        {"number": "10.0.0.7"},
        {"link": f"http://store.example.org/{{}}?{_SECRET}"},
        {"link": None},
    ],
    ids="403 whole unreachable silent cut version size inside http none".split(),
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
