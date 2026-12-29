"""Weights through the Hypha server come in small pieces, against a real HTTP server."""

import hashlib
import http.server
import threading

import pytest

import pool_links
import weights_download

FILE = hashlib.sha256(b"x").digest() * 4000  # 128 000 bytes
PART = 30_000


class _Server:
    """Answers ranges like the store does. *broken*: what to do at which request."""

    def __init__(self, broken=None, ranges=True, etag=lambda n: '"one"'):
        self.asked, outer = [], self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                given = self.headers.get("Range")
                outer.asked.append((given, self.headers.get("Accept-Encoding")))
                n = len(outer.asked)
                act = (broken or {}).get(n)
                if isinstance(act, int):
                    self.send_error(act)
                    return
                if not ranges:
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(FILE)))
                    self.end_headers()
                    self.wfile.write(FILE)
                    return
                a, b = map(int, given.removeprefix("bytes=").split("-"))
                b = min(b, len(FILE) - 1)
                body = FILE[a : b + 1]
                shift = 1 if act == "other bytes" else 0
                self.send_response(206)
                size = len(FILE) + shift
                self.send_header("Content-Range", f"bytes {a + shift}-{b}/{size}")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("ETag", etag(n))
                self.end_headers()
                self.wfile.write(body[:100] if act == "cut" else body)

        self.http = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.http.server_port}/w?X-Amz-Signature=SECRET"
        threading.Thread(target=self.http.serve_forever, daemon=True).start()

    def get(self, **more):
        waits, lines = [], []
        out = weights_download.in_pieces(
            self.url, part_bytes=PART, sleep=waits.append, log=lines.append, **more
        )
        return out, waits, lines


def test_the_file_arrives_WHOLE_in_small_pieces_with_a_pause_between():
    server = _Server()
    out, waits, lines = server.get()
    assert out == FILE and not lines
    ranges = [r for r, _ in server.asked]
    assert ranges == [f"bytes={a}-{a + PART - 1}" for a in range(0, len(FILE), PART)]
    assert {packed for _, packed in server.asked} == {"identity"}
    assert waits == [weights_download.PART_PAUSE_S] * 4 and waits[0] >= 3


def test_a_piece_is_20_MIB():
    assert weights_download.PART_BYTES == 20 * 1024 * 1024


@pytest.mark.parametrize("fault", ["cut", 500, 504, 429, 404, "other bytes"])
def test_a_piece_that_FAILS_is_asked_for_again_alone(fault):
    server = _Server(broken={2: fault, 4: fault})
    out, waits, lines = server.get()
    assert out == FILE and len(server.asked) == 5 + 2 and len(lines) == 2
    assert server.asked[1] == server.asked[2]
    assert "SECRET" not in "".join(lines)


def test_after_some_tries_it_GIVES_UP():
    server = _Server(broken=dict.fromkeys(range(2, 99), 503))
    with pytest.raises(Exception, match="503"):
        server.get()
    assert len(server.asked) == 1 + weights_download.PART_ATTEMPTS


def test_a_server_WITHOUT_ranges_is_taken_as_it_is():
    server = _Server(ranges=False)
    assert server.get()[0] == FILE and len(server.asked) == 1


def test_a_file_that_CHANGES_meanwhile_is_no_file():
    server = _Server(etag=lambda n: '"one"' if n < 3 else '"two"')
    with pytest.raises(weights_download.Incomplete, match="changed"):
        server.get()


@pytest.fixture
def pieces(monkeypatch):
    asked = []

    def in_pieces(url, log, stopped=None):
        asked.append(url)
        return b"in pieces"

    monkeypatch.setattr(weights_download, "in_pieces", in_pieces)
    return asked


SERVER_LINK = f"https://{pool_links.HYPHA}/s3/w.pt?X-Amz-Signature=SECRET"


def test_a_MEMBER_of_a_merge_comes_in_pieces_only_through_the_server(
    pieces, monkeypatch
):
    import io
    import urllib.request

    import runtime_cellpose

    cls = runtime_cellpose.CellposeRuntime
    cls = getattr(cls, "func_or_class", cls)
    assert cls._download_member(SERVER_LINK) == b"in pieces"

    class Whole(io.BytesIO):
        headers = {"Content-Length": "5"}

    monkeypatch.setattr(urllib.request, "urlopen", lambda url, timeout: Whole(b"whole"))
    assert cls._download_member("https://store.example/w.pt") == b"whole"
    assert pieces == [SERVER_LINK]


@pytest.mark.asyncio
@pytest.mark.parametrize("direct", [True, False])
async def test_the_START_from_a_pool_comes_in_pieces_only_through_the_server(
    pieces, direct
):
    import httpx

    import entry

    class App:
        async def _http_retry(self, method, url, timeout):
            return httpx.Response(200, content=b"whole")

    link = "https://store.example/w.pt" if direct else SERVER_LINK
    pool_links.keep("s", link)
    got = await entry._start_weights(App(), "s", "pool:w/p@v1")
    assert got == (b"whole" if direct else b"in pieces")
    assert pieces == ([] if direct else [SERVER_LINK])


@pytest.mark.asyncio
async def test_a_link_of_the_server_that_is_REFUSED_is_named_without_it(monkeypatch):
    import urllib.error

    import entry

    def refuse(url, log, stopped=None):
        raise urllib.error.HTTPError(url, 403, "Forbidden", {}, None)

    monkeypatch.setattr(weights_download, "in_pieces", refuse)
    pool_links.keep("s", SERVER_LINK)
    with pytest.raises(Exception) as told:
        await entry._start_weights(None, "s", "pool:w/p@v1")
    assert "403" in str(told.value) and "pool:w/p@v1" in str(told.value)
    assert "SECRET" not in str(told.value) and told.value.__cause__ is None


def test_a_download_that_nobody_waits_for_ENDS_after_the_piece_under_way():
    server = _Server()
    with pytest.raises(weights_download.Stopped):
        server.get(stopped=lambda: len(server.asked) >= 2)
    assert len(server.asked) == 2


@pytest.mark.asyncio
async def test_a_run_that_is_STOPPED_ends_its_download(monkeypatch):
    import asyncio
    import threading

    import entry

    began, ended = threading.Event(), threading.Event()

    def in_pieces(url, log, stopped):
        began.set()
        for _ in range(1000):
            if stopped():
                ended.set()
                return b""
            threading.Event().wait(0.005)

    monkeypatch.setattr(weights_download, "in_pieces", in_pieces)
    run = asyncio.create_task(entry._through_the_server(SERVER_LINK))
    assert await asyncio.to_thread(began.wait, 5)
    run.cancel()
    with pytest.raises(asyncio.CancelledError):
        await run
    assert await asyncio.to_thread(ended.wait, 3)


@pytest.mark.parametrize("ranges", [True, False])
def test_a_STREAM_gives_the_same_bytes_piece_by_piece(ranges):
    server = _Server(ranges=ranges)
    stream = weights_download.Stream(server.url, part_bytes=PART, sleep=lambda s: None)
    got = [stream.read(7000)]
    assert len(server.asked) == 1 and len(got[0]) == 7000
    while got[-1]:
        got.append(stream.read(7000))
    assert b"".join(got) == FILE and stream.read(7000) == b""
    stream.close()


def test_the_MIRROR_of_a_base_model_comes_in_pieces_only_through_the_server(
    monkeypatch,
):
    import urllib.request

    import runtime

    monkeypatch.setattr(urllib.request, "urlopen", lambda url, timeout: "whole")
    assert runtime._open_url_stream("https://store.example/w.pt") == "whole"
    assert isinstance(runtime._open_url_stream(SERVER_LINK), weights_download.Stream)


@pytest.mark.asyncio
async def test_a_link_through_the_server_OUTLIVES_a_merge_of_slow_downloads(
    monkeypatch,
):
    asked = []

    class Hypha:
        async def get_file(self, artifact_id, file_path, **more):
            asked.append(more)
            return SERVER_LINK

    monkeypatch.setattr(pool_links, "LINKS", pool_links.SERVER)
    assert await pool_links.get(Hypha(), "ws/pool", "w.pt") == SERVER_LINK
    assert asked == [{"expires_in": 6 * 3600}]


@pytest.mark.asyncio
@pytest.mark.parametrize("direct", [True, False])
async def test_the_weights_of_a_SCORING_and_of_a_model_have_one_way(pieces, direct):
    import entry

    class App:
        async def _get_verified(self, url, timeout):
            return b"whole"

    link = "https://store.example/w.pt" if direct else SERVER_LINK
    assert await entry._weights_from(App(), link) == (
        b"whole" if direct else b"in pieces"
    )
    assert pieces == ([] if direct else [SERVER_LINK])


def test_there_is_NO_SECOND_WAY_for_weights_in_the_entry():
    """Every download that waits ten minutes is one of weights, and each stands in a
    function that asks first which way the link goes."""
    import ast
    from pathlib import Path

    tree = ast.parse((Path(pool_links.__file__).parent / "entry.py").read_text())
    found = {}
    for f in ast.walk(tree):
        if not isinstance(f, ast.AsyncFunctionDef):
            continue
        for call in ast.walk(f):
            if not isinstance(call, ast.Call):
                continue
            name = getattr(call.func, "attr", "")
            long = any(
                k.arg == "timeout" and ast.unparse(k.value) == "600.0"
                for k in call.keywords
            )
            get = name == "_get_verified" or (
                name == "_http_retry"
                and call.args
                and ast.unparse(call.args[0]) == "'GET'"
            )
            if get and long:
                found[f.name] = "pool_links.way_of(url)" in ast.unparse(f)
    # `_download` of a merge reads the manifest of a version, a small text.
    assert found.pop("_download") is False
    found.pop("_aggregate", None)
    assert found == {"_start_weights": True, "_weights_from": True}
