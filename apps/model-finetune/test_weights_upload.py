"""A large weights file goes to S3 in parts, so the gateway's request timeout cannot fail it.

A 1.2 GB Cellpose-SAM checkpoint sent as ONE presigned PUT through the Hypha gateway
got HTTP 504 at about 90 s; the same file in 20 MiB parts went through. The arms
below pin the pieces of the fix:

* ``weights_upload.put_parts`` sends exactly the bytes of the file, part by part,
  uses only the parts the file needs, retries a refused part on its own, and
  refuses an upload it could not complete;
* the entry mints a multipart target whenever a file is larger than one part or of
  unknown size, completes it with the parts the sender reported, and refuses to
  complete one the sender did not report;
* the runtime dispatches on the target, so a contribution or a merged soup uses
  the multipart path the entry minted.

The gateway arm runs a real local HTTP server that refuses any request body over a
size limit with 504, as the gateway refuses any request over its time limit. The
single PUT fails there and the multipart upload of the same file succeeds, so the
arm can tell the two paths apart.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.error import HTTPError

import pytest

sys.path.insert(0, str(Path(__file__).parent))

import weights_upload  # noqa: E402

MIB = 1024 * 1024


def _target(n_parts: int, part_bytes: int, upload_id: str = "u-1") -> Dict[str, Any]:
    return weights_upload.multipart_target(
        {
            "upload_id": upload_id,
            "parts": [
                {"part_number": i, "url": f"https://s3.invalid/part/{i}"}
                for i in range(1, n_parts + 1)
            ],
        },
        part_bytes=part_bytes,
    )


def _file(tmp_path: Path, n_bytes: int) -> Path:
    p = tmp_path / "weights.pt"
    p.write_bytes(os.urandom(n_bytes))
    return p


# === put_parts ===========================================================


def test_parts_reassemble_to_the_file_and_only_needed_parts_are_sent(tmp_path):
    f = _file(tmp_path, 5 * MIB + 123)
    sent: Dict[str, bytes] = {}

    def put(url: str, data: bytes, timeout: float) -> str:
        sent[url] = data
        return f'"etag-{url.rsplit("/", 1)[1]}"'

    # 20 URLs minted, as for a file of unknown size; the file needs 6.
    out = weights_upload.put_parts(f, _target(20, MIB), put=put, sleep=lambda s: None)

    assert out["upload_id"] == "u-1"
    assert [p["part_number"] for p in out["parts"]] == [1, 2, 3, 4, 5, 6]
    assert [p["etag"] for p in out["parts"]] == [f'"etag-{i}"' for i in range(1, 7)]
    assert len(sent) == 6, "a part the file does not need was sent"
    body = b"".join(sent[f"https://s3.invalid/part/{i}"] for i in range(1, 7))
    assert body == f.read_bytes()
    assert all(len(sent[f"https://s3.invalid/part/{i}"]) == MIB for i in range(1, 6))


def test_a_file_smaller_than_one_part_is_one_request(tmp_path):
    f = _file(tmp_path, 1000)
    calls: List[str] = []
    out = weights_upload.put_parts(
        f,
        _target(205, weights_upload.PART_BYTES),
        put=lambda u, d, t: calls.append(u) or '"e"',
        sleep=lambda s: None,
    )
    assert calls == ["https://s3.invalid/part/1"]
    assert out["parts"] == [{"part_number": 1, "etag": '"e"'}]


def test_a_refused_part_is_retried_on_its_own(tmp_path):
    f = _file(tmp_path, 3 * MIB)
    calls: List[str] = []
    failed = {"done": False}

    def put(url: str, data: bytes, timeout: float) -> str:
        calls.append(url)
        if url.endswith("/2") and not failed["done"]:
            failed["done"] = True
            raise HTTPError(url, 504, "Gateway Timeout", {}, None)
        return '"e"'

    out = weights_upload.put_parts(f, _target(3, MIB), put=put, sleep=lambda s: None)
    assert [u.rsplit("/", 1)[1] for u in calls] == ["1", "2", "2", "3"]
    assert len(out["parts"]) == 3


def test_a_client_error_is_not_retried(tmp_path):
    f = _file(tmp_path, 2 * MIB)
    calls: List[str] = []

    def put(url: str, data: bytes, timeout: float) -> str:
        calls.append(url)
        raise HTTPError(url, 403, "Forbidden", {}, None)

    with pytest.raises(HTTPError):
        weights_upload.put_parts(f, _target(2, MIB), put=put, sleep=lambda s: None)
    assert calls == ["https://s3.invalid/part/1"]


def test_a_part_that_keeps_failing_raises_after_the_last_attempt(tmp_path):
    f = _file(tmp_path, MIB)
    calls: List[str] = []

    def put(url: str, data: bytes, timeout: float) -> str:
        calls.append(url)
        raise HTTPError(url, 503, "Service Unavailable", {}, None)

    with pytest.raises(HTTPError):
        weights_upload.put_parts(
            f, _target(1, MIB), put=put, sleep=lambda s: None, attempts=3
        )
    assert len(calls) == 3


def test_a_part_without_an_etag_is_refused(tmp_path):
    # complete_multipart_upload refuses a part with no ETag; measured against the
    # server, it says so only when the upload is completed, after every part.
    f = _file(tmp_path, 2 * MIB)
    calls: List[str] = []
    with pytest.raises(RuntimeError, match="without an ETag"):
        weights_upload.put_parts(
            f,
            _target(2, MIB),
            put=lambda u, d, t: calls.append(u) or None,
            sleep=lambda s: None,
        )
    assert calls == ["https://s3.invalid/part/1"]


def test_too_few_part_urls_is_refused_before_anything_is_sent(tmp_path):
    f = _file(tmp_path, 3 * MIB + 1)
    calls: List[str] = []
    with pytest.raises(ValueError, match="needs 4 parts"):
        weights_upload.put_parts(
            f, _target(3, MIB), put=lambda u, d, t: calls.append(u) or '"e"'
        )
    assert calls == []


def test_part_count():
    P = weights_upload.PART_BYTES
    assert weights_upload.part_count(0) == 1
    assert weights_upload.part_count(1) == 1
    assert weights_upload.part_count(P) == 1
    assert weights_upload.part_count(P + 1) == 2
    # The measured cpsam contribution: 59 parts of 20 MiB.
    assert weights_upload.part_count(1_218_599_439) == 59
    # Room minted for a file of unknown size covers it.
    assert weights_upload.part_count(weights_upload.MAX_UNSIZED_BYTES) >= 59


def test_it_pauses_BETWEEN_the_parts_and_not_after_the_last(tmp_path):
    """Without a pause a large file took the one CPU of the server from everybody."""
    f = tmp_path / "w.pt"
    f.write_bytes(b"x" * (3 * MIB + 5))
    order = []
    weights_upload.put_parts(
        f,
        _target(9, MIB),
        put=lambda url, data, timeout: order.append("part") or '"e"',
        sleep=order.append,
    )
    pause = weights_upload.PART_PAUSE_S
    assert order == ["part", pause, "part", pause, "part", pause, "part"]
    assert pause >= 1
    # The links of the largest file the app plans for must outlive its pauses.
    parts = weights_upload.part_count(weights_upload.MAX_UNSIZED_BYTES)
    assert parts * pause < 3600 / 4


# === against a real HTTP server that times out large requests =============


class _Gateway:
    """A local S3 stand-in behind a gateway: any request body over ``limit`` bytes
    gets 504, as the Hypha gateway answers any request that runs past its timeout.
    Accepted bodies are stored by path and answered with an MD5 ETag, like S3."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.store: Dict[str, bytes] = {}
        gw = self

        class H(BaseHTTPRequestHandler):
            def do_PUT(self):  # noqa: N802
                n = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(n)
                if n > gw.limit:
                    self.send_response(504)
                    self.end_headers()
                    self.wfile.write(b"Gateway Timeout")
                    return
                gw.store[self.path] = body
                self.send_response(200)
                self.send_header("ETag", '"' + hashlib.md5(body).hexdigest() + '"')
                self.end_headers()

            def log_message(self, *a):
                return None

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def gateway(monkeypatch):
    monkeypatch.setattr(weights_upload, "PART_PAUSE_S", 0.0)  # it really waits
    g = _Gateway(limit=int(1.5 * MIB))
    yield g
    g.close()


def test_the_gateway_refuses_the_single_put_and_takes_the_parts(tmp_path, gateway):
    import runtime_cellpose

    f = _file(tmp_path, 5 * MIB)
    upload_weights = runtime_cellpose.CellposeRuntime.func_or_class._upload_weights

    # Control: the single PUT the app used before is refused, after its retries.
    orig = runtime_cellpose._WEIGHTS_PUT_BACKOFF_S
    runtime_cellpose._WEIGHTS_PUT_BACKOFF_S = 0.0
    try:
        with pytest.raises(HTTPError) as e:
            upload_weights(f"{gateway.url}/single", f)
    finally:
        runtime_cellpose._WEIGHTS_PUT_BACKOFF_S = orig
    assert e.value.code == 504
    assert "/single" not in gateway.store

    # The same file through the multipart path goes through, byte for byte.
    target = weights_upload.multipart_target(
        {
            "upload_id": "u-gw",
            "parts": [
                {"part_number": i, "url": f"{gateway.url}/multi?partNumber={i}"}
                for i in range(1, 11)
            ],
        },
        part_bytes=MIB,
    )
    out = weights_upload.put_parts(f, target, sleep=lambda s: None)
    assert len(out["parts"]) == 5
    got = b"".join(gateway.store[f"/multi?partNumber={i}"] for i in range(1, 6))
    assert got == f.read_bytes()
    for p in out["parts"]:
        body = gateway.store[f"/multi?partNumber={p['part_number']}"]
        assert p["etag"] == '"' + hashlib.md5(body).hexdigest() + '"'


# === the entry side: minting and completing ===============================


class _Store:
    """An artifact manager or s3-storage that records what it was asked."""

    def __init__(self, multipart: bool = True) -> None:
        self.calls: List[tuple] = []
        if multipart:
            self.put_file_start_multipart = self._start
            self.put_file_complete_multipart = self._complete

    async def put_file(self, **kw: Any) -> str:
        self.calls.append(("put_file", kw))
        return "https://s3.invalid/single"

    async def _start(self, **kw: Any) -> Dict[str, Any]:
        self.calls.append(("start", kw))
        return {
            "upload_id": "u-9",
            "parts": [
                {"part_number": i, "url": f"https://s3.invalid/p/{i}"}
                for i in range(1, kw["part_count"] + 1)
            ],
        }

    async def _complete(self, **kw: Any) -> Dict[str, Any]:
        self.calls.append(("complete", kw))
        return {"success": True}


def _entry():
    import entry

    return entry


def test_an_unsized_pool_weights_file_gets_a_multipart_target():
    entry = _entry()
    store = _Store()
    t = asyncio.run(
        entry._weights_target(
            store, "contributions/c/weights.pt", artifact_id="ws/pool"
        )
    )
    assert weights_upload.is_multipart(t)
    ((name, kw),) = store.calls
    assert name == "start"
    assert kw == {
        "file_path": "contributions/c/weights.pt",
        "artifact_id": "ws/pool",
        "part_count": weights_upload.part_count(weights_upload.MAX_UNSIZED_BYTES),
    }
    assert t["part_bytes"] == weights_upload.PART_BYTES


def test_a_small_known_file_keeps_the_single_put():
    entry = _entry()
    store = _Store()
    t = asyncio.run(
        entry._weights_target(store, "temp/x/pkg.zip", n_bytes=1000, ttl=21600)
    )
    assert t == "https://s3.invalid/single"
    assert store.calls == [("put_file", {"file_path": "temp/x/pkg.zip", "ttl": 21600})]


def test_a_large_known_s3_file_is_minted_with_exactly_its_parts_and_the_ttl():
    entry = _entry()
    store = _Store()
    n = 1_218_599_439
    t = asyncio.run(
        entry._weights_target(store, "temp/x/pkg.zip", n_bytes=n, ttl=21600)
    )
    ((name, kw),) = store.calls
    assert name == "start"
    # Both: the links live that long, and the file is DELETED after it. Without ``ttl``
    # every large export stays in the storage for ever.
    assert kw == {
        "file_path": "temp/x/pkg.zip",
        "part_count": 59,
        "expires_in": 21600,
        "ttl": 21600,
    }
    assert len(t["parts"]) == 59


def test_the_file_of_a_pool_is_never_deleted_by_a_ttl():
    """The artifact manager does not know ``ttl``, and a pool keeps its weights."""
    entry = _entry()
    store = _Store()
    asyncio.run(entry._server_target(store, "w.pt", artifact_id="ws/pool", ttl=60))
    ((_, kw),) = store.calls
    assert kw["expires_in"] == 60 and "ttl" not in kw


def test_a_store_without_multipart_keeps_the_single_put():
    entry = _entry()
    store = _Store(multipart=False)
    t = asyncio.run(entry._weights_target(store, "w.pt", artifact_id="ws/pool"))
    assert t == "https://s3.invalid/single"
    assert store.calls == [
        ("put_file", {"file_path": "w.pt", "artifact_id": "ws/pool"})
    ]


def test_complete_passes_the_reported_parts_to_the_store():
    entry = _entry()
    store = _Store()
    target = _target(5, MIB, upload_id="u-9")
    sent = {"upload_id": "u-9", "parts": [{"part_number": 1, "etag": '"a"'}]}
    asyncio.run(entry._complete_weights(store, target, sent, artifact_id="ws/pool"))
    assert store.calls == [
        (
            "complete",
            {"upload_id": "u-9", "parts": sent["parts"], "artifact_id": "ws/pool"},
        )
    ]


def test_complete_does_nothing_for_a_single_put():
    entry = _entry()
    store = _Store()
    asyncio.run(entry._complete_weights(store, "https://s3.invalid/single", None))
    assert store.calls == []


@pytest.mark.parametrize(
    "sent",
    [None, {}, {"upload_id": "another", "parts": [{"part_number": 1, "etag": "e"}]}],
)
def test_complete_refuses_a_multipart_target_the_sender_did_not_report(sent):
    # A runtime older than the entry (a rolling update) PUTs nothing to a
    # multipart target and reports nothing; committing then would publish a
    # manifest naming weights that are not in the store.
    entry = _entry()
    store = _Store()
    with pytest.raises(RuntimeError, match="was not completed"):
        asyncio.run(entry._complete_weights(store, _target(2, MIB, "u-9"), sent))
    assert store.calls == []


def test_put_weights_file_sends_a_large_export_in_parts(tmp_path, gateway):
    """The export path end to end against the gateway stand-in: minted, sent in
    parts, completed."""
    entry = _entry()
    f = _file(tmp_path, 5 * MIB)

    class S3(_Store):
        async def _start(self, **kw: Any) -> Dict[str, Any]:
            self.calls.append(("start", kw))
            return {
                "upload_id": "u-exp",
                "parts": [
                    {"part_number": i, "url": f"{gateway.url}/exp?partNumber={i}"}
                    for i in range(1, kw["part_count"] + 1)
                ],
            }

    store = S3()

    class Self:
        async def _put_file(self, *a, **k):  # the single-PUT path must not run
            raise AssertionError("a 5 MiB export used the single PUT")

    orig = weights_upload.PART_BYTES
    weights_upload.PART_BYTES = MIB
    try:
        asyncio.run(
            entry.EntryApp.func_or_class._put_weights_file(
                Self(), store, "temp/e/pkg.zip", f, ttl=21600
            )
        )
    finally:
        weights_upload.PART_BYTES = orig
    names = [c[0] for c in store.calls]
    assert names == ["start", "complete"]
    assert store.calls[0][1]["part_count"] == 5
    done = store.calls[1][1]
    assert done["upload_id"] == "u-exp" and len(done["parts"]) == 5
    got = b"".join(gateway.store[f"/exp?partNumber={i}"] for i in range(1, 6))
    assert got == f.read_bytes()


# === the runtime side: dispatch on the target ==============================


def test_the_runtime_sends_a_multipart_target_in_parts_and_reports_them(
    tmp_path, gateway
):
    import runtime_cellpose

    send = runtime_cellpose.CellposeRuntime.func_or_class._send_weights
    f = _file(tmp_path, 3 * MIB)

    class Rt:
        def _upload_weights(self, url, path):
            raise AssertionError("a multipart target took the single PUT")

    target = weights_upload.multipart_target(
        {
            "upload_id": "u-rt",
            "parts": [
                {"part_number": i, "url": f"{gateway.url}/rt?partNumber={i}"}
                for i in range(1, 9)
            ],
        },
        part_bytes=MIB,
    )
    out = send(Rt(), target, f)
    assert out["upload_id"] == "u-rt" and len(out["parts"]) == 3


def test_the_runtime_keeps_the_single_put_for_a_url(tmp_path):
    import runtime_cellpose

    send = runtime_cellpose.CellposeRuntime.func_or_class._send_weights
    seen: List[Any] = []

    class Rt:
        def _upload_weights(self, url, path):
            seen.append((url, path))

    f = _file(tmp_path, 10)
    assert send(Rt(), "https://s3.invalid/single", f) is None
    assert seen == [("https://s3.invalid/single", f)]
