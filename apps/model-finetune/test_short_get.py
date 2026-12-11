"""A GET the gateway cuts short must never reach a train worker as a checkpoint.

MEASURED on a live site: the 1.2 GB ``init_checkpoint`` GET, offered gzip by
httpx's default ``Accept-Encoding``, came back gzip-encoded and chunked with no
Content-Length and ended 0.39 % SHORT without any error. The app wrote the prefix
and only ``torch.load`` noticed ("failed finding central directory").

The fake gateway below reproduces that shape: offered gzip, it answers with a
cleanly terminated gzip stream of a PREFIX, chunked, with no length. Asked for the
identity encoding, it answers whole, with a Content-Length. So the old code (no
identity header) writes a short checkpoint and these tests fail on it; the fixed
code asks for identity and gets the whole file.

The client in the stub is a plain ``httpx.AsyncClient(timeout=60.0)``, which is
what the app built before the fix, so the per-request header in ``_http_retry`` is
what is under test, not the client default.

Plain pytest, a loopback server, no GPU, no Ray, no live Hypha.
"""

from __future__ import annotations

import asyncio
import gzip
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest

import training

SESSION = "2026-12-11-080000-0000a3a3"
FULL = b"PK\x03\x04" + bytes(range(256)) * 4096  # ~1 MiB, starts like a .pt zip
PREFIX = FULL[: len(FULL) - len(FULL) // 256]  # 0.39 % short, as measured


@pytest.fixture(autouse=True)
def _sandbox_home(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))


class _Gateway(BaseHTTPRequestHandler):
    """A fake public gateway.

    gzip-short    offered gzip: a clean gzip stream of a PREFIX, chunked, no length
                  (the measured failure); asked for identity: whole, Range honoured.
    cut           identity: every response stops after CUT bytes and drops the
                  connection (the ~90 s cut-off); Range honoured with a 206.
    ignore-range  as cut, but a Range request is answered 200 from byte 0.
    misplace      the FIRST Range request gets a 206 starting at 0; later ones are
                  honoured.
    """

    mode = "gzip-short"
    CUT = len(FULL) // 3 + 7
    seen = []

    def log_message(self, *a):
        pass

    def do_GET(self):
        offered = self.headers.get("Accept-Encoding", "")
        rng = self.headers.get("Range")
        type(self).seen.append(rng)
        if "gzip" in offered and self.mode == "gzip-short":
            body = gzip.compress(PREFIX)
            self.send_response(200)
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            for i in range(0, len(body), 65536):
                part = body[i : i + 65536]
                self.wfile.write(f"{len(part):x}\r\n".encode() + part + b"\r\n")
            self.wfile.write(b"0\r\n\r\n")
            return
        start = 0
        if rng and self.mode != "ignore-range":
            start = int(rng.split("=")[1].split("-")[0])
            if self.mode == "misplace" and sum(1 for r in type(self).seen if r) == 1:
                start = 0
        if rng and self.mode != "ignore-range":
            self.send_response(206)
            self.send_header(
                "Content-Range", f"bytes {start}-{len(FULL) - 1}/{len(FULL)}"
            )
        else:
            self.send_response(200)
        self.send_header("Content-Length", str(len(FULL) - start))
        self.end_headers()
        body = FULL[start:]
        if self.mode in ("cut", "ignore-range", "misplace"):
            self.wfile.write(body[: self.CUT])
            self.wfile.flush()
            self.close_connection = True
            return
        self.wfile.write(body)


@pytest.fixture
def gateway():
    _Gateway.seen = []
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Gateway)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/shared/base.pt"
    srv.shutdown()
    _Gateway.mode = "gzip-short"
    _Gateway.seen = []


def _method_of(name, instance):
    import entry

    return getattr(entry.EntryApp.func_or_class, name).__get__(instance)


class _Stub:
    _HTTP_RETRY_BACKOFF = (0.0,)
    _RESUME_ATTEMPTS = 10

    def __init__(self):
        self._training_tasks = {}
        self._training_sem = asyncio.Semaphore(1)
        self._http = httpx.AsyncClient(timeout=60.0)  # the pre-fix client
        self._http_retry = _method_of("_http_retry", self)
        self._download_resumable = _method_of("_download_resumable", self)

    async def _preparing_heartbeat(self, *a, **k):
        return None

    async def _prepare_training_data(self, *a, **k):
        return {
            "patch_shape": (512, 512),
            "train_images": [],
            "train_labels": [],
            "val_images": None,
            "val_labels": None,
        }

    def _bump_transport(self, **k):
        return None


async def _run(url):
    await _method_of("_run_training", _Stub())(
        SESSION, "cpsam", [], [], None, None, {"init_checkpoint": url}
    )
    return training.session_dir(SESSION) / "init_checkpoint.pt"


@pytest.mark.asyncio
async def test_the_gateway_control_really_cuts_a_gzip_get_short(gateway) -> None:
    """Positive control: offered gzip, the fake gateway returns a prefix with no
    error. Without this, the test below could pass against a gateway that never
    misbehaves."""
    async with httpx.AsyncClient(timeout=60.0) as http:
        resp = await http.get(gateway)
    assert resp.status_code == 200
    assert resp.content == PREFIX and len(resp.content) < len(FULL)


@pytest.mark.asyncio
async def test_init_checkpoint_arrives_whole_through_a_gzip_cutting_gateway(
    gateway,
) -> None:
    dest = await _run(gateway)
    got = dest.read_bytes() if dest.exists() else b""
    assert got == FULL, f"init_checkpoint.pt holds {len(got)} of {len(FULL)} bytes" + (
        " (a PREFIX: the short gzip read reached the train worker)"
        if FULL.startswith(got) and got
        else ""
    )


@pytest.mark.asyncio
async def test_a_get_the_gateway_cuts_is_resumed_with_range_to_the_full_file(
    gateway,
) -> None:
    _Gateway.mode = "cut"
    dest = await _run(gateway)
    got = dest.read_bytes() if dest.exists() else b""
    assert got == FULL, f"init_checkpoint.pt holds {len(got)} of {len(FULL)} bytes"
    # It really was cut and resumed: more than one request, the later ones ranged.
    ranged = [r for r in _Gateway.seen if r]
    assert len(_Gateway.seen) >= 3 and ranged, _Gateway.seen


@pytest.mark.asyncio
async def test_a_server_that_ignores_range_never_stitches_a_corrupt_file(
    gateway,
) -> None:
    """Every answer is a 200 from byte 0, cut: appending it would duplicate the
    head. The run must fail and publish nothing."""
    _Gateway.mode = "ignore-range"
    dest = await _run(gateway)
    assert not dest.exists(), f"a {dest.stat().st_size}-byte file was published"
    status = training.read_status(SESSION)
    assert status.get("status") == "FAILED", status
    assert "of 1048580 declared bytes" in str(status.get("message")), status
    assert len(_Gateway.seen) == _Stub._RESUME_ATTEMPTS
    assert not list(dest.parent.glob("init_checkpoint.pt.*.tmp"))


@pytest.mark.asyncio
async def test_a_206_starting_at_the_wrong_offset_restarts_the_file(gateway) -> None:
    _Gateway.mode = "misplace"
    dest = await _run(gateway)
    got = dest.read_bytes() if dest.exists() else b""
    assert got == FULL, f"init_checkpoint.pt holds {len(got)} of {len(FULL)} bytes"


def test_short_body_names_the_host_never_the_presigned_query() -> None:
    import entry

    url = "https://s3.example.org/bucket/base.pt?X-Amz-Signature=SECRET"
    resp = httpx.Response(
        200,
        headers={"Content-Length": "100"},
        content=b"x" * 90,
        request=httpx.Request("GET", url),
    )
    msg = entry._short_body(resp, url)
    assert msg is not None and "90 of 100" in msg
    assert "s3.example.org" in msg and "SECRET" not in msg
    whole = httpx.Response(
        200,
        headers={"Content-Length": "90"},
        content=b"x" * 90,
        request=httpx.Request("GET", url),
    )
    assert entry._short_body(whole, url) is None


def test_a_caller_chosen_encoding_is_kept_and_identity_is_the_default() -> None:
    import entry

    assert entry._identity_headers(None) == {"Accept-Encoding": "identity"}
    assert entry._identity_headers({"accept-encoding": "br"}) == {
        "accept-encoding": "br"
    }
    assert entry._identity_headers({"X": "1"})["Accept-Encoding"] == "identity"
