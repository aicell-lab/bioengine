"""httpx offers gzip by itself, and the Hypha server then compresses every file on its way out."""

import http.server
import threading
from types import SimpleNamespace

import pytest

from bioengine.utils import artifact_utils


@pytest.fixture
def server():
    """A server for files that notes what each request offers."""
    offered = []

    class Files(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            offered.append(self.headers.get("Accept-Encoding"))
            self.send_response(200)
            self.send_header("Content-Length", "3")
            self.end_headers()
            self.wfile.write(b"abc")

        def log_message(self, *args):
            pass

    files = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Files)
    threading.Thread(target=files.serve_forever, daemon=True).start()
    yield SimpleNamespace(url=f"http://127.0.0.1:{files.server_port}", offered=offered)
    files.shutdown()


@pytest.mark.asyncio
async def test_no_file_of_an_app_is_asked_for_compressed(server, monkeypatch):
    async def files(*args):
        return ["entry.py", "manifest.yaml"]

    async def get_file(artifact_id, file_path, version):
        return {path: f"{server.url}/{path}" for path in file_path}

    monkeypatch.setattr(artifact_utils, "list_version_files", files)
    found = await artifact_utils.snapshot_version(
        SimpleNamespace(get_file=get_file), "ws/app", "1.0.0"
    )
    assert sorted(found) == ["entry.py", "manifest.yaml"] and None not in found.values()
    assert server.offered == ["identity", "identity"]
