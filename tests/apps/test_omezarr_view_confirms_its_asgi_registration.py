"""omezarr-view must detect a registration the server accepted and dropped.

THE STATE THESE ARMS REPRODUCE, measured in production on 2026-11-30: `register_service` returned,
the replica logged "serving at <url>", and the workspace held nothing under the app's PINNED client
id -- every HTTP path 404'd with "Service not found" for hours while Ray Serve reported the
application RUNNING. The server answers a register against a client it has already torn down with a
log line and a plain return, so the absence of an exception proves nothing.

WHY THE FAKE SERVER HAS A PROXY SERVICE IN IT, and why that is the whole point: the worker's proxy
registers `<proxy-client>:omezarr-view` in the SAME workspace. Hypha expands a BARE service id to
`<ws>/*:<name>@*`, i.e. any client's service of that name. So a read-back that passes the bare id

  * in the DROPPED state finds the PROXY's service and reports success -- the guard is theatre
    exactly when it is needed, and
  * in the HEALTHY state matches two keys and asserts "Multiple services found", which turns a
    working deploy into a failed one.

Round 1 of the review refused the first implementation on both counts. ARM 1 below is a control
that the fake really does reproduce the trap; without it, the arms that follow could pass because
the fake is too weak rather than because the code is right.
"""

import asyncio
import importlib.util
import pathlib
import sys
from types import SimpleNamespace

import pytest

APP_DIR = pathlib.Path(__file__).resolve().parents[2] / "apps" / "omezarr-view"
SERVICE_ID = "omezarr-view"
PINNED = "omezarr-view"          # the app's pinned client id
PROXY_CLIENT = "worker-proxy-b75f1541"


def _load_app_class():
    """The @bioengine.app decorator returns a Serve Deployment; the class is behind it."""
    path = APP_DIR / "deployment.py"
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location("ozv_deployment_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, module.OmeZarrViewApp.func_or_class


class FakeServer:
    """Holds services under '<client_id>:<service_id>' and mimics Hypha's id expansion."""

    def __init__(self, drops: int = 0, read_error: Exception = None):
        self.store = {}
        self.drops = drops                 # registers to ACCEPT AND DISCARD
        self.read_error = read_error       # a non-absence failure, injected
        self.queried = []                  # every id get_service was asked for
        self.connects = 0
        self.disconnects = 0

    def seed_proxy(self):
        self.store[f"{PROXY_CLIENT}:{SERVICE_ID}"] = {
            "id": f"{PROXY_CLIENT}:{SERVICE_ID}", "type": "bioengine-app"}

    def resolve(self, sid):
        """Hypha semantics: a bare id matches ANY client; a scoped id matches exactly one."""
        if ":" in sid:
            if sid in self.store:
                return self.store[sid]
            raise KeyError(f"Service not found: ws/{sid}@*")
        hits = [k for k in self.store if k.endswith(f":{sid}")]
        if not hits:
            raise KeyError(f"Service not found: ws/*:{sid}@*")
        if len(hits) > 1:
            raise AssertionError(f"Multiple services found for ws/*:{sid}, e.g. {sorted(hits)}")
        return self.store[hits[0]]


class FakeClient:
    def __init__(self, server, client_id):
        self.server = server
        self.config = SimpleNamespace(client_id=client_id, workspace="ws")

    async def register_service(self, info):
        key = f"{self.config.client_id}:{info['id']}"
        if self.server.drops > 0:
            self.server.drops -= 1
            return {"id": key}              # RETURNS, stores nothing -- the measured failure
        if key in self.server.store:
            raise Exception(
                f"Service already exists: {info['id']}, please specify a different id")
        self.server.store[key] = dict(info)
        return {"id": key}

    async def get_service(self, sid):
        self.server.queried.append(sid)
        if self.server.read_error is not None:
            raise self.server.read_error
        return self.server.resolve(sid)

    async def disconnect(self):
        self.server.disconnects += 1


def _make_app(module, cls, server):
    """An app instance with no Serve, no Ray and no real network."""
    def fake_connect(cfg):
        server.connects += 1
        return _await_value(FakeClient(server, cfg["client_id"]))
    module.connect_to_server = fake_connect

    app = object.__new__(cls)
    app.server_url = "http://fake"
    app.public_server = "http://fake"
    app.client_id = PINNED
    app._token = "t"
    app._asgi = object()
    app.service_url = None
    app.hypha_client = FakeClient(server, PINNED)
    return app


async def _await_value(v):
    return v


# ---------------------------------------------------------------- ARM 1: the control
def test_the_fake_really_reproduces_the_bare_id_trap() -> None:
    """Without this, every arm below could pass because the fake is too weak.

    A BARE query must resolve to the PROXY's service while nothing is registered under the pinned
    client -- that is the production state in which the first implementation reported success.
    """
    server = FakeServer()
    server.seed_proxy()
    client = FakeClient(server, PINNED)

    found = asyncio.run(client.get_service(SERVICE_ID))          # bare
    assert found["id"] == f"{PROXY_CLIENT}:{SERVICE_ID}", (
        "the fake does not reproduce the trap: a bare id must find the proxy's service"
    )
    with pytest.raises(KeyError):
        asyncio.run(client.get_service(f"{PINNED}:{SERVICE_ID}"))  # scoped -> absent

    # and once BOTH exist, the bare id is ambiguous -- the healthy-case failure
    server.store[f"{PINNED}:{SERVICE_ID}"] = {"id": "x", "type": "asgi"}
    with pytest.raises(AssertionError, match="Multiple services found"):
        asyncio.run(client.get_service(SERVICE_ID))


# ---------------------------------------------------------------- ARM 2: the refused state
def test_an_accepted_but_dropped_register_RAISES_even_with_the_proxy_present() -> None:
    """RED on the first implementation: it found the proxy's service and returned."""
    module, cls = _load_app_class()
    server = FakeServer(drops=99)        # every register is accepted and discarded
    server.seed_proxy()
    app = _make_app(module, cls, server)

    with pytest.raises(RuntimeError, match="does not hold it"):
        asyncio.run(app._register_and_confirm("http://fake/ws/apps/omezarr-view:omezarr-view"))

    assert server.queried, "the code never asked the server anything"
    bare = [q for q in server.queried if ":" not in q]
    assert not bare, (
        f"the read-back used a BARE service id {bare!r}; a bare id matches any client's service "
        f"and finds the proxy's, which is why the first implementation passed this state"
    )


# ---------------------------------------------------------------- ARM 3: the healthy case
def test_a_healthy_register_RETURNS_with_the_proxy_present() -> None:
    """RED on the first implementation: the bare query asserted 'Multiple services found', its
    `except Exception` turned that into 'cannot confirm', and the re-register outside the try then
    raised 'Service already exists' out of async_init -- every healthy deploy failed."""
    module, cls = _load_app_class()
    server = FakeServer(drops=0)
    server.seed_proxy()
    app = _make_app(module, cls, server)

    asyncio.run(app._register_and_confirm("http://fake/ws/apps/omezarr-view:omezarr-view"))

    assert f"{PINNED}:{SERVICE_ID}" in server.store
    assert server.connects == 0, "a healthy first attempt must not reconnect"


# ---------------------------------------------------------------- ARM 4: recovery by reconnect
def test_a_confirmed_absence_RECONNECTS_and_then_succeeds() -> None:
    """The lead's ruling: reconnect when absent. Retrying through the same connection cannot help,
    because the server's refusal keys on the client entry that re-registering does not recreate."""
    module, cls = _load_app_class()
    server = FakeServer(drops=1)         # first register dropped, second kept
    server.seed_proxy()
    app = _make_app(module, cls, server)

    asyncio.run(app._register_and_confirm("http://fake/ws/apps/omezarr-view:omezarr-view"))

    assert server.connects == 1, (
        f"expected exactly one reconnect after the confirmed absence, saw {server.connects}")
    assert server.disconnects == 1, "the superseded client must be disconnected, not leaked"
    assert f"{PINNED}:{SERVICE_ID}" in server.store


# ---------------------------------------------------------------- ARM 5: cannot-tell is not absence
def test_a_read_FAILURE_does_not_reconnect() -> None:
    """Absence and failure both arrive as exceptions and must be told apart.

    Reconnecting on a transient read error would churn connections under the pinned identity whose
    collision is the suspected trigger -- so only a CONFIRMED absence may reconnect.
    """
    module, cls = _load_app_class()
    server = FakeServer(drops=0, read_error=TimeoutError("read timed out"))
    server.seed_proxy()
    app = _make_app(module, cls, server)

    with pytest.raises(RuntimeError, match="does not hold it"):
        asyncio.run(app._register_and_confirm("http://fake/ws/apps/omezarr-view:omezarr-view"))

    assert server.connects == 0, (
        f"a read that merely FAILED must not trigger a reconnect, saw {server.connects}")
