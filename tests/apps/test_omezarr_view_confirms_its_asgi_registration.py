"""omezarr-view must detect a registration the server accepted and dropped, AND be able to recover.

THE STATE THESE ARMS REPRODUCE, measured in production on 2026-11-30: `register_service` returned,
the replica logged "serving at <url>", and the workspace held nothing under the app's PINNED client
id -- every HTTP path 404'd with "Service not found" for hours while Ray Serve reported the
application RUNNING. The server answers a register against a client it has already torn down with a
log line and a plain return, so the absence of an exception proves nothing.

THE FAKE MODELS THREE HYPHA BEHAVIOURS, and a fake missing any one of them
reports this implementation working when it is not:

1. **Bare ids expand.** A bare service id resolves to `<ws>/*:<name>@*`, i.e. ANY client's service
   of that name -- and the worker's proxy registers `<proxy-client>:omezarr-view` in the SAME
   workspace. A read-back passing the bare id finds the proxy's service in the dropped state
   (success reported while the surface is dead) and matches two keys in the healthy state
   (`Multiple services found`, failing a working deploy).
2. **A client id may have ONE live connection.** `check_client` pings the existing client and
   refuses a second with `Client already exists and is active`. A reconnect that does not disconnect
   first is therefore refused at the first attempt, for ever, and because ``async_init`` re-runs
   from the health check the replica can never self-heal. A double that lets two live clients
   share one id cannot express this, and reports the recovery path working where a real server
   refuses it.
3. **A torn-down client is NOT live.** In that state the reconnect is allowed, which is the state
   the production outage was in. The fix has to work in both, so both are armed.

Arm 1 is a CONTROL over the fake itself. A double only ever models the behaviours someone
thought to give it, so a double more permissive than the server makes every arm above vacuous
while they all report green. Arm 1 asserts the double's fidelity directly, so that failure is
visible here rather than in production.
"""

import asyncio
import importlib.util
import pathlib
import sys
from types import SimpleNamespace

import pytest

APP_DIR = pathlib.Path(__file__).resolve().parents[2] / "apps" / "omezarr-view"
SERVICE_ID = "omezarr-view"
PINNED = "omezarr-view"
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
    def __init__(self, drops: int = 0, read_error: Exception = None):
        self.store = {}
        self.live_clients = set()  # ids with a LIVE connection -- behaviour (2)
        self.drops = drops
        self.read_error = read_error
        self.queried = []
        self.events = []  # ordered: ("connect", id) / ("disconnect", id)
        self.connects = 0
        self.disconnects = 0

    def seed_proxy(self):
        self.store[f"{PROXY_CLIENT}:{SERVICE_ID}"] = {
            "id": f"{PROXY_CLIENT}:{SERVICE_ID}",
            "type": "bioengine-app",
        }
        self.live_clients.add(PROXY_CLIENT)

    def tear_down(self, client_id):
        """The server has dropped this client: its keys are gone and it is no longer live."""
        self.live_clients.discard(client_id)
        for k in [k for k in self.store if k.startswith(f"{client_id}:")]:
            del self.store[k]

    def resolve(self, sid):
        if ":" in sid:
            if sid in self.store:
                return self.store[sid]
            raise KeyError(f"Service not found: ws/{sid}@*")
        hits = [k for k in self.store if k.endswith(f":{sid}")]
        if not hits:
            raise KeyError(f"Service not found: ws/*:{sid}@*")
        if len(hits) > 1:
            raise AssertionError(
                f"Multiple services found for ws/*:{sid}, e.g. {sorted(hits)}"
            )
        return self.store[hits[0]]


class FakeClient:
    def __init__(self, server, client_id):
        self.server = server
        self.config = SimpleNamespace(client_id=client_id, workspace="ws")

    async def register_service(self, info):
        key = f"{self.config.client_id}:{info['id']}"
        if self.server.drops > 0:
            self.server.drops -= 1
            return {"id": key}  # RETURNS, stores nothing -- the measured failure
        if key in self.server.store:
            raise Exception(
                f"Service already exists: {info['id']}, please specify a different id"
            )
        self.server.store[key] = dict(info)
        return {"id": key}

    async def get_service(self, sid):
        self.server.queried.append(sid)
        if self.server.read_error is not None:
            raise self.server.read_error
        return self.server.resolve(sid)

    async def disconnect(self):
        self.server.disconnects += 1
        self.server.events.append(("disconnect", self.config.client_id))
        self.server.live_clients.discard(self.config.client_id)


def _make_app(module, cls, server, *, start_connected=True):
    async def fake_connect(cfg):
        cid = cfg["client_id"]
        # BEHAVIOUR (2): one live connection per client id.
        if cid in server.live_clients:
            raise ConnectionAbortedError(
                f"Failed to establish connection: Client already exists and is active: ws/{cid}"
            )
        server.connects += 1
        server.events.append(("connect", cid))
        server.live_clients.add(cid)
        return FakeClient(server, cid)

    module.connect_to_server = fake_connect

    app = object.__new__(cls)
    app.server_url = "http://fake"
    app.public_server = "http://fake"
    app.client_id = PINNED
    app._token = "t"
    app._asgi = object()
    app.service_url = None
    if start_connected:
        app.hypha_client = FakeClient(server, PINNED)
        server.live_clients.add(PINNED)
    else:
        app.hypha_client = FakeClient(
            server, PINNED
        )  # object exists, server does NOT hold it
    return app


URL = "http://fake/ws/apps/omezarr-view:omezarr-view"


# ---------------------------------------------------------------- ARM 1: control over the fake
def test_the_fake_reproduces_all_three_hypha_behaviours() -> None:
    server = FakeServer()
    server.seed_proxy()
    client = FakeClient(server, PINNED)
    server.live_clients.add(PINNED)

    # (1) bare ids expand to any client's service
    found = asyncio.run(client.get_service(SERVICE_ID))
    assert found["id"] == f"{PROXY_CLIENT}:{SERVICE_ID}"
    with pytest.raises(KeyError):
        asyncio.run(client.get_service(f"{PINNED}:{SERVICE_ID}"))
    server.store[f"{PINNED}:{SERVICE_ID}"] = {"id": "x", "type": "asgi"}
    with pytest.raises(AssertionError, match="Multiple services found"):
        asyncio.run(client.get_service(SERVICE_ID))

    # (2) a second LIVE connection under the same id is refused
    module, cls = _load_app_class()
    app = _make_app(module, cls, server)
    with pytest.raises(ConnectionAbortedError, match="already exists and is active"):
        asyncio.run(module.connect_to_server({"client_id": PINNED}))

    # (3) a torn-down client is not live, so connecting is allowed again
    server.tear_down(PINNED)
    fresh = asyncio.run(module.connect_to_server({"client_id": PINNED}))
    assert fresh.config.client_id == PINNED


# ---------------------------------------------------------------- ARM 2: the refused state
def test_an_accepted_but_dropped_register_RAISES_even_with_the_proxy_present() -> None:
    module, cls = _load_app_class()
    server = FakeServer(drops=99)
    server.seed_proxy()
    app = _make_app(module, cls, server)

    with pytest.raises(RuntimeError):
        asyncio.run(app._register_and_confirm(URL))

    bare = [q for q in server.queried if ":" not in q]
    assert not bare, f"the read-back used a BARE service id {bare!r}"


# ---------------------------------------------------------------- ARM 3: the healthy case
def test_a_healthy_register_RETURNS_with_the_proxy_present() -> None:
    module, cls = _load_app_class()
    server = FakeServer(drops=0)
    server.seed_proxy()
    app = _make_app(module, cls, server)

    asyncio.run(app._register_and_confirm(URL))

    assert f"{PINNED}:{SERVICE_ID}" in server.store
    assert server.connects == 0, "a healthy first attempt must not reconnect"


# ---------------------------------------------------------------- ARM 4: recovery, with the refusal armed
def test_a_confirmed_absence_DISCONNECTS_BEFORE_reconnecting_and_then_succeeds() -> (
    None
):
    """A real Hypha server refuses a second live client under one id.

    Connecting before disconnecting is therefore refused at the first attempt with `Client already
    exists and is active`, the retry budget is never reached, and the replica cannot self-heal.
    """
    module, cls = _load_app_class()
    server = FakeServer(drops=1)
    server.seed_proxy()
    app = _make_app(module, cls, server)

    asyncio.run(app._register_and_confirm(URL))

    assert f"{PINNED}:{SERVICE_ID}" in server.store
    # the ORDER is the correctness: disconnect of the pinned id must precede its reconnect
    pinned = [e for e in server.events if e[1] == PINNED]
    assert pinned[:2] == [
        ("disconnect", PINNED),
        ("connect", PINNED),
    ], f"expected disconnect-then-connect for {PINNED!r}, saw {pinned[:3]!r}"


# ---------------------------------------------------------------- ARM 5: cannot-tell is not absence
def test_a_read_FAILURE_does_not_reconnect() -> None:
    module, cls = _load_app_class()
    server = FakeServer(drops=0, read_error=TimeoutError("read timed out"))
    server.seed_proxy()
    app = _make_app(module, cls, server)

    with pytest.raises(RuntimeError):
        asyncio.run(app._register_and_confirm(URL))

    assert (
        server.connects == 0
    ), "a read that merely FAILED must not trigger a reconnect"


# ---------------------------------------------------------------- ARM 6: the torn-down state
def test_recovery_also_works_when_the_client_was_TORN_DOWN_server_side() -> None:
    """The other half of the state space, and the one the outage was actually in.

    Here the server has already dropped the client: no live entry and no keys. The reconnect must
    then be allowed and must succeed. A fix that handled only the still-live case would pass arm 4
    and wedge here. This state is hard to reach against a real server, because `delete_client` is
    not reachable over RPC, so the fake is the only cover for it.
    """
    module, cls = _load_app_class()
    server = FakeServer(drops=1)
    server.seed_proxy()
    app = _make_app(module, cls, server)
    server.tear_down(PINNED)  # client gone server-side; the app still holds its handle

    asyncio.run(app._register_and_confirm(URL))

    assert f"{PINNED}:{SERVICE_ID}" in server.store
    assert server.connects == 1, f"expected one reconnect, saw {server.connects}"
