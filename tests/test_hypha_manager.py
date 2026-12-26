"""A Hypha client whose server was restarted calls the manager of the new connection.

The clients here have the shape of ``connect_to_server``: remote methods that hold on to
one manager, some local ones, and a local ``get_service`` around a remote one.
"""

import asyncio
from types import SimpleNamespace

import pytest
from hypha_rpc.rpc import RemoteService

from bioengine.utils.hypha_manager import calls_an_old_manager, follow_manager
from bioengine.utils.stale_service import reconnecting_service


def _manager(name):
    """What the library fetches from one manager."""

    def remote(method):
        async def call(*args, **kwargs):
            return name, method, args, kwargs

        call.__rpc_object__ = {"_rtarget": name}
        call.__schema__ = {"name": method}
        return call

    methods = ("get_service", "get_service_info", "register_service", "echo")
    return RemoteService({**{m: remote(m) for m in methods}, "id": name})


class _Rpc:
    def __init__(self, manager):
        self._connection = SimpleNamespace(manager_id=manager)
        self.handlers = []

    def on(self, event, handler):
        assert event == "manager_refreshed"
        self.handlers.append(handler)

    def connect_again(self, manager):
        self._connection.manager_id = manager
        for handler in self.handlers:
            handler({"manager": _manager(manager)})


@pytest.fixture
def server():
    client = _manager("old")
    remote = client["get_service"]

    async def get_service(query, config=None, **kwargs):
        return await remote(query, config={**(config or {}), **kwargs})

    async def register_service(service):
        return "local"

    get_service.__schema__ = remote.__schema__
    client.update(get_service=get_service, register_service=register_service)
    client["rpc"] = _Rpc("old")
    return client


async def test_the_calls_go_to_the_manager_of_the_new_connection(server):
    follow_manager(server)
    assert (await server.echo())[0] == "old"
    for manager in ("second", "third"):
        server.rpc.connect_again(manager)
        assert (await server.echo("x"))[:3] == (manager, "echo", ("x",))
        assert (await server.get_service_info("id"))[0] == manager
        found = await server.get_service("id", {"mode": "exact"}, timeout=3)
        expected = {"config": {"mode": "exact", "timeout": 3}}
        assert found == (manager, "get_service", ("id",), expected)
        assert server.get_service.__schema__ == {"name": "get_service"}


async def test_what_the_client_does_itself_stays(server):
    follow_manager(server)
    server.rpc.connect_again("new")
    assert await server.register_service({}) == "local"
    assert server["id"] == "old"


async def test_it_is_enough_to_say_it_once(server):
    follow_manager(server)
    follow_manager(server)
    await reconnecting_service(server, "public/s3-storage")
    assert len(server.rpc.handlers) == 1


async def test_a_service_can_be_resolved_again_after_a_restart(server):
    await reconnecting_service(server, "public/s3-storage")
    server.rpc.connect_again("new")
    assert (await server.get_service("public/s3-storage"))[0] == "new"


def test_it_says_when_the_calls_go_to_an_old_manager(server):
    assert calls_an_old_manager(server) is False  # nobody follows, so not known
    follow_manager(server)
    assert calls_an_old_manager(server) is False
    server.rpc._connection.manager_id = "new"  # and the library announces nothing
    assert calls_an_old_manager(server) is True
    server.rpc.connect_again("new")
    assert calls_an_old_manager(server) is False
    server.rpc._connection.manager_id = None
    assert calls_an_old_manager(server) is False


def test_a_client_without_an_rpc_is_left_alone():
    follow_manager(SimpleNamespace())
    follow_manager(None)
    assert calls_an_old_manager(None) is False
