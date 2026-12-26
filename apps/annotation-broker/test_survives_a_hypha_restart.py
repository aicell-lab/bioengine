"""The broker reaches the artifact manager again after a restart of the Hypha server.

A restart gives the workspace manager and the artifact manager new addresses. The client
library connects again and announces it, but whatever the broker holds from before the
restart goes on calling the old ones, and times out.
"""

from __future__ import annotations

import asyncio
import sys
from types import ModuleType, SimpleNamespace

import pytest

from test_broker_ngff import bk


class _Server:
    """A Hypha client. Its services time out once the server was restarted."""

    def __init__(self, sends=True):
        self.sends = sends
        self.run = 1  # which start of the server is running
        self.resolved = 0
        self.handlers = []
        self.rpc = SimpleNamespace(on=self._on)

    def _on(self, event, handler):
        assert event == "manager_refreshed"
        self.handlers.append(handler)

    def restart(self):
        self.run += 1
        for handler in self.handlers:
            handler({"manager": None})

    async def get_service(self, name):
        assert name == "public/artifact-manager"
        if not self.sends:
            raise RuntimeError("Failed to send the request")
        self.resolved += 1
        made_in = self.run

        async def read(**_kwargs):
            if made_in != self.run:
                raise asyncio.TimeoutError
            return {"run": made_in}

        return SimpleNamespace(read=read)


@pytest.fixture
def framework(monkeypatch):
    """The part of BioEngine that the broker uses. Yields the clients it follows."""
    followed = []
    module = ModuleType("bioengine.utils.hypha_manager")
    module.follow_manager = followed.append
    monkeypatch.setitem(sys.modules, "bioengine.utils", ModuleType("bioengine.utils"))
    monkeypatch.setitem(sys.modules, "bioengine.utils.hypha_manager", module)
    return followed


def _broker(monkeypatch, *servers):
    monkeypatch.setenv("HYPHA_TOKEN", "t")
    left = list(servers)

    async def connect(config):
        assert config["token"] == "t"
        return left.pop(0)

    monkeypatch.setattr(bk, "connect_to_server", connect)
    monkeypatch.setattr(bk, "httpx", SimpleNamespace(AsyncClient=lambda **_: None))
    return bk.AnnotationBroker()


def test_it_goes_on_after_each_restart(monkeypatch, framework):
    async def run():
        server = _Server()
        broker = _broker(monkeypatch, server)
        await broker._connect()
        for start in (1, 2, 3):
            assert await broker._am.read(artifact_id="c") == {"run": start}
            await broker._am.read(artifact_id="c")
            assert server.resolved == start  # once for each start, not for each call
            server.restart()
        assert framework == [server]

    asyncio.run(run())


def test_so_does_a_connection_that_replaced_the_first_one(monkeypatch, framework):
    async def run():
        first, second = _Server(sends=False), _Server()
        broker = _broker(monkeypatch, first, second)
        await broker._connect()
        assert await broker._am.read(artifact_id="c") == {"run": 1}
        assert broker._hypha is second
        second.restart()
        assert await broker._am.read(artifact_id="c") == {"run": 2}
        assert framework == [first, second]

    asyncio.run(run())


def test_it_starts_on_a_worker_without_that_part(monkeypatch):
    async def run():
        monkeypatch.setitem(sys.modules, "bioengine.utils.hypha_manager", None)
        server = _Server()
        broker = _broker(monkeypatch, server)
        await broker._connect()
        assert await broker._am.read(artifact_id="c") == {"run": 1}
        assert server.handlers == []

    asyncio.run(run())
