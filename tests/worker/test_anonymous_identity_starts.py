"""An ANONYMOUS identity must get through startup with the admin list it was given.

The worker makes the starting account an admin by injecting its email. Hypha's
anonymous users carry ``email: None``, which went in unconditionally, and the apps
manager then refuses any non-string entry -- so an anonymous worker could not start
however valid its ``--admin-users`` was, and the refusal landed only after Ray was up.

These drive the real ``_connect_to_server``, not the seeding helper in isolation:
a fix that is correct but not WIRED INTO the startup path fixes nothing, and a helper
test cannot tell the two apart.
"""

from __future__ import annotations

import logging

import pytest

from bioengine.worker import worker as worker_module
from bioengine.worker.worker import BioEngineWorker

ANON_USER = {"id": "anon-tasteful-postbox", "email": None}
NAMED_USER = {"id": "user-1", "email": "starter@example.org"}


class _Stop(Exception):
    """Ends the connect path at the call under test, so nothing else has to be stubbed."""


class _ServerConfig:
    def __init__(self, user):
        self.workspace = "ws-test"
        self.client_id = "client-1"
        self.user = user
        self.public_base_url = "https://hypha.example"


class _Server:
    def __init__(self, user):
        self.config = _ServerConfig(user)

    async def generate_token(self):
        return "token"

    async def disconnect(self):
        return None


class _AppsManager:
    """Records what the startup path actually hands the validator."""

    def __init__(self):
        self.seen = None

    async def complete_initialization(self, *, server, admin_users, **kwargs):
        self.seen = list(admin_users)
        raise _Stop()


def _worker(monkeypatch, user, admin_users):
    async def _fake_connect_to_server(config):
        return _Server(user)

    monkeypatch.setattr(worker_module, "connect_to_server", _fake_connect_to_server)

    worker = object.__new__(BioEngineWorker)
    worker.logger = logging.getLogger("test-anon-start")
    worker.start_time = None  # silences __del__ on a half-built instance
    worker.server = None
    worker.server_url = "https://hypha.example"
    worker._token = "token"
    worker.workspace = None
    worker.client_id = None
    worker.service_id = "bioengine-worker"
    worker.admin_users = list(admin_users)
    worker.apps_manager = _AppsManager()
    return worker


async def _drive(worker):
    with pytest.raises(_Stop):
        await worker._connect_to_server()
    return worker.apps_manager.seen


@pytest.mark.asyncio
async def test_an_anonymous_identity_reaches_startup_with_its_list_unchanged(
    monkeypatch,
):
    """The case that could not start at all before."""
    worker = _worker(monkeypatch, ANON_USER, ["ops@example.org"])

    seen = await _drive(worker)

    assert seen is not None, "startup never reached the apps manager"
    assert None not in seen, (
        f"the startup path handed the validator {seen!r}; the None is the worker's own "
        "injection and makes every --admin-users value refuse"
    )
    assert seen == ["ops@example.org"], seen


@pytest.mark.asyncio
async def test_a_named_identity_is_still_seeded_first_through_startup(monkeypatch):
    """The path that works today is unchanged, measured through the same route."""
    worker = _worker(monkeypatch, NAMED_USER, ["ops@example.org"])

    seen = await _drive(worker)

    assert seen == ["starter@example.org", "ops@example.org"], seen
