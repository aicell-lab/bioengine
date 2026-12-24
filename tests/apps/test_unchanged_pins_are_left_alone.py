"""A worker that starts leaves a pinned application alone that runs as it is pinned.

It used to deploy each of them again, which interrupted them and ended their jobs.
"""

import asyncio
import base64
import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import bioengine.apps.unchanged as module
from bioengine.apps.manager import AppsManager
from bioengine.apps.unchanged import (
    framework_id,
    settings_fingerprint,
    token_dates,
    token_renewal_is_due,
    what_changed,
)
from tests.apps.test_update_says_it_is_in_progress import (
    APP_ID,
    ARTIFACT_ID,
    CONTEXT,
    NEW,
    SERVE_RUNNING_OLD,
    _Harness,
)

DAY = 24 * 3600


def _token(issued, ends):
    claims = base64.urlsafe_b64encode(json.dumps({"iat": issued, "exp": ends}).encode())
    return f"header.{claims.decode().rstrip('=')}.signature"


# --- the comparison ---------------------------------------------------------------------

SETTINGS = {
    "application_kwargs": {"App": {"size": 3, "keypoints": True}},
    "application_env_vars": {"App": {"STORE": "apps/x"}},
    "scaling": {"App": {"num_replicas": 2}},
    "authorized_users": {"*": ["*"]},
    "disable_gpu": False,
}


def test_the_same_settings_have_the_same_fingerprint_in_any_order():
    other = dict(reversed(list(SETTINGS.items())))
    assert settings_fingerprint(**SETTINGS) == settings_fingerprint(**other) is not None


@pytest.mark.parametrize("name", SETTINGS)
def test_each_setting_changes_the_fingerprint(name):
    changed = {**SETTINGS, name: {"App": {"size": 4}}}
    assert settings_fingerprint(**changed) != settings_fingerprint(**SETTINGS)


@pytest.mark.parametrize(
    "variables",
    [
        {"_ANYTHING": "x"},
        {"HF_TOKEN": "x"},
        {"api_key": "x"},
        {"Password": "x"},
        {"CLIENT_SECRETS_FILE": "x"},
        {"URL": "https://x/?t=hf_" + "a" * 34},
        {"nested": {"list": [{"db_password": "x"}]}},
    ],
)
def test_settings_with_a_secret_are_never_hashed(variables):
    assert settings_fingerprint(application_env_vars={"App": variables}) is None
    assert settings_fingerprint(application_kwargs={"App": variables}) is None


def test_settings_that_cannot_be_written_down_are_not_compared():
    assert settings_fingerprint(application_kwargs={"App": {"x": object()}}) is None


def test_the_framework_is_the_version_the_code_and_ray(monkeypatch):
    before = framework_id("gcs://a.zip")
    assert framework_id("gcs://b.zip") != before
    monkeypatch.setattr(module, "__version__", "0.0.1")
    assert framework_id("gcs://a.zip") != before
    monkeypatch.undo()
    monkeypatch.setattr(module.ray, "__version__", "0.0.1")
    assert framework_id("gcs://a.zip") != before


@pytest.mark.parametrize("token", [None, "", "abc", "a.b.c", "a.e30.c"])
def test_a_token_without_dates_is_due(token):
    assert token_dates(token) is None
    assert token_renewal_is_due(token_dates(token))


def test_a_token_is_renewed_after_two_thirds_of_its_life():
    dates = token_dates(_token(1000, 1000 + 30 * DAY))
    assert not token_renewal_is_due(dates, now=1000 + 20 * DAY - 1)
    assert token_renewal_is_due(dates, now=1000 + 20 * DAY)


def _made_of(**changes):
    now = time.time()
    made_of = {
        "artifact_id": ARTIFACT_ID,
        "version": NEW,
        "source_signature": "s",
        "framework_id": "f",
        "settings_fingerprint": "p",
        "token_dates": (now, now + 30 * DAY),
    }
    return {**made_of, **changes}


@pytest.mark.parametrize(
    "key, name",
    [
        ("artifact_id", "artifact"),
        ("version", "version"),
        ("source_signature", "source"),
        ("framework_id", "BioEngine or Ray version"),
        ("settings_fingerprint", "settings"),
    ],
)
def test_what_differs_or_is_not_known_has_changed(key, name):
    assert what_changed(_made_of(), _made_of()) is None
    changed = what_changed(_made_of(**{key: "other"}), _made_of())
    assert changed == f"it differs in its {name}"
    assert "cannot be compared" in what_changed(_made_of(**{key: None}), _made_of())
    assert "cannot be compared" in what_changed(_made_of(), _made_of(**{key: None}))


def test_an_old_or_unknown_token_is_a_reason():
    now = time.time()
    old = (now - 21 * DAY, now + 9 * DAY)
    for dates in (old, None):
        assert "token" in what_changed(_made_of(token_dates=dates), _made_of())


# --- the start of a worker --------------------------------------------------------------


def _worker(*, running=None, serve="RUNNING", deployment="HEALTHY", identity=True):
    """A worker that has adopted the application and now deploys its pin."""
    harness = _Harness(gate="none")
    manager = harness.m
    entry = manager._deployed_applications[APP_ID]
    entry.update(_made_of(), recovered_app=True, built_app=None, hypha_token=None)
    entry.update(running or {})
    build = manager.app_builder.build

    async def build_with(**kwargs):
        app = await build(**kwargs)
        app.metadata.update(_made_of())
        return app

    manager.app_builder.build = build_with
    application = SimpleNamespace(
        status=SimpleNamespace(value=serve),
        deployments={"App": SimpleNamespace(status=SimpleNamespace(value=deployment))},
    )

    async def call(function, *args):
        manager.calls.append(function.__name__)
        return SimpleNamespace(applications={APP_ID: application})

    manager.calls = []
    manager.ray_cluster.call_with_reconnect = call
    details = AsyncMock(return_value={"applications": {APP_ID: {}}})
    manager.ray_cluster.proxy_actor_handle.get_serve_instance_details.remote = details
    manager._verify_running_identities = AsyncMock(return_value=(NEW, identity, True))
    return harness


async def _start(harness, at_worker_start=True):
    manager = harness.m
    manager._at_worker_start = at_worker_start
    result = await manager.deploy_app(
        artifact_id=ARTIFACT_ID,
        application_id=APP_ID,
        version=NEW,
        hypha_token="new token",
        context=CONTEXT,
    )
    await asyncio.sleep(0)
    assert result["application_id"] == APP_ID and result["version"] == NEW
    return manager._deploy_application.await_count


async def test_an_unchanged_app_is_left_alone_and_can_be_repaired():
    harness = _worker(running={"last_updated_at": 5.0})
    assert await _start(harness) == 0
    assert "delete" not in harness.m.calls
    entry = harness.m._deployed_applications[APP_ID]
    assert entry["is_deployed"].is_set()
    assert entry["built_app"].metadata["version"] == NEW
    assert entry["hypha_token"] == "new token" and not entry["recovered_app"]
    assert entry["last_updated_at"] == 5.0  # of what runs, not of this start


@pytest.mark.parametrize("deployment", ["UPSCALING", "DOWNSCALING"])
async def test_an_app_that_scales_is_healthy(deployment):
    assert await _start(_worker(deployment=deployment)) == 0


async def test_a_replica_without_an_identity_is_no_reason():
    """It may have scaled to zero."""
    assert await _start(_worker(identity=None)) == 0


@pytest.mark.parametrize(
    "case",
    [
        {"running": {"settings_fingerprint": "other"}},
        {"running": {"framework_id": None}},
        {"running": {"token_dates": None}},
        {"running": {"recovered_app": False}},
        {"serve": "UNHEALTHY"},
        {"deployment": "UNHEALTHY"},
        {"deployment": "UPDATING"},
        {"identity": False},
    ],
)
async def test_otherwise_it_is_deployed(case):
    harness = _worker(**case)
    assert await _start(harness) == 1
    assert harness.m._deployed_applications[APP_ID]["last_updated_at"] > 5.0


async def test_an_unreadable_state_means_a_deployment():
    harness = _worker()
    harness.m._verify_running_identities = AsyncMock(side_effect=ConnectionError())
    assert await _start(harness) == 1


async def test_a_deployment_that_somebody_asks_for_is_never_skipped():
    assert await _start(_worker(), at_worker_start=False) == 1


async def test_only_the_pins_of_a_start_are_compared():
    """Also not after one of them has failed."""
    manager = object.__new__(AppsManager)
    manager.logger = SimpleNamespace(info=print, warning=print, error=print)
    manager.server = SimpleNamespace(
        config=SimpleNamespace(workspace="ws"), generate_token=AsyncMock()
    )
    manager.admin_users = ["a"]
    manager._deployed_applications = {}
    manager.startup_applications = [{"artifact_id": "ws/a"}, {"artifact_id": "ws/b"}]
    manager._retry_startup_applications = AsyncMock()
    seen = []

    async def deploy(**kwargs):
        seen.append(manager._at_worker_start)
        raise RuntimeError("no")

    deploy.__schema__ = AppsManager.deploy_app.__schema__
    manager.deploy_app = deploy
    await manager.deploy_startup_applications()
    assert seen == [True, True] and manager._at_worker_start is False


# --- the status -------------------------------------------------------------------------


async def test_the_status_says_when_the_tokens_end():
    harness = _Harness(gate="build")
    harness.m._in_flight_deploys = lambda: {}
    harness.m._verify_running_identities = AsyncMock(return_value=(None, None, None))
    entry = harness.m._deployed_applications[APP_ID]
    now = time.time()
    entry["token_dates"] = (now, now + 30 * DAY)
    assert "tokens" not in (await harness.status(SERVE_RUNNING_OLD))["message"]
    entry["token_dates"] = (now - 90_000 * DAY, 4_000_000_000)
    message = (await harness.status(SERVE_RUNNING_OLD))["message"]
    assert "2096-10-02 07:06 UTC" in message
    entry["token_dates"] = None  # deployed without a token
    assert "tokens" not in (await harness.status(SERVE_RUNNING_OLD))["message"]
