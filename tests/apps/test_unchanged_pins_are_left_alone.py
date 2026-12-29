"""A worker that starts leaves a pinned application alone that runs as it is pinned.

It used to deploy each of them again, which interrupted them and ended their jobs.
"""

import asyncio
import base64
import hashlib
import hmac
import json
import logging
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import ray

import bioengine.apps.manager as manager_module
import bioengine.apps.unchanged as module
from bioengine._app.mixin import _install_secret_env_vars
from bioengine.apps.builder import AppBuilder
from bioengine.apps.manager import AppsManager
from bioengine.apps.unchanged import (
    framework_id,
    secrets_of,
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
def test_settings_with_a_secret_are_never_hashed(variables, monkeypatch):
    kwargs = {"App": variables}
    found = settings_fingerprint(application_env_vars={}, application_kwargs=kwargs)
    assert found is None


@pytest.mark.parametrize(
    "name, value, other",
    [
        ("_ANYTHING", "x", "y"),
        ("HF_TOKEN", "x", "y"),
        ("api_key", "x", "y"),
        ("URL", "https://x/?t=hf_" + "a" * 34, "https://x/?t=hf_" + "b" * 34),
        ("NESTED", {"db_password": "x"}, {"db_password": "y"}),
        ("HF_TOKEN", {"a": "x"}, {"a": "y"}),
        ("_ANYTHING", ["x"], ["y"]),
    ],
)
def test_of_a_secret_variable_only_the_name_is_hashed(name, value, other, monkeypatch):
    hashed = []
    dumps = json.dumps

    def spy(*args, **kwargs):
        hashed.append(dumps(*args, **kwargs))
        return hashed[-1]

    def fingerprint(**variables):
        return settings_fingerprint(application_env_vars={"App": variables})

    monkeypatch.setattr(module.json, "dumps", spy)
    assert fingerprint(**{name: value}) == fingerprint(**{name: other}) is not None
    assert hashed and not any(f'"{value}"' in text for text in hashed)
    assert fingerprint(**{name: value}) != fingerprint()
    assert fingerprint(**{name: value}) != fingerprint(OTHER_TOKEN=value)
    # What is no secret is compared here.
    assert fingerprint(STORE="x") != fingerprint(STORE="y")


def test_settings_that_cannot_be_written_down_are_not_compared():
    kwargs = {"App": {"x": object()}}
    found = settings_fingerprint(application_env_vars={}, application_kwargs=kwargs)
    assert found is None


# --- the secrets ------------------------------------------------------------------------


def test_the_secrets_are_those_that_the_replicas_would_have():
    variables = {"_HF": "h", "api_key": "k", "SIZE": "3", "HOME_TOKEN": "mine"}
    app = SimpleNamespace(
        metadata={"application_env_vars": {"App": variables}},
        replica_env_vars={"api_key": "k", "SIZE": "3", "HOME_TOKEN": "of BioEngine"},
        replica_secret_env_vars={
            "HF": "h",
            "HYPHA_TOKEN": "t",
            "BIOENGINE_ARTIFACT_DOWNLOAD_TOKEN": "new with each build",
            "BIOENGINE_PROXY_SERVICE_TOKEN": "new with each build",
        },
    )
    expected = {"HF": "h", "api_key": "k", "HOME_TOKEN": "of BioEngine"}
    assert secrets_of(app, "worker") == expected
    assert secrets_of(app, "caller") == {**expected, "HYPHA_TOKEN": "t"}


def test_a_replica_that_works_says_whether_it_has_the_secrets():
    """With a real Ray. Fails if a new version has no ``__ray_call__`` any more."""
    root = Path(__file__).parents[2]
    env = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith(("BIOENGINE_", "RAY_"))
    }
    with tempfile.TemporaryDirectory(dir="/tmp") as folder:
        run = subprocess.run(
            [sys.executable, "-W", "ignore", "tests/_secrets_of_a_busy_replica.py"],
            cwd=root,
            env={**env, "PYTHONPATH": str(root), "TMPDIR": folder},
            capture_output=True,
            text=True,
            timeout=180,
        )
    answers = [x for x in run.stdout.splitlines() if x.startswith("ANSWERS ")]
    assert answers, run.stderr[-3000:]
    right, wrong, missing, replicas, same_process, careful, rest = json.loads(
        answers[0][8:]
    )
    assert right is None
    assert wrong == "it differs in its variable HF_READ_TOKEN"
    assert missing == "it differs in its variable OTHER_TOKEN"
    assert replicas == 1 and same_process
    # An app may remove or change a variable: what it started with counts.
    assert careful == [None, "it differs in its variable HF_READ_TOKEN", None]
    assert rest == ["it differs in its variable OTHER_TOKEN", False]  # no value noted


def test_without_a_replica_the_secrets_cannot_be_compared():
    assert module.what_differs_in_the_secrets([], {}) is None
    assert "no replica runs" in module.what_differs_in_the_secrets([], {"KEY": "x"})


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


def test_tokens_are_renewed_after_two_thirds_of_their_life(monkeypatch):
    now = 1000 * DAY
    monkeypatch.setattr(module, "time", SimpleNamespace(time=lambda: now))
    dates = token_dates(_token(now, now + 30 * DAY))
    assert dates == (now + 20 * DAY, now + 30 * DAY)
    assert not token_renewal_is_due(dates, now=now + 20 * DAY - 1)
    assert token_renewal_is_due(dates, now=now + 20 * DAY)


def test_only_the_token_that_nobody_renews_counts():
    """The two that the worker renews last a few hours. If they counted, every restart of
    the worker would deploy its pinned apps again."""
    now = 1000 * DAY
    renew_at, ends_at = token_dates(_token(now - 10 * DAY, now + 20 * DAY))
    assert renew_at == pytest.approx(now + 10 * DAY)
    assert ends_at == now + 20 * DAY
    assert module.RENEWED_TOKEN_LIFE_S < DAY


def _made_of(**changes):
    now = time.time()
    made_of = {
        "artifact_id": ARTIFACT_ID,
        "version": NEW,
        "source_signature": "s",
        "framework_id": "f",
        "settings_fingerprint": "p",
        "token_dates": (now + 20 * DAY, now + 30 * DAY),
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
    old = (now - DAY, now + 9 * DAY)
    for dates in (old, None):
        assert "token" in what_changed(_made_of(token_dates=dates), _made_of())


# --- the start of a worker --------------------------------------------------------------


HERE = {"version": NEW, "code_hash": "s"}


def _worker(
    *,
    running=None,
    serve="RUNNING",
    deployment="HEALTHY",
    replicas=(HERE,),
    since=None,
    secret="",
    answer=None,
    deployments=("App",),
):
    """A worker that has adopted the application and now deploys its pin.

    ``replicas`` are what the running ones say that they run, None for one that says
    nothing. ``since`` is what the other worker has changed after the adoption.
    ``secret`` is a secret variable of the pin, and ``answer`` what the replicas say.
    """
    harness = _Harness(gate="none")
    manager = harness.m
    entry = manager._deployed_applications[APP_ID]
    entry.update(_made_of(), recovered_app=True, built_app=None, hypha_token=None)
    entry.update(running or {})
    build = manager.app_builder.build

    async def build_with(**kwargs):
        app = await build(**kwargs)
        manager.built_with = kwargs
        app.metadata.update(_made_of())
        app.replica_env_vars = {}
        app.replica_secret_env_vars = {"HYPHA_TOKEN": "new token"}
        if secret:
            app.replica_secret_env_vars["KEY"] = secret
        return app

    manager.app_builder.build = build_with
    manager.app_builder._store_replica_secrets = AsyncMock()
    application = SimpleNamespace(
        status=SimpleNamespace(value=serve),
        deployments={
            name: SimpleNamespace(status=SimpleNamespace(value=deployment))
            for name in (*deployments, "ProxyDeployment")
        },
    )
    handle = SimpleNamespace(get_app_data=SimpleNamespace())
    stored = {**_made_of(), "last_updated_at": 5.0, **(running or {}), **(since or {})}
    stored["authorized_users"] = ["as the adoption has changed them"]
    handle.get_app_data.remote = AsyncMock(return_value=stored)
    manager.handle, manager.asked = handle, []

    async def call(function, *args):
        manager.calls.append(function.__name__)
        if function.__name__ == "get_app_handle":
            return handle
        if function.__name__ == "what_differs_in_the_secrets":
            manager.asked.append(args)
            if isinstance(answer, Exception):
                raise answer
            return answer
        return SimpleNamespace(applications={APP_ID: application})

    manager.calls = []
    manager.ray_cluster.call_with_reconnect = call
    listed = [
        {"replica_id": f"r{i}", "state": "RUNNING", "actor_name": f"actor {i}"}
        for i in range(len(replicas))
    ]
    listed.append({"replica_id": "starting", "state": "STARTING"})
    proxy = [{"replica_id": "p", "state": "RUNNING"}]
    details = {name: {"replicas": []} for name in deployments}
    details.update(App={"replicas": listed}, ProxyDeployment={"replicas": proxy})
    said = {f"r{i}": replica for i, replica in enumerate(replicas) if replica}
    actor = manager.ray_cluster.proxy_actor_handle
    actor.get_serve_instance_details.remote = AsyncMock(
        return_value={"applications": {APP_ID: {"deployments": details}}}
    )
    actor.get_replica_identities.remote = AsyncMock(return_value={"App": said})
    return harness


async def _start(harness, at_worker_start=True, runs_as="worker"):
    manager = harness.m
    arguments = dict(
        artifact_id=ARTIFACT_ID,
        application_id=APP_ID,
        version=NEW,
        hypha_token="new token",
        context=CONTEXT,
    )
    if at_worker_start:
        await manager._deploy_pin(arguments, runs_as)
    else:
        await manager.deploy_app(**arguments)
    await asyncio.sleep(0)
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
    assert entry["runs_as"] == "worker"
    assert entry["authorized_users"] != ["as the adoption has changed them"]


async def test_what_was_deployed_after_the_adoption_is_seen():
    harness = _worker(since={"settings_fingerprint": "other"})
    assert await _start(harness) == 1
    # And if it is what the pin says, the worker knows of that deployment.
    harness = _worker(since={"last_updated_at": 9.0, "last_updated_by": "somebody"})
    assert await _start(harness) == 0
    entry = harness.m._deployed_applications[APP_ID]
    assert (entry["last_updated_at"], entry["last_updated_by"]) == (9.0, "somebody")


async def test_the_replicas_are_asked_for_the_secrets_of_the_pin():
    harness = _worker(secret="s", replicas=(HERE, HERE))
    assert await _start(harness) == 0
    assert harness.m.asked == [(["actor 0", "actor 1"], {"KEY": "s"})]
    harness = _worker()
    assert await _start(harness, runs_as="caller") == 0
    assert harness.m.asked == [(["actor 0"], {"HYPHA_TOKEN": "new token"})]
    assert harness.m.built_with["runs_as"] == "caller"


@pytest.mark.parametrize(
    "case",
    [
        {"answer": "it differs in its variable KEY"},
        {"answer": TimeoutError("no answer")},
        {"replicas": ()},
        {"deployments": ("App", "Scaled")},
    ],
)
async def test_other_secrets_or_no_answer_mean_a_deployment(case):
    assert await _start(_worker(secret="s", **case)) == 1


async def test_a_secret_is_not_in_the_log(caplog):
    caplog.set_level(logging.DEBUG)
    error = RuntimeError("could not send {'KEY': 'very secret'}")
    assert await _start(_worker(secret="very secret", answer=error)) == 1
    assert "secrets cannot be compared" in caplog.text
    assert "very secret" not in caplog.text


async def test_whose_token_it_is_goes_with_the_token():
    """An update without a token keeps the one that the application has."""
    harness = _worker()
    entry = harness.m._deployed_applications[APP_ID]
    entry.update(recovered_app=False, hypha_token="t", runs_as="worker")
    arguments = dict(artifact_id=ARTIFACT_ID, application_id=APP_ID, context=CONTEXT)
    await harness.m.deploy_app(version=NEW, **arguments)
    assert harness.m.built_with["runs_as"] == "worker"
    await harness.m.deploy_app(version=NEW, hypha_token="u", **arguments)
    assert harness.m.built_with["runs_as"] == "caller"
    assert harness.m._deployed_applications[APP_ID]["runs_as"] == "caller"


@pytest.mark.parametrize("deployment", ["UPSCALING", "DOWNSCALING"])
async def test_an_app_that_scales_is_healthy(deployment):
    assert await _start(_worker(deployment=deployment)) == 0


async def test_an_app_that_has_scaled_to_zero_is_left_alone():
    assert await _start(_worker(replicas=())) == 0


async def test_a_later_replica_finds_its_secrets_after_the_actor_has_lost_them(
    monkeypatch,
):
    stored = {}  # what a new actor holds
    actor = SimpleNamespace(
        set_app_secret_env_vars=SimpleNamespace(
            remote=lambda application_id, secret_env_vars: stored.update(
                {application_id: dict(secret_env_vars)}
            )
        ),
        get_app_secret_env_vars=SimpleNamespace(
            remote=lambda application_id: stored.get(application_id, {})
        ),
    )
    monkeypatch.setattr(ray, "get_actor", lambda **_: actor)
    monkeypatch.setattr(ray, "get", lambda value: value)
    harness = _worker(replicas=())
    builder = object.__new__(AppBuilder)
    builder.proxy_actor_name = "actor"
    harness.m.app_builder._store_replica_secrets = builder._store_replica_secrets
    assert await _start(harness) == 0

    monkeypatch.setattr(
        os,
        "environ",
        {"BIOENGINE_SECRET_KEYS": "HYPHA_TOKEN", "BIOENGINE_APPLICATION_ID": APP_ID},
    )
    replica = SimpleNamespace(_bioengine_proxy_handle=actor)
    _install_secret_env_vars(replica, logging.getLogger("replica"))
    assert os.environ["HYPHA_TOKEN"] == "new token"


async def test_secrets_that_cannot_be_stored_mean_a_deployment():
    harness = _worker()
    harness.m.app_builder._store_replica_secrets.side_effect = ConnectionError()
    assert await _start(harness) == 1


async def test_nothing_is_stored_for_an_app_that_is_deployed_anyway():
    harness = _worker(serve="UNHEALTHY")
    assert await _start(harness) == 1
    harness.m.app_builder._store_replica_secrets.assert_not_awaited()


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
        {"replicas": (HERE, {"version": "0", "code_hash": "s"})},
        {"replicas": (HERE, {"version": NEW, "code_hash": "other"})},
        {"replicas": (HERE, None)},
        {"replicas": (None,)},
    ],
)
async def test_otherwise_it_is_deployed(case):
    harness = _worker(**case)
    assert await _start(harness) == 1
    assert harness.m._deployed_applications[APP_ID]["last_updated_at"] > 5.0


@pytest.mark.parametrize(
    "read", ["get_serve_instance_details", "get_replica_identities"]
)
async def test_an_unreadable_state_means_a_deployment(read):
    harness = _worker()
    actor = harness.m.ray_cluster.proxy_actor_handle
    getattr(actor, read).remote = AsyncMock(side_effect=ConnectionError())
    assert await _start(harness) == 1


@pytest.mark.parametrize("read", [ConnectionError(), None])
async def test_unreadable_stored_data_mean_a_deployment(read):
    harness = _worker()
    harness.m.handle.get_app_data.remote = AsyncMock(
        side_effect=read, return_value=None
    )
    assert await _start(harness) == 1


async def test_a_deployment_that_somebody_asks_for_is_never_skipped():
    assert await _start(_worker(), at_worker_start=False) == 1


@pytest.mark.parametrize(
    "running, at_worker_start, kept",
    [
        ({"source_digest": "d"}, True, "d"),
        # Also under a new worker, which deploys the app again.
        ({"source_digest": "d", "framework_id": "of the last worker"}, True, "d"),
        ({"source_digest": "d"}, False, None),  # Somebody asks for it.
        ({"source_digest": "d", "version": "0.0.1"}, True, None),
        ({}, True, None),  # Deployed by an older worker.
    ],
    ids=["same", "new worker", "deploy_app", "other version", "not known"],
)
async def test_a_restart_builds_from_the_files_that_run(running, at_worker_start, kept):
    harness = _worker(running=running)
    await _start(harness, at_worker_start)
    assert harness.m.built_with["source_digest"] == kept


async def test_nor_is_one_that_is_asked_for_while_a_pin_is_tried_again():
    """The service of the worker is there by then."""
    harness = _worker()
    seen = []

    async def deploy(**kwargs):
        seen.append(manager_module._PIN_OF_THE_START.get())
        await asyncio.sleep(0.01)

    harness.m.deploy_app = deploy
    pin = harness.m._deploy_pin({}, "worker")
    await asyncio.gather(asyncio.create_task(pin), asyncio.create_task(deploy()))
    assert seen == ["worker", None]


async def test_the_pins_of_a_start_and_their_retries(monkeypatch):
    monkeypatch.setattr(manager_module, "_REDEPLOY_BACKOFF_INITIAL_SECONDS", 0)
    manager = object.__new__(AppsManager)
    manager.logger = SimpleNamespace(info=print, warning=print, error=print)
    manager.server = SimpleNamespace(
        config=SimpleNamespace(workspace="ws"),
        generate_token=AsyncMock(return_value="made at the start"),
    )
    manager.admin_users = ["a"]
    manager._deployed_applications = {}
    manager.startup_applications = [
        {"artifact_id": "ws/a"},
        {"artifact_id": "ws/b", "hypha_token": "own"},
    ]
    seen = []

    async def deploy(**kwargs):
        runs_as = manager_module._PIN_OF_THE_START.get()
        seen.append((kwargs["artifact_id"], kwargs["hypha_token"], runs_as))
        if len(seen) <= 2:
            raise RuntimeError("no")

    deploy.__schema__ = AppsManager.deploy_app.__schema__
    manager.deploy_app = deploy
    await manager.deploy_startup_applications()
    await manager._startup_retry_task
    pins = [("ws/a", "made at the start", "worker"), ("ws/b", "own", "caller")]
    assert seen == pins + pins
    assert manager_module._PIN_OF_THE_START.get() is None
    assert "hypha_token" not in manager.startup_applications[0]


async def test_a_repair_brings_the_dates_of_its_own_tokens():
    manager = object.__new__(AppsManager)
    manager.logger = SimpleNamespace(info=print, warning=print, error=print)
    built = SimpleNamespace(metadata={"token_dates": (3.0, 4.0)})
    entry = {
        "is_deployed": asyncio.Event(),
        "artifact_id": ARTIFACT_ID,
        "version": NEW,
        "built_app": built,
        "token_dates": (1.0, 2.0),
        "token_note_logged": True,
        "auto_redeploy": True,
        "deployment_task": None,
    }
    manager._deployed_applications = {APP_ID: entry}
    manager.app_builder = SimpleNamespace(submit=AsyncMock())
    task = asyncio.create_task(manager._deploy_application(APP_ID, repair=True))
    await asyncio.sleep(0.05)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    assert entry["token_dates"] == (3.0, 4.0) and not entry["token_note_logged"]


# --- the status -------------------------------------------------------------------------


async def test_the_status_says_when_the_tokens_end():
    harness = _Harness(gate="build")
    harness.m._in_flight_deploys = lambda: {}
    harness.m._verify_running_identities = AsyncMock(return_value=(None, None, None))
    entry = harness.m._deployed_applications[APP_ID]
    now = time.time()
    entry["token_dates"] = (now + 20 * DAY, now + 30 * DAY)
    assert "tokens" not in (await harness.status(SERVE_RUNNING_OLD))["message"]
    entry["token_dates"] = (now - DAY, 4_000_000_000)
    message = (await harness.status(SERVE_RUNNING_OLD))["message"]
    assert "2096-10-02 07:06 UTC" in message
    entry["token_dates"] = None  # deployed without a token
    assert "tokens" not in (await harness.status(SERVE_RUNNING_OLD))["message"]


def test_a_replica_notes_its_environment_before_the_app_runs(monkeypatch):
    """After its secrets have come, and only as numbers that do not show them."""
    from bioengine._app import mixin

    for step in (
        "_register_with_proxy_actor",
        "_ensure_working_directory",
        "_purge_stale_app_modules",
    ):
        monkeypatch.setattr(mixin, step, lambda *args: None)
    monkeypatch.setattr(mixin, "ENVIRONMENT_AT_START", {})
    monkeypatch.setattr(
        mixin,
        "_install_secret_env_vars",
        lambda *args: [
            monkeypatch.setenv(name, "a-value") for name in ("MY_TOKEN", "SAME")
        ],
    )
    monkeypatch.setenv("BIOENGINE_REPLICA", "1")
    mixin._setup_replica(SimpleNamespace())
    number, mac = mixin.ENVIRONMENT_AT_START["MY_TOKEN"]
    assert mac == hmac.new(b"a-value", number, hashlib.sha256).hexdigest()
    assert "a-value" not in repr(mixin.ENVIRONMENT_AT_START)
    # Each has a number of its own, so equal values do not look equal.
    assert mixin.ENVIRONMENT_AT_START["SAME"] != (number, mac)


@pytest.mark.parametrize("other_at", [0, 1])
def test_every_replica_has_to_have_the_secret(monkeypatch, other_at):
    def answer(value):
        mac = hmac.new(value.encode(), b"number", hashlib.sha256).hexdigest()
        return {"KEY": (b"number", mac)}

    answers = [answer("right"), answer("right")]
    question = SimpleNamespace(remote=lambda *args: None)
    monkeypatch.setattr(
        module,
        "ray",
        SimpleNamespace(
            remote=lambda **options: lambda function: question,
            get=lambda *args, **options: answers,
        ),
    )
    assert module.what_differs_in_the_secrets(["a", "b"], {"KEY": "right"}) is None
    answers[other_at] = answer("older")
    assert "KEY" in module.what_differs_in_the_secrets(["a", "b"], {"KEY": "right"})
