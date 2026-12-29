"""Ray ends the installation of an app's packages after 600 s and starts from nothing.

Measured with a package server that needs 900 s: before, the app never got ready.
"""

import asyncio
import importlib
import os
import sys
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from bioengine._app import bootstrap
from bioengine.apps.builder import AppBuilder
from bioengine.apps.manager import AppsManager
from bioengine.cluster.ray_cluster import RayCluster
from bioengine.worker.__main__ import create_parser
from tests.apps import test_deploy_failed_names_its_cause as failed_app
from tests.apps import test_submit_runtime_env_excludes_download_token as submitting

APP = """
import bioengine


@bioengine.app(num_cpus=1, memory_mb=64%s)
class Entry:
    @bioengine.method
    async def ping(self) -> str:
        \"\"\"Answer.\"\"\"
        return "pong"
"""
#: What Ray Serve says of a part whose packages took too long, shortened.
TOO_LONG = """The deployment failed to start 3 times in a row. Error:
Exception when allocating Replica(id='a', deployment='Main', app='app'): Failed to set up runtime environment.
[Node 10.0.0.1] Failed to install runtime_env within the timeout of 25 seconds. Consider increasing the timeout.
If not provided, the default timeout is 600 seconds. Traceback (most recent call last):
  File "/x/runtime_env_agent.py", line 354, in _setup_runtime_env
TimeoutError
"""


def _cluster(**settings):
    return RayCluster(
        mode="external-cluster", head_node_address="ray://10.0.0.1", **settings
    )


def test_an_hour_if_nothing_is_said():
    assert _cluster().runtime_env_setup_timeout_seconds == 3600


def test_the_option_of_the_worker():
    given = create_parser().parse_args(
        [
            "--mode",
            "external-cluster",
            "--runtime-env-setup-timeout-seconds",
            "7200",
        ]
    )
    limit = given.runtime_env_setup_timeout_seconds
    assert (
        _cluster(
            runtime_env_setup_timeout_seconds=limit
        ).runtime_env_setup_timeout_seconds
        == 7200
    )


@pytest.mark.parametrize("limit", [0, -1])
def test_no_limit_below_one_second(limit):
    with pytest.raises(ValueError, match="greater than 0"):
        _cluster(runtime_env_setup_timeout_seconds=limit)


@pytest.mark.parametrize("limit, first_look", [(7200, 600), (60, 60)])
def test_the_first_look_at_an_app_ends_after_ten_minutes(limit, first_look):
    """It installs small packages only, and no other app is deployed meanwhile."""
    builder = SimpleNamespace(setup_timeout_seconds=limit)
    environment = AppBuilder._build_submit_runtime_env(builder, {})
    assert environment["config"] == {"setup_timeout_seconds": first_look}


@pytest.fixture
def parts(tmp_path, monkeypatch):
    """The environments of the proxy and of the entry, as they go to Ray Serve."""
    from ray import serve

    replica_init = importlib.import_module("bioengine._app.replica_init")
    monkeypatch.setattr(replica_init, "_ensure_source", lambda *a, **k: tmp_path)
    monkeypatch.setattr(sys, "path", list(sys.path))
    submitted = []
    monkeypatch.setattr(serve, "run", lambda app, **kwargs: submitted.append(app))

    def build(*limit, by_the_author=""):
        (tmp_path / "slow_app.py").write_text(APP % by_the_author)
        sys.modules.pop("slow_app", None)
        spec = {
            "entry_id": "slow_app:Entry",
            "classes": {
                "slow_app:Entry": {
                    "qualname": "Entry",
                    "init_params": [],
                    "method_schemas": [],
                    "ray_actor_options": {"num_cpus": 1, "num_gpus": 0},
                }
            },
        }
        names = (
            "application_id application_name application_description app_data server_url "
            "workspace worker_client_id proxy_service_token authorized_users "
            "proxy_actor_name"
        )
        before = dict(os.environ)
        try:
            bootstrap.build_and_run_application(
                spec,
                {},
                dict.fromkeys(names.split()),
                "app",
                "/app",
                "gcs://bioengine.zip",
                [],
                [],
                {"BIOENGINE_APP_DIR": str(tmp_path)},
                1.0,
                {},
                {},
                *limit,
            )
        finally:
            os.environ.clear()
            os.environ.update(before)
        proxy = submitted[-1]._bound_deployment
        entry = proxy.init_kwargs["entry_deployment_handle"]._bound_deployment
        return [d.ray_actor_options["runtime_env"] for d in (proxy, entry)]

    return build


def test_every_part_has_the_limit(parts):
    for environment in parts(7200):
        assert environment["config"] == {"setup_timeout_seconds": 7200}


def test_every_part_fetches_its_source_at_its_start(parts):
    """Ray hands the variables of the build task on, also the one that says not to."""
    for environment in parts(7200):
        assert environment["env_vars"]["BIOENGINE_TASK_SYNCS_ITSELF"] == ""


def test_a_part_with_an_image_of_its_own_has_it_too(parts):
    _, entry = parts(7200, by_the_author=", container_image='example.org/a:1'")
    assert entry["config"] == {"setup_timeout_seconds": 7200}
    assert "pip" not in entry  # Ray refuses it beside an image


def test_what_the_author_of_the_app_says_counts(parts):
    _, entry = parts(
        7200,
        by_the_author=", ray_actor_options={'runtime_env': "
        "{'config': {'setup_timeout_seconds': 60}}}",
    )
    assert entry["config"] == {"setup_timeout_seconds": 60}


def test_the_status_names_the_limit_and_the_option():
    failed = {"Main": {"status": "DEPLOY_FAILED", "message": TOO_LONG}}
    message = AppsManager._with_failed_deployment_causes(
        "It failed.", failed, install_limit=25
    )
    assert "Main: its packages were not installed within 25 s" in message
    assert "--runtime-env-setup-timeout-seconds" in message
    assert "TimeoutError" not in message


def test_a_new_try_still_says_it_but_no_other_cause():
    again = {
        "Main": {"status": "DEPLOY_FAILED", "message": TOO_LONG},
        "Other": {"status": "DEPLOY_FAILED", "message": "ValueError: old"},
    }
    message = AppsManager._with_failed_deployment_causes("", again, again=True)
    assert "within 25 s" in message and "ValueError" not in message


def test_the_worker_hands_it_to_the_task_that_builds_the_app(tmp_path, monkeypatch):
    cluster = _cluster(runtime_env_setup_timeout_seconds=7200)
    manager = AppsManager(cluster, "http://127.0.0.1", apps_workdir=tmp_path)
    limit = manager.app_builder.setup_timeout_seconds
    assert limit == 7200
    monkeypatch.setattr(AppBuilder, "setup_timeout_seconds", limit, raising=False)
    call = submitting._drive_submit(monkeypatch, submitting._built_app({}, {}))
    assert call["args"][-1] == 7200


@pytest.mark.asyncio
async def test_an_app_that_is_deployed_again_says_it_in_its_status():
    manager = failed_app._manager()
    parts = {"Main": {"status": "DEPLOY_FAILED", "message": TOO_LONG}}
    manager._get_deployment_status = AsyncMock(return_value=parts)
    status = await manager._get_app_status(
        application_id=failed_app.APP_ID,
        instance_details={
            "applications": {failed_app.APP_ID: {"status": "DEPLOYING", "message": ""}}
        },
        n_previous_replica=0,
        logs_tail=0,
    )
    assert "Main: its packages were not installed within 25 s" in status["message"]


def test_a_limit_of_the_app_itself_is_not_blamed_on_the_worker():
    failed = {"Main": {"status": "DEPLOY_FAILED", "message": TOO_LONG}}
    message = AppsManager._with_failed_deployment_causes("", failed, install_limit=3600)
    assert "within 25 s" in message and "The application itself sets" in message
    assert "--runtime-env-setup-timeout-seconds" not in message


#: What Ray Serve says from 30 s on, also after Ray has ended the first installation.
WAITS = (
    "Deployment 'Main' in application 'app' has 1 replicas that have taken more than 30s "
    "to be scheduled. This may be due to waiting for the cluster to auto-scale or for a "
    "runtime environment to be installed."
)


def _waiting(**times):
    manager = failed_app._manager()
    manager.ray_cluster.runtime_env_setup_timeout_seconds = 3600
    app = manager._deployed_applications[failed_app.APP_ID]
    app.update({name: time.time() - minutes * 60 for name, minutes in times.items()})
    parts = {
        "Main": {"status": "UPDATING", "message": WAITS},
        "Proxy": {"status": "HEALTHY", "message": ""},
    }
    manager._get_deployment_status = AsyncMock(return_value=parts)
    return manager, app


async def _message(manager, serve_status="DEPLOYING"):
    status = await manager._get_app_status(
        application_id=failed_app.APP_ID,
        instance_details={
            "applications": {failed_app.APP_ID: {"status": serve_status, "message": ""}}
        },
        n_previous_replica=0,
        logs_tail=0,
    )
    return status["message"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "serve_status, waited, says",
    [("DEPLOYING", 70, True), ("DEPLOYING", 50, False), ("RUNNING", 70, False)],
)
async def test_the_status_says_it_from_the_first_limit_on(serve_status, waited, says):
    manager, _ = _waiting(submitted_at=waited)
    message = await _message(manager, serve_status)
    assert ("Main: not started after 70 min" in message) is says
    assert ("the limit of 3600 s was reached" in message) is says
    assert "Proxy" not in message


@pytest.mark.asyncio
async def test_a_repair_after_days_starts_the_time_anew():
    """The monitor deploys an app again that somebody deployed three days ago."""
    manager, app = _waiting(last_updated_at=3 * 24 * 60, submitted_at=3 * 24 * 60)
    app["built_app"] = SimpleNamespace(metadata={})
    app["is_deployed"].set()
    manager.app_claims = None
    manager._is_left_to_another_worker = AsyncMock(return_value=False)
    begun = asyncio.Event()

    async def submit(*args):
        begun.set()
        await asyncio.Event().wait()

    manager.app_builder = SimpleNamespace(submit=submit)
    assert manager._fire_redeploy(failed_app.APP_ID, app, attempt=1, reason="a test")
    try:
        await asyncio.wait_for(begun.wait(), 10)
        assert "not started after" not in await _message(manager)
        app["submitted_at"] -= 70 * 60
        assert "Main: not started after 70 min" in await _message(manager)
    finally:
        app["deployment_task"].cancel()
        await asyncio.gather(app["deployment_task"], return_exceptions=True)
