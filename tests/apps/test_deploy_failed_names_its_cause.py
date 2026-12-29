"""A DEPLOY_FAILED status must say WHY at the top level.

Ray Serve's application message for a failed deployment only names the
deployments ("Failed to update the deployments ['EntryApp']."). The cause sits
one level down, at the end of a traceback in ``deployments.<name>.message``.
Observed: an app deployed with a token that could not open a Hypha connection
reported only the generic line at the top, and the failure was blamed on a
missing GPU. The fixture is that real status, with identifiers replaced.
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from bioengine.apps.manager import AppsManager

FIXTURE = json.loads(
    (Path(__file__).parent / "fixtures" / "deploy_failed_status.json").read_text()
)
APP_ID = "my-finetune"
CAUSE = "PermissionError: Permission denied for workspace ws-user-example"


def _deployments():
    return {
        "EntryApp": {"status": "DEPLOY_FAILED", "message": FIXTURE["entry_message"]},
        "CellposeRuntime": {
            "status": "UPDATING",
            "message": FIXTURE["runtime_message"],
        },
        "ProxyDeployment": {"status": "HEALTHY", "message": ""},
    }


def test_the_fixture_reproduces_the_generic_top_level_message():
    assert FIXTURE["status"] == "DEPLOY_FAILED"
    assert "Permission denied" not in FIXTURE["message"]
    assert CAUSE in FIXTURE["entry_message"]


def test_the_cause_is_the_traceback_s_last_exception_line():
    cause = AppsManager._failed_deployment_cause(FIXTURE["entry_message"])
    assert cause == CAUSE


def test_the_failing_deployment_s_cause_is_appended_and_healthy_ones_are_not():
    message = AppsManager._with_failed_deployment_causes(
        FIXTURE["message"], _deployments()
    )
    assert message.startswith(FIXTURE["message"])
    assert f"EntryApp: {CAUSE}" in message
    # A deployment still retrying is not reported as the cause, nor a healthy one.
    assert "CellposeRuntime" not in message.split("Cause:", 1)[1]
    assert "ProxyDeployment" not in message


def test_ansi_colour_codes_do_not_reach_the_message():
    msg = "\x1b[36mray::X\x1b[39m\nValueError: \x1b[31mbad\x1b[0m"
    assert AppsManager._failed_deployment_cause(msg) == "ValueError: bad"


@pytest.mark.parametrize(
    "line", ["Exception: no GPU", "ray.exceptions.RayActorError: gone", "KeyError"]
)
def test_a_line_after_the_exception_does_not_hide_it(line):
    message = f"Traceback (most recent call last):\n  File x\n{line}\nSee the logs."
    assert AppsManager._failed_deployment_cause(message) == line


def test_a_sentence_about_an_error_is_not_an_exception():
    message = "ValueError: bad\nErrors are in the log\nError handling is off"
    assert AppsManager._failed_deployment_cause(message) == "ValueError: bad"


def test_a_cause_that_is_there_already_is_not_repeated():
    deployments = _deployments()
    message = f"Failed. {CAUSE}"
    assert AppsManager._with_failed_deployment_causes(message, deployments) == message


def test_a_message_with_no_exception_line_falls_back_to_its_last_line():
    assert (
        AppsManager._failed_deployment_cause("first\n\nthe health check timed out\n")
        == "the health check timed out"
    )


def test_a_long_cause_is_bounded():
    cause = AppsManager._failed_deployment_cause("RuntimeError: " + "x" * 5000)
    assert len(cause) == 300 and cause.endswith("…")


def test_nothing_changes_when_no_deployment_failed():
    deployments = {"EntryApp": {"status": "HEALTHY", "message": ""}}
    assert AppsManager._with_failed_deployment_causes("m", deployments) == "m"


def _manager():
    m = object.__new__(AppsManager)
    m.logger = logging.getLogger("test.deploy_failed_cause")
    m.server = MagicMock()
    m.server.config.public_base_url = "https://example.invalid"
    m.ray_cluster = MagicMock(
        _last_slurm_jobs=None, runtime_env_setup_timeout_seconds=3600
    )
    m._deployed_applications = {
        APP_ID: {
            "display_name": "My finetune",
            "description": "",
            "artifact_id": f"ws-user-example/{APP_ID}",
            "version": "1.0.0",
            "recovered_app": False,
            "is_deployed": asyncio.Event(),
            "deployment_task": None,
            "application_kwargs": {},
            "application_env_vars": {},
            "authorized_users": {"*": ["u@lab.test"]},
            "available_methods": [],
            "application_resources": {},
            "auto_redeploy": False,
            "disable_gpu": False,
            "last_updated_at": 0.0,
            "last_updated_by": "u@lab.test",
            "max_ongoing_requests": None,
            "started_at": 0.0,
        }
    }
    m._deploying_application_ids = {}
    m._get_deployment_status = AsyncMock(return_value=_deployments())
    m._get_application_service_ids = AsyncMock(return_value=({}, False))
    m._reported_self_registration = AsyncMock(return_value=None)
    m._reported_token_issued_at = AsyncMock(return_value=None)
    m._verify_running_identities = AsyncMock(return_value=(None, None, None))
    m._get_startup_version_pin = MagicMock(return_value=None)
    m._filter_secret_env_vars = MagicMock(return_value={})
    return m


async def _status(serve_status):
    return await _manager()._get_app_status(
        application_id=APP_ID,
        instance_details={
            "applications": {
                APP_ID: {"status": serve_status, "message": FIXTURE["message"]}
            }
        },
        n_previous_replica=0,
        logs_tail=0,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("serve_status", ["RUNNING", "UNHEALTHY", "DEPLOYING"])
async def test_only_a_failed_application_gets_a_cause(serve_status):
    assert "Cause:" not in (await _status(serve_status))["message"]


@pytest.mark.asyncio
async def test_get_app_status_puts_the_cause_at_the_top_level():
    status = await _status("DEPLOY_FAILED")
    assert status["status"] == "DEPLOY_FAILED"
    assert f"EntryApp: {CAUSE}" in status["message"]
    # The full traceback stays where it was.
    assert status["deployments"]["EntryApp"]["message"] == FIXTURE["entry_message"]
