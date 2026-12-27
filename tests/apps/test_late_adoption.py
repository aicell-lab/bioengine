"""An application that nobody looks after is adopted after the start of the worker too."""

import asyncio
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from tests.apps.test_adoption_preserves_auto_redeploy import APP_ID, _app_data
from tests.apps.test_adoption_preserves_auto_redeploy import _manager as _adopting

import bioengine.apps.manager as manager_module


@pytest.fixture
def manager(monkeypatch):
    """One that has just started, while the only application did not answer."""
    manager = _adopting(_app_data(True))
    handle = asyncio.run(
        manager.ray_cluster.call_with_reconnect(
            SimpleNamespace(__name__="get_app_handle")
        )
    )
    manager.answer = handle.get_app_data.remote
    manager.answer.side_effect = TimeoutError()
    manager.app_claims = None
    manager._serve_application_names = AsyncMock(return_value={APP_ID})
    asyncio.run(manager.recover_deployed_applications())
    assert manager._deployed_applications == {}
    manager.now = 1000.0
    monkeypatch.setattr(
        manager_module, "time", SimpleNamespace(time=lambda: manager.now)
    )
    return manager


def _again(manager, seconds=61):
    manager.now += seconds
    asyncio.run(manager._adopt_late_applications())
    return APP_ID in manager._deployed_applications


def test_it_is_adopted_as_soon_as_it_answers(manager, caplog) -> None:
    with caplog.at_level(logging.WARNING):
        assert not _again(manager) and not _again(manager)
    assert caplog.messages == []  # said once, at the start
    manager.answer.side_effect = None
    assert not _again(manager, 5)  # not on every tick
    assert _again(manager)
    assert manager._deployed_applications[APP_ID]["recovered_app"] is True
    tries = manager.answer.await_count
    assert _again(manager) and manager.answer.await_count == tries


def test_the_monitor_tries_before_it_renews_the_tokens(manager) -> None:
    order = []
    manager._adopt_late_applications = AsyncMock(
        side_effect=lambda: order.append("adopt")
    )
    manager._renew_proxy_tokens = AsyncMock(side_effect=InterruptedError)
    with pytest.raises(InterruptedError):
        asyncio.run(manager.monitor_applications())
    assert order == ["adopt"]


@pytest.mark.parametrize(
    "action, silent_for, adopted",
    [
        ("stop", 1, False),
        ("stop", 9e9, False),
        ("deploy", 1, False),
        ("deploy", 9e9, True),
    ],
)
def test_the_claim_of_another_worker_counts(
    manager, action, silent_for, adopted
) -> None:
    """Also for an app that this worker has stopped before, since the last claim counts."""
    manager._stopped_here = frozenset({APP_ID})
    claim = {"client_id": "w2", "action": action, "former": False}
    manager.app_claims = MagicMock()
    manager.app_claims.of_another_worker = AsyncMock(
        return_value={**claim, "silent_for": silent_for}
    )
    manager.answer.side_effect = None
    assert _again(manager) is adopted
    manager.app_claims.of_another_worker.return_value["action"] = "deploy"
    manager.app_claims.of_another_worker.return_value["silent_for"] = 9e9
    assert _again(manager)  # as soon as that worker is gone


@pytest.mark.parametrize("action", ["stop", "deploy"])
def test_an_earlier_process_of_this_worker_holds_nothing_back(manager, action) -> None:
    """The adoption at the start does the same: an app that still runs can be stopped again."""
    manager.app_claims = MagicMock()
    manager.app_claims.of_another_worker = AsyncMock(
        return_value={
            "client_id": "w",
            "action": action,
            "silent_for": 1,
            "former": True,
        }
    )
    manager.answer.side_effect = None
    assert _again(manager)


def test_an_app_that_comes_after_the_start_is_adopted(manager) -> None:
    """Deployed through another worker, which has ended since."""
    manager.answer.side_effect = None
    manager._serve_application_names.return_value = set()
    assert not _again(manager)
    manager._serve_application_names.return_value = {APP_ID}
    assert _again(manager)


def test_an_app_that_was_stopped_here_is_not_adopted(manager) -> None:
    manager.answer.side_effect = None
    manager._stopped_here = frozenset({APP_ID})
    assert not _again(manager) and not _again(manager)


def test_ray_that_does_not_answer(manager) -> None:
    manager.answer.side_effect = None
    manager._serve_application_names.return_value = None
    assert not _again(manager)


@pytest.mark.parametrize("change", ["workspace", "format", "key"])
def test_one_that_cannot_be_adopted_is_asked_once(manager, change, caplog) -> None:
    data = _app_data(True)
    if change == "workspace":
        data["worker_workspace"] = "ws-other"
    elif change == "format":
        data["format_version"] = "0.5.0"
    else:
        del data["artifact_id"]
    manager.answer.side_effect, manager.answer.return_value = None, data
    assert not _again(manager)
    tries, said = manager.answer.await_count, len(caplog.messages)
    assert not _again(manager)
    assert manager.answer.await_count == tries and len(caplog.messages) == said
    # Another application can have the same name later.
    manager._serve_application_names.return_value = set()
    assert not _again(manager)
    manager._serve_application_names.return_value = {APP_ID}
    manager.answer.return_value = _app_data(True)
    assert _again(manager)


def test_a_deployment_in_the_meantime_is_not_overwritten(manager) -> None:
    async def answer():
        if manager.answer.await_count > tries + 1:  # the second question of this round
            manager._deployed_applications[APP_ID] = "deployed here"
        return _app_data(True)

    tries = manager.answer.await_count
    manager.answer.side_effect = answer
    assert _again(manager)
    assert manager._deployed_applications[APP_ID] == "deployed here"


@pytest.mark.parametrize(
    "sweep", ["_adopt_late_applications", "get_orphaned_applications"]
)
def test_silent_applications_are_asked_together(manager, sweep) -> None:
    waiting, most = 0, 0

    async def answer():
        nonlocal waiting, most
        waiting += 1
        most = max(most, waiting)
        await asyncio.sleep(0.01)
        waiting -= 1
        raise TimeoutError

    manager.answer.side_effect = answer
    manager._serve_application_names.return_value = {f"app-{n}" for n in range(6)}
    manager.now += 61
    asyncio.run(getattr(manager, sweep)())
    assert most == 6
