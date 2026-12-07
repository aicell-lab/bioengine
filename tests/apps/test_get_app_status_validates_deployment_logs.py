"""``get_app_status`` must actually CALL the deployment_logs validator.

``tests/test_deployment_logs_validation.py`` covers the helper thoroughly, but
every case there imports it directly and none drives ``get_app_status`` — which
is exactly the gap that let the original defect ship: the shape was correctly
annotated on the public method and never checked in its body.

This is the same lesson as ``test_deploy_app_validates_scaling.py``, which was
written after the same omission recurred three times across one PR ladder:
testing the helper is faster to write and is precisely what skips the call site.

Both directions are asserted, which is what makes this a pin rather than a
tautology. A bad map must raise AT the validator; a valid map must get PAST it.
Asserting only the first would also pass against a ``get_app_status`` that
refused every call.
"""

from __future__ import annotations

import asyncio
import logging
from unittest.mock import AsyncMock, MagicMock

import pytest

from bioengine.apps.manager import AppsManager

CONTEXT = {"user": {"id": "admin", "email": "admin@example.com"}}


def _make_manager() -> AppsManager:
    """An AppsManager wired with only what get_app_status touches before it
    returns for an empty application set."""
    manager = object.__new__(AppsManager)
    manager.logger = logging.getLogger("test.get_app_status_deployment_logs")
    # Empty, so a call that gets past the validator returns {} immediately and
    # never needs a Ray cluster. That early return is the "past" marker.
    manager._deployed_applications = {}
    manager.ray_cluster = MagicMock()
    return manager


class ReachedRayWithoutRefusing(Exception):
    """Raised by the stubbed proxy handle when ``get_app_status`` gets that far.

    Only reachable on ``_make_manager_with_an_application``, and only when the
    validator did not refuse. Without it the run dies on ``TypeError: object
    MagicMock can't be used in 'await' expression`` raised from inside
    ``manager.py`` -- measured, with the map gate deleted -- which is red for
    the right underlying reason but reads as a product crash and sends the
    reader to debug the fixture. This names the product fact instead.
    """


def _make_manager_with_an_application() -> AppsManager:
    """Like ``_make_manager``, but the early return is NOT reachable.

    WHY A SECOND FIXTURE EXISTS. ``_make_manager`` leaves
    ``_deployed_applications`` empty, which is deliberate for the refusal cases:
    a call that gets past the validator returns ``{}`` and never needs a Ray
    cluster. But it makes a PLACEMENT assertion unfalsifiable. With no
    applications, ``get_app_status`` returns before ``check_connection`` no
    matter where the validator sits, so ``check_connection.assert_not_called()``
    can never be the assertion that fails: either the validator raises and the
    line is unreachable, or it does not and ``pytest.raises`` has already
    failed.

    MEASURED, which is why this is here rather than argued: running the whole
    mutation matrix with that assertion deleted gave verdicts identical to
    running it with the assertion present -- for an absent validator, for one
    moved below the early return, and for one moved after ``check_connection``.
    A positive control (retargeting ``pytest.raises`` to ``KeyError``) did move,
    so the comparison can detect a load-bearing line; this one simply is not.

    With one application registered the early return is gone, so a validator
    sitting after ``check_connection`` really does reach the cluster and the
    assertion fails. ``check_connection`` is an ``AsyncMock`` so that such a
    move fails on the assertion rather than erroring on a non-awaitable, which
    keeps the failure attributable.
    """
    manager = object.__new__(AppsManager)
    manager.logger = logging.getLogger("test.get_app_status_deployment_logs")
    manager._deployed_applications = {"an-app": {}}
    manager.ray_cluster = MagicMock()
    manager.ray_cluster.check_connection = AsyncMock()
    manager.ray_cluster.proxy_actor_handle.get_serve_instance_details.remote = (
        AsyncMock(
            side_effect=ReachedRayWithoutRefusing(
                "get_app_status queried Ray for the serve instance details, so "
                "the deployment_logs validator did not refuse first. Either the "
                "validator call is gone from get_app_status, or it sits below "
                "this query."
            )
        )
    )
    return manager


async def _status(manager, deployment_logs):
    return await manager.get_app_status(
        application_ids=None,
        deployment_logs=deployment_logs,
        context=CONTEXT,
    )


@pytest.mark.asyncio
async def test_a_non_dict_map_is_refused_by_get_app_status():
    """THE PIN. Delete the ``_validate_deployment_logs_map`` call from
    ``get_app_status`` and this fails: ``True`` sails through and the call
    returns ``{}`` instead of raising."""
    manager = _make_manager()

    with pytest.raises(ValueError) as caught:
        await _status(manager, True)

    assert "deployment_logs must be a dict" in str(caught.value)
    assert "bool" in str(caught.value)


@pytest.mark.asyncio
async def test_a_bad_entry_is_refused_by_get_app_status():
    """A second invalid shape, so the pin does not rest on the top-level branch
    alone — an entry-level fault is the more likely real-world mistake."""
    manager = _make_manager()

    with pytest.raises(ValueError, match="must be a dict"):
        await _status(manager, {"RuntimeApp": 3})


@pytest.mark.asyncio
async def test_an_unknown_key_is_refused_by_get_app_status():
    manager = _make_manager()

    with pytest.raises(ValueError, match="unknown key"):
        await _status(manager, {"RuntimeApp": {"logs_tails": 5}})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "good",
    [None, {}, {"RuntimeApp": {"logs_tail": 200, "n_previous_replica": 3}}],
)
async def test_a_valid_map_gets_past_the_validator(good):
    """POSITIVE CONTROL. Without this, the cases above pass just as well against
    a ``get_app_status`` that raises for every ``deployment_logs`` it is given —
    including the ``None`` that every existing caller passes."""
    manager = _make_manager()

    assert await _status(manager, good) == {}


@pytest.mark.asyncio
async def test_the_map_validator_refuses_without_a_cluster_call():
    """THE PLACEMENT PIN for the map, on a manager that HAS an application.

    Renamed from ``test_the_validator_runs_before_the_ray_connection``, which
    ran on the empty-application fixture and so could not observe placement at
    all -- see ``_make_manager_with_an_application``. The refusal half of that
    test is not lost: the cases above already fail when the validator is
    deleted, and this arm still requires the raise as well.

    What is NEW here is that ``check_connection.assert_not_called()`` can now be
    the assertion that fails, so this arm names the CAUSE and not just the
    symptom. Measured, moving the map validator to after ``check_connection``:

    - this arm fails on ``assert_not_called`` -- "the validator ran, but only
      after the cluster was queried", which is the actual change;
    - the empty-fixture arm fails too, but on ``Failed: DID NOT RAISE
      ValueError``, because that move also carries the validator past the early
      return, so on that fixture it never runs at all. True verdict, wrong
      cause.

    So the empty-fixture arm is not blind to this mutation; it just mis-explains
    it. An earlier draft of this docstring claimed "leaves every arm on the
    empty fixture green", which is false -- and a test whose text overstates
    what was measured is the exact defect this file was rewritten to remove.
    """
    manager = _make_manager_with_an_application()

    with pytest.raises(ValueError):
        await _status(manager, True)

    manager.ray_cluster.check_connection.assert_not_called()


@pytest.mark.asyncio
async def test_the_map_validator_still_refuses_with_no_applications():
    """The refusal itself, kept on the original fixture and named for what it
    checks. This is the half the old placement test actually provided."""
    manager = _make_manager()

    with pytest.raises(ValueError):
        await _status(manager, True)


def test_module_imports_without_asyncio_warnings():
    """Guard against the suite's asyncio marker being absent — if
    pytest-asyncio is not configured, the coroutine cases above would be
    collected, skipped-as-passed, and this file would assert nothing."""
    assert asyncio.iscoroutinefunction(AppsManager.get_app_status)


# --------------------------------------------------------------------------
# The overrides must still REACH Ray, not merely survive the validator.
#
# The positive control above asserts ``_status(...) == {}``, which is the
# empty-application early return: it proves a valid map got PAST the check,
# not that an override still changes anything. A fix that validated correctly
# and then dropped the overrides on the floor would be indistinguishable from
# a working one. These drive the real ``_get_deployment_status`` against a
# stubbed proxy handle and assert the ``tail`` actually requested.
# --------------------------------------------------------------------------

DEPLOYMENT = "RuntimeApp"


def _tails_requested(deployment_logs, logs_tail=30):
    """Return the ``tail`` values ``_get_deployment_status`` asked the proxy for."""
    manager = _make_manager()
    get_logs = AsyncMock(return_value={"replica_1": {"stdout": [], "stderr": []}})
    manager.ray_cluster.proxy_actor_handle.get_deployment_logs.remote = get_logs
    manager._project_replicas = lambda replicas: []

    asyncio.run(
        manager._get_deployment_status(
            application_id="demo-app",
            application_details={"deployments": {DEPLOYMENT: {"status": "HEALTHY"}}},
            n_previous_replica=0,
            logs_tail=logs_tail,
            deployment_logs_overrides=deployment_logs,
        )
    )
    return [call.kwargs["tail"] for call in get_logs.await_args_list]


@pytest.mark.parametrize("empty", [None, {}])
def test_no_override_still_requests_the_top_level_default(empty):
    """tail=30 for both — the two cases that must be unaffected by the check."""
    assert _tails_requested(empty) == [30]


def test_a_real_override_still_reaches_ray():
    """tail=5 — the feature the validator guards must still work."""
    assert _tails_requested({DEPLOYMENT: {"logs_tail": 5}}) == [5]


def test_an_override_naming_another_deployment_falls_back_to_the_default():
    """The documented silent-ignore, asserted on the tail rather than on the map.

    ``test_an_unknown_deployment_name_is_accepted`` pins that the validator lets
    such a key through. This pins what then happens: the deployment that IS
    present still gets the top-level default, so a stale dashboard override
    changes nothing rather than suppressing logs.
    """
    assert _tails_requested({"SomeOtherClass": {"logs_tail": 5}}) == [30]


# --------------------------------------------------------------------------
# The TOP-LEVEL counts must be checked by get_app_status too.
#
# `tests/test_log_count_bounds.py` covers `_validate_log_count` and
# `_validate_log_counts` thoroughly and drives neither through the public
# method -- the same gap this file's own docstring describes, reintroduced for
# the new argument. Every mutation arm run on that file disarmed the
# validator's BODY, so none of them could notice the CALL being absent: delete
# `_validate_log_counts(...)` from `get_app_status` and all 67 of those cases
# stay green while `logs_tail=-2` sails through to Ray again.
#
# Both directions, for the same reason as above: a refusal alone also passes
# against a method that refuses everything, including the defaults every
# existing caller passes.
# --------------------------------------------------------------------------


async def _status_counts(manager, **counts):
    """Drive ``get_app_status`` with the top-level counts and nothing else."""
    return await manager.get_app_status(
        application_ids=None,
        deployment_logs=None,
        context=CONTEXT,
        **counts,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["logs_tail", "n_previous_replica"])
@pytest.mark.parametrize("bad", [-2, -5, -1000])
async def test_a_top_level_count_below_minus_one_is_refused_by_get_app_status(key, bad):
    """THE PIN for the new gate. Delete the ``_validate_log_counts`` call from
    ``get_app_status`` and this fails: the value sails through and the call
    returns ``{}`` instead of raising."""
    manager = _make_manager()

    with pytest.raises(ValueError) as caught:
        await _status_counts(manager, **{key: bad})

    message = str(caught.value)
    assert f"{key}={bad}" in message, message
    assert "get_app_status" in message, message


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "counts",
    [
        {},  # the defaults every existing caller relies on
        {"logs_tail": -1},  # whole stream -- the feature the bound must not break
        {"n_previous_replica": -1},  # every dead replica -- likewise
        {"logs_tail": 0, "n_previous_replica": 0},
        {"logs_tail": 200, "n_previous_replica": 3},
    ],
)
async def test_every_honoured_count_gets_past_get_app_status(counts):
    """POSITIVE CONTROL. ``-1`` is the one that matters: a gate written as
    ``>= 0`` would refuse the whole-stream read, and the refusal cases above
    cannot tell that apart from a correct bound."""
    manager = _make_manager()

    assert await _status_counts(manager, **counts) == {}


@pytest.mark.asyncio
async def test_a_bad_count_refuses_without_a_cluster_call():
    """THE PLACEMENT PIN for the counts, on a manager that HAS an application.

    Same correction as the map arm above, and for the same measured reason: on
    the empty-application fixture this assertion could not fail, because the
    early return made ``check_connection`` unreachable whatever the validator
    did. The value used to reach Ray and come back as an HTTP 500 per stream,
    which cost a cluster round trip to learn nothing -- and that is the cost
    this arm now actually observes.
    """
    manager = _make_manager_with_an_application()

    with pytest.raises(ValueError):
        await _status_counts(manager, logs_tail=-2)

    manager.ray_cluster.check_connection.assert_not_called()


@pytest.mark.asyncio
async def test_a_bad_count_still_refuses_with_no_applications():
    """The refusal itself, on the original fixture."""
    manager = _make_manager()

    with pytest.raises(ValueError):
        await _status_counts(manager, logs_tail=-2)
