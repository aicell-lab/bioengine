"""`get_app_status` bounds each application's read, and keeps the rest.

Before this, the per-app status reads were gathered with no timeout and no
`return_exceptions`, so one application that never returned hung the whole call.
The caller then got nothing: not a partial result, not an indication of which
application was stuck, and so no way to tell a wedged application from a wedged
worker.

THE ARMS DRIVE THE REAL `get_app_status`, NOT A COPY OF ITS GATHER
  An earlier draft of this file lifted the gather block into the test and asserted
  against that. It passed -- and it would have passed with the production fix
  deleted, because the thing it exercised was the copy. So the real unbound
  `AppsManager.get_app_status` is bound onto a stub here, and only its four
  collaborators are doubled:

      self._deployed_applications   -- which apps exist
      self.ray_cluster              -- check_connection + the two .remote() reads
      self._get_app_status          -- the per-application read being bounded
      self.logger / _may_read_app_identity

  Everything else -- the gather, the timeout, the exception routing, the
  permission projection -- is the shipped code. Delete the `timeout=` or the
  `return_exceptions=True` and these arms hang or fail.

HOW THE SLOW APP IS MADE SLOW
  By doubling `_get_app_status`, which is exactly the unit the gather bounds.

THE BOUND IS MONKEYPATCHED DOWN, NEVER WAITED OUT
  The shipped bound is 30 s and a suite may not spend that. Each arm lowers
  `APP_STATUS_TIMEOUT_S` on the module and asserts elapsed time against the
  LOWERED value, so the arm proves the call is bounded by that constant rather
  than by whatever the sleep happened to be.
"""

import asyncio
import time
from typing import Any, Dict, List

import pytest

from bioengine.apps import manager as manager_module
from bioengine.apps.manager import AppsManager, public_app_status


class _FakeLogger:
    def __init__(self) -> None:
        self.errors: List[str] = []

    def error(self, msg: str) -> None:
        self.errors.append(str(msg))

    def warning(self, msg: str) -> None:  # pragma: no cover - not asserted on
        pass

    def info(self, msg: str) -> None:  # pragma: no cover - not asserted on
        pass

    def debug(self, msg: str) -> None:  # pragma: no cover - not asserted on
        pass


class _Remote:
    """Stands in for a Ray `.remote()` handle returning a fixed value."""

    def __init__(self, value: Any) -> None:
        self._value = value

    async def remote(self) -> Any:
        return self._value


class _FakeProxyHandle:
    def __init__(self) -> None:
        self.get_serve_instance_details = _Remote({"applications": {}})
        self.get_all_death_causes = _Remote({})


class _FakeRayCluster:
    def __init__(self) -> None:
        self.proxy_actor_handle = _FakeProxyHandle()

    async def check_connection(self) -> None:
        return None


def _healthy(app_id: str) -> Dict[str, Any]:
    """A status entry rich enough that losing it is visibly a loss."""
    return {
        "status": "RUNNING",
        "artifact_id": f"ws/{app_id}",
        "version": "1.2.3",
        "running_version": "1.2.3",
        "available_methods": ["ping"],
        "deployments": {"EntryApp": {"status": "HEALTHY"}},
    }


class _Manager:
    """The REAL `get_app_status`, with only its collaborators doubled."""

    # The methods under test, taken off the real class.
    get_app_status = AppsManager.get_app_status
    _unavailable_app_status = AppsManager._unavailable_app_status

    def __init__(self, app_ids: List[str], slow: Dict[str, float]) -> None:
        self._deployed_applications = {a: {} for a in app_ids}
        self._slow = slow
        self.logger = _FakeLogger()
        self.ray_cluster = _FakeRayCluster()
        self.reads_started: List[str] = []

    async def _get_app_status(self, application_id: str, **_kwargs: Any) -> Dict[str, Any]:
        self.reads_started.append(application_id)
        delay = self._slow.get(application_id)
        if delay is not None:
            await asyncio.sleep(delay)
        return _healthy(application_id)

    def _may_read_app_identity(self, context: Any, application_id: str) -> bool:
        return True

    async def call(self, **over: Any) -> Dict[str, Any]:
        """Invoke the real method with every argument given explicitly.

        Explicit because the signature's defaults are pydantic ``Field`` objects:
        omitting one hands the body a ``FieldInfo``, not the number in it.
        """
        kwargs: Dict[str, Any] = dict(
            application_ids=None,
            logs_tail=30,
            n_previous_replica=0,
            deployment_logs=None,
            context={"user": {"id": "tester", "is_anonymous": False}},
        )
        kwargs.update(over)
        return await self.get_app_status(**kwargs)


@pytest.fixture
def bound(monkeypatch):
    """Lower the shipped bound for the duration of one arm, and hand it back."""

    def _set(seconds: float) -> float:
        monkeypatch.setattr(manager_module, "APP_STATUS_TIMEOUT_S", seconds)
        return seconds

    return _set


@pytest.mark.asyncio
async def test_the_real_method_is_under_test_not_a_copy_of_it():
    """Guard the premise of every other arm in this file.

    If `get_app_status` or `_unavailable_app_status` stops being the real
    attribute -- renamed, moved, wrapped -- these arms would quietly test a stub.
    """
    assert _Manager.get_app_status is AppsManager.get_app_status
    assert _Manager._unavailable_app_status is AppsManager._unavailable_app_status
    # And the bound the arms lower is the one the shipped code reads.
    assert isinstance(manager_module.APP_STATUS_TIMEOUT_S, float)


@pytest.mark.asyncio
async def test_one_unresponsive_app_does_not_cost_the_others_their_status(bound):
    """The half that matters: the survivors are present AND correct."""
    limit = bound(0.3)
    # 'stuck' sleeps far past the bound; the others return immediately.
    m = _Manager(["alpha", "stuck", "omega"], slow={"stuck": 30.0})

    t0 = time.monotonic()
    out = await m.call()
    elapsed = time.monotonic() - t0

    # 1. It returned at all, and within the bound rather than within the sleep.
    assert elapsed < limit * 4, f"took {elapsed:.2f}s against a {limit}s bound"

    # 2. Every application is keyed, including the one that could not be read.
    assert sorted(out) == ["alpha", "omega", "stuck"]

    # 3. THE SURVIVORS CARRY THEIR REAL DATA -- not a placeholder, not an empty dict.
    for ok in ("alpha", "omega"):
        assert out[ok] == _healthy(ok), f"{ok}'s status was degraded by its neighbour"

    # 4. The unreadable one says so, in the agreed shape and nothing more.
    assert out["stuck"]["status"] == "STATUS_UNAVAILABLE"
    assert set(out["stuck"]) == {"status", "message"}

    # 5. The message names the application, the reason and the bound, because
    #    "unavailable" with no cause is the dead end the bound exists to end.
    msg = out["stuck"]["message"]
    assert "stuck" in msg
    assert "timed out" in msg
    assert f"{limit:g}s" in msg

    # 6. And the server-side log names which application, which is what an
    #    operator reading the worker log needs.
    assert any("stuck" in e for e in m.logger.errors)


@pytest.mark.asyncio
async def test_the_status_string_is_the_one_the_dashboard_was_told_to_expect(bound):
    """`STATUS_UNAVAILABLE` is a pinned contract, not an implementation detail.

    The dashboard renders the raw status string verbatim until a label ships for
    it, so re-spelling this value puts a different token on a user's screen. This
    arm exists to fail if someone "tidies" it.
    """
    bound(0.2)
    m = _Manager(["only"], slow={"only": 30.0})
    out = await m.call()
    assert out["only"]["status"] == "STATUS_UNAVAILABLE"
    # Not any value that would read as a fault of the application, nor as health.
    assert out["only"]["status"] not in {
        "RUNNING",
        "NOT_RUNNING",
        "FAILED",
        "UNKNOWN",
        "DEPLOYING",
    }


@pytest.mark.asyncio
async def test_a_raising_app_is_reported_without_losing_the_others(bound):
    """A read that RAISES is the same loss as one that hangs, and was also fatal.

    `return_exceptions=True` is what fixes this half; the timeout alone would not.
    """
    bound(5.0)  # generous: nothing here should time out

    class _Raiser(_Manager):
        async def _get_app_status(self, application_id: str, **kwargs: Any):
            if application_id == "broken":
                raise RuntimeError("ray serve said no")
            return await _Manager._get_app_status(self, application_id, **kwargs)

    m = _Raiser(["alpha", "broken", "omega"], slow={})
    out = await m.call()

    assert sorted(out) == ["alpha", "broken", "omega"]
    assert out["alpha"] == _healthy("alpha")
    assert out["omega"] == _healthy("omega")
    assert out["broken"]["status"] == "STATUS_UNAVAILABLE"
    # The reason is carried through rather than flattened into "timed out", which
    # would send a reader looking for a slow app that does not exist.
    assert "RuntimeError" in out["broken"]["message"]
    assert "timed out" not in out["broken"]["message"]


@pytest.mark.asyncio
async def test_no_app_is_marked_unavailable_when_every_read_succeeds(bound):
    """The NO-OP arm. It must survive, or the arms above prove nothing.

    A change that marked everything `STATUS_UNAVAILABLE` would satisfy every
    assertion above. This is what refuses it.
    """
    bound(5.0)
    m = _Manager(["alpha", "beta", "gamma"], slow={"beta": 0.01})
    out = await m.call()

    assert sorted(out) == ["alpha", "beta", "gamma"]
    for app_id in ("alpha", "beta", "gamma"):
        assert out[app_id] == _healthy(app_id)
    assert not any(v["status"] == "STATUS_UNAVAILABLE" for v in out.values())
    assert m.logger.errors == [], f"a healthy call logged errors: {m.logger.errors}"


@pytest.mark.asyncio
async def test_the_reads_run_concurrently_rather_than_one_after_another(bound):
    """The bound must be PER APP, not a budget the apps share.

    Three apps each sleeping 0.2 s must still finish in about 0.2 s. Were the
    reads serialised, a 16-app site would pay sixteen bounds in the worst case and
    the whole point of bounding would be lost.
    """
    bound(5.0)
    n = 3
    delay = 0.2
    m = _Manager([f"app{i}" for i in range(n)], slow={f"app{i}": delay for i in range(n)})

    t0 = time.monotonic()
    out = await m.call()
    elapsed = time.monotonic() - t0

    assert len(out) == n
    assert all(v["status"] == "RUNNING" for v in out.values())
    assert elapsed < delay * n * 0.8, (
        f"{n} reads of {delay}s took {elapsed:.2f}s, which is serial, not concurrent"
    )


@pytest.mark.asyncio
async def test_an_unavailable_entry_survives_the_public_projection(bound):
    """An unauthorized caller must still learn the status could not be read.

    `public_app_status` is an ALLOWLIST, so a field absent from it is dropped. If
    `message` were ever removed from that list this entry would degrade to a bare
    status with no cause, which is the dead end the bound exists to end.
    """
    bound(0.2)

    class _Outsider(_Manager):
        def _may_read_app_identity(self, context: Any, application_id: str) -> bool:
            return False

    m = _Outsider(["only"], slow={"only": 30.0})
    out = await m.call()
    assert out["only"]["status"] == "STATUS_UNAVAILABLE"
    assert "message" in out["only"], (
        "the unavailable reason is dropped for unauthorized callers; "
        "'message' must stay in PUBLIC_APP_STATUS_FIELDS"
    )
    # Both keys are public, so the projection is a no-op on this entry.
    assert out["only"] == public_app_status(out["only"])


@pytest.mark.asyncio
async def test_cancelling_the_whole_call_is_not_reported_as_a_degraded_read(bound):
    """A cancellation must propagate, not become a cheerful partial reply.

    `return_exceptions=True` hands every exception back as a value, and a
    `CancelledError` among them would otherwise be rendered as
    `STATUS_UNAVAILABLE` -- so a caller who cancelled, or a worker shutting down,
    would receive a successful-looking status instead of the cancellation.
    """
    bound(5.0)

    class _Cancelled(_Manager):
        async def _get_app_status(self, application_id: str, **kwargs: Any):
            raise asyncio.CancelledError()

    m = _Cancelled(["alpha"], slow={})
    with pytest.raises(asyncio.CancelledError):
        await m.call()
    # And nothing was reported as unavailable on the way out.
    assert not any("STATUS_UNAVAILABLE" in e for e in m.logger.errors)
