"""`bioengine apps stop` must not report "stopped." before the app has actually gone.

``stop_app`` returns as soon as the undeployment is SCHEDULED -- its own docstring says "The
undeployment happens asynchronously - this method returns immediately" and it does
``asyncio.create_task(...)``. The CLI then printed ``Application '<id>' stopped.`` unconditionally.

That is a claim the command has not checked. The visible harm is the next call: a caller who runs
``stop`` and then ``delete_app_version`` is refused with "currently deployed", which reads as the
stop having failed when in fact it had not finished. The worker is behaving exactly as documented;
only the CLI's sentence is wrong.

These arms drive the real command through ``CliRunner`` against a stub worker, so the reproduction
is deterministic and needs no cluster -- which is what makes it usable while the live venue is
blocked. The stub's ``stop_app`` returns immediately while ``get_app_status`` keeps reporting the
app as running for a few polls, which is precisely the race the reporter hit.
"""

import pytest
from click.testing import CliRunner

from bioengine.cli.apps import apps_group

APP = "my-app-123"


class _StubWorker:
    """A worker whose stop is accepted immediately but takes `settles_after` polls to take effect.

    `settles_after=None` means it never settles, which is the unbounded case: the command must
    still terminate and must still not claim success.
    """

    def __init__(self, settles_after=2):
        self.settles_after = settles_after
        self.stop_calls = []
        self.status_polls = 0
        self.status_kwargs = []

    async def stop_app(self, **kwargs):
        self.stop_calls.append(kwargs)
        return None

    async def get_app_status(self, **kwargs):
        self.status_polls += 1
        self.status_kwargs.append(kwargs)
        gone = self.settles_after is not None and self.status_polls > self.settles_after
        if gone:
            return {
                APP: {
                    "status": "NOT_RUNNING",
                    "message": f"Application '{APP}' is not currently deployed.",
                }
            }
        return {APP: {"status": "RUNNING", "deployments": {}}}


@pytest.fixture
def fast_clock(monkeypatch):
    """Advance the command's clock 10s per reading, so a bounded wait costs no real time.

    The RED control must use only flags that exist on main, so it cannot shorten the wait with
    `--timeout`; without this the arm would spend a full default timeout of wall-clock on the
    FIXED side, on every suite run. Patched through the module's own seam rather than the global
    `time` module, which would reach every other user of it in this process.
    """
    ticks = {"t": 0.0}

    def _tick():
        ticks["t"] += 10.0
        return ticks["t"]

    async def _no_sleep(seconds):
        return None

    # Patching the clock alone is not enough: the loop still really sleeps between polls, which
    # is where the wall-clock actually went. Both seams, or neither helps.
    # raising=False ON PURPOSE: these seams do not exist on main, and without it the RED
    # control would ERROR with AttributeError there -- a collection-time failure about a missing
    # attribute, not a demonstration of the defect. On main the fixture is simply a no-op, which
    # is harmless because main does not wait at all.
    monkeypatch.setattr("bioengine.cli.apps._monotonic", _tick, raising=False)
    monkeypatch.setattr("bioengine.cli.apps._sleep", _no_sleep, raising=False)
    return ticks


@pytest.fixture
def stub(monkeypatch):
    """Patch the worker connection; return a setter so each arm picks its own stub."""
    holder = {}

    def _require_worker(worker_service_id, token, server_url):
        return ("http://server", "ws/worker", "tok")

    async def _connect_worker(server_url, worker_service_id, token):
        return holder["worker"]

    monkeypatch.setattr("bioengine.cli.apps.require_worker", _require_worker)
    monkeypatch.setattr("bioengine.cli.apps.connect_worker", _connect_worker)

    def _set(worker):
        holder["worker"] = worker
        return worker

    return _set


def _run(args):
    return CliRunner().invoke(apps_group, args, catch_exceptions=False)


def test_it_does_not_claim_stopped_while_the_app_is_still_deployed(stub, fast_clock):
    """THE RED CONTROL. Deliberately uses only flags that exist on main.

    An arm that passed `--timeout` here would fail on main with "No such option", which is a
    failure about a missing flag and not about the defect -- and it would go green the moment the
    flag existed, whether or not the claim was fixed. This arm exercises exactly the invocation a
    user types today.
    """
    w = stub(_StubWorker(settles_after=None))
    result = _run(["stop", APP, "--yes"])

    assert w.stop_calls, f"stop_app was never called. output={result.output!r}"

    claimed = f"Application '{APP}' stopped." in result.output
    assert not claimed, (
        "`apps stop` reported the application as stopped while every status poll still "
        "showed it RUNNING. stop_app only SCHEDULES the undeployment, so this sentence is a "
        f"claim the command never checked. output={result.output!r}"
    )
    # It must say something, and that something must reference the app -- silence would also
    # satisfy the assertion above while being useless to a caller.
    assert (
        APP in result.output
    ), f"the command said nothing about the app: {result.output!r}"


def test_it_polls_rather_than_assuming_and_reports_success_once_the_app_clears(stub):
    """The positive half: when the app DOES clear, the command confirms it and succeeds."""
    w = stub(_StubWorker(settles_after=2))
    result = _run(["stop", APP, "--yes", "--timeout", "2"])

    assert w.status_polls >= 1, (
        "the command never polled the worker, so it cannot have observed anything. "
        f"output={result.output!r}"
    )
    assert (
        f"Application '{APP}' stopped." in result.output
    ), f"the app cleared but the command did not confirm it. output={result.output!r}"
    assert result.exit_code == 0, f"exit={result.exit_code} output={result.output!r}"


def test_a_stop_that_never_settles_fails_the_command_rather_than_passing_silently(
    stub, fast_clock
):
    """A caller chaining `stop && delete-version` must not proceed on an unconfirmed stop.

    This is the behaviour change worth arguing about, so it is pinned explicitly rather than
    left implicit in the message text: the exit code is what makes a shell chain safe.
    """
    w = stub(_StubWorker(settles_after=None))
    result = _run(["stop", APP, "--yes"])
    # Guard the premise: a non-zero exit from a REFUSED OPTION would satisfy this assertion while
    # saying nothing about the stop. Require that the command actually reached the worker.
    assert w.stop_calls, (
        f"stop_app was never called, so a non-zero exit here means the invocation was rejected, "
        f"not that the stop was unconfirmed. output={result.output!r}"
    )
    assert result.exit_code != 0, (
        "the stop was never confirmed, so a `stop && next-step` chain would proceed against an "
        f"app that is still deployed. output={result.output!r}"
    )


#: The largest log tail the settle poll may ask for. The wait reads one key, `status`, and
#: `get_app_status` defaults to 30 lines per stream per replica; at the 180s default that is up
#: to ninety such collections for one stop.
#:
#: The lower bound is the part worth stating. **0 does not mean "none" on this path.** Ray's log
#: agent computes `lines = request.lines if request.lines else 1000`, so a falsy tail becomes a
#: THOUSAND lines -- about 33x the default the smaller tail is meant to avoid. An earlier version
#: of this arm asserted `logs_tail == 0` and so pinned that regression in place while reading as a
#: reduction. A negative value is worse still: -1 is "all available logs".
_MAX_POLL_LOG_TAIL = 1


def test_the_settle_poll_asks_for_a_minimal_log_tail_and_never_a_falsy_one(
    stub, fast_clock
):
    """Bounds, not a literal, and the lower bound is as load-bearing as the upper one.

    Asserted on EVERY poll, not just the first: a loop that sends the flag once and then falls
    back to a bare call would otherwise pass.

    **What this arm cannot do**, stated rather than implied: it drives a stub, so it observes the
    ARGUMENT and not what Ray does with it. The claim that 0 means a thousand lines is measured
    elsewhere — against ray 2.55.1, `tail=30` returned 30 lines, `tail=0` returned 1000, `tail=-1`
    returned everything, and `ray/dashboard/modules/log/log_agent.py` contains
    `lines = request.lines if request.lines else 1000`. This arm's job is only to keep the
    argument inside the range that measurement justifies.
    """
    w = stub(_StubWorker(settles_after=None))
    _run(["stop", APP, "--yes"])

    assert (
        w.status_polls > 1
    ), f"premise: this arm needs several polls to be meaningful, got {w.status_polls}"

    def _bad(kwargs):
        tail = kwargs.get("logs_tail", "<ABSENT>")
        if tail == "<ABSENT>":
            return "did not bound the log tail at all (worker default 30 applies)"
        if not isinstance(tail, int) or isinstance(tail, bool):
            return f"logs_tail is not an int: {tail!r}"
        if tail < 1:
            return (
                f"logs_tail={tail} is falsy or negative, which on this path means MORE logs, "
                "not fewer: Ray turns a falsy tail into 1000 lines and -1 into all of them"
            )
        if tail > _MAX_POLL_LOG_TAIL:
            return f"logs_tail={tail} exceeds the minimal tail this poll needs"
        return None

    offenders = [(k, why) for k in w.status_kwargs if (why := _bad(k))]
    assert not offenders, (
        f"{len(offenders)} of {len(w.status_kwargs)} status polls asked for a log tail this "
        f"command neither reads nor should pay for: {offenders[:3]}"
    )


def _stop_option(name):
    """The live click.Option object for `apps stop --<name>`, read off the real command."""
    stop_cmd = apps_group.commands["stop"]
    for param in stop_cmd.params:
        if param.name == name:
            return param
    raise AssertionError(
        f"`apps stop` has no --{name} option; params={[p.name for p in stop_cmd.params]}"
    )


def test_the_default_wait_is_at_least_the_workers_own_teardown_budget():
    """A CLI that gives up before the worker is required to inverts the verdict it reports.

    The first draft of this command defaulted to 60s while the worker allows 180 for a single
    teardown -- and the manager records a MEASURED `serve.delete` of 60.09s on a Kubernetes site
    with a confirmation window after it. So on exactly the slow path this wait exists for, the
    command would have exited 1 saying "NOT reporting it as stopped" a few seconds before the
    app went. That turns a false "stopped." into a false failure, which is not an improvement.

    The worker's figure is read from `stop_all_apps`'s own signature rather than from the shared
    constant, deliberately: if someone raises the worker's budget and leaves a literal behind,
    comparing the constant against itself would still pass. This arm is here to notice drift,
    and it can only do that by asking the other side.
    """
    import inspect

    from bioengine.apps.manager import AppsManager

    field = (
        inspect.signature(AppsManager.stop_all_apps)
        .parameters["timeout_seconds"]
        .default
    )
    # pydantic hands back a FieldInfo, not the number.
    worker_budget = getattr(field, "default", field)
    assert isinstance(worker_budget, (int, float)), (
        "could not read the worker's own teardown budget, so this arm proves nothing -- it must "
        f"fail rather than pass vacuously. got={field!r}"
    )

    cli_default = _stop_option("timeout").default
    assert cli_default >= worker_budget, (
        f"`apps stop --timeout` defaults to {cli_default}s while the worker allows "
        f"{worker_budget}s for one application to finish undeploying. The command would report "
        "a stop as unconfirmed, and exit non-zero, while the worker was still inside its own "
        "budget."
    )


def test_the_timeout_message_does_not_send_the_user_back_into_a_refusal(
    stub, fast_clock
):
    """The advice printed on timeout has to work when it is followed.

    "retry with a longer --timeout" does not: by then the app has usually gone, and `stop_app`
    refuses an application the worker no longer has ("is not currently deployed"). The user
    would read a refusal as the stop having failed -- the same misreading this whole row is
    about, moved one step later. The read-only status command answers in both cases.
    """
    w = stub(_StubWorker(settles_after=None))
    result = _run(["stop", APP, "--yes", "--timeout", "1"])

    assert w.stop_calls, f"stop_app was never called. output={result.output!r}"
    assert (
        result.exit_code != 0
    ), f"premise: this arm needs the timeout path. {result.output!r}"
    assert "longer --timeout" not in result.output, (
        "the timeout message still tells the user to retry the stop with a longer timeout, "
        f"which the worker refuses once the application has gone. output={result.output!r}"
    )
    assert f"apps status {APP}" in result.output, (
        "the timeout message must point at the read-only command that can actually answer "
        f"whether the stop finished. output={result.output!r}"
    )


def test_the_wait_can_be_declined_and_then_the_message_promises_nothing(stub):
    """--no-wait keeps the old return-immediately speed, without the false claim."""
    w = stub(_StubWorker(settles_after=None))
    result = _run(["stop", APP, "--yes", "--no-wait"])

    assert w.stop_calls, "stop_app was not called"
    assert w.status_polls == 0, f"--no-wait still polled {w.status_polls} time(s)"
    assert (
        f"Application '{APP}' stopped." not in result.output
    ), f"--no-wait cannot know the app stopped, so it must not say so. output={result.output!r}"
    assert result.exit_code == 0, f"exit={result.exit_code} output={result.output!r}"
