"""``logs_tail=0`` must mean "no log lines", not "a thousand of them".

``logs_tail`` is documented as "If set to -1, retrieves all available logs." It
gives -1 a meaning, says nothing about 0, and the API offers
``{"ProxyDeployment": {"logs_tail": 0}}`` as a worked example of a
per-deployment override. A reader takes 0 as "none". It was the opposite of
none: the worst value a caller could pass.

MEASURED on a live external-cluster worker, ``n_previous_replica=0``, one
call per row, counting the log lines of the reply rather than its bytes so the
aggregation across deployments cannot account for the difference:

    logs_tail=0   -> 1052 lines   162,227 B    <- the "suppress" value
    logs_tail=1   ->    6 lines     4,794 B
    logs_tail=5   ->   21 lines     6,900 B
    logs_tail=30  ->   96 lines    16,213 B    (the default)
    logs_tail=-1  ->  622 lines    93,171 B    ("all available logs")

The mechanism is not ours and it is not subtle. Ray's log agent
(``ray/dashboard/modules/log/log_agent.py:347``, ray 2.55.1) opens with

    lines = request.lines if request.lines else 1000

so 0 is FALSY and becomes a thousand lines, while the ``if lines != -1`` below
it is what makes -1 read from offset 0. We forwarded our own documented
parameter to a library that gives it a third, unrelated meaning.

So the fix is not to translate 0 into some other number to send to Ray. It is to
stop asking Ray at all: 0 lines needs no log query, and a test that pins "Ray is
never called" keeps holding when Ray changes its mind about falsy ``lines``.

WHAT THE CHEAP PASS WOULD LOOK LIKE, so nobody reaches for it: asserting only
that ``stdout``/``stderr`` come back empty can be satisfied by a double that
returns nothing, which is why ``_Recorder`` yields real lines and the tests
assert on the recorded CALLS as well as on the result. And the non-zero cases
below are the arm that must keep PASSING -- a fix that suppressed every tail
value would satisfy a zero-only test and silently delete the feature.
"""

import pytest

from bioengine.cluster.proxy_actor import BioEngineProxyActor

_PLAIN_CLASS = BioEngineProxyActor.__ray_metadata__.modified_class

#: Two multi-line streams. Deliberately longer than any tail asked for below, so
#: "the double happened to return nothing" can never be the reason a case passes.
_STDOUT = "\n".join(f"out line {i}" for i in range(1, 51))
_STDERR = "\n".join(f"err line {i}" for i in range(1, 51))


class _Recorder:
    """Stands in for ``ray.util.state.get_log`` and records every call.

    Returns a generator, because that is what the real one returns. It honours
    ``tail`` the way a correct log API would -- the LAST n lines -- which is what
    lets a non-zero case assert a real slice rather than a constant.

    ``encoding`` and ``errors`` are modelled on the real signature
    (``ray/util/state/api.py``, ray 2.55.1): with ``encoding=None`` the real
    generator yields raw ``bytes`` and leaves decoding to the caller, and the
    production code now asks for exactly that so it can join the chunks before
    decoding them. A double that only accepted the older keyword set would make
    this file pass against code that can no longer call Ray at all.
    """

    def __init__(self):
        self.calls = []

    def __call__(
        self,
        *,
        address,
        actor_id,
        tail,
        timeout,
        suffix,
        encoding="utf-8",
        errors="strict",
    ):
        self.calls.append(
            {
                "actor_id": actor_id,
                "tail": tail,
                "suffix": suffix,
                "encoding": encoding,
            }
        )
        text = _STDOUT if suffix == "out" else _STDERR
        lines = text.split("\n")
        if tail is not None and tail >= 0:
            lines = lines[len(lines) - tail :] if tail else lines
        payload = "\n".join(lines)
        if encoding is None:
            return iter([payload.encode("utf-8")])
        return iter([payload.encode("utf-8").decode(encoding, errors)])


def _actor():
    """A proxy actor instance with no ``__init__`` and no Ray cluster."""
    actor = object.__new__(_PLAIN_CLASS)
    actor.gcs_address = "127.0.0.1:6379"
    actor.application_replicas = {}
    return actor


@pytest.fixture
def recorder(monkeypatch):
    rec = _Recorder()
    monkeypatch.setattr("bioengine.cluster.proxy_actor.get_log", rec)
    return rec


# ── The defect itself.


def test_zero_returns_no_log_lines(recorder):
    """``tail=0`` yields empty streams. This is the clause-1 behaviour."""
    logs = _actor().get_actor_logs(actor_id="actor-1", tail=0)
    assert (
        logs["stdout"] == []
    ), f"expected no stdout, got {len(logs['stdout'])} line(s)"
    assert (
        logs["stderr"] == []
    ), f"expected no stderr, got {len(logs['stderr'])} line(s)"


def test_zero_never_asks_ray_for_logs(recorder):
    """Nothing is queried at all, so Ray's reading of falsy ``lines`` is moot.

    This is the assertion that survives a Ray upgrade. A fix that translated 0
    into some other number would still pass the test above and would still be
    at the mercy of whatever that number means next release.
    """
    _actor().get_actor_logs(actor_id="actor-1", tail=0)
    assert recorder.calls == [], (
        "tail=0 reached Ray's get_log with "
        f"{[c['tail'] for c in recorder.calls]} -- a log query for zero lines"
    )


def test_zero_is_not_more_than_one(recorder):
    """The inversion, stated as the comparison the row measured.

    Pre-fix this is the case that reddens hardest: 0 returned a thousand lines
    where 1 returned one.
    """
    actor = _actor()
    zero = actor.get_actor_logs(actor_id="actor-1", tail=0)
    one = actor.get_actor_logs(actor_id="actor-1", tail=1)
    n_zero = len(zero["stdout"]) + len(zero["stderr"])
    n_one = len(one["stdout"]) + len(one["stderr"])
    assert n_zero <= n_one, (
        f"tail=0 returned {n_zero} lines and tail=1 returned {n_one}: "
        "0 is documented as suppression and returns MORE than 1"
    )


def test_zero_keeps_the_replica_metadata(recorder):
    """Suppressing logs is not suppressing the replica.

    ``creation_timestamp`` and ``timezone`` are how a caller tells one replica
    from another and places a log line in time. Dropping them would make the
    payload smaller while breaking the dashboard, so a smaller payload is not on
    its own the thing being asked for.
    """
    logs = _actor().get_actor_logs(
        actor_id="actor-1",
        tail=0,
        timezone="Europe/Stockholm",
        creation_timestamp=1796463189.36,
    )
    assert logs["timezone"] == "Europe/Stockholm"
    assert logs["creation_timestamp"] == pytest.approx(1796463189.36)


# ── The arm that must keep passing: every other tail value is untouched.


@pytest.mark.parametrize("tail", [1, 5, 30, -1])
def test_a_non_zero_tail_still_queries_ray_with_that_value(recorder, tail):
    """A fix that suppressed everything would satisfy the zero-only cases."""
    _actor().get_actor_logs(actor_id="actor-1", tail=tail)
    assert [c["tail"] for c in recorder.calls] == [tail, tail], (
        f"tail={tail} should reach get_log once per stream with that value; "
        f"recorded {[c['tail'] for c in recorder.calls]}"
    )
    assert sorted(c["suffix"] for c in recorder.calls) == ["err", "out"]


@pytest.mark.parametrize("tail,expected", [(1, 1), (5, 5), (30, 30)])
def test_a_non_zero_tail_still_returns_that_many_lines(recorder, tail, expected):
    logs = _actor().get_actor_logs(actor_id="actor-1", tail=tail)
    assert len(logs["stdout"]) == expected
    assert len(logs["stderr"]) == expected


def test_the_default_tail_is_unchanged(recorder):
    """The default is 100 on this method and is not the thing being fixed."""
    _actor().get_actor_logs(actor_id="actor-1")
    assert [c["tail"] for c in recorder.calls] == [100, 100]


# ── The same question one layer up, where the documented example lives.


def test_deployment_logs_with_zero_tail_suppresses_every_replica(recorder, monkeypatch):
    """``{"ProxyDeployment": {"logs_tail": 0}}`` is offered as an EXAMPLE.

    Following the example is what maximised the payload, so the layer the
    example names has to honour it too -- and it must keep reporting WHICH
    replicas exist.
    """
    actor = _actor()
    monkeypatch.setattr(
        type(actor),
        "get_deployment_replicas",
        lambda self, application_id, deployment_name: {
            "r1": "actor-1",
            "r2": "actor-2",
        },
        raising=True,
    )
    logs = actor.get_deployment_logs(
        application_id="app",
        deployment_name="ProxyDeployment",
        tail=0,
    )
    assert set(logs) == {
        "r1",
        "r2",
    }, f"replicas should still be listed; got {set(logs)}"
    for replica_id, entry in logs.items():
        assert entry["stdout"] == [], f"{replica_id} stdout not suppressed"
        assert entry["stderr"] == [], f"{replica_id} stderr not suppressed"
    assert recorder.calls == [], (
        "a zero tail still queried Ray once per replica per stream: "
        f"{len(recorder.calls)} call(s)"
    )
