"""Placement must ask two different questions, and ask each one per node.

``largest_node_capacity`` maximised every resource independently across the cluster, so a
requirement could read as placeable when **no single node** held all of it. A replica is one
actor and has to fit on one node, so that is a structural error.

The incident that prompted this was a different failure of the same map: it reads ``total_cpu``
and never ``used_cpu``, so a node whose CPU was entirely consumed still advertised its full
capacity and the deploy pended for twenty minutes against a status saying nothing was wrong.

The two are deliberately kept apart rather than merged:

* ``unschedulable`` stays STRUCTURAL -- "no node could EVER hold this" -- computed per node over
  TOTAL capacity. Health checks consume it, and it must not flap when the cluster is merely busy.
* ``waiting_for_capacity`` is additive and answers "no node can hold this NOW", computed per node
  over FREE capacity.

The arm that matters most for not breaking anything is the third one: a transiently busy node must
NOT flip ``unschedulable``.
"""

import json

import pytest

# Only `describe_placement` is imported at module scope, and deliberately: it is the one symbol
# that exists on main. Importing the new helpers here would make this file fail to IMPORT against
# unfixed code, which pytest reports as a collection ERROR rather than a failure -- an arm that
# errors has not demonstrated the defect, it has demonstrated that a name is missing. The
# helper-specific arms import them locally instead, so they are the only ones affected.
from bioengine.apps.placement import describe_placement


def _msg(required, available):
    """Serve's PENDING_ALLOCATION message, assembled as Serve assembles it."""
    return (
        "Deployment 'EntryApp' in application 'demo' has 1 replicas that "
        "have taken more than 30s to be scheduled. "
        "This may be due to waiting for the cluster to auto-scale or for a "
        "runtime environment to be installed. "
        f"Resources required for each replica: {json.dumps(required)}, "
        f"total resources available: {json.dumps(available)}. "
        "Use `ray status` for more details."
    )


def _node(total_cpu, total_gpu, used_cpu=0.0, used_gpu=0.0):
    return {
        "total_cpu": total_cpu,
        "total_gpu": total_gpu,
        "used_cpu": used_cpu,
        "used_gpu": used_gpu,
    }


NEED = {"CPU": 5.0, "GPU": 1.0}
MSG = _msg(NEED, {"CPU": 3.0})

#: Case A: the cpu is on one node and the gpu on another. Each resource's independent maximum
#: satisfies the request; no single node does.
SPLIT = {"big-cpu": _node(10.0, 0.0), "tiny-gpu": _node(2.0, 1.0)}

#: Case B: one node that could hold this when idle, but its CPU is entirely consumed.
BUSY = {"only": _node(10.0, 1.0, used_cpu=10.0, used_gpu=0.0)}

#: A node with room for the request right now.
ROOMY = {"only": _node(10.0, 1.0, used_cpu=1.0, used_gpu=0.0)}


def test_case_a_a_split_requirement_is_structurally_unschedulable():
    """RED on main: independent maxima call this placeable; no single node holds both."""
    result = describe_placement(MSG, SPLIT)
    assert result["unschedulable"] is True, (
        "the cpu is on one node and the gpu on another, so no single node can ever hold this "
        f"replica, but placement reported it as schedulable. got={result!r}"
    )


def test_case_b_a_fully_used_node_is_reported_as_waiting_not_as_fine():
    """RED on main: the new field did not exist, and the old map read totals only."""
    result = describe_placement(MSG, BUSY)
    assert result.get("waiting_for_capacity", "<ABSENT>") is True, (
        "the only node's CPU is entirely consumed, so nothing can be placed right now; "
        "this is the signal the incident needed and did not have -- '<ABSENT>' means the field "
        f"does not exist at all. got={result!r}"
    )


def test_case_b_does_not_flip_the_structural_signal():
    """The load-bearing guarantee: a busy cluster is NOT an unschedulable one.

    This is what keeps `unschedulable` usable by health checks. If this arm ever goes red, the
    two questions have been merged again and the structural signal has become contention
    sensitive -- which is the regression the design was chosen to avoid, not a detail.
    """
    result = describe_placement(MSG, BUSY)
    assert result["unschedulable"] is False, (
        "the node is merely full; it could hold this replica when idle, so the STRUCTURAL "
        f"verdict must stay false. got={result!r}"
    )


def test_a_cluster_with_room_reports_neither():
    """The positive half -- without it, a function returning True for everything would pass."""
    result = describe_placement(MSG, ROOMY)
    assert result["unschedulable"] is False
    assert result.get("waiting_for_capacity", "<ABSENT>") is False


@pytest.mark.parametrize(
    "nodes, why",
    [
        (None, "no node information at all"),
        ({}, "an empty node map"),
        ({"n": {}}, "a node reporting no comparable figures"),
        (
            {"n": {"total_cpu": 10.0, "total_gpu": 1.0}},
            "totals readable but usage absent",
        ),
    ],
)
def test_an_unreadable_cluster_is_never_reported_as_unplaceable(nodes, why):
    """Absence of evidence must not become a verdict.

    One bad status read would otherwise mark every deployment in the cluster unschedulable at
    once. `fits_on_any_node` returns None rather than False for exactly this, and both booleans
    must stay false.
    """
    result = describe_placement(MSG, nodes)
    assert result["unschedulable"] is False, f"{why}: {result!r}"
    assert result.get("waiting_for_capacity", "<ABSENT>") is False, f"{why}: {result!r}"


def test_fits_on_any_node_distinguishes_unknown_from_no():
    """None and False are different answers and the callers depend on it."""
    from bioengine.apps.placement import fits_on_any_node

    assert fits_on_any_node(NEED, SPLIT, free=False) is False
    assert fits_on_any_node(NEED, BUSY, free=False) is True
    assert fits_on_any_node(NEED, BUSY, free=True) is False
    assert fits_on_any_node(NEED, None, free=False) is None
    assert fits_on_any_node(None, ROOMY, free=False) is None


def test_free_capacity_is_total_minus_used_and_never_negative():
    from bioengine.apps.placement import node_capacities

    over = {"n": _node(4.0, 1.0, used_cpu=6.0, used_gpu=0.0)}
    free = node_capacities(over, free=True)
    assert (
        free["n"]["CPU"] == 0.0
    ), f"used beyond total must clamp at zero, not go negative: {free!r}"
    totals = node_capacities(over, free=False)
    assert totals["n"]["CPU"] == 4.0, f"totals must be untouched by usage: {totals!r}"


def test_the_per_node_numbers_are_reported_so_a_reader_need_not_trust_the_verdict():
    result = describe_placement(MSG, SPLIT)
    detail = result.get("node_capacity")
    assert detail, f"no per-node detail was reported: {result!r}"
    assert detail["required"] == NEED
    assert set(detail["total"]) == {"big-cpu", "tiny-gpu"}
    assert detail["total"]["big-cpu"]["CPU"] == 10.0
    assert detail["total"]["tiny-gpu"]["GPU"] == 1.0
