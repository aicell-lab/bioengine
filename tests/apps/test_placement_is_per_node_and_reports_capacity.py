"""Placement must decide per node, and report the numbers it cannot turn into a verdict.

``largest_node_capacity`` maximised every resource independently across the cluster, so a
requirement could read as placeable when **no single node** held all of it. A replica is one
actor and has to fit on one node, so that is a structural error. That is Case A, and it is
fixed: ``unschedulable`` is now ANDed per node, over TOTAL capacity.

The incident that prompted the report was a different failure of the same map: the projection
read ``total_cpu`` and never ``used_cpu``, so a node whose CPU was entirely consumed still
advertised its full capacity and the deploy pended for twenty minutes against a status saying
nothing was wrong. That is Case B.

**Case B is answered with numbers, not a second boolean, and the absence of that boolean is
itself pinned here.** ``get_app_status`` cannot separate a replica's own granted lease from
anyone else's -- Ray counts the lease in ``used_*`` while ``node_id`` is still unset during
``PENDING_ALLOCATION`` -- so a "no room right now" verdict would fire on every healthy cold
start that needs more than half of its node. A verdict that is wrong in the normal case is
worse than none. ``capacity_by_node`` reports total and used per node, with the caveat attached,
and lets the reader decide.

The arm that matters most for not breaking anything is ``test_case_b_does_not_flip_the_...``:
a transiently busy node must NOT flip ``unschedulable``.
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


def test_case_b_the_consumed_node_is_visible_in_the_numbers():
    """RED on main: the projection carried no per-node usage at all, which is the incident.

    This is Case B's answer. Not "is there room" -- that question cannot be answered from this
    status -- but "here is the node, here is what it has, here is what is taken", which is what
    a reader needed and did not have while the deploy pended.
    """
    result = describe_placement(MSG, BUSY)

    rows = result.get("capacity_by_node", "<ABSENT>")
    assert rows != "<ABSENT>", (
        "the projection reports no per-node capacity at all, so a reader watching a pending "
        f"deploy still cannot see that a node is full. got={result!r}"
    )
    assert set(rows) == {"only"}, f"wrong nodes reported: {rows!r}"
    assert rows["only"]["total"]["CPU"] == 10.0, f"{rows!r}"
    assert rows["only"]["used"]["CPU"] == 10.0, (
        "the node's CPU is entirely consumed and that is the whole content of the incident; "
        f"it has to appear in the numbers. got={rows!r}"
    )
    # Without the requirement beside them the rows cannot be acted on.
    assert result.get("required_resources") == NEED, f"{result!r}"


def test_the_used_figures_carry_their_caveat():
    """The numbers are only safe to publish WITH this sentence, so assert the sentence.

    `used` can already include the pending replica's own lease. A reader who does not know that
    will compute a shortfall against the replica itself and conclude the cluster is full when it
    is in the middle of placing them. The note is load-bearing, not decoration.
    """
    note = describe_placement(MSG, BUSY).get("capacity_note", "")
    assert "used" in note and "lease" in note, (
        "the per-node usage figures are reported without saying that they may include this "
        f"deployment's own replica lease. note={note!r}"
    )


def test_no_room_right_now_is_deliberately_NOT_a_boolean():
    """Pins a decision, which is why it is an arm and not a comment.

    A later reader looking at `used_*` sitting right there will be tempted to derive the obvious
    boolean. It cannot be derived correctly, and the whole of Case B's design is that it is not
    attempted. If someone adds one, this goes red and they have to argue with the reasoning
    rather than rediscover it.
    """
    for nodes in (BUSY, ROOMY, SPLIT, None):
        result = describe_placement(MSG, nodes)
        offenders = [
            k
            for k, v in result.items()
            if isinstance(v, bool) and k not in {"unschedulable"}
        ]
        assert not offenders, (
            "a boolean other than `unschedulable` appeared in the placement projection: "
            f"{offenders}. 'no room right now' cannot be computed from a status that counts a "
            f"pending replica's own lease in used_*. nodes={nodes!r} got={result!r}"
        )


def test_case_b_does_not_flip_the_structural_signal():
    """The load-bearing guarantee: a busy cluster is NOT an unschedulable one.

    This is what keeps `unschedulable` usable by health checks. If this arm ever goes red, the
    structural verdict has become contention sensitive -- which is the regression the design was
    chosen to avoid, not a detail.
    """
    result = describe_placement(MSG, BUSY)
    assert result["unschedulable"] is False, (
        "the node is merely full; it could hold this replica when idle, so the STRUCTURAL "
        f"verdict must stay false. got={result!r}"
    )


def test_a_cluster_with_room_reports_no_structural_problem():
    """The positive half -- without it, a function returning True for everything would pass."""
    result = describe_placement(MSG, ROOMY)
    assert result["unschedulable"] is False
    assert result["capacity_by_node"]["only"]["used"]["CPU"] == 1.0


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
    once. `fits_on_any_node` returns None rather than False for exactly this.
    """
    result = describe_placement(MSG, nodes)
    assert result["unschedulable"] is False, f"{why}: {result!r}"


def test_an_unreadable_usage_figure_is_omitted_rather_than_called_zero():
    """A node whose totals read but whose usage does not must not be reported as idle.

    Reporting `used: 0` there is the same overstatement as the original defect, one level down:
    it would tell a reader the node is empty when nothing is known about it.
    """
    result = describe_placement(MSG, {"n": {"total_cpu": 10.0, "total_gpu": 1.0}})
    row = result["capacity_by_node"]["n"]
    assert row["total"]["CPU"] == 10.0, f"{row!r}"
    assert "CPU" not in row["used"], (
        "the node's usage figure was unreadable, but it was reported anyway -- a reader would "
        f"take this node for idle. got={row!r}"
    )


def test_fits_on_any_node_distinguishes_unknown_from_no():
    """None and False are different answers and the callers depend on it."""
    from bioengine.apps.placement import fits_on_any_node

    assert fits_on_any_node(NEED, SPLIT) is False
    assert fits_on_any_node(NEED, BUSY) is True  # structural: totals, not usage
    assert fits_on_any_node(NEED, None) is None
    assert fits_on_any_node(None, ROOMY) is None


def test_node_capacities_reports_totals_untouched_by_usage():
    from bioengine.apps.placement import node_capacities

    over = {"n": _node(4.0, 1.0, used_cpu=6.0, used_gpu=0.0)}
    totals = node_capacities(over)
    assert totals["n"]["CPU"] == 4.0, f"totals must be untouched by usage: {totals!r}"


def test_capacity_by_node_reports_usage_beyond_total_as_measured():
    """`used` is a REPORTED figure, so it is passed through rather than clamped.

    Clamping would hide a status that is internally inconsistent, and a reader comparing total
    against used is better served by seeing that than by a tidied number. (The structural verdict
    never reads `used`, so nothing downstream can be skewed by it.)
    """
    from bioengine.apps.placement import capacity_by_node

    rows = capacity_by_node({"n": _node(4.0, 1.0, used_cpu=6.0, used_gpu=0.0)})
    assert rows["n"]["total"]["CPU"] == 4.0
    assert rows["n"]["used"]["CPU"] == 6.0, f"used was altered on the way out: {rows!r}"


def test_the_per_node_numbers_are_reported_so_a_reader_need_not_trust_the_verdict():
    result = describe_placement(MSG, SPLIT)
    rows = result.get("capacity_by_node")
    assert rows, f"no per-node detail was reported: {result!r}"
    assert result["required_resources"] == NEED
    assert set(rows) == {"big-cpu", "tiny-gpu"}
    assert rows["big-cpu"]["total"]["CPU"] == 10.0
    assert rows["tiny-gpu"]["total"]["GPU"] == 1.0
