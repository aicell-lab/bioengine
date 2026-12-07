"""Unit tests for scoping the Ray shutdown to the cluster that owns it.

``ray stop`` takes no cluster selector and kills every Ray process the invoking
user owns on the node, so on a shared HPC login node stopping one BioEngine
worker silently kills every other worker of the same account.
``RayCluster._find_cluster_processes`` is what replaces it: it claims only the
processes belonging to this cluster. These tests drive it against a stubbed
process table, so no Ray cluster is needed.

**The temp dir is a REAL directory, created per test.** Attribution reads the
Ray session directories that exist under this worker's temp dir, because the
path string is not a cluster identity: the container launcher binds every
worker's own host workspace directory to the same in-container path and
rewrites ``--workspace-dir`` to match, so two workers on one node present an
identical temp dir string. A fixture that only made the string up could not
tell a correct selector from one that claims a co-tenant's processes, which is
why ``site`` puts our session directory on disk and leaves the co-tenant's off
it — that asymmetry is what the bind mount produces, and it is the whole test.
"""

import logging
import os
from dataclasses import dataclass

import pytest

from bioengine.cluster import ray_cluster as ray_cluster_module
from bioengine.cluster.ray_cluster import RayCluster

OUR_SESSION_NAME = "session_2026-10-25_08-41-39_029528_27"
THEIR_SESSION_NAME = "session_2026-10-25_02-34-02_118802_9"


@dataclass
class _Site:
    """One node's worth of paths, with our temp dir actually on disk."""

    our_temp_dir: str
    our_session: str
    their_temp_dir: str
    their_session: str
    # A co-tenant that collided with us on the temp dir STRING — a different
    # host directory bound to the same in-container path, so its session
    # directory is NOT under our temp dir even though its processes name it.
    colliding_session: str


@pytest.fixture
def site(tmp_path):
    our_temp_dir = tmp_path / "u" / ".bioengine" / "ray"
    their_temp_dir = tmp_path / "u" / ".bioengine" / "ray-other"

    (our_temp_dir / OUR_SESSION_NAME).mkdir(parents=True)
    # Ray's own symlink to the newest session. Present because it is present
    # in reality, and a selector that treated it as a session name would be
    # matching a string no Ray process carries.
    (our_temp_dir / "session_latest").symlink_to(our_temp_dir / OUR_SESSION_NAME)
    (their_temp_dir / THEIR_SESSION_NAME).mkdir(parents=True)

    return _Site(
        our_temp_dir=str(our_temp_dir),
        our_session=f"{our_temp_dir}/{OUR_SESSION_NAME}",
        their_temp_dir=str(their_temp_dir),
        their_session=f"{their_temp_dir}/{THEIR_SESSION_NAME}",
        colliding_session=f"{our_temp_dir}/{THEIR_SESSION_NAME}",
    )


class _FakeProcess:
    def __init__(self, pid, name, cmdline, ppid=1):
        self.pid = pid
        self.info = {"name": name, "cmdline": cmdline.split(" "), "ppid": ppid}

    def cmdline(self):
        return self.info["cmdline"]


def _cluster(temp_dir, port=6379, logger=None, ports_resolved=True):
    cluster = RayCluster.__new__(RayCluster)
    cluster.logger = logger or logging.getLogger("test")
    cluster.ray_cluster_config = {
        "ray_temp_dir": temp_dir,
        "head_node_address": "10.0.0.1",
        "ports": {"head_node": port},
    }
    # Stated explicitly rather than left to a default, because it decides
    # whether the GCS address counts as this worker's identity. `True` is the
    # state of a worker whose cluster is up, which is the shutdown path; the
    # startup path is `False` and the tests that exercise it say so.
    cluster._ports_resolved = ports_resolved
    return cluster


@pytest.fixture
def process_table(monkeypatch, site):
    """Install a stubbed process table and return the claimed pids."""

    def install(processes, temp_dir=None, port=6379, logger=None, ports_resolved=True):
        monkeypatch.setattr(
            ray_cluster_module.psutil, "process_iter", lambda attrs: list(processes)
        )
        cluster = _cluster(
            temp_dir or site.our_temp_dir,
            port=port,
            logger=logger,
            ports_resolved=ports_resolved,
        )
        buckets = cluster._find_cluster_processes()
        return buckets, {p.pid for bucket in buckets for p in bucket}

    return install


def _client_server(pid, port=6379, address="10.0.0.1"):
    """Ray's client server, which identifies its cluster ONLY by GCS address.

    Its real argv is `setup_worker.py -m ray.util.client.server --address=...
    --host=... --port=... --mode=... --language=...` -- no temp dir and no
    session (Ray's `start_ray_client_server`). So it is the one process the
    session-directory discriminator cannot speak for.
    """
    return _FakeProcess(
        pid,
        "python3.11",
        f"/usr/bin/python3.11 /sp/ray/_private/workers/setup_worker.py "
        f"-m ray.util.client.server --address={address}:{port} "
        f"--host=127.0.0.1 --port=10001 --mode=proxy --language=PYTHON",
    )


def _raylet(pid, session, ppid=1):
    return _FakeProcess(
        pid,
        "raylet",
        f"/sp/ray/core/src/ray/raylet/raylet --raylet_socket_name={session}/sockets/raylet",
        ppid,
    )


def _gcs(pid, session):
    return _FakeProcess(
        pid,
        "gcs_server",
        f"/sp/ray/core/src/ray/gcs/gcs_server --log_dir={session}/logs",
    )


def test_claims_a_process_naming_our_temp_dir(process_table, site):
    _, claimed = process_table([_gcs(10, site.our_session)])
    assert claimed == {10}


def test_leaves_another_clusters_processes_alone(process_table, site):
    """The whole point: a second worker on the same node must survive."""
    _, claimed = process_table(
        [
            _gcs(10, site.our_session),
            _gcs(20, site.their_session),
            _raylet(21, site.their_session),
        ]
    )
    assert claimed == {10}


def test_claims_the_client_server_by_gcs_address(process_table):
    """``ray.util.client.server`` names the GCS address, never the temp dir.

    This is the SHUTDOWN state: the cluster is up, so the ports are resolved
    and the worker owns a session, and only then is the address this worker's
    own. The startup state is a different answer and has its own tests below.
    """
    client = _FakeProcess(
        11,
        "python3.11",
        "/usr/bin/python3.11 -m ray.util.client.server --address=10.0.0.1:6379 --port=10001",
    )
    _, claimed = process_table([client], ports_resolved=True)
    assert claimed == {11}


def test_does_not_claim_another_clusters_client_server(process_table):
    client = _FakeProcess(
        21,
        "python3.11",
        "/usr/bin/python3.11 -m ray.util.client.server --address=10.0.0.1:6380 --port=10001",
    )
    _, claimed = process_table([client])
    assert claimed == set()


def test_claims_renamed_workers_through_their_raylet(process_table, site):
    """``ray::`` workers name no cluster; only their parent raylet does."""
    processes = [
        _raylet(30, site.our_session),
        _FakeProcess(31, "ray::Parked", "ray::Parked", ppid=30),
        _FakeProcess(32, "ray::IDLE", "ray::IDLE", ppid=30),
    ]
    _, claimed = process_table(processes)
    assert claimed == {30, 31, 32}


def test_does_not_claim_another_raylets_workers(process_table, site):
    processes = [
        _raylet(30, site.our_session),
        _raylet(40, site.their_session),
        _FakeProcess(41, "ray::Parked", "ray::Parked", ppid=40),
    ]
    _, claimed = process_table(processes)
    assert claimed == {30}


def test_claims_a_grandchild_worker(process_table, site):
    """The adoption walk repeats, so a worker's own child is not left behind."""
    processes = [
        _raylet(30, site.our_session),
        _FakeProcess(31, "ray::Parked", "ray::Parked", ppid=30),
        _FakeProcess(32, "ray::IDLE", "ray::IDLE", ppid=31),
    ]
    _, claimed = process_table(processes)
    assert claimed == {30, 31, 32}


def test_does_not_claim_the_worker_process_that_is_doing_the_stopping(
    process_table, site
):
    """The BioEngine worker's own argv carries --ray-temp-dir, and killing it
    mid-shutdown would be this fix shooting its own caller. It survives because
    it matches no RAY_PROCESSES keyword, not because of a pid check."""
    worker = _FakeProcess(
        5,
        "python3.11",
        f"/usr/bin/python3.11 -m bioengine worker --mode=slurm --ray-temp-dir {site.our_temp_dir}",
    )
    _, claimed = process_table([worker, _gcs(10, site.our_session)])
    assert claimed == {10}


def test_orders_the_buckets_raylet_first_and_gcs_last(process_table, site):
    """Ray requires this order: the raylet must exit before the agents that
    fate-share with it, and the GCS must exit last."""
    processes = [
        _gcs(10, site.our_session),
        _FakeProcess(
            11,
            "python3.11",
            f"/sp/ray/_private/log_monitor.py --session-dir={site.our_session}",
        ),
        _raylet(12, site.our_session),
    ]
    buckets, claimed = process_table(processes)
    assert claimed == {10, 11, 12}
    assert [p.pid for p in buckets[0]] == [12]
    assert [p.pid for p in buckets[1]] == [11]
    assert [p.pid for p in buckets[2]] == [10]


def test_claims_nothing_when_no_ray_process_is_running(process_table):
    unrelated = _FakeProcess(7, "sshd", "/usr/sbin/sshd -D")
    buckets, claimed = process_table([unrelated])
    assert claimed == set()
    assert buckets == [[], [], []]


def test_does_not_claim_a_client_server_whose_port_merely_starts_with_ours(
    process_table,
):
    """THE PREFIX CASE, and the one that pins ``gcs_argument in argv`` (site 5).

    The address is compared against ``argv`` — a list, so an exact element match — and
    not against ``cmdline``, which is a string where it would be a substring test. The
    distinction is invisible to a decoy on an unrelated port: ``--address=10.0.0.1:6379``
    is not a substring of ``--address=10.0.0.1:6380`` either, so the test above passes
    just as well against the substring form.

    ``:63790`` is the input that separates them, and it is the hazard the code comment
    names: our address IS a substring of this one, so a substring comparison claims a
    client server belonging to a different cluster — and ``_find_cluster_processes``
    exists to stop exactly that, because what it feeds is a shutdown.
    """
    other = _FakeProcess(
        31,
        "python3.11",
        "/usr/bin/python3.11 -m ray.util.client.server --address=10.0.0.1:63790 --port=10001",
    )
    _, claimed = process_table([other])
    assert claimed == set()


def test_the_prefix_case_still_claims_our_own_client_server(process_table):
    """Positive control for the test above, run in the same shape.

    Without this, a ``_find_cluster_processes`` that claimed NOTHING — a broken stub, a
    config whose port never reached the comparison — would satisfy the prefix test while
    measuring nothing at all.
    """
    ours = _FakeProcess(
        32,
        "python3.11",
        "/usr/bin/python3.11 -m ray.util.client.server --address=10.0.0.1:6379 --port=10001",
    )
    theirs = _FakeProcess(
        33,
        "python3.11",
        "/usr/bin/python3.11 -m ray.util.client.server --address=10.0.0.1:63790 --port=10001",
    )
    _, claimed = process_table([ours, theirs])
    assert claimed == {32}


# --------------------------------------------------------------------------
# The co-tenant that collides on the temp dir STRING.
#
# Every test above gives the co-tenant a different temp dir
# ('<temp>-other'), so the path string alone separates the two clusters and
# they pass against a selector that trusts it. The launcher does not leave
# the strings different: it binds each worker's own host workspace directory
# to the SAME in-container path and rewrites '--workspace-dir' to match, so
# both workers report the identical temp dir and the string stops being an
# identity. These tests use 'site.colliding_session' — the co-tenant's
# session name under OUR temp dir string — which is what its processes
# actually carry on that node, and they are the ones that fail against the
# string-only selector.
# --------------------------------------------------------------------------


def test_does_not_claim_a_co_tenant_sharing_the_same_temp_dir_string(
    process_table, site
):
    """The defect, stated directly. Both workers report the same temp dir.

    Our session directory is on disk under that temp dir; the co-tenant's is
    under its own host directory and so is not, because the bind mount is what
    makes two identical paths different directories. Attribution has to come
    from that asymmetry and not from the path.
    """
    processes = [
        _gcs(10, site.our_session),
        _raylet(11, site.our_session),
        _gcs(20, site.colliding_session),
        _raylet(21, site.colliding_session),
    ]
    _, claimed = process_table(processes)
    assert claimed == {10, 11}


def test_a_starting_worker_claims_nothing_while_a_co_tenant_runs(
    process_table, tmp_path, site
):
    """Startup cleanup, which is where this did its damage.

    A worker runs the forced cleanup before it has started Ray, so it owns no
    session directory at all. Everything the scan can see belongs to the
    co-tenant, and the honest answer is to claim nothing — which is what makes
    ``_shutdown_head_node`` report "Did not find any active Ray processes."
    rather than "All Ray processes stopped successfully".
    """
    fresh_temp_dir = tmp_path / "fresh" / ".bioengine" / "ray"
    fresh_temp_dir.mkdir(parents=True)
    processes = [
        _gcs(20, f"{fresh_temp_dir}/{THEIR_SESSION_NAME}"),
        _raylet(21, f"{fresh_temp_dir}/{THEIR_SESSION_NAME}"),
        _FakeProcess(22, "ray::Parked", "ray::Parked", ppid=21),
        # The co-tenant's CLIENT SERVER, on the port a starting worker still
        # has configured. Left out of this set, the test passed while a
        # starting worker was terminating exactly this process.
        _client_server(23, port=6379),
    ]
    buckets, claimed = process_table(
        processes, temp_dir=str(fresh_temp_dir), ports_resolved=False
    )
    assert claimed == set()
    assert buckets == [[], [], []]


def test_does_not_adopt_a_co_tenants_renamed_workers(process_table, site):
    """The ppid walk must not re-admit what the session check excluded.

    A co-tenant's ``ray::`` workers name no cluster, so they are claimed or not
    purely by whether their parent raylet was claimed. If the collision case
    let that raylet through, every worker under it follows.
    """
    processes = [
        _raylet(11, site.our_session),
        _FakeProcess(12, "ray::Ours", "ray::Ours", ppid=11),
        _raylet(21, site.colliding_session),
        _FakeProcess(22, "ray::Theirs", "ray::Theirs", ppid=21),
        _FakeProcess(23, "ray::TheirsChild", "ray::TheirsChild", ppid=22),
    ]
    _, claimed = process_table(processes)
    assert claimed == {11, 12}


def test_claims_nothing_when_the_temp_dir_cannot_be_read(process_table, tmp_path):
    """Fails closed, on purpose.

    A worker that cannot list its own temp dir does not know which sessions it
    owns. The harm this guards against is terminating another worker's
    processes, so an unreadable directory claims nothing rather than falling
    back to the path-string match it replaced.
    """
    missing = tmp_path / "does" / "not" / "exist"
    processes = [_gcs(10, f"{missing}/{OUR_SESSION_NAME}")]
    buckets, claimed = process_table(processes, temp_dir=str(missing))
    assert claimed == set()
    assert buckets == [[], [], []]


def test_session_latest_is_not_treated_as_a_session_name(process_table, site):
    """``session_latest`` is Ray's symlink, not a session.

    Listing the temp dir returns it alongside the real session directories. No
    Ray process names it, so admitting it to the owned set would widen nothing
    on its own — but it would make the set non-empty for a worker that owns no
    session yet, which is the startup case above.
    """
    cluster = _cluster(site.our_temp_dir)
    assert cluster._own_ray_session_dirs() == [OUR_SESSION_NAME]


def test_reports_the_processes_it_left_alone(process_table, site, caplog):
    """The co-tenant's processes are logged, not silently dropped.

    Leaving them alone is correct, and it is also what a worker would do if its
    own session directory had been removed from under a running cluster. The
    two are indistinguishable from the claimed set alone, so the pids and the
    sessions the worker does own go into the log for a human to tell apart.
    """
    logger = logging.getLogger("test_disowned")
    logger.propagate = True
    processes = [
        _gcs(10, site.our_session),
        _gcs(20, site.colliding_session),
        _raylet(21, site.colliding_session),
    ]
    with caplog.at_level(logging.INFO, logger="test_disowned"):
        _, claimed = process_table(processes, logger=logger)
    assert claimed == {10}
    messages = [r.getMessage() for r in caplog.records]
    assert any("Left 2 Ray process(es) alone" in m for m in messages), messages
    assert any("[20, 21]" in m for m in messages), messages
    assert any(OUR_SESSION_NAME in m for m in messages), messages


async def test_shutdown_reports_finding_nothing_rather_than_stopping_a_co_tenant(
    monkeypatch, tmp_path, caplog
):
    """Clause 2 of the issue, read off ``_shutdown_head_node`` itself.

    ``_shutdown_head_node`` returns early with "Did not find any active Ray
    processes." only when it claimed none, and reaches "All Ray processes
    stopped successfully" only when it claimed some and none survived. A
    starting worker that logged the second line had terminated processes it did
    not create. This asserts the line AND that nothing was signalled.
    """
    fresh_temp_dir = tmp_path / "fresh" / ".bioengine" / "ray"
    fresh_temp_dir.mkdir(parents=True)
    their_session = f"{fresh_temp_dir}/{THEIR_SESSION_NAME}"

    signalled = []

    class _CoTenantProcess(_FakeProcess):
        """A co-tenant's process that records signals instead of dying.

        ``wait`` raises ``TimeoutExpired`` so that ``psutil.wait_procs`` treats
        it as still alive. That matters for the arm this test is written
        against: with the string-only selector these processes ARE claimed, and
        without a usable ``wait`` the run would raise ``AttributeError`` inside
        the shutdown instead of failing the assertions — an error that proves
        the test cannot run, not that the defect is present.
        """

        def terminate(self):
            signalled.append(("terminate", self.pid))

        def kill(self):
            signalled.append(("kill", self.pid))

        def is_running(self):
            return True

        def wait(self, timeout=None):
            raise ray_cluster_module.psutil.TimeoutExpired(timeout or 0, pid=self.pid)

    theirs = [
        _CoTenantProcess(
            20,
            "gcs_server",
            f"/sp/ray/core/src/ray/gcs/gcs_server --log_dir={their_session}/logs",
        ),
        _CoTenantProcess(
            21,
            "raylet",
            f"/sp/ray/core/src/ray/raylet/raylet --raylet_socket_name={their_session}/sockets/raylet",
        ),
        # The co-tenant's client server on the default port. Omitting it is
        # what let this test pass while the shutdown was still killing it.
        _CoTenantProcess(
            22,
            "python3.11",
            "/usr/bin/python3.11 /sp/ray/_private/workers/setup_worker.py "
            "-m ray.util.client.server --address=10.0.0.1:6379 "
            "--host=127.0.0.1 --port=10001 --mode=proxy --language=PYTHON",
        ),
    ]
    monkeypatch.setattr(
        ray_cluster_module.psutil, "process_iter", lambda attrs: list(theirs)
    )

    logger = logging.getLogger("test_shutdown_scoping")
    logger.propagate = True
    # The startup state: forced cleanup runs before `_set_cluster_ports`.
    cluster = _cluster(str(fresh_temp_dir), logger=logger, ports_resolved=False)

    with caplog.at_level(logging.INFO, logger="test_shutdown_scoping"):
        await cluster._shutdown_head_node(grace_period=1)

    messages = [r.getMessage() for r in caplog.records]
    assert any(
        "Did not find any active Ray processes." in m for m in messages
    ), messages
    assert not any(
        "All Ray processes stopped successfully" in m for m in messages
    ), messages
    assert signalled == [], signalled


def test_a_starting_worker_does_not_claim_a_co_tenants_client_server(
    process_table, tmp_path
):
    """The hole the session discriminator does NOT close on its own.

    The client server carries ``--address`` and nothing else that names a
    cluster, so the session check cannot speak for it. Both halves of that
    address are shared before ``_set_cluster_ports`` runs: the port is the
    configured default, identical for every worker, and under Apptainer the
    host network namespace is shared so the IP matches too. A starting worker
    therefore builds character-for-character the address of whichever worker
    already owns 6379 -- and its forced cleanup runs BEFORE the ports are
    resolved.

    So the address is only an identity once this worker has its own port AND
    its own session. Here it has neither.
    """
    fresh_temp_dir = tmp_path / "fresh" / ".bioengine" / "ray"
    fresh_temp_dir.mkdir(parents=True)
    their_session = f"{fresh_temp_dir}/{THEIR_SESSION_NAME}"
    processes = [
        _gcs(20, their_session),
        _raylet(21, their_session),
        _client_server(22, port=6379),
        # A child of the co-tenant's client server, which the ppid walk would
        # adopt the moment its parent were claimed.
        _FakeProcess(23, "ray::Theirs", "ray::Theirs", ppid=22),
    ]
    buckets, claimed = process_table(
        processes, temp_dir=str(fresh_temp_dir), port=6379, ports_resolved=False
    )
    assert claimed == set(), f"claimed {sorted(claimed)} of a co-tenant's"
    assert buckets == [[], [], []]


def test_the_client_server_is_not_claimed_before_the_ports_are_resolved(
    process_table, site
):
    """Owning a session is not enough on its own.

    A RESTARTING worker does own sessions -- its own leftovers from the
    previous run are still in its temp dir -- and its forced cleanup still
    runs before ``_set_cluster_ports``. So "do we own a session" alone would
    re-open the collision for exactly the worker most likely to hit it.
    """
    processes = [
        _gcs(10, site.our_session),
        _client_server(22, port=6379),
    ]
    _, claimed = process_table(processes, ports_resolved=False)
    assert claimed == {10}, f"claimed {sorted(claimed)}"


def test_the_unclaimed_client_server_is_logged_as_a_possible_leak(
    process_table, site, caplog
):
    """Declining to claim it is right; declining silently is not.

    One of these is a co-tenant's and must live. Another is this worker's own
    client server orphaned by a previous run, which is then leaked -- it names
    no session, so nothing can tell them apart. The port is recoverable and
    another worker's process is not, so the tie is broken toward leaving it,
    and the pid goes in the log so an operator can finish the job by hand.
    """
    logger = logging.getLogger("test_leak")
    logger.propagate = True
    with caplog.at_level(logging.WARNING, logger="test_leak"):
        _, claimed = process_table(
            [_client_server(22, port=6379)], logger=logger, ports_resolved=False
        )
    assert claimed == set()
    messages = [r.getMessage() for r in caplog.records]
    assert any("[22]" in m for m in messages), messages
    assert any("GCS address" in m for m in messages), messages


def test_one_session_name_is_not_a_prefix_of_another(process_table, tmp_path):
    """Ray names sessions ``session_<ts>_<usec>_<pid>``, so the only way one is
    a prefix of another is a trailing-digit difference -- ``_5`` inside
    ``_50``. Needing the same microsecond makes it vanishingly unlikely, but
    an unanchored substring test is the kind of thing that is correct until
    someone changes the name format.

    The co-tenant here is in the one position the temp-dir gate cannot help
    with: it is under the SAME temp dir, so the only thing standing between it
    and being claimed is whether ``session_..._5`` is allowed to match inside
    ``session_..._50``.
    """
    temp_dir = tmp_path / "anchor" / ".bioengine" / "ray"
    short = "session_2026-10-25_08-41-39_029528_5"
    longer = "session_2026-10-25_08-41-39_029528_50"
    # We own the SHORT one only. The co-tenant's longer-named session is not
    # on our disk, exactly as a bind-mounted co-tenant's would not be.
    (temp_dir / short).mkdir(parents=True)

    processes = [
        _gcs(10, f"{temp_dir}/{short}"),
        _raylet(11, f"{temp_dir}/{short}"),
        # Unanchored, `short in cmdline` is TRUE for both of these, and a
        # shutdown would then terminate them.
        _gcs(20, f"{temp_dir}/{longer}"),
        _raylet(21, f"{temp_dir}/{longer}"),
    ]
    _, claimed = process_table(processes, temp_dir=str(temp_dir))
    assert claimed == {10, 11}, f"claimed {sorted(claimed)}"


def test_the_fixture_really_withholds_the_co_tenants_session_directory(site):
    """Precondition for every collision test above, asserted rather than assumed.

    If the fixture ever created the co-tenant's session directory under our
    temp dir, the collision tests would be asking a correct selector to
    disown a session it genuinely owns — they would fail, loudly, rather than
    pass vacuously. The opposite mistake is the dangerous one: a fixture that
    withheld OUR session directory would make every collision test pass
    against a selector that claims nothing at all, which is why both halves
    are checked here.
    """
    entries = sorted(os.listdir(site.our_temp_dir))
    assert OUR_SESSION_NAME in entries
    assert THEIR_SESSION_NAME not in entries
    assert os.path.isdir(os.path.join(site.our_temp_dir, OUR_SESSION_NAME))
    assert not os.path.exists(os.path.join(site.our_temp_dir, THEIR_SESSION_NAME))
