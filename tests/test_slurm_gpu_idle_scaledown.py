"""Unit tests for the hardware-side idle check in ``SlurmWorkers``.

``_check_is_idle`` reads Ray resource *reservations*, so a Ray Serve replica that
is alive but serving nothing keeps a GPU worker out of the scale-down candidate
set indefinitely while the physical GPU draws idle power — which is what HPC
sites reap allocations for. ``_sample_gpu_is_busy`` and ``_find_gpu_idle_nodes``
measure the hardware instead; these exercise both against stubs, so no Ray, no
SLURM and no GPU are needed.
"""

import asyncio
import logging
import time
from collections import OrderedDict
from types import SimpleNamespace

import pytest

from bioengine.cluster import slurm_workers as slurm_workers_module
from bioengine.cluster.slurm_workers import SlurmWorkers

logger = logging.getLogger("test")


def _node(job_id, total_gpu=1, used_cpu=16, used_gpu=1):
    return {
        "slurm_job_id": job_id,
        "total_cpu": 16,
        "used_cpu": used_cpu,
        "total_gpu": total_gpu,
        "used_gpu": used_gpu,
    }


# --------------------------------------------------------------------------- #
# _sample_gpu_is_busy
# --------------------------------------------------------------------------- #


class _FakeObjectRef:
    def __init__(self, result):
        self.result = result

    def __await__(self):
        async def resolve():
            if isinstance(self.result, BaseException):
                raise self.result
            if self.result is _HANGS:
                await asyncio.sleep(3600)
            return self.result

        return resolve().__await__()


_HANGS = object()


class _FakeRay:
    """Stand-in for the ``ray`` module as ``_sample_gpu_is_busy`` uses it."""

    def __init__(self, result):
        self.result = result
        self.cancelled = []
        self.options = None

    def remote(self, **options):
        self.options = options
        return lambda fn: SimpleNamespace(
            remote=lambda *args: _FakeObjectRef(self.result)
        )

    def cancel(self, obj_ref, force=False):
        self.cancelled.append(obj_ref)


async def _sample(monkeypatch, result, timeout=None):
    fake_ray = _FakeRay(result)
    monkeypatch.setattr(slurm_workers_module, "ray", fake_ray)
    if timeout is not None:
        monkeypatch.setattr(slurm_workers_module, "GPU_PROBE_TIMEOUT_SECONDS", timeout)
    worker = SimpleNamespace(logger=logger)
    is_busy = await SlurmWorkers._sample_gpu_is_busy(worker, "12345")
    return is_busy, fake_ray


async def test_busy_when_a_gpu_reports_utilization(monkeypatch):
    is_busy, _ = await _sample(monkeypatch, "37, 212.44\n")
    assert is_busy is True


async def test_busy_when_power_is_above_the_site_floor(monkeypatch):
    """Utilization samples a single instant and can read 0 between kernels. The
    power floor is the criterion the site itself reaps on, so staying above it
    is reason enough to keep the node."""
    is_busy, _ = await _sample(monkeypatch, "0, 95.00\n")
    assert is_busy is True


async def test_idle_when_utilization_and_power_are_both_low(monkeypatch):
    """55.70 W is one of the readings NSC terminated a Berzelius job for."""
    is_busy, _ = await _sample(monkeypatch, "0, 55.70\n")
    assert is_busy is False


async def test_busy_if_any_gpu_of_several_is_working(monkeypatch):
    is_busy, _ = await _sample(monkeypatch, "0, 55.70\n88, 301.10\n")
    assert is_busy is True


async def test_power_alone_decides_when_utilization_is_unavailable(monkeypatch):
    is_busy, _ = await _sample(monkeypatch, "[N/A], 61.20\n")
    assert is_busy is False


async def test_unmeasurable_when_no_field_parses(monkeypatch):
    """MIG instances report neither; an unreadable node must not read as idle."""
    is_busy, _ = await _sample(monkeypatch, "[N/A], [N/A]\n")
    assert is_busy is None


async def test_unmeasurable_when_the_probe_raises(monkeypatch):
    is_busy, fake_ray = await _sample(monkeypatch, RuntimeError("node is gone"))
    assert is_busy is None
    assert len(fake_ray.cancelled) == 1


async def test_unmeasurable_when_the_probe_never_returns(monkeypatch):
    is_busy, fake_ray = await _sample(monkeypatch, _HANGS, timeout=0.05)
    assert is_busy is None
    assert len(fake_ray.cancelled) == 1


async def test_probe_books_no_cpu_and_pins_to_the_job(monkeypatch):
    """A node whose CPUs are fully reserved is exactly the case being measured,
    so the probe must not queue behind those reservations."""
    _, fake_ray = await _sample(monkeypatch, "0, 55.70\n")
    assert fake_ray.options["num_cpus"] == 0
    assert "slurm_job_id:12345" in fake_ray.options["resources"]


# --------------------------------------------------------------------------- #
# _find_gpu_idle_nodes
# --------------------------------------------------------------------------- #


class _Sampler:
    def __init__(self, samples, scale_down_threshold=300, check_interval=60):
        self.logger = logger
        self.scale_down_threshold = scale_down_threshold
        self.scale_down_check_interval = check_interval
        self.last_gpu_sample_time = time.time()
        self.gpu_idle_since = {}
        self.worker_deletion_tasks = {}
        self.samples = samples
        self.probed = []
        # GPU-churn brake state. ``_find_gpu_idle_nodes`` records which nodes
        # were observed busy and reports each release to ``_note_gpu_release``,
        # so a stand-in without these is no longer a stand-in for it.
        # Armed, so these cases keep exercising the release-reporting path.
        # Production ships the brake OFF; that is pinned next door in
        # test_slurm_gpu_churn_backoff.py.
        self.enable_gpu_churn_brake = True
        # Off: these cases are the instantaneous rule. The opt-in site power
        # policy is covered in test_slurm_power_policy.py.
        self.gpu_min_power_watts = None
        self.gpu_observed_busy = set()
        self.submitted_shapes = {}
        self.shape_unused_releases = {}
        self.shape_backoff_until = {}
        self.shape_backoff_logged = {}
        # Serve-counter signal. These cases are about the GPU sample, so the
        # stand-in reports a VALID placement with no replicas anywhere: no
        # replica can have served a request, the Serve signal reads "no
        # traffic", and the GPU sample decides alone exactly as it did before
        # that signal existed. An empty map is deliberately not the same thing
        # as None, which would make every node unmeasurable and release
        # nothing. The counter signal has its own file:
        # test_slurm_serve_request_busy_signal.py.
        self.serve_requests_seen = {}
        self.serve_replicas = {}

    async def _sample_gpu_is_busy(self, job_id):
        self.probed.append(job_id)
        return self.samples[job_id]

    async def _serve_replicas_by_node(self):
        return self.serve_replicas

    async def _serve_request_running(self, node_id, replicas):
        return False

    async def _serve_traffic_rose(self, node_id, job_id, replica_ids):
        return await SlurmWorkers._serve_traffic_rose(
            self, node_id, job_id, replica_ids
        )

    _worker_shape = staticmethod(SlurmWorkers._worker_shape)

    def _note_gpu_release(self, node_id, job_id, current_time):
        # The real method, not a stub: these tests should keep exercising
        # production code, and the brake's own behaviour is covered next door
        # in test_slurm_gpu_churn_backoff.py.
        return SlurmWorkers._note_gpu_release(self, node_id, job_id, current_time)


async def _find(worker, nodes):
    return await SlurmWorkers._find_gpu_idle_nodes(worker, nodes)


async def test_reserved_but_unused_gpu_node_is_released_after_the_threshold():
    """The headline case: Ray has booked every CPU and the GPU, so
    ``_check_is_idle`` says busy forever, while the GPU is doing nothing."""
    worker = _Sampler({"1": False})
    nodes = {"n1": _node("1", used_cpu=16, used_gpu=1)}

    assert await SlurmWorkers._check_is_idle(worker, nodes["n1"]) is False

    worker.gpu_idle_since["n1"] = time.time() - 400
    assert await _find(worker, nodes) == {"n1"}


async def test_not_released_before_the_threshold():
    worker = _Sampler({"1": False})
    nodes = {"n1": _node("1")}

    # First observation only starts the clock.
    assert await _find(worker, nodes) == set()

    worker.last_gpu_sample_time = time.time()
    worker.gpu_idle_since["n1"] = time.time() - 120
    assert await _find(worker, nodes) == set()


async def test_a_busy_gpu_restarts_the_clock():
    worker = _Sampler({"1": True})
    worker.gpu_idle_since["n1"] = time.time() - 400
    nodes = {"n1": _node("1")}

    assert await _find(worker, nodes) == set()
    assert "n1" not in worker.gpu_idle_since


async def test_an_unmeasurable_node_is_never_released():
    worker = _Sampler({"1": None})
    worker.gpu_idle_since["n1"] = time.time() - 400
    nodes = {"n1": _node("1")}

    assert await _find(worker, nodes) == set()
    assert "n1" not in worker.gpu_idle_since


async def test_cpu_only_nodes_are_left_to_the_reservation_check():
    """Without a GPU there is no GPU to measure, and nothing for a site to reap
    a GPU allocation over."""
    worker = _Sampler({"1": False})
    nodes = {"n1": _node("1", total_gpu=0, used_gpu=0)}
    worker.gpu_idle_since["n1"] = time.time() - 400

    assert await _find(worker, nodes) == set()
    assert worker.probed == []


async def test_a_node_already_being_closed_is_not_probed_again():
    worker = _Sampler({"1": False})
    worker.worker_deletion_tasks["n1"] = object()
    worker.gpu_idle_since["n1"] = time.time() - 400
    nodes = {"n1": _node("1")}

    assert await _find(worker, nodes) == set()
    assert worker.probed == []


async def test_a_gap_in_sampling_restarts_the_clock():
    """Scale-down checks are skipped while work is pending, so an old idle
    timestamp can span a period the GPU was busy for. Carrying it over would
    cancel a node that resumed work seconds ago."""
    worker = _Sampler({"1": False}, check_interval=60)
    worker.gpu_idle_since["n1"] = time.time() - 400
    worker.last_gpu_sample_time = time.time() - 500
    nodes = {"n1": _node("1")}

    assert await _find(worker, nodes) == set()


async def test_bookkeeping_is_dropped_for_nodes_that_are_gone():
    worker = _Sampler({"1": False})
    worker.gpu_idle_since["vanished"] = time.time() - 400

    assert await _find(worker, {"n1": _node("1")}) == set()
    assert "vanished" not in worker.gpu_idle_since


# --------------------------------------------------------------------------- #
# _check_scale_down
# --------------------------------------------------------------------------- #


class _Scaler:
    def __init__(self, nodes, gpu_idle_nodes=(), reservation_idle_age=600):
        self.logger = logger
        self.min_workers = 0
        self.scale_down_check_interval = 60
        self.scale_down_threshold = 300
        self.last_scale_down_check = 0
        self.worker_deletion_tasks = {}
        self.gpu_idle_nodes = set(gpu_idle_nodes)
        self.gpu_min_power_watts = None  # opt-in policy off, as shipped
        self.closed = []
        self.gpu_probes = 0
        now = time.time()
        self.ray_cluster = SimpleNamespace(
            status={"nodes": nodes},
            cluster_status_history=OrderedDict(
                [
                    (now - reservation_idle_age, {"nodes": nodes}),
                    (now - 10, {"nodes": nodes}),
                ]
            ),
        )

    _check_is_idle = SlurmWorkers._check_is_idle
    _find_idle_nodes = SlurmWorkers._find_idle_nodes

    async def get_num_worker_jobs(self):
        return len(self.ray_cluster.status["nodes"])

    async def _find_gpu_idle_nodes(self, worker_nodes, **_):
        self.gpu_probes += 1
        return set(self.gpu_idle_nodes)

    async def _log_replicas_that_stop(self, node_ids, worker_nodes):
        pass

    async def _close_worker(self, node_id, job_id):
        self.closed.append((node_id, job_id))


async def _scale_down(worker, **kwargs):
    await SlurmWorkers._check_scale_down(worker, **kwargs)
    await asyncio.gather(*list(worker.worker_deletion_tasks.values()))


async def test_a_node_the_reservation_check_rejects_is_still_closed():
    worker = _Scaler({"n1": _node("1", used_cpu=16, used_gpu=1)}, gpu_idle_nodes=["n1"])
    await _scale_down(worker)
    assert worker.closed == [("n1", "1")]


async def test_reservation_idle_nodes_are_still_closed():
    worker = _Scaler({"n1": _node("1", used_cpu=0, used_gpu=0)})
    await _scale_down(worker)
    assert worker.closed == [("n1", "1")]


async def test_a_working_node_is_left_alone():
    worker = _Scaler({"n1": _node("1", used_cpu=16, used_gpu=1)})
    await _scale_down(worker)
    assert worker.closed == []


async def test_a_node_is_not_closed_twice():
    nodes = {"n1": _node("1", used_cpu=0, used_gpu=0)}
    worker = _Scaler(nodes, gpu_idle_nodes=["n1"])
    await _scale_down(worker)
    assert worker.closed == [("n1", "1")]


async def test_nothing_happens_before_the_check_interval_elapses():
    worker = _Scaler({"n1": _node("1", used_cpu=0, used_gpu=0)}, gpu_idle_nodes=["n1"])
    worker.last_scale_down_check = time.time()
    await _scale_down(worker)
    assert worker.closed == []


async def test_min_workers_blocks_scale_down():
    worker = _Scaler({"n1": _node("1", used_cpu=0, used_gpu=0)}, gpu_idle_nodes=["n1"])
    worker.min_workers = 1
    await _scale_down(worker)
    assert worker.closed == []


async def test_the_hardware_probe_is_skipped_when_asked_not_to_probe():
    """While the cluster has pending demand, a replica still building its runtime
    environment holds a reservation and draws no power, so the hardware probe
    cannot tell it from a parked one. Not probing is what protects that window."""
    worker = _Scaler({"n1": _node("1", used_cpu=16, used_gpu=1)}, gpu_idle_nodes=["n1"])
    await _scale_down(worker, probe_gpus=False)
    assert worker.closed == []
    assert worker.gpu_probes == 0


async def test_the_reservation_check_still_closes_when_the_probe_is_skipped():
    """The measured failure: pending demand nothing could satisfy suppressed the
    whole scale-down check, so a node Ray itself reported idle was held until the
    site reaped it. Suppressing the hardware probe must not suppress this."""
    worker = _Scaler({"n1": _node("1", used_cpu=0, used_gpu=0)})
    await _scale_down(worker, probe_gpus=False)
    assert worker.closed == [("n1", "1")]
    assert worker.gpu_probes == 0


# --------------------------------------------------------------------------- #
# check_scaling — which of the two checks runs
# --------------------------------------------------------------------------- #


class _Dispatcher:
    def __init__(self, pending_total, **more):
        self.calls = []
        view = {"total": pending_total, **more}
        self.ray_cluster = SimpleNamespace(
            status={"cluster": {"pending_resources": view}}
        )

    async def _check_scale_up(self):
        self.calls.append("up")

    async def _check_scale_down(self, probe_gpus=True):
        self.calls.append(("down", probe_gpus))


async def test_scale_down_is_checked_even_while_something_is_pending():
    """Pending demand that no permitted worker can satisfy — a request above
    `max_workers`, or above what one node holds — never clears, and
    `_check_scale_up` returns early at the cap, so gating scale-down on it held
    an idle allocation indefinitely."""
    worker = _Dispatcher(pending_total=1)
    await SlurmWorkers.check_scaling(worker)
    assert worker.calls == ["up", ("down", False)]


async def test_scale_up_is_not_checked_when_nothing_is_pending():
    worker = _Dispatcher(pending_total=0)
    await SlurmWorkers.check_scaling(worker)
    assert worker.calls == [("down", True)]


async def test_a_list_that_is_not_complete_does_not_hide_a_request_for_a_node():
    worker = _Dispatcher(0, incomplete=["tasks"], demands=[{"GPU": 1}])
    await SlurmWorkers.check_scaling(worker)
    assert worker.calls == ["up", ("down", False)]


async def test_no_job_ends_for_a_quiet_gpu_while_nobody_knows_what_is_pending():
    """Its replica may be about to start. A job that Ray reports as idle still ends."""
    worker = _Dispatcher(0, incomplete=["tasks"])
    await SlurmWorkers.check_scaling(worker)
    assert worker.calls == [("down", False)]


@pytest.mark.parametrize("demands", [[], None])
async def test_no_job_ends_for_a_quiet_gpu_without_the_list_of_actors(demands):
    """A replica that builds its environment holds its GPU, so Ray has no request to place
    for it (``demands`` is empty). Only the list of actors shows it."""
    more = {} if demands is None else {"demands": demands}
    worker = _Dispatcher(0, incomplete=["actors", "tasks"], **more)
    await SlurmWorkers.check_scaling(worker)
    assert worker.calls == [("down", False)]


async def test_missing_tasks_change_nothing_if_ray_has_no_request_to_place():
    """Or a cluster that has dropped tasks once would keep every quiet GPU."""
    worker = _Dispatcher(0, incomplete=["tasks"], demands=[])
    await SlurmWorkers.check_scaling(worker)
    assert worker.calls == [("down", True)]


# --------------------------------------------------------------------------- #
# _close_worker
# --------------------------------------------------------------------------- #


class _Closer:
    def __init__(self):
        self.logger = logger
        self.grace_period = 0.05
        self.worker_deletion_tasks = {"n1": object()}
        self.cancelled_jobs = []
        self.ray_cluster = SimpleNamespace(status={"nodes": {}})

    async def _cancel_jobs(self, job_ids):
        self.cancelled_jobs.append(job_ids)
        return job_ids


async def _close(monkeypatch, result):
    fake_ray = _FakeRay(result)
    monkeypatch.setattr(slurm_workers_module, "ray", fake_ray)
    worker = _Closer()
    await SlurmWorkers._close_worker(worker, "n1", "12345")
    return worker, fake_ray


async def test_the_shutdown_task_books_no_cpu(monkeypatch):
    """A node is now also closed while every CPU on it is reserved, so a
    shutdown task asking for a CPU would queue behind those reservations and
    never run."""
    _, fake_ray = await _close(monkeypatch, None)
    assert fake_ray.options["num_cpus"] == 0
    assert fake_ray.options["resources"] == {"slurm_job_id:12345": 0.1}


async def test_the_job_is_cancelled_after_a_graceful_stop(monkeypatch):
    worker, _ = await _close(monkeypatch, None)
    assert worker.cancelled_jobs == [["12345"]]
    assert "n1" not in worker.worker_deletion_tasks


async def test_the_job_is_cancelled_even_when_the_node_will_not_stop(monkeypatch):
    """A node too wedged to answer is exactly the one whose allocation would
    otherwise be held until the site reaps it."""
    worker, fake_ray = await _close(monkeypatch, _HANGS)
    assert worker.cancelled_jobs == [["12345"]]
    assert len(fake_ray.cancelled) == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
