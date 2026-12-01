"""Peak GPU memory in the test report, and the not-fit annotation on search.

Guards the four binding requirements on this change:

1. The peak is the model-under-test's OWN usage, never a whole-device sum that
   would bill a co-tenant's VRAM to the model.
2. The fit test compares against the largest SINGLE GPU, never the cluster
   total.
3. The fit test reads the populated ``*_gpu_memory`` BYTE fields, not
   ``total_vram_mb`` / ``used_vram_mb``.
4. A model with no measured peak stays visible, marked unknown. A missing
   number never hides a model and is never rendered as zero.

**Two of these arms are built on live payloads, not invented ones.** Measured
2026-12-01 against both production workers via ``get_status()``:

    KTH    3 GPU nodes, total_gpu_memory 17179869184 each (16 GiB)
           node 573e0215: used_gpu_memory 3674734592
           node 4bf51d63: used_gpu_memory "NA"      <-- a STRING, not a number
           node 89d655ac: used_gpu_memory "NA"
           plus a head node: total_gpu 0, gpu_device_name "NA"
    de.NBI 4x Tesla T4, total_gpu_memory 16106127360, used 109969408
    BOTH   total_vram_mb == 0 and used_vram_mb == 0 on EVERY node

Those two readings are what the arms below encode, because both would have
broken the obvious implementation: ``total - used`` raises ``TypeError`` on
``"NA"``, and a filter reading the MB fields computes "0 free" and marks every
model as not fitting. Neither is hypothetical and neither was in the approved
design note.
"""

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import entry  # noqa: E402
import runtime  # noqa: E402

_ENTRY_CLS = entry.EntryDeployment.func_or_class

# --- the live payloads, copied from the measurement in the docstring --------

_KTH_NODES = {
    "b4c1efc1": {  # head node: no GPUs at all
        "total_gpu": 0,
        "used_gpu": 0,
        "total_vram_mb": 0,
        "used_vram_mb": 0,
        "total_gpu_memory": 0,
        "used_gpu_memory": 0,
        "gpu_device_name": "NA",
    },
    "573e0215": {
        "total_gpu": 1.0,
        "used_gpu": 1.0,
        "total_vram_mb": 0,
        "used_vram_mb": 0,
        "total_gpu_memory": 17179869184,
        "used_gpu_memory": 3674734592,
        "gpu_device_name": "NVIDIA A40-16C",
    },
    "4bf51d63": {
        "total_gpu": 1.0,
        "used_gpu": 0,
        "total_vram_mb": 0,
        "used_vram_mb": 0,
        "total_gpu_memory": 17179869184,
        "used_gpu_memory": "NA",
        "gpu_device_name": "NVIDIA A40-16C",
    },
}

_GIB = 1024 * 1024 * 1024


def _entry_with_status(nodes, service_id="ws/worker-x:bioengine-worker"):
    """An EntryDeployment stand-in whose worker answers with ``nodes``."""

    async def _get_status():
        return {"ray_cluster": {"nodes": nodes}}

    async def _get_service(_sid):
        return SimpleNamespace(get_status=_get_status)

    e = _Entry()
    e.hypha_client = SimpleNamespace(get_service=_get_service)
    e._service_id = service_id
    return e


class _Entry:
    """Carries only what the methods under test read."""

    _GPU_HEADROOM_TTL_SEC = _ENTRY_CLS._GPU_HEADROOM_TTL_SEC
    _INFERENCE_PASS_SCORE = _ENTRY_CLS._INFERENCE_PASS_SCORE
    _TEST_REPORTS_COLLECTION = _ENTRY_CLS._TEST_REPORTS_COLLECTION
    # staticmethod() on purpose: assigning the plain function a class body gets
    # back from a staticmethod descriptor would rebind it as an INSTANCE method,
    # so ``self`` would arrive as the first argument and every byte count would
    # be read off the wrong object.
    _as_bytes = staticmethod(_ENTRY_CLS._as_bytes)
    _fits_here = staticmethod(_ENTRY_CLS._fits_here)
    # already bound to the real class; wrap so it is not rebound again
    _fit_reason = staticmethod(_ENTRY_CLS._fit_reason)


def _bind(name, instance):
    return getattr(_ENTRY_CLS, name).__get__(instance)


# === binding point 3: the byte fields, and the "NA" sentinel ================


def test_a_string_sentinel_is_not_a_byte_count():
    """``used_gpu_memory`` is the STRING "NA" on two of KTH's three GPU nodes.

    Measured live. ``total - used`` on that raises ``TypeError`` inside a
    search path, so every read goes through the coercion.
    """
    assert _ENTRY_CLS._as_bytes("NA") is None
    assert _ENTRY_CLS._as_bytes(None) is None
    # control: a real byte count must still come back, or the coercion would
    # make every node unknown and the whole filter vacuous
    assert _ENTRY_CLS._as_bytes(17179869184) == 17179869184
    # a bool is an int subclass; True must not become 1 byte
    assert _ENTRY_CLS._as_bytes(True) is None


@pytest.mark.asyncio
async def test_the_headroom_read_uses_the_byte_fields_not_the_zero_mb_fields(
    monkeypatch,
):
    """THE binding-point-3 arm, on the live KTH payload.

    Every node reports ``total_vram_mb == 0`` and ``used_vram_mb == 0``. An
    implementation reading those computes 0 free and marks every model as not
    fitting. Reading the byte fields gives real headroom.
    """
    monkeypatch.setenv("BIOENGINE_WORKER_SERVICE_ID", "ws/w:bioengine-worker")
    e = _entry_with_status(_KTH_NODES)
    head = await _bind("_worker_gpu_headroom", e)()
    # 16 GiB - 3674734592 on the one node whose occupancy is known
    assert head["free_bytes"] == 17179869184 - 3674734592
    assert head["free_bytes"] > 0, "the MB fields would have produced 0 here"
    # and the two "NA" nodes are recorded as unknown rather than silently 0
    assert head["unknown_nodes"] is True


@pytest.mark.asyncio
async def test_the_head_node_is_not_a_gpu_node_with_nothing_free(monkeypatch):
    """``total_gpu: 0`` is a head node, not a full card."""
    monkeypatch.setenv("BIOENGINE_WORKER_SERVICE_ID", "ws/w:bioengine-worker")
    only_head = {"b4c1efc1": _KTH_NODES["b4c1efc1"]}
    e = _entry_with_status(only_head)
    head = await _bind("_worker_gpu_headroom", e)()
    assert head["free_bytes"] is None
    assert head["unknown_nodes"] is False


# === binding point 2: the largest SINGLE GPU, never the cluster total =======


@pytest.mark.asyncio
async def test_the_fit_test_uses_one_device_not_the_cluster_total(monkeypatch):
    """Three 16 GiB cards do not hold a 20 GiB model.

    This is the arm that fails on a cluster-total implementation: summing the
    three gives 48 GiB and calls a 20 GiB model a fit when no single card can
    load it.
    """
    monkeypatch.setenv("BIOENGINE_WORKER_SERVICE_ID", "ws/w:bioengine-worker")
    three_free_cards = {
        f"n{i}": {
            "total_gpu": 1.0,
            "total_gpu_memory": 16 * _GIB,
            "used_gpu_memory": 0,
            "total_vram_mb": 0,
            "used_vram_mb": 0,
        }
        for i in range(3)
    }
    e = _entry_with_status(three_free_cards)
    head = await _bind("_worker_gpu_headroom", e)()
    assert head["free_bytes"] == 16 * _GIB, "must be one card, not three"
    assert head["unknown_nodes"] is False

    twenty_gib = {"mode": "cuda", "peak_mb": 20 * 1024}
    assert _ENTRY_CLS._fits_here(twenty_gib, head) is False
    # control: a model that genuinely fits one card must come back True, or
    # "False" above would be true for every input and prove nothing
    ten_gib = {"mode": "cuda", "peak_mb": 10 * 1024}
    assert _ENTRY_CLS._fits_here(ten_gib, head) is True


@pytest.mark.asyncio
async def test_three_cards_on_ONE_node_are_not_one_big_card(monkeypatch):
    """The arm above passed while the rule was broken WITHIN a node.

    ``total_gpu_memory`` is a per-NODE sum over that node's cards, so three
    16 GiB cards on one node report 48 GiB. Reading that as a device size does
    exactly what the cluster-total rule forbids, one level down. Every other
    fixture here has ``total_gpu: 1.0``, which is why nothing caught it.

    Dividing by the count is not the fix: a live single-machine node reports
    cards of 2048 and 24576 MiB, so the average is a size no card has, and
    ``used`` is summed too — one card's free memory is not derivable. Unknown
    is the honest answer.
    """
    monkeypatch.setenv("BIOENGINE_WORKER_SERVICE_ID", "ws/w:bioengine-worker")
    one_node_three_cards = {
        "n0": {
            "total_gpu": 3.0,
            "total_gpu_memory": 48 * _GIB,
            "used_gpu_memory": 0,
            "total_vram_mb": 0,
            "used_vram_mb": 0,
        }
    }
    e = _entry_with_status(one_node_three_cards)
    head = await _bind("_worker_gpu_headroom", e)()
    assert head["free_bytes"] != 48 * _GIB, "48 GiB is three cards, not one"
    assert head["free_bytes"] is None
    assert head["unknown_nodes"] is True
    # and a 20 GiB model must NOT be told it fits
    assert _ENTRY_CLS._fits_here({"mode": "cuda", "peak_mb": 20 * 1024}, head) is None

    # control: the SAME memory on a SINGLE-card node is usable, so this arm
    # fails for the multi-card shape and not because the reader gave up
    one_card = {
        "n0": {
            "total_gpu": 1.0,
            "total_gpu_memory": 48 * _GIB,
            "used_gpu_memory": 0,
            "total_vram_mb": 0,
            "used_vram_mb": 0,
        }
    }
    head2 = await _bind("_worker_gpu_headroom", _entry_with_status(one_card))()
    assert head2["free_bytes"] == 48 * _GIB
    assert head2["unknown_nodes"] is False


@pytest.mark.asyncio
async def test_a_node_with_no_gpu_count_is_unknown_not_assumed_single(monkeypatch):
    """Absent ``total_gpu`` means the device count is unknown, so the node is
    not read as one card."""
    monkeypatch.setenv("BIOENGINE_WORKER_SERVICE_ID", "ws/w:bioengine-worker")
    no_count = {
        "n0": {"total_gpu_memory": 16 * _GIB, "used_gpu_memory": 0},
    }
    head = await _bind("_worker_gpu_headroom", _entry_with_status(no_count))()
    assert head["free_bytes"] is None
    assert head["unknown_nodes"] is True


def test_a_flagged_model_says_why():
    """The request asked the runner to say why, and a bare bool does not."""
    head = {"free_bytes": 4 * _GIB, "unknown_nodes": False}
    too_big = _ENTRY_CLS._fit_reason({"mode": "cuda", "peak_mb": 12 * 1024}, head)
    assert "12288 MB" in too_big and "4096 MB" in too_big
    assert "only" in too_big
    # every other verdict carries a reason too, and none is empty
    for gm in (
        None,
        {},
        {"mode": "cpu", "peak_mb": None},
        {"mode": "cuda", "peak_mb": 10},
    ):
        assert _ENTRY_CLS._fit_reason(gm, head).strip()


# === binding point 4: unknown stays unknown, and is never False or 0 ========


@pytest.mark.parametrize(
    "gpu_memory, why",
    [
        (None, "never measured — the normal state until a model is re-tested"),
        ({}, "an empty dict carries no peak"),
        ({"mode": "cpu", "peak_mb": None}, "a CPU-only run says nothing about VRAM"),
        (
            {"mode": "cuda", "peak_mb": None},
            "cuda mode with no number is still unknown",
        ),
    ],
)
def test_an_unmeasured_model_is_unknown_not_unfitting(gpu_memory, why):
    """``None``, never ``False``. False would read as "will not run here"."""
    plenty = {"free_bytes": 16 * _GIB, "unknown_nodes": False}
    assert _ENTRY_CLS._fits_here(gpu_memory, plenty) is None, why


def test_an_unreadable_worker_cannot_declare_a_model_unfitting():
    """If headroom is unknown, the verdict is unknown — not False."""
    unknown = {"free_bytes": None, "unknown_nodes": True}
    huge = {"mode": "cuda", "peak_mb": 99 * 1024}
    assert _ENTRY_CLS._fits_here(huge, unknown) is None


def test_a_node_of_unknown_occupancy_turns_a_no_into_a_maybe():
    """The KTH shape: one known-busy card, two whose occupancy reads "NA".

    The known card cannot hold the model, but an "NA" card might — so the
    honest answer is unknown. Excluding those nodes can only SHRINK the
    estimate, which would manufacture a false "does not fit".
    """
    head = {"free_bytes": 4 * _GIB, "unknown_nodes": True}
    model = {"mode": "cuda", "peak_mb": 12 * 1024}
    assert _ENTRY_CLS._fits_here(model, head) is None
    # control: with NO unknown nodes the same numbers must give a hard False,
    # otherwise this arm would pass on an implementation that never says False
    certain = {"free_bytes": 4 * _GIB, "unknown_nodes": False}
    assert _ENTRY_CLS._fits_here(model, certain) is False


# === binding point 1: the peak is OURS, not the device's ====================


class _FakeProc:
    def __init__(self, pid, used):
        self.pid = pid
        self.usedGpuMemory = used


class _FakeNvml:
    """Enough NVML to drive ``_sample`` deterministically.

    ``supported=False`` models a driver that refuses per-process accounting —
    a real possibility on the vGPU profiles KTH runs — which must NOT be
    reported as a CPU run.
    """

    def __init__(self, devices, supported=True):
        self._devices = devices  # [(name, total_bytes, [procs])]
        self._supported = supported

    def nvmlDeviceGetCount(self):
        return len(self._devices)

    def nvmlDeviceGetHandleByIndex(self, i):
        return i

    def nvmlDeviceGetComputeRunningProcesses_v3(self, h):
        if not self._supported:
            raise RuntimeError("NVML_ERROR_NOT_SUPPORTED")
        return self._devices[h][2]

    def nvmlDeviceGetMemoryInfo(self, h):
        return SimpleNamespace(total=self._devices[h][1])

    def nvmlDeviceGetName(self, h):
        return self._devices[h][0]


def _sampler_over(devices, our_pids, supported=True):
    s = runtime._PeakGpuMemorySampler()
    s._descendant_pids = lambda: set(our_pids)
    nv = _FakeNvml(devices, supported=supported)
    handles = [nv.nvmlDeviceGetHandleByIndex(i) for i in range(nv.nvmlDeviceGetCount())]
    s._sample(nv, handles)
    return s


def test_a_co_tenants_vram_is_not_billed_to_the_model_under_test():
    """THE binding-point-1 arm.

    One card, two processes: ours using 2 GiB and a co-tenant using 9 GiB.
    A whole-device read — which is exactly what ``_get_memory_usage`` does —
    reports 11 GiB. The model used 2.
    """
    devices = [
        (
            "NVIDIA A40-16C",
            16 * _GIB,
            [_FakeProc(4242, 2 * _GIB), _FakeProc(777, 9 * _GIB)],
        )
    ]
    s = _sampler_over(devices, our_pids=[4242])
    out = s.result()
    assert out["mode"] == "cuda"
    assert out["peak_mb"] == pytest.approx(2048.0)
    assert out["exclusive"] is False, "a co-tenant was present and must be reported"
    # control: the whole-device number this must NOT be
    assert out["peak_mb"] != pytest.approx(11 * 1024)


def test_the_peak_is_one_devices_total_not_a_sum_across_devices():
    """A model runs on one device, so two cards must not be added together."""
    devices = [
        ("A40", 16 * _GIB, [_FakeProc(1, 3 * _GIB)]),
        ("A40", 16 * _GIB, [_FakeProc(1, 5 * _GIB)]),
    ]
    s = _sampler_over(devices, our_pids=[1])
    assert s.result()["peak_mb"] == pytest.approx(5 * 1024), "the max, not 8 GiB"


def test_an_exclusive_device_is_reported_as_exclusive():
    devices = [("Tesla T4", 15 * _GIB, [_FakeProc(99, 4 * _GIB)])]
    out = _sampler_over(devices, our_pids=[99]).result()
    assert out["exclusive"] is True
    assert out["device_name"] == "Tesla T4"
    assert out["device_total_mb"] == pytest.approx(15 * 1024)


def test_a_driver_that_refuses_per_process_accounting_is_not_a_cpu_run():
    """Unsupported must produce NO field, so it reads as unknown.

    Reporting ``mode="cpu"`` here would claim a measurement that never
    happened and let the fit check recommend the model onto a card whose
    usage was never observed.
    """
    devices = [("A40-16C", 16 * _GIB, [_FakeProc(5, 2 * _GIB)])]
    s = _sampler_over(devices, our_pids=[5], supported=False)
    assert s.result() is None
    # control: the SAME devices and pids with accounting available DO produce a
    # measurement, so this arm fails for the unsupported-ness and nothing else
    assert _sampler_over(devices, our_pids=[5], supported=True).result() is not None


def test_a_cpu_only_run_records_null_never_zero(monkeypatch):
    """A GENUINE CPU run: no GPU assigned to this replica at all.

    This arm previously built "cpu" from a replica that HAD a GPU whose pids
    simply did not match, and asserted that was correct — enshrining the bug
    below. "cpu" is now claimed only from the absence of a GPU.
    """
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    devices = [("A40", 16 * _GIB, [_FakeProc(777, 9 * _GIB)])]  # only a co-tenant
    out = _sampler_over(devices, our_pids=[4242]).result()
    assert out["mode"] == "cpu"
    assert out["peak_mb"] is None, "null, not 0"
    assert out["device_name"] is None


def test_a_gpu_replica_whose_pids_do_not_match_is_not_a_cpu_run(monkeypatch):
    """THE arm that was missing, and the one the live KTH test failed.

    NVML reports HOST pids; a container has its own pid namespace, so our
    descendants never appear in the device's process list however much VRAM
    the model uses. Measured twice — a container probe on europa and a live
    test on KTH that returned "cpu" from a replica holding an A40.

    Writing "cpu" there is a confident FALSE value in the manifest the website
    reads. Unknown (no field) is the only honest answer.
    """
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    devices = [("NVIDIA A40-16C", 16 * _GIB, [_FakeProc(2903737, 9 * _GIB)])]
    out = _sampler_over(devices, our_pids=[1]).result()  # our pid 1, NVML's 2903737
    assert (
        out is None
    ), f"a GPU replica with unmatched pids must write NO field, got {out}"

    # CONTROL 1: with NO GPU assigned, the same unmatched state IS a cpu run,
    # so this arm fails for the GPU-assigned-ness and not for the mismatch.
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert _sampler_over(devices, our_pids=[1]).result()["mode"] == "cpu"

    # CONTROL 2: with a GPU assigned AND a matching pid, a real number is
    # still produced — the guard must not suppress a good measurement.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    ok = _sampler_over(devices, our_pids=[2903737]).result()
    assert ok["mode"] == "cuda" and ok["peak_mb"] == pytest.approx(9 * 1024)


def test_the_field_carries_what_makes_the_number_interpretable():
    devices = [("A40", 16 * _GIB, [_FakeProc(1, _GIB)])]
    out = _sampler_over(devices, our_pids=[1]).result(framework="pytorch_state_dict")
    assert out["method"] == "nvml-per-process-peak"
    assert out["sample_interval_ms"] == runtime._GPU_SAMPLE_INTERVAL_MS
    assert out["framework"] == "pytorch_state_dict"
    assert out["measured_at"].endswith("Z")


def test_the_sampler_thread_always_stops():
    """A daemon thread polling NVML must not outlive the test it measured."""
    s = runtime._PeakGpuMemorySampler(interval_ms=10)
    sys.modules["pynvml"] = _FakeNvml([("A40", _GIB, [])])
    try:
        s.start()
        s.stop()
        assert s._thread is None
        s.stop()  # idempotent: a finally may call it after a normal stop
    finally:
        sys.modules.pop("pynvml", None)


def test_the_weight_formats_come_from_the_rdf(tmp_path):
    rdf = tmp_path / "rdf.yaml"
    rdf.write_text("weights:\n  onnx: {}\n  pytorch_state_dict: {}\n")
    assert runtime._declared_weight_formats(str(rdf)) == "onnx,pytorch_state_dict"
    # never invents a value
    assert runtime._declared_weight_formats(str(tmp_path / "absent.yaml")) is None


# === binding point 4, the other half: search annotates, never hides =========


class _FakeArtifactManager:
    def __init__(self, reports):
        self._reports = reports

    async def list(self, parent_id=None, filters=None, keywords=None, limit=None, **kw):
        if parent_id == _ENTRY_CLS._TEST_REPORTS_COLLECTION:
            return self._reports
        return [
            {"alias": a, "manifest": {"description": a}}
            for a in ("fits-model", "toobig-model", "unmeasured-model")
        ]


@pytest.mark.asyncio
async def test_search_flags_a_model_that_does_not_fit_but_still_returns_it():
    """A removed row carries no reason. Everything comes back, annotated."""
    reports = [
        {
            "alias": "test-report-fits-model",
            "manifest": {"score": 7.0, "gpu_memory": {"mode": "cuda", "peak_mb": 2048}},
        },
        {
            "alias": "test-report-toobig-model",
            "manifest": {
                "score": 7.0,
                "gpu_memory": {"mode": "cuda", "peak_mb": 40 * 1024},
            },
        },
        {"alias": "test-report-unmeasured-model", "manifest": {"score": 7.0}},
    ]
    e = _Entry()
    e.artifact_manager = _FakeArtifactManager(reports)

    async def _headroom():
        return {"free_bytes": 16 * _GIB, "unknown_nodes": False}

    e._worker_gpu_headroom = _headroom
    e._runnable_from_manifests = _bind("_runnable_from_manifests", e)
    e._report_manifests_by_alias = _bind("_report_manifests_by_alias", e)

    out = await _bind("search_models", e)(keywords=None, limit=10)
    by_id = {m["model_id"]: m for m in out}

    assert set(by_id) == {
        "fits-model",
        "toobig-model",
        "unmeasured-model",
    }, "nothing may be hidden on GPU-memory grounds"
    assert by_id["fits-model"]["fits_here"] is True
    assert by_id["toobig-model"]["fits_here"] is False
    assert by_id["unmeasured-model"]["fits_here"] is None
    assert by_id["unmeasured-model"]["gpu_memory"] is None
    assert by_id["fits-model"]["gpu_memory"]["peak_mb"] == 2048


@pytest.mark.asyncio
async def test_search_still_works_where_no_worker_can_be_asked(monkeypatch):
    """The PUBLIC instance sizes nobody's hardware: every verdict is unknown,
    and no model is lost."""
    monkeypatch.delenv("BIOENGINE_WORKER_SERVICE_ID", raising=False)
    e = _Entry()
    e.hypha_client = SimpleNamespace()
    head = await _bind("_worker_gpu_headroom", e)()
    assert head == {"free_bytes": None, "unknown_nodes": False}
    assert _ENTRY_CLS._fits_here({"mode": "cuda", "peak_mb": 100}, head) is None
