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


# === binding point 1: the peak is the MODEL's, measured without a pid ======


class _FakeNvml:
    """Enough NVML to drive the delta deterministically.

    ``used_series`` is what the device reports on successive reads, so an arm
    says plainly what the card did while the model loaded. ``proc_series`` is
    the compute-process COUNT, which is all the delta uses processes for — it
    never attributes by pid, which is the whole point of the mechanism.
    """

    def __init__(
        self,
        used_series,
        total=16 * _GIB,
        name="NVIDIA A40-16C",
        proc_series=None,
        resolvable=True,
        counts_supported=True,
    ):
        self._used = list(used_series)
        self._i = 0
        self._total = total
        self._name = name
        self._procs = list(proc_series) if proc_series is not None else [0]
        self._resolvable = resolvable
        self._counts_supported = counts_supported

    def nvmlDeviceGetHandleByIndex(self, i):
        if not self._resolvable:
            raise RuntimeError("NVML_ERROR_NOT_FOUND")
        return 0

    def nvmlDeviceGetHandleByUUID(self, u):
        return self.nvmlDeviceGetHandleByIndex(0)

    def _at(self, series):
        return series[min(self._i, len(series) - 1)]

    def nvmlDeviceGetMemoryInfo(self, h):
        v = self._at(self._used)
        return SimpleNamespace(used=v, total=self._total)

    def nvmlDeviceGetName(self, h):
        return self._name

    def nvmlDeviceGetComputeRunningProcesses_v3(self, h):
        if not self._counts_supported:
            raise RuntimeError("NVML_ERROR_NOT_SUPPORTED")
        return [object()] * self._at(self._procs)

    def advance(self):
        self._i += 1


def _run_delta(nv, steps=3, env="0", monkeypatch=None):
    """Drive the REAL measurement one step at a time.

    ``_prime`` then ``_tick`` are the same calls ``_loop`` makes; splitting the
    thread out keeps the arm deterministic without stubbing the thing being
    measured. Nothing here stubs a pid lookup, because the delta has none.
    """
    if monkeypatch is not None:
        if env is None:
            monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        else:
            monkeypatch.setenv("CUDA_VISIBLE_DEVICES", env)
    s = runtime._PeakGpuMemorySampler()
    handle = s._prime(nv)
    if handle is not None:
        for _ in range(steps):
            nv.advance()
            s._tick(nv, handle)
    return s


def test_the_delta_is_the_models_own_rise_on_a_quiet_card(monkeypatch):
    """(iii) the delta method on a quiet card.

    The card holds 512 MB of someone else's baseline before we start; the
    model then takes it to 4608 MB. The model's footprint is the RISE, 4096 MB
    — not the 4608 MB the device reports, which is what a whole-device read
    would have published.
    """
    nv = _FakeNvml(
        used_series=[512 * 1024 * 1024, 4608 * 1024 * 1024], proc_series=[0, 1]
    )
    out = _run_delta(nv, monkeypatch=monkeypatch).result()
    assert out["mode"] == "cuda"
    assert out["peak_mb"] == pytest.approx(4096.0), "the rise, not the device total"
    assert out["method"] == "device-delta"
    assert out["device_name"] == "NVIDIA A40-16C"
    # the quiet card is exclusive, so the number is a measurement not a bound
    assert out["exclusive"] is True
    assert out["upper_bound"] is False


def test_a_shared_card_is_flagged_as_an_upper_bound(monkeypatch):
    """(iv) the upper-bound flag on a shared card.

    Another tenant is already on the card when we start. We cannot tell its
    allocations from ours, so the rise is an UPPER BOUND and must say so —
    conservative for "does it fit?", since it can hide a fitting model but can
    never recommend one that will not fit.
    """
    nv = _FakeNvml(used_series=[2 * _GIB, 6 * _GIB], proc_series=[1, 2])
    out = _run_delta(nv, monkeypatch=monkeypatch).result()
    assert out["peak_mb"] == pytest.approx(4096.0)
    assert out["exclusive"] is False
    assert out["upper_bound"] is True, "a co-tenant was present and must be declared"
    # CONTROL: the identical rise on a QUIET card is NOT flagged, so the flag
    # tracks occupancy rather than being always-on
    quiet = _FakeNvml(used_series=[2 * _GIB, 6 * _GIB], proc_series=[0, 1])
    assert _run_delta(quiet, monkeypatch=monkeypatch).result()["upper_bound"] is False


def test_no_gpu_assigned_is_the_only_way_to_say_cpu(monkeypatch):
    """(ii) no GPU -> cpu, and peak_mb null rather than 0.

    0 would read as "needs no GPU memory" and let a fit check recommend the
    model onto a card it never touched.
    """
    nv = _FakeNvml(used_series=[0])
    out = _run_delta(nv, env=None, monkeypatch=monkeypatch).result()
    assert out["mode"] == "cpu"
    assert out["peak_mb"] is None, "null, not 0"
    assert out["device_name"] is None
    assert out["upper_bound"] is False


def test_a_gpu_whose_device_cannot_be_read_writes_no_field(monkeypatch):
    """(i) the replica HAS a GPU but the measurement failed -> NO field.

    This is the arm the live KTH run turned red: under the old per-process
    mechanism an unreadable attribution produced `mode: "cpu"`, a confident
    false value in the manifest the website reads. Absent is the honest answer.
    """
    nv = _FakeNvml(used_series=[0], resolvable=False)
    s = _run_delta(nv, monkeypatch=monkeypatch)
    assert (
        s.result() is None
    ), "a GPU replica with an unreadable device must write NO field"

    # CONTROL 1: the same device, resolvable, DOES produce a number — so this
    # arm fails for the unreadability and not because the path is dead.
    ok = _FakeNvml(used_series=[0, 1024 * 1024 * 1024], proc_series=[0, 1])
    assert _run_delta(ok, monkeypatch=monkeypatch).result()["peak_mb"] == pytest.approx(
        1024.0
    )
    # CONTROL 2: unreadable AND no GPU assigned is a cpu run, not a no-field —
    # the two reasons must not collapse into one another.
    nv2 = _FakeNvml(used_series=[0], resolvable=False)
    assert _run_delta(nv2, env=None, monkeypatch=monkeypatch).result()["mode"] == "cpu"


def test_the_measurement_consults_no_pid_at_all(monkeypatch):
    """The namespace mismatch cannot be hidden by a stub that is not there.

    The live failure was NVML reporting host pids while the replica saw
    namespace pids. The delta never asks for a pid, so there is nothing to
    stub and nothing to mismatch. Asserted structurally so a future change
    that reintroduces pid attribution has to confront this arm.
    """
    import inspect

    src = inspect.getsource(runtime._PeakGpuMemorySampler)
    assert "_descendant_pids" not in src
    assert "getpid" not in src
    assert ".pid" not in src, "the sampler must not attribute by pid"
    # and the process count it DOES read is used only for exclusivity
    assert "usedGpuMemory" not in src


def test_a_driver_that_will_not_count_processes_still_measures(monkeypatch):
    """Process counts drive only the exclusivity flag, so losing them must not
    lose the number — it must make the number conservative."""
    nv = _FakeNvml(used_series=[0, 2 * _GIB], counts_supported=False)
    out = _run_delta(nv, monkeypatch=monkeypatch).result()
    assert out["peak_mb"] == pytest.approx(2048.0)
    assert out["exclusive"] is False, "unknown occupancy is not exclusivity"
    assert out["upper_bound"] is True


def test_a_device_that_frees_memory_never_reports_a_negative_peak(monkeypatch):
    nv = _FakeNvml(used_series=[8 * _GIB, 1 * _GIB])
    out = _run_delta(nv, monkeypatch=monkeypatch).result()
    assert out["peak_mb"] == pytest.approx(0.0)


def test_the_field_carries_what_makes_the_number_interpretable(monkeypatch):
    nv = _FakeNvml(used_series=[0, _GIB], proc_series=[0, 1])
    out = _run_delta(nv, monkeypatch=monkeypatch).result(framework="pytorch_state_dict")
    assert out["method"] == "device-delta"
    assert out["sample_interval_ms"] == runtime._GPU_SAMPLE_INTERVAL_MS
    assert out["framework"] == "pytorch_state_dict"
    assert out["measured_at"].endswith("Z")
    assert out["device_total_mb"] == pytest.approx(16 * 1024)


def test_the_sampler_thread_always_stops():
    """A daemon thread polling NVML must not outlive the test it measured."""
    s = runtime._PeakGpuMemorySampler(interval_ms=10)
    s.start()
    s.stop()
    assert s._thread is None
    s.stop()  # idempotent: a finally may call it after a normal stop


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
