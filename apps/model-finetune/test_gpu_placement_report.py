"""Regression tests for the GPU shortfall report — a GPU shortfall must be visible from the running app.

Both GPU runtimes declare ``gpu_memory_mb=-1`` (``runtime.py:65``,
``runtime_cellpose.py:79``), which ``bioengine/apps/builder.py:514-516`` resolves to
``num_gpus=1.0`` — a whole device each, deliberately skipping the ``VRAM_MB`` packing
path below it. Both pin ``min_replicas: 1``, so the application's GPU floor is the
number of enabled backends.

That reservation is the recorded decision and is NOT changed here: the app's own
``MODEL_TRAIN_VRAM_MB`` spans 6 000–40 000 MB across model types one runtime serves, so
no fixed positive ``gpu_memory_mb`` is right — 24 000 makes the app undeployable on
deNBI's T4s, and 6 000 lets two replicas pack onto one GPU and OOM mid-training. The
defect fixed here is that asking for more GPUs than exist is INVISIBLE: the unplaceable
replica reports ``UPSCALING``, which is not a failure state and never times out.

Measured 2026-11-13 and the reason these tests exist rather than a cluster assertion:
``git show`` of app 0.16.1 (commit 7d982097) declares the same ``-1`` with the same
``min_replicas: 1`` in both runtimes, so this is a design property since the Cellpose
backend arrived (0.12.0), not a regression.

Plain pytest, no Ray and no cluster: ``ray.cluster_resources`` is stubbed, which is the
only way to exercise a 1-GPU cluster, a 2-GPU cluster and a Ray-less replica in one run.
"""

from __future__ import annotations

import sys
import types

import entry

_SAME = object()
"""Sentinel for "free == total", kept distinct from ``None``, which means the
resource view omits the GPU key entirely — a different case with a different answer."""


def _with_cluster_gpus(monkeypatch, total, free=_SAME):
    """Make ``import ray`` inside the report see a cluster with ``total`` GPUs, of
    which ``free`` are unbooked.

    The two views are SEPARATE arguments on purpose: ``cluster_resources()`` is the
    total and ``available_resources()`` is what is free, and the report keys its
    verdict to the first while reporting the second. A harness that set only a total
    could not express the shape this check is about — deNBI, 4 GPUs, 0 free —
    which is the gap the re-review found. ``free`` defaults to ``total``,
    i.e. an idle cluster, so a case that is not about the distinction stays short.

    ``entry`` does not import ray at module scope — the report imports it lazily so a
    diagnostic can never be what stops the app loading — so the stub goes in
    ``sys.modules`` and monkeypatch removes it again.
    """
    if free is _SAME:
        free = total
    fake = types.ModuleType("ray")
    fake.cluster_resources = lambda: (
        {"CPU": 8.0} if total is None else {"CPU": 8.0, "GPU": total}
    )
    fake.available_resources = lambda: (
        {"CPU": 8.0} if free is None else {"CPU": 8.0, "GPU": free}
    )
    monkeypatch.setitem(sys.modules, "ray", fake)


def _entry_class():
    """``entry.EntryApp`` is a ``ray.serve.deployment.Deployment`` once
    ``@bioengine.app`` has run, so its methods are not reachable through it;
    ``func_or_class`` is the class the decorator wrapped."""
    return entry.EntryApp.func_or_class


class _RecordingLogger:
    """Stands in for ``entry.logger``, which is a lazy proxy with no ``warning``
    attribute until the framework resolves it — so it is replaced, not patched."""

    def __init__(self):
        self.warning_calls = []
        self.info_calls = []

    def warning(self, msg, *a):
        self.warning_calls.append(msg)

    def info(self, msg, *a):
        self.info_calls.append(msg)


def _ray_unimportable(monkeypatch):
    """A replica where ``import ray`` raises, to pin the never-raises promise."""
    broken = types.ModuleType("ray")

    class _Boom:
        def __getattr__(self, name):
            raise RuntimeError("ray is not initialised in this process")

    broken.cluster_resources = _Boom().__getattr__
    # BOTH views, so the promise holds whichever of the two the report reads first.
    broken.available_resources = _Boom().__getattr__
    monkeypatch.setitem(sys.modules, "ray", broken)


# ── the count itself ─────────────────────────────────────────────────────────


def test_each_enabled_gpu_backend_costs_one_whole_gpu(monkeypatch) -> None:
    """The arithmetic this file is about: N backends on → N whole GPUs needed."""
    _with_cluster_gpus(monkeypatch, 8.0)
    assert entry._gpu_placement_report({"microsam", "cellpose"})["gpus_required"] == 2
    assert entry._gpu_placement_report({"cellpose"})["gpus_required"] == 1
    assert entry._gpu_placement_report({"microsam"})["gpus_required"] == 1
    assert entry._gpu_placement_report(set())["gpus_required"] == 0


def test_the_gpu_backend_list_matches_what_entry_actually_composes() -> None:
    """CONTROL with teeth: the count is only right if GPU_BACKENDS is the set of
    backends ``_parse_backends`` accepts. If someone adds a third backend to the
    parser and not here, every report under-counts and silently reads sufficient."""
    assert set(entry.GPU_BACKENDS) == entry._parse_backends(None)


# ── the three answers ────────────────────────────────────────────────────────


def test_enough_gpus_reads_sufficient(monkeypatch) -> None:
    """DISCRIMINATOR: a report that always warned would be useless. KTH's real shape
    measured 2026-11-13 — 3 GPUs, 1 in use, on three one-GPU nodes — places both
    backends, because nothing colocates the replicas (no placement group anywhere in
    bioengine/apps/ or bioengine/_app/)."""
    _with_cluster_gpus(monkeypatch, 3.0)
    report = entry._gpu_placement_report({"microsam", "cellpose"})
    assert report["sufficient"] is True
    assert report["gpus_in_cluster"] == 3.0
    assert report["advice"] == ""


def test_too_few_gpus_reads_insufficient_and_names_the_remedy(monkeypatch) -> None:
    """The reported condition: one GPU, two backends. This is the case that used to
    produce nothing at all."""
    _with_cluster_gpus(monkeypatch, 1.0)
    report = entry._gpu_placement_report({"microsam", "cellpose"})
    assert report["sufficient"] is False
    assert report["gpus_in_cluster"] == 1.0
    assert report["gpus_required"] == 2
    # An operator reading this must be able to act without reading the source.
    assert "MODEL_FINETUNE_BACKENDS" in report["advice"]
    # The states measured live on 2026-11-13, not the ones one would guess: Serve
    # reports the unplaceable runtime as UPDATING (replica STARTING) and the app as
    # DEPLOYING. A detail naming a state the operator will not see is a wrong answer
    # dressed as a diagnosis.
    assert "UPDATING" in report["detail"]
    assert "DEPLOYING" in report["detail"]
    for name in ("cellpose", "microsam"):
        assert name in report["detail"]


def test_one_backend_on_one_gpu_is_sufficient(monkeypatch) -> None:
    """The supported single-GPU configuration, and the thing the live demo deploys."""
    _with_cluster_gpus(monkeypatch, 1.0)
    report = entry._gpu_placement_report({"cellpose"})
    assert report["sufficient"] is True
    assert report["gpus_required"] == 1


def test_no_gpu_reported_yet_is_unknown_not_a_shortfall(monkeypatch) -> None:
    """An elastic SLURM cluster has no GPU node until the autoscaler provides one.

    Reporting that as insufficient would make this diagnostic cry wolf on every
    Berzelius deploy — which is the same class of mistake as the silence it replaces,
    pointed the other way. ``sufficient`` is three-valued for exactly this.
    """
    _with_cluster_gpus(monkeypatch, 0.0)
    report = entry._gpu_placement_report({"microsam", "cellpose"})
    assert report["sufficient"] is None
    assert report["gpus_in_cluster"] == 0.0
    assert "SLURM" in report["detail"]


def test_a_cluster_advertising_no_gpu_key_is_unknown_too(monkeypatch) -> None:
    """``cluster_resources()`` omits the key entirely on a CPU-only cluster rather
    than reporting 0.0, and an absent key must not read as a finding."""
    _with_cluster_gpus(monkeypatch, None)
    report = entry._gpu_placement_report({"cellpose"})
    assert report["sufficient"] is None
    assert report["gpus_in_cluster"] == 0.0


def test_a_cluster_that_owns_enough_but_has_none_free_names_the_free_count(
    monkeypatch,
) -> None:
    """deNBI's measured shape, and the case the first version of this report got wrong.

    4 GPUs owned, 0 free (read from that worker's own ``get_status()`` → the
    ``ray_cluster.nodes`` block, 2026-11-13), both backends enabled. The report read
    only ``cluster_resources()``, so it printed a reassuring *"4 GPU(s) visible, 2
    required"* on exactly the cluster whose runtimes were pending — a true sentence
    that answers the wrong question.

    The two views are set DIFFERENTLY here, which is what makes this arm able to see
    the defect at all: with ``free`` defaulted to ``total`` every other case in this
    file passes either implementation.
    """
    _with_cluster_gpus(monkeypatch, 4.0, free=0.0)
    report = entry._gpu_placement_report({"microsam", "cellpose"})

    assert report["gpus_in_cluster"] == 4.0
    assert report["gpus_free"] == 0.0
    # The free figure must be IN the operator-facing sentence, not only in a key
    # nobody reads: the log line is `detail` and nothing else.
    assert "0 free" in report["detail"], (
        f"detail does not name the free count, so the log line still reads as "
        f"reassurance on a cluster whose runtimes pend: {report['detail']!r}"
    )
    assert "pend" in report["detail"]

    # DELIBERATELY unchanged, and this is the half that is easy to get wrong in the
    # other direction: a free shortfall is NOT a shortfall. The
    # cluster owns enough, this app's own replicas are part of what books the
    # devices, and an elastic cluster is momentarily 0-free between jobs. Escalating
    # it would make the diagnostic fire at itself.
    assert report["sufficient"] is True
    assert report["advice"] == ""


def test_a_real_shortfall_and_a_merely_busy_cluster_do_not_read_alike(
    monkeypatch,
) -> None:
    """DISCRIMINATOR for the test above. Reporting the free count is only worth
    anything if the two situations still come apart: owning too few is a configuration
    mistake with a remedy, owning enough but being busy is neither."""
    _with_cluster_gpus(monkeypatch, 1.0, free=0.0)
    short = entry._gpu_placement_report({"microsam", "cellpose"})
    _with_cluster_gpus(monkeypatch, 4.0, free=0.0)
    busy = entry._gpu_placement_report({"microsam", "cellpose"})

    assert short["sufficient"] is False and busy["sufficient"] is True
    assert "MODEL_FINETUNE_BACKENDS" in short["advice"]
    assert busy["advice"] == ""
    assert short["detail"] != busy["detail"]


def test_the_free_count_is_reported_on_a_cluster_with_room_to_spare(
    monkeypatch,
) -> None:
    """The other arm of the same key: ``gpus_free`` is populated whenever the view was
    readable, not only when it is short. A field present only on the bad path cannot be
    read by anything that polls."""
    _with_cluster_gpus(monkeypatch, 4.0, free=3.0)
    report = entry._gpu_placement_report({"cellpose"})
    assert report["sufficient"] is True
    assert report["gpus_free"] == 3.0
    assert "3 free" in report["detail"]


def test_a_fractional_shortfall_still_reads_insufficient(monkeypatch) -> None:
    """A GPU already fractionally booked by another app leaves <1.0 advertised; the
    runtime needs a whole device, so this is a shortfall and not a near miss."""
    _with_cluster_gpus(monkeypatch, 0.5)
    report = entry._gpu_placement_report({"cellpose"})
    assert report["sufficient"] is False


# ── it must never be what breaks the app ────────────────────────────────────


def test_an_unreadable_ray_view_degrades_instead_of_raising(monkeypatch) -> None:
    """A diagnostic that can take the entry down is worse than no diagnostic.

    The entry calls this from its ``@bioengine.async_init``, so a raise here would
    fail the replica — turning an over-subscribed cluster into a dead app.
    """
    _ray_unimportable(monkeypatch)
    report = entry._gpu_placement_report({"microsam", "cellpose"})
    assert report["sufficient"] is None
    assert report["gpus_in_cluster"] is None
    # Both keys present and null rather than absent — an absent key reads as a
    # finding to anything that does `.get()` and compares.
    assert report["gpus_free"] is None
    assert "could not read" in report["detail"]
    # The part that needs no cluster must still be answered.
    assert report["gpus_required"] == 2


def test_no_gpu_backend_enabled_needs_no_gpu(monkeypatch) -> None:
    """Degenerate but reachable: a worker with neither backend on. Must not warn."""
    _with_cluster_gpus(monkeypatch, 0.0)
    report = entry._gpu_placement_report(set())
    assert report["sufficient"] is True
    assert report["advice"] == ""


# ── the two places it is surfaced ───────────────────────────────────────────


def _async_init_source() -> str:
    """The body of the entry's ``@bioengine.async_init`` coroutine, read off disk.

    Text rather than ``inspect``, for the same reason
    ``test_the_declaration_this_row_is_about_is_unchanged`` reads off disk: this must
    hold in an environment where neither ML stack is installed, and
    ``bioengine.async_init`` wraps the function so what is reachable through the class
    is not guaranteed to be the source.
    """
    from pathlib import Path

    src = (Path(__file__).parent / "entry.py").read_text()
    marker = "@bioengine.async_init"
    assert src.count(marker) == 1, (
        f"CONTROL: expected exactly one {marker} in entry.py, found {src.count(marker)}"
        " — this slice no longer identifies the startup coroutine"
    )
    rest = src[src.index(marker) + len(marker) :]
    end = rest.index("\n    @")  # the next method decorator ends the block
    return rest[:end]


def test_the_placement_log_is_actually_called_at_startup() -> None:
    """The warning is worth writing only if something writes it.

    Replacing ``self._log_gpu_placement()`` in ``_connect`` with ``pass`` left the
    whole suite green at 139 passed, while a comment-only control arm was also green
    and six other mutation arms went red — so the harness discriminated and this was a
    real hole, not a quiet arm.
    ``test_the_entry_logs_a_warning_only_on_a_real_shortfall`` cannot see it: it binds
    the method with ``__get__(inst)`` and so exercises the helper, never the wiring.
    A grep for the call site existed, but outside the repo, where CI never runs it — and
    a report nothing calls is indistinguishable from no report at all, which is this
    the whole subject here.

    Asserted against the startup coroutine specifically, not the file: the call
    surviving somewhere else in ``entry.py`` is not the thing that makes it run.
    """
    body = _async_init_source()

    # CONTROL first: the slice is the startup coroutine and is bounded. Without these
    # a slice that silently became the empty string, or the whole file, would make the
    # assertion below either vacuously red or vacuously green.
    assert "connect_to_server" in body, "CONTROL: the slice is not _connect's body"
    assert (
        "def get_training_capabilities" not in body
    ), "CONTROL: the slice ran past the end of _connect and covers the whole class"

    assert "self._log_gpu_placement()" in body, (
        "nothing calls _log_gpu_placement from the entry's startup path, so the "
        "⚠ GPU placement line the README calls the ONLY readable surface in the hung "
        "state is never written"
    )
    assert "def _log_gpu_placement" in entry_source(), (
        "CONTROL: the method the call site names is gone, so the call above would "
        "raise rather than log"
    )


def entry_source() -> str:
    """``entry.py`` as text. Separate from the slice above so a control can check the
    whole file without re-deriving the slice."""
    from pathlib import Path

    return (Path(__file__).parent / "entry.py").read_text()


def test_the_entry_logs_a_warning_only_on_a_real_shortfall(monkeypatch) -> None:
    """The log line is the signal an operator gets without calling anything: the
    entry replica is HEALTHY on any node, so it lands in deployments.<entry>.logs,
    which get_app_status already returns.

    Both arms asserted — a logger that warned unconditionally would pass a
    one-sided check.
    """
    log = _RecordingLogger()
    monkeypatch.setattr(entry, "logger", log)
    inst = object.__new__(_entry_class())
    inst._enabled_backends = {"microsam", "cellpose"}
    say = _entry_class()._log_gpu_placement.__get__(inst)

    _with_cluster_gpus(monkeypatch, 1.0)
    say()
    assert len(log.warning_calls) == 1
    assert "MODEL_FINETUNE_BACKENDS" in log.warning_calls[0]
    assert log.info_calls == []

    _with_cluster_gpus(monkeypatch, 2.0)
    say()
    assert len(log.warning_calls) == 1, "warned on a cluster that has enough GPUs"
    assert len(log.info_calls) == 1


def test_get_training_capabilities_explains_the_unavailable_it_reports(
    monkeypatch,
) -> None:
    """The queryable half, reproducing the whole reported symptom in one call.

    This is the exact state of an over-subscribed cluster: the GPU runtimes never
    schedule, so ``_runtime_gpu_memory`` comes back empty and every model record reads
    ``runtime unavailable`` — with, before this change, nothing anywhere saying why.
    Asserting both halves together is the point: the diagnosis has to arrive in the
    same response as the symptom, because that response is what the annotate page and
    an operator already call.
    """
    import asyncio

    _with_cluster_gpus(monkeypatch, 1.0)
    cls = _entry_class()
    inst = object.__new__(cls)
    inst._enabled_backends = {"microsam", "cellpose"}
    inst.declared_gpu_memory_mb = None  # no deploy-time figure -> live probe path
    inst.declared_gpu_device = None

    async def _no_runtime(self, model_type=None):
        return {}  # what an unplaceable runtime looks like from the entry

    monkeypatch.setattr(cls, "_runtime_gpu_memory", _no_runtime)
    monkeypatch.setattr(cls, "_training_parameter_schema", lambda self: [])

    caps = asyncio.run(cls.get_training_capabilities.__get__(inst)())

    # The symptom.
    assert caps["models"], "no model records at all — the call did not do its work"
    assert all(m["reason"] == "runtime unavailable" for m in caps["models"])
    # The explanation, in the same payload.
    assert caps["placement"]["sufficient"] is False
    assert caps["placement"]["gpus_required"] == 2
    assert caps["placement"]["gpus_in_cluster"] == 1.0
    assert caps["placement"]["gpus_free"] == 1.0  # both views reach the RPC surface
    assert "MODEL_FINETUNE_BACKENDS" in caps["placement"]["advice"]
    # What the page has to know BEFORE an annotation: may areas stay unlabelled? The
    # answer is compared with what the training itself asks, so the two cannot differ.
    import training

    said = {m["backend"]: "ignore_mask" in m["features"] for m in caps["models"]}
    assert said == {
        name: training.backend_supports(name, training.FEATURE_IGNORE_MASK)
        for name in said
    }
    assert said["microsam"] is True and said["cellpose"] is False


def test_the_entry_starts_one_replica_so_it_can_speak_while_the_app_hangs() -> None:
    """The warning above is only worth writing if something writes it.

    Measured 2026-11-13 on a one-GPU external-cluster worker with both backends
    enabled: the unplaceable GPU runtime leaves the app in ``DEPLOYING``, and the
    ProxyDeployment registers the app's Hypha service only once every sibling is
    serviceable (``bioengine/apps/proxy_deployment.py``, ``_is_serviceable``) — so no
    caller can reach ``get_training_capabilities`` in that state. With
    ``initial_replicas: 0`` nothing wakes the entry either and the warning is never
    written; the line only appeared after a replica was forced up by hand over a Serve
    handle, which no operator can do. One CPU-only replica at deploy time is what puts
    it into ``deployments.<entry>.logs``, which ``get_app_status`` returns throughout
    ``DEPLOYING``.

    ``min_replicas`` must stay 0: the scale-to-zero requirement is that an idle entry holds nothing on
    an HPC login node. Both halves are asserted, because satisfying one by breaking the
    other is the easy mistake.
    """
    cfg = entry.EntryApp._deployment_config.autoscaling_config
    assert cfg.min_replicas == 0, "an idle entry must still scale to zero"
    assert (
        cfg.initial_replicas == 1
    ), "with 0 the placement warning is never written on the cluster it is for"
    # CONTROL that the two contracts above are read off the LIVE resolved config rather
    # than a default-shaped object. For that to mean anything it has to assert a field
    # whose decorator value DIFFERS from Ray Serve's own default — otherwise it passes
    # against exactly the object it claims to exclude.
    #
    # ⚠ The previous control asserted `max_replicas == 1` and `downscale_delay_s == 600.0`
    # under a comment stating that neither is a Ray Serve default. BOTH WERE. Measured in
    # the CI image on ray 2.55.1, AutoscalingConfig() defaults are:
    #
    #   min_replicas=1  initial_replicas=None  max_replicas=1
    #   downscale_delay_s=600.0  upscale_delay_s=30.0
    #   metrics_interval_s=10.0  look_back_period_s=30.0
    #
    # So the old control would have gone on passing if the decorator had stopped setting
    # either field, which is the one thing it existed to catch. `upscale_delay_s` is 0.0
    # here against a default of 30.0, so this assertion can actually fail. The two
    # contracts above are self-witnessing for the same reason — `min_replicas` is 0
    # against a default of 1, and `initial_replicas` is 1 against a default of None.
    #
    # `downscale_delay_s` is deliberately NOT asserted here any more. Its value is the
    # subject of a separate, held product decision, and pinning it in this file would
    # make an unrelated test the thing that fails when that decision lands.
    assert cfg.upscale_delay_s == 0.0, (
        "control: 0.0 differs from Ray's 30.0 default, so reaching this line proves the "
        "decorator's config was resolved rather than a default object read"
    )


def test_the_declaration_this_row_is_about_is_unchanged() -> None:
    """The recorded decision, pinned. Changing either runtime to a positive
    ``gpu_memory_mb`` opts it into VRAM packing (builder.py:518-536) with a figure
    fixed at author time while the real need is per-model and per-caller — so it
    must be re-argued explicitly, not slipped in.

    Read off disk rather than by importing, so this holds in an environment where
    neither ML stack is installed (which is every environment this suite runs in).
    """
    from pathlib import Path

    here = Path(__file__).parent
    for name in ("runtime.py", "runtime_cellpose.py"):
        src = (here / name).read_text()
        assert "gpu_memory_mb=-1" in src, f"{name}: the -1 declaration is gone"
        assert "min_replicas" in src, f"{name}: control — the autoscaling block moved"


# === A trainer that needs no GPU at all ===
#
# `reason_code` is published as "the code start_training would refuse with", so a
# page can grey a model out without attempting a call. For a trainer declaring
# `min_gpu_memory_mb: 0` that contract was broken in one direction only: the
# capabilities call refused with `no_gpu` while `start_training` trained the model
# to COMPLETED. Measured on a shared cluster, then confirmed from source: the
# `no_gpu` branch never looked at how much memory the model actually asks for.
#
# The reason it depended on a shape the author is free to choose is
# `RemoteTrainer.gpu_memory_info` (trainers.py): a `describe()` that OMITS `gpu`
# and declares 0 MB is synthesised into `{"available": True, "total_mb": 0}` and
# fits, while a `describe()` that honestly reports `gpu: {"available": False}` is
# passed through and hits the refusal. The honest shape was the broken one.


def _one_external_trainer(
    monkeypatch, *, min_gpu_memory_mb, describe, name="toy", model_type="toy-small"
):
    """A worker whose ONLY trainer is external, and whose `describe()` is *describe*.

    Deliberately routed through the real registry and the real
    ``RemoteTrainer.gpu_memory_info`` — only ``ping`` is stubbed. Patching
    ``_runtime_gpu_memory`` instead would hand the entry a dict of the test's own
    making and could not see the synthesis step above, which is half of why the
    two ``describe()`` shapes disagreed.

    Every built-in is left out of ``_enabled_backends``, so the GPU probe and the
    store probe are asked once, about this trainer, and no case here depends on a
    built-in's VRAM table.
    """
    import json

    import trainers

    monkeypatch.setenv(
        trainers.ENV_TRAINERS,
        json.dumps(
            [
                {
                    "name": name,
                    "service": "ws-test/toy-trainer",
                    "model_types": [model_type],
                    "min_gpu_memory_mb": min_gpu_memory_mb,
                }
            ]
        ),
    )
    # THE ALLOW-LIST HAS TO NAME IT, and leaving it unset is not neutral: unset
    # means "built-ins only", so an external trainer is refused
    # `trainer_not_allowlisted` and that refusal is applied AFTER the GPU arms and
    # overwrites them. Measured while writing these cases — with the allow-list
    # unset every record below came back `trainer_not_allowlisted` whatever its
    # `describe()` said, and the shapes-agree case PASSED because both sides were
    # equally wrong. `_external_record` asserts against that, since a harness
    # mistake that makes an equality hold is invisible in the result.
    monkeypatch.setenv(trainers.ENV_ALLOWLIST, name)

    async def _ping(self):
        return dict(describe)

    monkeypatch.setattr(trainers.RemoteTrainer, "ping", _ping)

    cls = _entry_class()
    inst = object.__new__(cls)
    inst._enabled_backends = set()
    inst.declared_gpu_memory_mb = None
    inst.declared_gpu_device = None

    async def _no_store(self, backend):
        return {}  # "could not ask" — keeps these cases about the GPU arm only

    monkeypatch.setattr(cls, "_backend_store_view", _no_store)
    monkeypatch.setattr(cls, "_training_parameter_schema", lambda self: [])
    monkeypatch.setattr(cls, "_training_refusal", lambda self: None)
    return cls, inst, name


def _external_record(monkeypatch, **kw):
    """The one model record the external trainer contributes."""
    import asyncio

    cls, inst, name = _one_external_trainer(monkeypatch, **kw)
    caps = asyncio.run(cls.get_training_capabilities.__get__(inst)())
    mine = [m for m in caps["models"] if m["backend"] == name]
    assert len(mine) == 1, f"expected one record for {name!r}, got {mine}"
    rec = mine[0]
    # Controls on the harness itself, not on the behaviour under test: each one
    # names a way every case here could read the same answer for a reason that
    # has nothing to do with the GPU arms.
    assert rec["allowlisted"] is True, f"the allow-list refused the trainer: {rec}"
    assert (
        rec["reason_code"] != trainers_mod().RefusalCode.TRAINER_NOT_ALLOWLISTED
    ), f"allow-list refusal reached the verdict: {rec}"
    assert (
        rec["reason_code"] != trainers_mod().RefusalCode.TRAINER_NOT_DEPLOYED
    ), f"the trainer was not registered at all: {rec}"
    assert rec["source"] == "detected", (
        "the GPU view did not come from the trainer's own describe(), so these "
        f"cases would not be about it: {rec}"
    )
    return rec


def trainers_mod():
    import trainers

    return trainers


_GPU_ABSENT = {"available": False, "total_mb": 0, "device_name": "cpu"}
"""The honest shape: the trainer says outright that it has no GPU."""


def test_a_cpu_only_trainer_reporting_no_gpu_is_trainable(monkeypatch) -> None:
    """The reported defect. A trainer asking for 0 MB does not need a GPU, so
    having none cannot be a reason to refuse it."""
    import trainers

    rec = _external_record(
        monkeypatch, min_gpu_memory_mb=0, describe={"gpu": dict(_GPU_ABSENT)}
    )
    assert rec["min_gpu_memory_mb"] == 0, "control: the 0 MB declaration was read"
    assert rec["trainable"] is True, f"refused a 0 MB trainer: {rec}"
    assert rec["reason_code"] is None
    assert rec["reason_code"] != trainers.RefusalCode.NO_GPU


def test_a_cpu_only_trainer_omitting_the_gpu_key_is_trainable_too(monkeypatch) -> None:
    """The shape that already worked, kept as the other half of the pair.

    On its own this case passes both before and after the change, so it proves
    nothing about the fix — it is here so the comparison below has a side that is
    known good, and so a future change that breaks the synthesis in
    ``gpu_memory_info`` is caught rather than silently making both shapes refuse.
    """
    rec = _external_record(monkeypatch, min_gpu_memory_mb=0, describe={})
    assert rec["trainable"] is True, f"refused a 0 MB trainer: {rec}"
    assert rec["reason_code"] is None


def test_the_two_describe_shapes_give_the_SAME_verdict(monkeypatch) -> None:
    """The actual contract, stated as the equality it is.

    Whether a CPU-only trainer omits ``gpu`` or reports ``available: false`` is
    an authoring choice the README leaves open, so the two cannot disagree about
    whether the model can be trained. Asserting the pair together is what makes
    this a statement about the contract rather than about one branch.
    """
    absent = _external_record(
        monkeypatch, min_gpu_memory_mb=0, describe={"gpu": dict(_GPU_ABSENT)}
    )
    omitted = _external_record(monkeypatch, min_gpu_memory_mb=0, describe={})
    assert (absent["trainable"], absent["reason_code"]) == (
        omitted["trainable"],
        omitted["reason_code"],
    ), (
        "the two documented describe() shapes for a CPU-only trainer disagree: "
        f"reporting no GPU gave {absent['trainable']}/{absent['reason_code']}, "
        f"omitting the key gave {omitted['trainable']}/{omitted['reason_code']}"
    )


def test_PARTNER_a_trainer_that_DOES_need_memory_still_reads_no_gpu(
    monkeypatch,
) -> None:
    """The half without which the three cases above pass for the wrong reason.

    Deleting the ``no_gpu`` branch outright, or making it unconditional on the
    requirement, would satisfy every assertion above. ``no_gpu`` still has to be
    the answer for a model that genuinely asks for video memory on a runtime that
    has none — and it must be that code, not the insufficient-memory one, because
    a page tells the user to find a GPU rather than a bigger GPU.
    """
    import trainers

    rec = _external_record(
        monkeypatch, min_gpu_memory_mb=8000, describe={"gpu": dict(_GPU_ABSENT)}
    )
    assert rec["trainable"] is False, f"a 8000 MB trainer on no GPU was offered: {rec}"
    assert rec["reason_code"] == trainers.RefusalCode.NO_GPU, (
        "a trainer that needs memory on a GPU-less runtime must still read no_gpu, "
        f"got {rec['reason_code']}"
    )


def test_PARTNER_a_real_gpu_too_small_still_reads_insufficient_memory(
    monkeypatch,
) -> None:
    """And the branch below the one being changed must keep its own answer.

    A present-but-too-small GPU is a different user action (a bigger card) from no
    GPU at all, so the two codes must not collapse into one. Without this, moving
    the requirement test into the ``no_gpu`` branch would go unnoticed.
    """
    import trainers

    rec = _external_record(
        monkeypatch,
        min_gpu_memory_mb=8000,
        describe={"gpu": {"available": True, "total_mb": 2000, "device_name": "small"}},
    )
    assert rec["trainable"] is False
    assert rec["reason_code"] == trainers.RefusalCode.INSUFFICIENT_GPU_MEMORY, (
        f"a present 2000 MB GPU must read insufficient_gpu_memory, got "
        f"{rec['reason_code']}"
    )
