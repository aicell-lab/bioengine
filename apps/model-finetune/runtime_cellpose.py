"""Cellpose GPU runtime — resident cpsam/cpdino model + shared GPU lock + training.

The second, isolated GPU deployment of the model-finetune app. numpy is
irreconcilable between the two backends — micro-sam's python-elf needs numpy>=2
while cellpose pins numpy==1.26.4 — so the Cellpose backend lives in its own Ray
deployment with its own pip env (``requirements-runtime-cellpose.txt``) rather
than sharing the micro-sam ``RuntimeApp``. It serves both Cellpose-SAM (cpsam)
and Cellpose-DINO (cpdino / cpdino-vitb); the CPU ``EntryApp`` composes both
deployments by type hint and routes by ``model_type`` (cellpose types → here,
``vit_*`` → RuntimeApp).

Mirrors ``RuntimeApp``'s contract: a single ``asyncio.Lock`` serialises all GPU
work (serving + training), and a separate semaphore keeps the federated merge
single-flight because it is bounded by host RAM rather than by the GPU;
fine-tuning and export run in **subprocesses** so the OS reclaims their VRAM on
exit; export is CPU-only. Heavy deps (``torch``,
``cellpose``) are imported inside method bodies so the ``@bioengine.app``
decorator module stays introspectable with only ``bioengine[worker]`` + stdlib.
"""

import asyncio
import gc
import hashlib
import importlib
import os
import subprocess
import sys
import time
import uuid
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Optional

import bioengine
import availability
import busy
import carry_on
import cellpose_weights
import pool_links
import trainers
import numpy as np

logger = bioengine.logger

# The third-party top-level modules this runtime's own method bodies import.
# Imported once at replica startup by the smoke test below so a replica whose
# runtime_env install did not take fails instead of being advertised as ready.
# Keep this list equal to what the bodies actually import: it is a
# readiness gate, not a restatement of requirements-runtime-cellpose.txt, and a
# module nothing imports would fail a replica that can serve every call.
# ``numpy`` is absent on purpose — it is imported at module scope above, so a
# replica missing it never constructs.
_RUNTIME_IMPORTS = ("torch", "cellpose")

# Match CellposeSAMWrapper's eval kwargs so served masks reproduce the exported
# package's self-test output; diameter is cpsam's mean-diameter prior.
_SERVE_DIAMETER = 30.0

# A merge weighs up to a full candidate batch of 1.1 GiB members and is
# all-or-nothing, so one truncated read loses every completed gate pass.
_MEMBER_DOWNLOAD_ATTEMPTS = 4
_MEMBER_DOWNLOAD_BACKOFF_S = 2.0

# The weights PUT is the download's counterpart: ~1.2 GiB, once per merge, and
# equally all-or-nothing — a 504 on it discarded a completed 8-member merge
# (31 min wall) because one attempt was all it got. 403/404 stay unretried for
# the same reason _download_member does not retry them, and because a retry
# re-sends 1.2 GiB; this deliberately differs from EntryApp._http_retry, which
# does retry them because its URLs can outlive a broker commit + re-stage cycle.
_WEIGHTS_PUT_ATTEMPTS = 4
_WEIGHTS_PUT_BACKOFF_S = 2.0

# Disk budget for cached soup members; see _evict_members. Override with
# BIOENGINE_SOUP_CACHE_MAX_BYTES.
_SOUP_CACHE_MAX_BYTES = 24 * 1024**3

# What this deployment promises Ray. Named rather than inlined in the decorator so
# soup_memory_budget() reports the figure actually in force: aggregate() rejects a
# merge that would exceed it, and a second copy of the number would let the check
# pass while the scheduler used a different one.
_RUNTIME_MEMORY_MB = 12 * 1024


def _read_pip(name: str) -> List[str]:
    text = (Path(__file__).parent / name).read_text()
    return [
        line.strip()
        for line in text.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


@bioengine.app(
    num_cpus=2,
    gpu_memory_mb=-1,
    memory_mb=_RUNTIME_MEMORY_MB,
    pip=_read_pip("requirements-runtime-cellpose.txt"),
    # More places than callers can come in: calls wait in here for the card, and the
    # quick question of the entry must find a place beside them. See availability.py.
    max_ongoing_requests=availability.PLACES,
    # One replica, not autoscaled. Serve chooses which replica to stop from node
    # occupancy and replica age only, never from work in progress, so a second replica
    # makes the one holding a live merge removable — and min_replicas bounds the count,
    # not the identity. A burst is absorbed by one replica regardless, since
    # max_ongoing_requests admits all of them before an upscale can take any.
    autoscaling_config={
        "min_replicas": 1,
        "initial_replicas": 1,
        "max_replicas": 1,
    },
    health_check_period_s=30.0,
    health_check_timeout_s=30.0,
    graceful_shutdown_timeout_s=600.0,
    graceful_shutdown_wait_loop_s=2.0,
)
class CellposeRuntime:
    """GPU compute for Cellpose-SAM: resident model, shared GPU lock, subprocess
    fine-tuning + CPU export."""

    def __init__(self) -> None:
        self.start_time = time.time()
        self._gpu_lock = asyncio.Lock()
        self._model = None
        self._loaded_key: Optional[str] = None
        self._device_cached: Optional[str] = None
        self._gpu_mem_cached: Optional[Dict[str, Any]] = None
        self._soup_dl_bytes = 0
        # The entry's admission check sizes ONE resident merge, but Serve's
        # max_ongoing_requests admits many into this replica — so merges must be
        # single-flight here for that model to hold.
        self._soup_sem = asyncio.Semaphore(1)
        self._soup_idle_rss: Optional[int] = None
        # Both bounds, because a concurrent caller waits at both and which one it
        # is waiting at is the whole diagnosis.
        self._busy = busy.BusyLog(
            {
                "cpsam soup build (_soup_sem)": self._soup_sem.locked,
                "cpsam GPU work (_gpu_lock)": self._gpu_lock.locked,
            }
        )
        # This replica's own store verdict -- see `_probe_store`. A cellpose
        # runtime is a separate process from the micro-sam one and from the
        # entry, each with its own HOME, so each must answer for itself.
        self._store_ok: Optional[bool] = None
        self._store_detail: str = "not probed yet"
        self._store_checked_at: float = 0.0

    @bioengine.async_init
    async def _start_busy_log(self) -> None:
        self._busy.start()
        self.base_weights_missing()  # so that the first page already gets an answer
        # The store verdict is established ONCE here, so the first caller gets
        # an answer rather than "not probed yet". It shares this hook because
        # an app may declare only one `@bioengine.async_init` -- adding a
        # second raises ReservedMethodNameError at import, which is how I found
        # out.
        #
        # Deliberately NOT fatal. A replica that cannot write the run store can
        # still serve inference, and failing init would take the GPU runtime
        # down for a fault only training cares about -- the restart loop this
        # design exists to avoid, reached from the other side.
        try:
            await self._probe_store()
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning(f"the startup store probe itself failed: {exc}")

    @bioengine.smoke_test
    async def _import_runtime_stack(self) -> None:
        """Import this backend's ML stack once, at startup, and fail the replica if
        it is not there.

        A replica whose ``runtime_env`` install did not take answered the health
        probe correctly and was advertised as ready while **every** call raised
        ``ModuleNotFoundError: No module named 'cellpose'``: nothing on the health
        path imports the ML stack. ``check_health`` runs ``async_init`` (the busy
        log) and, because this deployment declares a GPU, retains a CUDA context
        via ctypes on ``libcuda.so.1`` — which the NVIDIA container runtime injects
        independently of the pip layer, so it succeeds on a replica with no torch.
        This runtime declares no ``@bioengine.health_check``, so nothing else ran.

        This is deliberately a smoke test and not a deeper ``ping()``: the entry
        calls ``ping()`` with a 2 s timeout before every GPU call and importing
        torch exceeds that, while a per-poll import of a heavy stack is its own
        defect. The framework runs a smoke test once after ``async_init`` and
        fails the replica when it raises, which makes the failure *visible*.

        It is **not** a traffic gate, and not a bounded one either. Two layers:
        ``check_health`` creates the task and tests ``.done()`` in the same call,
        so poll 1 cannot fail, and Serve condemns a replica only after 3
        consecutive failed checks (``REPLICA_HEALTH_CHECK_UNHEALTHY_THRESHOLD``)
        — ≈90 s at this deployment's ``health_check_period_s=30.0``. Serve then
        **replaces** the condemned replica and the cycle repeats indefinitely,
        because its circuit breaker ``_terminally_failed()`` is gated on ``not
        _replica_has_started``, which any successful start clears. Measured on
        a probe deployment over 100 health-check periods — that probe ran at
        ``health_check_period_s=1.0``, so ≈100 s in all, **not** 100 × the 30 s
        above: 105 calls, **0 failed**, 84 answered by a replica that already
        knew its own smoke test had failed, across 22 distinct replica pids.

        So what this buys is that the missing modules are **named in the replica
        log on every cycle**, instead of nothing being said at all — not that
        broken traffic stops. The import is not wasted work — the first real
        call would do it anyway.

        Reports every missing module rather than the first, because a half-installed
        env usually lost more than one and the whole point is diagnosability.
        """
        missing: List[str] = []
        for name in _RUNTIME_IMPORTS:
            try:
                importlib.import_module(name)
            except Exception as e:
                missing.append(f"{name} ({type(e).__name__}: {e})")
        if missing:
            raise RuntimeError(
                "Cellpose runtime dependencies are not importable in this "
                "replica's environment — the runtime_env install did not take: "
                + "; ".join(missing)
                + ". pip's own output is not in this app's logs; read "
                "runtime_env_setup-*.log on the node."
            )

    #: How long a store verdict is reused before `store_status` re-probes. The
    #: probe writes a file, so this is not free; the fault it detects is a
    #: property of the process and effectively static, so a minute is ample.
    # Class-level defaults, so `ping` cannot raise AttributeError on an
    # instance whose __init__ did not run -- which is how the suite exercises
    # `ping` alone, and it is also what any future constructor refactor would
    # produce. Immutable values only; every write assigns to the INSTANCE.
    _store_ok: Optional[bool] = None
    _store_detail: str = "not probed yet"
    _store_checked_at: float = 0.0

    STORE_PROBE_TTL_S = 60.0

    async def _probe_store(self) -> Dict[str, Any]:
        """Establish whether this replica can write its run store.

        Runs the write probe off the event loop: it touches a filesystem that
        may be a network mount, and a hung mount must not block this replica's
        other callers.

        NO `@bioengine.health_check` CALLS THIS, and that is the design rather
        than an omission. A failing Serve health check RESTARTS the replica, so
        reporting an unwritable store through the health check would crash-loop
        the GPU runtimes under a cluster-side fault the app cannot repair --
        which is exactly the condition that produced this row, and it lasted
        hours. Any "fail after N attempts" threshold is a bet on how long such
        a fault lasts; a probe that never fails the check cannot be tuned
        wrong. The fault is surfaced instead through `ping`/`store_status` and
        refused at the door by the entry, which is what an operator and a user
        need. The cost, stated: Serve's own health view stays green.
        """
        import training

        try:
            root = await asyncio.to_thread(training.assert_sessions_root_writable)
            self._store_ok = True
            self._store_detail = f"the run store at {root} accepts writes"
        except Exception as exc:
            self._store_ok = False
            self._store_detail = str(exc)
        self._store_checked_at = time.time()
        return self._store_report()

    def _store_report(self) -> Dict[str, Any]:
        return {
            "writable": self._store_ok,
            "detail": self._store_detail,
            "checked_at": self._store_checked_at,
            "age_s": (
                None
                if not self._store_checked_at
                else round(time.time() - self._store_checked_at, 1)
            ),
        }

    async def store_status(self, max_age_s: Optional[float] = None) -> Dict[str, Any]:
        """This replica's store verdict, re-probed if the cached one is stale.

        Composition endpoint, like `ping` and `gpu_memory_info` -- not a Hypha
        method, so a caller cannot reach it directly and cannot ask this
        replica to write on demand.
        """
        ttl = self.STORE_PROBE_TTL_S if max_age_s is None else max_age_s
        if self._store_ok is None or (time.time() - self._store_checked_at) > ttl:
            return await self._probe_store()
        return self._store_report()

    async def ping(self) -> Dict[str, Any]:
        """Internal liveness for the entry's readiness check (mirrors RuntimeApp)."""
        return {
            "status": "ok",
            # What the entry may ask of this version, see the preflight there.
            "capabilities": ["base_checkpoint_status"],
            "base_weights_missing": self.base_weights_missing(),
            "loaded_checkpoint": self._loaded_key,
            "gpu_busy": self._gpu_lock.locked(),
            "uptime": time.time() - self.start_time,
            # The CACHED store verdict, never a fresh probe: the entry calls
            # this inside a 2 s readiness timeout and a replica wedged on a
            # hung mount must not make that hang.
            "store": self._store_report(),
        }

    async def base_checkpoint_status(self, model_type: str) -> Dict[str, Any]:
        """Can this site produce the weights a training of *model_type* starts from?
        In the form of the micro-SAM runtime, which the entry's preflight reads."""
        import training

        name = training.cellpose_base_model(model_type)
        try:
            part = await asyncio.wait_for(
                asyncio.to_thread(cellpose_weights.status, name),
                timeout=cellpose_weights.STATUS_BUDGET_S,
            )
        except asyncio.TimeoutError:
            part = cellpose_weights.no_answer(name)
        return {"model_type": model_type, "parts": {name: part}, "probe_error": None}

    #: How long the answer below holds. The page asks for it often. A bad answer holds
    #: shorter: it can come from one bad minute, or the operator has put the file there.
    WEIGHTS_REPORT_TTL_S = 600.0
    WEIGHTS_MISSING_TTL_S = 60.0

    async def _look_for_weights(self) -> None:
        import training

        types = trainers.CELLPOSE.model_types
        found = await asyncio.gather(*(self.base_checkpoint_status(m) for m in types))
        self._weights_missing = {
            m: refusal
            for m, status in zip(types, found)
            if (refusal := training.base_checkpoint_refusal(m, status))
        }

    def base_weights_missing(self) -> Dict[str, str]:
        """model_type -> why its starting weights cannot be had here, as last seen.

        Part of ``ping``, so it never waits: an old answer is given and a new look
        starts beside it. Empty is good, and also what is said before the first look."""
        now = time.time()
        missing = getattr(self, "_weights_missing", {})
        holds = self.WEIGHTS_MISSING_TTL_S if missing else self.WEIGHTS_REPORT_TTL_S
        if now - getattr(self, "_weights_looked_at", 0.0) > holds:
            self._weights_looked_at = now
            # The reference keeps the task alive.
            self._weights_look = asyncio.ensure_future(self._look_for_weights())
        return dict(missing)

    async def soup_memory_budget(self) -> Dict[str, Any]:
        """What this replica promised Ray, and what it is using — the two numbers
        aggregate()'s up-front admission check compares a merge against.

        ``rss_bytes`` is the footprint the merge will actually start from, so the
        check sizes it against the space left rather than against an empty replica;
        it is None where /proc is unavailable. While another merge holds
        ``_soup_sem`` the instantaneous RSS includes *that* merge, and the caller
        asking will run alone once it releases — so the last idle sample is
        reported instead, or the check would refuse a merge that fits. Ray kills on
        the NODE's total, so fitting the declaration is necessary and not
        sufficient — a co-tenant can still take the node over the threshold.
        """
        if not self._soup_sem.locked():
            await asyncio.to_thread(self._give_memory_back)
        rss = None
        try:
            with open("/proc/self/statm") as fh:
                rss = int(fh.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
        except Exception:
            pass
        in_flight = self._soup_sem.locked()
        if rss is not None and not in_flight:
            self._soup_idle_rss = rss
        return {
            "declared_bytes": _RUNTIME_MEMORY_MB * 1024**2,
            "rss_bytes": self._soup_idle_rss if in_flight else rss,
            "soup_in_flight": in_flight,
        }

    @staticmethod
    def _give_memory_back() -> None:
        """Return what is freed but still held by the C library. Each merge and each
        contribution frees gigabytes of tensors, and without this the process keeps
        them: after some merges it held 9.2 GiB and the next one was refused."""
        gc.collect()
        try:
            import ctypes

            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except (OSError, AttributeError):
            pass  # not glibc: nothing to do

    async def gpu_memory_info(self) -> Dict[str, Any]:
        """Total/free VRAM of this runtime's GPU, for the entry's training gate
        (mirrors RuntimeApp). Cached after the first sample; total VRAM is static."""
        if self._gpu_mem_cached is None:
            import training

            self._gpu_mem_cached = training.detect_gpu_memory()
        return self._gpu_mem_cached

    def _device(self) -> str:
        if self._device_cached is None:
            try:
                import torch

                self._device_cached = "cuda" if torch.cuda.is_available() else "cpu"
            except Exception:
                self._device_cached = "cpu"
        return self._device_cached

    @staticmethod
    def _nd(arr: np.ndarray) -> Dict[str, Any]:
        """Encode an array as hypha-rpc's ndarray wire-dict (numpy-neutral bytes)."""
        arr = np.ascontiguousarray(arr)
        return {
            "_rtype": "ndarray",
            "_rvalue": arr.tobytes(),
            "_rshape": list(arr.shape),
            "_rdtype": arr.dtype.name,
        }

    @staticmethod
    def _to_hwc3(array: np.ndarray) -> np.ndarray:
        """Coerce input to HxWx3 float32 (cellpose normalizes internally).

        Missing channels are EMPTY, as Cellpose's own training and stock Cellpose have
        them: a grayscale image is (g, 0, 0). Filled with copies it is another input
        than the one the model was trained on, and F1 can drop: by 0.029 on average on
        electron microscopy of kidney, in 18 of 18 trained models."""
        if not isinstance(array, np.ndarray):
            array = np.asarray(array)
        if array.ndim == 2:
            array = array[..., None]
        if array.ndim == 3:
            # The rule of the training (training._to_hwc_or_hw), so both see one image.
            if array.shape[0] < min(array.shape[1:]):
                array = np.transpose(array, (1, 2, 0))  # CHW -> HWC
            array = array[..., :3]
            empty = np.zeros((*array.shape[:2], 3 - array.shape[-1]), array.dtype)
            array = np.concatenate([array, empty], axis=-1)
        else:
            raise ValueError(
                f"Invalid input image of shape {array.shape}. Expected 2D (HxW) or "
                "3-channel (HxWx3 / 3xHxW)."
            )
        return array.astype(np.float32)

    def _ensure_model(self, checkpoint: Optional[str], model_type: str = "cpsam"):
        """Load a resident CellposeModel, reusing it when the target is unchanged.
        A ``checkpoint`` path serves a fine-tuned session's bare-net state dict
        (cellpose auto-detects cpsam vs cpdino from it); ``None`` loads the base
        model for ``model_type``. Blocking — call via ``asyncio.to_thread`` under
        lock."""
        import training
        from cellpose import models as cpmodels

        # Two different base models both have checkpoint=None, so the reuse key
        # must include the base identity.
        key = checkpoint if checkpoint else f"base:{model_type}"
        if key != self._loaded_key:
            self._release_model()
            gpu = self._device() == "cuda"
            base = training.cellpose_base_model(model_type)
            label = f"finetuned: {checkpoint}" if checkpoint else f"base {base}"
            logger.info(f"🔄 Loading Cellpose model ({label}) gpu={gpu}...")
            if checkpoint:
                pretrained = training.require_checkpoint(checkpoint)
            else:
                self._put_weights_there(base)
                pretrained = base
            self._model = cpmodels.CellposeModel(gpu=gpu, pretrained_model=pretrained)
            self._loaded_key = key
            logger.info(f"✅ Cellpose model ({label}) loaded.")
        return self._model

    @staticmethod
    def _put_weights_there(name: str) -> None:
        fetched = cellpose_weights.ensure(name)
        if fetched:
            logger.info(fetched)

    def _base_state_dict(self, model_type: str = "cpsam") -> Dict[str, Any]:
        """The stock base's state dict for ``model_type``, as CPU tensors.

        Built from a CONSTRUCTED net and deliberately NOT from ``torch.load`` of the
        stock checkpoint file: the file is a bare net state dict carrying no
        ``diam_labels``/``diam_mean``, and those two are exactly what
        ``pool.base_commitment`` records as a pool's non-learned values. Reading the
        file instead would anchor every stock-based pool to a base whose
        ``non_learned`` map is empty. ``prepare_contribution``'s stock branch states
        the same reasoning at its call site, with the measurement behind it.

        A THROWAWAY CPU MODEL, and emphatically NOT ``_ensure_model``. An earlier
        version of this helper routed through ``_ensure_model(None, model_type)`` to
        share the one resident model, and that was wrong in a way worth recording,
        because it reads like the tidier choice.

        ``_ensure_model`` calls ``_release_model`` and rebinds ``self._model`` and
        ``self._loaded_key``. Every other caller of that pair holds ``_gpu_lock``;
        ``prepare_contribution`` reaches here holding only ``_soup_sem``. So a deposit
        could mutate the resident model while another task held the GPU lock
        specifically to keep it still. Measured: a deposit ran straight through with
        ``_gpu_lock`` held elsewhere, without waiting. Two consequences follow by
        reading the callers. ``training`` takes ``_gpu_lock`` across its whole
        subprocess right after ``_release_model``, precisely so the GPU is free — a
        deposit in that window builds a cpsam model on cuda beside the training process
        and leaves it resident until the next lock holder, which is OOM exposure for the
        training run. And against ``auto_segment``'s worker thread, the release can land
        between ``_segment``'s key check and its ``return self._model``, handing
        ``_segment`` ``None`` or swapping the base in under a request for a specific
        checkpoint.

        Building a separate model with ``gpu=False`` avoids all of it: nothing shared is
        touched, no GPU memory is claimed, and a deposit no longer has to wait behind a
        training run. The cost is one extra CPU model construction per deposit, which is
        cheap next to the merge the deposit is part of.

        The tensors are still moved to the CPU, which a ``gpu=False`` model makes
        redundant today. It is kept because the guarantee is what the one caller depends
        on: ``pool.state_dict_l2_from_base`` subtracts this dict elementwise from a
        checkpoint read under ``map_location="cpu"``, and torch refuses that across
        devices. Blocking — call via ``asyncio.to_thread`` under ``_soup_sem``.
        """
        import training
        from cellpose import models as cpmodels

        base = training.cellpose_base_model(model_type)
        self._put_weights_there(base)
        # In float32, as a training starts from them: else the distance of a contribution
        # from its base would hold the rounding to bfloat16 as well.
        model = cpmodels.CellposeModel(
            gpu=False, pretrained_model=base, use_bfloat16=False
        )
        return {
            key: value.detach().cpu() for key, value in model.net.state_dict().items()
        }

    def _release_model(self) -> None:
        self._model = None
        self._loaded_key = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def _segment(self, image, generate_kwargs, checkpoint, model_type="cpsam"):
        """Cellpose instance segmentation → int32 [H,W] mask. Blocking."""
        model = self._ensure_model(checkpoint, model_type)
        img = self._to_hwc3(image)
        eval_kwargs = dict(
            channels=[0, 0],
            channel_axis=None,
            diameter=_SERVE_DIAMETER,
            flow_threshold=0.4,
            cellprob_threshold=0.0,
            stitch_threshold=0.0,
            batch_size=8,
            normalize=True,
            do_3D=False,
        )
        if generate_kwargs.get("min_size") is not None:
            eval_kwargs["min_size"] = generate_kwargs["min_size"]
        if generate_kwargs.get("diameter") is not None:
            eval_kwargs["diameter"] = generate_kwargs["diameter"]
        post = generate_kwargs.get("postprocessing") or {}
        for _k in trainers.CELLPOSE.postprocessing_keys:
            if post.get(_k) is not None:
                eval_kwargs[_k] = post[_k]
        masks, _flows, _styles = model.eval([img], **eval_kwargs)
        mask = masks[0] if isinstance(masks, list) else masks
        return np.asarray(mask).astype(np.int32)

    # === composition endpoints (called by EntryApp via the runtime handle) ===

    async def auto_segment(
        self,
        images: List[np.ndarray],
        model_type: str = "cpsam",
        generate_kwargs: Optional[Dict[str, Any]] = None,
        checkpoint: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Cellpose masks for a batch of (already-resolved) images → wire-dict list.
        ``model_type`` selects the base (cpsam / cpdino / cpdino-vitb) when no
        ``checkpoint`` is given; a fine-tuned ``checkpoint`` self-identifies its
        backbone regardless."""
        generate_kwargs = generate_kwargs or {}
        results: List[Dict[str, Any]] = []
        async with self._gpu_lock:
            for image in images:
                labels = await asyncio.to_thread(
                    self._segment, image, generate_kwargs, checkpoint, model_type
                )
                results.append({"output": self._nd(labels)})
        return results

    # === model-soup aggregation compute (torch + cellpose live here, not the CPU
    # EntryApp; member weights are fetched from the pool's presigned URLs, so no
    # cross-actor local file is ever shared) ===

    def _soup_dir(self) -> Path:
        d = Path.home() / ".bioengine" / "pool_soup"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _evict_members(self, incoming_bytes: int = 0) -> None:
        """Keep the on-disk member cache under its byte cap, dropping LRU first.

        The cap exists because the cache is filled by candidates WEIGHED, not by
        members admitted: the best-first ordering pass scores every candidate in the
        batch, so a merge touches up to ``max_batch`` (default 32) members whatever
        it ends up admitting. Unbounded, that accumulates across merges for the
        replica's whole lifetime — the same shape as the RAM cache whose saturation
        at the batch bound OOM-killed this replica (two kills, on a 4-member and a
        16-member merge, with peaks within 0.8% of each other).

        Overflowing the cap costs a re-download, never a failure, so the default is
        a disk budget and NOT sized to a full batch. At the measured cpsam member
        size of 1.135 GiB, 24 GiB holds about 21 members; a full 32-candidate batch
        would want 36.3 GiB and will re-download its oldest members. That is the
        deliberate trade — the volume behind ``$HOME`` on the worker has not been
        measured, and an unbounded cache is what this is fixing. Raise it if
        re-downloads show up mid-merge and the volume has room.
        """
        import pool

        pool.evict_lru_to_cap(
            self._soup_dir(),
            "member-*.pt",
            cap_bytes=int(
                os.environ.get("BIOENGINE_SOUP_CACHE_MAX_BYTES", _SOUP_CACHE_MAX_BYTES)
            ),
            incoming_bytes=incoming_bytes,
        )

    @staticmethod
    def _replica_id() -> str:
        """Which replica is serving this call.

        A merge issues ~2n+3 gate passes as separate Serve calls, each routed
        independently, while the member cache is ordinary instance state — so the
        caller cannot account for a merge's transport, or notice a cold replica
        re-downloading the member set, without knowing who answered each pass.
        """
        from ray import serve

        return serve.get_replica_context().replica_id.unique_id

    @staticmethod
    def _unwrap_sd(obj):
        if isinstance(obj, dict) and "model_state_dict" in obj:
            return obj["model_state_dict"]
        if isinstance(obj, dict) and "model_state" in obj:
            return obj["model_state"]
        return obj

    @staticmethod
    def _download_member(url: str) -> bytes:
        """GET a member checkpoint, retrying a truncated or dropped read.

        The URL is a presigned GET for an immutable pool ``weights_path``, so a
        retry cannot return different bytes. ``read()`` raises ``IncompleteRead``
        on a response the server cut short whether or not a Content-Length was
        sent (measured: a truncated *chunked* body raises too), so the explicit
        length check below is a second line of defence, not the only one.
        An ``HTTPError`` is a verdict (403 on an expired presign, 404 on a wrong
        key) and will not heal, so it is not retried.
        """
        from http.client import HTTPException, IncompleteRead
        from urllib.error import HTTPError, URLError
        from urllib.request import urlopen

        if pool_links.way_of(url) == pool_links.SERVER:
            import weights_download

            return weights_download.in_pieces(
                url, log=lambda m: logger.warning(f"⚠️ Member download: {m}")
            )
        for attempt in range(_MEMBER_DOWNLOAD_ATTEMPTS):
            try:
                with urlopen(url, timeout=600) as resp:
                    declared = resp.headers.get("Content-Length")
                    content = resp.read()
                if declared is not None and len(content) != int(declared):
                    raise IncompleteRead(content, int(declared) - len(content))
                return content
            except HTTPError:
                raise
            except (HTTPException, URLError, OSError) as e:
                if attempt == _MEMBER_DOWNLOAD_ATTEMPTS - 1:
                    raise
                logger.warning(
                    f"⚠️ Member download attempt {attempt + 1}/"
                    f"{_MEMBER_DOWNLOAD_ATTEMPTS} failed ({type(e).__name__}: "
                    f"{pool_links.redact(e)}); "
                    f"retrying..."
                )
                time.sleep(_MEMBER_DOWNLOAD_BACKOFF_S * 2**attempt)

    @staticmethod
    def _upload_weights(url: str, path: Path, timeout: float = 600.0) -> None:
        """PUT a weights file to a presigned URL, retrying transient failures.

        The file is opened per attempt so a retry sends all of it. Callers run this
        in a thread; it blocks. The FILE is the body, not its bytes: a socket allows
        *timeout* for all of one `sendall`, so 1.2 GB of bytes had to be through in ten
        minutes. A file goes in small blocks, and only one that is stuck ends it.
        """
        from urllib.error import HTTPError, URLError
        from urllib.request import Request, urlopen

        for attempt in range(_WEIGHTS_PUT_ATTEMPTS):
            try:
                with path.open("rb") as body:
                    size = {"Content-Length": str(path.stat().st_size)}
                    ask = Request(url, data=body, headers=size, method="PUT")
                    with urlopen(ask, timeout=timeout) as r:
                        r.read()
                return
            except HTTPError as e:
                if not (e.code in (408, 429) or e.code >= 500):
                    raise
                if attempt == _WEIGHTS_PUT_ATTEMPTS - 1:
                    raise
                reason = f"HTTP {e.code}"
            except (URLError, OSError) as e:
                if attempt == _WEIGHTS_PUT_ATTEMPTS - 1:
                    raise
                reason = f"{type(e).__name__}: {pool_links.redact(e)}"
            logger.warning(
                f"⚠️ Weights upload attempt {attempt + 1}/{_WEIGHTS_PUT_ATTEMPTS} "
                f"failed ({reason}); retrying..."
            )
            time.sleep(_WEIGHTS_PUT_BACKOFF_S * 2**attempt)

    async def store_unreachable(self, host: str) -> Optional[str]:
        """Why the store of the pools does not answer THIS replica, or None. It is the
        one that moves the weights, and it can be on another node than the app."""
        return await asyncio.to_thread(pool_links.unreachable, host)

    def _send_weights(self, target: Any, path: Path) -> Optional[Dict[str, Any]]:
        """Send ``path`` to ``target``: a signed link for one upload, or a multipart
        target the entry minted (see ``weights_upload``).

        Returns ``None`` for one upload. For a multipart target it returns the
        ``{"upload_id", "parts"}`` the entry passes to ``put_file_complete_multipart``;
        the runtime holds no Hypha connection to the pool, so it cannot complete the
        upload itself. Blocks; callers run it in a thread.
        """
        import weights_upload

        path.stat()  # a missing file is no fault of the store
        parts = weights_upload.is_multipart(target)
        try:
            if not parts:
                return self._upload_weights(target, path)
            return weights_upload.put_parts(
                path,
                target,
                log=lambda m: logger.warning(
                    f"⚠️ Weights upload {pool_links.redact(m)}"
                ),
            )
        except Exception as e:
            url = target["parts"][0]["url"] if parts else target
            raise pool_links.failed(url, e, "Sending the weights") from None

    def _member_cache_path(self, key: str) -> Path:
        """Where this replica caches the member at pool path ``key``."""
        return (
            self._soup_dir() / f"member-{hashlib.sha256(key.encode()).hexdigest()}.pt"
        )

    def _ensure_member(
        self, key: str, url: str, expected_sha256: Optional[str]
    ) -> Path:
        """The member's file on local disk, downloading it on first use.

        The download is cached as a file, not as tensors: one download per member
        per replica, but no member stays resident between uses. Keyed by the
        immutable pool weights_path (content-addressed → no staleness). Written
        via a temporary name so an interrupted download cannot leave a truncated
        file that every later aggregate would then fail to unpickle.

        A FRESH download is hashed here, against the digest the pool recorded, and
        the bytes are discarded rather than cached if they disagree. That check is
        on this path and not on the cache hit for two reasons. It is nearly free —
        the bytes are already in memory, and hashing them again on every one of the
        ~35 scoring passes a merge makes would add minutes of CPU to each merge for
        a file nothing can have modified. And it is where the gap actually is:
        ``verify_members`` hashes every member once per merge before any soup is
        built, but the cache is evicted under memory pressure, so a member verified
        in the preflight can be re-downloaded mid-merge. Without this, those bytes
        would enter the soup having been checked only in an earlier incarnation.

        ``expected_sha256`` may be None — a member quarantined for having no digest
        never reaches here, but ``score_soup`` is also called directly by tests and
        by the stock-base path, and inventing a digest for those would be worse than
        recording that there was nothing to check against.
        """
        import pool

        cached = self._member_cache_path(key)
        if cached.exists():
            os.utime(cached)  # mark as most-recently-used for _evict_members
            return cached
        try:
            content = self._download_member(url)
        except Exception as e:
            raise pool_links.failed(url, e, f"Fetching member '{key}'") from None
        if expected_sha256 is not None:
            got = hashlib.sha256(content).hexdigest()
            if got.lower() != str(expected_sha256).lower():
                raise ValueError(
                    f"member '{key}' downloaded as {len(content)} bytes hashing to "
                    f"{got}, but the pool recorded {expected_sha256} for it. "
                    f"Discarding the download rather than caching it: these are not "
                    f"the bytes the contribution attested to."
                )
        self._soup_dl_bytes += len(content)
        self._evict_members(incoming_bytes=len(content))
        partial_file = cached.with_suffix(".part")
        partial_file.write_bytes(content)
        partial_file.rename(cached)
        assert pool.sha256_file(cached) == hashlib.sha256(content).hexdigest(), (
            f"member '{key}' does not read back as the bytes just written to "
            f"{cached}; the member cache is not trustworthy on this replica."
        )
        return cached

    def _fetch_member(
        self,
        key: str,
        url: str,
        expected_sha256: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Load a member state_dict, downloading on first use."""
        import torch

        cached = self._ensure_member(key, url, expected_sha256)
        return self._unwrap_sd(
            torch.load(cached, map_location="cpu", weights_only=False)
        )

    async def verify_members(self, members: List[Dict[str, str]]) -> Dict[str, Any]:
        """Hash every member's bytes as they actually land on this replica.

        Returns ``{"digests": {key: sha256}, ...}`` — the measurement only. It
        decides nothing: the caller compares these against what the pool recorded
        and owns what happens to a member that disagrees, which on the CPU entry is
        a quarantine rather than an exception.

        Every member is hashed on every merge, a cache hit included. That is the
        literal reading of "verify on load" and it is the one worth paying for: the
        cheaper version — trust the cache, hash only fresh downloads — makes the
        guard's coverage depend on how warm the replica happens to be, so the first
        merge after a deploy checks everything and the next one checks nothing, and
        the difference is invisible in the output either way. The cost is one
        sha256 per member per merge (~0.35 s for a 320 MB cpsam checkpoint),
        against a merge that already spends minutes per scoring pass.

        No extra download: the runtime has to fetch every member for the soup
        anyway, and this populates the same cache those passes read.
        """
        import pool

        digests: Dict[str, str] = {}
        dl_before = self._soup_dl_bytes
        async with self._soup_sem:
            for m in members:
                key = m["key"]
                if key in digests:
                    continue
                path = await asyncio.to_thread(
                    self._ensure_member, key, m["url"], m.get("sha256")
                )
                digests[key] = await asyncio.to_thread(pool.sha256_file, path)
        return {
            "digests": digests,
            "replica": self._replica_id(),
            "soup_dl_bytes": self._soup_dl_bytes - dl_before,
        }

    def _build_soup(
        self,
        members: List[Dict[str, str]],
        base_commitment: Optional[Dict[str, Any]] = None,
        member_non_learned: Optional[List[Dict[str, float]]] = None,
    ):
        """Uniform mean of member state_dicts; None when empty (= stock base).

        Learned tensors are averaged; non-learned ones (``diam_labels``) are carried
        from the base unchanged, and a key the base does not declare fails the merge.
        """
        import pool

        if not members:
            return None
        return pool.uniform_soup(
            [
                partial(self._fetch_member, m["key"], m["url"], m.get("sha256"))
                for m in members
            ],
            base=base_commitment,
            member_non_learned=member_non_learned,
        )

    async def score_soup(
        self,
        members: List[Dict[str, str]],
        images: List[np.ndarray],
        labels: List[np.ndarray],
        diam_mean: float = 30.0,
        base_commitment: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Mean instance F1 (IoU>=0.5) of the uniform soup of ``members`` on a split,
        the per-image breakdown it is the mean of, and the serving replica plus the
        bytes this one call downloaded.
        ``members`` is a list of ``{"key": weights_path, "url": presigned_get}``;
        empty scores the stock cpsam base. Downloads happen off-lock; the soup build
        is single-flight per replica, and segmentation holds the shared GPU lock — so
        a concurrent caller waits twice, once per bound.

        ``soup_dl_bytes`` is this call's delta, not the replica's running total, so
        the caller can sum across passes without double-counting a warm replica or
        carrying a previous merge's bytes into this one."""
        import pool

        dl_before = self._soup_dl_bytes
        ckpt = None
        try:
            # ``_build_soup`` allocates the same soup the merge does, and ten of these
            # can be admitted at once, so it is bounded by the same semaphore. The
            # checkpoint is written here rather than under ``_gpu_lock`` because
            # ``_segment`` loads it from disk: once it is on disk the resident copy is
            # dead weight, and the lock wait below can be minutes.
            async with self._soup_sem:
                soup = await asyncio.to_thread(
                    partial(self._build_soup, members, base_commitment)
                )
                if soup is not None:
                    import torch

                    ckpt = self._soup_dir() / f"soup-{uuid.uuid4().hex}.pt"
                    await asyncio.to_thread(lambda: torch.save(soup, str(ckpt)))
                soup = None

            async with self._gpu_lock:
                gk = {"diameter": diam_mean}
                masks = []
                for image in images:
                    masks.append(
                        await asyncio.to_thread(
                            self._segment,
                            image,
                            gk,
                            str(ckpt) if ckpt else None,
                            "cpsam",
                        )
                    )
        finally:
            if ckpt and ckpt.exists():
                ckpt.unlink()
        # Score once, reduce once. The caller publishes both halves and the pool
        # refuses a record whose aggregate is not the mean of its vector, so these
        # must be one measurement rather than two calls that agree today.
        per_image = pool.per_image_instance_f1(
            masks, [np.asarray(lbl) for lbl in labels]
        )
        return {
            "f1": pool.mean_of_per_image(per_image),
            "per_image": per_image,
            "replica": self._replica_id(),
            "soup_dl_bytes": self._soup_dl_bytes - dl_before,
        }

    async def materialize_soup(
        self,
        members: List[Dict[str, str]],
        put_url: Any,
        base_commitment: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Build the uniform soup of ``members``, PUT it to the pool's presigned URL,
        and return its sha256 + byte size — so the head weights never traverse the
        CPU entry. ``members`` must be non-empty (a published head always has one).

        Also returns what the community manifest needs,
        because this is the only place the members' weights are resident and reading them
        again would mean re-downloading every one:

        ``non_learned_inherited`` — the published checkpoint's own non-learned values,
        read back off the SOUP rather than off the base, so the record reports what was
        actually published rather than what was intended;
        ``non_learned_source`` — the base those values came from, named, because
        "inherited" with no source is not traceable;
        ``member_non_learned`` — one entry per member, carrying the member's weights
        ``key`` so the caller can map it to a contribution id (this runtime is given
        paths and never learns contribution ids). Aligned with ``members`` by index and
        asserted to be, since a silent misalignment would attribute a contributor's
        diameter to the wrong contributor, which is worse than not recording it.
        """
        import torch

        import pool

        dl_before = self._soup_dl_bytes
        collected: List[Dict[str, float]] = []
        # Returns from inside the semaphore so the soup and the PUT's own copy of it
        # are both released before the next merge starts allocating.
        async with self._soup_sem:
            soup = await asyncio.to_thread(
                partial(
                    self._build_soup,
                    members,
                    base_commitment,
                    member_non_learned=collected,
                )
            )
            # Read the non-learned values off the published soup while it is resident.
            inherited = {
                key: float(soup[key].detach().reshape(-1)[0])
                for key in sorted(soup)
                if pool.is_non_weight_param(key)
            }
            if len(collected) != len(members):
                raise RuntimeError(
                    f"member_non_learned has {len(collected)} entries for "
                    f"{len(members)} members, so a diameter cannot be attributed"
                )
            per_member = [
                {"key": spec["key"], **vals} for spec, vals in zip(members, collected)
            ]
            # Digest the tensors, not the saved file: the random stem below lands in
            # every torch zip record name, so a file digest would differ on every
            # merge of the same members. The stem stays random.
            sha = await asyncio.to_thread(pool.state_dict_digest, soup)
            path = self._soup_dir() / f"head-{uuid.uuid4().hex}.pt"
            await asyncio.to_thread(lambda: torch.save(soup, str(path)))
            n_bytes = path.stat().st_size

            try:
                sent = await carry_on.long_wait(self._send_weights, put_url, path)
            finally:
                path.unlink()
            return {
                "sha256": sha,
                "n_bytes": n_bytes,
                "weights_upload": sent,
                "replica": self._replica_id(),
                "soup_dl_bytes": self._soup_dl_bytes - dl_before,
                "non_learned_inherited": inherited,
                "non_learned_source": (base_commitment or {}).get("source"),
                "member_non_learned": per_member,
            }

    async def prepare_contribution(
        self, session_id: str, weights_put_url: Any, model_type: str = "cpsam"
    ) -> Dict[str, Any]:
        """Inspect a finished session's local cpsam checkpoint (architecture
        signature + L2 drift from the base it started from), PUT its weights to the
        pool's presigned URL, and return the signature, drift, sha256s, byte size,
        cellpose version and the base commitment a fresh pool is bootstrapped from.
        The checkpoint is torch + a runtime-local file, neither of
        which the torch-free CPU entry can touch, so all of it happens here.

        ``base_commitment`` is produced HERE for exactly that reason. The entry
        writes it into ``pool_index.json`` at pool creation but cannot build it: a
        commitment needs the base's own state_dict, and a constant or manifest-derived
        value would reinstate the key-set assumption the design dropped.
        It rides on the existing return rather than a second call, because the base is
        already resident here.

        ``model_type`` only selects the stock base for a session that has no
        ``init_checkpoint.pt``; it defaults to the same ``"cpsam"`` as
        ``_base_state_dict`` so an older caller that omits it is unchanged.
        """
        import torch

        import pool
        import training

        ckpt = str(training.checkpoint_path(session_id))
        if not Path(ckpt).exists():
            raise FileNotFoundError(
                f"no servable checkpoint for session '{session_id}' at {ckpt}."
            )
        base_path = training.session_dir(session_id) / "init_checkpoint.pt"

        def _inspect() -> Dict[str, Any]:
            def _state(path):
                return self._unwrap_sd(
                    torch.load(path, map_location="cpu", weights_only=False)
                )

            sd = _state(ckpt)
            out: Dict[str, Any] = {
                "architecture_signature": pool.architecture_signature(sd),
                "l2_from_base": None,
                # Set in BOTH branches below, so a null here reaching the
                # record means neither ran — not that this writer does not label.
                "l2_from_base_basis": None,
                "base_checkpoint_sha256": None,
                "base_commitment": None,
            }
            if base_path.exists():
                base_sd = _state(str(base_path))
                out["l2_from_base"] = pool.state_dict_l2_from_base(sd, base_sd)
                out["l2_from_base_basis"] = pool.L2_BASIS_SESSION_INIT
                out["base_checkpoint_sha256"] = pool.sha256_file(str(base_path))
                # The base this session actually started from, named by its own digest so
                # a reader can identify the checkpoint rather than trust the label.
                out["base_commitment"] = pool.base_commitment(
                    base_sd,
                    source="session_init_checkpoint:%s" % out["base_checkpoint_sha256"],
                )
                del base_sd
            else:
                # A stock-initialised session keeps no init_checkpoint.pt (the same root
                # cause), so the base it started from is stock cellpose. Loading
                # it here is the REAL base, not an assumed one -- which is the whole point
                # of the amendment.
                #
                # CORRECTION. This comment used to read "Peak
                # memory is unchanged either way ... two state dicts in both cases and
                # this bound is not made worse". That was FALSE and it is worth saying
                # why, because the mistake is easy to repeat: it compared this `else`
                # branch to the sibling `if` branch, when the right comparator is what
                # THIS path did before. Before the base commitment there was no `else` at all, so a
                # stock-initialised deposit held exactly ONE state dict. It now holds two.
                # Reusing the measured figures (one cpsam dict 1.1348 GiB, two
                # 2.3060 GiB -- a REUSE, not a fresh measurement), this path went from
                # ~1.13 GiB to ~2.31 GiB. The memory bound was made worse, by this branch.
                # That is why the whole computation now runs under `_soup_sem` below.
                #
                # WHY A CONSTRUCTED NET IS CORRECT HERE AND NOT ABOVE. base_commitment
                # records float(tensor[0]), so handing it a bfloat16 tensor would widen
                # the value and write the widened number into pool_index.json ONCE, at
                # creation, never recomputed -- bf16(32.9281082153) is exactly 33.0.
                # Measured 2026-11-14 on cpsam_v2: the stock checkpoint FILE is a bare
                # 348-key OrderedDict containing NO key matching /diam/, and
                # diam_labels/diam_mean exist only on the constructed net, at
                # exactly 30.0, which bfloat16 holds exactly too. So for the stock base
                # there is no float32 source to prefer -- torch.load cannot return a value
                # the file does not hold -- and the constructed net loses nothing.
                # The branch ABOVE must stay on torch.load: a fine-tuned base DOES carry a
                # learned diam_labels, where the widening would be lossy.
                #
                # The net is constructed by `_base_state_dict` on a THROWAWAY CPU model,
                # not by `_ensure_model`: this path holds only `_soup_sem`, and
                # `_ensure_model` rebinds the shared resident model, which every other
                # mutator touches under `_gpu_lock`. The reason in full is in that
                # helper's docstring; what matters here is that a deposit neither evicts
                # the resident model nor claims GPU memory.
                stock = self._base_state_dict(model_type)
                # Half 1: measure against the stock base that was actually
                # used, so the field stops being null for exactly these deposits.
                # The stock dict is already loaded here for base_commitment, so THIS
                # line adds no load and no second resident copy. That much is true and
                # stays; what was struck from the correction above is the further claim
                # that the branch as a whole left the memory bound untouched. Loading the
                # stock base at all is what moved it; reusing it here does not move it
                # again.
                out["l2_from_base"] = pool.state_dict_l2_from_base(sd, stock)
                out["l2_from_base_basis"] = pool.L2_BASIS_STOCK
                out["base_commitment"] = pool.base_commitment(
                    stock,
                    source="cellpose:%s" % training.cellpose_base_model(model_type),
                )
                del stock
            return out

        # The inspection holds up to TWO full cpsam
        # state dicts, and until now it ran outside every lock and past every admission
        # gate -- so a deposit's peak could sum with a concurrent merge's, and the replica
        # could breach `memory_mb` with no merge of its own running at all.
        #
        # `_soup_sem` is the runtime's existing single-permit semaphore around the merge
        # build. Taking it HERE makes the deposit and the merge mutually exclusive, so the
        # replica's peak becomes max(merge, contribute) rather than their sum.
        #
        # What this does NOT do, stated because what matters is the bound rather
        # than an improvement: it does not reduce the single-path peak. Reusing the measured
        # figures (one cpsam dict 1.1348 GiB, two 2.3060 GiB -- a REUSE, not a fresh
        # measurement), contribute alone still peaks at ~2.31 GiB. If max(merge,
        # contribute) is still above what the admission gate assumes, that is a separate
        # concern, not a reason to widen this one.
        #
        # The cost is latency: the deposit RPC now waits for any in-flight merge before it
        # starts its own torch load. That is the trade accepted here -- a measured
        # memory bound over an unmeasured latency improvement -- and the measurement of
        # what it adds is recorded with those figures.
        async with self._soup_sem:
            info = await asyncio.to_thread(_inspect)
        weights_sha256 = await asyncio.to_thread(pool.sha256_file, ckpt)
        n_bytes = Path(ckpt).stat().st_size

        sent = await carry_on.long_wait(self._send_weights, weights_put_url, Path(ckpt))

        try:
            import importlib.metadata as _im

            cellpose_version = _im.version("cellpose")
        except Exception:
            cellpose_version = None

        return {
            **info,
            "weights_sha256": weights_sha256,
            "n_bytes": int(n_bytes),
            "cellpose_version": cellpose_version,
            "weights_upload": sent,
        }

    def _subprocess_env(self) -> Dict[str, str]:
        return {
            k: v
            for k, v in os.environ.items()
            if "TOKEN" not in k.upper() and "SECRET" not in k.upper()
        }

    def _run_train_subprocess(self, session_id: str):
        import training

        worker = str(Path(__file__).parent / "train_worker_cellpose.py")
        return training.run_cancellable_subprocess(
            [sys.executable, worker, session_id],
            session_id,
            cwd=str(Path(__file__).parent),
            env=self._subprocess_env(),
        )

    def _run_export_subprocess(self, session_id: str, export_dir: str):
        worker = str(Path(__file__).parent / "export_worker_cellpose.py")
        env = self._subprocess_env()
        env["CUDA_VISIBLE_DEVICES"] = (
            ""  # CPU-only export → deterministic + no GPU contention
        )
        return subprocess.run(
            [sys.executable, worker, session_id, export_dir],
            cwd=str(Path(__file__).parent),
            capture_output=True,
            text=True,
            env=env,
        )

    async def export_bioimageio(
        self, session_id: str, request: Dict[str, Any], export_id: str
    ) -> Dict[str, Any]:
        """Build a draft cpsam BioImage.IO package (pytorch_state_dict + bundled
        CellposeSAMWrapper, self-tested with bioimageio.core.test_model) from a
        trained session in a CPU subprocess. Publishes nothing — returns the export
        result (package dir, zip path, file listing) for the entry to serve/upload."""
        import json

        import training

        export_dir = training.export_dir(session_id, export_id)
        export_dir.mkdir(parents=True)  # raises if it exists: never share a folder
        (export_dir / "request.json").write_text(json.dumps(request))

        proc = await carry_on.long_wait(
            self._run_export_subprocess, session_id, str(export_dir)
        )
        res_path = export_dir / "export_result.json"
        if proc.returncode != 0 or not res_path.exists():
            raise RuntimeError(
                f"Cellpose-SAM export failed (rc={proc.returncode}): {(proc.stderr or '')[-3000:]}"
            )
        return json.loads(res_path.read_text())

    async def train(
        self, session_id: str, model_type: str, params: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Fine-tune cpsam in a subprocess under the shared GPU lock. Evicts the
        resident inference model first so the subprocess owns the GPU; the
        subprocess (``train_worker_cellpose.py``) writes COMPLETED/FAILED."""
        import training
        import training_switch

        # THE TRAINING SWITCH, enforced here too and not only at the entry. The
        # entry refuses first (and is the only surface published to callers),
        # but a Ray handle that reaches this runtime directly must not train on
        # a worker whose environment forbids it. Only the environment half is
        # visible here: the per-application deploy argument lives on the entry.
        training_switch.check(training_switch.env_allows_training(), None)

        # THE REPLICA THAT WILL WRITE, asked here. The entry refuses up front
        # using a verdict from whichever replica its handle routed to, which
        # need not be this one if a backend ever has more than one replica --
        # a review named that, and my own design note had admitted the window
        # between a cached verdict and the write. This closes it: the check
        # runs in the process that is about to write, BEFORE the GPU lock, so
        # a refused run neither holds the GPU nor dies mid-epoch. One probe per
        # training run is nothing next to training.
        report = await self.store_status(max_age_s=0)
        if report.get("writable") is False:
            raise RuntimeError(
                "This GPU runtime cannot write the training-run store, so the "
                "run was not started: "
                + str(report.get("detail") or "the store refuses writes")
            )

        async with self._gpu_lock:
            await asyncio.to_thread(self._release_model)
            training.write_status(
                session_id,
                status="TRAINING",
                start_time=time.time(),
                n_epochs=params.get("n_epochs"),
                device=self._device(),
            )
            rc, tail, stopped = await carry_on.long_wait(
                self._run_train_subprocess, session_id
            )

        if stopped:
            training.write_status(
                session_id,
                status="STOPPED",
                message="stopped by user",
                end_time=time.time(),
                terminated_by="user_stop",
            )
        else:
            st = training.read_status(session_id)
            if st.get("status") not in ("COMPLETED", "FAILED", "STOPPED"):
                training.write_status(
                    session_id,
                    status="FAILED",
                    message=f"training subprocess exited rc={rc}: {tail}",
                    end_time=time.time(),
                    terminated_by="supervisor",
                )
        return {"session_id": session_id, "returncode": rc}
