"""PlantSeg GPU runtime: 3D cell segmentation and its training.

A GPU deployment of its own beside the micro-SAM and the Cellpose one, with its own pip
environment (``requirements-runtime-plantseg.txt``). Composed only where
``MODEL_FINETUNE_BACKENDS`` names ``plantseg``.

Same contract as ``CellposeRuntime``: one lock serialises the GPU work, and training runs
in a subprocess, so the operating system frees its GPU memory. The work itself is in
``plantseg3d.py``.
"""

import asyncio
import gc
import importlib
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import bioengine
import numpy as np

logger = bioengine.logger

_RUNTIME_IMPORTS = ("torch", "plantseg", "elf.segmentation", "bioimage_cpp", "h5py")


def _read_pip(name: str) -> List[str]:
    text = (Path(__file__).parent / name).read_text()
    return [
        line.strip()
        for line in text.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


@bioengine.app(
    num_cpus=4,
    gpu_memory_mb=-1,
    memory_mb=16 * 1024,
    pip=_read_pip("requirements-runtime-plantseg.txt"),
    max_ongoing_requests=10,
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
class PlantSegRuntime:
    """GPU compute for PlantSeg 3D: segmentation, and training in a subprocess."""

    def __init__(self) -> None:
        self.start_time = time.time()
        self._gpu_lock = asyncio.Lock()
        self._net = None
        self._loaded_key: Optional[str] = None
        self._gpu_mem_cached: Optional[Dict[str, Any]] = None
        self._store: Dict[str, Any] = {
            "writable": None,
            "detail": "not probed yet",
            "checked_at": 0.0,
            "age_s": None,
        }

    @bioengine.async_init
    async def _probe_store_once(self) -> None:
        # Not fatal: a replica that cannot write the run store still segments.
        await self.store_status(max_age_s=0)

    @bioengine.smoke_test
    async def _import_runtime_stack(self) -> None:
        """Name every module this replica cannot import, in its log, at startup."""
        missing = []
        for name in _RUNTIME_IMPORTS:
            try:
                importlib.import_module(name)
            except Exception as e:
                missing.append(f"{name} ({type(e).__name__}: {e})")
        if missing:
            raise RuntimeError(
                "PlantSeg runtime dependencies are not importable in this replica's "
                "environment: " + "; ".join(missing)
            )

    async def store_status(self, max_age_s: float = 60.0) -> Dict[str, Any]:
        """Whether this replica can write the run store, asked again when stale."""
        import training

        if time.time() - self._store["checked_at"] > max_age_s:
            try:
                root = await asyncio.to_thread(training.assert_sessions_root_writable)
                ok, detail = True, f"the run store at {root} accepts writes"
            except Exception as exc:
                ok, detail = False, str(exc)
            self._store = {
                "writable": ok,
                "detail": detail,
                "checked_at": time.time(),
            }
        return self._store_view()

    def _store_view(self) -> Dict[str, Any]:
        at = self._store["checked_at"]
        return {**self._store, "age_s": round(time.time() - at, 1) if at else None}

    async def ping(self) -> Dict[str, Any]:
        return {
            "status": "ok",
            "loaded_checkpoint": self._loaded_key,
            "gpu_busy": self._gpu_lock.locked(),
            "uptime": time.time() - self.start_time,
            # The cached verdict: the entry asks inside a 2 s timeout.
            "store": self._store_view(),
        }

    async def gpu_memory_info(self) -> Dict[str, Any]:
        if self._gpu_mem_cached is None:
            import training

            self._gpu_mem_cached = await asyncio.to_thread(training.detect_gpu_memory)
        return self._gpu_mem_cached

    @staticmethod
    def _device() -> str:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"

    def _release_model(self) -> None:
        import torch

        self._net = self._loaded_key = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _segment(
        self,
        volume: Any,
        model_type: str,
        checkpoint: Optional[str],
        options: Dict[str, Any],
    ) -> np.ndarray:
        import plantseg3d

        volume = plantseg3d.as_volume(volume)
        weights = checkpoint or plantseg3d.published_weights(model_type)
        if weights is None:
            raise ValueError(
                f"{model_type} has random weights and segments nothing before it is "
                "trained. Pass the session_id of a finished training run"
            )
        if self._loaded_key != weights:
            self._release_model()
            self._net = plantseg3d.build_network(weights)
            self._loaded_key = weights
        boundaries = plantseg3d.predict_boundaries(
            self._net.eval(), volume, device=self._device()
        )
        post = options.get("postprocessing") or {}
        known = {k: post[k] for k in ("method", "beta", "threshold") if k in post}
        if options.get("min_size") is not None:
            known["min_size"] = options["min_size"]
        return plantseg3d.segment(boundaries, **known).astype(np.int32)

    async def auto_segment(
        self,
        images: List[Any],
        model_type: str,
        generate_kwargs: Optional[Dict[str, Any]] = None,
        checkpoint: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Cell labels for each volume."""
        results = []
        async with self._gpu_lock:
            for image in images:
                labels = np.ascontiguousarray(
                    await asyncio.to_thread(
                        self._segment,
                        image,
                        model_type,
                        checkpoint,
                        generate_kwargs or {},
                    )
                )
                results.append(
                    {
                        "output": {
                            "_rtype": "ndarray",
                            "_rvalue": labels.tobytes(),
                            "_rshape": list(labels.shape),
                            "_rdtype": labels.dtype.name,
                        }
                    }
                )
        return results

    async def export_bioimageio(
        self, session_id: str, request: Dict[str, Any], export_id: str
    ) -> Dict[str, Any]:
        import trainers

        raise trainers.TrainingRequestRefused(
            "a PlantSeg run cannot be exported as a BioImage.IO model yet. Segment "
            "with it through infer(session_id=...).",
            code=trainers.RefusalCode.FEATURE_UNSUPPORTED,
        )

    def _run_train_subprocess(self, session_id: str):
        import training

        folder = Path(__file__).parent
        return training.run_cancellable_subprocess(
            [sys.executable, str(folder / "train_worker_plantseg.py"), session_id],
            session_id,
            cwd=str(folder),
            env={
                k: v
                for k, v in os.environ.items()
                if "TOKEN" not in k.upper() and "SECRET" not in k.upper()
            },
        )

    async def train(
        self, session_id: str, model_type: str, params: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Train in a subprocess under the GPU lock. The subprocess writes how the run
        ended; what it could not write is recorded here."""
        import plantseg3d
        import training
        import training_switch

        # Both asked here as well as at the entry: a Ray handle can reach this runtime
        # directly, and the replica that writes is this one.
        training_switch.check(training_switch.env_allows_training(), None)
        store = await self.store_status(max_age_s=0)
        if store["writable"] is False:
            raise RuntimeError(
                "This GPU runtime cannot write the training-run store, so the run was "
                f"not started: {store['detail']}"
            )
        if not params.get("checkpoint_path"):
            # Downloaded before the lock: no GPU waits for a download.
            await asyncio.to_thread(plantseg3d.published_weights, model_type)
        async with self._gpu_lock:
            await asyncio.to_thread(self._release_model)
            training.write_status(
                session_id,
                status="TRAINING",
                start_time=time.time(),
                n_epochs=params.get("n_epochs"),
                device=self._device(),
            )
            rc, tail, stopped = await asyncio.to_thread(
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
        elif training.read_status(session_id).get("status") not in (
            "COMPLETED",
            "FAILED",
            "STOPPED",
        ):
            training.write_status(
                session_id,
                status="FAILED",
                message=f"training subprocess exited rc={rc}: {tail}",
                end_time=time.time(),
                terminated_by="supervisor",
            )
        return {"session_id": session_id, "returncode": rc}
