"""PlantSeg 3D training subprocess, started by ``PlantSegRuntime.train`` as
``python train_worker_plantseg.py <session_id>``.

Reads the volumes and parameters the entry wrote, trains with ``plantseg3d.train`` and
writes the outcome to the run's status record, with the GPU memory and the time the
training took."""

import sys
import threading
import time
import traceback

import plantseg3d
import training


def _heartbeat(session_id: str, stop: threading.Event, interval: float = 60.0) -> None:
    """Keep a long epoch from reading as a dead run."""
    while not stop.wait(interval):
        training.write_status_best_effort(session_id)


def main(session_id: str) -> None:
    import torch

    p = training.read_training_params(session_id)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    stop = threading.Event()
    threading.Thread(target=_heartbeat, args=(session_id, stop), daemon=True).start()
    epochs = []

    def on_epoch(entry) -> None:
        # The app counts epochs from 0.
        epochs.append({**entry, "epoch": entry["epoch"] - 1})
        training.write_status_best_effort(
            session_id,
            epochs=epochs,
            last_reported_epoch=len(epochs) - 1,
            n_epochs_completed=len(epochs),
            n_epochs_completed_basis="measured",
        )

    try:
        training.write_status(
            session_id,
            status="TRAINING",
            message="training started",
            epochs=[],
            last_reported_epoch=None,
            epoch_report_cadence="every epoch",
            n_epochs=p["n_epochs"],
        )
        weights = p.get("checkpoint_path") or plantseg3d.published_weights(
            p["model_type"]
        )
        torch.manual_seed(int(p.get("seed") or 0))  # the random weights of "scratch"
        net = plantseg3d.build_network(weights)
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        began = time.time()
        result = plantseg3d.train(
            net,
            p["train_images"],
            p["val_images"],
            training.checkpoint_path(session_id),
            n_epochs=p["n_epochs"],
            iterations_per_epoch=p.get("n_samples"),
            learning_rate=p["learning_rate"],
            patch=p["patch_shape"],
            batch_size=p["batch_size"],
            device=device,
            seed=int(p.get("seed") or 0),
            on_epoch=on_epoch,
        )
        seconds = time.time() - began
        stop.set()
        training.write_status(
            session_id,
            status="COMPLETED",
            message=(
                "checkpoint saved"
                if result["best_epoch"]
                else "training did not lower the loss on the validation volumes; "
                "the checkpoint holds the weights from before the training"
            ),
            end_time=time.time(),
            terminated_by="child",
            n_epochs_completed=len(epochs),
            n_epochs_completed_basis="measured",
            training_seconds=round(seconds, 1),
            **{
                k: p[k]
                for k in (
                    "patch_shape",
                    "brightness_basis",
                    "n_train_patches_left_out",
                    "n_val_patches_left_out",
                    "validation_repeats_training",
                )
                if k in p
            },
            peak_gpu_memory_mb=(
                round(torch.cuda.max_memory_reserved() / 2**20)
                if device == "cuda"
                else None
            ),
            **{k: v for k, v in result.items() if k != "history"},
        )
    except Exception as e:
        stop.set()
        training.write_status(
            session_id,
            status="FAILED",
            message=str(e)[:800],
            traceback=traceback.format_exc()[-2500:],
            end_time=time.time(),
            terminated_by="child",
        )
        raise


if __name__ == "__main__":
    main(sys.argv[1])
