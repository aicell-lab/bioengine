"""μSAM fine-tuning subprocess.

Launched by ``RuntimeApp.train`` as ``python train_worker.py <session_id>`` so
training runs in a child process — the OS reclaims all training VRAM when it
exits, keeping the runtime replica's serving state clean. Reads the materialized
data paths + hyperparameters from the session dir (written by the entry), runs
``micro_sam.training.train_sam`` -- with the AIS decoder unless the run's
trainer (microsam-interactive) set ``with_segmentation_decoder: false`` -- and
writes the terminal status. Runs in the runtime's pip env (micro-sam / torch-em installed).
"""

import sys
import threading
import time
import traceback

import training

# Objects smaller than this many pixels are dropped from a crop's labels by
# default_sam_loader's label transform, and they must also be ignored by the
# sampler that accepts the crop. The two use ONE value on purpose: a sampler
# that counts an object the transform then deletes accepts a crop that reaches
# train_sam with no foreground, and micro_sam raises
# "No foreground objects were found" on it.
SAM_MIN_OBJECT_SIZE = 25


def make_sampler():
    """The crop sampler for both loaders: accept a crop only if it holds at least
    ONE real object of SAM_MIN_OBJECT_SIZE pixels or more.

    torch_em's MinInstanceSampler counts ``np.unique(y)``, and the background
    label 0 is one of those values. So ``min_num_instances=1`` — what this worker
    used to pass — is met by a background-only crop and rejects nothing, and the
    first empty crop crashed training. ``exclude_ids=[0]`` takes background out
    of the count, so 1 now means one object. (micro_sam's own default,
    ``MinInstanceSampler(2, min_size=25)``, gets the same effect by counting
    background as one of the two whenever a crop has any, which it nearly
    always does; excluding it says what is meant.)
    """
    from torch_em.data import MinInstanceSampler

    return MinInstanceSampler(
        min_num_instances=1, exclude_ids=[0], min_size=SAM_MIN_OBJECT_SIZE
    )


def _epochs_completed(session_id: str):
    """Actual epochs done, from torch_em's per-epoch ``latest.pt``. train_sam has
    no per-epoch callback, but ``DefaultTrainer`` rewrites latest.pt after every
    epoch storing ``epoch`` (incremented *after* the save), so the count is
    ``epoch + 1``. mmap so only the pickle header is read, not the ~GB tensors.
    None until the first epoch's checkpoint exists.
    """
    import torch

    # Must be latest.pt, not best.pt: best.pt's ``epoch`` is best_epoch (where the
    # best metric landed), a plausible smaller number that would silently undercount.
    p = training.session_dir(session_id) / "checkpoints" / session_id / "latest.pt"
    if not p.exists():
        return None
    try:
        ep = torch.load(p, map_location="cpu", mmap=True, weights_only=False)["epoch"]
        return int(ep) + 1
    except Exception:
        return None


def _heartbeat(session_id: str, stop: threading.Event, interval: float = 60.0) -> None:
    """Refresh status.json's ``updated_at`` while train_sam runs, so a long epoch
    doesn't trip the stale-window check (get_status marks TRAINING → STOPPED after
    STATUS_STALE_SECONDS of no update). Also persists n_epochs_completed so a
    killed child still leaves its last-known count. Carries no ``status``: a
    field-only write lands even under a sticky terminal record, so ``updated_at``
    keeps advancing while a bystander's premature terminal is standing — a live
    orphan stays visibly live instead of reading as dead. train_sam has no
    per-step callback here.
    """
    while not stop.wait(interval):
        n = _epochs_completed(session_id)
        extra = (
            {"n_epochs_completed": n, "n_epochs_completed_basis": "measured"}
            if n is not None
            else {}
        )
        training.write_status_best_effort(session_id, **extra)


def main(session_id: str) -> None:
    import torch
    from micro_sam.training import default_sam_loader, train_sam

    p = training.read_training_params(session_id)
    sdir = training.session_dir(session_id)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    patch = tuple(p["patch_shape"])
    # Set by the trainer spec (trainers.py). microsam-interactive trains the
    # prompt head only -- no AIS decoder -- under its own public model type,
    # which micro-SAM knows as `runtime_model_type`. A run written before
    # these fields existed trained the decoder, so that stays the default.
    with_decoder = bool(p.get("with_segmentation_decoder", True))
    sam_model_type = p.get("runtime_model_type") or p["model_type"]

    training.write_status(session_id, status="TRAINING", message="training started")
    stop = threading.Event()
    heartbeat = threading.Thread(
        target=_heartbeat, args=(session_id, stop), daemon=True
    )
    heartbeat.start()

    common = dict(
        raw_key=None,
        label_key=None,
        patch_shape=patch,
        with_segmentation_decoder=with_decoder,
        batch_size=p["batch_size"],
        sampler=make_sampler(),
        # The label transform's size filter — kept equal to the sampler's.
        min_size=SAM_MIN_OBJECT_SIZE,
        num_workers=p.get("num_workers", 0),
    )
    try:
        train_loader = default_sam_loader(
            raw_paths=p["train_images"],
            label_paths=p["train_labels"],
            is_train=True,
            shuffle=True,
            n_samples=p.get("n_samples"),
            **common,
        )
        val_loader = default_sam_loader(
            raw_paths=p["val_images"],
            label_paths=p["val_labels"],
            is_train=False,
            shuffle=False,
            **common,
        )
        train_sam(
            name=session_id,
            model_type=sam_model_type,
            train_loader=train_loader,
            val_loader=val_loader,
            n_epochs=p["n_epochs"],
            n_objects_per_batch=p.get("n_objects_per_batch", 8),
            with_segmentation_decoder=with_decoder,
            save_root=str(sdir),
            device=device,
            lr=p["learning_rate"],
            checkpoint_path=p.get("checkpoint_path"),
        )
        stop.set()
        ok = training.checkpoint_path(session_id).exists()
        training.write_status(
            session_id,
            status="COMPLETED" if ok else "FAILED",
            message=(
                "checkpoint saved"
                if ok
                else "training finished but no checkpoint was produced"
            ),
            end_time=time.time(),
            terminated_by="child",
            n_epochs_completed=_epochs_completed(session_id),
            n_epochs_completed_basis="measured",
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
