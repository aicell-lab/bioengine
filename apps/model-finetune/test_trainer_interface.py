"""The trainer interface (``trainers.py``) and how ``entry.py`` reaches it.

What these pin:

1. No trainer-choosing branch is left in ``entry.py`` or ``training.py``: the
   registry is the only way a model type reaches a trainer.
2. micro-SAM and Cellpose-SAM are REGISTERED built-ins, reached through the
   four stages rather than beside them.
3. A trainer the app has never heard of -- a toy that lives in THIS file, which
   the app never imports -- is registered by deployment configuration alone and
   driven through all four stages via the app's public methods.
4. The allow-list refuses a registered trainer that is not on it, by name.
5. Service resolution tells two pods on ONE Ray cluster (allowed) from two pods
   on TWO clusters (refused), on the head address.
"""

import types
import asyncio
import io
import json
import pathlib
import re
import sys
import time
import zipfile

import numpy as np
import pytest

import trainers
import training

HERE = pathlib.Path(__file__).parent


def _entry():
    import entry

    return entry, entry.EntryApp.func_or_class


@pytest.fixture(autouse=True)
def _sessions(tmp_path, monkeypatch):
    # The export records lie under the home folder.
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(training, "sessions_root", lambda: tmp_path / "sessions")
    monkeypatch.delenv(trainers.ENV_TRAINERS, raising=False)
    monkeypatch.delenv(trainers.ENV_ALLOWLIST, raising=False)
    yield


# ── 1. no backend branch is left ─────────────────────────────────────────────

# A two-valued "cellpose or else micro-SAM" decision, in each spelling the app
# used before the interface existed.
_BRANCH = re.compile(
    r"""(==|!=)\s*["'](cellpose|microsam)["']"""
    r"""|\bCELLPOSE_MODEL_TYPES\b"""
    r"""|["']cpsam["']\s+if\b"""
    r"""|self\.(runtime|cellpose_runtime)\.\w+\("""
)


def test_the_branch_pattern_CATCHES_the_shapes_it_is_for():
    """The control: a scan that matches nothing reports a clean tree."""
    for line in (
        'backend = "cellpose" if model_type in CELLPOSE_MODEL_TYPES else "microsam"',
        'if training.session_backend(session_id) == "cellpose":',
        'if training.session_backend(session_id) != "cellpose":',
        'probe = "cpsam" if backend == "cellpose" else None',
        "return await self.runtime.encode(image=image)",
        "await self.cellpose_runtime.train(session_id=s)",
    ):
        assert _BRANCH.search(line), line


@pytest.mark.parametrize("name", ["entry.py", "training.py"])
def test_NO_trainer_choosing_branch_remains(name):
    src = (HERE / name).read_text()
    hits = [
        f"{i}: {line.strip()}"
        for i, line in enumerate(src.splitlines(), 1)
        if _BRANCH.search(line)
    ]
    assert not hits, f"{name} still chooses a trainer by branch:\n" + "\n".join(hits)


def test_the_serving_schema_still_lists_exactly_the_built_in_model_types():
    entry, _ = _entry()
    assert entry.ModelType.__args__ == trainers.BUILTIN_MODEL_TYPES
    assert trainers.BUILTIN_MODEL_TYPES == (
        "vit_l_lm",
        "vit_b_lm",
        "vit_t_lm",
        "vit_l_em_organelles",
        "vit_b_em_organelles",
        "vit_t_em_organelles",
        "vit_b",
        "vit_l",
        "vit_h",
        "cpsam",
        "cpdino",
        "cpdino-vitb",
        "vit_l_lm-interactive",
        "vit_b_lm-interactive",
        "vit_t_lm-interactive",
        "vit_l_em_organelles-interactive",
        "vit_b_em_organelles-interactive",
        "vit_t_em_organelles-interactive",
        "vit_b-interactive",
        "vit_l-interactive",
        "vit_h-interactive",
    )


# ── 2. the built-ins are reached through the interface ───────────────────────


class _FakeRuntime:
    """A composed runtime handle: records every call it receives."""

    def __init__(self, name):
        self.name = name
        self.calls = []

    async def ping(self):
        return {"ok": True}

    async def store_status(self, *a, **k):
        return {"writable": True}

    async def gpu_memory_info(self):
        return {"available": True, "total_mb": 80000, "device_name": "fake"}

    async def train(self, **kw):
        self.calls.append(("train", kw["model_type"]))
        training.write_status(kw["session_id"], status="COMPLETED")

    async def auto_segment(self, **kw):
        self.calls.append(("auto_segment", kw["model_type"], kw.get("checkpoint")))
        return {"masks": self.name}

    async def export_bioimageio(self, **kw):
        self.calls.append(("export_bioimageio", kw["session_id"]))
        return {"package_dir": "/x", "zip": "/x.zip", "zip_size": 1, "files": []}

    async def encode(self, **kw):
        self.calls.append(("encode", kw["model_type"]))
        return {"model_type": kw["model_type"]}

    async def base_checkpoint_status(self, model_type):
        self.calls.append(("base_checkpoint_status", model_type))
        return {"model_type": model_type, "parts": []}


@pytest.fixture
def stage_spy(monkeypatch):
    """Records every BuiltinTrainer stage call, then runs the real one."""
    seen = []
    for stage in trainers.STAGES:
        real = getattr(trainers.BuiltinTrainer, stage)

        def wrap(real=real, stage=stage):
            async def spy(self, **kw):
                seen.append((self.name, stage))
                return await real(self, **kw)

            return spy

        monkeypatch.setattr(trainers.BuiltinTrainer, stage, wrap())
    return seen


def _builtin_app():
    entry, cls = _entry()
    inst = cls.__new__(cls)
    inst._enabled_backends = {"microsam", "cellpose"}
    inst.runtime = _FakeRuntime("microsam")
    inst.cellpose_runtime = _FakeRuntime("cellpose")
    inst._training_sem = asyncio.Semaphore(1)
    inst._training_tasks = {}
    return entry, cls, inst


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model_type, trainer",
    [
        ("vit_b_lm", "microsam"),
        ("cpsam", "cellpose"),
        ("vit_b_lm-interactive", "microsam-interactive"),
    ],
)
async def test_each_BUILT_IN_trains_through_prepare_data_and_train(
    stage_spy, monkeypatch, model_type, trainer
):
    entry, cls, inst = _builtin_app()
    # The built-ins' prepare_data stage is the shared pair layout; its own
    # behaviour is covered elsewhere and needs tifffile, which this image lacks.
    laid_out = []

    def _materialize(sid, train, val, val_fraction, patch_shape, one_or_three_channels):
        laid_out.append((sid, len(train), patch_shape, one_or_three_channels))
        return {
            "patch_shape": patch_shape,
            "train_images": ["i"],
            "train_labels": ["l"],
            "val_images": [],
            "val_labels": [],
        }

    monkeypatch.setattr(training, "materialize_pairs", _materialize)
    sid = training.new_session_id()
    training.write_status(
        sid, status="PREPARING", backend=trainer, model_type=model_type
    )
    img = np.zeros((32, 32), np.uint8)
    lbl = np.zeros((32, 32), np.uint16)
    lbl[4:12, 4:12] = 1
    await cls._run_training(
        inst,
        sid,
        model_type,
        [img],
        [lbl],
        [img],
        [lbl],
        {"model_type": model_type, "val_fraction": 0.2, "patch_shape": (16, 16)},
    )
    assert training.read_status(sid)["status"] == "COMPLETED", training.read_status(sid)
    assert stage_spy == [(trainer, "prepare_data"), (trainer, "train")]
    on_microsam = trainer.startswith("microsam")
    # Only micro-SAM is limited to 1 or 3 channels.
    assert laid_out == [(sid, 1, (16, 16), on_microsam)]
    composed = inst.runtime if on_microsam else inst.cellpose_runtime
    other = inst.cellpose_runtime if on_microsam else inst.runtime
    # The runtime is asked in its own model type: the interactive trainer's
    # "-interactive" names exist only in front of it.
    assert composed.calls == [("train", model_type.replace("-interactive", ""))]
    assert other.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model_type, trainer", [("vit_b_lm", "microsam"), ("cpdino", "cellpose")]
)
async def test_each_BUILT_IN_evaluates_and_exports_through_the_interface(
    stage_spy, monkeypatch, model_type, trainer
):
    entry, cls, inst = _builtin_app()
    sid = training.new_session_id()
    training.write_status(
        sid, status="COMPLETED", backend=trainer, model_type=model_type
    )
    training.write_training_params(sid, {"model_type": model_type, "diam_mean": 17.0})
    ckpt = training.checkpoint_path(sid)
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    ckpt.write_bytes(b"w")

    out = await cls.infer(
        inst,
        input_arrays=[np.zeros((8, 8), np.uint8)],
        embeddings=None,
        model_type="vit_l_lm",
        min_size=None,
        session_id=sid,
        model_id=None,
        model_token=None,
        postprocessing=None,
    )
    assert out == {"masks": trainer}
    composed = inst.runtime if trainer == "microsam" else inst.cellpose_runtime
    # cellpose serves the model type the session trained; micro-sam the caller's.
    served = model_type if trainer == "cellpose" else "vit_l_lm"
    assert composed.calls == [("auto_segment", served, str(ckpt))]

    inst._s3 = _FakeS3()
    inst._put_file = _ok_put
    inst._get_download_url = _dl
    await cls._run_export(inst, "e1", sid, {"name": "m"})
    assert ("export_bioimageio", sid) in composed.calls
    assert stage_spy == [(trainer, "evaluate"), (trainer, "export")]


def test_the_registry_holds_the_built_ins_as_registered_trainers():
    reg = trainers.build_registry(
        handles={}, enabled={"microsam", "cellpose"}, environ={}
    )
    assert reg.names() == ["microsam", "cellpose", "microsam-interactive"]
    assert all(isinstance(t, trainers.BuiltinTrainer) for t in reg.trainers())
    assert reg.for_model_type("cpsam").name == "cellpose"
    assert reg.for_model_type("vit_h").name == "microsam"
    assert reg.for_model_type(None).name == trainers.DEFAULT_TRAINER
    with pytest.raises(trainers.UnknownModelType, match="no registered trainer owns"):
        reg.for_model_type("nonexistent")


def test_checkpoint_location_is_the_trainer_specs_answer(monkeypatch):
    sid = training.new_session_id()
    for backend, rel in (
        ("cellpose", "models/model"),
        ("microsam", f"checkpoints/{sid}/best.pt"),
    ):
        monkeypatch.setattr(
            training, "session_backend", lambda s, status=None, b=backend: b
        )
        assert str(training.checkpoint_path(sid)).endswith(rel)
    # A trainer with no local checkpoint (external) never reports one present.
    monkeypatch.setattr(training, "session_backend", lambda s, status=None: "elsewhere")
    assert not training.checkpoint_path(sid).exists()


# ── 3. a trainer the app has never heard of ──────────────────────────────────


class ToyTrainer:
    """A third trainer, written only against the interface. It lives in this
    test module, which the app never imports; it is reached exactly as a
    stranger's trainer app would be -- named in MODEL_FINETUNE_TRAINERS and
    found on Hypha."""

    def __init__(self, head="ray://head-a:10001", finish_at_once=True):
        self.head = head
        self.calls = []
        self.data = {}
        # session_id -> status answer. A job "finishes" when the test says so,
        # which is what lets a test hold a run open past the stale window.
        self.jobs = {}
        self.finish_at_once = finish_at_once
        self.reachable = True
        self.stopped = []

    async def describe(self):
        return {"head_address": self.head, "name": "toy"}

    async def prepare_data(self, session_id, train, val, params):
        self.calls.append("prepare_data")
        self.data[session_id] = [np.asarray(img).shape for img, _ in train]
        return {
            "train_images": [f"toy://{session_id}/0"],
            "train_labels": ["l0"],
            # The trainer's own key: must reach `train` (README), and must
            # NOT override what the app or the caller set.
            "toy_stats": {"mean": 0.5},
            "n_epochs": 999,
        }

    async def train(self, session_id, model_type, params):
        """Starts the job and returns; the outcome comes from `status`."""
        self.calls.append("train")
        self.train_params = params
        assert params["train_images"] == [f"toy://{session_id}/0"]
        self.jobs[session_id] = {"status": "TRAINING", "n_epochs_completed": 0}
        if self.finish_at_once:
            self.finish(session_id)
        return {"started": True}

    def finish(self, session_id):
        self.jobs[session_id] = {
            "status": "COMPLETED",
            "checkpoint": f"toy-ckpt:{session_id}",
        }

    async def status(self, session_id):
        if not self.reachable:
            raise ConnectionError("trainer unreachable")
        # What the README asks of a trainer that does not know the session
        # (its pod was replaced, its job table lost): say so. Answering
        # TRAINING here would keep a dead run alive for ever.
        return self.jobs.get(session_id, {"status": "UNKNOWN"})

    async def stop(self, session_id):
        self.stopped.append(session_id)
        self.jobs[session_id] = {"status": "STOPPED"}

    async def evaluate(self, images, model_type, checkpoint, generate_kwargs):
        self.calls.append("evaluate")
        return [
            {"masks": np.ones_like(np.asarray(images[0])), "checkpoint": checkpoint}
        ]

    async def export(self, session_id, request, checkpoint):
        self.calls.append("export")
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("rdf.yaml", f"name: {request['name']}\n")
            zf.writestr("weights.bin", checkpoint or "")
        return {"zip_bytes": buf.getvalue()}


class FakeServer:
    """Just the two Hypha calls resolution uses."""

    def __init__(self, services):
        self.services = services  # id -> service object

    async def list_services(self, workspace):
        return [{"id": sid} for sid in self.services if sid.startswith(workspace + "/")]

    async def get_service(self, sid):
        return self.services[sid]


class _FakeS3:
    async def put_file(self, file_path, ttl):
        return f"https://up/{file_path}"


class _Resp:
    def raise_for_status(self):
        return None


async def _ok_put(url, path, timeout=None):
    return _Resp()


async def _dl(fp):
    return f"https://dl/{fp}"


TOY_CONFIG = json.dumps(
    [{"name": "toy", "service": "lab-ws/toy-trainer", "model_types": ["toy-unet"]}]
)

START_KWARGS = dict(
    val_images=None,
    val_labels=None,
    n_epochs=1,
    n_objects_per_batch=8,
    patch_size=16,
    diam_mean=30.0,
    train_tile_size=None,
    batch_size=1,
    learning_rate=1e-5,
    val_fraction=0.2,
    n_samples=None,
    resume_session_id=None,
    dataset_artifact_id=None,
    init_checkpoint=None,
    init_from_pool=None,
    init_from_pool_version=None,
    pool_token=None,
    metrics=None,
    label="",
    context={"user": {"id": "u1", "is_anonymous": False}},
)


def _toy_app(monkeypatch, allow="microsam,cellpose,toy", toy=None):
    monkeypatch.setattr(trainers.RemoteTrainer, "POLL_S", 0.01)
    monkeypatch.setenv(trainers.ENV_TRAINERS, TOY_CONFIG)
    if allow is not None:
        monkeypatch.setenv(trainers.ENV_ALLOWLIST, allow)
    toy = toy or ToyTrainer()
    entry, cls = _entry()
    inst = cls.__new__(cls)
    inst._enabled_backends = {"microsam", "cellpose"}
    inst._hypha = FakeServer({"lab-ws/pod-123:toy-trainer": toy})
    inst._training_sem = asyncio.Semaphore(1)
    inst._training_tasks = {}
    return cls, inst, toy


@pytest.mark.asyncio
async def test_a_TOY_THIRD_TRAINER_runs_all_four_stages_with_no_edit_to_entry(
    monkeypatch,
):
    cls, inst, toy = _toy_app(monkeypatch)
    img = np.zeros((24, 24), np.uint8)

    st = await cls.start_training(
        inst,
        train_images=[img],
        train_labels=[np.ones((24, 24), np.uint16)],
        model_type="toy-unet",
        **START_KWARGS,
    )
    sid = st["session_id"]
    task = inst._training_tasks.get(sid)
    if task is not None:
        await task
    for _ in range(50):
        if training.read_status(sid).get("status") == "COMPLETED":
            break
        await asyncio.sleep(0.01)
    status = training.get_status(sid)
    assert status["status"] == "COMPLETED", status
    assert status["checkpoint_available"] is True
    assert training.read_status(sid)["backend"] == "toy"
    assert toy.data[sid] == [(24, 24)]

    out = await cls.infer(
        inst,
        input_arrays=[img],
        embeddings=None,
        model_type="vit_l_lm",
        min_size=None,
        session_id=sid,
        model_id=None,
        model_token=None,
        postprocessing=None,
    )
    assert out[0]["checkpoint"] == f"toy-ckpt:{sid}"

    inst._s3, inst._put_file, inst._get_download_url = _FakeS3(), _ok_put, _dl
    training.write_export("ex1", status="PENDING")
    await cls._run_export(inst, "ex1", sid, {"name": "toy model"})
    rec = training.read_export("ex1")
    assert rec["status"] == "READY", rec
    assert sorted(rec["files"]) == ["rdf.yaml", "weights.bin"]

    assert toy.calls == ["prepare_data", "train", "evaluate", "export"]
    # By construction, and asserted: the app's own source never names it.
    for name in ("entry.py", "training.py", "trainers.py"):
        assert "toy" not in (HERE / name).read_text().lower(), name


@pytest.mark.asyncio
async def test_the_toy_is_OFFERED_by_capabilities_when_allow_listed(monkeypatch):
    cls, inst, _ = _toy_app(monkeypatch)
    inst.declared_gpu_memory_mb = 80000
    inst.declared_gpu_device = "declared"
    caps = await cls.get_training_capabilities(inst)
    toy = [m for m in caps["models"] if m["model_type"] == "toy-unet"]
    assert toy and toy[0]["backend"] == "toy" and toy[0]["trainable"] is True, toy
    assert {
        "name": "toy",
        "builtin": False,
        "enabled": True,
        "allowlisted": True,
        "model_types": ["toy-unet"],
    } in caps["trainers"]


# ── 4. the allow-list ────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_a_trainer_NOT_ON_THE_ALLOW_LIST_is_refused_by_name(monkeypatch):
    cls, inst, toy = _toy_app(monkeypatch, allow=None)  # unset: built-ins only
    with pytest.raises(trainers.TrainerNotAllowed) as exc:
        await cls.start_training(
            inst,
            train_images=[np.zeros((8, 8))],
            train_labels=[np.zeros((8, 8))],
            model_type="toy-unet",
            **START_KWARGS,
        )
    msg = str(exc.value)
    assert "'toy'" in msg and "not allow-listed" in msg, msg
    assert trainers.ENV_ALLOWLIST in msg
    assert toy.calls == [], "a refused trainer was called anyway"
    root = training.sessions_root()
    assert not root.exists() or not any(root.iterdir()), "a refused run left a session"


@pytest.mark.asyncio
async def test_the_allow_list_greys_out_the_trainer_in_capabilities(monkeypatch):
    cls, inst, _ = _toy_app(monkeypatch, allow="toy")  # built-ins NOT listed
    inst.declared_gpu_memory_mb = 80000
    inst.declared_gpu_device = "declared"
    caps = await cls.get_training_capabilities(inst)
    by_type = {m["model_type"]: m for m in caps["models"]}
    assert by_type["toy-unet"]["trainable"] is True
    assert by_type["cpsam"]["trainable"] is False
    assert "'cellpose' is not allow-listed" in by_type["cpsam"]["reason"]


def test_allowlist_parsing():
    assert trainers.parse_allowlist(None) == frozenset(trainers.BUILTIN_NAMES)
    assert trainers.parse_allowlist("") == frozenset(trainers.BUILTIN_NAMES)
    assert trainers.parse_allowlist("*") is None
    assert trainers.parse_allowlist(" toy , cellpose ") == frozenset(
        {"toy", "cellpose"}
    )


# ── 5. service resolution ────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_two_pods_on_ONE_cluster_resolve():
    a, b = ToyTrainer("ray://head-a:10001"), ToyTrainer("ray://head-a:10001")
    server = FakeServer(
        {"lab-ws/pod-old:toy-trainer": a, "lab-ws/pod-new:toy-trainer": b}
    )
    svc = await trainers.resolve_trainer_service(
        server, "lab-ws/toy-trainer", trainer="toy"
    )
    assert svc in (a, b)


@pytest.mark.asyncio
async def test_two_pods_on_TWO_clusters_are_REFUSED():
    a, b = ToyTrainer("ray://head-a:10001"), ToyTrainer("ray://head-b:10001")
    server = FakeServer({"lab-ws/pod-1:toy-trainer": a, "lab-ws/pod-2:toy-trainer": b})
    with pytest.raises(trainers.TrainerResolutionError, match="DIFFERENT Ray clusters"):
        await trainers.resolve_trainer_service(
            server, "lab-ws/toy-trainer", trainer="toy"
        )


@pytest.mark.asyncio
async def test_several_matches_WITHOUT_a_head_address_are_refused():
    a, b = ToyTrainer("ray://head-a:10001"), ToyTrainer(None)
    server = FakeServer({"lab-ws/pod-1:toy-trainer": a, "lab-ws/pod-2:toy-trainer": b})
    with pytest.raises(trainers.TrainerResolutionError, match="head address"):
        await trainers.resolve_trainer_service(server, "lab-ws/toy-trainer")


@pytest.mark.asyncio
async def test_resolution_matches_by_application_not_by_stored_id():
    toy = ToyTrainer()
    server = FakeServer(
        {
            "lab-ws/pod-9:toy-trainer": toy,
            "lab-ws/pod-9:toy-trainer-v2": ToyTrainer("ray://elsewhere"),
            "other-ws/pod-9:toy-trainer": ToyTrainer("ray://elsewhere"),
        }
    )
    assert await trainers.resolve_trainer_service(server, "lab-ws/toy-trainer") is toy
    with pytest.raises(trainers.TrainerResolutionError, match="no service"):
        await trainers.resolve_trainer_service(server, "lab-ws/absent")


@pytest.mark.parametrize(
    "item, match",
    [
        (
            {
                "name": "toy",
                "service": "lab-ws/pod-1:toy-trainer",
                "model_types": ["t"],
            },
            "full service id",
        ),
        (
            {"name": "cellpose", "service": "w/a", "model_types": ["t"]},
            "already registered",
        ),
        ({"name": "toy", "service": "w/a", "model_types": ["cpsam"]}, "already owned"),
        ({"name": "toy", "service": "w/a", "model_types": []}, "non-empty"),
        ({"name": "Toy!", "service": "w/a", "model_types": ["t"]}, "identifier"),
    ],
)
def test_bad_trainer_configuration_is_REFUSED(item, match):
    with pytest.raises(trainers.TrainerConfigError, match=match):
        trainers.parse_external(json.dumps([item]))


# ── 6. refusal codes reach a CALLER, and capabilities report them first ──────


class _NoConnection:
    """Enough of a connection for hypha-rpc's RPC to encode and decode."""

    manager_id = None

    def on_message(self, handler):
        pass

    def on_connected(self, handler):
        pass

    def on_disconnected(self, handler):
        pass

    async def emit_message(self, data):
        pass

    async def disconnect(self, reason=None):
        pass


async def _as_a_caller_sees_it(coro):
    """Run *coro* the way a Hypha service method runs, and return the error
    the CALLER receives. The wrapping is the two lines hypha-rpc's
    ``RPC._wrap`` applies to a raising method (``format_traceback`` of the
    server-side traceback); the wire encoding and the caller-side decoding are
    hypha-rpc's own ``_encode`` / ``_decode``, so a code lost at the boundary
    is lost here too."""
    import traceback

    from hypha_rpc.rpc import RPC
    from hypha_rpc.utils import format_traceback

    try:
        await coro
    except Exception:
        server_side = Exception(format_traceback(traceback.format_exc()))
    else:
        raise AssertionError("the call was not refused")
    rpc = RPC(_NoConnection(), client_id="caller", workspace="ws", silent=True)
    return rpc._decode(rpc._encode(server_side))


def test_the_codes_are_ONE_enumeration_and_unlisted_codes_are_rejected():
    assert trainers.REFUSAL_CODES == {
        v for k, v in vars(trainers.RefusalCode).items() if k.isupper()
    }
    for cls in (
        trainers.UnknownModelType,
        trainers.TrainerNotAllowed,
        trainers.TrainerNotDeployed,
        trainers.TrainerUnavailable,
        trainers.TrainerResolutionError,
        trainers.TrainerConfigError,
    ):
        assert cls.default_code in trainers.REFUSAL_CODES, cls
    with pytest.raises(ValueError, match="not a listed RefusalCode"):
        trainers.TrainerRefusal("x", code="invented_here")
    # No raise site spells a code as a literal: they name RefusalCode members.
    for name in ("entry.py", "trainers.py"):
        assert not re.search(r"""code=["']""", (HERE / name).read_text()), name


@pytest.mark.asyncio
async def test_NOT_ALLOW_LISTED_reaches_the_caller_as_a_code(monkeypatch):
    cls, inst, _ = _toy_app(monkeypatch, allow=None)
    remote = await _as_a_caller_sees_it(
        cls.start_training(
            inst,
            train_images=[np.zeros((8, 8))],
            train_labels=[np.zeros((8, 8))],
            model_type="toy-unet",
            **START_KWARGS,
        )
    )
    assert type(remote).__name__ == "RemoteException"
    assert trainers.refusal_code_of(remote) == "trainer_not_allowlisted", str(remote)

    # ...and capabilities said so BEFORE any training call.
    inst.declared_gpu_memory_mb, inst.declared_gpu_device = 80000, "declared"
    caps = await cls.get_training_capabilities(inst)
    toy = next(m for m in caps["models"] if m["model_type"] == "toy-unet")
    assert toy["reason_code"] == trainers.refusal_code_of(remote)


@pytest.mark.asyncio
async def test_UNKNOWN_MODEL_TYPE_reaches_the_caller_as_a_code(monkeypatch):
    entry, cls = _entry()
    inst = cls.__new__(cls)
    remote = await _as_a_caller_sees_it(
        cls.start_training(
            inst,
            train_images=[np.zeros((8, 8))],
            train_labels=[np.zeros((8, 8))],
            model_type="no-such-model",
            **START_KWARGS,
        )
    )
    assert trainers.refusal_code_of(remote) == "unknown_model_type", str(remote)
    assert "no-such-model" in str(remote)


@pytest.mark.asyncio
async def test_a_MISSING_FEATURE_reaches_the_caller_as_a_code_and_is_listed(
    monkeypatch,
):
    entry, cls = _entry()
    inst = cls.__new__(cls)
    inst._enabled_backends = {"microsam", "cellpose"}
    remote = await _as_a_caller_sees_it(
        cls.compute_embedding(
            inst,
            inputs=np.zeros((8, 8)),
            model_type="cpsam",
            return_url=False,
            embedding_upload_url=None,
            session_id=None,
        )
    )
    assert trainers.refusal_code_of(remote) == "feature_unsupported", str(remote)
    inst.declared_gpu_memory_mb, inst.declared_gpu_device = 80000, "declared"
    caps = await cls.get_training_capabilities(inst)
    feats = {m["model_type"]: m["features"] for m in caps["models"]}
    assert "embedding" in feats["vit_b_lm"] and "embedding" not in feats["cpsam"]


@pytest.mark.asyncio
async def test_TRAINING_DISABLED_reaches_the_caller_as_a_code(monkeypatch):
    import training_switch

    entry, cls = _entry()
    inst = cls.__new__(cls)
    inst._training_enabled_arg = False
    coro = cls.start_training(
        inst, train_images=[], train_labels=[], model_type="vit_b_lm", **START_KWARGS
    )
    remote = await _as_a_caller_sees_it(coro)
    assert trainers.refusal_code_of(remote) == "training_disabled", str(remote)
    # Still the type every existing handler catches.
    with pytest.raises(training_switch.TrainingDisabled):
        await cls.start_training(
            inst,
            train_images=[],
            train_labels=[],
            model_type="vit_b_lm",
            **START_KWARGS,
        )
    inst._enabled_backends = {"microsam", "cellpose"}
    inst.declared_gpu_memory_mb, inst.declared_gpu_device = 80000, "declared"
    caps = await cls.get_training_capabilities(inst)
    assert {m["reason_code"] for m in caps["models"]} == {"training_disabled"}


def test_a_message_WITHOUT_a_code_reads_as_none():
    """The control for refusal_code_of: prose alone yields no code, and a
    bracketed word that is not a listed code is not mistaken for one."""
    assert trainers.refusal_code_of("ValueError: something went wrong") is None
    assert trainers.refusal_code_of("[refusal:made_up] x") is None


# ── 7. a remote run is a JOB: kept live while it runs, and outlives a replica ─


async def _start_toy(cls, inst):
    st = await cls.start_training(
        inst,
        train_images=[np.zeros((16, 16), np.uint8)],
        train_labels=[np.ones((16, 16), np.uint16)],
        model_type="toy-unet",
        **START_KWARGS,
    )
    sid = st["session_id"]
    for _ in range(300):
        if training.read_status(sid).get("status") == "TRAINING":
            return sid
        await asyncio.sleep(0.01)
    raise AssertionError(training.read_status(sid))


def _age_the_record(sid, seconds):
    """Make the on-disk record look `seconds` old, as a long run would."""
    path = training.session_dir(sid) / "status.json"
    rec = json.loads(path.read_text())
    rec["updated_at"] = rec["updated_at"] - seconds
    path.write_text(json.dumps(rec))


@pytest.mark.asyncio
async def test_a_LONG_remote_run_stays_TRAINING_past_the_stale_window(monkeypatch):
    """The review's probe, as a test: a remote fine-tune outlasting
    STATUS_STALE_SECONDS used to read STOPPED while it was healthy."""
    cls, inst, toy = _toy_app(monkeypatch, toy=ToyTrainer(finish_at_once=False))
    sid = await _start_toy(cls, inst)
    _age_the_record(sid, training.STATUS_STALE_SECONDS + 60)
    await asyncio.sleep(0.1)  # a few polls
    assert training.get_status(sid)["status"] == "TRAINING", training.get_status(sid)
    toy.finish(sid)
    await inst._training_tasks[sid]
    assert training.get_status(sid)["status"] == "COMPLETED"


@pytest.mark.asyncio
async def test_an_UNREACHABLE_trainer_lets_the_run_go_stale(monkeypatch):
    """The control for the test above: when nothing can confirm the run, the
    record is NOT refreshed, so the same aging reads STOPPED."""
    cls, inst, toy = _toy_app(monkeypatch, toy=ToyTrainer(finish_at_once=False))
    sid = await _start_toy(cls, inst)
    toy.reachable = False
    await asyncio.sleep(0.05)
    _age_the_record(sid, training.STATUS_STALE_SECONDS + 60)
    await asyncio.sleep(0.1)
    assert training.get_status(sid)["status"] == "STOPPED"
    inst._training_tasks[sid].cancel()


@pytest.mark.asyncio
async def test_a_FRESH_REPLICA_re_attaches_and_records_the_outcome(monkeypatch):
    """The entry task dies with its replica; the run must still get its
    COMPLETED from whichever replica comes next."""
    cls, inst, toy = _toy_app(monkeypatch, toy=ToyTrainer(finish_at_once=False))
    sid = await _start_toy(cls, inst)
    task = inst._training_tasks[sid]
    task.cancel()  # the replica going away
    with pytest.raises(asyncio.CancelledError):
        await task
    assert training.read_status(sid)["status"] == "TRAINING"  # nobody wrote it

    toy.finish(sid)
    fresh = cls.__new__(cls)
    fresh._enabled_backends = {"microsam", "cellpose"}
    fresh._hypha = inst._hypha
    fresh._training_tasks = {}
    assert await cls._reattach_remote_runs(fresh) == [sid]
    await fresh._training_tasks[sid]
    status = training.get_status(sid)
    assert status["status"] == "COMPLETED", status
    assert training.read_status(sid)["checkpoint_ref"] == f"toy-ckpt:{sid}"
    # A run that is not TRAINING, or belongs to a built-in, is left alone.
    assert await cls._reattach_remote_runs(fresh) == []


@pytest.mark.asyncio
async def test_stop_training_REACHES_the_external_trainer(monkeypatch):
    cls, inst, toy = _toy_app(monkeypatch, toy=ToyTrainer(finish_at_once=False))
    sid = await _start_toy(cls, inst)
    monkeypatch.setattr(training, "require_caller_may_mutate", lambda s, c: None)
    out = await cls.stop_training(inst, session_id=sid, context=None)
    assert toy.stopped == [sid]
    assert out["status"] == "STOPPED"


@pytest.mark.asyncio
async def test_a_trainer_that_FAILS_is_recorded_FAILED(monkeypatch):
    cls, inst, toy = _toy_app(monkeypatch, toy=ToyTrainer(finish_at_once=False))
    sid = await _start_toy(cls, inst)
    toy.jobs[sid] = {"status": "FAILED", "message": "out of memory"}
    await inst._training_tasks[sid]
    rec = training.read_status(sid)
    assert rec["status"] == "FAILED" and rec["message"] == "out of memory", rec


def test_an_allow_list_TYPO_fails_instead_of_silently_refusing():
    env = {trainers.ENV_TRAINERS: TOY_CONFIG, trainers.ENV_ALLOWLIST: "microsam,toyy"}
    with pytest.raises(trainers.TrainerConfigError, match="toyy") as exc:
        trainers.validate_config(env)
    assert exc.value.code == "trainer_config_invalid"
    trainers.validate_config({**env, trainers.ENV_ALLOWLIST: "microsam,toy"})


def test_the_refusal_quotes_the_allow_list_that_DECIDED_it(monkeypatch):
    monkeypatch.setenv(trainers.ENV_ALLOWLIST, "something,else,entirely")
    reg = trainers.build_registry(
        handles={},
        enabled=(),
        environ={trainers.ENV_TRAINERS: TOY_CONFIG, trainers.ENV_ALLOWLIST: "microsam"},
    )
    msg = reg.refusal("toy")
    assert "'microsam'" in msg and "something" not in msg, msg


# ── 8. only an explicit TRAINING keeps a remote run alive ────────────────────


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer, code",
    [
        ({}, "trainer_status_invalid"),  # a forgotten job, answered empty
        (None, "trainer_status_invalid"),
        ({"status": "SUCCEEDED"}, "trainer_status_invalid"),  # an unknown word
        ({"status": 3}, "trainer_status_invalid"),
        ({"status": "UNKNOWN"}, "trainer_lost_run"),  # the README's answer
    ],
    ids=["empty", "none", "unknown-word", "not-a-string", "unknown-session"],
)
async def test_a_status_that_is_not_TRAINING_ENDS_the_run(monkeypatch, answer, code):
    """A run held TRAINING by an answer that does not say TRAINING holds the
    slot for ever and never reaches the stale sweep, because each poll
    refreshes the record. Every answer but TRAINING / a terminal word ends it,
    and the record says why in a code."""
    cls, inst, toy = _toy_app(monkeypatch, toy=ToyTrainer(finish_at_once=False))
    sid = await _start_toy(cls, inst)
    toy.jobs[sid] = answer
    task = inst._training_tasks.get(sid)
    for _ in range(300):
        if training.read_status(sid).get("status") != "TRAINING":
            break
        await asyncio.sleep(0.01)
    rec = training.read_status(sid)
    assert rec["status"] == "FAILED", rec
    assert trainers.refusal_code_of(rec["message"]) == code, rec
    assert not rec.get("checkpoint_ref"), rec
    if task is not None:
        await asyncio.wait_for(task, 5)


@pytest.mark.asyncio
async def test_a_job_the_trainer_FORGOT_does_not_read_TRAINING(monkeypatch):
    """The review's probe for the fixture itself: the toy forgets the job (its
    pod replaced), and its default answer for an unknown session must end the
    run rather than keep it alive."""
    cls, inst, toy = _toy_app(monkeypatch, toy=ToyTrainer(finish_at_once=False))
    sid = await _start_toy(cls, inst)
    toy.jobs.pop(sid)
    for _ in range(300):
        if training.read_status(sid).get("status") != "TRAINING":
            break
        await asyncio.sleep(0.01)
    rec = training.read_status(sid)
    assert rec["status"] == "FAILED", rec
    assert trainers.refusal_code_of(rec["message"]) == "trainer_lost_run", rec


@pytest.mark.asyncio
@pytest.mark.parametrize("checkpoint", [None, "", "   ", 7], ids=repr)
async def test_COMPLETED_without_a_checkpoint_is_REFUSED(monkeypatch, checkpoint):
    """Nothing stands in for the checkpoint: the session id used to be
    substituted, so export and inference later asked the trainer for a
    checkpoint called after the session, which it never made."""
    cls, inst, toy = _toy_app(monkeypatch, toy=ToyTrainer(finish_at_once=False))
    sid = await _start_toy(cls, inst)
    toy.jobs[sid] = {"status": "COMPLETED", "checkpoint": checkpoint}
    for _ in range(300):
        if training.read_status(sid).get("status") != "TRAINING":
            break
        await asyncio.sleep(0.01)
    rec = training.read_status(sid)
    assert rec["status"] == "FAILED", rec
    assert trainers.refusal_code_of(rec["message"]) == "trainer_no_checkpoint", rec
    assert not rec.get("checkpoint_ref"), rec
    assert training.get_status(sid)["checkpoint_available"] is False


@pytest.mark.asyncio
async def test_a_REMOTE_run_does_not_take_the_local_GPU_slot(monkeypatch):
    """A remote trainer trains on its own cluster, so it neither waits for nor
    holds the local slot -- the same rule re-attach follows, which never takes
    it. With the slot held by a local run, a remote run still starts at once."""
    cls, inst, toy = _toy_app(monkeypatch, toy=ToyTrainer(finish_at_once=False))
    await inst._training_sem.acquire()  # a local run holds the GPU
    try:
        sid = await _start_toy(cls, inst)  # would read QUEUED behind the slot
        assert training.read_status(sid)["status"] == "TRAINING"
        toy.finish(sid)
        await asyncio.wait_for(inst._training_tasks[sid], 5)
        assert training.read_status(sid)["status"] == "COMPLETED"
    finally:
        inst._training_sem.release()


# ── 9. a "region" feature is not an object ───────────────────────────────────


def _square(x0, y0, x1, y1, **props):
    return {
        "type": "Feature",
        "properties": props,
        "geometry": {
            "type": "Polygon",
            "coordinates": [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]],
        },
    }


def test_a_REGION_feature_is_neither_drawn_nor_given_an_id(caplog):
    """Two objects inside one annotated region: exactly two instance ids, and
    not one pixel of the region outside them is labelled."""
    doc = {
        "type": "FeatureCollection",
        "features": [
            _square(0, 0, 40, 40, kind="region"),
            _square(4, 4, 12, 12, kind="object"),
            _square(20, 20, 30, 30),
        ],
    }
    with caplog.at_level("INFO", logger=training.__name__):
        mask = training.rasterize_geojson(doc, width=48, height=48)
    assert sorted(set(np.unique(mask).tolist()) - {0}) == [1, 2], np.unique(mask)
    region = np.zeros((48, 48), bool)
    region[0:41, 0:41] = True
    objects = mask > 0
    # Nothing of the region is labelled except where an object sits on it.
    assert not (region & ~_object_footprint(48)).__and__(objects).any()
    assert mask[36, 36] == 0 and mask[2, 2] == 0
    # A region used to be SKIPPED and counted in one log line. It is now DRAWN,
    # into the ignore mask rather than into the labels, so the count is gone and
    # what replaces it is the mask itself -- a stronger statement than the log
    # was, and the one a trainer actually reads.
    ignored = training.ignore_mask_of(mask)
    assert ignored is not None, "a payload with a region must carry an ignore mask"
    assert ignored.shape == mask.shape, (ignored.shape, mask.shape)
    # Inside the region but on no object: annotated, so NOT ignored.
    assert not ignored[2, 2] and not ignored[36, 36]
    # Outside every region and every object: nobody looked at it, so ignored.
    assert ignored[44, 44]
    # And the labels are still 0 there, which is exactly why reading the mask is
    # load-bearing: 0 alone cannot tell "background" from "never annotated".
    assert mask[44, 44] == 0


def _object_footprint(n):
    fp = np.zeros((n, n), bool)
    fp[4:13, 4:13] = True
    fp[20:31, 20:31] = True
    return fp


# sha256 of origin/main's rasterize_geojson output for _NO_REGION_DOC at 64x64,
# taken before the region skip existed (main at the commit this branch merged).
_MAIN_NO_REGION_SHA256 = (
    "da4aaf9bd2959b251cd318d16aedd5e01d421c41f8615e3a1644f96d91f4931a"
)
_NO_REGION_DOC = {
    "type": "FeatureCollection",
    "features": [
        {
            "type": "Feature",
            "properties": {"label": "cell"},
            "geometry": {
                "type": "Polygon",
                "coordinates": [[[4, 4], [20, 4], [20, 18], [4, 18], [4, 4]]],
            },
        },
        {
            "type": "Feature",
            "properties": {},
            "geometry": {
                "type": "MultiPolygon",
                "coordinates": [
                    [[[30, 30], [44, 30], [44, 40], [30, 40], [30, 30]]],
                    [[[50, 6], [60, 6], [55, 16], [50, 6]]],
                ],
            },
        },
        {
            "type": "Feature",
            "properties": {"kind": "object"},
            "geometry": {
                "type": "Polygon",
                "coordinates": [
                    [[8, 44], [26, 44], [26, 60], [8, 60], [8, 44]],
                    [[12, 48], [16, 48], [16, 52], [12, 52], [12, 48]],
                ],
            },
        },
    ],
}


def test_a_document_WITHOUT_regions_rasterizes_byte_identical_to_main():
    import hashlib

    mask = training.rasterize_geojson(_NO_REGION_DOC, width=64, height=64)
    assert (mask.dtype.str, mask.shape) == ("<u2", (64, 64))
    assert hashlib.sha256(mask.tobytes()).hexdigest() == _MAIN_NO_REGION_SHA256


# ── 10. micro-SAM split: automatic and interactive-only ──────────────────────


def test_interactive_micro_SAM_is_a_built_in_over_the_SAME_runtime():
    entry, _ = _entry()
    reg = trainers.build_registry(
        handles={"microsam": "h"}, enabled={"microsam"}, environ={}
    )
    auto, inter = reg.for_name("microsam"), reg.for_name("microsam-interactive")
    assert inter.handle == auto.handle == "h"
    assert reg.for_model_type("vit_b_lm").name == "microsam"
    assert reg.for_model_type("vit_b_lm-interactive").name == "microsam-interactive"
    assert inter.enabled and auto.enabled
    # One runtime is one GPU and one MODEL_FINETUNE_BACKENDS value, not two.
    assert entry.GPU_BACKENDS == ("microsam", "cellpose")
    assert entry._parse_backends(None) == {"microsam", "cellpose"}
    with pytest.raises(ValueError, match="microsam-interactive"):
        entry._parse_backends("microsam-interactive")
    off = trainers.build_registry(handles={}, enabled={"cellpose"}, environ={})
    assert not off.for_name("microsam-interactive").enabled
    # Only the automatic trainer segments without a prompt.
    assert auto.spec.has(trainers.FEATURE_AUTOMATIC_SEGMENTATION)
    assert not inter.spec.has(trainers.FEATURE_AUTOMATIC_SEGMENTATION)
    assert inter.spec.has(trainers.FEATURE_EMBEDDING)
    assert inter.spec.has(trainers.FEATURE_ONNX_DECODER)


def test_NONE_is_the_documented_value_for_no_built_in_runtime():
    """All four rules of ``MODEL_FINETUNE_BACKENDS``, in one place.

    Before this, a worker that trains only with external trainers had no way to
    say so: it composed, and reserved a whole GPU for, a built-in runtime it
    never used. ``","`` happened to parse to an empty set and did the job, but
    nothing documented it and the README asserted the opposite, so the
    reservation was paid on a shared cluster.

    The arms are written as a table rather than four asserts so that a change
    which fixes one rule by breaking another cannot pass: unset meaning "both"
    and ``"none"`` meaning "neither" are the two halves most easily swapped, and
    they are checked against each other here.
    """
    entry, _ = _entry()
    both = {"microsam", "cellpose"}
    assert entry.NO_BUILTIN_RUNTIME == "none", (
        "the documented spelling is part of the deployment contract; renaming it "
        "silently turns every deployment that sets it into an unknown-backend refusal"
    )
    for raw, expected, why in (
        (None, both, "unset means BOTH built-ins, not none"),
        ("", both, "empty means BOTH, not none"),
        ("   ", both, "whitespace-only means BOTH, not none"),
        ("none", set(), "the documented value composes NO built-in runtime"),
        ("NONE", set(), "it is case-insensitive like every other value here"),
        (" none ", set(), "and it is stripped like every other value here"),
        (",", set(), "the undocumented equivalent still works"),
        (",,", set(), "and so does any value that parses to nothing"),
        ("cellpose", {"cellpose"}, "naming one runtime is unaffected"),
    ):
        assert entry._parse_backends(raw) == expected, f"{raw!r}: {why}"


def test_an_EMPTY_value_and_NONE_are_not_the_same_thing():
    """The one pair a reader is most likely to conflate, asserted as a difference.

    ``""`` means both built-ins and ``"none"`` means neither — opposite ends of
    the range, one character apart in a deploy manifest. A single assertion that
    they DIFFER fails under any change that collapses them, in either direction,
    which four separate equality assertions would not: making unset mean nothing
    would leave each of those four still true of its own value.
    """
    entry, _ = _entry()
    assert entry._parse_backends("") != entry._parse_backends("none")
    assert entry._parse_backends("") == entry._parse_backends(None)
    # And the undocumented spelling is the same thing as the documented one,
    # which is the compatibility promise: a deployment already using "," keeps
    # working and gets exactly the behaviour "none" now documents.
    assert entry._parse_backends(",") == entry._parse_backends("none")


def test_NONE_mixed_with_a_runtime_is_REFUSED_rather_than_guessed():
    """ "None, except cellpose" has no meaning, so it fails the deployment.

    The alternative is worse than an error: resolving it to ``{"cellpose"}``
    composes a runtime the operator believed they had turned off, and resolving
    it to the empty set drops one they named. Both are silent.

    Order matters in the implementation and is pinned here: ``"none"`` is not a
    member of ``BUILTIN_RUNTIMES``, so if the unknown-name check ran first this
    would refuse with "unknown backend(s) ['none']" — a message that sends the
    reader looking for a typo in the one value that is correct. The match below
    is on the message, not just on the exception type.
    """
    entry, _ = _entry()
    for raw in ("none,cellpose", "cellpose,none", "none, microsam"):
        with pytest.raises(ValueError, match="cannot be combined"):
            entry._parse_backends(raw)
    # A genuinely unknown name still gets the unknown-name message, so the new
    # branch has not swallowed the old one.
    with pytest.raises(ValueError, match="unknown backend"):
        entry._parse_backends("bogus")
    # And the unknown-name message now offers the new value, since a reader who
    # guessed wrong is exactly the reader who needs to be told it exists.
    try:
        entry._parse_backends("bogus")
    except ValueError as e:
        assert "none" in str(e), "the refusal does not mention the no-built-in value"


def test_the_DISABLED_BACKEND_refusal_does_not_print_an_EMPTY_value():
    """On a no-built-in worker the refusal must say `none`, not nothing.

    The message echoes the operator's own configuration back at them, built by
    joining the enabled set. On a `none` worker that set is empty and the join
    produced `MODEL_FINETUNE_BACKENDS=`, which is the ONE spelling that means
    the opposite of what is in force: an unset or empty value composes BOTH
    built-ins. So the refusal handed the reader the exact misreading the new
    README section exists to prevent, at the moment they are debugging.

    Not a cosmetic string assertion: the failure mode is a true statement about
    the worker rendered as a false statement about the configuration.
    """
    entry, cls = _entry()
    inst = object.__new__(cls)
    inst._enabled_backends = set()

    class _Disabled:
        name = "cellpose"
        enabled = False

    import types

    monkey = types.SimpleNamespace(for_model_type=lambda mt: _Disabled())
    original = entry._trainer_registry
    entry._trainer_registry = lambda self: monkey
    try:
        with pytest.raises(trainers.TrainerNotDeployed) as exc:
            cls._runtime_for(inst, "cpsam")
    finally:
        entry._trainer_registry = original
    msg = str(exc.value)
    assert "MODEL_FINETUNE_BACKENDS=none" in msg, msg
    assert (
        "MODEL_FINETUNE_BACKENDS=;" not in msg
    ), "the refusal still renders the empty value, which reads as 'both built-ins'"
    # PARTNER: with a backend actually on, the message still names it, so the
    # fix is a substitution for the empty case and not a constant.
    inst._enabled_backends = {"microsam"}
    entry._trainer_registry = lambda self: monkey
    try:
        with pytest.raises(trainers.TrainerNotDeployed) as exc2:
            cls._runtime_for(inst, "cpsam")
    finally:
        entry._trainer_registry = original
    assert "MODEL_FINETUNE_BACKENDS=microsam" in str(exc2.value), str(exc2.value)


def test_the_BACKENDS_variable_is_DOCUMENTED_over_runtimes_not_trainer_names():
    """The refusal above is correct and was described wrongly in two places.

    ``_parse_backends`` validates against ``BUILTIN_RUNTIMES``, but its own
    docstring said "comma list over ``trainers.BUILTIN_NAMES``" — a set that
    includes ``microsam-interactive``, the one value the line two below it
    refuses. The README's backend list had the matching gap. Someone configuring
    a deployment from either text would write a value that fails the deployment,
    which is how this was found.

    So the assertion is about the TEXT, not the behaviour: the behaviour is
    pinned by the ``pytest.raises`` above, and a docstring cannot be checked by
    exercising the function. Read off disk, because the suite must hold where
    neither ML stack is installed.
    """
    from pathlib import Path

    here = Path(__file__).parent
    entry_src = (here / "entry.py").read_text()
    start = entry_src.index("def _parse_backends")
    doc = entry_src[start : entry_src.index('"""', entry_src.index('"""', start) + 3)]

    assert "BUILTIN_RUNTIMES" in doc, (
        "the _parse_backends docstring must name the set it actually validates "
        "against; BUILTIN_NAMES is a different, larger set"
    )
    # The two sets really are different, or the statement above is vacuous.
    assert set(trainers.BUILTIN_NAMES) - set(trainers.BUILTIN_RUNTIMES) == {
        "microsam-interactive"
    }

    readme = (here / "README.md").read_text()
    section = readme[readme.index("### Selecting backends") :][:3000]
    assert "RUNTIMES, not trainer names" in section, (
        "the README's backend-selection section must say these are runtimes, "
        "since naming the interactive trainer here fails the deployment"
    )
    for runtime in trainers.BUILTIN_RUNTIMES:
        assert f"`{runtime}`" in section, f"{runtime} is not named in the README"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model_type, expected",
    [
        (
            "vit_b_lm-interactive",
            {
                "model_type": "vit_b_lm-interactive",
                "runtime_model_type": "vit_b_lm",
                "with_segmentation_decoder": False,
            },
        ),
        ("vit_b_lm", {"model_type": "vit_b_lm"}),  # the shape every run had
    ],
)
async def test_an_interactive_run_tells_the_subprocess_to_skip_the_decoder(
    monkeypatch, model_type, expected
):
    entry, cls, inst = _builtin_app()
    monkeypatch.setattr(
        training,
        "materialize_pairs",
        lambda sid, t, v, f, ps, one_or_three_channels: {
            "patch_shape": ps,
            "train_images": ["i"],
            "train_labels": ["l"],
            "val_images": [],
            "val_labels": [],
        },
    )
    sid = training.new_session_id()
    training.write_status(sid, status="PREPARING", model_type=model_type)
    img = np.zeros((32, 32), np.uint8)
    await cls._run_training(
        inst,
        sid,
        model_type,
        [img],
        [img],
        [img],
        [img],
        {"model_type": model_type, "val_fraction": 0.2, "patch_shape": (16, 16)},
    )
    params = training.read_training_params(sid)
    got = {
        k: params[k]
        for k in ("model_type", "runtime_model_type", "with_segmentation_decoder")
        if k in params
    }
    assert got == expected, params


class _FakeSam:
    """micro_sam.training, recording what train_worker asks of it."""

    def __init__(self):
        self.loaders, self.trains = [], []

    def default_sam_loader(self, **kw):
        self.loaders.append(kw)
        return types.SimpleNamespace(dataset=[None])

    def train_sam(self, **kw):
        self.trains.append(kw)


@pytest.mark.parametrize(
    "extra, decoder, sam_type",
    [
        (
            {"runtime_model_type": "vit_b_lm", "with_segmentation_decoder": False},
            False,
            "vit_b_lm",
        ),
        ({}, True, "vit_b_lm-interactive"),  # a run predating the fields
    ],
    ids=["interactive", "legacy-default"],
)
def test_train_worker_reads_the_decoder_choice_from_the_run(
    monkeypatch, extra, decoder, sam_type
):
    import sys
    import types

    import train_worker

    sam = _FakeSam()
    mod = types.ModuleType("micro_sam.training")
    mod.default_sam_loader, mod.train_sam = sam.default_sam_loader, sam.train_sam
    monkeypatch.setitem(sys.modules, "micro_sam", types.ModuleType("micro_sam"))
    monkeypatch.setitem(sys.modules, "micro_sam.training", mod)
    # torch too: main() imports it for the device and the epoch count, and this
    # asserts only which flags main passes, so it must not need the GPU stack
    # (absent from an image without the runtime's requirements).
    torch = types.ModuleType("torch")
    torch.cuda = types.SimpleNamespace(is_available=lambda: False)

    def _no_load(*a, **k):
        raise FileNotFoundError("no checkpoint in this test")

    torch.load = _no_load
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(train_worker, "make_sampler", lambda: None)
    # Nothing to look at: the images of this run are names.
    monkeypatch.setattr(train_worker, "with_objects", lambda k, i, l, m: (i, l, m, 0))
    monkeypatch.setattr(train_worker, "draw_around_objects", lambda loader: None)
    sid = training.new_session_id()
    training.write_status(sid, status="TRAINING")
    training.write_training_params(
        sid,
        {
            "model_type": "vit_b_lm-interactive",
            "patch_shape": [16, 16],
            "batch_size": 1,
            "n_epochs": 1,
            "learning_rate": 1e-5,
            "train_images": ["i"],
            "train_labels": ["l"],
            "val_images": ["i"],
            "val_labels": ["l"],
            **extra,
        },
    )
    train_worker.main(sid)
    assert [l["with_segmentation_decoder"] for l in sam.loaders] == [decoder, decoder]
    (call,) = sam.trains
    assert call["with_segmentation_decoder"] is decoder
    assert call["model_type"] == sam_type


@pytest.mark.asyncio
async def test_AIS_on_an_interactive_model_type_is_REFUSED_naming_the_feature():
    entry, cls, inst = _builtin_app()
    err = await _as_a_caller_sees_it(
        cls.infer(
            inst,
            input_arrays=[np.zeros((8, 8), np.uint8)],
            embeddings=None,
            model_type="vit_b_lm-interactive",
            min_size=None,
            session_id=None,
            model_id=None,
            model_token=None,
            postprocessing=None,
        )
    )
    assert trainers.refusal_code_of(err) == "feature_unsupported", err
    assert trainers.refusal_feature_of(err) == "automatic_segmentation", err
    assert inst.runtime.calls == []


@pytest.mark.asyncio
async def test_AIS_on_an_interactive_SESSION_is_refused_whatever_type_is_named():
    """The caller names an automatic model type, but the session it serves
    trained no decoder; its own trainer decides."""
    entry, cls, inst = _builtin_app()
    sid = training.new_session_id()
    training.write_status(
        sid,
        status="COMPLETED",
        backend="microsam-interactive",
        model_type="vit_b_lm-interactive",
    )
    with pytest.raises(trainers.TrainingRequestRefused) as exc:
        await cls.infer(
            inst,
            input_arrays=[np.zeros((8, 8), np.uint8)],
            embeddings=None,
            model_type="vit_b_lm",
            min_size=None,
            session_id=sid,
            model_id=None,
            model_token=None,
            postprocessing=None,
        )
    assert exc.value.feature == trainers.FEATURE_AUTOMATIC_SEGMENTATION
    assert sid in str(exc.value)
    assert inst.runtime.calls == []


@pytest.mark.asyncio
async def test_embeddings_and_preflight_reach_the_runtime_in_its_own_model_type():
    entry, cls, inst = _builtin_app()
    trainer = cls._embedding_trainer(inst, "vit_t_lm-interactive", "compute_embedding")
    await trainer.encode(image=None, model_type="vit_t_lm-interactive", checkpoint=None)
    await trainer.base_checkpoint_status("vit_t_lm-interactive")
    assert inst.runtime.calls == [
        ("encode", "vit_t_lm"),
        ("base_checkpoint_status", "vit_t_lm"),
    ]
    assert trainer.min_training_vram_mb("vit_t_lm-interactive") == (
        training.min_training_vram_mb("vit_t_lm")
    )


def test_a_feature_refusal_without_a_listed_feature_is_rejected():
    with pytest.raises(ValueError):
        trainers.TrainingRequestRefused("x", code="feature_unsupported", feature="nope")
    assert trainers.refusal_feature_of("[refusal:feature_unsupported] x") is None


# ── 11. the run record carries prepare_data's own keys; status() is required ─


@pytest.mark.asyncio
async def test_what_prepare_data_RETURNED_reaches_train(monkeypatch):
    """The README says `train` receives what `prepare_data` returned. An
    outsider's trainer relied on exactly that and found its extra key gone."""
    cls, inst, toy = _toy_app(monkeypatch, toy=ToyTrainer(finish_at_once=False))
    sid = await _start_toy(cls, inst)
    for _ in range(300):
        if getattr(toy, "train_params", None) is not None:
            break
        await asyncio.sleep(0.01)
    assert toy.train_params["toy_stats"] == {"mean": 0.5}, toy.train_params
    # ...but it never overrides what the caller asked for.
    assert toy.train_params["n_epochs"] == START_KWARGS["n_epochs"]
    toy.finish(sid)
    await asyncio.wait_for(inst._training_tasks[sid], 5)


def test_prepared_extras_keeps_only_JSON_and_never_the_app_keys():
    entry, _ = _entry()
    out = entry._prepared_extras(
        {
            "train_images": ["x"],
            "patch_shape": [1, 1],
            "mine": [1, "a"],
            "blob": object(),
        }
    )
    assert out == {"mine": [1, "a"]}


class _NoStatusToy(ToyTrainer):
    """A trainer written against the old contract: no status() at all."""

    status = None  # what a Hypha service without the method gives getattr


@pytest.mark.asyncio
async def test_a_trainer_WITHOUT_status_is_refused_before_its_job_starts(monkeypatch):
    cls, inst, toy = _toy_app(monkeypatch, toy=_NoStatusToy(finish_at_once=False))
    st = await cls.start_training(
        inst,
        train_images=[np.zeros((16, 16), np.uint8)],
        train_labels=[np.ones((16, 16), np.uint16)],
        model_type="toy-unet",
        **START_KWARGS,
    )
    sid = st["session_id"]
    for _ in range(300):
        if training.read_status(sid).get("status") in ("FAILED", "STOPPED"):
            break
        await asyncio.sleep(0.01)
    rec = training.read_status(sid)
    assert rec["status"] == "FAILED", rec
    assert trainers.refusal_code_of(rec["message"]) == "trainer_status_invalid", rec
    assert "train" not in toy.calls, "a job was started that nobody could watch"
    assert "prepare_data" not in toy.calls, "the dataset was sent before refusing"


@pytest.mark.asyncio
async def test_status_VANISHING_mid_run_ends_it_at_once_not_after_the_stale_window(
    monkeypatch,
):
    cls, inst, toy = _toy_app(monkeypatch, toy=ToyTrainer(finish_at_once=False))
    sid = await _start_toy(cls, inst)

    toy.status = None  # redeployed without the method
    for _ in range(300):
        if training.read_status(sid).get("status") != "TRAINING":
            break
        await asyncio.sleep(0.01)
    rec = training.read_status(sid)
    assert rec["status"] == "FAILED", rec
    assert trainers.refusal_code_of(rec["message"]) == "trainer_status_invalid", rec


@pytest.mark.asyncio
async def test_a_TRANSIENT_AttributeError_while_resolving_is_retried_not_a_contract_error(
    monkeypatch,
):
    """The control for the test above: only a MISSING method is a contract
    error. A hiccup in resolution that happens to be an AttributeError (a
    closed connection's None) is an unanswered poll, retried like any other."""
    cls, inst, toy = _toy_app(monkeypatch, toy=ToyTrainer(finish_at_once=False))
    sid = await _start_toy(cls, inst)
    real = inst._hypha.list_services
    calls = {"n": 0}

    async def _hiccup(*a, **k):
        calls["n"] += 1
        if calls["n"] == 1:
            raise AttributeError("'NoneType' object has no attribute 'emit_message'")
        return await real(*a, **k)

    monkeypatch.setattr(inst._hypha, "list_services", _hiccup)
    await asyncio.sleep(0.1)  # several polls, the first one failing
    assert calls["n"] >= 2, calls
    assert training.read_status(sid)["status"] == "TRAINING", training.read_status(sid)
    toy.finish(sid)
    await asyncio.wait_for(inst._training_tasks[sid], 5)
    assert training.read_status(sid)["status"] == "COMPLETED"


@pytest.mark.parametrize(
    "status,ago,found",
    [
        ("COMPLETED", 5, True),  # the disk of this node has not noticed the file yet
        ("COMPLETED", 110, True),
        ("COMPLETED", 130, False),  # it had long enough: the file is gone
        ("COMPLETED", -110, True),  # the clock of the other node is ahead
        ("COMPLETED", -130, False),
        ("COMPLETED", None, False),
        ("COMPLETED", "soon", False),
        ("FAILED", 5, False),
        ("STOPPED", 5, False),
        ("TRAINING", None, False),
    ],
)
@pytest.mark.parametrize("backend", ["microsam", "cellpose"])
def test_a_checkpoint_this_node_does_not_SEE_yet(
    monkeypatch, tmp_path, backend, status, ago, found
):
    monkeypatch.setenv("HOME", str(tmp_path))
    _, cls = _entry()
    inst, sid = cls.__new__(cls), training.new_session_id()
    end = {}
    if ago is not None:
        end["end_time"] = time.time() - ago if isinstance(ago, int) else ago
    training.write_status(sid, status=status, backend=backend, **end)
    path = training.checkpoint_path(sid)
    assert not path.exists()
    assert training.has_checkpoint(sid, training.read_status(sid)) is found
    if ago != "soon":
        assert training.get_status(sid)["checkpoint_available"] is found
    if found:
        assert inst._session_checkpoint(sid) == str(path)
        return
    with pytest.raises(FileNotFoundError, match="No trained checkpoint"):
        inst._session_checkpoint(sid)
    # A file that is there counts, whatever the record says.
    path.parent.mkdir(parents=True)
    path.touch()
    assert inst._session_checkpoint(sid) == str(path)


def test_an_EXTERNAL_trainers_run_has_only_the_reference_it_gave(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    _, cls = _entry()
    inst, sid = cls.__new__(cls), training.new_session_id()
    training.write_status(
        sid, status="COMPLETED", backend="toy", end_time=time.time() - 5
    )
    assert not training.get_status(sid)["checkpoint_available"]
    with pytest.raises(FileNotFoundError):
        inst._session_checkpoint(sid)
    training.write_status(sid, checkpoint_ref="toy-ckpt:1")
    assert training.get_status(sid)["checkpoint_available"]
    assert inst._session_checkpoint(sid) == "toy-ckpt:1"


class _Cellpose:
    """Cellpose 4.2.1.1 as far as a path that does not exist goes: it says nothing to
    the caller and loads the published weights."""

    def __init__(self, gpu, pretrained_model, use_bfloat16=True):
        import os

        found = os.path.exists(str(pretrained_model))
        self.weights = str(pretrained_model) if found else "the published weights"
        self.net = None


@pytest.fixture
def cellpose(monkeypatch):
    import types

    package = types.ModuleType("cellpose")
    package.models = types.SimpleNamespace(CellposeModel=_Cellpose)
    package.train = types.ModuleType("cellpose.train")
    package.train.train_seg = lambda *a, **k: pytest.fail("it trained")
    monkeypatch.setitem(sys.modules, "cellpose", package)
    monkeypatch.setitem(sys.modules, "cellpose.train", package.train)
    monkeypatch.setitem(sys.modules, "cellpose.models", package.models)


def test_Cellpose_never_serves_the_STANDARD_model_as_a_runs_own(cellpose, tmp_path):
    import runtime_cellpose

    cls = runtime_cellpose.CellposeRuntime
    cls = getattr(cls, "func_or_class", cls)
    rt = cls.__new__(cls)
    rt._model = rt._loaded_key = None
    rt._device_cached = "cpu"
    path = tmp_path / "model"
    with pytest.raises(FileNotFoundError, match="not on the disk"):
        rt._ensure_model(str(path))
    assert rt._loaded_key is None, "the next call has to look again"
    path.write_bytes(b"weights")
    assert rt._ensure_model(str(path)).weights == str(path)


def test_Cellpose_does_not_RESUME_from_the_standard_model(cellpose, monkeypatch):
    import types

    import train_worker_cellpose as worker

    monkeypatch.setitem(
        sys.modules,
        "torch",
        types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False)),
    )
    sid = training.new_session_id()
    training.write_status(sid, status="TRAINING", backend="cellpose")
    training.write_training_params(
        sid,
        {
            "model_type": "cpsam",
            "n_epochs": 1,
            "learning_rate": 1e-5,
            "train_images": ["a"],
            "train_labels": ["b"],
            "val_images": [],
            "val_labels": [],
            "checkpoint_path": str(training.session_dir(sid) / "gone"),
        },
    )
    with pytest.raises(FileNotFoundError):
        worker.main(sid)
    st = training.read_status(sid)
    assert st["status"] == "FAILED" and "not on the disk" in st["message"]


@pytest.mark.asyncio
@pytest.mark.parametrize("whole", [True, False])
@pytest.mark.parametrize("stopped", [True, False])
async def test_a_KILLED_micro_SAM_training_offers_no_half_model(stopped, whole):
    """The child is gone, so the runtime has to look at what it left."""
    import asyncio
    import zipfile

    import runtime

    cls = getattr(runtime.RuntimeApp, "func_or_class", runtime.RuntimeApp)
    rt = cls.__new__(cls)
    sid = training.new_session_id()
    training.write_status(sid, status="TRAINING")

    async def store(max_age_s):
        return {}

    def killed(session_id):
        path = training.checkpoint_path(session_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(path, "w") as f:
            f.writestr("model", b"w" * 500)
        if not whole:
            path.write_bytes(path.read_bytes()[:200])
        return -9, "killed", stopped

    rt.store_status, rt._gpu_lock = store, asyncio.Lock()
    rt._release_model, rt._device = lambda: None, lambda: "cuda"
    rt._run_train_subprocess = killed
    await rt.train(sid, "vit_b_lm", {})
    status = training.get_status(sid)
    assert status["status"] == ("STOPPED" if stopped else "FAILED")
    assert status["checkpoint_available"] == whole
