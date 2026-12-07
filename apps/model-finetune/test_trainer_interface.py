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

import asyncio
import io
import json
import pathlib
import re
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
    "model_type, trainer", [("vit_b_lm", "microsam"), ("cpsam", "cellpose")]
)
async def test_each_BUILT_IN_trains_through_prepare_data_and_train(
    stage_spy, monkeypatch, model_type, trainer
):
    entry, cls, inst = _builtin_app()
    # The built-ins' prepare_data stage is the shared pair layout; its own
    # behaviour is covered elsewhere and needs tifffile, which this image lacks.
    laid_out = []

    def _materialize(sid, train, val, val_fraction, patch_shape):
        laid_out.append((sid, len(train), patch_shape))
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
    assert laid_out == [(sid, 1, (16, 16))]
    composed = inst.runtime if trainer == "microsam" else inst.cellpose_runtime
    other = inst.cellpose_runtime if trainer == "microsam" else inst.runtime
    assert composed.calls == [("train", model_type)]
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
    assert reg.names() == ["microsam", "cellpose"]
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
        return {"train_images": [f"toy://{session_id}/0"], "train_labels": ["l0"]}

    async def train(self, session_id, model_type, params):
        """Starts the job and returns; the outcome comes from `status`."""
        self.calls.append("train")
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
        return self.jobs.get(session_id, {"status": "TRAINING"})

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
