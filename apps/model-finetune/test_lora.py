"""LoRA for Cellpose-SAM. On the real weights the first numbers and the merged file were
compared with the code of the graded comparison: no difference. Here a small net of the
same shape, so that it stays so."""

from __future__ import annotations

import sys
import types

import numpy as np
import pytest

import training

torch = pytest.importorskip("torch")


def _net():
    """What of Cellpose-SAM the code touches, 2 blocks of 8 numbers."""
    from torch import nn

    class Attention(nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv, self.proj = nn.Linear(8, 24), nn.Linear(24, 8)

        def forward(self, x):
            return x + self.proj(torch.relu(self.qkv(x)))

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm, self.attn = nn.LayerNorm(8), Attention()

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Module()
            self.encoder.blocks = nn.ModuleList(Block() for _ in range(2))
            self.encoder.neck = nn.Linear(8, 8)
            self.out = nn.Linear(8, 3)
            self.diam_labels = nn.Parameter(torch.tensor([30.0]), requires_grad=False)

        def forward(self, x):
            for block in self.encoder.blocks:
                x = block.attn(block.norm(x))
            return self.out(self.encoder.neck(x))

        def save_model(self, path):
            torch.save(self.state_dict(), path)

    torch.manual_seed(0)
    return Net()


def _learn(net):
    with torch.no_grad():
        for p in net.parameters():
            if p.requires_grad:
                p.add_(torch.randn_like(p) * 0.1)


X = torch.linspace(-1, 1, 40).reshape(5, 8)


def test_it_begins_as_the_untouched_model_and_trains_only_the_small_part():
    import lora

    net = _net()
    before, state = net(X), {k: v.clone() for k, v in net.state_dict().items()}
    n = lora.add_to(net)
    assert torch.equal(net(X), before)
    trained = {k for k, p in net.named_parameters() if p.requires_grad}
    small = {
        f"encoder.blocks.{i}.attn.{layer}.{part}"
        for i in (0, 1)
        for layer in ("qkv", "proj")
        for part in "AB"
    }
    outputs = {
        "encoder.neck.weight",
        "encoder.neck.bias",
        "out.weight",
        "out.bias",
    }
    assert trained == small | outputs
    assert n == 4 * 32 * (8 + 24) + 8 * 9 + 3 * 9
    _learn(net)
    for key, value in lora.ordinary_state(net).items():
        kept = ".norm." in key or key.endswith(("qkv.bias", "proj.bias"))
        assert torch.equal(value, state[key]) is (kept or key == "diam_labels"), key


def test_the_seed_decides_the_first_numbers():
    import lora

    def first(seed):
        net = _net()
        lora.add_to(net, seed)
        return net.encoder.blocks[0].attn.qkv.A.detach().clone()

    assert torch.equal(first(3), first(3)) and not torch.equal(first(3), first(4))
    assert torch.equal(first(None), first(0))


def test_BOTH_files_and_the_net_afterwards_give_the_same_result(tmp_path):
    import lora

    net, plain = _net(), _net()
    names = list(plain.state_dict())
    lora.add_to(net)
    lora.save_both(net, str(tmp_path / "lora.pt"), {"name": "it", "sha256": "0"})
    _learn(net)
    want = net(X)
    net.save_model(str(tmp_path / "model"))

    ordinary = torch.load(tmp_path / "model", weights_only=True)
    assert list(ordinary) == names, "an ordinary file, also in the order of its names"
    plain.load_state_dict(ordinary)
    assert torch.allclose(plain(X), want, atol=1e-5)
    assert not torch.allclose(_net()(X), want, atol=1e-2), "the test sees a difference"

    small = torch.load(tmp_path / "lora.pt", weights_only=True)
    assert small["trained_from"]["name"] == "it" and small["rank"] == 32
    again = _net()
    lora.add_to(again)
    done = again.load_state_dict(small["weights"], strict=False)
    assert not done.unexpected_keys and torch.allclose(again(X), want, atol=1e-6)

    lora.take_in(net)
    assert list(net.state_dict()) == names and torch.allclose(net(X), want, atol=1e-5)
    net.save_model(str(tmp_path / "later"))
    assert list(torch.load(tmp_path / "later", weights_only=True)) == names


def _train(monkeypatch, tmp_path, **params):
    """The training program itself; of Cellpose only the training step is replaced."""
    from pathlib import Path

    import train_worker_cellpose as worker

    monkeypatch.setenv("HOME", str(tmp_path))
    stock = tmp_path / "cpsam_v2"
    stock.write_bytes(b"the stock model")
    net = _net()
    net.dtype = torch.float32
    models = types.ModuleType("cellpose.models")
    models.CellposeModel = lambda pretrained_model, **k: types.SimpleNamespace(
        net=net,
        pretrained_model=(
            str(stock) if pretrained_model == "cpsam_v2" else pretrained_model
        ),
    )
    train = types.ModuleType("cellpose.train")

    def train_seg(net, **k):
        _learn(net)
        out = Path(k["save_path"]) / "models" / "model"
        out.parent.mkdir(parents=True, exist_ok=True)
        net.save_model(str(out))
        return str(out), np.ones(k["n_epochs"]), np.ones(k["n_epochs"])

    train.train_seg = train_seg
    cellpose = types.ModuleType("cellpose")
    cellpose.models, cellpose.train = models, train
    monkeypatch.setitem(sys.modules, "cellpose", cellpose)
    monkeypatch.setitem(sys.modules, "cellpose.models", models)
    monkeypatch.setitem(sys.modules, "cellpose.train", train)
    monkeypatch.setattr("cellpose_weights.ensure", lambda name: None)
    session = training.new_session_id()
    training.write_status(session, status="PREPARING", backend="cellpose")
    training.write_training_params(
        session,
        {
            "model_type": "cpsam",
            "n_epochs": 5,
            "learning_rate": 3e-4,
            "train_images": ["a"],
            "train_labels": ["a"],
            "val_images": [],
            "val_labels": [],
            "method": "lora",
            **params,
        },
    )
    worker.main(session)
    assert training.read_status(session)["status"] == "COMPLETED"
    return training.checkpoint_path(session)


@pytest.mark.parametrize("earlier", [False, True])
def test_the_small_file_names_what_it_BELONGS_to(monkeypatch, tmp_path, earlier):
    """After another start than Cellpose-SAM it once said "cpsam" all the same. Added to
    that, it gives another model, and nothing says so."""
    import hashlib

    given, more = b"the stock model", {}
    if earlier:
        given = b"an earlier training"
        (tmp_path / "earlier.pt").write_bytes(given)
        more = dict(
            checkpoint_path=str(tmp_path / "earlier.pt"), resume_session_id="run-a"
        )
    made = _train(monkeypatch, tmp_path, **more)
    small = torch.load(made.with_name("lora.pt"), weights_only=True)
    assert small["trained_from"]["sha256"] == hashlib.sha256(given).hexdigest()
    want = "the training run-a" if earlier else "Cellpose-SAM (cpsam_v2)"
    assert small["trained_from"]["name"] == want
    assert list(torch.load(made, weights_only=True)) == list(_net().state_dict())


@pytest.mark.parametrize(
    "params, name",
    [
        ({"checkpoint_path": "x", "init_checkpoint": "https://a/b?key"}, "was given"),
        (
            {
                "checkpoint_path": "x",
                "pool_provenance": {
                    "pool_artifact_id": "w/p",
                    "community_version": "v2",
                },
            },
            "w/p v2",
        ),
    ],
)
def test_other_starts_have_a_name_too(tmp_path, params, name):
    import lora

    (tmp_path / "f").write_bytes(b"x")
    start = lora.start_of(params, str(tmp_path / "f"))["name"]
    assert name in start and "key" not in start


def test_an_export_holds_the_small_file_only_if_CELLPOSE_SAM_is_enough_for_it(tmp_path):
    from export_worker_cellpose import _small_file

    session, package = tmp_path / "models", tmp_path / "package"
    session.mkdir()
    package.mkdir()
    checkpoint = session / "model"
    assert _small_file(checkpoint, {}, package) == [], "a training of all weights"
    (session / "lora.pt").write_bytes(b"small")
    resumed = {"checkpoint_path": "x", "resume_session_id": "run-a"}
    assert _small_file(checkpoint, resumed, package) == []
    assert not list(package.iterdir())
    assert _small_file(checkpoint, {}, package) == [{"source": "lora.pt"}]
    assert (package / "lora.pt").read_bytes() == b"small"


# ── what may be asked for ───────────────────────────────────────────────────────────


def test_the_usual_way_is_left_alone():
    for rate in (1e-5, 0.2):
        assert training.method_and_rate("full", rate, "vit_b") == rate


@pytest.mark.parametrize("rate", [1e-5, 3e-4])
def test_lora_sets_its_own_rate(rate):
    assert training.method_and_rate("lora", rate, "cpsam") == 3e-4


@pytest.mark.parametrize(
    "ask, word",
    [
        (("lora", 1e-3, "cpsam"), "one tested learning rate"),
        (("lora", 1e-5, "cpdino"), "only there for Cellpose-SAM"),
        (("lora", 1e-5, "vit_b_lm"), "only there for Cellpose-SAM"),
        (("lara", 1e-5, "cpsam"), "one of full, lora"),
    ],
)
def test_what_was_not_tested_is_refused(ask, word):
    with pytest.raises(ValueError, match=word):
        training.method_and_rate(*ask)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "ask, word",
    [
        ({"learning_rate": 1e-3}, "one tested learning rate"),
        ({"model_type": "cpdino"}, "only there for Cellpose-SAM"),
        ({}, None),
    ],
)
async def test_start_training_says_it_BEFORE_there_is_a_run(monkeypatch, ask, word):
    """The refusal once reached the caller as "'method' is not a listed feature"."""
    from test_run_owner_recorded import _capture_preparing_write, _Stop

    start, app, seen = _capture_preparing_write(monkeypatch)
    ask = {"model_type": "cpsam", "method": "lora", **ask}
    with pytest.raises(ValueError if word else _Stop, match=word):
        await start(app, train_images=["a.tif"], train_labels=["b.tif"], **ask)
    assert seen.get("method") == (None if word else "lora")


# ── a model that finds nothing ──────────────────────────────────────────────────────


@pytest.fixture
def images(monkeypatch):
    """``cellpose.io.imread`` reads from a dictionary."""
    files = {}
    io = types.ModuleType("cellpose.io")
    io.imread = lambda path: files[path]
    cellpose = types.ModuleType("cellpose")
    cellpose.io = io
    monkeypatch.setitem(sys.modules, "cellpose", cellpose)
    monkeypatch.setitem(sys.modules, "cellpose.io", io)
    for i, n in enumerate((0, 2, 5, 1, 3)):
        files[f"x{i}"] = np.full((4, 4), i)
        files[f"y{i}"] = np.arange(16).reshape(4, 4).clip(0, n)
    return [f"x{i}" for i in range(5)], [f"y{i}" for i in range(5)]


def _model(found):
    seen = []

    def evaluate(imgs, batch_size, **k):
        assert batch_size == 1, "no more of the card than the training needed"
        seen.extend(int(i[0, 0]) for i in imgs)
        return [np.full((4, 4), found) for _ in imgs], None, None

    return types.SimpleNamespace(eval=evaluate, seen=seen)


def test_a_model_that_finds_NOTHING_is_said(images):
    from train_worker_cellpose import finds_nothing

    model = _model(0)
    said = finds_nothing(model, *images)
    assert "finds nothing in 3 of its own training images" in said
    assert "10 objects" in said and "Do not use it" in said
    assert sorted(model.seen) == [1, 2, 4], "the images with the most objects"
    assert finds_nothing(_model(7), *images) is None


def test_images_without_objects_say_nothing_about_the_model(images):
    from train_worker_cellpose import finds_nothing

    assert finds_nothing(_model(0), images[0][:1], images[1][:1]) is None
    assert finds_nothing(_model(0), [], []) is None


# ── communities ─────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("params", [{"method": "lora"}, {"after_lora": True}])
def test_a_lora_run_is_not_taken_into_a_community_yet(monkeypatch, params):
    import asyncio

    import entry

    cls = getattr(entry.EntryApp, "func_or_class", entry.EntryApp)
    params = {"model_type": "cpsam", "method": "full", **params}
    monkeypatch.setattr(training, "read_training_params", lambda session_id: params)
    with pytest.raises(ValueError, match="has not been tested"):
        asyncio.run(
            cls._contribute(object.__new__(cls), "s", "w/p", "t", None, None, {})
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "earlier, after",
    [({"method": "lora"}, True), ({"after_lora": True}, True), ({}, False)],
)
async def test_a_run_that_GOES_ON_from_a_lora_run_carries_that_with_it(
    monkeypatch, earlier, after
):
    """Its own method is "full", and so it once came into a community."""
    from test_training_length import _start

    monkeypatch.setattr(training, "read_training_params", lambda session_id: earlier)
    monkeypatch.setattr(training, "require_caller_may_resume_run", lambda *a, **k: None)
    monkeypatch.setattr(training, "read_status", lambda session_id: {})
    _, params = await _start(monkeypatch, model_type="cpsam", resume_session_id="run-a")
    assert params["method"] == "full" and params["after_lora"] is after


def test_the_chain_of_runs_is_followed_as_well(monkeypatch):
    import entry

    runs = {
        "a": {"method": "lora"},
        "b": {"method": "full", "resume_session_id": "a"},
        "c": {"method": "full", "resume_session_id": "b"},
        "x": {"method": "full", "resume_session_id": "gone"},
        "y": {"method": "full", "resume_session_id": "y"},
    }
    monkeypatch.setattr(training, "read_training_params", lambda i: runs[i])
    assert [entry._used_lora(runs[i]) for i in "abcxy"] == [True] * 3 + [False] * 2


def test_the_run_configuration_names_the_method_where_it_is_not_the_usual_one():
    assert training.config_for_display({"method": "lora"}) == {"method": "lora"}
    assert training.config_for_display({"method": "full"}) == {}
