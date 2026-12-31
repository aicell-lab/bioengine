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
    lora.save_both(net, str(tmp_path / "lora.pt"), "cpsam")
    _learn(net)
    want = net(X)
    net.save_model(str(tmp_path / "model"))

    ordinary = torch.load(tmp_path / "model", weights_only=True)
    assert list(ordinary) == names, "an ordinary file, also in the order of its names"
    plain.load_state_dict(ordinary)
    assert torch.allclose(plain(X), want, atol=1e-5)
    assert not torch.allclose(_net()(X), want, atol=1e-2), "the test sees a difference"

    small = torch.load(tmp_path / "lora.pt", weights_only=True)
    assert small["trained_from"] == "cpsam" and small["rank"] == 32
    again = _net()
    lora.add_to(again)
    done = again.load_state_dict(small["weights"], strict=False)
    assert not done.unexpected_keys and torch.allclose(again(X), want, atol=1e-6)

    lora.take_in(net)
    assert list(net.state_dict()) == names and torch.allclose(net(X), want, atol=1e-5)
    net.save_model(str(tmp_path / "later"))
    assert list(torch.load(tmp_path / "later", weights_only=True)) == names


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


def test_a_lora_run_is_not_taken_into_a_community_yet(monkeypatch):
    import asyncio

    import entry

    cls = getattr(entry.EntryApp, "func_or_class", entry.EntryApp)
    params = {"model_type": "cpsam", "method": "lora"}
    monkeypatch.setattr(training, "read_training_params", lambda session_id: params)
    with pytest.raises(ValueError, match="has not been tested"):
        asyncio.run(
            cls._contribute(object.__new__(cls), "s", "w/p", "t", None, None, {})
        )
