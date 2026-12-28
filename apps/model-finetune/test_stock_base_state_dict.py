"""A stock-initialised deposit must be able to measure itself against the stock base.

``prepare_contribution``'s ``else`` branch — the one taken by a session that has no
``init_checkpoint.pt``, i.e. every first-time contributor who fine-tuned straight from
stock cellpose — calls ``self._base_state_dict(model_type)``. That method was never
defined on ``CellposeRuntime``: ``git log -S'def _base_state_dict'`` over
``apps/model-finetune/runtime_cellpose.py`` returns nothing, so the call shipped
unresolvable from the commit that introduced it. Every such deposit raised
``AttributeError`` before it reached the upload.

**Why no existing suite saw it.** Every suite that drives this path installs its own
``_base_state_dict`` onto the runtime INSTANCE before calling — ``test_contribute_under_soup_sem.py``'s
``runtime`` fixture does exactly that, because what it asserts is the semaphore around
the allocating region, not who supplies the dict. A per-instance attribute resolves
whether or not the class defines one, so those arms pass identically on a tree where the
method does not exist. That is not a flaw in them; it is why the gap needs an arm that
refuses to stub the symbol under test.

So the arms here split in two. One group reads the CLASS (the method must be resolvable
on it, with the signature the call site and the ``prepare_contribution`` docstring both
assume). The other drives the real ``prepare_contribution`` with NO per-instance stub, so
the only way the branch can complete is for the class to supply the method.

**These tests run with torch stubbed, and that is deliberate** — ``test-suite.yml`` runs
``pytest apps/model-finetune`` inside ``bioengine-worker``, where torch is not installed,
so a module-level ``import torch`` or an ``importorskip`` would make this whole file skip
in CI and leave the gap unguarded a second time. The stub installation is imported from
``test_contribute_under_soup_sem`` rather than copied: its ordering (real ``pool`` and
``training`` imported BEFORE any fake lands in ``sys.modules``) is load-bearing and is
documented there, and a second divergent copy of it is how that constraint gets lost.
"""

from __future__ import annotations

import asyncio
import inspect
import sys
import types
from pathlib import Path
from typing import Any, Dict, List

import pytest

from test_contribute_under_soup_sem import _install_stubs, _load_runtime_module

# What the runtime's resident-model fields hold before a deposit, so an arm can
# assert they are STILL holding it afterwards. A deposit must not evict the
# resident model: this path holds only `_soup_sem`, while every mutator of those
# fields holds `_gpu_lock`.
RESIDENT = object()
RESIDENT_KEY = "finetuned:/sessions/other/models/cp.pt"


class _DeviceTensor:
    """Enough of a tensor to record which device it claims to be on.

    Constructed on ``"cuda"`` on purpose: that is what ``net.state_dict()`` returns on a
    GPU replica, and it is what makes the CPU arm below able to fail.
    """

    def __init__(self, value: float, device: str = "cuda") -> None:
        self._v = value
        self.device = device

    def detach(self) -> "_DeviceTensor":
        return self

    def cpu(self) -> "_DeviceTensor":
        return _DeviceTensor(self._v, device="cpu")

    def reshape(self, *_a):
        return [self._v]

    def __getitem__(self, _i):
        return self._v


def _net_state_dict() -> Dict[str, Any]:
    """What a CONSTRUCTED stock net hands back.

    FOUR keys, where the stubbed ``torch.load`` of the checkpoint FILE returns three.
    The difference is the discriminator: it is what lets an arm tell a fix that reads
    the constructed net from one that reads the stock checkpoint file, which carries no
    ``diam_*`` key at all and would anchor a pool to an empty non-learned map.
    """
    return {
        "encoder.weight": _DeviceTensor(1.0),
        "decoder.weight": _DeviceTensor(2.0),
        "diam_labels": _DeviceTensor(30.0),
        "diam_mean": _DeviceTensor(30.0),
    }


class _FakeNet:
    def __init__(self, sd: Dict[str, Any]) -> None:
        self._sd = sd

    def state_dict(self) -> Dict[str, Any]:
        return self._sd


class _FakeModel:
    def __init__(self, sd: Dict[str, Any]) -> None:
        self.net = _FakeNet(sd)


@pytest.fixture
def runtime_cls(tmp_path, monkeypatch):
    """The runtime CLASS, loaded under a private name with the heavy deps stubbed."""
    sdir = tmp_path / "sess"
    (sdir / "models").mkdir(parents=True)
    ckpt = sdir / "models" / "cp.pt"
    ckpt.write_bytes(b"not-really-a-checkpoint")

    _install_stubs(monkeypatch, ckpt, sdir)
    mod = _load_runtime_module()
    monkeypatch.delitem(sys.modules, "_rtc_isolated", raising=False)
    cls = getattr(mod.CellposeRuntime, "func_or_class", mod.CellposeRuntime)
    # No weights are fetched here; `test_cellpose_weights.py` covers that.
    monkeypatch.setattr(mod.cellpose_weights, "ensure", lambda name: None)

    # `cellpose` is NOT stubbed by `_install_stubs`, and it has to be here: the
    # helper constructs a model of its own, and the real `CellposeModel` would
    # go and fetch weights. The stub records the constructor's kwargs, which is
    # how the arms assert `gpu=False` and which base was asked for.
    constructed: List[Dict[str, Any]] = []

    class _Models:
        @staticmethod
        def CellposeModel(**kwargs):
            constructed.append(dict(kwargs))
            return _FakeModel(_net_state_dict())

    fake_cellpose = types.ModuleType("cellpose")
    fake_cellpose.models = _Models
    monkeypatch.setitem(sys.modules, "cellpose", fake_cellpose)

    cls._test_session_dir = sdir  # carried so a test can add init_checkpoint.pt
    cls._test_checkpoint = ckpt
    cls._test_constructed = constructed
    return cls


def _runtime(cls):
    """A no-``__init__`` runtime with ONLY what ``prepare_contribution`` touches.

    Deliberately WITHOUT a ``_base_state_dict`` attribute: supplying one here is the
    exact blindness this file exists to remove, so the method has to come off the class
    or the call cannot resolve at all.

    ``_ensure_model`` IS supplied, as a TRIPWIRE that fails rather than works. The
    first version of this fix routed the stock base through it, which rebinds
    ``self._model`` and ``self._loaded_key`` — fields every other mutator touches
    only under ``_gpu_lock``, which this path does not hold. Making it raise means a
    regression to that shape reddens every arm in this file, not just the one arm
    that names the problem.
    """
    rt = object.__new__(cls)
    rt._soup_sem = asyncio.Semaphore(1)
    rt._unwrap_sd = cls._unwrap_sd
    rt._upload_weights = lambda url, path: None
    rt._model = RESIDENT
    rt._loaded_key = RESIDENT_KEY

    def _ensure_model(checkpoint, model_type="cpsam"):
        raise AssertionError(
            "the stock base was loaded through _ensure_model, which evicts and "
            "rebinds the shared resident model. This path holds only _soup_sem, "
            "so that can land inside another task's _gpu_lock window."
        )

    rt._ensure_model = _ensure_model
    assert "_base_state_dict" not in vars(rt), "the arm must not stub what it tests"
    return rt


def test_the_class_itself_defines_the_stock_base_helper(runtime_cls):
    """The helper is on the CLASS, which is what a per-instance stub cannot fake.

    ``hasattr(instance, ...)`` is satisfied by any suite that assigns the attribute, so
    this reads ``vars(cls)``: delete the method again and this fails by name, while every
    existing stubbing suite keeps passing.
    """
    assert "_base_state_dict" in vars(runtime_cls), (
        "`prepare_contribution`'s stock branch calls self._base_state_dict(...); the "
        "class must define it, not just whatever instance a test built"
    )
    assert callable(vars(runtime_cls)["_base_state_dict"])


def test_the_helper_takes_the_model_type_the_call_site_passes(runtime_cls):
    """The coupling ``prepare_contribution``'s docstring asserts, pinned.

    That docstring says ``model_type`` "defaults to the same ``cpsam`` as
    ``_base_state_dict`` so an older caller that omits it is unchanged". A helper that
    took no ``model_type``, or defaulted it differently, would silently measure a cpdino
    deposit against a cpsam base — a wrong number, not a crash.
    """
    sig = inspect.signature(runtime_cls._base_state_dict)
    assert "model_type" in sig.parameters
    assert sig.parameters["model_type"].default == "cpsam"


@pytest.mark.asyncio
async def test_a_stock_initialised_deposit_runs_to_completion(runtime_cls):
    """The stock path completes AND records its measurement -- the arm that is RED
    before the fix.

    No ``_base_state_dict`` on the instance, a session with no ``init_checkpoint.pt``:
    the branch can only complete if the class supplies the method. Before the fix this
    raises ``AttributeError: 'CellposeRuntime' object has no attribute
    '_base_state_dict'``, which is the production failure verbatim.

    The three field assertions matter too: the path must not pass by skipping the
    measurement it exists to take. A fix that caught the AttributeError and left
    ``l2_from_base`` null would satisfy "runs to completion" and fail here.
    """
    rt = _runtime(runtime_cls)
    assert not (
        runtime_cls._test_session_dir / "init_checkpoint.pt"
    ).exists(), "this arm requires the stock-initialised branch"

    info = await asyncio.wait_for(
        rt.prepare_contribution("sess", "https://example.invalid/put"), timeout=30
    )

    assert info["l2_from_base"] is not None, "the drift field is still null"
    assert info["l2_from_base_basis"] == "stock"
    assert info["base_commitment"] is not None
    built = runtime_cls._test_constructed
    assert len(built) == 1, f"expected one stock-base construction, got {built}"
    assert built[0].get("pretrained_model") == "cpsam_v2", built[0]
    # As a training starts from it: the distance must not hold a rounding.
    assert built[0].get("use_bfloat16") is False, built[0]


@pytest.mark.asyncio
async def test_the_stock_base_comes_from_the_constructed_net_not_the_checkpoint_file(
    runtime_cls,
):
    """Which source the helper reads, asserted by a key count the two cannot share.

    The stubbed ``torch.load`` returns a THREE-key dict (standing in for the stock
    checkpoint file, which was measured to be a bare net dict with no ``diam_*`` key);
    the stubbed net returns FOUR. ``base_commitment`` is built from whichever dict the
    helper handed back, and the stub records its length, so the count says which one it
    was. A fix that reached for ``torch.load`` of the stock file would pass every other
    arm in this file and fail this one.
    """
    rt = _runtime(runtime_cls)

    info = await asyncio.wait_for(
        rt.prepare_contribution("sess", "https://example.invalid/put"), timeout=30
    )

    assert info["base_commitment"]["key_count"] == len(_net_state_dict()), (
        "the base commitment was built from the checkpoint file, not the constructed "
        "net, so the pool's non-learned values would be empty"
    )


def test_the_stock_dict_comes_back_on_the_cpu(runtime_cls):
    """A GPU replica's net hands back CUDA tensors; the caller's other dict is CPU.

    ``pool.state_dict_l2_from_base`` subtracts the two elementwise and torch refuses
    that across devices, so returning ``net.state_dict()`` unchanged raises on exactly
    the replicas this app runs on — and on no CPU-only development box, which is how it
    would reach production. Asserted directly on the helper rather than through
    ``prepare_contribution``, because the stubbed ``pool`` there cannot refuse a device
    mismatch the real one would.
    """
    rt = _runtime(runtime_cls)

    stock = runtime_cls._base_state_dict(rt, "cpsam")

    assert set(stock) == set(_net_state_dict())
    off_device = sorted(k for k, v in stock.items() if v.device != "cpu")
    assert not off_device, f"these came back on the accelerator: {off_device}"


@pytest.mark.asyncio
async def test_a_session_with_its_own_base_checkpoint_never_loads_the_stock_base(
    runtime_cls,
):
    """Discrimination control: the ``if`` branch must not be routed through the helper.

    A session that recorded ``init_checkpoint.pt`` has a real base to measure against,
    and the call-site comment is explicit that it must stay on ``torch.load``: a
    fine-tuned base carries a learned ``diam_labels`` that a constructed net would
    replace with the stock value. Without this arm, a "fix" that called the helper in
    both branches would pass everything above while silently rewriting the fine-tuned
    base's diameter.
    """
    (runtime_cls._test_session_dir / "init_checkpoint.pt").write_bytes(b"a-real-base")
    rt = _runtime(runtime_cls)

    info = await asyncio.wait_for(
        rt.prepare_contribution("sess", "https://example.invalid/put"), timeout=30
    )

    built = runtime_cls._test_constructed
    assert built == [], f"the stock base was loaded on the session-init branch: {built}"
    assert info["l2_from_base_basis"] == "session_init"


def test_the_stock_base_does_not_touch_the_shared_resident_model(runtime_cls):
    """GPU DISCIPLINE, and the arm that is RED against the first version of this fix.

    ``_ensure_model`` evicts and rebinds ``self._model`` and ``self._loaded_key``.
    Every other caller of that pair holds ``_gpu_lock``; the deposit path holds only
    ``_soup_sem``, so routing the stock base through it lets a deposit mutate the
    resident model inside a window another task took the GPU lock to protect —
    measured, with a deposit running straight through while the lock was held
    elsewhere rather than waiting for it.

    Two things follow from reading the callers rather than running a worker.
    ``training`` holds ``_gpu_lock`` across its whole subprocess right after
    ``_release_model``, so a deposit in that window leaves a cpsam model resident on
    cuda beside the training process. And against ``auto_segment``'s worker thread
    the release can land between ``_segment``'s key check and its ``return
    self._model``.

    What this asserts is the fix's actual shape: a model of its own, on the CPU, and
    the shared fields untouched. ``_ensure_model`` is a tripwire on the fixture, so
    the regression also reddens every other arm — this one is what NAMES it.
    """
    rt = _runtime(runtime_cls)

    stock = runtime_cls._base_state_dict(rt, "cpsam")

    assert set(stock) == set(_net_state_dict()), "the helper returned the wrong dict"
    assert rt._model is RESIDENT, "the deposit evicted the resident model"
    assert rt._loaded_key == RESIDENT_KEY, "the deposit rebound the resident key"

    built = runtime_cls._test_constructed
    assert len(built) == 1, f"expected exactly one throwaway model, got {built}"
    assert built[0].get("gpu") is False, (
        f"the stock base was built on the accelerator: {built[0]!r}. A deposit must "
        "not claim GPU memory a training run was holding the lock to keep free."
    )


def test_this_file_does_not_need_real_torch():
    """The condition the module docstring claims, asserted instead of assumed.

    Reintroducing a module-level ``import torch`` or an ``importorskip`` would make this
    file skip in the CI image, where torch is absent — and a skipped file reports no
    failures, so the gap would reopen silently. The check is here so the regression is
    visible in the file that caused it.
    """
    import ast

    tree = ast.parse(Path(__file__).read_text())

    # Parsed rather than grepped: this docstring NAMES `importorskip`, so a substring
    # search over the file matches the warning against itself and the arm can never be
    # green. The AST sees calls, not prose.
    skips = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "importorskip"
    ]
    assert not skips, f"importorskip on line(s) {[n.lineno for n in skips]}"

    top_level = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            top_level += [a.name.split(".")[0] for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_level.append(node.module.split(".")[0])
    assert "torch" not in top_level, f"module-level imports: {sorted(set(top_level))}"
