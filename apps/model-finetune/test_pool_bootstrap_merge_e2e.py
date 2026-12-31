"""bootstrap a pool through the REAL `contribute`, then MERGE it.

This is the test whose absence let `d0679f8f` reach a `done` label with a dead production
path. Every pre-existing test built the base commitment itself, via the helper at
`test_soup_math.py:39`, and then handed it to `uniform_soup` — so the suite was green while
nothing in production wrote one, and a freshly created pool could not merge at all.

**That blind spot is easy to recreate, and my first version of this file did.** A test that
calls `pool.base_commitment(...)` and then `pool.empty_index(mt, sig, commitment)` passes
against the broken tree too, because `pool.py` was never the defect — `entry.py` was. So the
load-bearing arm here runs the actual `contribute` coroutine
(`entry.EntryApp.func_or_class.contribute.__get__(stub)`), lets IT bootstrap the index, reads
the `pool_index.json` bytes it PUT, and merges against that. Against the pre-fix entry the
written record carries `base_commitment: None` and the merge raises.

The remaining arms pin the merge contract itself — the base's diameter is carried rather than
averaged (the defect the base-commitment rules fix), the inventory is fail-closed, and a merge of zero members
raises rather than returning an empty checkpoint.

Synthetic tensors only: torch, no cellpose, no GPU, no pool artifact.
"""

import contextlib
import asyncio
import json
import sys
import types
from typing import Any, Dict, List, Optional, Tuple

import pytest

import pool


@pytest.fixture(autouse=True)
def _no_wait_after_the_commit(monkeypatch):
    import entry

    monkeypatch.setattr(entry, "SETTLE_S", 0.0)


torch = pytest.importorskip("torch")

MODEL_TYPE = "cpsam"
_INDEX_URL = "https://example.invalid/put/index"
_WEIGHTS_URL = "https://example.invalid/put/weights"
_METADATA_URL = "https://example.invalid/put/metadata"
_SESSION = "2026-11-14-e2e"
_DIGEST = "a" * 64

# The base's diameter is NOT the mean of the members' below, so "carried the base's value"
# and "averaged the members" give different numbers and the assertions can tell them apart.
BASE_DIAM = 30.0
M1_DIAM, M2_DIAM = 41.0, 53.0  # mean 47.0, nowhere near 30.0


def _base_state_dict() -> Dict[str, Any]:
    return {
        "encoder.weight": torch.full((4,), 1.0, dtype=torch.float32),
        "decoder.bias": torch.full((2,), 2.0, dtype=torch.float32),
        "diam_labels": torch.tensor([BASE_DIAM], dtype=torch.float32),
        "diam_mean": torch.tensor([BASE_DIAM], dtype=torch.float32),
    }


def _member(weight: float, bias: float, diam: float) -> Dict[str, Any]:
    """A contribution with EXACTLY the base's key set — the merge requires that."""
    return {
        "encoder.weight": torch.full((4,), weight, dtype=torch.float32),
        "decoder.bias": torch.full((2,), bias, dtype=torch.float32),
        "diam_labels": torch.tensor([diam], dtype=torch.float32),
        "diam_mean": torch.tensor([diam], dtype=torch.float32),
    }


_BASE_SD = _base_state_dict()
_SIG = pool.architecture_signature(_BASE_SD)
# What the real runtime now returns: a commitment it built from the base it holds.
_COMMITMENT = pool.base_commitment(_BASE_SD, source="test:e2e-init-checkpoint")


# ── the real contribute path, with its collaborators stubbed ────────────────────────


@pytest.fixture
def fake_training(monkeypatch: pytest.MonkeyPatch) -> List[str]:
    """A COMPLETED cpsam session, stubbed rather than created on disk.

    BUILT FROM THE REAL MODULE, not from an empty one, and that is the point of
    this fixture rather than an incidental detail.

    The first version wrote ``types.ModuleType("training")`` and attached three
    functions. Later a caller-authorisation guard was added to
    ``entry.contribute``; the double did not have it, and this arm — the one
    whose whole reason for existing is to drive the REAL contribute coroutine —
    died at the guard with ``AttributeError: module 'training' has no attribute
    'require_caller_may_mutate'`` before reaching a single assertion. It had been
    doing that on ``main``. A double that starts empty is a double that silently
    stops standing for its subject the moment the subject grows.

    So the namespace is copied from the real module first. Anything added to
    ``training`` from now on is present here, with its real implementation, and
    only the names overridden below are faked. If a future addition cannot run
    in this test's world it fails LOUDLY at its own call site, which is a
    different and better failure than vanishing.

    Returns the list of session ids the authorisation guard was called with, so
    the arm can assert the guard RAN rather than that it merely did not explode.
    """
    import training as _real_training

    mod = types.ModuleType("training")
    mod.__dict__.update(_real_training.__dict__)

    # Only the collaborators that would touch disk or a GPU are replaced.
    mod.get_status = lambda sid: {
        "status": "COMPLETED",
        "model_type": MODEL_TYPE,
        "n_epochs_completed": 2,
        "n_train_inputs": 5,
    }
    mod.session_backend = lambda sid: "cellpose"
    mod.read_training_params = lambda sid: {
        "model_type": MODEL_TYPE,
        "init_checkpoint": "stock",
    }

    # The guard is RECORDED, not skipped. The real one resolves the run's owner
    # from the sessions root, and this session deliberately never reaches disk,
    # so it cannot run here -- but a stub that silently returns None would let a
    # future removal of the guard pass unnoticed, which is the same class of
    # hole in the other direction.
    guard_calls: List[str] = []

    def _record_guard(session_id: str, context: Any = None) -> None:
        guard_calls.append(session_id)

    mod.require_caller_may_mutate = _record_guard

    monkeypatch.setitem(sys.modules, "training", mod)
    return guard_calls


class _Runtime:
    """Stands in for the GPU runtime, returning what the real one now returns.

    The commitment is built by `pool.base_commitment` from a real state dict rather than
    hand-written, so this stub cannot drift from the contract `uniform_soup` enforces.
    """

    async def prepare_contribution(
        self, session_id: str, weights_put_url: str, model_type: str = MODEL_TYPE
    ) -> Dict[str, Any]:
        return {
            "architecture_signature": _SIG,
            "base_checkpoint_sha256": "b" * 64,
            "cellpose_version": "4.0.1",
            "l2_from_base": 0.5,
            "weights_sha256": _DIGEST,
            "n_bytes": 1218617275,
            "base_commitment": _COMMITMENT,
        }


class _Stub:
    """Just enough of `EntryApp` for `contribute` to reach a return.

    `index=None` is the case under test: an uninitialized pool, which is the branch that
    calls `empty_index` and is where the missing writer lived.
    """

    def __init__(self) -> None:
        self.index: Optional[Dict[str, Any]] = None
        self.puts: List[Tuple[str, bytes]] = []
        self.commits: List[str] = []
        self.transport: List[Dict[str, int]] = []

    async def _check_runtime_available(self, model_type: str) -> None:
        return None

    def _runtime_for(self, model_type: str) -> object:
        return _Runtime()

    async def _pool_service(self, pool_token: str):
        class _Client:
            async def disconnect(self) -> None:
                return None

        class _Am:
            async def edit(self, artifact_id: str, *a: Any, **k: Any) -> None:
                return None

            async def discard(self, artifact_id: str, *a: Any, **k: Any) -> None:
                return None

            async def put_file(self, artifact_id: str, file_path: str) -> str:
                if file_path.endswith("metadata.json"):
                    return _METADATA_URL
                if "weights" in file_path:
                    return _WEIGHTS_URL
                return _INDEX_URL

        return _Am(), _Client()

    async def _read_pool_index(self, am: Any, pool_artifact_id: str) -> Dict[str, Any]:
        if self.index is not None:
            return self.index
        written = [c for url, c in self.puts if url == _INDEX_URL]
        if written:  # a fresh pool has an index once it was written
            return json.loads(written[-1])
        raise FileNotFoundError("fresh pool")

    async def _http_retry(self, method: str, url: str, content: bytes = b"", **kw: Any):
        self.puts.append((url, content))

        class _Resp:
            def raise_for_status(self) -> None:
                return None

        return _Resp()

    async def _commit_with_retry(
        self, am: Any, pool_artifact_id: str, ours: Any = None
    ) -> None:
        self.commits.append(pool_artifact_id)

    def _staged(self, am: Any, artifact_id: str):
        """The REAL staging context manager, bound rather than faked."""
        import entry

        return entry.EntryApp.func_or_class._staged.__get__(self)(am, artifact_id)

    def _bump_transport(self, **kw: int) -> None:
        self.transport.append(dict(kw))


async def _deposit(stub: _Stub) -> Dict[str, Any]:
    import entry

    contribute = entry.EntryApp.func_or_class.contribute.__get__(stub)
    return await contribute(
        session_id=_SESSION,
        pool_artifact_id="bioimage-io/cpsam-e2e-pool",
        pool_token="t",
    )


def _written_index(stub: _Stub) -> Dict[str, Any]:
    """The pool_index.json the REAL contribute PUT — not one the test built."""
    bodies = [c for url, c in stub.puts if url == _INDEX_URL]
    assert bodies, "contribute PUT no pool index, so there is nothing to assert on"
    return json.loads(bodies[-1].decode("utf-8"))


# === THE load-bearing arm: production bootstrap, then a real merge ===================


@pytest.mark.asyncio
async def test_a_pool_bootstrapped_BY_CONTRIBUTE_can_merge(
    fake_training: List[str],
) -> None:
    """The arm that catches the defect: `entry.py` must WRITE the commitment it was given.

    Against `d0679f8f` this fails at the first assertion — `empty_index` was called with two
    positional arguments, so the record it PUT carried `base_commitment: None` and the merge
    below raises.
    """
    stub = _Stub()
    await _deposit(stub)
    index = _written_index(stub)

    # The authorisation guard ran before any of the work below. Asserted rather
    # than assumed: this arm reached its assertions only because the guard is
    # stubbed, and a stub that is never called looks exactly like one that is.
    assert fake_training == [_SESSION], (
        "contribute did not call require_caller_may_mutate for this session "
        f"(recorded calls: {fake_training!r}). The deposit below therefore ran "
        "unauthorised, which is the thing the guard exists to prevent."
    )

    assert index.get("base_commitment") is not None, (
        "contribute bootstrapped a pool with base_commitment: None — the record it wrote "
        "can never merge. The runtime supplied one; the entry dropped it."
    )
    # Complete, not merely present: a partial record raises later and further away.
    written = pool.assert_base_commitment(index["base_commitment"])
    assert written["key_count"] == len(_BASE_SD)
    assert written["source"] == "test:e2e-init-checkpoint"

    # ...and now MERGE against the record that contribute wrote.
    members = [_member(3.0, 5.0, M1_DIAM), _member(5.0, 9.0, M2_DIAM)]
    collected: List[Dict[str, float]] = []
    soup = pool.uniform_soup(
        [lambda m=m: m for m in members],
        base=index["base_commitment"],
        member_non_learned=collected,
    )

    assert float(soup["encoder.weight"][0]) == pytest.approx(4.0)  # (3+5)/2
    assert float(soup["decoder.bias"][0]) == pytest.approx(7.0)  # (5+9)/2
    # The defect the base-commitment rules fix: the base's diameter is carried, NOT averaged. 30.0 vs 47.0.
    assert float(soup["diam_labels"][0]) == pytest.approx(BASE_DIAM)
    assert float(soup["diam_labels"][0]) != pytest.approx((M1_DIAM + M2_DIAM) / 2)
    # The contributors' own diameters survive, in loader order.
    assert [c["diam_labels"] for c in collected] == [M1_DIAM, M2_DIAM]
    assert set(soup) == set(_BASE_SD)


# === the merge contract itself ======================================================


@pytest.mark.asyncio
@pytest.mark.parametrize("per_epoch,seen", [(100, 200), (None, 10)])
async def test_a_contribution_says_how_many_images_were_DRAWN(
    monkeypatch, fake_training: List[str], per_epoch, seen
) -> None:
    """With few images they are drawn many times an epoch; the pool weighs by that."""
    mod = sys.modules["training"]
    status = {**mod.get_status(_SESSION), "images_per_epoch": per_epoch}
    monkeypatch.setattr(mod, "get_status", lambda sid: status)
    stub = _Stub()
    await _deposit(stub)
    (body,) = [json.loads(c) for url, c in stub.puts if url == _METADATA_URL]
    assert body["samples_seen"] == seen
    assert _written_index(stub)["contributions"][0]["samples_seen"] == seen


def test_a_pool_bootstrapped_the_old_way_cannot_merge() -> None:
    """`empty_index(model_type, signature)` — the two-argument call `entry.py` used to make.

    No fallback to loading a stock base: a fallback would make
    the commitment permanently optional.
    """
    index = pool.empty_index(MODEL_TYPE, _SIG)
    assert index["base_commitment"] is None
    with pytest.raises(ValueError, match="records no base commitment"):
        pool.uniform_soup(
            [lambda: _member(3.0, 5.0, M1_DIAM)], base=index["base_commitment"]
        )


def test_a_member_with_an_extra_key_fails_the_merge_naming_the_key() -> None:
    rogue = _member(3.0, 5.0, M1_DIAM)
    rogue["encoder.some_future_statistic"] = torch.zeros(1, dtype=torch.float32)
    with pytest.raises(ValueError) as ei:
        pool.uniform_soup([lambda: rogue], base=_COMMITMENT)
    assert "some_future_statistic" in str(ei.value), (
        "the refusal must name the offending key — a digest mismatch alone is not "
        "actionable: %s" % ei.value
    )


def test_a_member_missing_a_base_key_fails_the_merge() -> None:
    short = _member(3.0, 5.0, M1_DIAM)
    del short["decoder.bias"]
    with pytest.raises(ValueError):
        pool.uniform_soup([lambda: short], base=_COMMITMENT)


def test_the_merge_is_not_vacuously_green_on_an_empty_member_list() -> None:
    """Without this, every arm above could be satisfied by a soup that merged nothing."""
    with pytest.raises(ValueError, match="at least one state_dict"):
        pool.uniform_soup([], base=_COMMITMENT)


# ── two contributions to one pool, the first with a call that has ended ─────────────


class _Slow(_Runtime):
    """Each upload has its own weights and ends when the test says so."""

    def __init__(self) -> None:
        self.began: List[str] = []
        self.gates: Dict[str, asyncio.Event] = {}

    async def prepare_contribution(self, session_id, url, model_type=MODEL_TYPE):
        self.began.append(session_id)
        await self.gates.setdefault(session_id, asyncio.Event()).wait()
        info = await super().prepare_contribution(session_id, url, model_type)
        return {**info, "weights_sha256": session_id[-1] * 64}


class _Mailbox(_Stub):
    """The index is what was written last; an artifact has one open edit."""

    def __init__(self) -> None:
        super().__init__()
        self.runtime, self.open, self.most_open = _Slow(), 0, 0

    def _runtime_for(self, model_type):
        return self.runtime

    async def _http_retry(self, method, url, content=b"", **kw):
        if url == _INDEX_URL:
            self.index = json.loads(content)
        return await super()._http_retry(method, url, content=content, **kw)

    async def _read_pool_index(self, am, pool_artifact_id):
        return json.loads(json.dumps(await super()._read_pool_index(am, "")))

    @contextlib.asynccontextmanager
    async def _staged(self, am, artifact_id):
        self.open += 1
        self.most_open = max(self.most_open, self.open)
        try:
            yield
        finally:
            self.open -= 1


@pytest.mark.parametrize("second", ["run-B", "run-A"], ids=["other-run", "new-token"])
def test_a_second_contribution_does_not_make_the_first_DISAPPEAR(fake_training, second):
    """The upload of A goes on after its call has ended, so B comes while A is on its
    way. The same run with a renewed token is another piece of work as well."""
    import entry

    async def go():
        box = _Mailbox()
        real = entry.EntryApp.func_or_class.contribute.__get__(box)

        def send(run, token):
            return real(session_id=run, pool_artifact_id="w/box", pool_token=token)

        async def until(ready):
            for _ in range(500):
                if ready():
                    return
                await asyncio.sleep(0.001)
            raise AssertionError(box.runtime.began)

        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(send("run-A", "t"), 0.05)
        b = asyncio.create_task(send(second, "another"))
        await asyncio.sleep(0.05)
        assert box.runtime.began == ["run-A"], "B waits until A is through"
        box.runtime.gates["run-A"].set()
        await until(lambda: len(box.runtime.began) == 2)
        box.runtime.gates[second].set()
        out = await b
        assert box.most_open == 1
        assert out["deduplicated"] is (second == "run-A")
        return [c["weights_sha256"][0] for c in box.index["contributions"]]

    want = ["A", "B"] if second == "run-B" else ["A"]
    assert asyncio.run(go()) == want


def test_a_store_that_does_not_show_the_index_is_no_new_pool(fake_training):
    """The server made the link, so the file is there."""
    import entry

    class Am:
        async def get_file(self, artifact_id, file_path):
            return "https://store.example/index"

    class App:
        async def _http_retry(self, *a, **k):
            return types.SimpleNamespace(status_code=404)

    read = entry.EntryApp.func_or_class._read_pool_index.__get__(App())
    with pytest.raises(RuntimeError, match="at the moment"):
        asyncio.run(read(Am(), "w/p"))
