"""The weights of a shared pool travel by signed link, through the Hypha server or
straight to its store. Two promises are tested here.

* The setting decides the way, for every weights file and for nothing else, and nothing
  falls back to the other way by itself.
* A signed link is the access to the file: it is in no record, no log and no error.

The links carry a marker, and the real code paths are driven with them.
"""

import ast
import logging
from pathlib import Path

import httpx
import pytest

import pool_links
import training
from test_pool_bootstrap_merge_e2e import _SESSION, _Stub, fake_training  # noqa: F401
from test_run_owner_recorded import _capture_preparing_write, _Stop

MARKER = "SIGNATURE-MARKER-7f3a"
HOST = "store.example"
LINK = f"https://{HOST}/bucket/weights.pt?X-Amz-Credential=me&X-Amz-Signature={MARKER}"
SID = "2026-12-26-120000-0000000a"


class _Store:
    """Notes how each link was asked for."""

    def __init__(self):
        self.asked = []

    async def get_file(self, artifact_id, file_path, **kwargs):
        self.asked.append(("get", file_path, kwargs))
        return LINK

    async def put_file(self, artifact_id, file_path, **kwargs):
        self.asked.append(("put", file_path, kwargs))
        return LINK


@pytest.fixture(params=[pool_links.SERVER, pool_links.DIRECT])
def way(request, monkeypatch):
    monkeypatch.setattr(pool_links, "LINKS", request.param)
    return {"use_proxy": False} if request.param == pool_links.DIRECT else {}


@pytest.mark.parametrize(
    "raw,value",
    [(None, "server"), ("", "server"), (" Direct ", "direct"), ("server", "server")],
)
def test_the_setting(raw, value):
    assert pool_links.parse(raw) == value


def test_a_MISSPELT_setting_fails_the_deployment():
    with pytest.raises(ValueError, match="MODEL_FINETUNE_POOL_LINKS"):
        pool_links.parse("drect")


def test_every_WEIGHTS_file_uses_the_setting_and_no_other_file_does():
    """Read off the source, so that a new call for weights cannot be forgotten."""
    source = Path(pool_links.__file__).with_name("entry.py").read_text()
    chosen, fixed = [], []
    for node in ast.walk(ast.parse(source)):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
            continue
        call = ast.unparse(node)
        if ast.unparse(node.func.value) == "pool_links" and node.func.attr in (
            "get",
            "put",
        ):
            chosen.append(call)
        elif node.func.attr in ("get_file", "put_file"):
            fixed.append(call)
    assert len(chosen) == 5, chosen
    assert fixed, "the scan found no other call, so it proves nothing"
    assert not [c for c in fixed if "weights" in c and "pool" in c], fixed


@pytest.mark.asyncio
async def test_CONTRIBUTE_sends_the_weights_the_chosen_way(
    fake_training, way  # noqa: F811
):
    import entry

    store, stub = _Store(), _Stub()
    real = stub._pool_service

    async def service(token):
        am, client = await real(token)
        am.put_file, am.get_file = store.put_file, store.get_file
        return am, client

    stub._pool_service = service
    await entry.EntryApp.func_or_class.contribute.__get__(stub)(
        session_id=_SESSION, pool_artifact_id="ws/pool", pool_token="t"
    )
    weights = [k for _, path, k in store.asked if path.endswith(".pt")]
    others = [k for _, path, k in store.asked if not path.endswith(".pt")]
    assert weights == [way], store.asked
    assert others and not any(others), "small files always go through the server"


@pytest.fixture
def log():
    """What the app writes to its log. Its logger does not pass records on, so pytest's
    own capture sees nothing, and a link in the log would go unnoticed."""
    import entry
    import runtime_cellpose

    lines = []

    class Handler(logging.Handler):
        def emit(self, record):
            lines.append(self.format(record))

    handler = Handler()
    loggers = {entry.logger, runtime_cellpose.logger}
    for one in loggers:
        one.addHandler(handler)
    yield lines
    for one in loggers:
        one.removeHandler(handler)


async def _start(monkeypatch, way):
    """The real start_training of a run that starts from a pool; what it records."""
    import entry
    import pool

    fn, inst, seen = _capture_preparing_write(monkeypatch)
    store = _Store()

    class Client:
        async def disconnect(self):
            pass

    async def service(token):
        return store, Client()

    async def index(am, artifact):
        return {"model_type": "cpsam"}

    monkeypatch.setattr(
        pool, "current_community", lambda i: {"path": "c/v3.pt", "version": "v3"}
    )
    inst._pool_service, inst._read_pool_index = service, index
    del inst._resolve_pool_init  # the real one
    inst._pool_weights_links = {}
    assert entry
    with pytest.raises(_Stop):
        await fn(
            inst,
            train_images=["a.tif"],
            train_labels=["b.tif"],
            model_type="cpsam",
            init_from_pool="ws/pool",
            init_from_pool_version=None,
        )
    assert store.asked == [("get", "c/v3.pt", way)]
    return seen


@pytest.mark.asyncio
async def test_a_run_from_a_POOL_records_the_version_and_not_the_link(monkeypatch, way):
    seen = await _start(monkeypatch, way)
    assert seen["init_checkpoint"] == "pool:ws/pool@v3"
    assert MARKER not in repr(seen)


class _Run:
    """Enough of the app for _run_training to fetch the starting weights and fail."""

    def __init__(self, answer):
        import asyncio

        self._training_tasks = {}
        self._training_sem = asyncio.Semaphore(1)
        self._pool_weights_links = {SID: LINK}
        self.answer, self.fetched = answer, []

    async def _preparing_heartbeat(self, *a, **k):
        return None

    async def _prepare_training_data(self, *a, **k):
        return dict(patch_shape=None, train_images=[], train_labels=[])

    async def _http_retry(self, method, url, **kwargs):
        self.fetched.append(url)
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


def _refused():
    response = httpx.Response(403, request=httpx.Request("GET", LINK))
    with pytest.raises(httpx.HTTPStatusError) as e:
        response.raise_for_status()
    assert MARKER in str(e.value), "httpx puts the whole link into its message"
    return e.value


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer",
    [_refused, lambda: httpx.Response(403), lambda: httpx.ConnectTimeout("")],
    ids=["raised", "status", "no route"],
)
async def test_a_link_that_FAILS_is_named_without_its_signature(
    monkeypatch, tmp_path, log, way, answer
):
    import entry

    monkeypatch.setattr(training, "sessions_root", lambda: tmp_path)
    run = _Run(answer())
    await entry.EntryApp.func_or_class._run_training(
        run,
        SID,
        "cpsam",
        [],
        [],
        [],
        [],
        {"model_type": "cpsam", "init_checkpoint": "pool:ws/pool@v3"},
    )
    status = training.get_status(SID)
    assert status["status"] == "FAILED"
    assert HOST in status["message"] and "pool:ws/pool@v3" in status["message"]
    # Said where it applies, and the weights are not tried the other way.
    assert ("MODEL_FINETUNE_POOL_LINKS" in status["message"]) == bool(way)
    assert run.fetched == [LINK] and not run._pool_weights_links
    written = "".join(p.read_text() for p in tmp_path.rglob("*") if p.is_file())
    assert "FAILED" in written
    assert log, "nothing was logged, so the next line would prove nothing"
    assert MARKER not in written + "".join(log)


@pytest.mark.asyncio
async def test_a_run_whose_link_was_lost_SAYS_so(monkeypatch, tmp_path):
    import entry

    monkeypatch.setattr(training, "sessions_root", lambda: tmp_path)
    run = _Run(httpx.Response(200))
    run._pool_weights_links = {}
    args = {"model_type": "cpsam", "init_checkpoint": "pool:ws/pool@v3"}
    await entry.EntryApp.func_or_class._run_training(
        run, SID, "cpsam", [], [], [], [], args
    )
    assert "Start the run again" in training.get_status(SID)["message"]
    assert not run.fetched


def _runtime():
    import runtime_cellpose

    cls = runtime_cellpose.CellposeRuntime
    cls = getattr(cls, "func_or_class", cls)
    return runtime_cellpose, cls.__new__(cls)


@pytest.mark.parametrize("kind", ["send", "fetch"])
def test_the_RUNTIME_names_the_store_without_the_signature(
    monkeypatch, tmp_path, log, way, kind
):
    import urllib.request

    module, runtime = _runtime()
    tried = []

    def refuse(request, *a, **k):
        tried.append(getattr(request, "full_url", request))
        raise OSError(f"no route to {LINK}")

    monkeypatch.setattr(urllib.request, "urlopen", refuse)
    monkeypatch.setattr(module.time, "sleep", lambda s: None)
    monkeypatch.setattr(type(runtime), "_soup_dir", lambda self: tmp_path)
    (tmp_path / "w.pt").write_bytes(b"w")
    with pytest.raises(pool_links.PoolLinkFailed) as e:
        if kind == "send":
            runtime._send_weights(LINK, tmp_path / "w.pt")
        else:
            runtime._ensure_member("m/1.pt", LINK, None)
    assert HOST in str(e.value) and ("=server" in str(e.value)) == bool(way)
    assert e.value.__cause__ is None and e.value.__suppress_context__
    assert len(tried) > 1 and set(tried) == {LINK}, "retried, and only on this link"
    assert any("retrying" in line for line in log)
    assert MARKER not in str(e.value) + "".join(log)


def test_redact_removes_what_follows_the_question_mark_and_nothing_else():
    text = f"GET '{LINK}' and https://x.example/a.pt failed? yes"
    clean = pool_links.redact(text)
    assert MARKER not in clean and "X-Amz" not in clean
    assert f"https://{HOST}/bucket/weights.pt" in clean
    assert clean.endswith("and https://x.example/a.pt failed? yes")
