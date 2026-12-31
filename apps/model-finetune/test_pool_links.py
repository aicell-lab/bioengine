"""The weights of a shared pool travel by signed link, straight to Hypha's store or
through its server. What is tested here:

* The setting decides the way, for every weights file and for nothing else. By default
  the process that moves a file tries the store first and takes the way that works; with
  ``direct`` and ``server`` nothing changes the way by itself.
* A signed link is the access to the file: it is in no record, no log and no error.

The links carry a marker, and the real code paths are driven with them.
"""

import json
import ast
import logging
import urllib.error
from pathlib import Path

import httpx
import pytest

import pool_links
import weights_download
import training
from test_pool_bootstrap_merge_e2e import _SESSION, _Stub, fake_training  # noqa: F401
from test_run_owner_recorded import _capture_preparing_write, _Stop
from test_run_record_redaction import NAMES
from test_stock_base_state_dict import _runtime as _contributing
from test_stock_base_state_dict import runtime_cls  # noqa: F401


@pytest.fixture(autouse=True)
def _no_wait_after_the_commit(monkeypatch):
    import entry

    monkeypatch.setattr(entry, "SETTLE_S", 0.0)


MARKER = "SIGNATURE-MARKER-7f3a"
#: What a link through the server for a download is asked with.
LONG = {"expires_in": pool_links.SERVER_LINK_S}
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


@pytest.fixture(autouse=True)
def _no_link_from_another_test(monkeypatch):
    monkeypatch.setattr(pool_links, "KEPT", {})


@pytest.fixture(params=[pool_links.SERVER, pool_links.DIRECT])
def way(request, monkeypatch):
    monkeypatch.setattr(pool_links, "LINKS", request.param)
    return {"use_proxy": False} if request.param == pool_links.DIRECT else {}


@pytest.mark.parametrize(
    "raw,value",
    [
        (None, ("auto", None)),
        ("", ("auto", None)),
        ("auto:store.example", ("auto", "store.example")),
        ("server", ("server", None)),
        (" Direct ", ("direct", None)),
        ("direct:Store.example", ("direct", "store.example")),
        ("direct:127.0.0.1:9000", ("direct", "127.0.0.1:9000")),
        ("direct:store.example:443", ("direct", "store.example")),
        ("auto:Store.example.", ("auto", "store.example")),
    ],
)
def test_the_setting(raw, value):
    assert pool_links.parse(raw) == value


@pytest.mark.parametrize(
    "raw",
    [
        "drect",
        "direct:",
        "server:store.example",
        "direct:https://store.example",
        "direct:store.example/bucket",
        "auto:me@store.example",
        "direct:store example",
        "direct:store.example:http",
        "direct:store?x",
        "direct:store#x",
    ],
)
def test_a_MISSPELT_setting_fails_the_deployment(raw):
    with pytest.raises(ValueError, match="MODEL_FINETUNE_POOL_LINKS"):
        pool_links.parse(raw)


def test_the_server_is_the_one_the_app_connects_to():
    import entry

    assert pool_links.SERVER_URL == f"https://{pool_links.HYPHA}"


@pytest.mark.asyncio
@pytest.mark.parametrize("call", ["get", "put"])
@pytest.mark.parametrize(
    "links,store,host,fine",
    [
        ("direct", None, HOST, True),
        ("direct", None, pool_links.HYPHA, False),
        ("direct", HOST, HOST, True),
        ("direct", HOST, HOST + ".", True),
        ("direct", None, pool_links.HYPHA + ".", False),
        ("direct", None, pool_links.HYPHA + ":443", False),
        ("direct", None, "me@" + pool_links.HYPHA, False),
        ("direct", None, pool_links.HYPHA.upper(), False),
        ("direct", "127.0.0.1:9000", "127.0.0.1:9000", True),
        ("direct", "127.0.0.1:9000", "127.0.0.1:9001", False),
        ("direct", HOST, "other.example", False),
        ("direct", HOST, pool_links.HYPHA, False),
        ("server", None, pool_links.HYPHA, True),
    ],
)
async def test_a_DIRECT_link_to_another_place_is_not_used(
    monkeypatch, call, links, store, host, fine
):
    """Hypha decides what a link points to; the app looks before it moves 1.2 GB."""
    monkeypatch.setattr(pool_links, "LINKS", links)
    monkeypatch.setattr(pool_links, "STORE", store)
    link = f"https://{host}/w.pt?X-Amz-Signature={MARKER}"

    class Hypha:
        async def get_file(self, *a, **k):
            return link

        put_file = get_file

    if fine:
        assert await getattr(pool_links, call)(Hypha(), "ws/pool", "w.pt") == link
        return
    with pytest.raises(pool_links.PoolLinkFailed) as e:
        await getattr(pool_links, call)(Hypha(), "ws/pool", "w.pt")
    assert host.lower().split("@")[-1].split(":")[0].rstrip(".") in str(e.value)
    assert MARKER not in str(e.value)


def test_WHICH_files_of_a_pool_do_not_use_the_setting():
    """Read off the source: the calls on a pool that always go through the server. A new
    one fails here, and whoever adds it has to say what kind of file it is."""
    source = Path(pool_links.__file__).with_name("entry.py").read_text()
    chosen, fixed = [], []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        call = ast.unparse(node)
        near = {k.arg: ast.unparse(k.value) for k in node.keywords}.get("near")
        if ast.unparse(node.func) == "_weights_target" and "pool_artifact_id" in call:
            chosen.append(("put", near))
        elif ast.unparse(node.func) == "pool_links.get":
            chosen.append(("get", near))
        elif not isinstance(node.func, ast.Attribute):
            continue
        elif node.func.attr in ("get_file", "put_file") and "pool_artifact_id" in call:
            fixed.append(call.split("file_path=")[1].rstrip(")"))
    # Contributing and merging move their files on the runtime, so that is where the store
    # has to answer. The start of a run and the scoring fetch the weights in the app.
    assert sorted(chosen, key=str) == [
        ("get", "runtime"),
        ("get", None),
        ("get", None),
        ("put", "runtime"),
        ("put", "runtime"),
    ]
    assert sorted(fixed) == [
        "path",  # a member's metadata
        "paths['manifest']",
        "paths['manifest']",
        "paths['metadata']",
        "pool.MERGE_JOURNAL",
        "pool.MERGE_JOURNAL",
        "pool.POOL_INDEX",
        "pool.POOL_INDEX",
        "pool.POOL_INDEX",
    ]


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

    async def index(am, artifact_id):
        written = [c for _, c in stub.puts if b'"contributions"' in c]
        if not written:
            raise FileNotFoundError("fresh pool")
        return json.loads(written[-1])

    stub._pool_service, stub._read_pool_index = service, index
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
    assert store.asked == [("get", "c/v3.pt", way or LONG)]
    return seen


@pytest.mark.asyncio
async def test_a_run_from_a_POOL_records_the_version_and_not_the_link(monkeypatch, way):
    seen = await _start(monkeypatch, way)
    assert seen["init_checkpoint"] == "pool:ws/pool@v3"
    assert seen["pool_provenance"]["weights_way"] == "direct"  # where LINK goes
    assert MARKER not in repr(seen)


class _Run:
    """Enough of the app for _run_training to fetch the starting weights and fail."""

    def __init__(self, answer):
        import asyncio

        self._training_tasks = {}
        self._training_sem = asyncio.Semaphore(1)
        pool_links.keep(SID, LINK)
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
    assert run.fetched == [LINK] and not pool_links.KEPT
    written = "".join(p.read_text() for p in tmp_path.rglob("*") if p.is_file())
    assert "FAILED" in written
    assert log, "nothing was logged, so the next line would prove nothing"
    assert MARKER not in written + "".join(log)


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


class _Trainer:
    def __init__(self):
        self.params = None

    async def train(self, session_id, model_type, params):
        self.params = params


async def _whole_run(monkeypatch, tmp_path, answer, **start):
    """start_training and the run it starts, on ONE app object: nothing is handed over
    by the test."""
    import asyncio

    import pool

    write = training.write_status
    fn, inst, _ = _capture_preparing_write(monkeypatch)
    monkeypatch.setattr(training, "write_status", write)
    monkeypatch.setattr(training, "sessions_root", lambda: tmp_path)
    monkeypatch.setattr(
        pool, "current_community", lambda i: {"path": "c/v3.pt", "version": "v3"}
    )
    store, trainer, fetched = _Store(), _Trainer(), []

    class Client:
        async def disconnect(self):
            pass

    async def service(token):
        return store, Client()

    async def index(am, artifact):
        return {"model_type": "cpsam"}

    async def nothing(*a, **k):
        return None

    async def prepared(*a, **k):
        return {
            "train_images": [],
            "train_labels": [],
            "val_images": None,
            "val_labels": None,
            "patch_shape": (512, 512),
        }

    async def http(method, url, **kwargs):
        fetched.append(url)
        if isinstance(answer, Exception):
            raise answer
        return answer

    del inst._resolve_pool_init  # the real one
    inst._pool_service, inst._read_pool_index = service, index
    inst._training_tasks = {}
    inst._training_sem = asyncio.Semaphore(1)
    inst._preparing_heartbeat = inst._require_runtime_store_writable = nothing
    inst._prepare_training_data = start.pop("prepare", prepared)
    inst._http_retry, inst._runtime_for = http, lambda model_type: trainer
    inst._bump_transport = lambda **k: None
    run = await fn(
        inst,
        train_images=["a.tif"],
        train_labels=["b.tif"],
        model_type="cpsam",
        context=None,
        **{"init_from_pool_version": None, **start},
    )
    sid = run["session_id"]
    for task in list(inst._training_tasks.values()):
        await task
    files = "".join(p.read_text("utf-8", "ignore") for p in tmp_path.rglob("*.json"))
    return inst, trainer, fetched, training.get_status(sid), files


@pytest.mark.asyncio
async def test_a_run_from_a_pool_TRAINS_from_the_link_it_was_given(
    monkeypatch, tmp_path, log, way
):
    answer = httpx.Response(200, content=b"weights")
    inst, trainer, fetched, status, files = await _whole_run(
        monkeypatch, tmp_path, answer, init_from_pool="ws/pool"
    )
    assert fetched == [LINK], status
    assert trainer.params is not None
    params = training.read_training_params(status["session_id"])
    assert Path(params["checkpoint_path"]).read_bytes() == b"weights"
    assert "pool:ws/pool@v3" in files and MARKER not in files + "".join(log)
    assert not pool_links.KEPT


@pytest.mark.asyncio
async def test_a_link_does_not_stay_when_the_images_FAIL(monkeypatch, tmp_path):
    async def broken(*a, **k):
        raise RuntimeError("no such image")

    inst, _, fetched, status, _ = await _whole_run(
        monkeypatch, tmp_path, None, init_from_pool="ws/pool", prepare=broken
    )
    assert status["status"] == "FAILED" and not fetched
    assert not pool_links.KEPT


@pytest.mark.asyncio
@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("ok", [True, False])
async def test_a_signed_link_of_the_CALLER_is_in_no_record(
    monkeypatch, tmp_path, log, name, ok
):
    link = f"https://{HOST}/b/{name}?X-Amz-Signature={MARKER}"
    answer = (
        httpx.Response(200, content=b"w") if ok else RuntimeError(f"403 for '{link}'")
    )
    _, trainer, fetched, status, files = await _whole_run(
        monkeypatch, tmp_path, answer, init_checkpoint=link
    )
    assert fetched == [link] and (trainer.params is not None) == ok
    assert HOST in files, "the record still names the file"
    assert MARKER not in files + repr(status) + "".join(log)


@pytest.mark.asyncio
async def test_the_form_of_a_RECORD_is_not_taken_as_a_checkpoint(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="init_from_pool"):
        await _whole_run(monkeypatch, tmp_path, None, init_checkpoint="pool:ws/pool@v3")


@pytest.mark.asyncio
async def test_SCORING_a_pool_names_the_store_without_the_signature(monkeypatch, way):
    import entry
    import pool

    monkeypatch.setattr(pool, "current_community", lambda i: {"path": "c/v3.pt"})
    cls = entry.EntryApp.func_or_class
    inst, store = object.__new__(cls), _Store()
    host = HOST if way else pool_links.HYPHA
    ask = store.get_file

    async def get_file(*args, **kwargs):
        return (await ask(*args, **kwargs)).replace(HOST, host)

    store.get_file = get_file

    class Client:
        async def disconnect(self):
            pass

    async def service(token):
        return store, Client()

    async def index(am, artifact):
        return {"model_type": "cpsam"}

    used = []

    async def refuse(url, **kwargs):
        used.append("whole")
        raise _refused()

    def refuse_pieces(url, **kwargs):
        used.append("in pieces")
        raise _refused()

    monkeypatch.setattr(weights_download, "in_pieces", refuse_pieces)
    inst._pool_service, inst._read_pool_index = service, index
    inst._get_verified = refuse
    with pytest.raises(pool_links.PoolLinkFailed) as e:
        await cls.evaluate_community(
            inst,
            pool_artifact_id="ws/pool",
            pool_token="t",
            val_images=[],
            community_version=None,
            diam_mean=30.0,
        )
    assert store.asked == [("get", "c/v3.pt", way or LONG)]
    assert host in str(e.value) and MARKER not in str(e.value)
    assert used == ["whole" if way else "in pieces"]


def _no_route(url, path):
    raise OSError(f"no route to {url}")


@pytest.mark.asyncio
async def test_a_CONTRIBUTION_that_cannot_be_sent_names_the_store(
    runtime_cls, way  # noqa: F811
):
    rt = _contributing(runtime_cls)
    rt._upload_weights = _no_route
    with pytest.raises(Exception, match=HOST) as e:
        await rt.prepare_contribution("sess", LINK)
    assert type(e.value).__name__ == "PoolLinkFailed" and MARKER not in str(e.value)


@pytest.mark.asyncio
async def test_MERGED_weights_that_cannot_be_sent_name_the_store(
    monkeypatch, tmp_path, way
):
    import asyncio

    torch = pytest.importorskip("torch")
    _, rt = _runtime()
    rt._soup_sem, rt._soup_dl_bytes = asyncio.Semaphore(1), 0
    monkeypatch.setattr(type(rt), "_soup_dir", lambda self: tmp_path)

    def soup(members, base, member_non_learned):
        member_non_learned.append({"diam_labels": 30.0})
        return {"w": torch.ones(2), "diam_labels": torch.tensor([30.0])}

    rt._build_soup, rt._upload_weights = soup, _no_route
    with pytest.raises(pool_links.PoolLinkFailed, match=HOST) as e:
        await rt.materialize_soup([{"key": "m"}], LINK)
    assert MARKER not in str(e.value)


def test_a_MISSING_local_file_is_no_fault_of_the_store(tmp_path):
    with pytest.raises(FileNotFoundError, match="gone.pt"):
        _runtime()[1]._send_weights(LINK, tmp_path / "gone.pt")


@pytest.mark.asyncio
async def test_a_REPLICA_does_not_log_the_links_of_its_requests(monkeypatch):
    """httpx writes every request at the level INFO. Driven through the method that a
    replica runs when it starts, with the levels as they are in a new process."""
    import entry

    async def stop(*a, **k):
        raise _Stop()

    monkeypatch.setattr(entry, "connect_to_server", stop)
    loggers = [logging.getLogger(n) for n in ("httpx", "httpcore")]
    before = [one.level for one in loggers]
    root = logging.getLogger()
    monkeypatch.setattr(root, "level", logging.INFO)
    lines = []
    handler = logging.Handler()
    handler.emit = lambda record: lines.append(record.getMessage())
    root.addHandler(handler)

    async def request():
        transport = httpx.MockTransport(lambda r: httpx.Response(200))
        async with httpx.AsyncClient(transport=transport) as client:
            await client.get(LINK)

    try:
        for one in loggers:
            one.setLevel(logging.NOTSET)
        await request()
        assert MARKER in "".join(lines), "without the setting the link is logged"
        lines.clear()
        cls = entry.EntryApp.func_or_class
        inst = object.__new__(cls)
        inst._hypha_token = "t"
        with pytest.raises(_Stop):
            await cls._connect(inst)
        await request()
        assert MARKER not in "".join(lines)
    finally:
        root.removeHandler(handler)
        for one, level in zip(loggers, before):
            one.setLevel(level)


@pytest.mark.parametrize("name", NAMES)
def test_redact_is_the_rule_of_the_run_records(name):
    text = f"GET 'https://{HOST}/b/{name}?X-Amz-Signature={MARKER}' failed. Why?"
    assert pool_links.redact(text) == training.redact_urls(text)
    assert MARKER not in pool_links.redact(RuntimeError(text))
    assert f"https://{HOST}/b/{name}" in pool_links.redact(text)


# --- the default: try the store, and take the way that works ---


class _Asked:
    """Hypha: signs a link to the store if asked for one, else to itself."""

    def __init__(self, host=HOST):
        self.host, self.asked = host, []

    async def get_file(self, artifact_id, file_path, **kwargs):
        self.asked.append(kwargs)
        host = self.host if kwargs.get("use_proxy") is False else pool_links.HYPHA
        return f"https://{host}/w.pt?X-Amz-Signature={MARKER}"

    put_file = get_file


class _Runtime:
    """The replica that moves the weights; *answer* is what its own try says."""

    def __init__(self, answer=None):
        self.answer, self.tried = answer, []

    async def store_unreachable(self, host):
        self.tried.append(host)
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


@pytest.fixture
def auto(monkeypatch):
    monkeypatch.setattr(pool_links, "LINKS", pool_links.AUTO)
    monkeypatch.setattr(pool_links, "STORE", None)
    monkeypatch.setattr(pool_links, "_ANSWERS", {})
    here = []
    monkeypatch.setattr(pool_links, "unreachable", lambda host: here.append(host))
    return here


@pytest.fixture
def said(monkeypatch):
    """What the app logs, each line with its level in front."""
    import bioengine

    lines = []

    class Logger:
        def info(self, text):
            lines.append("info: " + text)

        def warning(self, text):
            lines.append("warning: " + text)

    # A fresh object is made at each access, so the module gets a fixed one.
    monkeypatch.setitem(vars(bioengine), "logger", Logger())
    return lines


@pytest.mark.asyncio
@pytest.mark.parametrize("call", ["get", "put"])
async def test_AUTO_goes_straight_to_a_store_that_answers(auto, said, call):
    hypha, runtime = _Asked(), _Runtime()
    link = await getattr(pool_links, call)(hypha, "ws/pool", "w.pt", near=runtime)
    assert pool_links.way_of(link) == "direct" and hypha.asked == [{"use_proxy": False}]
    assert runtime.tried == [HOST] and auto == []
    assert len(said) == 1 and HOST in said[0] and MARKER not in said[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("call", ["get", "put"])
@pytest.mark.parametrize(
    "answer", ["URLError: timed out", RuntimeError("replica gone")]
)
async def test_AUTO_goes_through_the_server_when_the_store_does_not_answer(
    auto, said, call, answer
):
    hypha, runtime = _Asked(), _Runtime(answer)
    link = await getattr(pool_links, call)(hypha, "ws/pool", "w.pt", near=runtime)
    assert pool_links.way_of(link) == "server"
    assert hypha.asked == [{"use_proxy": False}, LONG if call == "get" else {}]
    assert len(said) == 1 and said[0].startswith("warning")
    assert str(answer) in said[0] and HOST in said[0] and MARKER not in said[0]


@pytest.mark.asyncio
async def test_AUTO_asks_the_process_that_MOVES_the_file(auto, said):
    await pool_links.get(_Asked(), "ws/pool", "w.pt")
    assert auto == [HOST]


@pytest.mark.asyncio
async def test_an_answer_holds_for_a_while_and_then_not(auto, said, monkeypatch):
    runtime = _Runtime()
    for _ in range(3):
        await pool_links.get(_Asked(), "ws/pool", "w.pt", near=runtime)
    assert runtime.tried == [HOST]
    monkeypatch.setattr(pool_links, "HOLDS_S", -1.0)
    await pool_links.get(_Asked(), "ws/pool", "w.pt", near=runtime)
    assert runtime.tried == [HOST] * 2


@pytest.mark.asyncio
async def test_AUTO_with_a_host_uses_no_other_store(auto, said, monkeypatch):
    monkeypatch.setattr(pool_links, "STORE", "mine.example")
    runtime = _Runtime()
    link = await pool_links.get(_Asked(), "ws/pool", "w.pt", near=runtime)
    assert pool_links.way_of(link) == "server" and runtime.tried == []


@pytest.mark.asyncio
async def test_the_weights_of_a_MODEL_come_straight_from_whatever_store_holds_them(
    auto, said, monkeypatch
):
    hypha = _Asked("another.store.org")
    monkeypatch.setattr(pool_links, "STORE", HOST)  # is about the pools only
    link = await pool_links.model_file(hypha, "zoo/m", "w.pt", version="v2")
    assert link.startswith("https://another.store.org/")
    assert hypha.asked == [{"use_proxy": False, "version": "v2"}] and not said


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["silent", "no link", "its own", "setting"])
async def test_the_weights_of_a_MODEL_come_through_the_server_when_the_store_cannot(
    auto, said, monkeypatch, case
):
    hypha = _Asked(pool_links.HYPHA if case == "its own" else HOST)
    if case == "silent":
        monkeypatch.setattr(pool_links, "unreachable", lambda host: "TimeoutError")
    if case == "setting":
        monkeypatch.setattr(pool_links, "LINKS", pool_links.SERVER)
    if case == "no link":
        ask = hypha.get_file

        async def refuse(*args, **kwargs):
            if "use_proxy" in kwargs:
                raise TypeError(f"no https://{HOST}/w?X-Amz-Signature={MARKER}")
            return await ask(*args, **kwargs)

        hypha.get_file = refuse
    link = await pool_links.model_file(hypha, "zoo/m", "w.pt", version="v2")
    assert link.startswith(f"https://{pool_links.HYPHA}/")
    assert hypha.asked[-1] == {"version": "v2"}
    assert ("w.pt comes through" in "".join(said)) == (case != "setting")
    assert f"Signature={MARKER}" not in "".join(said)


@pytest.mark.asyncio
async def test_NO_DOWNLOAD_asks_for_a_packed_body(monkeypatch):
    """The client of the app, and the one for the package of an external trainer."""
    import ast
    from pathlib import Path

    here, asked = Path(pool_links.__file__).parent, 0
    for file in ("entry.py", "trainers.py"):
        for node in ast.walk(ast.parse((here / file).read_text())):
            if (
                isinstance(node, ast.Call)
                and getattr(node.func, "attr", "") == "AsyncClient"
            ):
                given = {k.arg: ast.unparse(k.value) for k in node.keywords}
                assert given.get("headers") == "pool_links.NOT_PACKED", file
                asked += 1
    assert asked == 2
    import httpx

    seen = httpx.AsyncClient(headers=pool_links.NOT_PACKED).headers
    assert seen["accept-encoding"] == "identity"


@pytest.mark.asyncio
async def test_a_Hypha_without_a_store_of_its_own_is_not_tried(auto, said):
    hypha, runtime = _Asked(host=pool_links.HYPHA), _Runtime()
    link = await pool_links.get(hypha, "ws/pool", "w.pt", near=runtime)
    assert pool_links.way_of(link) == "server" and runtime.tried == [] and said == []


@pytest.mark.asyncio
async def test_a_server_that_signs_no_such_link_is_used_as_before(auto, said):
    class Old:
        """Does not know ``use_proxy``, or refuses it."""

        async def get_file(self, artifact_id, file_path, **kwargs):
            if kwargs:
                raise TypeError(f"unexpected keyword argument, see {LINK}")
            return f"https://{pool_links.HYPHA}/w.pt"

    runtime = _Runtime()
    link = await pool_links.get(Old(), "ws/pool", "w.pt", near=runtime)
    assert pool_links.way_of(link) == "server" and runtime.tried == []
    assert len(said) == 1 and "unexpected keyword" in said[0] and MARKER not in said[0]


@pytest.mark.asyncio
async def test_a_refusal_that_has_another_reason_is_still_raised(auto, said):
    class Closed:
        async def get_file(self, *a, **k):
            raise PermissionError("no access to the pool")

    with pytest.raises(PermissionError, match="no access"):
        await pool_links.get(Closed(), "ws/pool", "w.pt")


def _opening(monkeypatch, *results):
    calls = []

    class Open:
        def close(self):
            pass

    def urlopen(url, timeout):
        calls.append((url, timeout))
        result = results[len(calls) - 1]
        if isinstance(result, Exception):
            raise result
        return Open()

    monkeypatch.setattr(pool_links.urllib.request, "urlopen", urlopen)
    return calls


REFUSED = urllib.error.HTTPError("u", 400, "Bad Request", {}, None)
TIMEOUT = urllib.error.URLError(TimeoutError("timed out"))


@pytest.mark.parametrize(
    "results,tries,fine",
    [
        (("ok",), 1, True),
        ((REFUSED,), 1, True),  # an error of the store is an answer
        ((TIMEOUT, REFUSED), 2, True),
        ((TIMEOUT, TIMEOUT), 2, False),
    ],
)
def test_what_counts_as_an_answer(monkeypatch, results, tries, fine):
    calls = _opening(monkeypatch, *results)
    reason = pool_links.unreachable(HOST)
    assert (reason is None) == fine and (fine or "timed out" in reason)
    assert calls == [(f"https://{HOST}/", pool_links.TRY_S)] * tries


def test_a_site_without_a_way_waits_only_some_seconds():
    assert pool_links.TRIES * pool_links.TRY_S <= 10


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "setting,here,there,contribute,start,words",
    [
        ("auto", None, None, "direct", "direct", None),
        ("auto", None, "timed out", "server", "direct", "about 1.2 GB"),
        ("auto", "timed out", None, "direct", "server", "about 1.2 GB"),
        ("direct", None, "timed out", "direct", "direct", "fail: contribute"),
        ("direct", "timed out", None, "direct", "direct", "fail: start_from_pool"),
        ("direct", None, None, "direct", "direct", None),
        ("server", None, None, "server", "server", None),
    ],
)
async def test_the_CHECK_says_the_way_before_a_training(
    auto, monkeypatch, setting, here, there, contribute, start, words
):
    monkeypatch.setattr(pool_links, "LINKS", setting)
    monkeypatch.setattr(pool_links, "unreachable", lambda host: here)
    # an old answer must not stand in for the try
    monkeypatch.setattr(
        pool_links, "_ANSWERS", {("runtime", HOST): (float("inf"), "old")}
    )
    runtime = _Runtime(there)
    said = await pool_links.describe(LINK, near=runtime)
    assert runtime.tried == [HOST]
    assert said["ways"] == {"contribute": contribute, "start_from_pool": start}
    assert said["setting"] == setting and said["store"] == HOST
    assert said["store_answers"] == {"app": here is None, "training": there is None}
    assert (said["note"] is None) if words is None else (words in said["note"])
    assert MARKER not in str(said)


@pytest.mark.asyncio
async def test_the_check_of_the_app_asks_the_replica_that_trains(auto):
    import entry

    runtime = _Runtime("timed out")

    class App:
        class _hypha:
            get_service = staticmethod(lambda name: _service())

        def _runtime_for(self, model_type):
            assert model_type == "cpsam"
            return runtime

    async def _service():
        return _Asked()

    cls = getattr(entry.EntryApp, "func_or_class", entry.EntryApp)
    method = getattr(cls.check_pool_links, "__wrapped__", cls.check_pool_links)
    said = await method(App())
    assert said["ways"]["contribute"] == "server" and said["store"] == HOST
    assert runtime.tried == [HOST]


@pytest.mark.asyncio
async def test_the_runtime_tries_the_store_ITSELF(
    runtime_cls, monkeypatch
):  # noqa: F811
    calls = _opening(monkeypatch, TIMEOUT, TIMEOUT)
    assert "timed out" in await runtime_cls.store_unreachable(object(), HOST)
    assert len(calls) == 2


def test_a_failure_after_a_good_try_names_the_way_out(auto):
    text = str(pool_links.failed(LINK, TIMEOUT, "Sending the weights"))
    assert "short try before" in text and "MODEL_FINETUNE_POOL_LINKS=server" in text
    server = f"https://{pool_links.HYPHA}/w.pt"
    assert "short try" not in str(pool_links.failed(server, TIMEOUT, "Sending"))


# --- through the server a large file goes in parts, straight to the store as one upload ---


class _Both(_Asked):
    """Hypha with both kinds of upload."""

    async def put_file_start_multipart(self, artifact_id, file_path, part_count, **k):
        self.asked.append({"parts": part_count})
        host = pool_links.HYPHA
        parts = [
            {"part_number": n, "url": f"https://{host}/{n}?X-Amz-Signature={MARKER}"}
            for n in range(1, part_count + 1)
        ]
        return {"upload_id": "u", "parts": parts}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "setting,answer,in_parts",
    [
        ("auto", None, False),
        ("auto", "timed out", True),
        ("server", None, True),
        ("direct", "timed out", False),
    ],
)
async def test_only_the_way_through_the_server_is_in_PARTS(
    auto, said, monkeypatch, setting, answer, in_parts
):
    import entry
    import weights_upload

    monkeypatch.setattr(pool_links, "LINKS", setting)
    hypha, runtime = _Both(), _Runtime(answer)
    target = await entry._weights_target(
        hypha, "w.pt", artifact_id="ws/pool", near=runtime
    )
    assert weights_upload.is_multipart(target) == in_parts
    assert any("parts" in a for a in hypha.asked) == in_parts
    if not in_parts:
        assert pool_links.way_of(target) == "direct"
    assert MARKER not in " ".join(said)


@pytest.mark.asyncio
async def test_a_Hypha_without_a_store_of_its_own_gets_PARTS_too(auto, said):
    import entry
    import weights_upload

    hypha = _Both(host=pool_links.HYPHA)
    target = await entry._weights_target(
        hypha, "w.pt", artifact_id="ws/pool", near=_Runtime()
    )
    assert weights_upload.is_multipart(target)


def test_a_PART_that_fails_is_named_without_its_signature(
    runtime_cls, monkeypatch, tmp_path  # noqa: F811
):
    import weights_upload

    link = f"https://{pool_links.HYPHA}/1?X-Amz-Signature={MARKER}"
    target = weights_upload.multipart_target(
        {"upload_id": "u", "parts": [{"part_number": 1, "url": link}]}
    )

    def refuse(path, target, log, **k):
        log(f"part 1/1 attempt 1/4 failed ({link}); retrying")
        raise OSError(f"no answer from {link}")

    monkeypatch.setattr(weights_upload, "put_parts", refuse)
    lines = []
    file = tmp_path / "w.pt"
    file.write_bytes(b"w")
    globals_ = runtime_cls._send_weights.__globals__

    class Logger:
        warning = staticmethod(lines.append)

    monkeypatch.setitem(globals_, "logger", Logger())
    with pytest.raises(Exception) as e:
        runtime_cls._send_weights(object(), target, file)
    assert pool_links.HYPHA in str(e.value) and MARKER not in str(e.value)
    assert len(lines) == 1 and "attempt 1/4" in lines[0] and MARKER not in lines[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [1000, 30 * 1024 * 1024], ids=["one upload", "parts"])
async def test_an_EXPORT_that_cannot_be_uploaded_names_no_link(
    monkeypatch, tmp_path, log, size
):
    """The whole export, with an upload that fails and has the link in its text: neither
    its record, which the caller reads, nor the log may hold it."""
    import entry
    import weights_upload

    package = tmp_path / "package.zip"
    with package.open("wb") as f:
        f.truncate(size)
    link = f"https://{pool_links.HYPHA}/1?X-Amz-Signature={MARKER}"

    class Trainer:
        async def export(self, **kwargs):
            return {
                "zip": str(package),
                "zip_size": size,
                "package_dir": str(tmp_path),
                "files": [],
                "total_bytes": size,
                "resume_checkpoint_file": None,
            }

    class Storage:
        async def put_file(self, **kwargs):
            return link

        async def put_file_start_multipart(self, part_count, **kwargs):
            parts = [{"part_number": n + 1, "url": link} for n in range(part_count)]
            return {"upload_id": "u", "parts": parts}

    def refuse(path, target, log, **kwargs):
        log(f"part 1 attempt 1 failed (no answer from {link}); retrying")
        raise OSError(f"no answer from {link}")

    async def put_file(self, url, path, timeout):
        raise OSError(f"no answer from {url}")

    cls = getattr(entry.EntryApp, "func_or_class", entry.EntryApp)
    app = cls.__new__(cls)
    app._s3 = Storage()
    monkeypatch.setattr(cls, "_runtime_for", lambda self, m: Trainer())
    monkeypatch.setattr(cls, "_put_file", put_file)
    monkeypatch.setattr(weights_upload, "put_parts", refuse)
    monkeypatch.setattr(training, "read_training_params", lambda sid: {})
    records = []
    monkeypatch.setattr(training, "write_export", lambda eid, **k: records.append(k))
    monkeypatch.setattr(training, "read_export", lambda eid: {}, raising=False)
    await cls._run_export(app, "e1", SID, {"name": "m"})
    failed = [r for r in records if r.get("status") == "FAILED"]
    assert failed and "no answer from" in failed[-1]["error"], records
    assert MARKER not in repr(records)
    text = "\n".join(log)
    assert "Export e1 failed" in text and "Traceback" in text
    assert MARKER not in text
