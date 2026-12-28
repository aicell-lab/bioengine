"""Files that a model's description names by address are fetched by the replica.

The programs that load a model have no network connection. So this has to work for
every host, with and without a token, and say what went wrong when it does not.
"""

import asyncio
import hashlib
import os
import sys
import time
import types
from pathlib import Path

import httpx
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

import entry  # noqa: E402

_ENTRY = entry.EntryDeployment.func_or_class
_DATA = b"weights"
_SHA = hashlib.sha256(_DATA).hexdigest()
_HF = "https://huggingface.co/a/b/resolve/main/cpdino"


@pytest.fixture
def net(monkeypatch):
    """A stand-in internet: ``answers`` by address, ``asked`` as (address, token),
    ``reached`` as the number behind the name. A name with several numbers in
    ``addresses`` gives the next one each time it is looked up."""
    net = types.SimpleNamespace(answers={}, asked=[], addresses={}, reached=[])

    def look_up(host):
        numbers = net.addresses.get(host, "151.101.0.223")
        if isinstance(numbers, str):
            return numbers
        return numbers.pop(0) if len(numbers) > 1 else numbers[0]

    def answer(request):
        name = request.extensions.get("sni_hostname")
        # As a real connection does it: a name is looked up once more.
        net.reached.append(request.url.host if name else look_up(request.url.host))
        name = name or request.url.host
        assert request.headers["host"] == name
        # Nobody may have to compress weights for us.
        assert request.headers["accept-encoding"] == "identity"
        url = str(request.url.copy_with(host=name))
        net.asked.append((url, request.headers.get("authorization")))
        return net.answers[url]

    transport = httpx.MockTransport(answer)
    monkeypatch.setattr(entry.httpx, "AsyncHTTPTransport", lambda: transport)
    for name in ("https_proxy", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
        monkeypatch.delenv(name, raising=False)

    async def getaddrinfo(loop, host, port):
        return [(0, 0, 0, "", (look_up(host), port))]

    monkeypatch.setattr(asyncio.BaseEventLoop, "getaddrinfo", getaddrinfo)
    monkeypatch.delenv("HF_READ_TOKEN", raising=False)
    return net


def _localize(tmp_path, rdf):
    path = tmp_path / "rdf.yaml"
    path.write_text(yaml.safe_dump(rdf))
    package = types.SimpleNamespace(source=str(path), package_path=tmp_path)
    asyncio.run(object.__new__(_ENTRY)._localize_files(package, "a-model"))
    return yaml.safe_load(path.read_text())


def _weights(url, sha256=_SHA):
    return {"weights": {"pytorch_state_dict": {"source": url, "sha256": sha256}}}


@pytest.mark.parametrize("token", [None, "hf_x"])
def test_an_open_file_is_fetched_with_and_without_a_token(
    net, tmp_path, monkeypatch, token
):
    if token:
        monkeypatch.setenv("HF_READ_TOKEN", token)
    store = "https://cdn.example.org/x"
    net.answers[_HF] = httpx.Response(302, headers={"location": store})
    net.answers[store] = httpx.Response(200, content=_DATA)
    rdf = _localize(tmp_path, _weights(_HF))
    source = rdf["weights"]["pytorch_state_dict"]["source"]
    assert (tmp_path / source).read_bytes() == _DATA
    # The token goes to Hugging Face and to nobody it sends us on to.
    assert net.asked == [(_HF, f"Bearer {token}" if token else None), (store, None)]
    _localize(tmp_path, _weights(_HF))
    assert len(net.asked) == 2, "it is on the disk already"


def test_every_part_that_is_needed_is_fetched_from_any_host(net, tmp_path):
    def url(n):
        net.answers[f"https://example.org/{n}/f.npy"] = httpx.Response(200, content=n)
        return f"https://example.org/{n}/f.npy"

    names = [url(n) for n in "abcde"]
    rdf = {
        "weights": {
            "pytorch_state_dict": {
                "source": "weights.pt",
                "architecture": {"source": names[0], "callable": "Net"},
                "dependencies": {"source": names[1]},
            }
        },
        "inputs": [{"id": "x", "test_tensor": {"source": names[2]}}],
        "test_inputs": ["test.npy", names[3]],
        "test_outputs": [names[4]],
        "documentation": "https://example.org/not-needed.md",
    }
    out = _localize(tmp_path, rdf)
    state = out["weights"]["pytorch_state_dict"]
    places = [
        state["architecture"]["source"],
        state["dependencies"]["source"],
        out["inputs"][0]["test_tensor"]["source"],
        out["test_inputs"][1],
        out["test_outputs"][0],
    ]
    assert [(tmp_path / p).read_text() for p in places] == list("abcde")
    assert state["source"] == "weights.pt" and out["test_inputs"][0] == "test.npy"
    assert out["documentation"] == rdf["documentation"] and len(net.asked) == 5


@pytest.mark.parametrize(
    "code, says",
    [(429, "answered 429 Too Many Requests"), (401, "401 .* needs HF_READ_TOKEN")],
)
def test_the_error_names_the_host_and_its_answer(net, tmp_path, code, says):
    net.answers[_HF] = httpx.Response(code)
    with pytest.raises(RuntimeError, match=f"'cpdino' from huggingface.co.*{says}"):
        _localize(tmp_path, _weights(_HF))


def test_a_file_with_another_hash_is_not_used(net, tmp_path):
    net.answers[_HF] = httpx.Response(200, content=b"other")
    with pytest.raises(RuntimeError, match="the description says " + _SHA):
        _localize(tmp_path, _weights(_HF))
    assert not list((tmp_path / ".hf_weights").iterdir())


@pytest.mark.parametrize(
    "address",
    [
        "10.240.16.1",
        "127.0.0.1",
        "169.254.169.254",
        "::ffff:10.0.0.1",
        "64:ff9b::a00:1",
    ],
)
@pytest.mark.parametrize("through", ["directly", "a redirect"])
def test_nothing_inside_the_servers_network_is_asked(net, tmp_path, address, through):
    inner = "https://inner.example.org/x"
    net.addresses["inner.example.org"] = address
    net.answers[inner] = httpx.Response(200, content=b"secret")
    net.answers[_HF] = httpx.Response(302, headers={"location": inner})
    with pytest.raises(RuntimeError, match="not a public address"):
        _localize(tmp_path, _weights(inner if through == "directly" else _HF, None))
    assert inner not in [url for url, _ in net.asked]


def test_only_https(net, tmp_path):
    with pytest.raises(RuntimeError, match="only https"):
        _localize(tmp_path, _weights("http://example.org/x"))
    assert net.asked == []


def test_a_file_without_end_is_not_kept(net, tmp_path, monkeypatch):
    monkeypatch.setattr(_ENTRY, "_LARGEST_DOWNLOAD", 3)
    net.answers[_HF] = httpx.Response(200, content=_DATA)
    with pytest.raises(RuntimeError, match="more than 3 bytes together"):
        _localize(tmp_path, _weights(_HF))
    assert not list((tmp_path / ".hf_weights").iterdir())


def test_the_address_that_was_checked_is_the_one_that_is_used(net, tmp_path):
    """The name belongs to the author of the model, who can let it answer with a
    public number first, for the check, and with an inner one after that."""
    url = "https://example.org/x"
    net.addresses["example.org"] = ["151.101.0.223", "10.240.16.1"]
    net.answers[url] = httpx.Response(200, content=_DATA)
    _localize(tmp_path, _weights(url))
    assert net.reached == ["151.101.0.223"]


def test_the_next_address_is_tried_when_one_does_not_answer(net, tmp_path, monkeypatch):
    """A server without IPv6 gets such numbers as well."""
    numbers = ["2606:4700::1", "151.101.0.223"]

    async def getaddrinfo(loop, host, port):
        return [(0, 0, 0, "", (n, port)) for n in numbers for _ in range(2)]

    monkeypatch.setattr(asyncio.BaseEventLoop, "getaddrinfo", getaddrinfo)
    net.answers[_HF] = httpx.Response(200, content=_DATA)
    real = httpx.MockTransport.handle_async_request

    async def handle(self, request):
        if ":" in request.url.host:
            net.reached.append(request.url.host)
            raise httpx.ConnectError("no route")
        return await real(self, request)

    monkeypatch.setattr(httpx.MockTransport, "handle_async_request", handle)
    _localize(tmp_path, _weights(_HF))
    assert net.reached == numbers


def _many(net, contents):
    urls = [f"https://example.org/{i}/f{i}" for i in range(len(contents))]
    for url, content in zip(urls, contents):
        net.answers[url] = httpx.Response(200, content=content)
    return {"weights": {"onnx": {"files": [{"source": u} for u in urls]}}}


def test_all_files_of_a_model_share_one_limit(net, tmp_path, monkeypatch):
    monkeypatch.setattr(_ENTRY, "_LARGEST_DOWNLOAD", 10)
    monkeypatch.setattr(_ENTRY, "_MOST_DOWNLOADS", 3)
    _localize(tmp_path, _many(net, [b"1234", b"123456"]))
    for name in ("f0", "f1"):  # on the disk they count as well
        assert (tmp_path / ".hf_weights" / name).exists()
    with pytest.raises(RuntimeError, match="'f2'.*more than 10 bytes together"):
        _localize(tmp_path, _many(net, [b"1234", b"123456", b"1"]))
    assert not (tmp_path / ".hf_weights" / "f2").exists()


def test_too_large_is_said_before_the_file_is_fetched(net, tmp_path, monkeypatch):
    monkeypatch.setattr(_ENTRY, "_LARGEST_DOWNLOAD", 10)
    read = []

    async def body():
        read.append(1)
        yield b"1" * 11

    net.answers[_HF] = httpx.Response(
        200, headers={"content-length": "11"}, content=body()
    )
    with pytest.raises(RuntimeError, match="more than 10 bytes together"):
        _localize(tmp_path, _weights(_HF))
    assert read == []


def test_too_many_files_are_refused_before_the_first(net, tmp_path, monkeypatch):
    monkeypatch.setattr(_ENTRY, "_MOST_DOWNLOADS", 3)
    with pytest.raises(RuntimeError, match="names 4 files .* at most 3"):
        _localize(tmp_path, _many(net, [b"1"] * 4))
    assert net.asked == []


@pytest.mark.parametrize("end", ["", ".0123abcd.partial"])
def test_the_limit_holds_when_a_model_is_changed_again_and_again(
    net, tmp_path, monkeypatch, end
):
    """An update keeps the folder. What the description no longer names goes."""
    monkeypatch.setattr(_ENTRY, "_LARGEST_DOWNLOAD", len(_DATA))
    folder = tmp_path / ".hf_weights"
    for version in "123":
        url = f"https://example.org/f{version}{end}"
        net.answers[url] = httpx.Response(200, content=_DATA)
        _localize(tmp_path, _weights(url))
        [file] = folder.iterdir()
        assert file.name.startswith(f"f{version}") and file.read_bytes() == _DATA


def test_what_another_replica_fetches_now_is_left_alone(net, tmp_path):
    folder = tmp_path / ".hf_weights"
    folder.mkdir()
    now, long_ago = folder / "cpdino.1.partial", folder / "cpdino.2.partial"
    now.touch(), long_ago.touch()
    os.utime(long_ago, (time.time() - 8000,) * 2)
    net.answers[_HF] = httpx.Response(200, content=_DATA)
    _localize(tmp_path, _weights(_HF))
    assert {p.name for p in folder.iterdir()} == {"cpdino", now.name}


def test_a_file_that_is_named_twice_counts_once(net, tmp_path, monkeypatch):
    monkeypatch.setattr(_ENTRY, "_LARGEST_DOWNLOAD", len(_DATA) + 1)
    monkeypatch.setattr(_ENTRY, "_MOST_DOWNLOADS", 2)
    small = "https://example.org/small"
    net.answers[_HF] = httpx.Response(200, content=_DATA)
    net.answers[small] = httpx.Response(200, content=b"1")
    rdf = _weights(_HF) | {"test_inputs": [_HF, _HF, small]}
    out = _localize(tmp_path, rdf)
    assert out["test_inputs"] == [".hf_weights/cpdino"] * 2 + [".hf_weights/small"]


def test_a_server_behind_a_proxy_says_so(net, tmp_path, monkeypatch):
    """The proxy would look the name up again, and might reach inner addresses."""
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.example.org:3128")
    with pytest.raises(RuntimeError, match="only through a proxy"):
        _localize(tmp_path, _weights(_HF))
    assert net.asked == []
    monkeypatch.setenv("NO_PROXY", "huggingface.co")
    net.answers[_HF] = httpx.Response(200, content=_DATA)
    _localize(tmp_path, _weights(_HF))


@pytest.mark.parametrize("new_one_first", [False, True])
def test_files_that_are_kept_count_before_the_first_is_fetched(
    net, tmp_path, monkeypatch, new_one_first
):
    """The author chooses the order, and may add a file with each version."""
    monkeypatch.setattr(_ENTRY, "_LARGEST_DOWNLOAD", 10)
    folder, urls = tmp_path / ".hf_weights", []
    for version in range(1, 5):
        url = f"https://example.org/f{version}"
        net.answers[url] = httpx.Response(200, content=b"1234567890")
        urls.insert(0 if new_one_first else version, url)
        rdf = {"weights": {"onnx": {"files": [{"source": u} for u in urls]}}}
        if version == 1:
            _localize(tmp_path, rdf)
        else:
            with pytest.raises(RuntimeError, match="more than 10 bytes together"):
                _localize(tmp_path, rdf)
        assert [p.name for p in folder.iterdir()] == ["f1"]


def test_a_file_that_is_fetched_anew_gives_its_room_back(net, tmp_path, monkeypatch):
    monkeypatch.setattr(_ENTRY, "_LARGEST_DOWNLOAD", len(_DATA))
    folder = tmp_path / ".hf_weights"
    folder.mkdir()
    (folder / "cpdino").write_bytes(b"damaged")
    net.answers[_HF] = httpx.Response(200, content=_DATA)
    _localize(tmp_path, _weights(_HF))
    assert (folder / "cpdino").read_bytes() == _DATA
