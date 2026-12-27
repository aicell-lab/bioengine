"""Files that a model's description names by address are fetched by the replica.

The programs that load a model have no network connection. So this has to work for
every host, with and without a token, and say what went wrong when it does not.
"""

import asyncio
import functools
import hashlib
import sys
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
    """A stand-in internet: ``answers`` by address, ``asked`` as (address, token)."""
    net = types.SimpleNamespace(answers={}, asked=[], addresses={})

    def answer(request):
        url = str(request.url)
        net.asked.append((url, request.headers.get("authorization")))
        return net.answers[url]

    client = functools.partial(
        httpx.AsyncClient, transport=httpx.MockTransport(answer), trust_env=False
    )
    monkeypatch.setattr(entry.httpx, "AsyncClient", client)

    async def getaddrinfo(loop, host, port):
        return [(0, 0, 0, "", (net.addresses.get(host, "151.101.0.223"), port))]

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


@pytest.mark.parametrize("address", ["10.240.16.1", "127.0.0.1", "169.254.169.254"])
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
    with pytest.raises(RuntimeError, match="larger than"):
        _localize(tmp_path, _weights(_HF))
    assert not list((tmp_path / ".hf_weights").iterdir())
