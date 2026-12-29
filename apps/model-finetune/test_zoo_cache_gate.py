"""Regression tests for the zoo cache's HIT gate — the read side of the same cache.

``_fetch_model_package`` returned a cached checkpoint whenever ``weights.pt`` and
``kwargs.json`` both existed, treating ``kwargs.json`` as the commit marker for the
pair. That is sound only for entries written by a version that has
``_write_file_atomic``: before it, both files were written in place, so an interrupted
or truncated write leaves exactly the state the gate reads as committed. The cache
lives in an app HOME that is per-``application_id`` on shared storage and survives
redeploys, so entries outlive the version that wrote them and a prefix left behind is
permanent — the write-side fix in ``test_atomic_cache_write.py`` prevents creating one
and says nothing about reading one.

The gate now compares ``kwargs.json``'s recorded ``bytes`` against the file on disk,
and an entry with no recorded length is a miss that re-downloads once.

Plain pytest, no torch, no numpy, no Ray, no live Hypha: a miss is detected by making
the download path raise, so nothing leaves the process.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import textwrap
from pathlib import Path

import pytest


MODEL_ID = "bioimage-io/affable-shark"
WEIGHTS = b"a whole micro-sam checkpoint" * 32
RDF = {
    "weights": {
        "pytorch_state_dict": {
            "source": "weights.pt",
            "architecture": {"kwargs": {"model_type": "vit_b_lm"}},
        }
    }
}


pool_links_setting = "MODEL_FINETUNE_POOL_LINKS"


class _FellThrough(Exception):
    """Raised from the download path, so reaching it is observable as a miss."""


def _entry_class():
    """``EntryApp`` as written, behind the Ray Serve deployment the decorator returns.

    Imported lazily: ``entry`` pulls bioengine/httpx/hypha-rpc at import, so a module
    scope import would turn a missing optional dependency into a collection error for
    the whole file instead of a failure of these tests.
    """
    import entry

    return entry.EntryApp.func_or_class


class _Caller:
    """Just enough of ``EntryApp`` to reach the gate and then stop."""

    def __init__(self, *, rdf=None, content=None) -> None:
        self._hypha = self
        self._rdf, self._content = rdf, content
        self.downloaded = False

    async def get_service(self, name):
        if self._rdf is None:
            raise _FellThrough(name)
        return self

    async def get_file(self, artifact_id, file_path):
        return f"https://example.invalid/{artifact_id}/{file_path}"

    async def _http_retry(self, *args, **kwargs):
        return type(
            "R",
            (),
            {
                "text": json.dumps(self._rdf),
                "status_code": 200,
                "raise_for_status": lambda self_: self_,
            },
        )()

    async def _get_verified(self, url, timeout=None):
        self.downloaded = True
        return self._content


class _Hypha:
    """The store answers *direct*, the server *server*; both links are signed."""

    def __init__(self, direct, server=b"w" * 9):
        self.answers = {"store.example": direct, "hypha.aicell.io": server}
        self.links, self.fetched, self._rdf = [], [], RDF
        _Hypha.now = self

    async def get_service(self, name):
        return self

    @property
    def _hypha(self):
        return self

    async def get_file(self, artifact_id, file_path, use_proxy=True):
        self.links.append((file_path, use_proxy))
        host = "hypha.aicell.io" if use_proxy else "store.example"
        return f"https://{host}/{file_path}?X-Amz-Signature=SECRET"

    _http_retry = _Caller._http_retry

    async def _get_verified(self, url, timeout=None):
        host = url.split("/")[2]
        assert (timeout is None) == (host == "hypha.aicell.io"), "in pieces, or whole"
        self.fetched.append(host)
        if isinstance(self.answers[host], Exception):
            raise type(self.answers[host])(f"broken at {url}")
        return self.answers[host]


@pytest.fixture
def store_answers(monkeypatch):
    import pool_links
    import weights_download

    def in_pieces(url, log, stopped):
        return asyncio.run(_Hypha.now._get_verified(url))

    monkeypatch.setattr(weights_download, "in_pieces", in_pieces)

    monkeypatch.setattr(pool_links, "LINKS", pool_links.AUTO)
    monkeypatch.setattr(pool_links, "_ANSWERS", {})
    monkeypatch.setattr(pool_links, "unreachable", lambda host: None)


def test_the_weights_come_straight_from_the_STORE(store_answers, tmp_path, monkeypatch):
    hypha = _Hypha(b"w" * 9)
    assert _fetch(hypha, tmp_path, monkeypatch)["weights_path"]
    assert hypha.fetched == ["store.example"]
    assert hypha.links[-1][1] is False


def test_a_store_that_fails_HALFWAY_is_replaced_by_the_server(
    store_answers, tmp_path, monkeypatch
):
    import bioengine

    lines = []

    class Logger:
        info = warning = staticmethod(lines.append)

    monkeypatch.setitem(vars(bioengine), "logger", Logger())
    hypha = _Hypha(OSError())
    out = _fetch(hypha, tmp_path, monkeypatch)
    assert Path(out["weights_path"]).read_bytes() == b"w" * 9
    assert hypha.fetched == ["store.example", "hypha.aicell.io"]
    (said,) = [line for line in lines if "store.example" in line]
    assert "OSError" in said and "through the Hypha server now" in said
    assert "SECRET" not in "".join(lines) and pool_links_setting not in said


def test_when_BOTH_ways_fail_no_link_is_in_the_error(
    store_answers, tmp_path, monkeypatch
):
    hypha = _Hypha(OSError(), OSError())
    with pytest.raises(Exception) as told:
        _fetch(hypha, tmp_path, monkeypatch)
    said = str(told.value)
    assert "hypha.aicell.io" in said and MODEL_ID in said and "SECRET" not in said
    assert pool_links_setting not in said, "it is about pools, not about this model"
    assert told.value.__cause__ is None


def _cache_dir(home: Path) -> Path:
    import entry
    import re as _re

    return (
        home / ".bioengine" / "micro_sam_zoo_cache" / _re.sub(r"[^\w.-]", "_", MODEL_ID)
    )


def _write_entry(home: Path, weights: bytes, meta: dict) -> Path:
    d = _cache_dir(home)
    d.mkdir(parents=True)
    (d / "weights.pt").write_bytes(weights)
    (d / "kwargs.json").write_text(json.dumps(meta))
    return d


def _fetch(caller, home: Path, monkeypatch, fetch=None):
    """Drive the gate with ``Path.home()`` pointed at ``home``.

    ``Path.home()`` resolves ``~`` through the environment on POSIX, so setting HOME is
    enough and no class attribute is patched.
    """
    monkeypatch.setenv("HOME", str(home))
    fn = fetch or _entry_class()._fetch_model_package
    return asyncio.run(fn(caller, MODEL_ID, None))


def test_a_complete_entry_still_hits(tmp_path: Path, monkeypatch) -> None:
    """The discrimination control: the fix must not degrade into "always miss".

    Without this, a gate that rejected everything would satisfy both miss tests below.
    """
    d = _write_entry(
        tmp_path,
        WEIGHTS,
        {"model_type": "vit_b_lm", "bytes": len(WEIGHTS), "decoder_bytes": 0},
    )
    caller = _Caller()

    pkg = _fetch(caller, tmp_path, monkeypatch)

    assert pkg == {"weights_path": str(d / "weights.pt"), "model_type": "vit_b_lm"}, (
        "a hit must return the documented contract and must not leak the bookkeeping "
        f"key into it; got {pkg}"
    )
    assert not caller.downloaded


def test_a_truncated_entry_with_well_formed_meta_is_a_miss(
    tmp_path: Path, monkeypatch
) -> None:
    """(a) ``kwargs.json`` is valid and records the true length; the file is short.

    Both files exist and the metadata parses, so every existence- or parse-based gate
    calls this committed. Only the recorded length says otherwise.
    """
    _write_entry(
        tmp_path,
        WEIGHTS[:17],
        {"model_type": "vit_b_lm", "bytes": len(WEIGHTS), "decoder_bytes": 0},
    )

    with pytest.raises(_FellThrough):
        _fetch(_Caller(), tmp_path, monkeypatch)


def test_a_legacy_entry_with_no_length_field_is_a_miss(
    tmp_path: Path, monkeypatch
) -> None:
    """(b) exactly what 0.16.1-era code left behind: no length recorded at all.

    0.16.1's ``_fetch_model_package`` wrote ``{"model_type": …}`` and nothing else
    (measured on the published artifact: no ``_write_file_atomic``, zero ``os.fsync``,
    zero ``os.replace``), so its entries cannot be shown to be whole. They must
    re-download once rather than be trusted — including the case where the bytes happen
    to be fine, which is why this asserts a miss on a full-length ``weights.pt``.
    """
    _write_entry(tmp_path, WEIGHTS, {"model_type": "vit_b_lm"})

    with pytest.raises(_FellThrough):
        _fetch(_Caller(), tmp_path, monkeypatch)


def test_the_writer_records_the_length_the_gate_checks(
    tmp_path: Path, monkeypatch
) -> None:
    """Writer and reader have to agree, or every entry this version writes is a miss.

    Asserted end to end — download once, then call again and require a hit with no
    second download — because a writer recording the wrong number would still pass both
    miss tests above.
    """
    rdf = {
        "weights": {
            "pytorch_state_dict": {
                "source": "weights.pt",
                "architecture": {"kwargs": {"model_type": "vit_b_lm"}},
            }
        }
    }
    writer = _Caller(rdf=rdf, content=WEIGHTS)

    first = _fetch(writer, tmp_path, monkeypatch)

    assert writer.downloaded
    assert first == {
        "weights_path": str(_cache_dir(tmp_path) / "weights.pt"),
        "model_type": "vit_b_lm",
    }
    on_disk = json.loads((_cache_dir(tmp_path) / "kwargs.json").read_text())
    assert on_disk == {
        "model_type": "vit_b_lm",
        "bytes": len(WEIGHTS),
        "decoder_bytes": 0,
    }

    reader = _Caller()
    assert _fetch(reader, tmp_path, monkeypatch) == first
    assert not reader.downloaded


def test_the_pre_fix_gate_accepts_both_bad_entries(tmp_path: Path, monkeypatch) -> None:
    """Mutation control: with the length check disabled, both miss tests stop failing.

    The mutation is applied to the shipped function's own source rather than to a
    hand-written copy of the old gate, so this cannot drift into asserting something
    about a reimplementation. If the gate is rewritten such that the marker line is
    gone, this fails loudly instead of silently vacuously passing.
    """
    src = textwrap.dedent(inspect.getsource(_entry_class()._fetch_model_package))
    marker = "if whole:"
    assert src.count(marker) == 1, (
        "the length check this control mutates away is no longer in "
        "_fetch_model_package; the two miss tests above may be passing for another "
        "reason"
    )

    import entry

    ns = dict(vars(entry))
    exec(
        compile(src.replace(marker, "if True or " + marker[3:]), "<pre-fix>", "exec"),
        ns,
    )
    pre_fix = ns["_fetch_model_package"]

    short = tmp_path / "short"
    short.mkdir()
    _write_entry(
        short,
        WEIGHTS[:17],
        {"model_type": "vit_b_lm", "bytes": len(WEIGHTS), "decoder_bytes": 0},
    )
    caller = _Caller()
    assert _fetch(caller, short, monkeypatch, fetch=pre_fix)["model_type"] == "vit_b_lm"
    assert not caller.downloaded, "the pre-fix gate was expected to hit, not download"

    legacy = tmp_path / "legacy"
    legacy.mkdir()
    _write_entry(legacy, WEIGHTS, {"model_type": "vit_b_lm"})
    caller = _Caller()
    assert (
        _fetch(caller, legacy, monkeypatch, fetch=pre_fix)["model_type"] == "vit_b_lm"
    )
    assert not caller.downloaded, "the pre-fix gate was expected to hit, not download"


# A PUBLISHED GENERALIST: the decoder is an attachment, the model type names the size.

PUBLISHED = {
    "attachments": [{"source": "vit_t_decoder.pt"}, {"source": "notes.txt"}],
    "weights": {
        "pytorch_state_dict": {
            "source": "vit_t.pt",
            "architecture": {"kwargs": {"model_type": "vit_t"}},
        }
    },
}


class _Published(_Caller):
    """Each file of the package has its own bytes."""

    def __init__(self, rdf=PUBLISHED):
        super().__init__(rdf=rdf)
        self.fetched = []

    async def _get_verified(self, url, timeout=None):
        self.fetched.append(url.rsplit("/", 1)[-1])
        return {"vit_t.pt": b"the encoder", "vit_t_decoder.pt": b"decoder"}[
            self.fetched[-1]
        ]


def test_a_published_generalist_comes_WITH_its_decoder(tmp_path, monkeypatch):
    caller = _Published()
    first = _fetch(caller, tmp_path, monkeypatch)
    assert first["model_type"] == "vit_t_lm", "a type the app serves"
    assert caller.fetched == ["vit_t.pt", "vit_t_decoder.pt"]
    weights = Path(first["weights_path"])
    assert weights.read_bytes() == b"the encoder"
    assert weights.with_name("decoder.pt").read_bytes() == b"decoder"

    again = _Published()
    assert _fetch(again, tmp_path, monkeypatch) == first
    assert again.fetched == []


@pytest.mark.parametrize("left", [None, b"dec"])
def test_a_missing_or_cut_decoder_is_a_miss(tmp_path, monkeypatch, left):
    first = _fetch(_Published(), tmp_path, monkeypatch)
    decoder = Path(first["weights_path"]).with_name("decoder.pt")
    decoder.unlink() if left is None else decoder.write_bytes(left)
    again = _Published()
    assert _fetch(again, tmp_path, monkeypatch) == first
    assert decoder.read_bytes() == b"decoder"


def test_an_entry_from_before_the_decoder_was_fetched_is_a_miss(tmp_path, monkeypatch):
    """Such entries lie in the cache of every site that was asked for these models."""
    _write_entry(tmp_path, b"the encoder", {"model_type": "vit_t", "bytes": 11})
    out = _fetch(_Published(), tmp_path, monkeypatch)
    assert out["model_type"] == "vit_t_lm"
    assert Path(out["weights_path"]).with_name("decoder.pt").exists()


def test_a_decoder_of_an_earlier_package_does_not_stay(tmp_path, monkeypatch):
    first = _fetch(_Published(), tmp_path, monkeypatch)
    decoder = Path(first["weights_path"]).with_name("decoder.pt")
    (decoder.parent / "kwargs.json").unlink()
    _fetch(_Published({**PUBLISHED, "attachments": None}), tmp_path, monkeypatch)
    assert not decoder.exists()


def test_the_type_of_a_package_without_an_attachment_is_kept(tmp_path, monkeypatch):
    out = _fetch(_Published({**PUBLISHED, "attachments": []}), tmp_path, monkeypatch)
    assert out["model_type"] == "vit_t"
