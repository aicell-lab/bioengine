"""Local-cache fallback when the Zoo file store fails (row 1631).

From 2026-12-14 ~14:02Z every zoo model's ``files/`` listing returned 500 (the
EBI file store served a certificate without its intermediate) while the
artifact METADATA endpoint kept answering 200. With
``MODEL_RUNNER_CACHE_FALLBACK=1`` the runner then serves a model from a copy
already on the node, but only files whose sha256 equals the sha256 the Zoo
manifest declares. These arms pin that contract:

* a verified copy is served, from a separate ``.fallback`` dir, and the record
  names every served file's sha256 and the model version;
* a copy whose declared file differs by one byte is REFUSED;
* a file the manifest declares no hash for is served but reported UNVERIFIED;
* with the flag off, the original failure propagates unchanged;
* another app's cache is read, never written.
"""

from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path

import pytest

from model_cache import cache as cache_module
from model_cache.cache import ModelCache

MODEL = "affable-shark"


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


FILES = {
    "rdf.yaml": b"type: model\nformat_version: 0.4.10\n",
    "weights.pt": b"\x00weights" * 100,
    "unet.py": b"class UNet2d: pass\n",
    "documentation.md": b"# docs\n",  # declared by nobody
}


def _manifest(overrides=None):
    sha = {k: _sha(v) for k, v in FILES.items()}
    sha.update(overrides or {})
    return {
        "manifest": {
            "version": "1.2",
            "file_sha256": {"rdf.yaml": sha["rdf.yaml"]},
            "weights": {
                "pytorch_state_dict": {
                    "source": "weights.pt",
                    "sha256": sha["weights.pt"],
                    "architecture": {"source": "./unet.py", "sha256": sha["unet.py"]},
                }
            },
        },
        "versions": [{"version": "v0"}],
        "last_modified": 1796888610,
    }


def _make_cache(tmp_path: Path, monkeypatch, *, flag: bool, manifest=None):
    apps = tmp_path / "apps"
    own_home = apps / "ws-model-runner-cache" / "home"
    other_models = apps / "ws-model-runner" / "home" / "models"
    pkg = other_models / MODEL
    pkg.mkdir(parents=True)
    for name, data in FILES.items():
        (pkg / name).write_bytes(data)
    (pkg / ".file_metadata.json").write_text('{"rdf.yaml": 1796888610.0}')
    own_home.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(own_home))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: own_home))
    if flag:
        monkeypatch.setenv("MODEL_RUNNER_CACHE_FALLBACK", "1")
    else:
        monkeypatch.delenv("MODEL_RUNNER_CACHE_FALLBACK", raising=False)

    async def build():
        c = ModelCache(cache_size_in_gb=1.0, replica_id="t")

        async def boom(model_id, stage):
            raise RuntimeError(f"Failed to fetch file list for model {model_id}: 500")

        async def artifact(model_id):
            return manifest or _manifest()

        c._create_package = boom
        c._fetch_zoo_artifact = artifact

        async def published(model_id, stage):
            return None

        c._check_model_published_status = published
        return c

    return build, pkg


def _run(coro):
    return asyncio.run(coro)


def test_verified_copy_is_served_with_hashes_and_version(tmp_path, monkeypatch):
    build, src = _make_cache(tmp_path, monkeypatch, flag=True)
    before = {p.name: p.stat().st_mtime_ns for p in src.iterdir()}

    async def go():
        c = await build()
        return await c.get_model_package(MODEL, stage=False, allow_unpublished=False)

    pkg = _run(go())
    rec = pkg.cache_fallback
    assert rec["cache_fallback"] is True
    assert rec["rdf_version"] == "1.2" and rec["artifact_version"] == "v0"
    served = {f["name"]: f["sha256"] for f in rec["files"]}
    assert served == {n: _sha(FILES[n]) for n in ("rdf.yaml", "weights.pt", "unet.py")}
    assert rec["all_files_verified"] is False
    (u,) = rec["unverified_files"]
    assert u["name"] == "documentation.md" and u["sha256"] == _sha(
        FILES["documentation.md"]
    )
    serve_dir = Path(rec["served_dir"])
    assert (
        serve_dir.parent.name == MODEL and serve_dir.parent.parent.name == ".fallback"
    )
    assert serve_dir.name == str(_manifest()["last_modified"])
    # served (the RDF loader needs it) but never counted as verified
    assert (serve_dir / "documentation.md").read_bytes() == FILES["documentation.md"]
    for name, sha in served.items():
        assert _sha((serve_dir / name).read_bytes()) == sha
    assert pkg.source == str(serve_dir / "rdf.yaml")
    # the other app's cache is untouched
    assert {p.name: p.stat().st_mtime_ns for p in src.iterdir()} == before


def test_one_changed_byte_is_refused(tmp_path, monkeypatch):
    build, src = _make_cache(tmp_path, monkeypatch, flag=True)
    (src / "weights.pt").write_bytes(FILES["weights.pt"][:-1] + b"X")

    async def go():
        c = await build()
        return await c.get_model_package(MODEL, stage=False, allow_unpublished=False)

    with pytest.raises(RuntimeError, match="weights.pt: cached sha256"):
        _run(go())


def test_undeclared_rdf_is_refused(tmp_path, monkeypatch):
    m = _manifest()
    m["manifest"]["file_sha256"] = {}
    build, _ = _make_cache(tmp_path, monkeypatch, flag=True, manifest=m)

    async def go():
        c = await build()
        return await c.get_model_package(MODEL, stage=False, allow_unpublished=False)

    with pytest.raises(RuntimeError, match="declares no sha256 for rdf.yaml"):
        _run(go())


def test_flag_off_keeps_the_original_failure(tmp_path, monkeypatch):
    build, _ = _make_cache(tmp_path, monkeypatch, flag=False)

    async def go():
        c = await build()
        return await c.get_model_package(MODEL, stage=False, allow_unpublished=False)

    with pytest.raises(RuntimeError, match="Failed to fetch file list") as ei:
        _run(go())
    assert "Zoo manifest" not in str(ei.value)


def test_second_call_inside_the_window_skips_the_remote(tmp_path, monkeypatch):
    build, _ = _make_cache(tmp_path, monkeypatch, flag=True)
    calls = []

    async def go():
        c = await build()
        orig = c._create_package

        async def counting(model_id, stage):
            calls.append(model_id)
            return await orig(model_id, stage)

        c._create_package = counting
        await c.get_model_package(MODEL, stage=False, allow_unpublished=False)
        p2 = await c.get_model_package(MODEL, stage=False, allow_unpublished=False)
        return p2

    p2 = _run(go())
    assert calls == [MODEL]
    assert "not retried" in p2.cache_fallback["reason"]


def test_fallback_rdf_text_matches_declared_hash(tmp_path, monkeypatch):
    build, src = _make_cache(tmp_path, monkeypatch, flag=True)

    async def go():
        c = await build()
        return await c.fallback_rdf_text(MODEL)

    assert _run(go()) == FILES["rdf.yaml"].decode()
    (src / "rdf.yaml").write_bytes(b"type: model\n# edited\n")
    assert _run(go()) is None


def test_declared_sha256_reads_spec_0_4_architecture():
    m = {
        "weights": {
            "pytorch_state_dict": {
                "source": "w.pt",
                "sha256": "AB",
                "architecture": "./net.py:Net",
                "architecture_sha256": "CD",
            }
        }
    }
    assert ModelCache.declared_sha256(m) == {"w.pt": "ab", "net.py": "cd"}


def _two_replicas(build):
    """Two ModelCache instances on one disk: separate in-process locks, like
    two Entry replicas."""

    async def go():
        a, b = await build(), await build()
        return a, b

    return go


def test_concurrent_requests_all_succeed_on_one_serving_copy(tmp_path, monkeypatch):
    # 2.11.30-dev5: concurrent requests failed with
    # "[Errno 39] Directory not empty: .fallback/.tmp_<id>_<n> -> .fallback/<id>"
    # (row 1631, measured by the Tracking app on KTH, 4 failures 15:02-15:44Z).
    build, _ = _make_cache(tmp_path, monkeypatch, flag=True)

    async def go():
        a, b = await build(), await build()
        calls = [
            c.get_model_package(MODEL, stage=False, allow_unpublished=False)
            for c in (a, b, a, b, a, b, a, b)
        ]
        return await asyncio.gather(*calls)

    pkgs = _run(go())
    dirs = {p.cache_fallback["served_dir"] for p in pkgs}
    assert len(dirs) == 1
    serve_dir = Path(dirs.pop())
    for name, data in FILES.items():
        assert (serve_dir / name).read_bytes() == data
    # no tmp copy is left behind
    assert [p.name for p in serve_dir.parent.iterdir()] == [serve_dir.name]


def test_a_second_request_reuses_the_copy_without_touching_it(tmp_path, monkeypatch):
    build, _ = _make_cache(tmp_path, monkeypatch, flag=True)

    async def go():
        c = await build()
        p1 = await c.get_model_package(MODEL, stage=False, allow_unpublished=False)
        ino = {
            n: (Path(p1.cache_fallback["served_dir"]) / n).stat().st_ino for n in FILES
        }
        p2 = await c.get_model_package(MODEL, stage=False, allow_unpublished=False)
        ino2 = {
            n: (Path(p2.cache_fallback["served_dir"]) / n).stat().st_ino for n in FILES
        }
        return p1, p2, ino, ino2

    p1, p2, ino, ino2 = _run(go())
    assert p1.cache_fallback["reused_serving_copy"] is False
    assert p2.cache_fallback["reused_serving_copy"] is True
    assert ino == ino2  # same files: nothing was deleted or rebuilt under a reader
    assert p2.cache_fallback["files"] == p1.cache_fallback["files"]


def test_a_truncated_serving_copy_is_not_reused(tmp_path, monkeypatch):
    build, _ = _make_cache(tmp_path, monkeypatch, flag=True)

    async def go():
        c = await build()
        p1 = await c.get_model_package(MODEL, stage=False, allow_unpublished=False)
        d = Path(p1.cache_fallback["served_dir"])
        (d / "weights.pt").write_bytes(b"short")
        return c, d

    c, d = _run(go())
    assert ModelCache._load_serving_record(d) is None

    async def again():
        return await c.get_model_package(MODEL, stage=False, allow_unpublished=False)

    p = _run(again())  # rebuilt, not stuck on the damaged copy
    assert p.cache_fallback["reused_serving_copy"] is False
    assert (d / "weights.pt").read_bytes() == FILES["weights.pt"]
