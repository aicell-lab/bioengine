"""Four things that users met: a finished result that could not be fetched from a
Model Runner without a token, a refusal that outlived the repair of the model, an
image of which only the first page was read, and old environments that stayed."""

import asyncio
import os
import sys
import threading
import time
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parent))

import entry  # noqa: E402
import runtime  # noqa: E402

_ENTRY = entry.EntryDeployment.func_or_class


# --- a result that cannot be handed over ends the request


@pytest.fixture
def computed(tmp_path, monkeypatch):
    """A Model Runner with one computed request; the storage may be broken."""
    inst = object.__new__(_ENTRY)
    inst._inference_dir, inst._is_anonymous = tmp_path, False
    inst._infer_jobs, inst._test_jobs = {}, {}
    inst._UPLOAD_AGAIN_AFTER_S = 0
    inst.sent, inst.broken = [], []

    async def put(url, data):
        inst.sent.append(url)
        code = inst.broken.pop(0) if inst.broken else 200
        return httpx.Response(code, request=httpx.Request("PUT", url))

    async def link(file_type):
        if inst._is_anonymous:
            raise RuntimeError("Upload is unavailable")
        return {"upload_url": "https://store/x", "file_path": "temp/x.npy"}

    async def get(path):
        return "https://store/" + path

    inst.model_cache = SimpleNamespace(client=SimpleNamespace(put=put))
    inst.get_upload_url, inst._get_download_url = link, get

    def job(elements, links=False):
        j = inst._blank_infer_job("ij-1", "m", links)
        j.update(state="completed", completed_at=time.time())
        (tmp_path / "ij-1" / "output").mkdir(parents=True)
        np.save(tmp_path / "ij-1" / "output" / "o.npy", np.zeros(elements, "float32"))
        inst._infer_jobs["ij-1"] = j

    inst.job = job
    inst.ask = lambda: asyncio.run(inst.get_infer_status(request_id="ij-1"))
    return inst


def test_a_large_result_without_a_token_ends_the_request(computed):
    computed._is_anonymous = True
    computed.job(400_000)
    first, second = computed.ask(), computed.ask()
    assert first["state"] == second["state"] == "failed"
    assert "1600000 bytes" in first["error"] and "--hypha-token" in first["error"]
    assert first["error"] == second["error"] == second["result"]["error"]
    assert first["completed_at"]


def test_a_small_result_without_a_token_comes_back(computed):
    computed._is_anonymous = True
    computed.job(4)
    assert computed.ask()["result"]["o"].shape == (4,)


def test_a_large_result_with_a_token_is_a_link(computed):
    computed.job(400_000)
    assert computed.ask()["result"] == {"o": "https://store/temp/x.npy"}


def test_a_moment_without_the_storage_loses_nothing(computed):
    computed.broken = [503]
    computed.job(400_000)
    p = computed.ask()
    assert p["state"] == "completed" and p["result"]["o"] and len(computed.sent) == 2


def test_a_storage_that_stays_away_ends_the_request(computed):
    computed.broken = [503] * 9
    computed.job(400_000)
    p = computed.ask()
    assert p["state"] == "failed" and "503" in p["error"]
    computed.ask()
    assert len(computed.sent) == 2, "the next look does not try again"


def test_the_end_is_kept_for_a_new_replica(computed):
    computed._is_anonymous = True
    computed.job(400_000)
    computed.ask()
    computed._infer_jobs.clear()
    record = computed._load_infer_job_file(computed._inference_dir / "ij-1")
    assert record["state"] == "failed" and "too large" in record["result"]["error"]


@pytest.mark.parametrize("anonymous", [True, False])
def test_links_are_refused_at_once_without_a_token(computed, anonymous):
    computed._is_anonymous = anonymous
    call = computed.infer(
        model_id="m", inputs={}, cache="check", return_download_url=True
    )
    with pytest.raises(ValueError, match="with a token" if anonymous else "non-empty"):
        asyncio.run(call)


# --- a report speaks about one version of a model


@pytest.mark.parametrize(
    "report_about, published, refused",
    [
        (1.0, 1.0, True),
        (1.0, 2.0, False),  # the author has repaired it since
        (1.0, None, False),  # the zoo does not answer: let it try
        (None, 2.0, True),  # a report from before reports named the version
    ],
)
def test_a_report_refuses_only_the_version_it_is_about(
    tmp_path, report_about, published, refused
):
    inst = object.__new__(_ENTRY)
    inst._inference_check_memo, inst._unservable_path = {}, tmp_path / "none.json"
    check = {"status": "failed", "error": "ModuleNotFoundError: No module named 'sam3'"}
    report = {"inference_check": check}
    if report_about:
        report["latest_remote_modified"] = report_about

    async def read(alias, stage):
        return report

    async def version(model_id):
        if published is None:
            raise RuntimeError("no answer")
        return published

    inst._read_published_report = read
    inst.model_cache = SimpleNamespace(remote_package_version=version)
    rdf = {
        "config": {},
        "weights": {"pytorch_state_dict": {"dependencies": {"source": "e.yaml"}}},
    }
    for _ in range(2):  # the second time from memory
        error = asyncio.run(inst._unservable_environment_error("m", rdf))
        assert bool(error) == refused


# --- all pixels of an image


def _tiff(array, **how):
    buffer = BytesIO()
    tifffile.imwrite(buffer, array, **how)
    buffer.seek(0)
    return buffer


@pytest.mark.parametrize("dtype", ["uint8", "uint16", "float32"])
@pytest.mark.parametrize("layout", ["pages", "interleaved", "rows as pages"])
def test_two_channels_arrive_both(dtype, layout):
    image = (np.arange(70 * 90 * 2) % 251).reshape(70, 90, 2).astype(dtype)
    if layout == "pages":
        buffer = _tiff(np.moveaxis(image, -1, 0), ome=True, metadata={"axes": "CYX"})
    elif layout == "interleaved":
        buffer = _tiff(image, planarconfig="contig", photometric="minisblack")
    else:
        buffer = _tiff(image, ome=True, metadata={"axes": "CYX"})
    got = entry._decode_image(buffer, ".tif")
    assert got.dtype == dtype and np.array_equal(got, image)


def test_a_stack_arrives_whole():
    stack = np.random.default_rng(0).integers(0, 999, (12, 40, 50), "uint16")
    # A stack that nobody labelled says that it has 12 channels.
    for how in ({}, *({"ome": True, "metadata": {"axes": a}} for a in ("ZYX", "CYX"))):
        assert np.array_equal(entry._decode_image(_tiff(stack, **how), ".tiff"), stack)


@pytest.mark.parametrize("shape", [(40, 50), (40, 50, 3)])
def test_ordinary_images_are_read_as_before(shape):
    import imageio.v3 as iio

    image = np.random.default_rng(0).integers(0, 255, shape, "uint8")
    assert np.array_equal(entry._decode_image(_tiff(image), ".tif"), image)
    png = BytesIO(iio.imwrite("<bytes>", image, extension=".png"))
    assert np.array_equal(entry._decode_image(png, ".png"), image)


def test_what_tifffile_cannot_read_goes_the_old_way(monkeypatch):
    image = np.arange(200, dtype="uint8").reshape(10, 20)
    buffer = _tiff(image)

    def broken(b):
        b.read(7)
        raise ValueError("needs imagecodecs")

    monkeypatch.setattr(tifffile, "TiffFile", broken)
    assert np.array_equal(entry._decode_image(buffer, ".tif"), image)


# --- old environments


@pytest.mark.parametrize("ready_since_days, removed", [(0, False), (2, True)])
def test_environments_that_were_replaced_go_after_a_day(
    tmp_path, monkeypatch, ready_since_days, removed
):
    monkeypatch.setenv("HOME", str(tmp_path))
    root = tmp_path / ".model-runner-envs"
    text = (Path(runtime.__file__).parent / "requirements-cellpose3.txt").read_bytes()
    current = root / runtime._alt_venv_dirname("cellpose3", text)
    old = [root / "cellpose3", root / "cellpose3-0123456789ab", root / ".old-cellpose3"]
    others = [
        root / "nodeps-0123456789ab",
        root / "cellpose33",
        root / ".cellpose3.lock",
    ]
    for folder in [current, *old, *others]:
        (folder / "bin").mkdir(parents=True)
        (folder / ".ready").write_text("")
    then = time.time() - ready_since_days * 86400
    os.utime(current / ".ready", (then, then))
    inst = object.__new__(runtime.RuntimeDeployment.func_or_class)
    assert inst._ensure_alt_venv("cellpose3") == str(current / "bin" / "python")
    [t.join(10) for t in threading.enumerate() if t is not threading.current_thread()]
    assert [f.exists() for f in old] == [not removed] * 3
    assert all(f.exists() for f in [current, *others])
