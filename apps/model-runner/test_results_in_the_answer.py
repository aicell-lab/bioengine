"""A result of up to 4 MB is in the answer itself when the image came as an array.
Everybody who sends an address gets what he got before, because over plain HTTP an
array is an error."""

import asyncio
import json
import shutil
import sys
import time
import types
from pathlib import Path

import httpx
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import entry  # noqa: E402

_ENTRY = entry.EntryDeployment.func_or_class
_LIMIT = 4 * 1024 * 1024
_IMAGE = np.zeros((1, 1, 8, 8), "float32")


@pytest.fixture
def runner(tmp_path):
    """The real infer and get_infer_status; the runtime writes ``net.size`` bytes."""
    net = types.SimpleNamespace(size=2_000_000, links=0, parts=1)

    def new_replica():
        inst = object.__new__(_ENTRY)
        inst._inference_dir, inst._is_anonymous = tmp_path, False
        inst._infer_jobs, inst._test_jobs = {}, {}

        async def put(url, data):
            net.links += 1
            return httpx.Response(200, request=httpx.Request("PUT", url))

        async def link(file_type):
            if inst._is_anonymous:
                raise RuntimeError("Upload is unavailable")
            return {"upload_url": "https://store/x", "file_path": "temp/x.npy"}

        async def get(path):
            return "https://store/" + path

        async def nothing(*_, **__):
            return None

        async def read(model_id):
            return None, {"error": "x"}

        async def load(source):
            return _IMAGE

        async def execute(job, **_):
            request_id = job["job_id"]
            folder = tmp_path / request_id / "output"
            folder.mkdir(parents=True)
            for i in range(net.parts):
                part = np.full(net.size // net.parts // 4, i + 0.5, "float32")
                np.save(folder / f"o{i}.npy", part)
            job.update(state="completed", completed_at=time.time())
            await inst._persist_infer_job(job)

        inst.model_cache = types.SimpleNamespace(client=types.SimpleNamespace(put=put))
        inst.get_upload_url, inst._get_download_url = link, get
        inst._read_rdf_for_preflight, inst._execute_infer = read, execute
        inst._unservable_environment_error = nothing
        inst._load_image_from_source = load
        return inst

    net.new_replica, net.inst = new_replica, new_replica()

    async def ask(inputs, **how):
        args = dict.fromkeys(
            "weights_format default_blocksize_parameter preprocessing "
            "postprocessing".split()
        )
        how = {"return_download_url": False, **how}
        id_ = await net.inst.infer(
            model_id="m", inputs=inputs, sample_id="s", cache="check", **args, **how
        )
        await net.inst._infer_jobs[id_]["_task"]
        net.id = id_
        return await net.inst.get_infer_status(request_id=id_)

    net.ask = lambda inputs, **how: asyncio.run(ask(inputs, **how))
    net.look = lambda: asyncio.run(net.inst.get_infer_status(request_id=net.id))
    return net


def _is_array(progress, size):
    result = progress["result"]
    assert progress["state"] == "completed" and progress["error"] is None
    assert sum(a.nbytes for a in result.values()) == size
    return all(isinstance(a, np.ndarray) for a in result.values())


@pytest.mark.parametrize("image", [_IMAGE, {"raw": _IMAGE}, {"a": _IMAGE, "b": "u"}])
@pytest.mark.parametrize("size", [400, 300_000, 2_000_000, _LIMIT])
def test_who_sends_an_array_gets_arrays(runner, image, size):
    runner.size = size
    assert _is_array(runner.ask(image), size)
    assert _is_array(runner.look(), size), "and again at the next look"
    assert runner.links == 0


def test_all_parts_together_have_the_limit(runner):
    runner.parts, runner.size = 2, _LIMIT
    assert _is_array(runner.ask(_IMAGE), _LIMIT)
    runner.size = _LIMIT + 8
    assert set(runner.ask(_IMAGE)["result"].values()) == {"https://store/temp/x.npy"}


@pytest.mark.parametrize("image", ["https://x/i.tif", "temp/i.npy", {"raw": "temp/i"}])
def test_who_sends_an_address_gets_what_he_got_before(runner, image):
    """He may be a caller over plain HTTP, where an array is an error."""
    assert runner.ask(image)["result"] == {"o0": "https://store/temp/x.npy"}
    json.dumps(runner.look())
    runner.size = 400
    assert _is_array(runner.ask(image), 400)


def test_who_asks_for_links_gets_links(runner):
    progress = runner.ask(_IMAGE, return_download_url=True)
    assert progress["result"] == {"o0": "https://store/temp/x.npy"}


def test_without_a_token_four_megabytes_are_possible(runner):
    runner.inst._is_anonymous = True
    assert _is_array(runner.ask(_IMAGE), 2_000_000)
    runner.size = _LIMIT + 4
    progress = runner.ask(_IMAGE)
    assert progress["state"] == "failed" and "4194304" in progress["error"]
    runner.size = 300_000
    progress = runner.ask("https://x/i.tif")
    assert progress["state"] == "failed" and "262656" in progress["error"]


def test_results_are_not_kept_in_memory(runner):
    """Jobs live for an hour, and the replica has 4 GB."""
    runner.ask(_IMAGE)
    job = runner.inst._infer_jobs[runner.id]
    assert job["result"] is None


@pytest.mark.parametrize("looked", [True, False])
def test_a_new_replica_answers_the_same(runner, looked):
    progress = runner.ask(_IMAGE)
    old = runner.inst
    if not looked:
        old._infer_jobs[runner.id]["_result_materialized"] = False
    runner.inst = runner.new_replica()
    folder = runner.inst._inference_dir / runner.id
    runner.inst._infer_jobs[runner.id] = runner.inst._load_infer_job_file(folder)
    again = runner.look()
    assert _is_array(again, 2_000_000)
    assert np.array_equal(again["result"]["o0"], progress["result"]["o0"])
    assert runner.links == 0


def test_a_result_that_is_gone_is_an_error_and_no_empty_success(runner):
    runner.ask(_IMAGE)
    shutil.rmtree(runner.inst._inference_dir / runner.id / "output")
    for _ in range(2):
        progress = runner.look()
        assert progress["state"] == "failed"
        assert "send the image again" in progress["error"]
        assert progress["result"] == {"error": progress["error"]}


def test_the_first_look_reads_the_files_once(runner, monkeypatch):
    read, load = [], np.load
    monkeypatch.setattr(entry.np, "load", lambda f: read.append(f) or load(f))
    runner.ask(_IMAGE)
    assert len(read) == 1
    runner.look()
    assert len(read) == 2
    assert "_just_read" not in runner.inst._infer_jobs[runner.id]


def test_the_mixed_way_is_named_where_callers_read(runner):
    for text in (_ENTRY.infer.__doc__, _ENTRY.get_infer_status.__doc__):
        text = " ".join(text.split())
        assert "over plain HTTP" in text and "an array and" in text
        assert "return_download_url=True" in text


def test_the_log_names_the_limit_that_held(runner, caplog):
    caplog.set_level("INFO")
    runner.size = _LIMIT + 4
    runner.ask(_IMAGE)
    assert "limit of 4194304 bytes" in caplog.text
    runner.ask("https://x/i.tif")
    assert "limit of 262656 bytes" in caplog.text
