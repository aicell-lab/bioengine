"""A model that was looked at a moment ago is not looked at again for the next image.
Each question goes to the one server that everybody shares. A change of a model has
to be noticed all the same, a minute later at the latest."""

import asyncio
import sys
import types
from pathlib import Path

import httpx
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import entry  # noqa: E402
import model_cache.cache as cache_module  # noqa: E402

_ENTRY = entry.EntryDeployment.func_or_class
_RDF = b"{format_version: 0.4.10, inputs: [], outputs: []}"


@pytest.fixture
def service(tmp_path, monkeypatch):
    """The real service in front of a zoo that writes down what it is asked."""
    zoo = types.SimpleNamespace(asked=[], files={"rdf.yaml": (_RDF, 1.0)}, now=1000.0)
    zoo.status, zoo.slow = "published", 0

    def answer(request):
        path = request.url.path.removeprefix("/bioimage-io/artifacts/")
        if path.startswith("test-report"):  # kept for 300 s, not part of this
            return httpx.Response(404, json={"detail": "not found"})
        zoo.asked.append(path)
        zoo.now += zoo.slow
        if path == "m":
            return httpx.Response(200, json={"manifest": {"status": zoo.status}})
        name = path.removeprefix("m/files/")
        if not name:
            return httpx.Response(
                200,
                json=[
                    {"name": n, "type": "file", "size": len(c), "last_modified": d}
                    for n, (c, d) in zoo.files.items()
                ],
            )
        if name not in zoo.files:
            return httpx.Response(404, json={"detail": "not found"})
        return httpx.Response(200, content=zoo.files[name][0])

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **_: client(transport=httpx.MockTransport(answer))
    )
    monkeypatch.setattr(cache_module, "monotonic", lambda: zoo.now)

    async def go(steps):
        inst = object.__new__(_ENTRY)
        inst.model_cache = entry.ModelCache(cache_size_in_gb=1, replica_id="a")
        inst.server_url = "https://hypha.aicell.io"
        inst._infer_jobs, inst._test_jobs, inst._inference_check_memo = {}, {}, {}
        inst._inference_dir = tmp_path / "requests"
        inst._inference_dir.mkdir()
        inst.ran, inst.versions = [], []

        async def run(rdf_path, remote_modified, **_):
            inst.ran.append(Path(rdf_path).read_bytes())
            inst.versions.append(remote_modified)

        inst._dispatch_predict = run

        async def infer(cache="check"):
            zoo.asked.clear()
            args = dict.fromkeys(
                "weights_format default_blocksize_parameter preprocessing "
                "postprocessing".split()
            )
            image = np.zeros((1, 1, 8, 8), "float32")
            id_ = await inst.infer(
                model_id="m",
                inputs=image,
                sample_id="s",
                cache=cache,
                return_download_url=False,
                **args,
            )
            await inst._infer_jobs[id_]["_task"]
            job = inst._infer_jobs[id_]
            assert "checks_skipped" not in job or not job["checks_skipped"]
            return job["state"], list(zoo.asked)

        await steps(infer, inst)

    zoo.play = lambda steps: asyncio.run(asyncio.wait_for(go(steps), 20))
    return zoo


def test_the_second_image_asks_nothing(service):
    async def steps(infer, inst):
        state, asked = await infer()
        assert state == "completed" and "m" in asked and "m/files/" in asked
        for _ in range(3):
            assert await infer() == ("completed", [])
        assert await infer(cache="reuse") == ("completed", [])
        # The GPU part knows by this number that it has the model already.
        assert inst.versions == [1.0] * 5

    service.play(steps)


def test_a_change_is_noticed_after_a_minute(service):
    async def steps(infer, inst):
        await infer()
        new = _RDF + b" # new"
        service.files = {"rdf.yaml": (new, 2.0)}
        service.now += 59
        await infer()
        assert inst.ran[-1] == _RDF
        service.now += 2
        state, asked = await infer()
        assert state == "completed" and "m/files/" in asked and inst.ran[-1] == new

    service.play(steps)


def test_a_busy_model_is_looked_at_every_minute(service):
    """The minute counts from the last look, not from the last use."""

    async def steps(infer, inst):
        looks = 0
        for _ in range(10):
            looks += "m/files/" in (await infer())[1]
            service.now += 20
        assert looks == 4

    service.play(steps)


def test_a_model_that_is_taken_down_stops_within_a_minute(service):
    async def steps(infer, inst):
        await infer()
        service.status = "request-review"
        service.now += 61
        state, _ = await infer()
        assert state == "failed"
        state, _ = await infer()
        assert state == "failed", "a refusal is not a look that counts"

    service.play(steps)


def test_who_asks_for_everything_anew_gets_it(service):
    async def steps(infer, inst):
        await infer()
        state, asked = await infer(cache="skip")
        # Once for the check of the image, once for the copy.
        assert state == "completed" and asked.count("m/files/rdf.yaml") == 2
        assert "m" in asked and "m/files/" in asked

    service.play(steps)


def test_a_copy_that_was_removed_meanwhile_is_fetched_again(service, tmp_path):
    async def steps(infer, inst):
        await infer()
        await inst.model_cache._remove_package(tmp_path / "models" / "m")
        state, asked = await infer()
        assert state == "completed" and "m/files/" in asked

    service.play(steps)


def test_a_draft_is_always_looked_at(service):
    async def steps(infer, inst):
        for _ in range(2):
            service.asked.clear()
            async with await inst.model_cache.get_model_package("m", True, True):
                assert "m/files/" in service.asked

    service.play(steps)


def test_a_test_does_not_say_that_a_model_is_published(service):
    """A test runs for models in review too, and does not ask for their status."""

    async def steps(infer, inst):
        service.status = "request-review"
        async with await inst.model_cache.get_model_package("m", False, True):
            pass
        state, asked = await infer()
        assert state == "failed" and "m" in asked and inst.ran == []

    service.play(steps)


def test_the_cache_itself_fetches_everything_when_told_to(service):
    """Another image may look at the model just before the copy is asked for."""

    async def steps(infer, inst):
        await infer()
        service.asked.clear()
        async with await inst.model_cache.get_model_package("m", False, False, "skip"):
            assert service.asked == ["m", "m/files/", "m/files/rdf.yaml"]

    service.play(steps)


def test_a_test_always_looks(service):
    """Publish, then test: the report has to be about the new version."""

    async def steps(infer, inst):
        await infer()
        new = _RDF + b" # new"
        service.files = {"rdf.yaml": (new, 2.0)}
        async with await inst.model_cache.get_model_package("m", False, True) as p:
            assert p.package_path.joinpath("rdf.yaml").read_bytes() == new

    service.play(steps)


def test_the_minute_starts_before_the_look(service):
    """What changes while the zoo answers slowly is not seen by that look."""

    async def steps(infer, inst):
        service.slow = 10
        async with await inst.model_cache.get_model_package("m", False, False):
            assert service.now > 1000
        service.slow, service.now = 0, 1061.0
        service.asked.clear()
        async with await inst.model_cache.get_model_package("m", False, False):
            assert "m/files/" in service.asked

    service.play(steps)


def test_a_failed_renewal_is_not_forgotten(service):
    """The look before it does not count any more."""

    async def steps(infer, inst):
        await infer()
        service.status = "request-review"
        with pytest.raises(Exception):
            await inst.model_cache.get_model_package("m", False, False, "skip")
        with pytest.raises(Exception):
            await inst.model_cache.get_model_package("m", False, False)

    service.play(steps)


def test_the_description_is_the_one_that_the_run_uses(service):
    """A model may still carry its description under the old name as well."""

    async def steps(infer, inst):
        new = _RDF.replace(b"0.4.10", b"0.5.4")
        service.files["bioimageio.yaml"] = (new, 1.0)
        await infer()
        rdf = await inst._rdf_for_preflight("m")
        assert rdf["format_version"] == "0.5.4" and inst.ran == [new]

    service.play(steps)


@pytest.mark.parametrize("damaged", [b"{", b"\xff", b"", b"- 1"])
def test_a_damaged_description_here_is_asked_for(service, tmp_path, damaged):
    async def steps(infer, inst):
        await infer()
        (tmp_path / "models" / "m" / "rdf.yaml").write_bytes(damaged)
        service.asked.clear()
        assert (await inst._read_rdf_for_preflight("m"))[1] is None
        assert "m/files/rdf.yaml" in service.asked

    service.play(steps)
