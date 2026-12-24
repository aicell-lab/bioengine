"""No credential of a URL may reach a shared run record.

A record keeps the message of a failed run, and that message quotes the image it
could not read: signed URL, file name and all. File names hold spaces and
apostrophes, so whatever takes the signature out may not rely on finding the end of
the URL. These arms take the message from the app's REAL loader and failure path.
"""

from __future__ import annotations

import asyncio
import json
import random
import string

import httpx
import pytest

import entry
import training

SECRET = "S3cr3tS1gnature"
NAMES = ["cell.tif", "my cells.tif", "O'Brien.tif", 'the "best" one.tif', "a<b>, c.tif"]


def _before(text):
    """The rule this replaced, for "never worse than it was"."""
    if text.startswith(("http://", "https://")) and "?" in text:
        return text.split("?", 1)[0] + "?<redacted>"
    return text


async def _failed_run(monkeypatch, tmp_path, url, status):
    """A run whose image answers *status*; the record it leaves behind."""
    monkeypatch.setenv("HOME", str(tmp_path))
    cls = entry.EntryApp.func_or_class
    app = cls.__new__(cls)
    app._training_sem = asyncio.Semaphore(1)
    app._training_tasks = {}

    async def _reply(method, target, **kwargs):
        return httpx.Response(status, request=httpx.Request(method, target))

    app._http_retry = _reply
    sid = training.new_session_id()
    training.write_status(sid, status="PREPARING", model_type="cpsam")
    params = {"model_type": "cpsam", "val_fraction": 0.2, "patch_shape": (64, 64)}
    await cls._run_training(app, sid, "cpsam", [url], [url], None, None, params)
    return training.run_record(sid)


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("status", [403, 404])
async def test_a_refused_image_leaves_no_signature(monkeypatch, tmp_path, name, status):
    url = f"https://me:{SECRET}@s3.example/b/{name}?a=1&X-Amz-Signature={SECRET}"
    record = await _failed_run(monkeypatch, tmp_path, url, status)
    message = record["status"]["message"]
    assert record["status"]["status"] == "FAILED"
    assert SECRET not in json.dumps(record), message
    # It still says what failed, or the message is of no use to anybody.
    assert "s3.example" in message and str(status) in message, message


@pytest.mark.parametrize("name", NAMES)
async def test_an_unsupported_file_type_leaves_no_signature(
    monkeypatch, tmp_path, name
):
    url = f"https://s3.example/{name}.bmp?X-Amz-Signature={SECRET}"
    record = await _failed_run(monkeypatch, tmp_path, url, 200)
    assert SECRET not in json.dumps(record)
    assert ".bmp" in record["status"]["message"]


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize(
    "query",
    [
        f"X-Amz-Signature={SECRET}",
        f'd=attachment;filename="a b.tif"&X-Amz-Signature={SECRET}',
        f"note=it's a <test>\nline&sig={SECRET}",
        f"{SECRET}",
    ],
)
def test_a_value_that_IS_a_url_loses_everything_after_the_first_mark(name, query):
    url = f"https://h.example/{name}?{query}"
    assert training.redact_urls(url) == f"https://h.example/{name}?<redacted>"


def test_NOTHING_LEAKS_from_random_urls_in_random_texts():
    """Hand-picked cases missed the forms that leaked, twice."""
    rng = random.Random(20261223)
    odd = string.ascii_letters + string.digits + " '\"<>()[]{},;:!@$%&=+-_.~|\\^`é"

    def some(alphabet, most):
        return "".join(rng.choice(alphabet) for _ in range(rng.randint(0, most)))

    frames = [
        "{}",
        "Client error '403 Forbidden' for url '{}'\nFor more information check: x",
        'Source "{}" could not be read (HTTP 404). It may never have been uploaded',
        "<{}>, then https://other.example/p?q=2.",
        "({})",
        "url={}",
        "tried http://first.example/a and {}",
    ]
    for _ in range(20_000):
        user = ""
        if rng.random() < 0.5:
            inner = some("".join(c for c in odd if c not in " "), 6)
            user = f"me:{inner}{SECRET}{inner}@"
        path = "/" + some(odd, 14)
        marks = some(odd, 14)
        query = (
            f"?{marks}&X-Amz-Signature={SECRET}"
            if rng.random() < 0.7
            else (f"?X-Amz-Signature={SECRET}")
        )
        text = rng.choice(frames).format(
            f"{rng.choice(['https', 'http', 'HTTPS'])}://{user}h.example{path}{query}"
        )
        # The length limit on a status message can cut anywhere behind the host.
        if rng.random() < 0.2:
            text = text[: rng.randint(text.index("h.example"), len(text))]
        out = training.redact_urls(text)
        assert SECRET not in out, (text, out)
        assert training.redact_urls(out) == out, (text, out)
        if SECRET not in _before(text):
            assert SECRET not in out


@pytest.mark.parametrize(
    "text",
    [
        "CUDA out of memory. Tried to allocate 2 GiB; is another run using it?",
        "ValueError: patch_shape=(64, 64) & n_epochs=3 (see issue #12)",
        "see https://docs.example/errors#gpu for help. Why? The GPU is full.",
        "could not reach https://h.example:8080",
        "could not reach 'https://h.example:8080'",
        "saved to /home/user/my cells/a&b=c.tif",
    ],
)
def test_an_ordinary_message_is_kept_as_it_is(text):
    assert training.redact_urls(text) == text


@pytest.mark.parametrize(
    "text, expected",
    [
        (f"https://me:pa@{SECRET}@h.example/a", "https://<redacted>@h.example/a"),
        (f"https://me:it's{SECRET}@h.example/a", "https://<redacted>@h.example/a"),
        # Cut off by the length limit before its "@".
        (f"could not read https://me:{SECRET}", "could not read https://<redacted>"),
        (
            f"back at https://h.example/cb#access_token={SECRET} now",
            "back at https://h.example/cb#<redacted> now",
        ),
        (
            f"https://a.example/1,https://b.example/2?t={SECRET}",
            "https://a.example/1,https://b.example/2?<redacted>",
        ),
    ],
)
def test_the_less_usual_places(text, expected):
    assert training.redact_urls(text) == expected
