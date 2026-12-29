"""The app belongs to the Hypha server of its worker, and gives freed memory back."""

import ast
import asyncio
import os
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).parent
PUBLIC = "https://hypha.aicell.io"


INSIDE = "http://hypha-server.hypha.svc.cluster.local:9520"


@pytest.mark.parametrize(
    "given, server, own",
    [
        (None, PUBLIC, "hypha.aicell.io"),
        ("", PUBLIC, "hypha.aicell.io"),
        (PUBLIC + "/", PUBLIC, "hypha.aicell.io"),
        ("https://mine.example", "https://mine.example", "mine.example"),
        # Beside the server, by an address that no link carries.
        (INSIDE, INSIDE, "hypha.aicell.io"),
        (INSIDE, INSIDE, "public.example"),
    ],
)
def test_it_connects_to_the_server_the_WORKER_names_and_knows_its_LINKS(
    given, server, own
):
    env = {k: v for k, v in os.environ.items() if k != "HYPHA_SERVER_URL"}
    if given is not None:
        env["HYPHA_SERVER_URL"] = given
    links = [
        f"https://{own}/s3/bucket/w.pt?X-Amz-Signature=S",
        "https://hypha.aicell.io/s3/bucket/w.pt?X-Amz-Signature=S",
        "https://hypha.aicell.io/ws/artifacts/a/files/w.pt",
        "https://s3.store.example/bucket/w.pt?X-Amz-Signature=S",
    ]
    code = f"import pool_links as p; print(p.SERVER_URL, *map(p.way_of, {links!r}))"
    out = subprocess.run(
        [sys.executable, "-c", code], cwd=HERE, env=env, capture_output=True, text=True
    )
    want = [server, "server", "server", "server", "direct"]
    assert out.stdout.split() == want, out.stderr


def test_the_entry_connects_to_NO_OTHER_server():
    """Three connections, and none names an address of its own."""
    tree = ast.parse((HERE / "entry.py").read_text())
    used = [
        ast.unparse(value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Dict)
        for key, value in zip(node.keys, node.values)
        if isinstance(key, ast.Constant) and key.value == "server_url"
    ]
    assert used == ["pool_links.SERVER_URL"] * 3


@pytest.mark.asyncio
async def test_memory_is_given_back_BEFORE_it_is_counted_but_not_during_a_merge(
    monkeypatch,
):
    import runtime_cellpose as rc

    cls = getattr(rc.CellposeRuntime, "func_or_class", rc.CellposeRuntime)
    one, order = cls.__new__(cls), []
    one._soup_sem, one._soup_idle_rss = asyncio.Semaphore(1), 7
    monkeypatch.setattr(
        cls, "_give_memory_back", staticmethod(lambda: order.append("given back"))
    )
    first = await one.soup_memory_budget()
    assert order == ["given back"] and first["soup_in_flight"] is False
    async with one._soup_sem:
        busy = await one.soup_memory_budget()
    assert order == ["given back"] and busy["soup_in_flight"] is True


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="glibc")
def test_freed_memory_really_LEAVES_the_process():
    """Many small pieces freed between ones that stay: glibc keeps them until asked."""
    code = """
import runtime_cellpose as rc
cls = getattr(rc.CellposeRuntime, "func_or_class", rc.CellposeRuntime)
def held():
    for l in open("/proc/self/status"):
        if l.startswith("RssAnon"): return int(l.split()[1]) / 1024
a = [bytearray(100_000) for _ in range(4000)]
last = bytearray(1000)
del a[::1]
before = held(); cls._give_memory_back(); print(before - held())
"""
    env = {**os.environ, "MALLOC_MMAP_THRESHOLD_": "1000000000"}
    env["MALLOC_TRIM_THRESHOLD_"] = "100000000000"
    out = subprocess.run(
        [sys.executable, "-c", code], cwd=HERE, env=env, capture_output=True, text=True
    )
    assert out.stdout.strip(), out.stderr[-500:]
    assert float(out.stdout) > 300, out.stdout
