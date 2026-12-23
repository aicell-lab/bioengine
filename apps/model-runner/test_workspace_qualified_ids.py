"""A model id may name its workspace, and the cache keys on both halves.

Before this, every artifact URL in the app wrote out ``bioimage-io`` AND
``https://hypha.aicell.io`` as literals, and the cache stored a model under its
bare alias. Three consequences, all silent:

* a model in any other workspace was unreachable — the id was split on ``/``
  only to THROW THE WORKSPACE AWAY and look the alias up in the public
  collection;
* a runner deployed against a private Hypha connected to that server for RPC
  and then fetched its models over HTTP from the public one;
* two models sharing an alias in different workspaces would share one cache
  directory, so the second to arrive would serve the first one's weights.

The fix is a chokepoint: ``_normalize_model_id`` returns ``(workspace, alias)``
and ``ModelCache.get_model_package`` qualifies its argument ONCE, so every id
below that line is ``workspace/alias``. That invariant is what the cache path,
the artifact URL and the cross-replica marker keys all derive from — and the
tests here are mostly about the places where deriving them is NOT free:

* a ``/`` inside a FLAT filename names a directory nobody created, so the
  download markers must use a flattened key;
* the claiming replica and the waiting replica must compute the SAME marker
  path, which they did not when one built it from the id and the other from
  the package directory;
* eviction enumerated the cache one level deep, which under the new layout
  enumerates WORKSPACES, finds no metadata and reports an empty cache — i.e.
  it silently stops evicting anything;
* an existing cache is keyed by bare alias, so without a migration every model
  already on disk becomes invisible and is downloaded again.

A NOTE ON THE ERROR SPLIT. The ruling this implements asked for "the two
distinguishable 404s" to separate an unknown workspace from an unknown model.
Measured against hypha.aicell.io on 2026-12-07, there is no such pair: an
unknown alias and an unknown workspace both answer ``{"detail": "Artifact not
found"}`` on the artifact endpoint, the file-listing endpoint and the
single-file endpoint alike. (The pair that DOES differ separates a missing file
inside a real artifact from a missing artifact, which ``is_artifact_absent``
already handled.) The workspace half therefore gets its own probe,
``GET /<workspace>/services``, which was measured to answer 200 for a
reachable workspace and 404 "does not exist or is not accessible" for one that
is not. ``test_is_artifact_absent_*`` below pins both measured bodies so a
future reader does not have to re-derive this.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path
from typing import Optional

import pytest

import entry
from model_cache.cache import (
    ModelCache,
    UnknownModelError,
    UnknownWorkspaceError,
    is_artifact_absent,
)

# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------


def _entry_cls():
    """The entry class, whether or not ``@bioengine.app`` wrapped it.

    Reading the wrong one raises AttributeError, which reports as an ERROR
    rather than a failed assertion, so an arm would go red for the wrong
    reason.
    """
    obj = entry.EntryDeployment
    return getattr(obj, "func_or_class", obj)


def _normalize(given: str):
    """``_normalize_model_id`` without constructing a Ray deployment.

    It reads only the class attribute ``_MODELS_WORKSPACE``, so the class
    itself serves as ``self``. Passing ``None`` instead would raise
    AttributeError and the arm would go red for the wrong reason.
    """
    cls = _entry_cls()
    return cls._normalize_model_id(cls, given)


def _bare_cache(tmp_path: Path, workspace: str = "bioimage-io") -> ModelCache:
    """A ModelCache with no side effects, for the pure path/url helpers.

    ``__init__`` opens an httpx client and calls ``asyncio.create_task``, which
    raises outside a running loop — so constructing one normally would make
    every test here an async test for no benefit. These four attributes are
    everything the helpers under test read.
    """
    cache = ModelCache.__new__(ModelCache)
    cache.cache_dir = tmp_path
    cache.server_url = "https://hypha.example.org"
    cache.default_workspace = workspace
    cache.replica_id = "test-replica"
    return cache


class _FakeResponse:
    def __init__(self, status_code: int, text: str = ""):
        self.status_code = status_code
        self.text = text


# ----------------------------------------------------------------------
# the chokepoint: (workspace, alias)
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "given,expected",
    [
        # A bare alias keeps resolving against the public collection.
        ("affable-shark", ("bioimage-io", "affable-shark")),
        # The public prefix was the ONLY one the old code understood, and it
        # stripped it; the result has to be identical.
        ("bioimage-io/affable-shark", ("bioimage-io", "affable-shark")),
        # The case that was impossible before.
        ("my-lab/my-model", ("my-lab", "my-model")),
        # More than one slash: only the FIRST separates workspace from alias,
        # because an alias may contain one and a workspace may not.
        ("my-lab/a/b", ("my-lab", "a/b")),
    ],
)
def test_normalize_model_id_splits_workspace_from_alias(given, expected):
    assert _normalize(given) == expected


@pytest.mark.parametrize("given", ["/alias", "ws/", "/"])
def test_a_degenerate_id_is_left_exactly_as_it_was_treated_before(given):
    """Half an id is not reinterpreted — it is passed through to 404 as before.

    ``"/alias"`` is nonsense, and the old code made nonsense of it too: it
    stripped nothing and built ``.../artifacts//alias/files/``. Guessing an
    intention here would change behaviour for an input nobody meant to send,
    so the empty half falls back to the default workspace and the string
    travels on unaltered.
    """
    workspace, alias = _normalize(given)
    assert (workspace, alias) == ("bioimage-io", given)


def _hardcoded_artifact_urls(path: Path) -> list:
    """String literals in ``path`` that build an artifact URL path.

    Parsed, not grepped, and not tokenized either. Both files QUOTE the
    measured 404 responses — URLs and all — in their comments and docstrings,
    so a substring scan over the file text matches the DOCUMENTATION of the
    defect and reports it as the defect. Two earlier shapes of this check did
    exactly that: the plain ``in text`` scan, and a tokenizer version whose
    "is this a docstring" test looked for ``=`` on the token's line, not
    knowing that for a multi-line string ``tok.line`` is the WHOLE string —
    so one ``allow_unpublished=True`` inside a docstring made it read as code.

    The AST has no comments at all, and a docstring is structurally
    identifiable: the first statement of a module, class or function, being a
    bare string expression. Everything else that holds a string is code.
    """
    import ast

    tree = ast.parse(path.read_text())
    docstrings = set()
    for node in ast.walk(tree):
        if not isinstance(
            node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            continue
        first = node.body[0] if node.body else None
        if (
            isinstance(first, ast.Expr)
            and isinstance(first.value, ast.Constant)
            and isinstance(first.value.value, str)
        ):
            docstrings.add(id(first.value))

    found = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Constant) or not isinstance(node.value, str):
            continue
        if id(node) in docstrings or "/artifacts" not in node.value:
            continue
        found.append((node.lineno, node.value))
    return found


def test_the_app_no_longer_hardcodes_the_public_workspace_in_a_url():
    """The regression this whole change exists to prevent.

    Five sites wrote ``bioimage-io/artifacts`` out as a literal. A new one
    would compile, pass every behavioural test that only uses public models,
    and silently make another workspace unreachable again.
    """
    offenders = []
    for name in ("entry.py", "model_cache/cache.py"):
        path = Path(__file__).parent / name
        offenders += [
            f"{name}:{lineno}: {text}"
            for lineno, text in _hardcoded_artifact_urls(path)
            if "bioimage-io" in text
        ]
    assert not offenders, (
        "an artifact URL is built with the public workspace written in; use "
        "_artifact_file_url / _artifact_base so the id's own workspace is "
        "used:\n" + "\n".join(offenders)
    )


def test_that_scan_can_actually_fail():
    """A scan whose pattern stops matching reports clean and says nothing.

    So hand it a file that genuinely does hardcode the workspace, in the shape
    the five removed sites used, and require a hit.
    """
    import tempfile

    sample = 'def f(m):\n    return f"https://h/bioimage-io/artifacts/{m}/files/"\n'
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "offender.py"
        path.write_text(sample)
        hits = [t for _, t in _hardcoded_artifact_urls(path) if "bioimage-io" in t]
    assert hits, "the hardcoded-URL scan matches nothing and would pass on anything"


# ----------------------------------------------------------------------
# the host
# ----------------------------------------------------------------------


def test_server_url_comes_from_the_worker_not_from_a_literal(monkeypatch):
    monkeypatch.setenv("HYPHA_SERVER_URL", "https://hypha.my-lab.example/")
    # The trailing slash is stripped: every URL below it interpolates
    # "{server_url}/{workspace}/..." and a doubled slash is a different path.
    assert _entry_cls()._resolve_server_url() == "https://hypha.my-lab.example"


def test_server_url_falls_back_to_the_public_host_when_the_worker_injects_none(
    monkeypatch,
):
    monkeypatch.delenv("HYPHA_SERVER_URL", raising=False)
    assert _entry_cls()._resolve_server_url() == "https://hypha.aicell.io"


def test_an_empty_env_var_is_not_a_server_url(monkeypatch):
    """An empty value must not produce URLs rooted at "/..." .

    ``os.environ`` can hold an empty string, and an empty ``HYPHA_SERVER_URL``
    is the worker saying nothing rather than naming the empty host.
    """
    monkeypatch.setenv("HYPHA_SERVER_URL", "")
    assert _entry_cls()._resolve_server_url() == "https://hypha.aicell.io"


def test_the_cache_takes_the_host_from_its_caller(tmp_path):
    cache = _bare_cache(tmp_path)
    assert cache._artifact_base("my-lab/my-model") == (
        "https://hypha.example.org/my-lab/artifacts/my-model"
    )


def test_an_unqualified_id_inside_the_cache_still_reaches_the_public_workspace(
    tmp_path,
):
    """The invariant is established by ``get_model_package``, not enforced by it.

    Every other method on the class can be — and in this suite is — called
    with a bare alias. If splitting an id used ``partition`` alone, a bare
    ``"affable-shark"`` would answer ``("affable-shark", "")``: a workspace
    named after the model and no alias at all, and the URL built from it would
    be ``<server>/affable-shark/artifacts/``. Nothing raises; the model simply
    404s for a reason that has nothing to do with the request.
    """
    cache = _bare_cache(tmp_path)
    assert cache._split("affable-shark") == ("bioimage-io", "affable-shark")
    assert cache._artifact_base("affable-shark") == (
        "https://hypha.example.org/bioimage-io/artifacts/affable-shark"
    )


def test_the_artifact_file_url_carries_the_ids_own_workspace():
    url = _entry_cls()._artifact_file_url
    inst = type("E", (), {"server_url": "https://hypha.example.org"})()
    assert url(inst, "my-lab", "my-model", "rdf.yaml") == (
        "https://hypha.example.org/my-lab/artifacts/my-model/files/rdf.yaml"
    )


# ----------------------------------------------------------------------
# qualification inside the cache
# ----------------------------------------------------------------------


def test_qualify_fills_in_the_default_workspace(tmp_path):
    cache = _bare_cache(tmp_path)
    assert cache._qualify("affable-shark") == "bioimage-io/affable-shark"
    assert cache._qualify("my-lab/m") == "my-lab/m"
    # An explicit workspace is what the entry passes, and it wins: the entry
    # has already split the id, so its alias half must not be re-parsed.
    assert cache._qualify("m", "my-lab") == "my-lab/m"


def test_split_is_the_inverse_of_qualify(tmp_path):
    cache = _bare_cache(tmp_path)
    assert cache._split("my-lab/my-model") == ("my-lab", "my-model")
    assert cache._split("my-lab/a/b") == ("my-lab", "a/b")


def test_a_qualified_id_is_two_path_components_under_the_cache(tmp_path):
    cache = _bare_cache(tmp_path)
    path = cache._package_dir(cache._qualify("affable-shark"))
    assert path == tmp_path / ".ws-bioimage-io" / "affable-shark"


def test_one_alias_in_two_workspaces_is_two_cache_entries(tmp_path):
    """The silent data fault the old layout allowed.

    Two different models with the same alias shared one directory, so the
    second to be requested found the first one's files already present, read
    them as up to date, and served THEM.
    """
    cache = _bare_cache(tmp_path)
    a = cache._package_dir(cache._qualify("lab-a/unet"))
    b = cache._package_dir(cache._qualify("lab-b/unet"))
    assert a != b
    assert a.name == b.name == "unet"


# ----------------------------------------------------------------------
# flat keys: the markers that live BESIDE the model directories
# ----------------------------------------------------------------------


def test_a_flat_key_is_one_path_component(tmp_path):
    cache = _bare_cache(tmp_path)
    key = cache._flat_key("my-lab/my-model")
    assert "/" not in key


def test_two_ids_never_collide_on_one_flat_key(tmp_path):
    cache = _bare_cache(tmp_path)
    # These two are what a naive ``replace("/", "-")`` would merge, and
    # merging them means one model's download marker releases another's.
    assert cache._flat_key("my-lab/my-model") != cache._flat_key("my-lab-my-model")


@pytest.mark.parametrize("model_id", ["bioimage-io/affable-shark", "my-lab/my-model"])
def test_the_downloading_marker_sits_directly_in_the_cache_dir(tmp_path, model_id):
    """Both halves of the defect, in one assertion.

    * Interpolating the raw id gives ``.downloading_my-lab/my-model.lock`` —
      TWO components, naming a directory nothing creates, so the marker write
      fails and the download breaks.
    * Deriving it from the package directory instead (``package_dir.parent``,
      which is how the WAITER used to build it) puts it inside the workspace
      directory, where the claiming replica never wrote it — so the waiter
      sees no marker and no package and reports a live download as failed.
    """
    cache = _bare_cache(tmp_path)
    marker = cache._downloading_marker(model_id)
    assert marker.parent == cache.cache_dir
    assert len(marker.relative_to(cache.cache_dir).parts) == 1
    assert marker.name.startswith(".downloading_")
    assert marker.name.endswith(".lock")


def test_the_temp_download_dir_sits_directly_in_the_cache_dir(tmp_path):
    cache = _bare_cache(tmp_path)
    temp = cache._temp_download_dir("my-lab/my-model", 1_700_000_000.5)
    assert temp.parent == cache.cache_dir
    assert len(temp.relative_to(cache.cache_dir).parts) == 1


def test_the_temp_directory_is_keyed_on_the_whole_qualified_id(tmp_path):
    """Two workspaces sharing an alias must not share a temp directory."""
    cache = _bare_cache(tmp_path)
    start = 1_700_000_000.123456
    assert cache._temp_download_dir("my-lab/m", start) != cache._temp_download_dir(
        "other-lab/m", start
    )


def _claim_like_the_claimer(cache, model_id: str, start_time: float) -> Path:
    """Write the marker exactly where ``_create_package`` writes it."""
    marker = cache._downloading_marker(model_id)
    marker.write_text(
        json.dumps({"replica_id": "other-replica", "start_time": start_time})
    )
    return marker


def test_the_waiter_sees_another_replicas_download_finish(tmp_path):
    """Drive the real ``_wait_for_download_completion``, not the path helpers.

    The claimer and the waiter are two replicas building one marker path. If
    the waiter derives it differently it finds no marker and no package, and
    reports a download that is still running as FAILED -- so the waiting
    replica starts a second download of the same model. Every helper-level arm
    stays GREEN when only the waiter is wrong (review round 3 on #1078).
    """
    cache = _bare_cache(tmp_path)
    cache.timeout_threshold = 240.0
    model_id = "my-lab/m"
    package_dir = cache._package_dir(model_id)
    marker = _claim_like_the_claimer(cache, model_id, time.time())

    async def other_replica_finishes():
        await asyncio.sleep(0.2)
        package_dir.mkdir(parents=True)
        marker.unlink()

    async def scenario():
        finisher = asyncio.create_task(other_replica_finishes())
        ok = await cache._wait_for_download_completion(
            model_id, package_dir, max_wait_time=30
        )
        await finisher
        return ok

    assert asyncio.run(scenario()) is True


def test_a_stale_download_is_cleaned_up_where_the_claimer_put_it(tmp_path):
    """The stale-marker branch must remove the temp directory the CLAIMER made.

    It used to derive that directory from ``package_dir.name``, which drops
    the workspace, so the cleanup looked for a directory nobody created and a
    dead replica's partial download leaked for ever.
    """
    cache = _bare_cache(tmp_path)
    cache.timeout_threshold = 240.0
    model_id = "my-lab/m"
    stale_start = time.time() - 1000.0
    _claim_like_the_claimer(cache, model_id, stale_start)
    temp_dir = cache._temp_download_dir(model_id, stale_start)
    temp_dir.mkdir()
    (temp_dir / "partial.bin").write_bytes(b"\x00")

    ok = asyncio.run(
        cache._wait_for_download_completion(
            model_id, cache._package_dir(model_id), max_wait_time=30
        )
    )

    assert ok is False
    assert not temp_dir.exists(), "the dead replica's partial download leaked"


# ----------------------------------------------------------------------
# migration of an existing, bare-alias cache
# ----------------------------------------------------------------------


def _make_model_dir(root: Path, *parts: str, rdf: str = "bioimageio.yaml") -> Path:
    d = root.joinpath(*parts)
    d.mkdir(parents=True, exist_ok=True)
    (d / rdf).write_text("name: a model\n")
    (d / "weights.bin").write_bytes(b"\x00\x01\x02")
    (d / ".last_access").write_text("1700000000.0")
    (d / ".file_metadata.json").write_text('{"weights.bin": 1700000000.0}')
    return d


def test_an_existing_cache_is_migrated_rather_than_orphaned(tmp_path):
    """Without this, every model already on disk re-downloads.

    That is the cost this cache exists to avoid, and nothing would report it:
    the models are simply not found and fetched again.
    """
    _make_model_dir(tmp_path, "affable-shark")
    cache = _bare_cache(tmp_path)
    cache._migrate_flat_cache_layout()

    moved = tmp_path / ".ws-bioimage-io" / "affable-shark"
    assert moved.is_dir()
    assert (moved / "weights.bin").read_bytes() == b"\x00\x01\x02"
    assert (moved / ".file_metadata.json").exists()
    assert not (tmp_path / "affable-shark").exists()
    # And the migrated path is exactly where a bare id now resolves to.
    assert moved == cache._package_dir(cache._qualify("affable-shark"))


def test_a_legacy_model_under_rdf_yaml_is_migrated_too(tmp_path):
    """``affable-shark`` itself ships ``rdf.yaml`` and no ``bioimageio.yaml``.

    A migration that recognised only the newer name would leave exactly the
    most-used models behind.
    """
    _make_model_dir(tmp_path, "affable-shark", rdf="rdf.yaml")
    _bare_cache(tmp_path)._migrate_flat_cache_layout()
    assert (tmp_path / ".ws-bioimage-io" / "affable-shark" / "rdf.yaml").exists()


def test_the_constructor_migrates_before_it_reads_the_tree():
    """A migration nobody calls is not a migration.

    Every behavioural test here invokes ``_migrate_flat_cache_layout``
    directly, so all of them keep passing if the constructor stops calling it
    — and then every already-cached model goes invisible on the next replica
    start while the suite stays green. ``__init__`` cannot be run in a unit
    test (it opens an httpx client and schedules a task), so its source is
    what is available to check, and ORDER is the part that matters: the
    startup model count and the background scan must both see the migrated
    tree.
    """
    import inspect

    source = inspect.getsource(ModelCache.__init__)
    assert "self._migrate_flat_cache_layout()" in source, (
        "the constructor no longer migrates a legacy cache; every model "
        "already on disk will be invisible and re-downloaded"
    )
    migrate_at = source.index("self._migrate_flat_cache_layout()")
    for later in ('glob(f"**/{name}")', "_scan_cache_dir"):
        assert migrate_at < source.index(
            later
        ), f"the cache reads the tree ({later}) before migrating it"


def test_migration_is_a_no_op_the_second_time(tmp_path):
    """It runs on every construction, so a replica restart must not churn."""
    _make_model_dir(tmp_path, "affable-shark")
    cache = _bare_cache(tmp_path)
    cache._migrate_flat_cache_layout()
    before = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*"))
    cache._migrate_flat_cache_layout()
    after = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*"))
    assert before == after


def test_migration_is_a_no_op_on_an_empty_cache(tmp_path):
    cache = _bare_cache(tmp_path)
    cache._migrate_flat_cache_layout()
    assert list(tmp_path.iterdir()) == []


def test_migration_leaves_a_directory_that_is_not_a_model_alone(tmp_path):
    """A workspace directory must not be mistaken for a model and nested.

    This is also what makes the second run a no-op: the test is "does it carry
    an RDF", not "is it one level down".
    """
    _make_model_dir(tmp_path, "my-lab", "my-model")
    (tmp_path / "not-a-model").mkdir()
    cache = _bare_cache(tmp_path)
    cache._migrate_flat_cache_layout()
    assert (tmp_path / "my-lab" / "my-model").is_dir()
    assert not (tmp_path / ".ws-bioimage-io" / "my-lab").exists()
    assert (tmp_path / "not-a-model").is_dir()


def test_a_migration_target_that_already_exists_keeps_the_newer_copy(tmp_path):
    """Half-migrated, then re-downloaded: the workspace copy is the live one."""
    legacy = _make_model_dir(tmp_path, "affable-shark")
    (legacy / "weights.bin").write_bytes(b"old")
    fresh = _make_model_dir(tmp_path, ".ws-bioimage-io", "affable-shark")
    (fresh / "weights.bin").write_bytes(b"new")

    _bare_cache(tmp_path)._migrate_flat_cache_layout()

    assert (
        tmp_path / ".ws-bioimage-io" / "affable-shark" / "weights.bin"
    ).read_bytes() == (b"new")
    assert not (tmp_path / "affable-shark").exists()


# ----------------------------------------------------------------------
# eviction has to see the models (H1)
# ----------------------------------------------------------------------


def test_eviction_enumerates_models_two_levels_down(tmp_path):
    """A one-level walk enumerates WORKSPACES and reports an empty cache.

    Nothing raises: the LRU accounting simply reads 0 bytes for every model,
    concludes there is nothing to evict, and the cache grows past its ceiling.
    """
    _make_model_dir(tmp_path, ".ws-bioimage-io", "affable-shark")
    _make_model_dir(tmp_path, ".ws-my-lab", "my-model")
    cache = _bare_cache(tmp_path)

    found = dict(asyncio.run(cache._iter_cached_model_dirs()))

    assert set(found) == {"bioimage-io/affable-shark", "my-lab/my-model"}
    assert found["my-lab/my-model"] == tmp_path / ".ws-my-lab" / "my-model"


def test_a_model_the_migration_could_not_move_stays_visible(tmp_path):
    """A legacy dir left one level down must not become invisible.

    Invisible means un-evictable: it holds part of the size budget for ever
    while the accounting cannot see it.
    """
    _make_model_dir(tmp_path, "stuck-model")
    _make_model_dir(tmp_path, ".ws-my-lab", "my-model")
    cache = _bare_cache(tmp_path)

    found = dict(asyncio.run(cache._iter_cached_model_dirs()))

    assert found["stuck-model"] == tmp_path / "stuck-model"
    assert "my-lab/my-model" in found


def test_the_eviction_record_names_the_workspace(tmp_path):
    """So an eviction log line says WHICH copy of a shared alias went."""
    _make_model_dir(tmp_path, ".ws-lab-a", "unet")
    _make_model_dir(tmp_path, ".ws-lab-b", "unet")
    cache = _bare_cache(tmp_path)

    ids = sorted(mid for mid, _ in asyncio.run(cache._iter_cached_model_dirs()))

    assert ids == ["lab-a/unet", "lab-b/unet"]


def test_dot_directories_are_not_reported_as_models(tmp_path):
    """The markers live in the cache dir, and they are not models."""
    _make_model_dir(tmp_path, ".ws-my-lab", "my-model")
    (tmp_path / ".temp_my-lab%2Fmy-model_1700000000000000").mkdir()
    (tmp_path / ".ws-my-lab" / ".in_progress").mkdir()
    cache = _bare_cache(tmp_path)

    ids = [mid for mid, _ in asyncio.run(cache._iter_cached_model_dirs())]

    assert ids == ["my-lab/my-model"]


def _old_code_model_candidates(cache_dir: Path) -> list:
    """What a replica running main's model-runner treats as a cached model.

    Main keys the cache by bare alias, one level down, and both of its scans
    select top-level entries with the SAME rule -- the LRU accounting in
    ``_get_cached_models_info`` and the startup validation in
    ``_scan_cache_dir``::

        if item.is_dir() and not item.name.startswith("."):

    Written out here rather than imported because CI has only this tree. The
    rule is what main ran when this was written (2026-12-08, origin/main
    e22a0715); if main's rule ever changes, this helper is stale and the arm
    below stops meaning anything.
    """
    return [e for e in cache_dir.iterdir() if e.is_dir() and not e.name.startswith(".")]


def test_an_old_code_replica_cannot_see_the_new_layout(tmp_path):
    """The rolling-update hazard the ``.ws-`` prefix exists to close.

    Old and new replicas share one ``cache_dir`` during a rolling update. If
    the new layout put ``bioimage-io/`` at the top level, an old replica would
    read it as ONE model with no ``.last_access`` -- the least recently used
    -- and evict it, deleting every migrated model at once. Laid out by the
    new code's own path helper, nothing must be a candidate for the old scan.
    RED if ``WORKSPACE_DIR_PREFIX`` loses its leading dot.
    """
    cache = _bare_cache(tmp_path)
    for model_id in ("bioimage-io/affable-shark", "my-lab/unet"):
        d = cache._package_dir(model_id)
        d.mkdir(parents=True)
        (d / "rdf.yaml").write_text("name: a model\n")

    assert _old_code_model_candidates(tmp_path) == []
    # And the guard is not vacuous: the same rule DOES see a legacy model.
    _make_model_dir(tmp_path, "legacy-model")
    assert _old_code_model_candidates(tmp_path) == [tmp_path / "legacy-model"]


def test_the_package_path_and_the_eviction_scan_agree(tmp_path):
    """A package written where ``_package_dir`` says is found by the scan.

    The writer and the scanner are two pieces of code describing one layout;
    if they disagree, nothing raises -- the cache simply never evicts what it
    downloads.
    """
    cache = _bare_cache(tmp_path)
    for model_id in ("bioimage-io/affable-shark", "my-lab/unet"):
        cache._package_dir(model_id).mkdir(parents=True)

    found = dict(asyncio.run(cache._iter_cached_model_dirs()))

    assert found == {
        "bioimage-io/affable-shark": cache._package_dir("bioimage-io/affable-shark"),
        "my-lab/unet": cache._package_dir("my-lab/unet"),
    }


def test_a_download_lands_under_the_dot_workspace_directory(tmp_path):
    """Drive ``_create_package`` itself, with the network stubbed out.

    The path helper is only as good as the call sites that use it: reverting
    ``_create_package`` to ``self.cache_dir / model_id`` puts the download at
    ``<cache_dir>/my-lab/unet`` -- exactly where an old-code replica sees a
    model and evicts it -- while every helper-level arm above stays GREEN.
    """
    cache = _bare_cache(tmp_path)

    async def file_list(model_id, stage=False):
        return [{"name": "rdf.yaml", "type": "file", "last_modified": 1.0, "size": 3}]

    async def size(file_list):
        return 3

    async def no_space_check(model_id, size_bytes):
        return None

    async def download(model_id, model_dir, stage, check_newer_files, file_list):
        (model_dir / "rdf.yaml").write_text("x: 1")
        return {"downloaded": ["rdf.yaml"]}

    cache._fetch_file_list = file_list
    cache._calculate_remote_model_size = size
    cache._ensure_cache_space = no_space_check
    cache._download_model_files = download

    asyncio.run(cache._create_package("my-lab/unet", stage=False))

    assert (tmp_path / ".ws-my-lab" / "unet" / "rdf.yaml").exists()
    assert _old_code_model_candidates(tmp_path) == []


def test_get_model_package_reads_from_the_dot_workspace_directory(tmp_path):
    """And the reader: ``get_model_package`` must look where the writer put it.

    With ``cache="reuse"`` and a package already on disk, nothing is fetched.
    Reverting the path here makes the existing package invisible, so the call
    falls through to a download -- stubbed to fail loudly.
    """
    cache = _bare_cache(tmp_path)
    package = cache._package_dir("my-lab/unet")
    package.mkdir(parents=True)
    (package / "rdf.yaml").write_text("x: 1")

    async def must_not_download(model_id, stage):
        raise AssertionError(f"re-downloaded {model_id}: the cached copy was missed")

    cache._create_package = must_not_download

    got = asyncio.run(
        cache.get_model_package(
            "unet",
            stage=False,
            allow_unpublished=True,
            cache="reuse",
            workspace="my-lab",
        )
    )

    assert got.package_path == tmp_path / ".ws-my-lab" / "unet"


# ----------------------------------------------------------------------
# unknown workspace vs unknown model
# ----------------------------------------------------------------------


def _cache_with_probe(tmp_path, answer: Optional[bool]):
    cache = _bare_cache(tmp_path)
    calls = []

    async def _probe(workspace):
        calls.append(workspace)
        return answer

    cache._workspace_is_reachable = _probe
    return cache, calls


def test_an_unreachable_workspace_is_reported_as_such(tmp_path):
    cache, calls = _cache_with_probe(tmp_path, False)
    with pytest.raises(UnknownWorkspaceError) as excinfo:
        asyncio.run(cache.raise_unresolved_model_id("my-lab/my-model"))
    assert calls == ["my-lab"]
    message = str(excinfo.value)
    assert "my-lab" in message
    # The server's own words are "does not exist OR is not accessible", so the
    # message must not assert the workspace is absent: a real private
    # workspace this runner holds no token for lands here too, and "no such
    # workspace" would send its owner hunting a typo that is not there.
    assert "not visible" in message


def test_a_reachable_workspace_means_the_alias_is_the_problem(tmp_path):
    cache, calls = _cache_with_probe(tmp_path, True)
    with pytest.raises(UnknownModelError):
        asyncio.run(cache.raise_unresolved_model_id("my-lab/no-such-model"))
    assert calls == ["my-lab"]


def test_a_probe_that_cannot_answer_falls_back_to_the_old_error(tmp_path):
    """``None`` means "do not use me", and must not become "no such workspace".

    A network blip while resolving an id would otherwise tell the caller their
    workspace does not exist.
    """
    cache, calls = _cache_with_probe(tmp_path, None)
    with pytest.raises(UnknownModelError):
        asyncio.run(cache.raise_unresolved_model_id("my-lab/my-model"))
    assert calls == ["my-lab"]


def test_a_bare_id_costs_no_extra_request(tmp_path):
    """The common error path has to stay exactly as fast, and as worded, as before.

    A mistyped public model id is the overwhelmingly common case; paying a
    round-trip to ask whether ``bioimage-io`` exists would be absurd.
    """
    cache, calls = _cache_with_probe(tmp_path, False)
    with pytest.raises(UnknownModelError):
        asyncio.run(cache.raise_unresolved_model_id(cache._qualify("no-such-model")))
    assert calls == []


def test_an_unqualified_id_on_the_error_path_costs_no_probe(tmp_path):
    """And must not be reported as an unreachable workspace.

    ``_check_model_published_status`` and ``_fetch_file_list`` are reachable
    with a bare alias — the rest of this bundle's suite calls them that way.
    If the split donated the alias to the workspace slot, a mistyped public
    model id would spend a round-trip asking whether a workspace named
    ``no-such-model`` exists and then tell the caller their WORKSPACE is
    unreachable, which is wrong twice.
    """
    cache, calls = _cache_with_probe(tmp_path, False)
    with pytest.raises(UnknownModelError) as excinfo:
        asyncio.run(cache.raise_unresolved_model_id("no-such-model"))
    assert calls == []
    assert "Unknown model 'no-such-model'" in str(excinfo.value)


def test_unknown_workspace_error_is_a_value_error(tmp_path):
    """The documented contract is ValueError for a bad model id.

    A caller catching ValueError must not start seeing an uncaught exception
    because the workspace half is the broken one.
    """
    cache, _ = _cache_with_probe(tmp_path, False)
    with pytest.raises(ValueError):
        asyncio.run(cache.raise_unresolved_model_id("my-lab/my-model"))


@pytest.mark.parametrize(
    "status,expected",
    [
        # Measured 2026-12-07: a reachable workspace lists its services.
        (200, True),
        # Measured: {"detail": "'Workspace <ws> does not exist or is not
        # accessible'"}
        (404, False),
        # Real enough to refuse us — which is not an answer to "does it exist".
        (403, None),
        (500, None),
    ],
)
def test_the_workspace_probe_reads_the_status_it_measured(tmp_path, status, expected):
    cache = _bare_cache(tmp_path)
    seen = {}

    class _Client:
        async def get(self, url):
            seen["url"] = url
            return _FakeResponse(status)

    cache.client = _Client()
    assert asyncio.run(cache._workspace_is_reachable("my-lab")) is expected
    assert seen["url"] == "https://hypha.example.org/my-lab/services"


def test_a_probe_that_raises_is_not_an_answer(tmp_path):
    cache = _bare_cache(tmp_path)

    class _Client:
        async def get(self, url):
            raise OSError("connection reset")

    cache.client = _Client()
    assert asyncio.run(cache._workspace_is_reachable("my-lab")) is None


# ----------------------------------------------------------------------
# the measurement behind all of the above
# ----------------------------------------------------------------------


def test_is_artifact_absent_sees_the_measured_missing_artifact_body():
    """Both faults answer with this body — that is why the probe exists.

    Measured 2026-12-07 on /bioimage-io/artifacts/no-such-model AND on
    /no-such-workspace/artifacts/affable-shark.
    """
    assert is_artifact_absent(_FakeResponse(404, '{"detail":"Artifact not found"}'))


def test_is_artifact_absent_does_not_fire_on_a_missing_file():
    """The pair that genuinely differs, and it is a different question.

    ``affable-shark`` is served from ``rdf.yaml`` and has no
    ``bioimageio.yaml``, so this 404 is a real model answering about a file
    that is not there. Reading it as "unknown model" would make the most-used
    model in the zoo unreachable.
    """
    body = (
        'File not found, details: {"Error": {"Code": "NoSuchKey", "Message": '
        '"The specified key does not exist.", "Key": "bioimage-io/artifacts/'
        'abc/files/bioimageio.yaml"}}'
    )
    assert not is_artifact_absent(_FakeResponse(404, body))


def test_is_artifact_absent_ignores_a_success():
    assert not is_artifact_absent(_FakeResponse(200, "[]"))


def test_the_env_var_name_the_worker_actually_injects():
    """Pins the contract this change depends on, which lives in another lane.

    ``bioengine/apps/builder.py`` sets ``HYPHA_SERVER_URL`` for every
    deployment that has a Hypha server. If the worker ever renames it, the app
    silently falls back to the public host for its downloads while connecting
    its RPC somewhere else — exactly the split this change removes — and no
    status field reports it. Reading the source is the only check available
    from inside the bundle, which ships without the worker.
    """
    builder = Path(__file__).resolve().parents[2] / "bioengine" / "apps" / "builder.py"
    if not builder.exists():
        # The published bundle has no worker source beside it. Assert the app's
        # own side instead, so this case still RUNS and still fails if the name
        # is changed here.
        source = (Path(__file__).parent / "entry.py").read_text()
        assert 'os.getenv("HYPHA_SERVER_URL")' in source
        return
    assert 'env_vars["HYPHA_SERVER_URL"]' in builder.read_text()


def test_the_entry_passes_its_own_host_and_workspace_to_the_cache():
    """The constructor wiring, which no behavioural test here can reach.

    ``ModelCache`` defaults both arguments, so dropping them from the call
    leaves the cache on the public host and the public workspace and
    everything keeps working — until the runner is deployed somewhere else.
    """
    import inspect

    source = inspect.getsource(_entry_cls().__init__)
    assert "server_url=self.server_url" in source
    assert "default_workspace=self._MODELS_WORKSPACE" in source


def test_the_cache_defaults_match_todays_behaviour():
    """A ModelCache constructed with neither argument behaves as it always did."""
    assert ModelCache.DEFAULT_SERVER_URL == "https://hypha.aicell.io"
    assert ModelCache.DEFAULT_WORKSPACE == "bioimage-io"


def test_get_model_package_takes_a_workspace():
    import inspect

    params = inspect.signature(ModelCache.get_model_package).parameters
    assert "workspace" in params
    # Keyword-with-default, so the one caller that does not know a workspace
    # (and every existing caller) is unaffected.
    assert params["workspace"].default is None


def test_the_background_executors_take_the_workspace_too():
    """``test()`` and ``infer()`` hand their work to a background coroutine.

    Those coroutines receive the ALIAS. Without the workspace beside it they
    would look every model up in the public collection — and an earlier draft
    of this change referenced a ``workspace`` that was not in their scope at
    all, which parses cleanly and raises NameError on the first real call.
    """
    import inspect

    for name in ("_execute_test", "_execute_infer"):
        params = inspect.signature(getattr(_entry_cls(), name)).parameters
        assert "workspace" in params, f"{name} cannot resolve a non-public model"


def test_os_is_imported_where_the_server_url_is_read():
    """Guards the one import the host change depends on."""
    assert hasattr(entry, "os") and entry.os is os


# ---------------------------------------------------------------------------
# The report layer. Review round 1 refused this change because `test()` carried
# only the ALIAS past the id split, leaving every report-layer site keyed on
# `<_MODELS_WORKSPACE>/<alias>`. The damaging one: testing `some-ws/affable-shark`
# with a collection write grant would overwrite `bioimage-io/test-report-
# affable-shark`, the PUBLIC zoo verdict, with a report about different weights.
#
# These arms drive the REAL `_execute_test`. A signature assertion cannot see
# any of this -- `test_the_background_executors_take_the_workspace_too` above
# passed throughout, which is exactly how the defect survived to review.
# ---------------------------------------------------------------------------


class _FakePackage:
    """Stands in for the downloaded model package."""

    def __init__(self, path: Path):
        self.package_path = path
        self.source = path / "rdf.yaml"
        self.latest_remote_modified = "2026-12-07T00:00:00Z"

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


def _method_of(instance, name):
    """Bind a real method of the class to this instance.

    Assigning an unbound function to an INSTANCE attribute drops ``self``;
    staticmethods tolerate that and instance methods do not. An earlier pass
    here produced 23 failures that read like an app signature change.
    """
    cls = type(instance)
    return getattr(cls, name).__get__(instance, cls)


def _app_for_execute_test(tmp_path: Path):
    """An entry instance whose only real logic is the report-layer decisions.

    Everything the pipeline needs is stubbed so that the ONLY thing that can
    change the recorded outcome is the workspace. In particular
    ``_caller_may_publish`` always says yes, so a refusal to publish can come
    from nothing but the new workspace gate.
    """
    cls = _entry_cls()
    app = cls.__new__(cls)
    rec = {"uploaded": [], "published_reads": [], "artifact_reads": []}

    async def _read(artifact_id, silent=False):
        rec["artifact_reads"].append(artifact_id)
        return {"versions": ["0.1.0"], "manifest": {"status": "accepted"}}

    async def _get_model_package(model_id, workspace=None, **kw):
        return _FakePackage(tmp_path)

    async def _read_published_report(alias, stage):
        rec["published_reads"].append(alias)
        return None

    async def _upload(model_id, stage, report):
        rec["uploaded"].append(model_id)
        return True

    async def _runtime_test(**kw):
        return {"status": "passed", "tested_at": 1.0, "env": []}

    app.artifact_manager = type("AM", (), {"read": staticmethod(_read)})()
    app.model_cache = type(
        "MC", (), {"get_model_package": staticmethod(_get_model_package)}
    )()
    app.runtime = type("RT", (), {"test": staticmethod(_runtime_test)})()
    app._read_published_report = _read_published_report
    app._upload_test_report = _upload
    app._test_reports_writable = True

    app._update_test_job = lambda job, **kw: None
    app._get_bioimageio_versions = lambda: {}
    app._report_is_current = lambda *a, **kw: False
    app._compute_report_score = lambda report: 1.0
    app._stamp_runtime_versions_in_test_env = lambda report, versions: report
    app._release_inuse_envs = lambda envs: None
    app._caller_label = lambda caller: "tester"

    async def _localize(package, model_id):
        return None

    async def _may_publish(model_id, caller):
        return True

    async def _prebuild(*a, **kw):
        return []

    app._localize_hf_weights = _localize
    app._caller_may_publish = _may_publish
    app._prebuild_conda_envs = _prebuild

    app._reports_belong_to_the_zoo = _method_of(app, "_reports_belong_to_the_zoo")
    app._qualified_model_id = _method_of(app, "_qualified_model_id")
    return app, rec


def _run_execute_test(
    tmp_path: Path, workspace, alias="affable-shark", stage=True, cache="skip"
):
    """``cache`` is a parameter because it decides which paths are even REACHED.

    With ``cache="skip"`` the published-report fallback is skipped outright, so
    an assertion that no prior report was read passes whatever the workspace
    gate does. That arm was vacuous until this became settable -- it survived
    the pre-fix mutant that turned five other arms red, which is how a control
    that cannot fail announces itself.
    """
    app, rec = _app_for_execute_test(tmp_path)
    report = asyncio.run(
        _method_of(app, "_execute_test")(
            job={"job_id": "tj-test", "custom_environment": False},
            model_id=alias,
            stage=stage,
            custom_environment=False,
            cache=cache,
            caller={"id": "someone"},
            workspace=workspace,
        )
    )
    return report, rec


@pytest.mark.parametrize("workspace", [None, "bioimage-io"])
def test_a_zoo_model_still_publishes_and_is_named_by_its_bare_alias(
    tmp_path, workspace
):
    """The control. Without it, the refusal arms below prove nothing.

    If this went red the change would have broken publishing outright, and a
    "we never publish" bug looks identical to "we correctly refuse to publish
    for a foreign workspace" when only the refusal is tested.
    """
    report, rec = _run_execute_test(tmp_path, workspace)
    assert report["id"] == "affable-shark"
    assert rec["uploaded"] == ["affable-shark"]
    assert report["published"] is True


def test_a_foreign_models_report_is_never_published_to_the_zoo(tmp_path):
    """The damaging case: the public zoo verdict must not be overwritten."""
    report, rec = _run_execute_test(tmp_path, "some-other-ws")
    assert rec["uploaded"] == [], (
        "a model outside the zoo published a report; _upload_test_report writes "
        "to <models-workspace>/test-report-<alias>, i.e. another model's "
        "public verdict"
    )
    assert report["published"] is False


def test_a_foreign_models_report_names_the_artifact_it_is_about(tmp_path):
    """``id`` must not label the report as the zoo model of the same alias."""
    report, _ = _run_execute_test(tmp_path, "some-other-ws")
    assert report["id"] == "some-other-ws/affable-shark"


def test_a_foreign_model_is_never_handed_the_zoo_models_report(tmp_path):
    """No prior-report lookup may resolve against the public collection.

    ``cache="check"`` is required: ``skip`` never reaches the fallback, so this
    arm cannot fail with it.
    """
    _, rec = _run_execute_test(tmp_path, "some-other-ws", cache="check")
    assert (
        rec["published_reads"] == []
    ), f"read the zoo's report for a foreign model: {rec['published_reads']}"


def test_a_zoo_model_does_still_consult_its_published_report(tmp_path):
    """The companion control for the arm above.

    Without it, the fallback being deleted outright would look exactly like
    the foreign-workspace gate working.
    """
    _, rec = _run_execute_test(tmp_path, "bioimage-io", cache="check")
    assert rec["published_reads"] == ["affable-shark"]


def test_a_foreign_model_cannot_be_tested_as_published(tmp_path):
    """``stage=False`` asks for a published verdict, which a foreign model has
    no claim to -- and the unguarded check read the ZOO artifact's status to
    decide, so it gated one model on another's."""
    with pytest.raises(RuntimeError) as excinfo:
        _run_execute_test(tmp_path, "some-other-ws", stage=False)
    message = str(excinfo.value)
    assert "stage=False" in message and "some-other-ws" in message


def test_the_published_path_still_checks_the_zoo_artifact_for_a_zoo_model(tmp_path):
    """The companion control: the committed-version guard must still run."""
    _, rec = _run_execute_test(tmp_path, "bioimage-io", stage=False)
    assert any("affable-shark" in a for a in rec["artifact_reads"])


@pytest.mark.parametrize(
    "workspace,expected",
    [
        (None, True),
        ("", True),
        ("bioimage-io", True),
        ("some-other-ws", False),
        ("Bioimage-IO", False),
    ],
)
def test_whose_verdict_a_report_is_has_one_definition(workspace, expected):
    """Six sites ask this; a second copy of the comparison could drift.

    ``Bioimage-IO`` is here deliberately: Hypha workspace names are
    case-sensitive, so a differently-cased name is a DIFFERENT workspace and
    must not be treated as the zoo.
    """
    cls = _entry_cls()
    assert cls._reports_belong_to_the_zoo(cls, workspace) is expected


# ---------------------------------------------------------------------------
# Review round 1 also raised a rolling-upgrade hazard as PLAUSIBLE: old-code
# and new-code replicas sharing ~/models during a Ray Serve rolling update.
# It is not hypothetical -- the cache directory is shared by every replica of
# one application_id, measured on the de.NBI worker. So the migration must not
# rename a package out from under a replica that is reading it.
# ---------------------------------------------------------------------------


def test_the_migration_leaves_a_package_another_replica_is_using(tmp_path):
    """A live ``.in_use_*`` lock defers the move rather than breaking a reader."""
    model = _make_model_dir(tmp_path, "affable-shark")
    (model / f".in_use_other-replica_{int(time.time() * 1_000_000)}").write_text("")

    _bare_cache(tmp_path)._migrate_flat_cache_layout()

    assert model.is_dir(), "renamed a package another replica had open"
    assert not (tmp_path / ".ws-bioimage-io" / "affable-shark").exists()


def test_an_abandoned_lock_does_not_block_the_migration_for_ever(tmp_path):
    """The control: a stale lock must NOT defer the move.

    Without this, 'never migrate anything that has a lock file' would pass the
    arm above and quietly disable the migration for any model whose replica
    once crashed mid-use.
    """
    model = _make_model_dir(tmp_path, "affable-shark")
    stale_us = int((time.time() - 3600) * 1_000_000)
    (model / f".in_use_dead-replica_{stale_us}").write_text("")

    _bare_cache(tmp_path)._migrate_flat_cache_layout()

    assert (tmp_path / ".ws-bioimage-io" / "affable-shark").is_dir()
    assert not model.exists()


def test_an_unparseable_lock_name_does_not_block_the_migration(tmp_path):
    """An unrecognised lock filename must not deadlock the layout change."""
    model = _make_model_dir(tmp_path, "affable-shark")
    (model / ".in_use_no_timestamp_here").write_text("")

    _bare_cache(tmp_path)._migrate_flat_cache_layout()

    assert (tmp_path / ".ws-bioimage-io" / "affable-shark").is_dir()


def test_the_in_use_check_and_the_eviction_scan_share_one_staleness_limit(tmp_path):
    """One number, not two copies of 600 that can drift apart.

    This arm asserted the eviction scan's own LITERAL until review round 2
    pointed out that the comment claimed a shared constant while two literals
    remained -- so the test was pinning the duplication it was meant to
    forbid. It now pins the single source instead.
    """
    import inspect

    cache_cls = type(_bare_cache(tmp_path))
    scan_source = inspect.getsource(cache_cls._get_cached_models_info)
    assert "IN_USE_LOCK_MAX_AGE_S" in scan_source, (
        "the eviction scan no longer reads the shared constant, so its "
        "staleness limit can drift from the migration's"
    )
    assert "= 600" not in scan_source, "a second literal 600 reappeared"
    assert cache_cls.IN_USE_LOCK_MAX_AGE_S == 600


# ---------------------------------------------------------------------------
# Round 2 refused on coverage, not on code: the custom_environment inheritance
# gate sits in `test()`, OUTSIDE `_execute_test`, so every arm above drove past
# it. Its seven single-site mutants proved it: that one site stayed GREEN while
# five others went red. A mutant that forces the predicate at all six sites at
# once cannot tell which sites are actually covered -- it reddens on the first
# one that is.
#
# A regression there would test a foreign model in the ZOO namesake's declared
# environment: a verdict shaped by somebody else's model, which is the clause-1
# harm by another route.
# ---------------------------------------------------------------------------


def _app_for_test_entrypoint(prior_environment=None):
    """A stand-in that drives the REAL ``test()`` as far as job creation.

    ``_execute_test`` is stubbed to record what it was handed and run nothing,
    so this measures exactly the decision ``test()`` makes before scheduling.
    """
    cls = _entry_cls()
    app = cls.__new__(cls)
    rec = {"published_reads": [], "handed": []}

    async def _read_published_report(alias, stage):
        rec["published_reads"].append(alias)
        if prior_environment is None:
            return None
        return {"test_environment": prior_environment}

    async def _execute_test(**kwargs):
        rec["handed"].append(kwargs)
        return {}

    app._read_published_report = _read_published_report
    app._execute_test = _execute_test
    app._test_jobs = {}
    app._test_jobs_ttl_sec = 3600
    for name in (
        "_new_test_job",
        "_sweep_expired_test_jobs",
        "_update_test_job",
        "_normalize_model_id",
        "_reports_belong_to_the_zoo",
        "_qualified_model_id",
    ):
        setattr(app, name, _method_of(app, name))
    return app, rec


def _call_test(app, model_id):
    real_test = _entry_cls().test
    real_test = getattr(real_test, "__wrapped__", real_test)

    async def _go():
        job_id = await real_test(
            app,
            model_id=model_id,
            stage=True,
            custom_environment=None,
            cache="skip",
            context={"user": {"id": "someone"}},
        )
        # Let the scheduled background task reach the stubbed _execute_test.
        await asyncio.sleep(0)
        return job_id

    return asyncio.run(_go())


def test_a_foreign_model_does_not_inherit_the_zoo_models_environment(tmp_path):
    """The site round 2 refused on. A foreign model must not be tested in the
    environment the zoo namesake declared."""
    app, rec = _app_for_test_entrypoint(prior_environment="custom")
    job_id = _call_test(app, "some-other-ws/affable-shark")

    assert rec["published_reads"] == [], (
        "read the zoo model's report to choose a foreign model's test "
        f"environment: {rec['published_reads']}"
    )
    assert app._test_jobs[job_id]["custom_environment"] is False


def test_a_zoo_model_does_still_inherit_its_own_environment_choice(tmp_path):
    """The control. Without it, deleting the inheritance outright would look
    exactly like the foreign-workspace gate working."""
    app, rec = _app_for_test_entrypoint(prior_environment="custom")
    job_id = _call_test(app, "affable-shark")

    assert rec["published_reads"] == ["affable-shark"]
    assert app._test_jobs[job_id]["custom_environment"] is True


def test_the_second_run_compare_is_not_made_against_the_zoo(tmp_path):
    """The lesser site round 2 named: a failing FOREIGN model must not be
    re-tested merely because the zoo namesake has a passing verdict.

    Cheap to pin now that the harness exists; the cost of a regression is one
    needless full re-run per failing foreign model.
    """
    app, rec = _app_for_execute_test(tmp_path)
    app._compute_report_score = lambda report: 0.0
    asyncio.run(
        _method_of(app, "_execute_test")(
            job={"job_id": "tj-test", "custom_environment": False},
            model_id="affable-shark",
            stage=True,
            custom_environment=False,
            cache="skip",
            caller={"id": "someone"},
            workspace="some-other-ws",
        )
    )
    assert rec["published_reads"] == [], (
        "compared a foreign model's failing run against the zoo's verdict: "
        f"{rec['published_reads']}"
    )


def test_a_failing_zoo_model_is_still_compared_against_its_published_verdict(
    tmp_path,
):
    """The companion control for the arm above."""
    app, rec = _app_for_execute_test(tmp_path)
    app._compute_report_score = lambda report: 0.0
    asyncio.run(
        _method_of(app, "_execute_test")(
            job={"job_id": "tj-test", "custom_environment": False},
            model_id="affable-shark",
            stage=True,
            custom_environment=False,
            cache="skip",
            caller={"id": "someone"},
            workspace="bioimage-io",
        )
    )
    assert rec["published_reads"] == ["affable-shark"]
