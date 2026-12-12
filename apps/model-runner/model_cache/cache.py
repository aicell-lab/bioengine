"""LRU model cache for bioimage.io model packages.

The ``ModelCache`` downloads model artifacts from the BioImage.IO Hypha
workspace, stores them under a per-worker ``./models`` directory, and
coordinates across replicas with on-disk markers so two replicas don't
download the same model twice. It also implements LRU eviction so the
cache stays under a configured size budget.

Public surface used by ``EntryDeployment``:

* ``ModelCache(cache_size_in_gb, replica_id, server_url, default_workspace)``
  — constructor; the entry passes its own server URL so a runner deployed
  against a non-public Hypha fetches models from that server
* ``await cache.get_model_package(model_id, stage, allow_unpublished, cache,
  workspace)`` — returns a :class:`BioimageioPackage` ready to use in an
  ``async with``. Models live under ``<cache_dir>/.ws-<workspace>/<alias>``,
  so one alias in two workspaces is two cache entries. The dot is load-
  bearing: see :attr:`ModelCache.WORKSPACE_DIR_PREFIX`
* ``cache.client`` — the shared ``httpx.AsyncClient`` for downloads
* ``cache._get_url_with_retry(url, params)`` — exposed because the entry
  uses the same retry/backoff for RDF and documentation fetches
* ``await cache.raise_unresolved_model_id(model_id)`` — raises
  ``UnknownModelError`` or ``UnknownWorkspaceError``, whichever the server's
  answers support; the entry's RDF path shares it so one mistyped id is
  reported the same way wherever it is caught

Everything else on the class is private orchestration the entry code
doesn't talk to directly.
"""

import asyncio
import json
import logging
import os
import shutil
import time
from pathlib import Path
from typing import Dict, List, NoReturn, Optional, Union
from urllib.parse import quote

import httpx
import yaml

from .package import BioimageioPackage

logger = logging.getLogger("ray.serve")


def is_artifact_absent(response) -> bool:
    """Say whether a 404 means "no such model" rather than "no such file".

    Defined here rather than on the entry deployment because THREE paths into a
    model need it and they do not share a class:

    * ``get_model_rdf`` asks for a file inside the artifact;
    * ``_check_model_published_status`` asks for the artifact itself, and that
      is the one ``infer`` takes;
    * ``_fetch_file_list`` asks for the artifact's file listing, and that is the
      one ``test`` takes — it calls ``get_model_package`` with
      ``allow_unpublished=True``, which skips the published-status check
      entirely.

    Fixing only the first left a mistyped model id still reported as a download
    failure on both of the paths callers actually use.

    The artifact endpoint answers both faults with 404 and separates them only
    in the body: a missing artifact yields ``{"detail": "Artifact not found"}``,
    while a missing file inside a real artifact yields ``File not found`` plus
    the storage backend's NoSuchKey detail. The distinction matters because an
    existing model legitimately 404s on the first RDF name tried —
    ``affable-shark`` is served from ``rdf.yaml`` and has no
    ``bioimageio.yaml`` — so "any 404" must not be read as "unknown model".

    What this does NOT separate is an unknown ALIAS from an unknown
    WORKSPACE. Measured against hypha.aicell.io on 2026-12-07, all three
    endpoints answer both faults with the same body:

        GET /bioimage-io/artifacts/no-such-model        404 Artifact not found
        GET /no-such-workspace/artifacts/affable-shark  404 Artifact not found
        (same for .../files/ and .../files/<name>)

    So a qualified id that names a workspace nobody has cannot be told from a
    typo in the alias by reading this response. The workspace half needs its
    own probe — see :meth:`ModelCache._workspace_is_reachable`.
    """
    if response is None or getattr(response, "status_code", None) != 404:
        return False
    try:
        body = response.text or ""
    except Exception:  # pragma: no cover - a body we cannot read tells us nothing
        return False
    return "artifact not found" in body.lower()


class UnknownModelError(ValueError):
    """The model id is not in the collection.

    A ``ValueError`` subclass so the documented contract (``ValueError`` for an
    invalid or absent model id) still holds for every caller, and its OWN type
    so the generic ``except Exception`` wrappers further up the package path can
    re-raise it instead of relabelling it as a failed fetch or download.

    That relabelling is why this type exists rather than a bare ValueError:
    guarding ``_fetch_file_list`` alone left ``test()`` reporting
    "Failed to fetch file list for model 1: Unknown model '1': ... Nothing
    failed to download" — a message that blames the network in its first clause
    and denies it in its last.
    """


class UnknownWorkspaceError(ValueError):
    """The WORKSPACE half of a qualified model id does not resolve.

    Separate from :class:`UnknownModelError` because the fix is different: a
    caller who mistyped the alias should check the model, a caller whose
    workspace does not resolve should check the workspace (or the runner's
    identity — see the wording below, which does not claim to know which).
    Also a ``ValueError`` so the documented contract for a bad model id holds.
    """


def unknown_workspace_error(workspace: str, model_id: str) -> "UnknownWorkspaceError":
    """One wording for a workspace that does not resolve.

    Deliberately does NOT claim the workspace is absent. The probe behind this
    is ``GET /<workspace>/services``, whose 404 body is literally "Workspace
    <ws> does not exist **or is not accessible**" — so a real private
    workspace this runner has no token for lands here too, and saying "no such
    workspace" would send its owner looking for a typo that isn't there.
    """
    return UnknownWorkspaceError(
        f"Cannot reach workspace '{workspace}' (from model id '{model_id}'): it "
        "does not exist, or it is not visible to the identity this model runner "
        "is connected as. A model id is either a bare alias in the public "
        "collection ('affable-shark') or '<workspace>/<alias>'. Nothing failed "
        "to download."
    )


def unknown_model_error(model_id: str) -> "UnknownModelError":
    """One wording for an unknown model id, wherever it is detected."""
    return UnknownModelError(
        f"Unknown model '{model_id}': the bioimage.io collection has no such "
        "entry. Give the model's bare alias ('affable-shark') or its fully "
        "qualified id ('bioimage-io/affable-shark'), and use search_models() to "
        "find one. Nothing failed to download."
    )


class ModelCache:
    #: Workspace assumed for a model id that names none. The three artifact
    #: URLs below used to write this out as a literal, together with the host.
    DEFAULT_WORKSPACE = "bioimage-io"
    #: Host used when the caller does not supply one. ``EntryDeployment``
    #: always passes its own ``server_url``; this only keeps the module
    #: importable and unit-testable on its own.
    DEFAULT_SERVER_URL = "https://hypha.aicell.io"
    #: Prefix of the per-workspace directory under ``cache_dir``. It starts
    #: with a dot ON PURPOSE, and the reason is a rolling update, not taste.
    #:
    #: Every replica of one ``application_id`` shares ``cache_dir``, and a
    #: Helm or Ray Serve rolling update runs old-code and new-code replicas
    #: side by side. Old code keys the cache by bare alias, one level down,
    #: and BOTH of its directory scans (the LRU accounting and the startup
    #: validation) skip any entry whose name starts with ``.``. A plain
    #: ``<cache_dir>/bioimage-io/`` would therefore be read by an old replica
    #: as ONE model -- with no ``.last_access``, so the least recently used
    #: -- and evicted whole, taking every migrated model with it. Under
    #: ``.ws-bioimage-io/`` an old replica sees nothing to evict.
    #:
    #: ``test_an_old_code_replica_cannot_see_the_new_layout`` pins this
    #: against the old scan rule; changing the prefix to anything without a
    #: leading dot turns it RED.
    WORKSPACE_DIR_PREFIX = ".ws-"
    #: Both are set per instance by ``__init__``. The class-level fallbacks
    #: exist so every id-resolving helper below answers on an instance built
    #: without the constructor — which is how the unit tests exercise them,
    #: and which otherwise fails as ``AttributeError`` from inside a path
    #: helper rather than anywhere near the missing wiring.
    server_url = DEFAULT_SERVER_URL
    default_workspace = DEFAULT_WORKSPACE

    def __init__(
        self,
        cache_size_in_gb: float,
        replica_id: str,
        server_url: Optional[str] = None,
        default_workspace: Optional[str] = None,
    ):
        # One source for the host. It was written out three times as
        # "https://hypha.aicell.io", so a runner deployed against another
        # Hypha server still fetched its models from the public one.
        self.server_url = (server_url or self.DEFAULT_SERVER_URL).rstrip("/")
        self.default_workspace = default_workspace or self.DEFAULT_WORKSPACE
        self.cache_dir = Path.home() / "models"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        # Legacy caches are keyed by bare alias, one level down. Move them
        # under the default workspace BEFORE anything reads the tree, or every
        # already-downloaded model silently re-downloads.
        self._migrate_flat_cache_layout()
        self.cache_size_bytes = int(
            cache_size_in_gb * 1024 * 1024 * 1024
        )  # Convert GB to bytes
        self.replica_id = replica_id

        self.per_file_download_timeout = 180.0
        download_timeout = httpx.Timeout(self.per_file_download_timeout)
        self.client = httpx.AsyncClient(timeout=download_timeout, follow_redirects=True)

        self.timeout_threshold = self.per_file_download_timeout + 60.0  # 60s buffer

        num_existing_models = len(
            {
                p.parent
                for name in ("bioimageio.yaml", "rdf.yaml")
                for p in self.cache_dir.glob(f"**/{name}")
            }
        )
        logger.info(
            f"🔄 Found {num_existing_models} existing models in cache at "
            f"{self.cache_dir}/. {'Starting model validation in the background.' if num_existing_models > 0 else ''}"
        )
        asyncio.create_task(self._scan_cache_dir())

    # ------------------------------------------------------------------
    # Model ids inside this class
    #
    # INVARIANT: every ``model_id`` below is the QUALIFIED ``workspace/alias``
    # form. ``get_model_package`` qualifies its argument once, on the way in.
    # Two things follow:
    #   * ``_package_dir(model_id)`` is ``<cache_dir>/.ws-<workspace>/<alias>``,
    #     so two models sharing an alias in different workspaces no longer
    #     share a directory, and
    #   * the artifact URL carries the workspace that actually holds the model.
    # What does NOT follow for free is anything that puts an id into a FLAT
    # filename -- a ``/`` there names a directory that does not exist. Those
    # use ``_flat_key`` instead.
    # ------------------------------------------------------------------

    def _qualify(self, model_id: str, workspace: Optional[str] = None) -> str:
        """Return ``workspace/alias``, filling in the default workspace."""
        if workspace:
            return f"{workspace}/{model_id}"
        return model_id if "/" in model_id else f"{self.default_workspace}/{model_id}"

    def _split(self, model_id: str) -> tuple:
        """``workspace/alias`` -> ``(workspace, alias)``.

        An id that is NOT qualified gets the default workspace and keeps the
        whole string as its alias. ``partition`` alone would answer
        ``("affable-shark", "")`` for a bare alias — a workspace named after
        the model and no alias at all, which then builds a URL to nowhere and
        sends the unknown-workspace probe after a workspace nobody named.

        Same rule as ``EntryDeployment._normalize_model_id``, deliberately: a
        half id (``"/x"``, ``"ws/"``) is passed through untouched rather than
        guessed at, because the old code passed it through too.
        """
        workspace, sep, alias = model_id.partition("/")
        if not sep or not workspace or not alias:
            return self.default_workspace, model_id
        return workspace, alias

    @staticmethod
    def _flat_key(model_id: str) -> str:
        """A qualified id as ONE filesystem-safe path component.

        For the marker files that live beside the model directories rather
        than inside them: ``.downloading_<key>.lock``, ``.temp_<key>_<ts>``,
        ``.backup_<key>_<ts>``. Interpolating the raw id would produce
        ``.downloading_my-lab/my-model.lock`` -- a file inside a directory
        ``.downloading_my-lab`` that nothing creates, so the marker write
        fails and the download breaks.

        ``quote`` rather than replacing ``/`` with a separator, because any
        separator can itself occur in a workspace or alias and two different
        ids must never collide on one marker.
        """
        return quote(model_id, safe="")

    def _workspace_dir(self, workspace: str) -> Path:
        """``<cache_dir>/.ws-<workspace>`` -- see :attr:`WORKSPACE_DIR_PREFIX`."""
        return self.cache_dir / f"{self.WORKSPACE_DIR_PREFIX}{workspace}"

    def _package_dir(self, model_id: str) -> Path:
        """Where a qualified id's package lives: ``<cache_dir>/.ws-<ws>/<alias>``.

        The ONE definition. Writing ``self.cache_dir / model_id`` instead gives
        ``<cache_dir>/<ws>/<alias>``, a directory an old-code replica sharing
        this cache would evict as a single model.
        """
        workspace, alias = self._split(model_id)
        return self._workspace_dir(workspace) / alias

    def _artifact_base(self, model_id: str) -> str:
        """``<server>/<workspace>/artifacts/<alias>`` for a qualified id."""
        workspace, alias = self._split(model_id)
        return f"{self.server_url}/{workspace}/artifacts/{alias}"

    def _downloading_marker(self, model_id: str) -> Path:
        """The cross-replica "I am downloading this" lock for a qualified id.

        One definition on purpose. The claiming replica and the WAITING
        replica used to build this path independently -- the claimer from
        ``model_id``, the waiter from ``package_dir.parent`` and
        ``package_dir.name``. Those two agree only while an id is bare: under
        ``<cache_dir>/.ws-<workspace>/<alias>`` the waiter looks inside the
        workspace directory while the claimer writes beside it, so the waiter
        sees no marker and no package and reports the other replica's download
        as FAILED while it is still running.
        """
        return self.cache_dir / f".downloading_{self._flat_key(model_id)}.lock"

    def _temp_download_dir(self, model_id: str, start_time: float) -> Path:
        """The in-progress download directory for a qualified id.

        Also one definition, for the same reason: the stale-download cleanup
        in :meth:`_wait_for_download_completion` has to name the very
        directory :meth:`_create_package` created, and it used to derive the
        key from a different expression.
        """
        return (
            self.cache_dir
            / f".temp_{self._flat_key(model_id)}_{int(start_time * 1000000)}"
        )

    async def _iter_cached_model_dirs(self) -> List[tuple]:
        """``[(qualified_id, path)]`` for every model directory in the cache.

        The layout is ``<cache_dir>/.ws-<workspace>/<alias>``, so a one-level
        ``iterdir()`` enumerates WORKSPACES. That is the shape every caller of
        this used to assume, and it fails silently: a workspace directory
        carries neither ``.last_access`` nor ``.file_metadata.json``, so the
        cache reports its models as zero-byte and never evicts anything.

        A one-level directory carrying an RDF is a legacy model that
        :meth:`_migrate_flat_cache_layout` could not move (a permissions
        error, say). It is reported under its own bare name so it stays
        evictable rather than becoming invisible and holding the budget for
        ever.
        """

        def _scan() -> List[tuple]:
            found = []
            prefix = self.WORKSPACE_DIR_PREFIX
            for first in sorted(self.cache_dir.iterdir()):
                if not first.is_dir():
                    continue
                if first.name.startswith(prefix) and len(first.name) > len(prefix):
                    workspace = first.name[len(prefix) :]
                    for second in sorted(first.iterdir()):
                        if not second.is_dir() or second.name.startswith("."):
                            continue
                        found.append((f"{workspace}/{second.name}", second))
                    continue
                if first.name.startswith("."):
                    # Markers: .temp_*, .backup_*, .removing_*.
                    continue
                if any(
                    (first / rdf).exists() for rdf in ("bioimageio.yaml", "rdf.yaml")
                ):
                    # A legacy one-level model the migration could not move.
                    found.append((first.name, first))
                # Anything else at the top level is not this class's.
            return found

        try:
            return await asyncio.to_thread(_scan)
        except (OSError, IOError) as e:
            logger.warning(f"⚠️ Error reading models directory: {e}")
            return []

    async def _workspace_is_reachable(self, workspace: str) -> Optional[bool]:
        """Does this workspace resolve for the identity we are connected as?

        ``True``/``False``, or ``None`` when the probe could not answer (a
        network fault, or a status this does not interpret) — ``None`` means
        "do not use me", not "no".

        ``GET /<workspace>/services`` is the probe because it is the one
        read-only endpoint measured to DISCRIMINATE: 200 with a JSON list for
        a reachable workspace, 404 with "Workspace <ws> does not exist or is
        not accessible" for one that is not. The artifact endpoints cannot do
        this (see :func:`is_artifact_absent`), and ``/<workspace>/artifacts/``
        is worse than useless here — it answers **200 with ``[]``** for a
        workspace that does not exist, which reads as "a real, empty
        workspace".

        **This depends on ``self.client`` following redirects.** Measured
        2026-12-07: the endpoint answers **307** for every workspace, real or
        not, and only the redirect target carries the discriminating status
        (200 vs 404). ``__init__`` builds the client with
        ``follow_redirects=True``, so the status read below is the final one.
        Drop that flag and this probe returns ``None`` for EVERY workspace --
        it would stop discriminating silently, degrading every unknown
        workspace to "unknown model" rather than raising an error, which is
        the safe direction but is not the behaviour this method claims.
        """
        url = f"{self.server_url}/{workspace}/services"
        try:
            response = await self.client.get(url)
        except Exception as e:
            logger.warning(
                f"⚠️ Could not probe workspace '{workspace}' at {url}: {e}. "
                "Reporting the id as an unknown model instead."
            )
            return None
        if response.status_code == 200:
            return True
        if response.status_code == 404:
            return False
        # 403 and friends: the workspace is real enough to refuse us.
        return None

    async def raise_unresolved_model_id(self, model_id: str) -> NoReturn:
        """Raise the narrowest error the server's answers support.

        Called where a whole-artifact request came back "Artifact not found".
        That body alone cannot say whether the alias or the workspace is at
        fault, so for a NON-default workspace this spends one extra request to
        find out. A bare id (or one naming the default workspace) raises
        exactly the error it raised before workspaces existed, with no extra
        round-trip — the common error path is unchanged.
        """
        workspace, alias = self._split(model_id)
        if workspace != self.default_workspace:
            if await self._workspace_is_reachable(workspace) is False:
                raise unknown_workspace_error(workspace, model_id)
            # Reachable, or the probe could not say: the alias is the suspect,
            # and the message names the workspace too because the caller chose
            # one and needs to see which was used.
            raise unknown_model_error(model_id)
        # The default workspace is the one every id had before this change, so
        # its message is the one it had before this change -- the ALIAS, not
        # "bioimage-io/<alias>". A bare id behaves identically, error text
        # included, and that is a requirement rather than a nicety.
        raise unknown_model_error(alias)

    # A per-use lock older than this is treated as abandoned by a crashed
    # replica. Same value, and the same reasoning, as the eviction scan's own
    # staleness limit: one number, so the two cannot drift into disagreeing
    # about whether a package is in use.
    IN_USE_LOCK_MAX_AGE_S = 600

    def _has_in_use_lock(self, package_dir: Path) -> bool:
        """Is another replica holding this package open right now?

        Synchronous on purpose: the only caller is the migration, which runs
        inside ``__init__`` where there is no event loop to await on.

        A lock whose name does not parse is treated as NOT holding the package.
        That is the same choice the eviction scan makes, and it is the safe one
        here for the opposite reason: an unparseable name must not be able to
        block a migration for ever.
        """
        try:
            lock_files = list(package_dir.glob(".in_use_*"))
        except (OSError, IOError):
            return False
        for lock_file in lock_files:
            try:
                # Filename format: .in_use_{replica_id}_{token_microseconds}
                token_us = int(lock_file.name.rsplit("_", 1)[-1])
            except (ValueError, IndexError):
                continue
            if time.time() - token_us / 1_000_000 < self.IN_USE_LOCK_MAX_AGE_S:
                return True
        return False

    def _migrate_flat_cache_layout(self) -> None:
        """Move legacy ``<cache_dir>/<alias>`` models under the default workspace.

        The layout changed from ``<cache_dir>/<alias>`` to
        ``<cache_dir>/.ws-<workspace>/<alias>``. Without this, every model already
        on disk becomes invisible and is downloaded again -- on a cold replica
        that is exactly the cost this cache exists to avoid.

        A directory is treated as a legacy model only if it carries an RDF
        (``bioimageio.yaml`` or ``rdf.yaml``), which is the same test the
        startup count uses. A directory that merely looks like a workspace is
        left alone, so running this twice is a no-op.
        """
        try:
            entries = list(self.cache_dir.iterdir())
        except (OSError, IOError):
            return
        destination_root = self._workspace_dir(self.default_workspace)
        for entry in entries:
            try:
                if not entry.is_dir() or entry.name.startswith("."):
                    # Markers, and every .ws-<workspace> directory.
                    continue
                if not any(
                    (entry / rdf).exists() for rdf in ("bioimageio.yaml", "rdf.yaml")
                ):
                    # Not a model: something this class did not put here.
                    continue
                if self._has_in_use_lock(entry):
                    # ANOTHER REPLICA IS READING THIS PACKAGE RIGHT NOW.
                    #
                    # The cache directory is shared by every replica of one
                    # application_id -- measured, not assumed: on the de.NBI
                    # worker it is <apps_workdir>/<ws>-<app_id>/home/models,
                    # one directory serving all replicas. During a Ray Serve
                    # rolling update a NEW replica starts while an OLD one is
                    # still serving, so this migration runs while old-code
                    # replicas hold packages open -- and the first rolling
                    # update after this change ships is exactly when it runs.
                    #
                    # Renaming the directory out from under such a reader turns
                    # its in-flight test or inference into a FileNotFoundError
                    # that surfaces as a failed model, not as a cache event.
                    # Leaving it is CHEAP, not free, and the difference is
                    # worth stating: until a later start migrates it, the
                    # legacy one-level branch of _iter_cached_model_dirs still
                    # finds it, so it stays evictable rather than holding the
                    # budget invisibly. But a request for the same model
                    # arriving under the new layout misses, re-downloads it
                    # under .ws-<workspace>/, and the deferred copy is then removed
                    # as the stale one. So the cost is one re-download of one
                    # model, bounded by the rolling-update window -- paid to
                    # avoid breaking a request that is in flight right now.
                    logger.info(
                        f"⏭️ Not migrating '{entry.name}' yet: another replica "
                        "is using it. It will migrate on a later start."
                    )
                    continue
                destination_root.mkdir(parents=True, exist_ok=True)
                target = destination_root / entry.name
                if target.exists():
                    # Already migrated and re-downloaded since; the newer copy
                    # under the workspace wins and the stale one goes.
                    shutil.rmtree(entry, ignore_errors=True)
                    continue
                entry.rename(target)
                logger.info(
                    f"📦 Migrated cached model '{entry.name}' to "
                    f"'{destination_root.name}/{entry.name}'."
                )
            except (OSError, IOError) as e:
                # A model that cannot be moved is left where it is: it will be
                # re-downloaded, which is slow but correct.
                logger.warning(f"⚠️ Could not migrate cached model {entry}: {e}")

    async def _remove_package(self, package_path: Path) -> None:
        """Safely remove package directory using atomic operations across replicas."""
        if not await asyncio.to_thread(package_path.exists):
            return

        try:
            # Use atomic rename for safe removal across replicas
            temp_dir = (
                package_path.parent
                / f".removing_{package_path.name}_{int(time.time() * 1000000)}"
            )
            await asyncio.to_thread(package_path.rename, temp_dir)
            logger.info(f"🔄 Atomically moved model for removal: '{package_path.name}'")

            # Remove the temporary directory
            await asyncio.to_thread(shutil.rmtree, temp_dir)
            logger.info(f"🗑️ Successfully removed cached model: '{package_path.name}'")

        except FileNotFoundError:
            # Another replica already removed it
            logger.info(
                f"🔍 Model '{package_path.name}' already removed by another replica"
            )
        except OSError as e:
            # Package might be in use, log but don't fail
            logger.warning(
                f"⚠️ Could not remove cached model '{package_path.name}': {e}"
            )
        except Exception as e:
            logger.error(
                f"❌ Unexpected error removing model '{package_path.name}': {e}"
            )

    async def _scan_cache_dir(self) -> None:
        """Scan the cache directory and validate existing models."""
        try:
            all_dirs = await asyncio.to_thread(lambda: list(self.cache_dir.iterdir()))
            local_dirs = []
            for d in all_dirs:
                if await asyncio.to_thread(d.is_dir) and not d.name.startswith("."):
                    local_dirs.append(d)
        except (OSError, IOError) as e:
            logger.warning(f"⚠️ Error reading cache directory: {e}")
            return

        # Check for any stale temporary directories
        all_temp_dirs = await asyncio.to_thread(
            lambda: list(self.cache_dir.glob(".temp_*"))
        )
        temp_dirs = []
        for d in all_temp_dirs:
            if await asyncio.to_thread(d.is_dir) and d.name != ".temp_":
                temp_dirs.append(d)
        for temp_dir in temp_dirs:
            # Remove stale temporary directories if timeout exceeded
            try:
                stat_result = await asyncio.to_thread(temp_dir.stat)
                if time.time() - stat_result.st_ctime > self.timeout_threshold:
                    await asyncio.to_thread(shutil.rmtree, temp_dir)
                    logger.info(f"🧹 Cleaned up stale temporary directory: {temp_dir}")
            except (OSError, IOError) as e:
                logger.warning(
                    f"⚠️ Failed to clean up stale temporary directory {temp_dir}: {e}"
                )

    async def _get_url_with_retry(
        self, url: str, params: Dict[str, str]
    ) -> httpx.Response:
        """
        Helper method to fetch a URL with retries.

        Implements a simple retry mechanism for HTTP GET requests to handle
        transient network issues. Retries the request up to 3 times with
        exponential backoff.

        Args:
            url: The URL to fetch
        Returns:
            The HTTP response object
        Raises:
            httpx.HTTPError: If all retry attempts fail
        """
        max_attempts = 4
        backoff = 0.2  # backoff: 0.2s, 0.4s, 0.8s
        backoff_multiplier = 2.0

        for attempt in range(1, max_attempts + 1):
            try:
                response = await self.client.get(url, params=params)
                response.raise_for_status()
                return response
            except Exception as e:
                # Don't retry on 4xx client errors (except 429 Too Many Requests)
                if isinstance(e, httpx.HTTPStatusError):
                    if (
                        400 <= e.response.status_code < 500
                        and e.response.status_code != 429
                    ):
                        return response

                if attempt < max_attempts:
                    # Sleep with exponential backoff before retrying
                    logger.warning(
                        f"Attempt {attempt}/{max_attempts} failed for URL {url}, "
                        f"params: {params}, error: {e}. Retrying in {backoff:.1f}s..."
                    )
                    await asyncio.sleep(backoff)
                    backoff *= backoff_multiplier
                else:
                    # If we get here, all retries failed due to errors (network, transport, etc.)
                    logger.error(
                        f"Failed to fetch URL '{url}' after {max_attempts} attempts: {e}"
                    )
                    if isinstance(e, httpx.HTTPStatusError):
                        return response
                    else:
                        raise e

    async def _check_model_published_status(self, model_id: str, stage: bool) -> None:
        """
        Check if a model is published by looking at its manifest status.

        Behavior:
        - Retries with exponential backoff on transient errors.
        - Falls back from stage=true to stage=false on 404.
        - Only raises 'not published' if status == 'request-review'.
        - Raises a RuntimeError if status could not be determined after retries.
        """
        artifact_url = self._artifact_base(model_id)

        response = await self._get_url_with_retry(
            url=artifact_url, params={"stage": str(stage).lower()}
        )

        if response.status_code == 404 and stage:
            logger.warning(
                f"⚠️ Staged version not found for model '{model_id}', trying committed version..."
            )
            response = await self._get_url_with_retry(
                url=artifact_url, params={"stage": "false"}
            )

        if is_artifact_absent(response):
            # This is the path infer() takes, so it is one of the two a
            # caller with a mistyped model id actually hits (test() takes
            # _fetch_file_list instead, guarded the same way). Reporting it as
            # a failed manifest download sent them to look at the network
            # instead of at their own string.
            await self.raise_unresolved_model_id(model_id)

        try:
            response.raise_for_status()
        except Exception as e:
            raise RuntimeError(
                f"Failed to download manifest from {artifact_url}"
            ) from e

        artifact = await asyncio.to_thread(yaml.safe_load, response.text)
        status = artifact["manifest"].get("status")

        # Explicit logic:
        # - Only treat as not published if status == "request-review"
        # - Any other status (including None) is considered published/acceptable
        if status == "request-review":
            raise ValueError(
                f"Model '{model_id}' is not published (status='request-review'). "
                f"Only published models are allowed."
            )

    async def _wait_for_download_completion(
        self, model_id: str, package_dir: Path, max_wait_time: int = 300
    ) -> bool:
        """Wait for another replica to finish downloading. Returns True if successful.

        ``model_id`` is the QUALIFIED id, and it is a parameter rather than
        something re-derived from ``package_dir`` so that the marker and temp
        paths read here are byte-identical to the ones the claiming replica
        wrote -- see :meth:`_downloading_marker`.
        """
        import aiofiles

        start_time = time.time()
        downloading_marker = self._downloading_marker(model_id)

        logger.info(f"⏳ Waiting for download completion: {package_dir.name}")

        check_interval = 2.0
        while time.time() - start_time < max_wait_time:
            try:
                # Check if download is complete (package exists and no downloading marker)
                if await asyncio.to_thread(
                    package_dir.exists
                ) and not await asyncio.to_thread(downloading_marker.exists):
                    logger.info(
                        f"✅ Download of model '{package_dir.name}' completed by another replica."
                    )
                    return True

                # Check if download failed (no package and no downloading marker)
                if not await asyncio.to_thread(
                    package_dir.exists
                ) and not await asyncio.to_thread(downloading_marker.exists):
                    logger.warning(
                        f"⚠️ Download of model '{package_dir.name}' appears to have failed on another replica."
                    )
                    return False

                # Check if download has timed out
                if await asyncio.to_thread(downloading_marker.exists):
                    try:
                        async with aiofiles.open(downloading_marker, "r") as f:
                            lock_data = await asyncio.to_thread(
                                json.loads, await f.read()
                            )

                        download_start_time = lock_data.get("start_time", 0)
                        elapsed_time = time.time() - download_start_time

                        if elapsed_time > self.timeout_threshold:

                            logger.warning(
                                f"🕒 Download by replica '{lock_data.get('replica_id', 'unknown')}' has timed out ({elapsed_time:.1f}s > {self.timeout_threshold:.1f}s)"
                            )

                            # Remove stale downloading directory
                            temp_download_dir = self._temp_download_dir(
                                model_id, download_start_time
                            )
                            if await asyncio.to_thread(temp_download_dir.exists):
                                try:
                                    await asyncio.to_thread(
                                        shutil.rmtree, temp_download_dir
                                    )
                                    logger.info(
                                        f"🧹 Cleaned up stale download directory: {temp_download_dir}"
                                    )
                                except Exception as e:
                                    logger.warning(
                                        f"⚠️ Failed to clean up stale download directory: {e}"
                                    )

                            return False

                    except FileNotFoundError:
                        # Marker removed by the owning replica between exists() and
                        # open() — the download just finished. Re-check package state
                        # on the next loop instead of mis-reading success as failure.
                        pass
                    except (json.JSONDecodeError, KeyError, OSError, IOError):
                        # Corrupted or unreadable lock file, treat as timed out
                        logger.warning(
                            f"⚠️ Corrupted lock file detected, treating as timed out"
                        )
                        return False

            except (OSError, IOError) as e:
                # Handle filesystem errors gracefully
                logger.warning(f"⚠️ Filesystem error while waiting: {e}")

            await asyncio.sleep(check_interval)

        # Timeout reached
        logger.warning(
            f"⏰ Timeout waiting for '{package_dir.name}' download completion."
        )
        return False

    async def _get_cached_models_info(self) -> List[Dict[str, Union[str, float, bool]]]:
        """Get information about all cached models including access times and locks."""
        import aiofiles

        models_info = []

        for model_id, item in await self._iter_cached_model_dirs():
            try:
                access_file = item / ".last_access"
                meta_file = item / ".file_metadata.json"
                downloading_marker = self._downloading_marker(model_id)

                # Check if currently downloading
                is_downloading = await asyncio.to_thread(downloading_marker.exists)

                # Get last access time
                last_access = 0
                if await asyncio.to_thread(access_file.exists):
                    try:
                        access_content = await asyncio.to_thread(access_file.read_text)
                        last_access = float(access_content.strip())
                    except (ValueError, FileNotFoundError, OSError, IOError):
                        last_access = 0

                # A model is locked if any non-stale per-use lock file exists
                # (created by BioimageioPackage.__aenter__, removed by __aexit__).
                # Lock files older than 10 minutes are treated as stale (e.g. from
                # a crashed replica) and ignored to prevent indefinite eviction block.
                in_use_lock_max_age_s = self.IN_USE_LOCK_MAX_AGE_S
                in_use_files = await asyncio.to_thread(
                    lambda: list(item.glob(".in_use_*"))
                )
                is_locked = False
                for lock_file in in_use_files:
                    try:
                        # Filename format: .in_use_{replica_id}_{token_microseconds}
                        token_us = int(lock_file.name.rsplit("_", 1)[-1])
                        age_s = time.time() - token_us / 1_000_000
                        if age_s < in_use_lock_max_age_s:
                            is_locked = True
                            break
                        else:
                            logger.warning(
                                f"⚠️ Ignoring stale in-use lock '{lock_file.name}' "
                                f"({age_s:.0f}s old > {in_use_lock_max_age_s}s limit)"
                            )
                    except (ValueError, IndexError):
                        # Unrecognised filename format – ignore
                        logger.warning(
                            f"⚠️ Ignoring in-use lock file with unrecognised format: '{lock_file.name}'"
                        )
                        continue

                # Get download time from file metadata
                download_time = 0
                if await asyncio.to_thread(meta_file.exists):
                    try:
                        async with aiofiles.open(meta_file, "r") as f:
                            content = await f.read()
                            metadata = await asyncio.to_thread(json.loads, content)
                        # Get the newest timestamp from all files
                        timestamps = [
                            float(ts)
                            for ts in metadata.values()
                            if isinstance(ts, (int, float, str))
                        ]
                        download_time = max(timestamps) if timestamps else 0
                    except (
                        ValueError,
                        FileNotFoundError,
                        OSError,
                        IOError,
                        json.JSONDecodeError,
                    ):
                        download_time = 0

                # Calculate model size in bytes
                model_size_bytes = await self._calculate_model_size(item)

                models_info.append(
                    {
                        # The QUALIFIED id, so an eviction log line says which
                        # workspace's copy of an alias went.
                        "model_id": model_id,
                        "path": item,
                        "last_access": last_access,
                        "download_time": download_time,
                        "size_bytes": model_size_bytes,
                        "is_locked": is_locked,
                        "is_downloading": is_downloading,
                    }
                )
            except (OSError, IOError) as e:
                # Skip problematic directories but continue processing others
                logger.warning(f"⚠️ Error processing cache directory {item}: {e}")
                continue

        return models_info

    async def _calculate_model_size(self, model_dir: Path) -> int:
        """Calculate the total size of a model directory in bytes."""
        total_size = 0
        try:
            all_items = await asyncio.to_thread(lambda: list(model_dir.rglob("*")))
            for item in all_items:
                if await asyncio.to_thread(item.is_file):
                    try:
                        stat_result = await asyncio.to_thread(item.stat)
                        total_size += stat_result.st_size
                    except (OSError, IOError):
                        # Skip files that can't be accessed
                        continue
        except (OSError, IOError):
            # Return 0 if directory can't be accessed
            pass
        return total_size

    async def _ensure_cache_space(
        self,
        model_id: str,
        model_size_bytes: int,
        max_retries: int = 10,
        retry_delay: float = 5.0,
    ) -> None:
        """Ensure there's space in cache for a new model, evicting old ones if necessary."""
        logger.info(
            f"🔍 Checking cache space for new model: '{model_id}' ({model_size_bytes / (1024*1024):.1f} MB)"
        )

        for attempt in range(max_retries):
            # Add small random delay to reduce contention between replicas
            if attempt > 0:
                delay = retry_delay + random.uniform(0, 2)
                await asyncio.sleep(delay)

            models_info = await self._get_cached_models_info()

            # Calculate current cache size in bytes.
            current_size_bytes = sum(model["size_bytes"] for model in models_info)

            logger.info(
                f"📊 Current cache usage: {current_size_bytes / (1024*1024*1024):.3f} GB / {self.cache_size_bytes / (1024*1024*1024):.3f} GB"
            )

            if current_size_bytes + model_size_bytes <= self.cache_size_bytes:
                logger.info(f"✅ Cache space available for model '{model_id}'")
                return

            # Need to evict models - sort by last access time (oldest first)
            evictable_models = [
                model
                for model in models_info
                if not model["is_locked"] and not model["is_downloading"]
            ]

            if not evictable_models:
                if attempt < max_retries - 1:
                    logger.warning(f"⚠️ No evictable models found, retrying...")
                    continue
                else:
                    logger.warning(f"⚠️ Could not evict any models, proceeding anyway")
                    return

            # Sort by last access time (oldest first)
            evictable_models.sort(key=lambda x: x["last_access"])

            # Evict models until we have enough space
            space_needed = (
                current_size_bytes + model_size_bytes
            ) - self.cache_size_bytes

            for oldest_model in evictable_models:
                if space_needed <= 0:
                    break

                logger.info(
                    f"🗑️ Evicting model: {oldest_model['model_id']} ({oldest_model['size_bytes'] / (1024*1024):.1f} MB, last accessed: {oldest_model['last_access']})"
                )

                try:
                    await self._remove_package(oldest_model["path"])
                    logger.info(
                        f"✅ Successfully evicted model: {oldest_model['model_id']} ({oldest_model['size_bytes'] / (1024*1024):.1f} MB)"
                    )
                    space_needed -= oldest_model["size_bytes"]
                except Exception as e:
                    logger.error(
                        f"❌ Failed to evict model '{oldest_model['model_id']}': {e}"
                    )

            # Check if we've freed enough space
            if space_needed <= 0:
                logger.info(
                    f"✅ Successfully freed enough cache space for model '{model_id}'"
                )
                return
            elif attempt < max_retries - 1:
                logger.warning(
                    f"⚠️ Still need {space_needed / (1024*1024):.1f} MB more space, retrying..."
                )
                await asyncio.sleep(retry_delay)
                continue
            else:
                logger.warning(f"⚠️ Could not free enough space, proceeding anyway")
                return

    async def _fetch_file_list(self, model_id: str, stage: bool = False) -> List[dict]:
        """Fetch the list of files for a model from the bioimage.io artifacts API."""
        files_url = f"{self._artifact_base(model_id)}/files/"
        response = await self._get_url_with_retry(
            url=files_url, params={"stage": str(stage).lower()}
        )

        if response.status_code == 404 and stage:
            # If staged version doesn't exist, try with stage=false
            logger.warning(
                f"⚠️ Staged file list not found for model '{model_id}', trying committed version..."
            )
            response = await self._get_url_with_retry(
                url=files_url, params={"stage": "false"}
            )

        if is_artifact_absent(response):
            # The third way into a model, and the one ``test()`` takes: it calls
            # get_model_package with allow_unpublished=True, which SKIPS the
            # published-status check, so it never reaches the guard there and
            # would otherwise still report a mistyped id as a failed fetch.
            await self.raise_unresolved_model_id(model_id)

        try:
            response.raise_for_status()
        except Exception as e:
            raise RuntimeError(
                f"Failed to fetch file list for model '{model_id}'"
            ) from e

        return response.json()

    @staticmethod
    def _tracked_remote_files(file_list: List[dict]) -> Dict[str, dict]:
        """The files of an artifact that make up its cached package, by name.

        ONE definition, because the package's version is derived from it:
        ``.file_metadata.json`` records exactly these files' ``last_modified``
        and :meth:`_get_latest_remote_modified_time` takes their max.
        :meth:`remote_package_version` must compute the same number from the
        server, or a version read remotely never equals one read from disk.
        ``test_report.json`` is excluded because ``test()`` rewrites it.
        """
        return {
            f["name"]: f
            for f in file_list
            if f.get("type") == "file" and f.get("name") != "test_report.json"
        }

    async def remote_package_version(self, model_id: str) -> float:
        """The COMMITTED package's version as the server has it now, or ``0.0``.

        The same quantity as :meth:`_get_latest_remote_modified_time` reads
        off a cached package -- the newest ``last_modified`` among the
        tracked files -- but fetched from the artifact's file list rather than
        read from disk, so it moves when the author re-uploads even if this
        replica never downloads the new version. One HTTP request; raises
        whatever :meth:`_fetch_file_list` raises.
        """
        file_list = await self._fetch_file_list(model_id, stage=False)
        tracked = self._tracked_remote_files(file_list)
        return max(
            (float(f.get("last_modified") or 0.0) for f in tracked.values()),
            default=0.0,
        )

    async def _calculate_remote_model_size(self, file_list: List[dict]) -> int:
        """Calculate the total size of a model from its file list."""
        total_size = 0
        for file_info in file_list:
            if file_info.get("type") == "file" and "size" in file_info:
                total_size += file_info["size"]
        return total_size

    async def _download_file(
        self,
        model_id: str,
        model_dir: Path,
        file_meta: dict,
        stage: bool = False,
    ):
        """Download a single file for a model."""
        import aiofiles

        file_url = f"{self._artifact_base(model_id)}/files/{file_meta['name']}"
        file_path = model_dir / file_meta["name"]

        # Create parent directories if needed
        await asyncio.to_thread(file_path.parent.mkdir, parents=True, exist_ok=True)

        response = await self._get_url_with_retry(
            url=file_url, params={"stage": str(stage).lower()}
        )

        if response.status_code == 404 and stage:
            # If staged version doesn't exist, try with stage=false
            response = await self._get_url_with_retry(
                url=file_url, params={"stage": "false"}
            )

        try:
            response.raise_for_status()
        except Exception as e:
            raise RuntimeError(
                f"Failed to download file '{file_meta['name']}' for model '{model_id}'"
            ) from e

        async with aiofiles.open(file_path, "wb") as f:
            await f.write(response.content)

        return file_meta["name"], file_meta["last_modified"]

    async def _download_model_files(
        self,
        model_id: str,
        model_dir: Path,
        stage: bool = False,
        check_newer_files: bool = True,
        file_list: Optional[List[dict]] = None,
    ):
        """Download all files for a model using concurrent downloads."""
        import aiofiles

        await asyncio.to_thread(model_dir.mkdir, parents=True, exist_ok=True)

        meta_path = model_dir / ".file_metadata.json"
        old_meta = {}
        if check_newer_files and await asyncio.to_thread(meta_path.exists):
            async with aiofiles.open(meta_path, "r") as f:
                content = await f.read()
                old_meta = await asyncio.to_thread(json.loads, content)

        # Use provided file list or fetch it if not provided
        if file_list is None:
            file_list = await self._fetch_file_list(model_id, stage=stage)
        remote_files = self._tracked_remote_files(file_list)

        # Get local files (excluding metadata files)
        all_files = await asyncio.to_thread(lambda: list(model_dir.glob("*")))
        local_files = set()
        for f in all_files:
            if await asyncio.to_thread(f.is_file) and not f.name.startswith("."):
                local_files.add(f.name)

        # Determine files to delete
        remote_file_names = set(remote_files.keys())
        files_to_delete = local_files - remote_file_names
        for fname in files_to_delete:
            (model_dir / fname).unlink()

        # Determine files to download
        files_to_download = []
        for name, meta in remote_files.items():
            if not check_newer_files:
                files_to_download.append(meta)
            elif name not in old_meta or meta["last_modified"] > old_meta[name]:
                files_to_download.append(meta)

        tasks = [
            self._download_file(model_id, model_dir, f, stage=stage)
            for f in files_to_download
        ]
        results = await asyncio.gather(*tasks)

        # Update metadata
        # Keep metadata only for currently tracked remote files.
        new_meta = {name: old_meta[name] for name in remote_files if name in old_meta}
        for name, ts in results:
            new_meta[name] = ts

        async with aiofiles.open(meta_path, "w") as f:
            await f.write(json.dumps(new_meta, indent=2))

        return {
            "downloaded": [name for name, _ in results],
            "deleted": list(files_to_delete),
            "skipped": list(remote_file_names - {name for name, _ in results}),
        }

    async def _create_package(self, model_id: str, stage: bool) -> None:
        """
        Create or update a model package in the cache directory.

        Downloads all files of a model artifact from the bioimage.io workspace.
        If files already exist, they are updated only if newer versions are available.
        Uses atomic operations to prevent conflicts between replicas.
        """
        import aiofiles

        package_dir = self._package_dir(model_id)
        downloading_marker = self._downloading_marker(model_id)

        # Fetch file list once at the beginning
        file_list = None
        try:
            file_list = await self._fetch_file_list(model_id, stage=stage)
        except (UnknownModelError, UnknownWorkspaceError):
            # Pass straight through. Wrapping it produced a self-contradicting
            # message and put the download-type exception back on test()'s path.
            raise
        except Exception as e:
            logger.error(f"❌ Failed to fetch file list for model '{model_id}': {e}")
            raise RuntimeError(f"Failed to fetch file list for model {model_id}: {e}")

        # Calculate model size from file list
        model_size_bytes = await self._calculate_remote_model_size(file_list)
        logger.info(
            f"📊 Model '{model_id}' size: {model_size_bytes / (1024*1024):.1f} MB"
        )

        # Check if model already exists
        if await asyncio.to_thread(package_dir.exists):
            logger.info(
                f"💾 Model '{model_id}' already exists, checking for updates..."
            )

            # Check if files need updating by comparing with remote file list
            try:
                remote_files = self._tracked_remote_files(file_list)

                # Get local file metadata
                meta_path = package_dir / ".file_metadata.json"
                local_meta = {}
                if await asyncio.to_thread(meta_path.exists):
                    async with aiofiles.open(meta_path, "r") as f:
                        content = await f.read()
                        local_meta = await asyncio.to_thread(json.loads, content)

                # Check for files that need updating
                files_need_update = False
                for name, remote_file in remote_files.items():
                    if (
                        name not in local_meta
                        or remote_file["last_modified"] > local_meta[name]
                    ):
                        files_need_update = True
                        logger.info(
                            f"📄 File '{name}' needs update (remote: {remote_file['last_modified']}, local: {local_meta.get(name, 'missing')})"
                        )
                        break

                # Check for files that no longer exist remotely
                all_local_files = await asyncio.to_thread(
                    lambda: list(package_dir.glob("*"))
                )
                local_files = set()
                for f in all_local_files:
                    if await asyncio.to_thread(f.is_file) and not f.name.startswith(
                        "."
                    ):
                        local_files.add(f.name)
                remote_file_names = set(remote_files.keys())
                files_to_delete = local_files - remote_file_names
                if files_to_delete:
                    files_need_update = True
                    logger.info(f"🗑️ Files to delete: {list(files_to_delete)}")

                if not files_need_update:
                    logger.info(f"✅ Model '{model_id}' is up to date")
                    # Update access time and return
                    access_file = package_dir / ".last_access"
                    try:
                        await asyncio.to_thread(
                            access_file.write_text, str(time.time())
                        )
                    except (OSError, IOError) as e:
                        logger.warning(
                            f"⚠️ Failed to update access time for existing model: {e}"
                        )
                    return

                logger.info(
                    f"🔄 Model '{model_id}' needs updates, proceeding with download..."
                )

            except Exception as e:
                logger.warning(
                    f"⚠️ Failed to check for updates: {e}. Proceeding with download..."
                )
                # Continue with download if update check fails

        # Try to claim the download by creating a downloading marker atomically
        try:
            lock_data = {
                "replica_id": self.replica_id,
                "start_time": time.time(),
                "model_id": model_id,
                "stage": stage,
            }
            async with aiofiles.open(downloading_marker, "x") as f:
                await f.write(json.dumps(lock_data, indent=2))
            logger.info(f"🔒 Claimed download for model '{model_id}'.")
        except FileExistsError:
            # Another replica is downloading, wait for completion
            logger.info(f"⏳ Another replica is downloading '{model_id}', waiting...")
            if await self._wait_for_download_completion(model_id, package_dir):
                # Update access time
                access_file = package_dir / ".last_access"
                try:
                    await asyncio.to_thread(access_file.write_text, str(time.time()))
                except (OSError, IOError) as e:
                    logger.warning(f"⚠️ Failed to update access time after waiting: {e}")
                return
            else:
                # Download failed or timed out, try to claim it ourselves

                # Remove stale marker (a concurrent waiter may have already removed it)
                downloading_marker.unlink(missing_ok=True)

                logger.info(
                    f"🧹 Cleaned up stale download marker for model '{model_id}'."
                )

                # Retry claiming
                try:
                    # Update lock data with new start time
                    lock_data["start_time"] = time.time()
                    async with aiofiles.open(downloading_marker, "x") as f:
                        await f.write(json.dumps(lock_data, indent=2))
                    logger.info(
                        f"🔄 Claimed download after timeout for model '{model_id}'."
                    )
                except FileExistsError:
                    raise RuntimeError(
                        f"Failed to claim download for model {model_id} after timeout"
                    )

        try:
            # Ensure cache space AFTER claiming download (so download marker counts towards limit)
            await self._ensure_cache_space(model_id, model_size_bytes)

            # Create temporary download directory
            temp_download_dir = self._temp_download_dir(
                model_id, lock_data["start_time"]
            )

            await asyncio.to_thread(temp_download_dir.mkdir)
            # The final location is <cache_dir>/.ws-<workspace>/<alias>, so the
            # workspace level has to exist before the rename below. A plain
            # rename into a missing parent raises FileNotFoundError, which the
            # wrapper would report as a failed DOWNLOAD.
            await asyncio.to_thread(
                package_dir.parent.mkdir, parents=True, exist_ok=True
            )
            logger.info(
                f"📁 Starting download of model '{model_id}' to temporary directory."
            )

            # If updating an existing package, copy existing files to temp directory first
            if await asyncio.to_thread(package_dir.exists):
                logger.info(
                    f"📋 Copying existing files to temporary directory for update..."
                )
                try:
                    # Copy all existing files except access tracking files
                    for item in await asyncio.to_thread(
                        lambda: list(package_dir.iterdir())
                    ):
                        if await asyncio.to_thread(item.is_file) and item.name not in [
                            ".last_access"
                        ]:
                            dest_file = temp_download_dir / item.name
                            await asyncio.to_thread(
                                dest_file.parent.mkdir, parents=True, exist_ok=True
                            )
                            await asyncio.to_thread(shutil.copy2, item, dest_file)
                        elif await asyncio.to_thread(item.is_dir):
                            dest_dir = temp_download_dir / item.name
                            await asyncio.to_thread(
                                shutil.copytree, item, dest_dir, dirs_exist_ok=True
                            )
                    logger.info(f"✅ Copied existing files to temporary directory")
                except Exception as e:
                    logger.warning(
                        f"⚠️ Failed to copy existing files: {e}. Starting fresh download..."
                    )

            download_start = time.time()

            # Use concurrent file download for all models, passing the pre-fetched file list
            download_result = await self._download_model_files(
                model_id=model_id,
                model_dir=temp_download_dir,
                stage=stage,
                check_newer_files=True,  # Always check for newer files when updating
                file_list=file_list,  # Pass the file list we fetched at the beginning
            )

            logger.info(
                f"📦 Downloaded {len(download_result['downloaded'])} files for model '{model_id}'."
            )

            download_duration = time.time() - download_start
            logger.info(
                f"⚡ Download completed in {download_duration:.2f}s for model '{model_id}'."
            )

            # Atomically move to final location (handle existing directory)
            if await asyncio.to_thread(package_dir.exists):
                # For updates: move existing dir away, move temp dir to final location, then remove old dir
                backup_dir = (
                    self.cache_dir
                    / f".backup_{self._flat_key(model_id)}_{int(time.time() * 1000000)}"
                )
                await asyncio.to_thread(package_dir.rename, backup_dir)
                await asyncio.to_thread(temp_download_dir.rename, package_dir)
                await asyncio.to_thread(shutil.rmtree, backup_dir)
                logger.info(
                    f"🔄 Atomically updated model '{model_id}' in final location."
                )
            else:
                # For new models: simple rename
                temp_download_dir.rename(package_dir)
                logger.info(
                    f"🔄 Atomically moved model '{model_id}' to final location."
                )

            # Create last access file (file metadata is already created by self._download_model_files)
            current_time = time.time()
            access_file = package_dir / ".last_access"

            try:
                await asyncio.to_thread(access_file.write_text, str(current_time))
            except (OSError, IOError) as e:
                logger.warning(f"⚠️ Failed to create access file for new model: {e}")

        except (UnknownModelError, UnknownWorkspaceError):
            raise
        except Exception as e:
            logger.error(f"❌ Failed to download model '{model_id}': {e}")
            # Clean up temporary directory
            if await asyncio.to_thread(temp_download_dir.exists):
                try:
                    await asyncio.to_thread(shutil.rmtree, temp_download_dir)
                except Exception as cleanup_error:
                    logger.warning(
                        f"⚠️ Failed to cleanup temp directory: {cleanup_error}"
                    )
            raise RuntimeError(f"Failed to download model {model_id}: {e}")
        finally:
            # Remove downloading marker
            try:
                downloading_marker.unlink()
                logger.info(f"🔓 Released download claim for model '{model_id}'.")
            except (FileNotFoundError, OSError) as e:
                logger.warning(f"⚠️ Failed to remove downloading marker: {e}")

        logger.info(f"🎉 Successfully completed download of model '{model_id}'.")

    async def _get_latest_remote_modified_time(self, package_path: Path) -> float:
        """Get the latest tracked remote last-modified time from .file_metadata.json."""
        import aiofiles

        meta_path = package_path / ".file_metadata.json"
        if await asyncio.to_thread(meta_path.exists):
            async with aiofiles.open(meta_path, "r") as f:
                content = await f.read()
                metadata = await asyncio.to_thread(json.loads, content)
                return max(metadata.values(), default=0.0)
        return 0.0

    async def get_model_package(
        self,
        model_id: str,
        stage: bool,
        allow_unpublished: bool,
        cache: str = "check",
        workspace: Optional[str] = None,
    ) -> "BioimageioPackage":
        """Get a cached model package, honoring the ``cache`` policy.

        ``cache`` is one of ``"skip"`` (force a complete re-download),
        ``"check"`` (verify the cached files against upstream and update the
        stale ones — the default), or ``"reuse"`` (trust an existing local
        package as-is, with no freshness round-trip; download only if absent).

        ``workspace`` names the Hypha workspace holding the model. It is the
        single place an id is qualified: every ``model_id`` below this line is
        ``workspace/alias``, which is what makes the cache path, the artifact
        URL and the marker keys agree. Omit it and a bare ``model_id`` falls
        back to :attr:`default_workspace`, i.e. the public collection — the
        behaviour every caller had before workspaces were threaded through.
        """
        model_id = self._qualify(model_id, workspace)

        # Check if model is published
        if not allow_unpublished:
            await self._check_model_published_status(model_id, stage=stage)

        package_path = self._package_dir(model_id)
        if cache == "skip" and await asyncio.to_thread(package_path.exists):
            await self._remove_package(package_path)

        # "reuse" skips the remote file-list fetch when a local copy exists;
        # "skip"/"check" both go through _create_package (which fetches the
        # remote listing and updates stale files).
        if cache == "reuse" and await asyncio.to_thread(package_path.exists):
            logger.info(
                f"♻️ Reusing cached package for '{model_id}' without a "
                f"freshness check (cache='reuse')"
            )
        else:
            await self._create_package(model_id, stage=stage)

        # Get latest tracked remote last-modified time from .file_metadata.json
        latest_remote_modified = await self._get_latest_remote_modified_time(
            package_path
        )

        return BioimageioPackage(
            package_path=package_path,
            latest_remote_modified=latest_remote_modified,
            replica_id=self.replica_id,
        )
