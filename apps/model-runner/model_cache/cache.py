"""LRU model cache for bioimage.io model packages.

The ``ModelCache`` downloads model artifacts from the BioImage.IO Hypha
workspace, stores them under a per-worker ``./models`` directory, and
coordinates across replicas with on-disk markers so two replicas don't
download the same model twice. It also implements LRU eviction so the
cache stays under a configured size budget.

Public surface used by ``EntryDeployment``:

* ``ModelCache(cache_size_in_gb, replica_id)`` — constructor
* ``await cache.get_model_package(model_id, stage, allow_unpublished, cache)``
  — returns a :class:`BioimageioPackage` ready to use in an ``async with``
* ``cache.client`` — the shared ``httpx.AsyncClient`` for downloads
* ``cache._get_url_with_retry(url, params)`` — exposed because the entry
  uses the same retry/backoff for RDF and documentation fetches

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
from typing import Dict, List, Optional, Union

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


def unknown_model_error(model_id: str) -> "UnknownModelError":
    """One wording for an unknown model id, wherever it is detected."""
    return UnknownModelError(
        f"Unknown model '{model_id}': the bioimage.io collection has no such "
        "entry. Give the model's bare alias ('affable-shark') or its fully "
        "qualified id ('bioimage-io/affable-shark'), and use search_models() to "
        "find one. Nothing failed to download."
    )


class ModelCache:
    def __init__(
        self,
        cache_size_in_gb: float,
        replica_id: str,
    ):
        self.cache_dir = Path.home() / "models"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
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
        artifact_url = f"https://hypha.aicell.io/bioimage-io/artifacts/{model_id}"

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
            raise unknown_model_error(model_id)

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
        self, package_dir: Path, max_wait_time: int = 300
    ) -> bool:
        """Wait for another replica to finish downloading. Returns True if successful."""
        import aiofiles

        start_time = time.time()
        downloading_marker = (
            package_dir.parent / f".downloading_{package_dir.name}.lock"
        )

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
                            temp_download_dir = (
                                self.cache_dir
                                / f".temp_{package_dir.name}_{int(download_start_time * 1000000)}"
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

        try:
            items = await asyncio.to_thread(lambda: list(self.cache_dir.iterdir()))
        except (OSError, IOError) as e:
            logger.warning(f"⚠️ Error reading models directory: {e}")
            return models_info

        for item in items:
            try:
                if not await asyncio.to_thread(item.is_dir) or item.name.startswith(
                    "."
                ):
                    continue

                access_file = item / ".last_access"
                meta_file = item / ".file_metadata.json"
                downloading_marker = self.cache_dir / f".downloading_{item.name}.lock"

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
                in_use_lock_max_age_s = 600  # 10 minutes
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
                        "model_id": item.name,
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
        files_url = f"https://hypha.aicell.io/bioimage-io/artifacts/{model_id}/files/"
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
            raise unknown_model_error(model_id)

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

        file_url = f"https://hypha.aicell.io/bioimage-io/artifacts/{model_id}/files/{file_meta['name']}"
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

        package_dir = self.cache_dir / model_id
        downloading_marker = self.cache_dir / f".downloading_{model_id}.lock"

        # Fetch file list once at the beginning
        file_list = None
        try:
            file_list = await self._fetch_file_list(model_id, stage=stage)
        except UnknownModelError:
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
            if await self._wait_for_download_completion(package_dir):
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
            temp_download_dir = (
                self.cache_dir
                / f".temp_{model_id}_{int(lock_data['start_time'] * 1000000)}"
            )

            await asyncio.to_thread(temp_download_dir.mkdir)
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
                    self.cache_dir / f".backup_{model_id}_{int(time.time() * 1000000)}"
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

        except UnknownModelError:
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

    # === Local-cache fallback (row 1631: zoo files/ listing returns 500) ===
    #
    # OFF unless MODEL_RUNNER_CACHE_FALLBACK=1, so a deployment that does not
    # opt in behaves exactly as before. When ON and the remote file listing or
    # a file fetch fails, the model is served from a copy already on this
    # node: this app's own cache, or the cache of another BioEngine app on the
    # same node (``<apps_workdir>/*/home/models``), plus any directory in
    # MODEL_RUNNER_FALLBACK_CACHE_DIRS. Nothing is ever written to another
    # app's cache: verified files are COPIED into ``<cache>/.fallback/<id>``.
    #
    # A file is served only if its sha256 equals the sha256 the Zoo's own
    # manifest declares for it (the manifest endpoint does not touch the file
    # store, so it still answers during a file-store outage). Files the
    # manifest declares no sha256 for (typically covers and documentation) are
    # served too, because the RDF loader refuses a package without them, but
    # they are listed under ``unverified_files`` and ``all_files_verified`` is
    # then False.
    # The RDF itself must be declared (``manifest.file_sha256``) and match.
    _FALLBACK_REMOTE_DOWN_SEC = 120.0

    @staticmethod
    def fallback_enabled() -> bool:
        return os.getenv("MODEL_RUNNER_CACHE_FALLBACK", "").strip().lower() in (
            "1",
            "true",
            "yes",
        )

    def _fallback_candidate_roots(self) -> List[Path]:
        roots: List[Path] = []
        seen = set()

        def add(p: Path) -> None:
            try:
                rp = p.resolve()
            except OSError:
                return
            if rp in seen or not os.access(rp, os.R_OK | os.X_OK):
                return
            seen.add(rp)
            roots.append(rp)

        add(self.cache_dir)
        # <apps_workdir>/<ws>-<app>/home/models -> <apps_workdir>
        apps_root = self.cache_dir.resolve().parent.parent.parent
        try:
            for d in sorted(apps_root.glob("*/home/models")):
                add(d)
        except OSError:
            pass
        for extra in os.getenv("MODEL_RUNNER_FALLBACK_CACHE_DIRS", "").split(
            os.pathsep
        ):
            if extra.strip():
                add(Path(extra.strip()))
        return roots

    async def _fetch_zoo_artifact(self, model_id: str) -> dict:
        """The artifact record (manifest included) from the Zoo's metadata
        endpoint, which is served from the database, not the file store."""
        url = f"https://hypha.aicell.io/bioimage-io/artifacts/{model_id}"
        response = await self._get_url_with_retry(url=url, params={"stage": "false"})
        if is_artifact_absent(response):
            raise unknown_model_error(model_id)
        response.raise_for_status()
        return await asyncio.to_thread(yaml.safe_load, response.text)

    @staticmethod
    def declared_sha256(manifest: dict) -> Dict[str, str]:
        """Every relative file name the manifest pins to a sha256."""
        out: Dict[str, str] = {}

        def norm(src: str) -> Optional[str]:
            if not isinstance(src, str) or "://" in src:
                return None
            if ".py:" in src:  # spec 0.4 "file.py:Class"
                src = src.split(":")[0]
            while src.startswith("./"):
                src = src[2:]
            return src or None

        def walk(x) -> None:
            if isinstance(x, dict):
                src, sha = x.get("source"), x.get("sha256")
                name = norm(src) if isinstance(sha, str) else None
                if name:
                    out[name] = sha.lower()
                # model spec 0.4: architecture: "file.py:Class" + architecture_sha256
                arch, arch_sha = x.get("architecture"), x.get("architecture_sha256")
                if isinstance(arch, str) and isinstance(arch_sha, str):
                    name = norm(arch.split(":")[0])
                    if name:
                        out[name] = arch_sha.lower()
                for v in x.values():
                    walk(v)
            elif isinstance(x, list):
                for v in x:
                    walk(v)

        walk(manifest)
        for name, sha in (manifest.get("file_sha256") or {}).items():
            if isinstance(sha, str):
                out[name] = sha.lower()
        return out

    @staticmethod
    def _sha256_of(path: Path) -> str:
        import hashlib

        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    def _verify_dir(self, pkg: Path, declared: Dict[str, str]) -> dict:
        """Hash every non-hidden file under ``pkg`` against ``declared``.

        Returns ``{"ok": bool, "reason": str, "files": [...], "undeclared": [...]}``.
        ``ok`` needs: an RDF that is declared and matches, and NO declared file
        that is present with a different hash.
        """
        rdf_name = next(
            (n for n in ("bioimageio.yaml", "rdf.yaml") if (pkg / n).is_file()), None
        )
        if rdf_name is None:
            return {"ok": False, "reason": "no RDF in the cached copy"}
        if rdf_name not in declared:
            return {
                "ok": False,
                "reason": f"the Zoo manifest declares no sha256 for {rdf_name}",
            }
        files, undeclared = [], []
        for p in sorted(pkg.rglob("*")):
            rel = p.relative_to(pkg).as_posix()
            if not p.is_file() or any(part.startswith(".") for part in rel.split("/")):
                continue
            if rel not in declared:
                undeclared.append(
                    {
                        "name": rel,
                        "sha256": self._sha256_of(p),
                        "bytes": p.stat().st_size,
                    }
                )
                continue
            sha = self._sha256_of(p)
            if sha != declared[rel]:
                return {
                    "ok": False,
                    "reason": f"{rel}: cached sha256 {sha} != Zoo-declared {declared[rel]}",
                }
            files.append({"name": rel, "sha256": sha, "bytes": p.stat().st_size})
        return {
            "ok": True,
            "reason": "",
            "rdf_name": rdf_name,
            "files": files,
            "undeclared": undeclared,
        }

    @staticmethod
    def _load_serving_record(serve_dir: Path) -> Optional[dict]:
        """The record of a finished serving copy, if every file it lists is
        still there at the recorded size. A copy is written once (tmp dir,
        then one rename) and never modified, so this is enough to reuse it."""
        try:
            record = json.loads((serve_dir / ".fallback_record.json").read_text())
        except (OSError, ValueError):
            return None
        for f in list(record.get("files") or []) + list(
            record.get("unverified_files") or []
        ):
            try:
                if (serve_dir / f["name"]).stat().st_size != f["bytes"]:
                    return None
            except OSError:
                return None
        return record

    def _serving_package(
        self, record: dict, serve_dir: Path, remote_error: str, reused: bool
    ) -> "BioimageioPackage":
        record = {
            **record,
            "reason": remote_error,
            "reused_serving_copy": reused,
            "at": time.time(),
        }
        self._remote_down_until = time.time() + self._FALLBACK_REMOTE_DOWN_SEC
        package = BioimageioPackage(
            package_path=serve_dir,
            latest_remote_modified=float(
                record.get("cached_package_last_modified") or 0.0
            ),
            replica_id=self.replica_id,
        )
        package.cache_fallback = record
        return package

    async def _fallback_package(
        self, model_id: str, remote_error: str
    ) -> "BioimageioPackage":
        """Serve a verified copy of ``model_id`` from a local cache.

        The serving copy lives in ``.fallback/<model_id>/<artifact
        last_modified>/``. It is built ONCE (into a tmp dir, then a single
        rename) and NEVER deleted or replaced while it may be in use: a
        concurrent request either reuses it or, if it lost the race to build
        it, drops its own tmp copy and uses the winner's. (2.11.30-dev5 renamed
        a fresh copy over the dir on every request: concurrent requests failed
        with ``[Errno 39] Directory not empty``, and a rebuild could delete
        files another request was loading.)
        """
        artifact = await self._fetch_zoo_artifact(model_id)
        manifest = artifact.get("manifest") or {}
        declared = self.declared_sha256(manifest)
        versions = artifact.get("versions") or []
        version_info = {
            "rdf_version": manifest.get("version"),
            "artifact_version": versions[-1].get("version") if versions else None,
            "artifact_last_modified": artifact.get("last_modified"),
        }
        key = str(version_info["artifact_last_modified"] or "unknown")
        serve_dir = self.cache_dir / ".fallback" / model_id / key

        locks = self.__dict__.setdefault("_fallback_locks", {})
        lock = locks.setdefault(model_id, asyncio.Lock())
        async with lock:
            existing = await asyncio.to_thread(self._load_serving_record, serve_dir)
            if existing is not None:
                return self._serving_package(
                    existing, serve_dir, remote_error, reused=True
                )
            record = await self._build_serving_copy(
                model_id, declared, version_info, serve_dir, remote_error
            )
            return self._serving_package(record, serve_dir, remote_error, reused=False)

    async def _build_serving_copy(
        self,
        model_id: str,
        declared: Dict[str, str],
        version_info: dict,
        serve_dir: Path,
        remote_error: str,
    ) -> dict:
        attempts = []
        chosen = None
        for root in self._fallback_candidate_roots():
            pkg = root / model_id
            if not await asyncio.to_thread(pkg.is_dir):
                continue
            check = await asyncio.to_thread(self._verify_dir, pkg, declared)
            attempts.append(
                {"dir": str(pkg), "ok": check["ok"], "reason": check["reason"]}
            )
            if check["ok"]:
                chosen = (pkg, check)
                break
        if chosen is None:
            raise RuntimeError(
                f"Remote fetch for model '{model_id}' failed ({remote_error}) and "
                f"no local copy verified against the Zoo manifest: "
                f"{attempts or 'no cached copy on this node'}"
            )
        src, check = chosen
        tmp_dir = serve_dir.parent / f".tmp_{serve_dir.name}_{time.time_ns()}"

        def agreement() -> Dict[str, int]:
            # Independent downloads of the same file by other apps on this node.
            # Corroboration, not proof: none of them is the Zoo's declared hash.
            out: Dict[str, int] = {}
            for root in self._fallback_candidate_roots():
                other = root / model_id
                if other.resolve() == src.resolve():
                    continue
                for u in check["undeclared"]:
                    q = other / u["name"]
                    if q.is_file() and self._sha256_of(q) == u["sha256"]:
                        out[u["name"]] = out.get(u["name"], 0) + 1
            return out

        def build() -> dict:
            tmp_dir.mkdir(parents=True, exist_ok=True)
            served = []
            for f in check["undeclared"]:
                # Copied because the RDF loader refuses a package whose covers /
                # documentation do not exist; reported as UNVERIFIED.
                dst = tmp_dir / f["name"]
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src / f["name"], dst)
            for f in check["files"]:
                dst = tmp_dir / f["name"]
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src / f["name"], dst)
                sha = self._sha256_of(dst)  # hash of the copy actually served
                if sha != declared[f["name"]]:
                    raise RuntimeError(
                        f"copy of {f['name']} hashed {sha}, Zoo declares {declared[f['name']]}"
                    )
                served.append(
                    {"name": f["name"], "sha256": sha, "bytes": dst.stat().st_size}
                )
            latest = 0.0
            meta = src / ".file_metadata.json"
            if meta.is_file():
                shutil.copy2(meta, tmp_dir / ".file_metadata.json")
                try:
                    latest = max(json.loads(meta.read_text()).values(), default=0.0)
                except (OSError, ValueError, TypeError):
                    latest = 0.0
            agree = agreement()
            record = {
                "cache_fallback": True,
                "model_id": model_id,
                "source_dir": str(src),
                "served_dir": str(serve_dir),
                **version_info,
                "cached_package_last_modified": latest or None,
                "verified_against": "sha256 declared in the Zoo manifest "
                f"(bioimage-io/{model_id}, metadata endpoint)",
                "files": served,
                "all_files_verified": not check["undeclared"],
                "unverified_files": [
                    {
                        **u,
                        "reason": "the Zoo manifest declares no sha256 for this file",
                        "same_sha256_in_other_node_caches": agree.get(u["name"], 0),
                    }
                    for u in check["undeclared"]
                ],
                "missing_declared": sorted(
                    n for n in declared if not (src / n).is_file()
                ),
                "built_at": time.time(),
            }
            (tmp_dir / ".fallback_record.json").write_text(json.dumps(record))
            if serve_dir.exists() and self._load_serving_record(serve_dir) is None:
                # An incomplete or damaged copy (no record, or a file of the
                # wrong size) can never be served. Move it aside rather than
                # delete it: a reader holding its files open keeps them.
                try:
                    os.rename(
                        serve_dir,
                        serve_dir.parent / f".broken_{serve_dir.name}_{time.time_ns()}",
                    )
                except OSError:
                    pass
            try:
                os.rename(tmp_dir, serve_dir)  # atomic; fails if serve_dir exists
            except OSError:
                # Another replica finished the same copy first: use theirs.
                theirs = self._load_serving_record(serve_dir)
                if theirs is None:
                    raise
                return theirs
            return record

        try:
            record = await asyncio.to_thread(build)
        finally:
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir, ignore_errors=True)

        logger.warning(
            f"🛟 CACHE FALLBACK for '{model_id}': built a serving copy of "
            f"{len(record['files'])} files verified against the Zoo manifest from "
            f"{record['source_dir']} (rdf {version_info['rdf_version']}, artifact "
            f"{version_info['artifact_version']}, last_modified "
            f"{version_info['artifact_last_modified']}); UNVERIFIED (no Zoo sha256) "
            f"{[u['name'] for u in record['unverified_files']]}; reason: {remote_error}"
        )
        for f in record["files"]:
            logger.warning(
                f"🛟   {model_id} {f['name']} sha256={f['sha256']} bytes={f['bytes']} verified"
            )
        for u in record["unverified_files"]:
            logger.warning(
                f"🛟   {model_id} {u['name']} sha256={u['sha256']} bytes={u['bytes']} "
                f"UNVERIFIED (agrees with {u['same_sha256_in_other_node_caches']} other node caches)"
            )
        return record

    def remote_recently_down(self) -> bool:
        return time.time() < getattr(self, "_remote_down_until", 0.0)

    async def fallback_rdf_text(self, model_id: str) -> Optional[str]:
        """The RDF text of a local copy whose sha256 matches the Zoo manifest,
        or None. Used by get_model_rdf when the remote RDF fetch fails."""
        if not self.fallback_enabled():
            return None
        artifact = await self._fetch_zoo_artifact(model_id)
        declared = self.declared_sha256(artifact.get("manifest") or {})
        dirs = sorted((self.cache_dir / ".fallback" / model_id).glob("[!.]*"))
        dirs += [root / model_id for root in self._fallback_candidate_roots()]
        for d in dirs:
            for name in ("bioimageio.yaml", "rdf.yaml"):
                p = d / name
                if name in declared and await asyncio.to_thread(p.is_file):
                    if await asyncio.to_thread(self._sha256_of, p) == declared[name]:
                        logger.warning(
                            f"🛟 CACHE FALLBACK: RDF for '{model_id}' read from {p} "
                            f"(sha256 matches the Zoo manifest)"
                        )
                        return await asyncio.to_thread(p.read_text)
        return None

    async def get_model_package(
        self,
        model_id: str,
        stage: bool,
        allow_unpublished: bool,
        cache: str = "check",
    ) -> "BioimageioPackage":
        """Get a cached model package, honoring the ``cache`` policy.

        ``cache`` is one of ``"skip"`` (force a complete re-download),
        ``"check"`` (verify the cached files against upstream and update the
        stale ones — the default), or ``"reuse"`` (trust an existing local
        package as-is, with no freshness round-trip; download only if absent).
        """

        # Check if model is published
        if not allow_unpublished:
            await self._check_model_published_status(model_id, stage=stage)

        package_path = self.cache_dir / model_id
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
            fallback = self.fallback_enabled() and not stage
            if fallback and self.remote_recently_down():
                return await self._fallback_package(
                    model_id,
                    remote_error="the Zoo file store failed within the last "
                    f"{self._FALLBACK_REMOTE_DOWN_SEC:.0f} s; remote not retried",
                )
            try:
                await self._create_package(model_id, stage=stage)
            except UnknownModelError:
                raise
            except RuntimeError as e:
                if not fallback:
                    raise
                return await self._fallback_package(model_id, remote_error=str(e))

        # Get latest tracked remote last-modified time from .file_metadata.json
        latest_remote_modified = await self._get_latest_remote_modified_time(
            package_path
        )

        return BioimageioPackage(
            package_path=package_path,
            latest_remote_modified=latest_remote_modified,
            replica_id=self.replica_id,
        )
