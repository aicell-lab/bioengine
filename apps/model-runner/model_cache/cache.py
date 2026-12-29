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
import contextlib
import ipaddress
import json
import logging
import os
import random
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from time import monotonic
from pathlib import Path
from typing import Dict, List, Optional, Union

import httpx
import yaml

from .package import BioimageioPackage

logger = logging.getLogger("ray.serve")

#: Files are asked for as they are. httpx offers gzip by itself, and the server then
#: compresses every file on its only core, although weights and images hardly shrink.
AS_IT_IS = {"Accept-Encoding": "identity"}

# httpx writes the whole address of each request, and those of the store are signed.
logging.getLogger("httpx").setLevel(logging.WARNING)

#: How old the mark of somebody who uses a model may be. After that he has crashed.
IN_USE_S = 600.0

#: How long a new copy of a model waits for those who use the old one.
WAIT_FOR_USERS_S = 120.0

#: How often a request that waits for another one's download looks again.
DOWNLOAD_POLL_S = 2.0


async def public_addresses(url: httpx.URL) -> List[str]:
    """The numbers behind the name in ``url``. Only https, and only a public
    address: the description of a model is its author's text, and this process
    stands inside the server's network."""
    if url.scheme != "https":
        raise ValueError("only https addresses are fetched")
    found = await asyncio.get_running_loop().getaddrinfo(url.host, url.port or 443)
    numbers = [address[0] for *_, address in found]
    for number in numbers:
        ip = ipaddress.ip_address(number.partition("%")[0])
        if ip.version == 6:
            if ip in ipaddress.ip_network("64:ff9b::/96"):  # a NAT64 gateway
                ip = ipaddress.ip_address(int(ip) & 0xFFFFFFFF)
            else:
                ip = ip.ipv4_mapped or ip
        if not ip.is_global:
            raise ValueError("this is not a public address")
    return list(dict.fromkeys(numbers))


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


class _ClaimLost(Exception):
    """Another request took over this download while it seemed dead."""


class ModelCache:
    def __init__(
        self,
        cache_size_in_gb: float,
        replica_id: str,
        folder: str = "models",
    ):
        self.cache_dir = Path.home() / folder
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache_size_bytes = int(
            cache_size_in_gb * 1024 * 1024 * 1024
        )  # Convert GB to bytes
        self.replica_id = replica_id
        # A draft is another model than the published one of the same name: nobody
        # has reviewed it, and it must never answer a call for the published one.
        # So it has a cache of its own, with half the room.
        self.drafts: Optional["ModelCache"] = None
        if folder == "models":
            self.drafts = ModelCache(cache_size_in_gb / 2, replica_id, "models-staged")

        # When each published model was last compared with the zoo, see ``fresh_copy``.
        self._looked_at: Dict[str, float] = {}

        self.per_file_download_timeout = 180.0
        download_timeout = httpx.Timeout(self.per_file_download_timeout)
        self._store_rests_until = 0.0
        self._pieces = asyncio.Semaphore(self._PIECES_AT_ONCE)
        self.client = httpx.AsyncClient(
            timeout=download_timeout, follow_redirects=True, headers=AS_IT_IS
        )

        # A download that has not GROWN for this long is taken for dead. Longer
        # than one silent read may last. An attempt that is silent while it
        # connects, is redirected AND reads can last longer; if it is then taken
        # over, it notices and waits for the request that replaced it.
        self.timeout_threshold = self.per_file_download_timeout + 60.0  # 60s buffer
        # The longest a request waits for a download that is still growing.
        self.max_download_wait = 1800.0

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

        await asyncio.to_thread(self._remove_old_copies)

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
                last_growth = await asyncio.to_thread(self._last_growth, temp_dir)
                if time.time() - last_growth > self.timeout_threshold:
                    await asyncio.to_thread(shutil.rmtree, temp_dir)
                    logger.info(f"🧹 Cleaned up stale temporary directory: {temp_dir}")
            except (OSError, IOError) as e:
                logger.warning(
                    f"⚠️ Failed to clean up stale temporary directory {temp_dir}: {e}"
                )

    @staticmethod
    def _marks(folder: Path) -> List[tuple]:
        """The marks of those who use a model (``BioimageioPackage``), with their age."""
        marks = []
        for mark in folder.glob(".in_use_*"):
            try:  # .in_use_<replica>_<microseconds>
                marks.append(
                    (mark, time.time() - int(mark.name.rsplit("_", 1)[-1]) / 1e6)
                )
            except ValueError:
                logger.warning(f"⚠️ Ignoring a mark of use without a time: {mark.name}")
        return marks

    async def _wait_for_users(self, folder: Path, renew_claim) -> List[Path]:
        """Wait until nobody uses ``folder``, but not for ever: a run reads its files
        by their path, and may only read those of the folder it has started with.
        The answer is the marks of those who are still there."""
        give_up_at = monotonic() + WAIT_FOR_USERS_S
        while True:
            marks = await asyncio.to_thread(self._marks, folder)
            users = [mark for mark, age in marks if age < IN_USE_S]
            if not users:
                return []
            if monotonic() > give_up_at:
                logger.warning(
                    f"⚠️ '{folder.name}' is still used after {WAIT_FOR_USERS_S:.0f} s; "
                    "its new copy takes its place all the same."
                )
                return users
            await renew_claim()
            await asyncio.sleep(min(1.0, DOWNLOAD_POLL_S))

    def _remove_old_copies(self) -> None:
        """Copies that were moved away. On a network disk a folder cannot be removed
        while somebody has a file of it open; then a later call does it."""
        for kind in (".backup_*", ".removing_*"):
            for folder in self.cache_dir.glob(kind):
                try:
                    shutil.rmtree(folder)
                except FileNotFoundError:
                    pass  # somebody else was faster
                except OSError as e:
                    logger.warning(f"⚠️ {folder.name} is removed later: {e}")

    @staticmethod
    def _last_growth(*paths: Path) -> float:
        """When anything in these files and folders was last written; 0 if none
        of them exists.

        A folder's own times change only when a file is added to it, so a single
        big file that is still arriving is seen only in that file's own time.
        """
        newest = 0.0
        for path in paths:
            try:
                inside = list(path.rglob("*"))
            except FileNotFoundError:
                inside = []  # another request removed the folder while we listed it
            for item in (path, *inside):
                try:
                    newest = max(newest, item.stat().st_mtime)
                except FileNotFoundError:
                    continue  # moved or removed while we looked
        return newest

    async def _stream_to_file(
        self, url: str, params: Dict[str, str], to_file: Path
    ) -> httpx.Response:
        """GET ``url`` into ``to_file``, written as it arrives.

        Not collected in memory first: a request waiting for this download can
        then see it grow, and a model does not need its own size in RAM.
        """
        import aiofiles

        # Before the request, so that every new attempt counts as growth.
        async with aiofiles.open(to_file, "wb") as f:
            async with self.client.stream("GET", url, params=params) as response:
                response.raise_for_status()
                # As received: with a chunk size, httpx holds data back until
                # the chunk is full, and a slow download would look stuck.
                async for chunk in response.aiter_bytes():
                    await f.write(chunk)
        return response

    #: Files from this size on come from the store behind the zoo, in pieces of
    #: ``_PIECE`` bytes, ``_PIECES_AT_ONCE`` at a time. Measured at KTH with 116 MB:
    #: 28 s through the zoo's server, 25 s from the store at once, 4 s in pieces.
    _FROM_THE_STORE = 1_000_000
    _PIECE = 8 * 1024 * 1024
    _PIECES_AT_ONCE = 8
    #: After a failure the store is left alone for so long.
    _STORE_RESTS_S = 600.0

    #: The store has failed when none of a file's bytes has come for so long.
    _STORE_SILENT_S = 30.0
    #: How often a file that waits for its turn shows that it is not given up.
    _SIGN_OF_LIFE_S = 30.0

    async def _fetch_piece(
        self,
        link: httpx.URL,
        file: int,
        start: int,
        end: int,
        size: int,
        versions: set,
        came: List[float],
        writers: ThreadPoolExecutor,
    ) -> None:
        """Write the bytes from ``start`` to ``end`` into ``file`` as they arrive."""
        ask = self.client.stream(
            "GET",
            link,
            headers={"Range": f"bytes={start}-{end - 1}"},
            follow_redirects=False,
            timeout=httpx.Timeout(60.0, connect=10.0),
        )
        async with ask as answer:
            if not answer.headers.get("content-range", "").endswith(f"/{size}"):
                raise ValueError(f"answer {answer.status_code} for a piece")
            versions.add(answer.headers.get("etag"))
            async for data in answer.aiter_bytes():
                came[0] = time.monotonic()
                while data:  # a disk that is nearly full may take only a part
                    written = await asyncio.get_running_loop().run_in_executor(
                        writers, os.pwrite, file, data, start
                    )
                    start, data = start + written, data[written:]
        if start != end:
            raise ValueError("a piece is not whole")

    async def _fetch_from_store(
        self, url: str, params: Dict[str, str], to_file: Path, size: int
    ) -> bool:
        """Fetch a file past the zoo's server. False if it has to come through it."""
        if monotonic() < self._store_rests_until:
            return False
        host = "the store"
        try:
            ask = self.client.stream(
                "GET",
                url,
                params={**params, "use_proxy": "false"},
                follow_redirects=False,
            )
            async with ask as answer:
                if not answer.is_redirect:
                    return False
                link = answer.url.join(answer.headers["location"])
            host = link.host
            await public_addresses(link)
            versions, at_work, came = set(), [], [time.monotonic()]

            async def piece(file, start: int) -> None:
                end = min(start + self._PIECE, size)
                for attempt in (1, 2, 3):
                    async with self._pieces:
                        if monotonic() < self._store_rests_until:
                            raise ValueError("it failed for another file")
                        at_work.append(start)
                        try:
                            await self._fetch_piece(
                                link, file, start, end, size, versions, came, writers
                            )
                            return
                        except httpx.TransportError:
                            if attempt == 3:
                                raise
                        finally:
                            at_work.remove(start)
                    await asyncio.sleep(attempt)

            async def watch() -> None:
                # Ends when the store is silent. Other requests take a file that does
                # not grow for dead: this one shows a sign of life while all places
                # are taken by other files.
                shown = time.monotonic()
                while True:
                    await asyncio.sleep(1)
                    now = time.monotonic()
                    if not at_work:
                        came[0] = now
                        if now - shown > self._SIGN_OF_LIFE_S:
                            shown = now
                            await asyncio.to_thread(os.utime, to_file)
                    elif now - came[0] > self._STORE_SILENT_S:
                        raise ValueError("it is silent")

            file = await asyncio.to_thread(
                os.open, to_file, os.O_WRONLY | os.O_CREAT | os.O_TRUNC
            )
            writers = ThreadPoolExecutor(self._PIECES_AT_ONCE)
            watching = asyncio.ensure_future(watch())
            pieces = [
                asyncio.ensure_future(piece(file, start))
                for start in range(0, size, self._PIECE)
            ]
            whole = asyncio.gather(*pieces)
            try:
                await asyncio.wait(
                    {watching, whole}, return_when=asyncio.FIRST_COMPLETED
                )
                if not whole.done():
                    await watching  # raises
                await whole
            finally:
                for task in (watching, *pieces):
                    task.cancel()
                await asyncio.gather(watching, whole, *pieces, return_exceptions=True)
                # A piece that was cancelled is over at once, but not its writing.
                await asyncio.to_thread(writers.shutdown)
                await asyncio.to_thread(os.close, file)
            if len(versions) != 1:
                raise ValueError("the file changed on the way")
            return True
        except Exception as e:
            self._store_rests_until = monotonic() + self._STORE_RESTS_S
            # Not the error of httpx itself: it may name the signed address.
            why = str(e) if isinstance(e, ValueError) else type(e).__name__
            logger.warning(f"⚠️ {host} gave no file ({why}); the zoo's server does.")
            return False

    async def _get_url_with_retry(
        self, url: str, params: Dict[str, str], to_file: Optional[Path] = None
    ) -> httpx.Response:
        """
        Helper method to fetch a URL with retries.

        Implements a simple retry mechanism for HTTP GET requests to handle
        transient network issues. Retries the request up to 3 times with
        exponential backoff.

        Args:
            url: The URL to fetch
            to_file: Write the body to this file instead of keeping it in the
                response. Every attempt starts the file again.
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
                if to_file is not None:
                    return await self._stream_to_file(url, params, to_file)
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
                        return e.response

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
                        return e.response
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

    def _temp_download_dir(self, model_id: str, start_time: float) -> Path:
        """Where the download claimed at ``start_time`` collects its files."""
        return self.cache_dir / f".temp_{model_id}_{int(start_time * 1000000)}"

    def _drop_claim(
        self, marker: Path, claim: dict, last_growth: Optional[float] = None
    ) -> bool:
        """Remove ``marker`` if it still holds ``claim``; say whether it did.

        ``last_growth`` is given by a request that judged the claim dead on it.
        The claim stays if its owner has renewed it since.

        Reading and removing are two steps. Two requests that both found the
        same dead claim could remove it, and then remove the new claim that one
        of them had just made. So both steps happen under one lock, which the
        system releases if its holder dies.
        """
        import fcntl

        with open(self.cache_dir / ".claims.lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if self._read_download_marker(marker) != claim:
                return False
            if last_growth is not None and self._last_growth(marker) > last_growth:
                return False
            marker.unlink(missing_ok=True)
            return True

    def _renew_claim(self, marker: Path, claim: dict) -> None:
        """Show that the download is alive, or raise ``_ClaimLost`` if another
        request has taken it over. Nobody can take it over for the next
        ``timeout_threshold`` seconds."""
        import fcntl

        with open(self.cache_dir / ".claims.lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if self._read_download_marker(marker) != claim:
                raise _ClaimLost(marker.name)
            os.utime(marker)

    @staticmethod
    def _read_download_marker(marker: Path) -> Optional[dict]:
        """The claim in a download marker; ``None`` if there is no marker, ``{}``
        if it cannot be read."""
        try:
            data = json.loads(marker.read_text())
            return data if isinstance(data, dict) else {}
        except FileNotFoundError:
            return None
        except (json.JSONDecodeError, OSError):
            return {}

    async def _wait_for_download_completion(
        self, package_dir: Path, give_up_at: float
    ) -> bool:
        """Wait while another request downloads this model.

        Returns True when the model is there, and False when nobody is
        downloading it any more: the claim is gone, or its download has not
        grown for ``timeout_threshold`` seconds. In the second case the dead
        claim and its folder are removed. A download that still grows is never
        removed, however long it takes; after ``give_up_at`` this raises instead.
        """
        marker = package_dir.parent / f".downloading_{package_dir.name}.lock"
        logger.info(f"⏳ Waiting for download completion: {package_dir.name}")
        unreadable_since = None

        while True:
            claim = await asyncio.to_thread(self._read_download_marker, marker)
            if claim is None:
                if await asyncio.to_thread(package_dir.exists):
                    logger.info(
                        f"✅ Download of model '{package_dir.name}' completed by "
                        "another request."
                    )
                    return True
                logger.warning(
                    f"⚠️ Download of model '{package_dir.name}' appears to have "
                    "failed in another request."
                )
                return False

            now = time.time()
            started = claim.get("start_time")
            folder = None
            if isinstance(started, (int, float)):
                unreadable_since = None
                folder = self._temp_download_dir(package_dir.name, started)
                # The marker's own time counts too: its owner renews it when a
                # step begins that does not show in the folder, above all right
                # before the finished folder is moved into place.
                last_growth = max(
                    started,
                    await asyncio.to_thread(self._last_growth, marker, folder),
                )
            else:
                # Being written this moment, or broken for good: time decides.
                unreadable_since = last_growth = unreadable_since or now

            if now - last_growth > self.timeout_threshold:
                if not await asyncio.to_thread(
                    self._drop_claim, marker, claim, last_growth
                ):
                    # The claim we judged is gone or renewed: the download just
                    # finished, or another request was faster. Look again.
                    await asyncio.sleep(DOWNLOAD_POLL_S)
                    continue
                logger.warning(
                    f"🕒 Download of '{package_dir.name}' by "
                    f"'{claim.get('replica_id', 'unknown')}' has not grown for "
                    f"{now - last_growth:.0f}s; taking over."
                )
                if folder is not None:
                    await asyncio.to_thread(shutil.rmtree, folder, True)
                return False

            if now > give_up_at:
                raise RuntimeError(
                    f"Model '{package_dir.name}' is still being downloaded by "
                    f"another request, which has run for {now - (started or now):.0f}s "
                    "and has not finished. Please submit the request "
                    "again later."
                )
            await asyncio.sleep(DOWNLOAD_POLL_S)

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

                # A model is locked while somebody uses it. What a crash has left is
                # ignored after ten minutes, and removed after a day.
                is_locked = False
                for mark, age_s in await asyncio.to_thread(self._marks, item):
                    if age_s < IN_USE_S:
                        is_locked = True
                    elif age_s > 86400:
                        await asyncio.to_thread(mark.unlink, True)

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

            # Not the old copy of this model: the new one takes its place.
            models_info = [
                model
                for model in await self._get_cached_models_info()
                if model["model_id"] != model_id
            ]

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
        file_url = f"https://hypha.aicell.io/bioimage-io/artifacts/{model_id}/files/{file_meta['name']}"
        file_path = model_dir / file_meta["name"]

        # Create parent directories if needed
        await asyncio.to_thread(file_path.parent.mkdir, parents=True, exist_ok=True)

        params = {"stage": str(stage).lower()}
        size = int(file_meta.get("size") or 0)
        if size >= self._FROM_THE_STORE:
            if await self._fetch_from_store(file_url, params, file_path, size):
                return file_meta["name"], file_meta["last_modified"]

        response = await self._get_url_with_retry(
            url=file_url, params=params, to_file=file_path
        )

        if response.status_code == 404 and stage:
            # If staged version doesn't exist, try with stage=false
            response = await self._get_url_with_retry(
                url=file_url, params={"stage": "false"}, to_file=file_path
            )

        try:
            response.raise_for_status()
        except Exception as e:
            raise RuntimeError(
                f"Failed to download file '{file_meta['name']}' for model '{model_id}'"
            ) from e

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
            elif name not in old_meta or meta["last_modified"] != old_meta[name]:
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

    async def _create_package(
        self, model_id: str, stage: bool, anew: bool = False
    ) -> None:
        """
        Create or update a model package in the cache directory.

        Downloads all files of a model artifact from the bioimage.io workspace.
        If files already exist, they are updated where the date of a file differs.
        Uses atomic operations to prevent conflicts between replicas.
        ``anew``: every file is downloaded, whatever is there. The old copy stays
        until the new one is complete, for those who use it.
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
        if not anew and await asyncio.to_thread(package_dir.exists):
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
                        # Also when it is older: a change has been taken back.
                        or remote_file["last_modified"] != local_meta[name]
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

        # Claim the download by creating the marker atomically. If another request
        # holds the claim, wait for it; if that download turns out to be dead,
        # try to claim again. Of several waiting requests one gets the claim and
        # the others go back to waiting, now for that one.
        give_up_at = time.time() + self.max_download_wait
        while True:
            claim = {
                "replica_id": self.replica_id,
                "start_time": time.time(),
                "model_id": model_id,
                "stage": stage,
            }
            try:
                async with aiofiles.open(downloading_marker, "x") as f:
                    await f.write(json.dumps(claim, indent=2))
            except FileExistsError:
                logger.info(
                    f"⏳ Another request is downloading '{model_id}', waiting..."
                )
            else:
                logger.info(f"🔒 Claimed download for model '{model_id}'.")
                try:
                    await self._download_package(
                        model_id, stage, file_list, model_size_bytes, claim, anew
                    )
                    return
                except _ClaimLost:
                    # Stop, and wait for the request that has it now.
                    logger.warning(
                        f"⚠️ Another request took over the download of "
                        f"'{model_id}'; waiting for that one."
                    )
            if await self._wait_for_download_completion(package_dir, give_up_at):
                # Update access time
                access_file = package_dir / ".last_access"
                try:
                    await asyncio.to_thread(access_file.write_text, str(time.time()))
                except (OSError, IOError) as e:
                    logger.warning(f"⚠️ Failed to update access time after waiting: {e}")
                return

    async def _download_while_claimed(self, marker: Path, claim: dict, **kwargs):
        """``_download_model_files``, stopped as soon as the claim is lost."""
        download = asyncio.ensure_future(self._download_model_files(**kwargs))
        try:
            while not (await asyncio.wait({download}, timeout=DOWNLOAD_POLL_S))[0]:
                if await asyncio.to_thread(self._read_download_marker, marker) != claim:
                    raise _ClaimLost(marker.name)
            return download.result()
        finally:
            if not download.done():
                download.cancel()
                await asyncio.gather(download, return_exceptions=True)

    async def _download_package(
        self,
        model_id: str,
        stage: bool,
        file_list: List[dict],
        model_size_bytes: int,
        claim: dict,
        anew: bool = False,
    ) -> None:
        """Download the model under ``claim`` and move it into place.

        Raises ``_ClaimLost`` if another request took over meanwhile; nothing is
        then moved into place, and the new claim is left alone.
        """
        package_dir = self.cache_dir / model_id
        downloading_marker = self.cache_dir / f".downloading_{model_id}.lock"
        temp_download_dir = self._temp_download_dir(model_id, claim["start_time"])

        async def renew_claim() -> None:
            await asyncio.to_thread(self._renew_claim, downloading_marker, claim)

        try:
            # Ensure cache space AFTER claiming download (so download marker counts towards limit)
            await self._ensure_cache_space(model_id, model_size_bytes)

            # Create temporary download directory
            await renew_claim()
            await asyncio.to_thread(temp_download_dir.mkdir)
            logger.info(
                f"📁 Starting download of model '{model_id}' to temporary directory."
            )

            # If updating an existing package, copy existing files to temp directory first
            if not anew and await asyncio.to_thread(package_dir.exists):
                logger.info(
                    f"📋 Copying existing files to temporary directory for update..."
                )
                try:
                    # Copy all existing files except access tracking files
                    for item in await asyncio.to_thread(
                        lambda: list(package_dir.iterdir())
                    ):
                        if item.name == ".last_access" or item.name.startswith(
                            ".in_use_"
                        ):
                            continue
                        if await asyncio.to_thread(item.is_file):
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
            await renew_claim()
            download_result = await self._download_while_claimed(
                downloading_marker,
                claim,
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

            # Before the move: from here until the claim is released there is no
            # download folder that a waiting request could see grow.
            await renew_claim()
            # Who uses it for longer than we wait keeps his mark.
            for mark in await self._wait_for_users(package_dir, renew_claim):
                await asyncio.to_thread((temp_download_dir / mark.name).touch)

            # Move the old one away, the new one to its place, then remove the old.
            backup_dir = (
                self.cache_dir / f".backup_{model_id}_{int(time.time() * 1000000)}"
            )
            with contextlib.suppress(FileNotFoundError):  # a new model, or evicted
                await asyncio.to_thread(package_dir.rename, backup_dir)
            await asyncio.to_thread(temp_download_dir.rename, package_dir)
            await asyncio.to_thread(self._remove_old_copies)
            logger.info(f"🔄 Atomically moved model '{model_id}' to final location.")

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
            lost = isinstance(e, _ClaimLost) or claim != await asyncio.to_thread(
                self._read_download_marker, downloading_marker
            )
            if not lost:
                logger.error(f"❌ Failed to download model '{model_id}': {e}")
            # Clean up temporary directory
            if await asyncio.to_thread(temp_download_dir.exists):
                try:
                    await asyncio.to_thread(shutil.rmtree, temp_download_dir)
                except Exception as cleanup_error:
                    logger.warning(
                        f"⚠️ Failed to cleanup temp directory: {cleanup_error}"
                    )
            if lost:
                raise _ClaimLost(downloading_marker.name) from e
            raise RuntimeError(f"Failed to download model {model_id}: {e}")
        finally:
            # Remove downloading marker, but only our own: if this download was
            # taken for dead, the marker now belongs to the one that replaced it.
            try:
                if await asyncio.to_thread(self._drop_claim, downloading_marker, claim):
                    logger.info(f"🔓 Released download claim for model '{model_id}'.")
                else:
                    logger.warning(
                        f"⚠️ The download claim for '{model_id}' is no longer ours."
                    )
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

    #: How long a published model is taken as it is after a look at the zoo. Each
    #: look asks the one server that everybody shares, and users send many images
    #: to the same model.
    LOOK_AGAIN_AFTER_S = 60.0

    def fresh_copy(self, model_id: str) -> Optional[Path]:
        """The folder of a published model that was looked at a moment ago."""
        looked = self._looked_at.get(model_id)
        if looked is None or monotonic() - looked >= self.LOOK_AGAIN_AFTER_S:
            return None
        folder = self.cache_dir / model_id
        return folder if folder.is_dir() else None

    def forget(self, model_id: str) -> None:
        """Look at the zoo again for the next call, however recent the last look."""
        self._looked_at.pop(model_id, None)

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
        stale ones, at most once a minute for a published model — the default), or ``"reuse"`` (trust an existing local
        package as-is, with no freshness round-trip; download only if absent).

        ``stage`` asks for the author's draft, which is kept apart from the
        published model.
        """
        if stage and self.drafts is not None:
            return await self.drafts.get_model_package(
                model_id, stage, allow_unpublished, cache
            )

        # Before the look: what changes while we look counts as changed after it.
        now = monotonic()
        if cache != "skip" and not allow_unpublished:
            if folder := await asyncio.to_thread(self.fresh_copy, model_id):
                return BioimageioPackage(
                    package_path=folder,
                    latest_remote_modified=await self._get_latest_remote_modified_time(
                        folder
                    ),
                    replica_id=self.replica_id,
                )

        # Check if model is published
        if not allow_unpublished:
            self.forget(model_id)
            await self._check_model_published_status(model_id, stage=stage)

        package_path = self.cache_dir / model_id
        # "reuse" skips the remote file-list fetch when a local copy exists;
        # "skip"/"check" both go through _create_package (which fetches the
        # remote listing, and downloads everything or the stale files).
        if cache == "reuse" and await asyncio.to_thread(package_path.exists):
            logger.info(
                f"♻️ Reusing cached package for '{model_id}' without a "
                f"freshness check (cache='reuse')"
            )
        else:
            await self._create_package(model_id, stage=stage, anew=cache == "skip")
            if not allow_unpublished:  # else nobody asked whether it is published
                self._looked_at[model_id] = now

        # Get latest tracked remote last-modified time from .file_metadata.json
        latest_remote_modified = await self._get_latest_remote_modified_time(
            package_path
        )

        return BioimageioPackage(
            package_path=package_path,
            latest_remote_modified=latest_remote_modified,
            replica_id=self.replica_id,
        )
