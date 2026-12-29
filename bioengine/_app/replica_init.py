"""Replica-side (and build-task-side) artifact materialisation.

Materialises the user's app source into ``<app_dir>/source/`` before any user
code is imported, by downloading it **per file directly from Hypha** (the
durable artifact store) with an incremental sync keyed on each file's remote
``last_modified``. A snapshot at ``<app_dir>/.source_snapshot.json`` records
``{relpath: last_modified}`` so a redeploy re-downloads only changed/new files
and deletes files removed from the artifact — big unchanged files (e.g. model
weights) are never re-fetched. There is no Ray-GCS intermediary: the Ray head's
in-memory package store is neither an OOM sink (a package per app×version) nor a
single point of failure across a head restart.

Reads its configuration from env_vars set by the BioEngine worker:

* ``BIOENGINE_APP_DIR``                 — ``<apps_workdir>/<worker-ws>-<app-id>``
* ``BIOENGINE_ARTIFACT_ID``             — artifact id (cache identity)
* ``BIOENGINE_ARTIFACT_VERSION``        — committed version to materialise
* ``BIOENGINE_ARTIFACT_FILES_URL``      — Hypha ``/files`` listing endpoint
* ``BIOENGINE_ARTIFACT_DOWNLOAD_TOKEN`` — read token, in the worker's own tasks only
* ``BIOENGINE_ARTIFACT_TOKEN_STORED``   — "1": fetch that token from the proxy actor

With neither of the last two the artifact is read without a token (public).

If the source cannot be brought up to date, because Hypha is unreachable or the token
has ended, a replica starts from the complete copy of its version on the disk. Without
one the replica fails, the deployment fails, and ``auto_redeploy`` retries.

The proxy actor holds the token in memory. It loses it if Ray restarts the actor, and a
new version of the worker has an actor of its own. A private app that this worker has not
deployed again since then starts new replicas only where its source is on the disk.
"""

from __future__ import annotations

import errno
import fnmatch
import hashlib
import json
import logging
import math
import os
import shutil
import socket
import sys
import threading
import time
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

#: Excludes mirror v0.11.3's ``AppBuilder._PY_MODULES_EXCLUDES`` with one
#: addition (``.dotfiles`` per user request) — the artifact carries everything,
#: but only Python/config content should be materialised into ``source/``.
_SOURCE_EXCLUDES = [
    "manifest.yaml",
    "manifest.yml",
    "README*",
    "*.md",
    "*.ipynb",
    "*.png",
    "*.jpg",
    "*.jpeg",
    "*.gif",
    "*.svg",
    "*.pdf",
    "*.pyc",
    "*.pyo",
    "frontend/**",
    "__pycache__/**",
]


def _is_excluded(rel_path: str) -> bool:
    components = rel_path.split("/")
    if any(comp.startswith(".") for comp in components):
        return True
    basename = components[-1]
    for pat in _SOURCE_EXCLUDES:
        if pat.endswith("/**"):
            if pat[:-3] in components[:-1]:
                return True
        elif fnmatch.fnmatch(basename, pat):
            return True
    return False


def _artifact_url(
    files_url: str, subpath: str, version: str, token: Optional[str]
) -> str:
    """Build a Hypha ``/files`` URL for a listing subpath or a single file."""
    url = f"{files_url}/{subpath}"
    query = []
    if version:
        query.append(f"version={urllib.parse.quote(version)}")
    if token:
        query.append(f"token={urllib.parse.quote(token, safe='')}")
    if query:
        url = f"{url}?{'&'.join(query)}"
    return url


def _list_source_files(
    files_url: str, version: str, token: Optional[str], logger: logging.Logger
) -> Dict[str, str]:
    """Recursively list the artifact's non-excluded source files.

    The Hypha ``/files`` endpoint is not recursive — it returns, per item,
    ``name`` / ``type`` (``"directory"`` vs file) / ``size`` / ``last_modified``
    — so we walk directories ourselves by re-requesting each subpath. Returns
    ``{relpath: last_modified}`` for exactly the files that would land in
    ``source/`` (excluded files are never listed or fetched). Raises on any
    fetch/parse failure so the caller fails the deployment and ``auto_redeploy``
    retries rather than silently serving a partial sync.
    """

    def _list(subpath: str) -> Optional[List[dict]]:
        url = _artifact_url(files_url, subpath, version, token)
        with urllib.request.urlopen(url, timeout=30) as resp:
            return json.loads(resp.read().decode())

    files: Dict[str, str] = {}

    def _walk(subpath: str) -> None:
        for item in _list(subpath) or []:
            name = item.get("name")
            if not name:
                continue
            rel = f"{subpath}{name}"
            if item.get("type") == "directory":
                if _is_excluded(f"{rel}/_"):
                    continue
                _walk(f"{rel}/")
            elif not _is_excluded(rel):
                files[rel] = str(item.get("last_modified"))

    _walk("")
    return files


def _download_file(
    files_url: str,
    relpath: str,
    version: str,
    token: Optional[str],
    dest: Path,
    logger: logging.Logger,
) -> None:
    """Stream one artifact file to ``dest`` (temp file + atomic rename)."""
    url = _artifact_url(files_url, relpath, version, token)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f".{dest.name}.tmp.{os.getpid()}"
    try:
        with urllib.request.urlopen(url, timeout=120) as r:
            with open(tmp, "wb") as out:
                shutil.copyfileobj(r, out, length=1024 * 1024)
        os.replace(tmp, dest)
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def _prune_empty_dirs(start: Path, stop_at: Path) -> None:
    """Remove now-empty directories from ``start`` up to (not incl.) ``stop_at``."""
    d = start
    while d != stop_at and stop_at in d.parents:
        try:
            d.rmdir()
        except OSError:
            break
        d = d.parent


def source_files(source: Path) -> Dict[str, str]:
    """The files of a source tree with the sha256 of each, without caches of Python."""
    return {
        path.relative_to(source).as_posix(): _sha256(path)
        for path in source.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts
    }


def _sha256(path: Path) -> str:
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def source_digest(files: Dict[str, str]) -> str:
    """One checksum over the names and the contents of all files."""
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


#: The status of an application looks for these words: an error loses its class on its way.
FILES_ARE_OTHERS = (
    "the published files of this version are not those that the application was deployed "
    "with"
)


class SourceChangedError(RuntimeError):
    """The published files are not those that the application was deployed with."""


#: Set when this process was refused the files. The import hook that starts the setup has
#: to go on after an error, so ``bioengine._app.mixin`` asks here before a part starts.
REFUSED: Optional[SourceChangedError] = None

#: Whether this process runs from the copy on the disk because the published files have
#: changed since the deployment. The replica reports it, and the status shows it.
RUNS_FROM_ITS_COPY = False


def _sync_source_from_hypha(
    files_url: str,
    version: str,
    token: Optional[str],
    source: Path,
    snapshot_path: Path,
    logger: logging.Logger,
) -> None:
    """Incrementally sync ``source/`` to the artifact's committed ``version``.

    Downloads files whose remote ``last_modified`` differs from the local
    snapshot (or that are missing on disk), deletes files that vanished from the
    artifact, and rewrites the snapshot only after every download succeeds so a
    partial failure re-syncs cleanly on the next attempt.

    ``BIOENGINE_SOURCE_DIGEST`` is the :func:`source_digest` of the deployment. If it is
    set, ``source/`` is changed only if it then holds exactly these files. Raises
    :class:`SourceChangedError` otherwise.
    """
    expected = os.environ.get("BIOENGINE_SOURCE_DIGEST")
    remote = _list_source_files(files_url, version, token, logger)

    # From here to the end of the sync, a replica that takes over from this one must not
    # trust the marker of an earlier sync. Not before: without Hypha nothing has changed,
    # and a waiting replica can start from what is on the disk.
    marker = snapshot_path.with_name(_VERSION_MARKER)
    marked = marker.read_text() if marker.is_file() else None
    marker.unlink(missing_ok=True)

    snapshot: Dict[str, str] = {}
    if snapshot_path.exists():
        try:
            snapshot = json.loads(snapshot_path.read_text())
        except (OSError, ValueError):
            snapshot = {}

    source.mkdir(parents=True, exist_ok=True)
    incoming = source.with_name(".incoming")
    shutil.rmtree(incoming, ignore_errors=True)

    def download(relpaths: List[str]) -> None:
        for relpath in relpaths:
            (incoming / relpath).parent.mkdir(parents=True, exist_ok=True)
            _download_file(
                files_url, relpath, version, token, incoming / relpath, logger
            )

    def after_the_sync() -> Dict[str, str]:
        return {
            relpath: _sha256(
                incoming / relpath
                if (incoming / relpath).is_file()
                else source / relpath
            )
            for relpath in remote
        }

    untouched = True  # source/ holds what the marker said.
    try:
        changed = [
            relpath
            for relpath, last_modified in remote.items()
            if snapshot.get(relpath) != last_modified
            or not (source / relpath).is_file()
        ]
        download(changed)
        if expected and source_digest(after_the_sync()) != expected:
            # A file on the disk may be damaged. What Hypha has now decides.
            download([relpath for relpath in remote if relpath not in changed])
            found = after_the_sync()
            if source_digest(found) != expected:
                raise SourceChangedError(_what_changed(source.parent, expected, found))
        if expected:
            (source.parent / _DEPLOYED_FILES).write_text(json.dumps(after_the_sync()))

        untouched = False
        downloaded = 0
        for relpath in remote:
            if (incoming / relpath).is_file():
                (source / relpath).parent.mkdir(parents=True, exist_ok=True)
                os.replace(incoming / relpath, source / relpath)
                downloaded += 1
    except Exception:
        if untouched and marked is not None:
            marker.write_text(marked)
        raise
    finally:
        shutil.rmtree(incoming, ignore_errors=True)

    # Reconcile against the whole source tree, not just the snapshot: delete any
    # file no longer in the artifact — covers files removed between versions AND
    # leftovers from a prior transport scheme on a migrated app_dir.
    removed = 0
    for path in list(source.rglob("*")):
        if path.is_file():
            relpath = path.relative_to(source).as_posix()
            if relpath not in remote:
                path.unlink()
                _prune_empty_dirs(path.parent, source)
                removed += 1

    snapshot_path.write_text(json.dumps(remote))
    logger.info(
        f"BioEngine: synced source from Hypha "
        f"({downloaded} downloaded, {removed} removed, {len(remote)} total) → {source}"
    )


#: The files of the last deployment with the checksum of each. The worker's first look at an
#: application writes it, and each complete sync, so every computer of the app has it.
_DEPLOYED_FILES = ".deployed_files.json"


def _files_of(app_dir: Path, digest: str) -> Dict[str, str]:
    """The files of the deployment with this digest, empty if they are not known here."""
    try:
        files = json.loads((app_dir / _DEPLOYED_FILES).read_text())
        return files if source_digest(files) == digest else {}
    except (OSError, ValueError, TypeError):
        return {}


def _holds_the_files_of(app_dir: Path, digest: str) -> bool:
    """Whether ``source/`` holds the files of a deployment. An app may add its own."""
    source = app_dir / "source"
    files = _files_of(app_dir, digest)
    if not files:
        return source_digest(source_files(source)) == digest
    return all(
        (source / name).is_file() and _sha256(source / name) == checksum
        for name, checksum in files.items()
    )


def _what_changed(app_dir: Path, digest: str, found: Dict[str, str]) -> str:
    deployed = _files_of(app_dir, digest)
    names = sorted(
        name
        for name in deployed.keys() | found.keys()
        if deployed and deployed.get(name) != found.get(name)
    )
    which = f" ({', '.join(names[:5])}{', ...' if names[5:] else ''})" if names else ""
    return (
        f"{FILES_ARE_OTHERS}{which}. No replica starts with them. If the change is wanted, "
        "deploy the application again"
    )


#: The file in the app directory that names what ``source/`` holds, after a full sync.
_VERSION_MARKER = ".version"

#: The holder of a claim renews its sign of life this often.
_CLAIM_BEAT_S = 5
#: A holder without a new sign of life for this long is taken for dead. A waiter measures
#: it with its own clock. If the holder ran on the same machine, its process tells sooner.
_CLAIM_SILENT_S = 60
#: How often a waiter says in its log that it waits.
_CLAIM_LOG_S = 60
#: The file in the claim directory that says who holds it.
_CLAIM_OWNER = "owner.json"
#: A claim without an owner, as an older worker makes it, is treated as
#: abandoned when it is older than this. Generous on purpose: a slow first
#: sync of a large artifact over a loaded NFS mount is not a dead replica, and breaking a
#: live claim is worse than waiting.
_CLAIM_STALE_S = 900
#: How long to wait for someone else's claim before giving up LOUDLY. It MUST exceed
#: ``_CLAIM_STALE_S``: a waiter that gives up first can never reach the age at which it
#: would be allowed to break an abandoned claim, so the replacement for a replica that
#: died mid-sync would raise instead of taking over — which is the very case this claim
#: exists to survive. Derived from the staleness bound rather than written as a second
#: literal, so the two cannot drift apart.
_CLAIM_WAIT_S = _CLAIM_STALE_S + 300
#: Poll interval while waiting for someone else's claim.
_CLAIM_POLL_S = 2


def _store_now(app_dir: Path) -> float:
    """Return "now" as the STORE's clock sees it.

    Staleness must compare two timestamps from ONE clock. ``time.time()`` is the local
    clock and ``st_mtime`` comes from the file server, and the two are not guaranteed to
    agree: a network file server's clock can run ahead of its clients by tens of seconds.
    ``time.time() - st_mtime`` can therefore be negative, and a naive age test reads a
    brand-new claim as ancient or an abandoned one as fresh. Writing a probe into the
    same directory and stat-ing it yields a timestamp from the same clock that stamped
    the claim.
    """
    probe = app_dir / f".claim-probe-{os.getpid()}"
    try:
        probe.touch()
        return probe.stat().st_mtime
    finally:
        try:
            probe.unlink()
        except OSError:
            pass


def _wait_or_give_up(
    claim: Path,
    deadline: float,
    age: Optional[float],
    exc: Optional[OSError],
) -> None:
    """Sleep one poll interval, or raise because the deadline has passed.

    Factored out so that *every* retry path in :func:`_acquire_claim` is bounded by the
    same deadline and pays the same sleep. A retry path that bypassed this is how a
    bounded wait became an unbounded spin.
    """
    if time.monotonic() > deadline:
        parts = []
        if age is not None:
            parts.append(f"held by another replica for {age:.0f}s")
        if exc is not None:
            # Always included, even when an age is known: the errno is the part a reader
            # can act on, and reporting only the age sends them looking for a busy peer
            # when the real answer is EPERM or ENOTEMPTY on the store.
            parts.append(f"last error {exc.__class__.__name__}: {exc}")
        detail = "; ".join(parts) if parts else "no further detail"
        raise RuntimeError(
            f"BioEngine: timed out after {_CLAIM_WAIT_S}s waiting for the source claim "
            f"at {claim} ({detail}). Refusing to materialise source without a claim."
        )
    time.sleep(_CLAIM_POLL_S)


def _process_started(pid: int) -> Optional[str]:
    """When a process of this machine started, "" if unknown, None if it has ended."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return None
    except OSError:
        pass  # It runs under another user.
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()
        return None if fields[0] in "ZX" else fields[19]
    except (OSError, IndexError):
        return ""


def _machine() -> str:
    """Where a process id means the same process: this boot and this container."""
    try:
        boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        return f"{boot} {os.readlink('/proc/self/ns/pid')}"
    except OSError:
        return ""


class _Claim:
    """A claim that this process holds, with a thread that gives its signs of life.

    It writes through a descriptor of the directory. So if another replica has taken this
    process for dead and removed the claim, nothing of it ends up in the claim of the next
    holder.
    """

    def __init__(self, path: Path):
        self.path = path
        self._directory = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        self._owner = {
            "token": uuid.uuid4().hex,
            "machine": _machine(),
            "host": socket.gethostname(),
            "pid": os.getpid(),
            "started": _process_started(os.getpid()),
            "beat": 0,
        }
        self._released = threading.Event()
        self._beat()
        self._thread = threading.Thread(target=self._beat_on, daemon=True)
        self._thread.start()

    def _beat(self) -> None:
        self._owner["beat"] += 1
        new = f"{_CLAIM_OWNER}.new"
        try:
            descriptor = os.open(
                new,
                os.O_WRONLY | os.O_CREAT | os.O_TRUNC,
                0o644,
                dir_fd=self._directory,
            )
            with open(descriptor, "w") as file:
                json.dump(self._owner, file)
            # A waiter reads the old file or the new one, never a part.
            os.replace(
                new,
                _CLAIM_OWNER,
                src_dir_fd=self._directory,
                dst_dir_fd=self._directory,
            )
        except OSError:
            pass  # The store may work again at the next one.

    def _beat_on(self) -> None:
        while not self._released.wait(_CLAIM_BEAT_S):
            self._beat()

    def release(self) -> None:
        self._released.set()
        self._thread.join()
        try:
            held, current = os.fstat(self._directory), self.path.stat()
            if (held.st_dev, held.st_ino) == (current.st_dev, current.st_ino):
                _remove_claim(self.path, self._owner["token"])
        finally:
            os.close(self._directory)


def _remove_claim(claim: Path, token: str) -> None:
    """Remove a claim in one step, so that it never stands there without an owner."""
    old = claim.with_name(f".claim-old-{token}")
    claim.rename(old)
    shutil.rmtree(old, ignore_errors=True)


def _owner_of(claim: Path) -> Optional[Dict[str, Any]]:
    """Who holds a claim, or None if that is not known."""
    try:
        owner = json.loads((claim / _CLAIM_OWNER).read_text())
        return owner if owner["token"] and owner["beat"] else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _why_abandoned(owner: Dict[str, Any], silent_for: float) -> Optional[str]:
    """Why the holder of a claim will not release it any more, None if it may."""
    if owner["machine"] and owner["machine"] == _machine():
        started = _process_started(owner["pid"])
        if started is None or (started and started != owner["started"]):
            return "that process has ended"
    if silent_for > _CLAIM_SILENT_S:
        return f"that process has given no sign of life for {silent_for:.0f}s"
    return None


def _break_claim(app_dir: Path, claim: Path, token: str) -> bool:
    """Remove the claim of a dead holder. False if another replica is doing that.

    Several replicas can see at the same moment that a holder is dead. The one that makes
    the directory with the name of that claim removes it. A slower one either finds this
    directory or, after it, the claim of the next holder, which it leaves alone.
    """
    breaker = app_dir / f".claim-breaker-{token}"
    try:
        breaker.mkdir()
    except FileExistsError:
        if _store_now(app_dir) - breaker.stat().st_mtime > _CLAIM_SILENT_S:
            breaker.rmdir()  # That replica was stopped too.
        return False
    try:
        owner = _owner_of(claim)
        if owner is None or owner["token"] != token:
            return False
        _remove_claim(claim, token)
        return True
    finally:
        breaker.rmdir()


def _acquire_claim(app_dir: Path, logger: logging.Logger) -> Tuple[_Claim, bool]:
    """Serialise same-store source materialisation with an atomic directory create.

    Returns ``(claim, waited)``. ``waited`` is True when another replica held the claim
    at any point before we got it, which is the *only* situation in which the caller may
    trust the version marker instead of reconciling — see :func:`_ensure_source`.

    A byte-range lock cannot do this job. The app directory may be an NFS mount with no
    lock manager, where ``fcntl.flock(LOCK_EX)`` raises
    ``OSError: [Errno 37] No locks available``. Raised from here that error escapes
    ``setup_replica_environment`` before it has set ``HOME``, is swallowed by the
    bootstrap finder, and leaves the replica serving with ``HOME`` still pointing at the
    image's ``/home/ray``, which is read-only — so the app's first write under
    ``Path.home()`` fails with ``Errno 30`` and the cause is two steps from the symptom.

    ``mkdir`` is atomic on NFS (it is a single namespace operation, not a byte-range
    lock), so exactly one of N racing replicas creates the directory and the rest see
    ``FileExistsError``. Degrading to an **unlocked** sync was considered and rejected:
    ENOLCK is frequent on this mount, not rare, so the unlocked path would have become
    the normal path and concurrent writers into one tree the normal case.

    Failure is LOUD — this raises rather than proceeding unclaimed.

    The holder says in the claim who it is, and gives a sign of life every few seconds. A
    replica that is killed during its sync cannot release its claim, so the next one asks
    whether that process still runs, or waits for its sign of life if it ran elsewhere.

    For a claim without an owner only its age counts, and there
    one race is accepted rather than closed: two replicas can both judge the same claim
    abandoned, and the second's ``rmdir`` can delete the *fresh* claim the first has just
    created, leaving two holders. It needs both to arrive inside the same few
    milliseconds after a claim has sat untouched past the staleness bound, and the
    consequence is the one the claim already tolerates on a first materialisation — two
    concurrent incremental syncs into one tree, which the snapshot makes convergent.
    """
    claim = app_dir / ".claim"
    deadline = time.monotonic() + _CLAIM_WAIT_S
    waited = False
    since = time.monotonic()
    said_at = -math.inf
    last_beat, last_beat_at = None, since

    def say(holder: str, until: str) -> None:
        nonlocal said_at
        if now - said_at >= _CLAIM_LOG_S:
            said_at = now
            logger.warning(
                f"BioEngine: this replica has waited {now - since:.0f}s for the source "
                f"of the app, which {holder} is downloading. It takes over {until}, and "
                f"gives up after {_CLAIM_WAIT_S}s."
            )

    while True:
        try:
            # NOT exist_ok=True: the collision IS the signal being waited on.
            claim.mkdir()
            try:
                return _Claim(claim), waited
            except OSError:
                claim.rmdir()
                raise
        except FileExistsError:
            # Someone else holds it. Record that, because it changes what the caller
            # is allowed to conclude from the version marker afterwards.
            waited = True
        except OSError as exc:
            raise RuntimeError(
                f"BioEngine: cannot create the source claim directory {claim}: {exc}. "
                f"The replica refuses to materialise source without a claim."
            ) from exc

        now = time.monotonic()
        owner = _owner_of(claim)
        if owner is not None:
            beat = owner["token"], owner["beat"]
            if beat != last_beat:
                last_beat, last_beat_at = beat, now
            holder = f"process {owner['pid']} on {owner['host']}"
            abandoned = _why_abandoned(owner, now - last_beat_at)
            failure = None
            if abandoned:
                try:
                    if _break_claim(app_dir, claim, owner["token"]):
                        logger.warning(
                            f"BioEngine: took over the download of the app's source "
                            f"from {holder}: {abandoned}"
                        )
                        continue
                except OSError as exc:
                    failure = exc
            say(
                holder,
                f"when that process has ended or was silent for {_CLAIM_SILENT_S}s",
            )
            _wait_or_give_up(claim, deadline, now - since, failure)
            continue

        # Every path from here back to the mkdir goes through _wait_or_give_up below.
        # An `except: continue` that skipped it span the loop with no sleep and no
        # deadline check: a persistently failing stat (a full or read-only store, a
        # vanished mount) turned a bounded wait into a busy loop that never ended.
        try:
            age = _store_now(app_dir) - claim.stat().st_mtime
        except OSError as exc:
            # Either it vanished between the mkdir and the stat (the holder finished,
            # and the next mkdir wins) or the store cannot be read at all. The two are
            # indistinguishable here, and only the deadline tells them apart.
            _wait_or_give_up(claim, deadline, None, exc)
            continue

        if age > _CLAIM_STALE_S:
            logger.warning(
                f"BioEngine: breaking an abandoned source claim at {claim} "
                f"(age {age:.0f}s > {_CLAIM_STALE_S}s, both times from the store's clock)"
            )
            try:
                claim.rmdir()
            except OSError as exc:
                if exc.errno != errno.ENOENT:
                    # NOT "someone else broke it first": that case succeeds, or raises
                    # ENOENT and is handled above. This is EPERM in a sticky directory
                    # whose claim another uid created, ENOTEMPTY from an NFS
                    # silly-rename file left inside it, ESTALE, EACCES — each of which
                    # recurs on the next pass, so retrying with no deadline check and
                    # no sleep is the same unbounded spin as the stat path. Only a
                    # rmdir that removed the claim earns an immediate retry, because
                    # only then does the next mkdir have a chance.
                    _wait_or_give_up(claim, deadline, age, exc)
                # ENOENT: the claim is already gone, so nothing is being waited for and
                # the next mkdir can win straight away. Sleeping here would delay a
                # replica that is in fact unblocked.
            continue

        say(
            "another replica",
            f"in about {_CLAIM_STALE_S - age:.0f}s, when the claim is "
            f"{_CLAIM_STALE_S}s old",
        )
        _wait_or_give_up(claim, deadline, age, None)


def _download_token(logger: logging.Logger) -> Optional[str]:
    """The token to read the artifact with, None if it is public.

    A replica gets it from the proxy actor and not from its environment: Ray writes the
    environment of every replica into a log on each node.
    """
    token = os.environ.get("BIOENGINE_ARTIFACT_DOWNLOAD_TOKEN")
    if token or not os.environ.get("BIOENGINE_ARTIFACT_TOKEN_STORED"):
        return token or None
    try:
        import ray

        actor = ray.get_actor(
            os.environ["BIOENGINE_PROXY_ACTOR_NAME"], namespace="bioengine"
        )
        stored = ray.get(
            actor.get_app_secret_env_vars.remote(
                application_id=os.environ["BIOENGINE_APPLICATION_ID"]
            ),
            timeout=30,
        )
        return stored["BIOENGINE_ARTIFACT_DOWNLOAD_TOKEN"]
    except Exception as exc:
        logger.warning(
            f"BioEngine: the token for the source of the app cannot be fetched from "
            f"the BioEngineProxyActor ({exc!r}); reading the artifact without one."
        )
        return None


def _ensure_source(
    app_dir: Path, version: str, logger: logging.Logger, copy_will_do: bool = False
) -> Path:
    """Populate ``app_dir/source`` so it matches the artifact's ``version``.

    Backends, picked in order:

    1. ``BIOENGINE_LOCAL_ARTIFACT_PATH`` — dev override, short-circuits to a
       locally-mounted artifact root.
    2. ``BIOENGINE_ARTIFACT_FILES_URL`` (+ :func:`_download_token`) —
       per-file incremental Hypha sync (:func:`_sync_source_from_hypha`).

    ``copy_will_do`` is for a replica that starts: if the sync fails, it uses a complete
    copy of this version that is on the disk. A deployment fails instead.

    Concurrent same-store starts are serialised by :func:`_acquire_claim`, an atomic
    ``mkdir``. A byte-range lock is deliberately not used: it raises ``ENOLCK`` on an NFS
    store with no lock manager — see that function.
    """
    source = app_dir / "source"
    version_marker = app_dir / _VERSION_MARKER
    snapshot_path = app_dir / ".source_snapshot.json"
    app_dir.mkdir(parents=True, exist_ok=True)

    # Dev override: ``BIOENGINE_LOCAL_ARTIFACT_PATH`` points at a directory
    # holding ``<artifact_alias>/`` subdirs with the raw app sources.
    local_root_env = os.environ.get("BIOENGINE_LOCAL_ARTIFACT_PATH")
    artifact_id = os.environ.get("BIOENGINE_ARTIFACT_ID", "")
    # Identity keys on the artifact too, not just the version string, so a
    # reused application_id across artifacts can't serve stale source.
    identity = f"{artifact_id}@{version}"
    expected = os.environ.get("BIOENGINE_SOURCE_DIGEST")

    def is_as_deployed() -> bool:
        return not expected or _holds_the_files_of(app_dir, expected)

    if local_root_env and artifact_id:
        alias = artifact_id.split("/")[-1]
        candidate = Path(local_root_env) / alias
        if candidate.is_dir():
            if source.exists():
                shutil.rmtree(source)
            shutil.copytree(
                candidate, source, ignore=shutil.ignore_patterns("__pycache__", ".git")
            )
            version_marker.write_text(identity)
            logger.info(f"BioEngine: source mirrored from local path {candidate}")
            return source

    claim, waited = _acquire_claim(app_dir, logger)
    try:
        # Trust the marker ONLY when we actually waited for another replica's claim.
        # It is written only after a completed sync, so a replica that queued behind the
        # winner finds the winner's tree already correct and skips re-downloading the
        # same bytes — that is what makes the loser of a race cheap.
        #
        # It must NOT short-circuit a replica that took the claim uncontended, which is
        # every ordinary (re)start. This module's contract is to RECONCILE on each start:
        # the snapshot makes that cheap (unchanged files are not re-fetched) but the pass
        # is what re-downloads a file that changed under the same version, restores one
        # lost from the shared store, and deletes one the artifact no longer lists. An
        # unconditional short-circuit silently retired all three, which the pre-existing
        # `test_{missing_local_file,changed_timestamp,removed_file}` cases caught.
        if (
            waited
            and source.is_dir()
            and version_marker.is_file()
            and version_marker.read_text().strip() == identity
            and is_as_deployed()
        ):
            logger.info(
                f"BioEngine: source already at {identity}; another replica "
                f"materialised it"
            )
            return source

        files_url = os.environ.get("BIOENGINE_ARTIFACT_FILES_URL")
        if not files_url:
            raise RuntimeError(
                "BIOENGINE_ARTIFACT_FILES_URL is not set; cannot materialise "
                "the app source. The worker is expected to populate it when "
                "constructing the runtime_env for the task or deployment."
            )
        token = _download_token(logger)
        try:
            _sync_source_from_hypha(
                files_url, version, token, source, snapshot_path, logger
            )
        except Exception as exc:
            if not token and os.environ.get("BIOENGINE_ARTIFACT_TOKEN_STORED"):
                exc = RuntimeError(
                    f"The source of {identity} cannot be read without a token, and the "
                    f"BioEngineProxyActor has none any more. Deploy the app again. ({exc!r})"
                )
            # The sync removes the marker before it changes a file. So the marker of this
            # version, if it is still there, belongs to a complete copy of it.
            if not (
                copy_will_do
                and source.is_dir()
                and version_marker.is_file()
                and version_marker.read_text().strip() == identity
                and is_as_deployed()
            ):
                raise exc
            if isinstance(exc, SourceChangedError):
                global RUNS_FROM_ITS_COPY
                RUNS_FROM_ITS_COPY = True
                logger.error(
                    f"BioEngine: {exc}. It starts from the copy on the disk, which still "
                    "holds the files of the deployment"
                )
                return source
            logger.warning(
                f"BioEngine: the source cannot be compared with Hypha ({exc!r}); "
                f"starting from the copy of {identity} on the disk"
            )
            return source
        version_marker.write_text(identity)
        return source
    finally:
        try:
            claim.release()
        except OSError as exc:
            # Leaving it behind would stall the next replica until it sees that this
            # process has ended, so say so rather than passing.
            logger.warning(
                f"BioEngine: could not release the source claim {claim.path}: {exc}"
            )


#: Set for the two tasks of the worker. They fetch the source themselves, once they have
#: all variables: the start of their process does not know the digest of the deployment.
TASK_SYNCS_ITSELF = "BIOENGINE_TASK_SYNCS_ITSELF"


def setup_replica_environment() -> None:
    """``worker_process_setup_hook`` entry point.

    Runs *before* Ray Serve loads the deployment class, so by the time the
    user's module is imported its ``sys.path`` already contains ``source/``
    and the ``HOME`` / ``TMPDIR`` / CWD env are pointed at the per-app
    workspace.
    """
    logger = logging.getLogger("ray.serve")

    app_dir_env = os.environ.get("BIOENGINE_APP_DIR")
    if not app_dir_env:
        # Workers don't run this hook (they don't get BIOENGINE_APP_DIR);
        # presence guards against accidental invocation outside a replica.
        return

    app_dir = Path(app_dir_env).resolve()
    version = os.environ.get("BIOENGINE_ARTIFACT_VERSION", "")
    if not version:
        raise RuntimeError(
            "BIOENGINE_ARTIFACT_VERSION not set; replica cannot determine "
            "which version of the source to materialise."
        )

    # Point HOME/TMPDIR at the per-app workspace BEFORE materialising the
    # source. These four assignments are local and cheap; the source sync
    # reaches the network and can fail. The ordering matters: with the sync
    # first, a sync that raises leaves HOME pointing at the image's
    # `/home/ray`, which is read-only, so the app's first write fails with
    # `OSError: [Errno 30] Read-only file system` and the real cause (a
    # source sync that raised) is two steps from the symptom. Nothing is
    # gained by deferring them behind the download, and a replica that cannot
    # fetch its source is still better off with a writable HOME.
    home = app_dir / "home"
    tmp = app_dir / "tmp"
    home.mkdir(parents=True, exist_ok=True)
    tmp.mkdir(parents=True, exist_ok=True)
    os.environ["HOME"] = str(home)
    os.environ["TMPDIR"] = str(tmp)
    os.environ["TMP"] = str(tmp)
    os.environ["TEMP"] = str(tmp)

    if os.environ.get(TASK_SYNCS_ITSELF):
        return

    global REFUSED
    try:
        source = _ensure_source(app_dir, version, logger, copy_will_do=True)
    except SourceChangedError as exc:
        REFUSED = exc
        raise

    src_str = str(source)
    if src_str not in sys.path:
        sys.path.insert(0, src_str)

    logger.info(
        f"BioEngine: replica environment ready "
        f"(source={source}, HOME={home}, TMPDIR={tmp})"
    )


__all__ = ["setup_replica_environment"]
