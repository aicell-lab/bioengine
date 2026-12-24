"""Images that wait in a folder mounted in somebody's browser.

A provider can annotate from a mounted folder without uploading it first. The
broker keeps the names of the files that are not uploaded yet, so an annotator
elsewhere can see that such an image exists and ask for it. The provider's page
then uploads that one image.

In memory only, on purpose: the list is true only while the page is open, and
that page sends it again when the broker does not know it (after a restart).
One replica serves every caller (`max_replicas: 1`), so there is one list.

Free of Ray and Hypha, with the time passed in, so it is tested as it is.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import broker_core as core

#: No sign of life from the provider's page for this long: it is not connected.
#: The page calls every few seconds.
ONLINE_S = 60.0
#: Names of a page that is gone are kept this long, so an annotator reads that
#: the provider is not connected instead of "no such image".
FORGET_S = 12 * 3600.0
#: A request is passed on for this long. An annotator who still waits asks again.
REQUEST_S = 120.0

MAX_NAMES = 5000
MAX_NAME_CHARS = 200
#: Open pages with a mounted folder, per dataset.
MAX_PROVIDERS = 5
#: What one user may have asked for and not received yet, per dataset.
MAX_OPEN_REQUESTS = 5

REFUSED_NAMES = "invalid_names"
REFUSED_TOO_MANY_NAMES = "too_many_names"
REFUSED_TOO_MANY_PROVIDERS = "too_many_providers"
REFUSED_TOO_MANY_REQUESTS = "too_many_requests"
REFUSED_NOT_WAITING = "not_waiting"

_PROVIDER_ID = re.compile(r"^[A-Za-z0-9_-]{8,64}$")


@dataclass
class _Provider:
    seen: float
    names: Set[str] = field(default_factory=set)


@dataclass
class _Request:
    first: float
    last: float
    users: Set[str] = field(default_factory=set)


class PendingImages:
    def __init__(self) -> None:
        # dataset -> (user id, provider id) -> page. The user is part of the
        # key, so nobody can replace or end the list of somebody else's page.
        self._providers: Dict[str, Dict[Tuple[str, str], _Provider]] = {}
        self._requests: Dict[str, Dict[str, _Request]] = {}

    # --- the provider's page -------------------------------------------------

    def sync(
        self,
        dataset: str,
        user: str,
        provider_id: Any,
        names: Optional[Iterable[Any]],
        now: float,
    ) -> bool:
        """Take the page's list, or its sign of life (`names` None).

        True when the page has to send its list again, because it is not known
        here. An empty list ends it.
        """
        if not isinstance(provider_id, str) or not _PROVIDER_ID.match(provider_id):
            raise ValueError("provider_id must be 8 to 64 letters, digits, '-' or '_'.")
        self._expire(dataset, now)
        pages = self._providers.setdefault(dataset, {})
        key = (user, provider_id)
        if names is None:
            page = pages.get(key)
            if page is None:
                self._tidy(dataset)
                return True
            page.seen = now
            return False
        checked = _checked_names(names)
        if not checked:
            pages.pop(key, None)
            self._drop_requests_nobody_can_answer(dataset)
            self._tidy(dataset)
            return False
        if key not in pages:
            self._make_room(pages, now)
        pages[key] = _Provider(seen=now, names=checked)
        self._drop_requests_nobody_can_answer(dataset)
        return False

    def requested_of(
        self, dataset: str, user: str, provider_id: str, now: float
    ) -> List[str]:
        """What this page should upload now, the oldest request first.

        Only names the page has listed itself. If two pages hold the same one,
        a single page is told, so it is not uploaded twice.
        """
        self._expire(dataset, now)
        key = (user, provider_id)
        waiting = sorted(
            self._requests.get(dataset, {}).items(), key=lambda kv: (kv[1].first, kv[0])
        )
        return [name for name, _ in waiting if self._holder(dataset, name, now) == key]

    # --- an annotator --------------------------------------------------------

    def listed(
        self, dataset: str, uploaded: Iterable[str], now: float
    ) -> Dict[str, bool]:
        """Every waiting name, with whether a connected page holds it."""
        self._expire(dataset, now)
        have = set(uploaded)
        out: Dict[str, bool] = {}
        for page in self._providers.get(dataset, {}).values():
            online = _online(page, now)
            for name in page.names:
                if name not in have:
                    out[name] = out.get(name, False) or online
        return out

    def online(self, dataset: str, name: str, now: float) -> Optional[bool]:
        """Whether a connected page holds this name. None: it is not waiting."""
        self._expire(dataset, now)
        pages = [
            p for p in self._providers.get(dataset, {}).values() if name in p.names
        ]
        return any(_online(p, now) for p in pages) if pages else None

    def request(self, dataset: str, user: str, name: str, now: float) -> bool:
        """Ask for one image. False: nobody connected holds it, nothing is kept."""
        online = self.online(dataset, name, now)
        if online is None:
            raise ValueError(
                f"{REFUSED_NOT_WAITING}: this image is not waiting to be uploaded."
            )
        if not online:
            return False
        waiting = self._requests.setdefault(dataset, {})
        mine = [n for n, r in waiting.items() if user in r.users and n != name]
        if len(mine) >= MAX_OPEN_REQUESTS:
            raise ValueError(
                f"{REFUSED_TOO_MANY_REQUESTS}: you are waiting for {len(mine)} images "
                "already. Try again when one has arrived."
            )
        entry = waiting.setdefault(name, _Request(first=now, last=now))
        entry.users.add(user)
        entry.last = now
        return True

    def open_requests(self, dataset: str, now: float) -> List[str]:
        self._expire(dataset, now)
        return sorted(self._requests.get(dataset, {}))

    def arrived(self, dataset: str, uploaded: Iterable[str]) -> None:
        """Forget the requests for images the dataset has now."""
        waiting = self._requests.get(dataset, {})
        for name in set(waiting) & set(uploaded):
            del waiting[name]
        self._tidy(dataset)

    # --- housekeeping --------------------------------------------------------

    def _holder(self, dataset: str, name: str, now: float) -> Optional[Tuple[str, str]]:
        keys = [
            k
            for k, p in self._providers.get(dataset, {}).items()
            if name in p.names and _online(p, now)
        ]
        return min(keys) if keys else None

    def _make_room(self, pages: Dict[Tuple[str, str], _Provider], now: float) -> None:
        if len(pages) < MAX_PROVIDERS:
            return
        gone = [k for k, p in pages.items() if not _online(p, now)]
        if not gone:
            raise ValueError(
                f"{REFUSED_TOO_MANY_PROVIDERS}: at most {MAX_PROVIDERS} pages can have a "
                "folder mounted for one dataset at the same time."
            )
        del pages[min(gone, key=lambda k: pages[k].seen)]

    def _expire(self, dataset: str, now: float) -> None:
        pages = self._providers.get(dataset, {})
        for key in [k for k, p in pages.items() if now - p.seen > FORGET_S]:
            del pages[key]
        waiting = self._requests.get(dataset, {})
        for name in [n for n, r in waiting.items() if now - r.last > REQUEST_S]:
            del waiting[name]
        self._tidy(dataset)

    def _drop_requests_nobody_can_answer(self, dataset: str) -> None:
        held: Set[str] = set()
        for page in self._providers.get(dataset, {}).values():
            held |= page.names
        waiting = self._requests.get(dataset, {})
        for name in set(waiting) - held:
            del waiting[name]

    def _tidy(self, dataset: str) -> None:
        for store in (self._providers, self._requests):
            if dataset in store and not store[dataset]:
                del store[dataset]


def _online(page: _Provider, now: float) -> bool:
    return now - page.seen <= ONLINE_S


def _checked_names(names: Iterable[Any]) -> Set[str]:
    """The rule for a name a dataset may already contain (it comes from a file),
    not the narrower one for a name this app makes up. See
    `core.stem_can_aim_a_storage_key`."""
    if isinstance(names, (str, bytes)) or not hasattr(names, "__iter__"):
        raise ValueError(f"{REFUSED_NAMES}: stems must be a list of names.")
    out: Set[str] = set()
    for name in names:
        if (
            core.stem_can_aim_a_storage_key(name)
            or len(name) > MAX_NAME_CHARS
            or any(ord(c) < 32 for c in name)
        ):
            raise ValueError(f"{REFUSED_NAMES}: not usable as an image name.")
        out.add(name)
        if len(out) > MAX_NAMES:
            raise ValueError(
                f"{REFUSED_TOO_MANY_NAMES}: at most {MAX_NAMES} images of a folder can wait."
            )
    return out
