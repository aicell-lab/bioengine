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
#: The page calls every few seconds, but a browser may slow the timers of a page
#: in the background to about one a minute.
ONLINE_S = 120.0
#: Names of a page that is gone are kept this long, so an annotator reads that
#: the provider is not connected instead of "no such image".
FORGET_S = 12 * 3600.0
#: A request is passed on for this long. An annotator who still waits asks again.
REQUEST_S = 120.0
#: If the page that was asked has not delivered after this long, another page
#: that holds the image is asked.
#: Long enough for a large image on a slow line.
NEXT_PAGE_S = 90.0

MAX_NAMES = 5000
MAX_NAME_CHARS = 200
#: Over all datasets, so that what is kept fits in memory whoever sends it:
#: about 40 MB of names as long as they may be, 105 MB if they are all emoji.
MAX_NAMES_OF_USER = 20_000
MAX_NAMES_TOTAL = 100_000
#: Open pages with a mounted folder, per dataset.
MAX_PROVIDERS = 5
#: What one user may have asked for and not received yet, per dataset.
MAX_OPEN_REQUESTS = 5

REFUSED_NAMES = "invalid_names"
REFUSED_TOO_MANY_NAMES = "too_many_names"
REFUSED_TOO_MANY_PROVIDERS = "too_many_providers"
REFUSED_TOO_MANY_REQUESTS = "too_many_requests"
REFUSED_NOT_WAITING = "not_waiting"

_PROVIDER_ID = re.compile(r"[A-Za-z0-9_-]{8,64}")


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
        if not isinstance(provider_id, str) or not _PROVIDER_ID.fullmatch(provider_id):
            raise ValueError("provider_id must be 8 to 64 letters, digits, '-' or '_'.")
        # All of them: nobody may ever ask about the dataset of a closed page.
        for each in list(self._providers):
            self._expire(each, now)
        pages = self._providers.get(dataset, {})
        key = (user, provider_id)
        if names is None:
            page = pages.get(key)
            if page is None:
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
            self._make_room_for_a_page(pages, now)
        self._make_room_for_names(dataset, key, len(checked), now)
        self._providers.setdefault(dataset, {})[key] = _Provider(
            seen=now, names=checked
        )
        self._drop_requests_nobody_can_answer(dataset)
        return False

    def requested_of(
        self, dataset: str, user: str, provider_id: str, now: float
    ) -> List[str]:
        """What this page should upload now, the oldest request first.

        Only names the page has listed itself. If two pages hold the same one,
        a single page is told at a time, so it is not uploaded twice. A name is
        in every answer until the image has arrived, so the page has to skip
        what it is uploading already.
        """
        self._expire(dataset, now)
        key = (user, provider_id)
        waiting = sorted(
            self._requests.get(dataset, {}).items(), key=lambda kv: (kv[1].first, kv[0])
        )
        return [
            name for name, r in waiting if self._asked(dataset, name, r, now) == key
        ]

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

    def forget_dataset(self, dataset: str) -> None:
        """For a dataset that is deleted, or after somebody lost the right to add
        images: the pages that still have it send their list again."""
        self._providers.pop(dataset, None)
        self._requests.pop(dataset, None)

    def _asked(
        self, dataset: str, name: str, request: _Request, now: float
    ) -> Optional[Tuple[str, str]]:
        keys = [
            k
            for k, p in self._providers.get(dataset, {}).items()
            if name in p.names and _online(p, now)
        ]
        if not keys:
            return None
        return sorted(keys)[int((now - request.first) // NEXT_PAGE_S) % len(keys)]

    def _make_room_for_a_page(
        self, pages: Dict[Tuple[str, str], _Provider], now: float
    ) -> None:
        if len(pages) < MAX_PROVIDERS:
            return
        gone = [k for k, p in pages.items() if not _online(p, now)]
        if not gone:
            raise ValueError(
                f"{REFUSED_TOO_MANY_PROVIDERS}: at most {MAX_PROVIDERS} pages can have a "
                "folder mounted for one dataset at the same time."
            )
        del pages[min(gone, key=lambda k: pages[k].seen)]

    def _make_room_for_names(
        self, dataset: str, key: Tuple[str, str], new: int, now: float
    ) -> None:
        def held(of_user: Optional[str]) -> int:
            return sum(
                len(page.names)
                for d, pages in self._providers.items()
                for k, page in pages.items()
                if (d, k) != (dataset, key) and of_user in (None, k[0])
            )

        for limit, of_user in (
            (MAX_NAMES_OF_USER, key[0]),
            (MAX_NAMES_TOTAL, None),
        ):
            while held(of_user) + new > limit:
                gone = [
                    (page.seen, d, k)
                    for d, pages in self._providers.items()
                    for k, page in pages.items()
                    if not _online(page, now) and of_user in (None, k[0])
                ]
                if not gone:
                    raise ValueError(
                        f"{REFUSED_TOO_MANY_NAMES}: too many images are waiting in "
                        "mounted folders. Upload some or unmount a folder."
                    )
                _, d, k = min(gone)
                del self._providers[d][k]
                self._drop_requests_nobody_can_answer(d)
                self._tidy(d)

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
            # Told to the page that sent it, which may drop it and go on.
            raise ValueError(f"{REFUSED_NAMES}: {name!r} cannot be an image name.")
        out.add(name)
        if len(out) > MAX_NAMES:
            raise ValueError(
                f"{REFUSED_TOO_MANY_NAMES}: at most {MAX_NAMES} images of a folder can wait."
            )
    return out
