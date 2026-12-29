"""Links to the weights of a shared pool: through the Hypha server, or straight to its
object store.

A contribution is one file of about 1.2 GB. Through the server it takes longer than the
time one request may last, so it goes in parts there. Hypha can sign a link to the store
behind it instead (``use_proxy=False``), which is faster. The files stay where
they are; only their way changes. Not every site reaches the store, so by default the
app tries it for a few seconds first and takes the way that works. The small index and
metadata files always go through the server.

A signed link IS the access to the file. It must not reach a log, a run record or an
error message: :func:`redact` before any text leaves, :data:`LINKS` for the setting.
"""

import asyncio
import os
import time
import urllib.error
import urllib.request
from functools import partial
from typing import Any, Awaitable, Callable, Dict, Optional, Tuple
from urllib.parse import urlsplit

ENV_VAR = "MODEL_FINETUNE_POOL_LINKS"
AUTO, SERVER, DIRECT = "auto", "server", "direct"
#: For every download. httpx asks for gzip by itself. Weights do not get smaller by
#: packing, and a packed body has no length that a cut one could be told by.
NOT_PACKED = {"Accept-Encoding": "identity"}


def _host(link: str) -> str:
    """Where *link* goes, in ONE spelling: without a name before "@", without a final dot
    and without the usual port. Two spellings of the same host would else count as two.
    """
    parts = urlsplit(link)
    host = (parts.hostname or "").rstrip(".")
    usual = {"https": 443, "http": 80}.get(parts.scheme)
    return host if parts.port in (None, usual) else f"{host}:{parts.port}"


#: The Hypha server this app belongs to. The worker names its own to every app.
SERVER_URL = (os.getenv("HYPHA_SERVER_URL") or "https://hypha.aicell.io").rstrip("/")
#: What its links can name as their host. NOT only the address above: a worker beside the
#: server connects to it by an address inside the cluster, and the links carry the public
#: one. Links can point to the server whatever was asked for.
HYPHA = "hypha.aicell.io"
SERVER_HOSTS = frozenset({HYPHA, _host(SERVER_URL)})


def parse(raw: Optional[str]) -> Tuple[str, Optional[str]]:
    """The setting: the way, and the only host a direct link may have if one is named
    (``direct:<host>``). A misspelt value fails the deployment rather than sending the
    weights a way nobody asked for."""
    value = (raw or "").strip().lower() or AUTO
    way, _, host = value.partition(":")
    try:
        # In the spelling of `_host`, which the links are compared in. A port that is
        # no number is refused there.
        store = _host(f"https://{host}/") if host else None
    except ValueError:
        store = ""
    if (
        way not in (AUTO, SERVER, DIRECT)
        or (host and (way == SERVER or not store))
        or value.endswith(":")
        or any(c in host for c in "/@ ?#")
    ):
        raise ValueError(
            f"{ENV_VAR} must be '{AUTO}', '{SERVER}', '{DIRECT}' or '{DIRECT}:<host of "
            f"the store>', got {raw!r}"
        )
    return way, store


LINKS, STORE = parse(os.getenv(ENV_VAR))


def redact(text: Any) -> str:
    """*text* without what gives access in its web addresses. The rule is the one of the
    run records, on purpose: there is only one."""
    import training

    return training.redact_urls(str(text))


class PoolLinkFailed(RuntimeError):
    """A weights file could not be sent or fetched over its signed link."""


def failed(url: str, error: BaseException, doing: str) -> PoolLinkFailed:
    """What to raise instead of *error*, whose text can hold the whole link."""
    reason = redact(error) or type(error).__name__
    message = (
        f"{doing} failed at {urlsplit(url).netloc}: {type(error).__name__}: {reason}"
    )
    if LINKS == DIRECT:
        message += (
            f". This deployment uses direct links to the weights store ({ENV_VAR}="
            f"{DIRECT}). The app does not send the weights through the Hypha server "
            f"by itself; where the store cannot be reached, set {ENV_VAR}={SERVER}"
        )
    elif LINKS == AUTO and way_of(url) != SERVER:
        message += (
            ". The store had answered a short try before. To send the weights through "
            f"the Hypha server instead, set {ENV_VAR}={SERVER}"
        )
    return PoolLinkFailed(message)


def way_of(link: str) -> str:
    """Whether *link* goes through the Hypha server or straight to a store. The server is
    known by its host, and by the path under which it passes on what its store holds: a
    server of one's own can have a public address that nobody told this process."""
    through = _host(link) in SERVER_HOSTS or urlsplit(link).path.startswith("/s3/")
    return SERVER if through else DIRECT


#: A try of the store: seconds for one, and how often. Both numbers bound what a site
#: without a way to the store waits before its first transfer.
TRY_S, TRIES = 5.0, 2
#: How long an answer holds. A round of an hour asks a few times, not for every file.
HOLDS_S = 600.0


def unreachable(host: str) -> Optional[str]:
    """None if *host* answers THIS process, else why not. Any answer counts, also an
    error: the question is whether there is a way. Blocking, at most TRIES * TRY_S."""
    reason = None
    for _ in range(TRIES):
        try:
            urllib.request.urlopen(f"https://{host}/", timeout=TRY_S).close()
            return None
        except urllib.error.HTTPError:
            return None
        except Exception as e:
            reason = f"{type(e).__name__}: {redact(e)}"
    return reason


async def _here(host: str) -> Optional[str]:
    return await asyncio.to_thread(unreachable, host)


#: (who asked, host) -> (when, answer)
_ANSWERS: Dict[Tuple[str, str], Tuple[float, Optional[str]]] = {}


async def _reason_against(
    host: str,
    at: str,
    ask: Callable[[str], Awaitable[Optional[str]]],
    any_store: bool = False,
) -> Optional[str]:
    """Why the weights cannot go straight to *host*, or None."""
    if host in SERVER_HOSTS:
        return "Hypha gives no link to a store of its own"
    if STORE and host != STORE and not any_store:
        return f"Hypha gave a link to {host}, and {ENV_VAR} allows only {STORE}"
    when, answer = _ANSWERS.get((at, host), (None, None))
    if when is None or time.monotonic() - when > HOLDS_S:
        try:
            answer = await ask(host)
        except Exception as e:
            answer = f"it could not be tried: {type(e).__name__}: {redact(e)}"
        _ANSWERS[at, host] = (time.monotonic(), answer)
    return answer


#: What a caller is told when the weights go through the server.
SERVER_NOTE = (
    "The weights go through the Hypha server, not straight to its store {host} "
    "({reason}). A contribution is about 1.2 GB; it is sent in small parts and can take "
    "some minutes longer. If a firewall is in the way, let this worker open https to the "
    "store"
)


async def _link(ask, near=None, through_server=None) -> Any:
    """A link from *ask* on the way the setting names. *near* is the runtime that moves
    the file, and it is the one that must reach the store; None: this process does.
    *through_server* makes the target for the way through the server, if that is not
    simply a link from *ask*."""
    import bioengine

    through_server = through_server or ask
    if LINKS == SERVER:
        return await through_server()
    if LINKS == DIRECT:
        return _checked(await ask(use_proxy=False))
    try:
        link = await ask(use_proxy=False)
    except Exception as e:
        # A server that cannot sign such a link must not end what works through it. If
        # the reason is another one, the second request says so.
        bioengine.logger.warning(
            "Hypha gave no link straight to its store, so the pool weights go through "
            f"the server: {type(e).__name__}: {redact(e)}"
        )
        return await through_server()
    host = _host(link)
    if way_of(link) == SERVER:
        return await through_server()
    reason = await _reason_against(
        host,
        "here" if near is None else "runtime",
        _here if near is None else near.store_unreachable,
    )
    if reason is None:
        bioengine.logger.info(f"Pool weights go straight to the store {host}")
        return link
    bioengine.logger.warning(SERVER_NOTE.format(reason=reason, host=host))
    return await through_server()


def _checked(link: str) -> str:
    """*link*, if it goes where the setting says. A direct link to the Hypha server would
    send the weights through the server, which is what the setting is there to avoid."""
    host = _host(link)
    if host != STORE if STORE else way_of(link) == SERVER:
        raise PoolLinkFailed(
            f"the weights were not sent or fetched: {ENV_VAR} asks for a link straight "
            f"to the store{' ' + STORE if STORE else ''}, and Hypha gave one to {host}"
        )
    return link


async def model_file(am, artifact_id: str, path: str, **which: Any) -> str:
    """Where THIS process fetches the weights of a published model from: straight from
    the store that holds them if it answers, else through the Hypha server. Every
    collection can have a store of its own, so the setting for the pools counts only
    where it says ``server``."""
    import bioengine

    ask = partial(am.get_file, artifact_id, file_path=path, **which)
    if LINKS != SERVER:
        try:
            link = await ask(use_proxy=False)
        except Exception as e:
            why = f"Hypha gave no link: {type(e).__name__}: {redact(e)}"
        else:
            why = (
                "Hypha gives no link to a store of its own"
                if way_of(link) == SERVER
                else await _reason_against(_host(link), "here", _here, any_store=True)
            )
            if why is None:
                return link
        bioengine.logger.info(f"{path} comes through the Hypha server ({why})")
    return await ask()


async def fetch_model_file(am, artifact_id: str, path: str, fetch) -> Any:
    """What *fetch* makes of the link of :func:`model_file`. A store that answers the try
    can still fail in the middle of a large file; then once more through the server,
    which always worked. No link gets into the error or the log."""
    import bioengine

    def what(url: str, error: BaseException) -> str:
        return (
            f"Fetching {path} of {artifact_id} failed at {urlsplit(url).netloc}: "
            f"{type(error).__name__}: {redact(error)}"
        )

    url = await model_file(am, artifact_id, path)
    try:
        return await fetch(url)
    except Exception as e:
        said = what(url, e)
    if way_of(url) == SERVER:
        raise PoolLinkFailed(said)
    bioengine.logger.warning(f"{said}. It is fetched through the Hypha server now.")
    url = await am.get_file(artifact_id, file_path=path)
    try:
        return await fetch(url)
    except Exception as e:
        said = what(url, e)
    raise PoolLinkFailed(said)


#: How long a link through the server lives. A merge makes the links of all its members
#: before it fetches the first, and through the server each member takes minutes.
SERVER_LINK_S = 21600


async def get(am, artifact_id: str, path: str, near=None) -> str:
    ask = partial(am.get_file, artifact_id, file_path=path)

    async def through_server() -> str:
        try:
            return await ask(expires_in=SERVER_LINK_S)
        except Exception:
            # A server that knows no such option still gives its usual link. If the
            # reason is another one, this second request says so.
            return await ask()

    return await _link(ask, near, through_server)


async def put(am, artifact_id: str, path: str, near=None, through_server=None) -> Any:
    """Where a weights file goes: a link straight to the store for ONE upload, or what
    *through_server* makes."""
    return await _link(
        partial(am.put_file, artifact_id, file_path=path), near, through_server
    )


async def describe(link: str, near) -> Dict[str, Any]:
    """Which way the weights would take, tried now. *near* moves those of a contribution
    and of a merge, this process those a run starts from. *link* is any direct link; only
    its host is used, and it is not in the answer."""
    host = _host(link)
    _ANSWERS.clear()  # an answer of some minutes ago is not a try
    if way_of(link) == SERVER:
        no_store = "Hypha gives no link to a store of its own"
        against = {"contribute": no_store, "start_from_pool": no_store}
    else:
        ask = near.store_unreachable
        against = {
            "contribute": await _reason_against(host, "runtime", ask),
            "start_from_pool": await _reason_against(host, "here", _here),
        }
    ways = {
        what: LINKS if LINKS != AUTO else (SERVER if reason else DIRECT)
        for what, reason in against.items()
    }
    reasons = "; ".join(sorted({r for r in against.values() if r}))
    note = None
    if reasons and LINKS == DIRECT:
        note = (
            f"{ENV_VAR}={DIRECT} is set, but the store {host} cannot be reached "
            f"({reasons}). This will fail: "
            f"{', '.join(what for what, r in against.items() if r)}"
        )
    elif reasons:
        note = SERVER_NOTE.format(reason=reasons, host=host)
    return {
        "ways": ways,
        "setting": LINKS,
        "store": host,
        "store_answers": {
            "training": against["contribute"] is None,
            "app": against["start_from_pool"] is None,
        },
        "note": note,
    }


#: session id -> the link its starting weights come from. In memory only: the record of
#: the run names the pool and the version instead.
KEPT: Dict[str, str] = {}


def keep(session_id: str, link: str) -> None:
    KEPT[session_id] = link


def take(session_id: str) -> Optional[str]:
    """The link of a run, once."""
    return KEPT.pop(session_id, None)
