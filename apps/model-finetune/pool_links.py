"""Links to the weights of a shared pool: through the Hypha server, or straight to its
object store.

A contribution is one file of about 1.2 GB. Through the server it passes the server's
memory, and one upload of that size has ended at its gateway with a timeout. Hypha can
sign a link to the store behind it instead (``use_proxy=False``). The files stay where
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
#: Its links can point to itself, whatever was asked for.
HYPHA = "hypha.aicell.io"


def parse(raw: Optional[str]) -> Tuple[str, Optional[str]]:
    """The setting: the way, and the only host a direct link may have if one is named
    (``direct:<host>``). A misspelt value fails the deployment rather than sending the
    weights a way nobody asked for."""
    value = (raw or "").strip().lower() or AUTO
    way, _, host = value.partition(":")
    if (
        way not in (AUTO, SERVER, DIRECT)
        or (host and way == SERVER)
        or value.endswith(":")
        or any(c in host for c in "/@ ")
    ):
        raise ValueError(
            f"{ENV_VAR} must be '{AUTO}', '{SERVER}', '{DIRECT}' or '{DIRECT}:<host of "
            f"the store>', got {raw!r}"
        )
    return way, host or None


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
    elif LINKS == AUTO and _host(url) != HYPHA:
        message += (
            ". The store had answered a short try before. To send the weights through "
            f"the Hypha server instead, set {ENV_VAR}={SERVER}"
        )
    return PoolLinkFailed(message)


def _host(link: str) -> str:
    """Where *link* goes. A final dot is the same host, written in full."""
    return urlsplit(link).netloc.lower().rstrip(".")


def way_of(link: str) -> str:
    return SERVER if _host(link) == HYPHA else DIRECT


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
    host: str, at: str, ask: Callable[[str], Awaitable[Optional[str]]]
) -> Optional[str]:
    """Why the weights cannot go straight to *host*, or None."""
    if host == HYPHA:
        return "Hypha gives no link to a store of its own"
    if STORE and host != STORE:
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
    if host == HYPHA:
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
    send the weights through its memory, which is what the setting is there to avoid."""
    host = _host(link)
    if host != STORE if STORE else host == HYPHA:
        raise PoolLinkFailed(
            f"the weights were not sent or fetched: {ENV_VAR} asks for a link straight "
            f"to the store{' ' + STORE if STORE else ''}, and Hypha gave one to {host}"
        )
    return link


async def get(am, artifact_id: str, path: str, near=None) -> str:
    return await _link(partial(am.get_file, artifact_id, file_path=path), near)


async def put(am, artifact_id: str, path: str, near=None, through_server=None) -> Any:
    """Where a weights file goes: a link straight to the store for ONE upload, or what
    *through_server* makes."""
    return await _link(
        partial(am.put_file, artifact_id, file_path=path), near, through_server
    )


async def describe(link: str, near) -> Dict[str, Any]:
    """Which way the weights would take, tried now: from here and from *near*. *link* is
    any direct link; only its host is used, and it is not in the answer."""
    host = _host(link)
    _ANSWERS.clear()  # an answer of some minutes ago is not a try
    tried = {
        "app": await _reason_against(host, "here", _here),
        "training": await _reason_against(host, "runtime", near.store_unreachable),
    }
    reasons = sorted({r for r in tried.values() if r})
    way = LINKS if LINKS != AUTO else (SERVER if reasons else DIRECT)
    note = None
    if way == DIRECT and reasons:
        note = (
            f"{ENV_VAR}={DIRECT} is set, but the store {host} cannot be reached "
            f"({'; '.join(reasons)}). Contributing and merging will fail"
        )
    elif way == SERVER and reasons:
        note = SERVER_NOTE.format(reason="; ".join(reasons), host=host)
    return {
        "way": way,
        "setting": LINKS,
        "store": host,
        "store_answers": {k: r is None for k, r in tried.items()},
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
