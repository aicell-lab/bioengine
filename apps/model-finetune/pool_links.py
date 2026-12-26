"""Links to the weights of a shared pool: through the Hypha server, or straight to its
object store.

A contribution is one file of about 1.2 GB. Through the server it passes the server's
memory, and one upload of that size has ended at its gateway with a timeout. Hypha can
sign a link to the store behind it instead (``use_proxy=False``). The files stay where
they are; only their way changes. The small index and metadata files always go through
the server.

A signed link IS the access to the file. It must not reach a log, a run record or an
error message: :func:`redact` before any text leaves, :data:`LINKS` for the setting.
"""

import os
from typing import Any, Dict, Optional, Tuple
from urllib.parse import urlsplit

ENV_VAR = "MODEL_FINETUNE_POOL_LINKS"
SERVER, DIRECT = "server", "direct"
#: Its links can point to itself, whatever was asked for.
HYPHA = "hypha.aicell.io"


def parse(raw: Optional[str]) -> Tuple[str, Optional[str]]:
    """The setting: the way, and the only host a direct link may have if one is named
    (``direct:<host>``). A misspelt value fails the deployment rather than sending the
    weights a way nobody asked for."""
    value = (raw or "").strip().lower() or SERVER
    way, _, host = value.partition(":")
    if way not in (SERVER, DIRECT) or (host and way == SERVER) or value.endswith(":"):
        raise ValueError(
            f"{ENV_VAR} must be '{SERVER}', '{DIRECT}' or '{DIRECT}:<host of the "
            f"store>', got {raw!r}"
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
    return PoolLinkFailed(message)


def _way() -> Dict[str, Any]:
    # Nothing is passed by default: the released behaviour, whatever Hypha's default is.
    return {"use_proxy": False} if LINKS == DIRECT else {}


def _checked(link: str) -> str:
    """*link*, if it goes where the setting says. A direct link to the Hypha server would
    send the weights through its memory, which is what the setting is there to avoid."""
    host = urlsplit(link).netloc.lower()
    if LINKS == DIRECT and (host != STORE if STORE else host == HYPHA):
        raise PoolLinkFailed(
            f"the weights were not sent or fetched: {ENV_VAR} asks for a link straight "
            f"to the store{' ' + STORE if STORE else ''}, and Hypha gave one to {host}"
        )
    return link


async def get(am, artifact_id: str, path: str) -> str:
    return _checked(await am.get_file(artifact_id, file_path=path, **_way()))


async def put(am, artifact_id: str, path: str) -> str:
    return _checked(await am.put_file(artifact_id, file_path=path, **_way()))


#: session id -> the link its starting weights come from. In memory only: the record of
#: the run names the pool and the version instead.
KEPT: Dict[str, str] = {}


def keep(session_id: str, link: str) -> None:
    KEPT[session_id] = link


def take(session_id: str) -> Optional[str]:
    """The link of a run, once."""
    return KEPT.pop(session_id, None)
