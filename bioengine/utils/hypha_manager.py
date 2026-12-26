"""Keep a Hypha client usable after the server has been restarted.

A restarted Hypha server has a new workspace manager with a new id. The client library
connects again by itself, but the object that ``connect_to_server`` returned goes on
calling the old manager, and those calls time out for as long as the client lives. The
library means to correct them, but in 0.21.40 it finds no method that it can correct.

It does announce each new connection, with a manager it has just fetched. So the methods
of that one take the place of the old ones.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Dict, Optional

if TYPE_CHECKING:
    from hypha_rpc.rpc import RemoteService

logger = logging.getLogger(__name__)

# On the RPC object of a client: the id of the manager that its calls go to.
_FOLLOWED = "_bioengine_followed_manager"


def follow_manager(server: "RemoteService") -> None:
    """Let the calls of a client go to the manager of each new connection.

    Call it once after ``connect_to_server``. Another call does nothing.
    """
    rpc = getattr(server, "rpc", None)
    if rpc is None or hasattr(rpc, _FOLLOWED):
        return
    setattr(rpc, _FOLLOWED, _manager_of_the_connection(rpc))

    def use(event: Dict[str, Any]) -> None:
        fresh = event["manager"]
        for name, method in fresh.items():
            # The client replaces some methods by local ones, which stay.
            if hasattr(server.get(name), "__rpc_object__"):
                server[name] = method

        async def get_service(query, config=None, **kwargs):
            return await fresh.get_service(query, config={**(config or {}), **kwargs})

        # Local too, but it holds on to the remote one of the old manager.
        get_service.__schema__ = getattr(server["get_service"], "__schema__", None)
        server["get_service"] = get_service
        setattr(rpc, _FOLLOWED, _manager_of_the_connection(rpc))
        logger.info("The calls of this Hypha client go to the new manager now.")

    rpc.on("manager_refreshed", use)


def calls_an_old_manager(server: "RemoteService") -> bool:
    """Whether the live connection has another manager than the calls. False if unknown."""
    rpc = getattr(server, "rpc", None)
    followed = getattr(rpc, _FOLLOWED, None)
    current = _manager_of_the_connection(rpc)
    return None not in (followed, current) and followed != current


def _manager_of_the_connection(rpc: Any) -> Optional[str]:
    return getattr(getattr(rpc, "_connection", None), "manager_id", None)
