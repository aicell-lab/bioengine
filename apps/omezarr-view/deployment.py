"""BioEngine app wrapper: serve the OME-Zarr view catalog from a Ray Serve replica.

The view server is an HTTP app — viewers fetch Zarr chunks and image tiles over
plain GET — so this registers it with Hypha as an ASGI service rather than as a
set of RPC methods. Hypha then fronts it at
``{server_url}/{workspace}/apps/{service_id}/``, which is a normal URL a browser,
Vizarr, Neuroglancer or a Python client can use unchanged.

The app source itself is untouched by this: ``create_app`` is the same factory
the standalone server uses.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import bioengine
from hypha_rpc import connect_to_server

logger = bioengine.logger

APP_DIR = Path(__file__).resolve().parent

# How hard to insist the server actually kept the ASGI registration. A register that returns
# while the server keeps nothing is the measured failure (see `_register_and_confirm`), and
# losing that race once is ordinary, so retry briefly before failing the replica.
_REGISTER_ATTEMPTS = 3
_REGISTER_RETRY_SECONDS = 2.0
# A disconnect is not instantaneous server-side, so the active-client refusal is waited out.
_RECONNECT_ATTEMPTS = 3
SERVICE_ID = "omezarr-view"


def _read_pip(name: str) -> List[str]:
    path = APP_DIR / name
    if not path.exists():
        return []
    return [
        line.strip()
        for line in path.read_text().splitlines()
        if line.strip() and not line.startswith("#")
    ]


@bioengine.app(
    num_cpus=2,
    memory_mb=4096,
    pip=_read_pip("requirements.txt"),
    max_ongoing_requests=32,
    autoscaling_config={"min_replicas": 1, "initial_replicas": 1, "max_replicas": 1},
    health_check_period_s=30.0,
    health_check_timeout_s=30.0,
    graceful_shutdown_timeout_s=60.0,
)
class OmeZarrViewApp:
    """Serves the catalog, the OME-Zarr endpoints, tiles and annotations."""

    def __init__(self, datasets_config: Optional[str] = None) -> None:
        # Inside the cluster HYPHA_SERVER_URL is an in-cluster address, which
        # is fine to connect through but must never be advertised: a browser
        # cannot resolve it. The public base is separate and explicit.
        self.server_url = os.environ.get("HYPHA_SERVER_URL", "https://hypha.aicell.io")
        self.public_server = os.environ.get(
            "HYPHA_PUBLIC_URL", "https://hypha.aicell.io"
        )
        # Pinning the client id keeps the served URL stable across redeploys;
        # otherwise every replica gets a random id and the URL changes.
        self.client_id = os.environ.get("OMEZARR_VIEW_CLIENT_ID", "omezarr-view")
        self._token = os.environ.get("HYPHA_TOKEN")
        self._config = datasets_config or str(APP_DIR / "datasets.yaml")
        self._asgi = None
        self.service_url: Optional[str] = None

    @bioengine.async_init
    async def _async_init(self) -> None:
        if not self._token:
            raise RuntimeError(
                "HYPHA_TOKEN is not set. Pass hypha_token= to deploy_app; the "
                "replica needs it to register its own service."
            )
        await self._open_client()
        workspace = self.hypha_client.config.workspace
        client_id = self.hypha_client.config.client_id

        from omezarr_view.server import create_app

        # Hypha serves this behind its own path prefix, so the app has to build
        # its public URLs from that prefix rather than from the request host.
        # Hypha addresses an ASGI service by CLIENT-scoped id, not by the bare
        # service name.
        public_url = (
            f"{self.public_server}/{workspace}/apps/" f"{client_id}:{SERVICE_ID}"
        )
        self._asgi = create_app(self._config, public_url=public_url)

        await self._register_and_confirm(public_url)
        self.service_url = public_url
        logger.info(f"OME-Zarr view app serving at {public_url}")

    async def _open_client(self) -> None:
        """Open a FRESH connection under the pinned client id, replacing any previous one.

        This is the part a retry cannot do without. The server refuses a registration whose
        client entry it has already torn down by LOGGING and RETURNING, and that refusal keys on
        the absence of the client's own ``:built-in`` key -- which re-registering does not
        recreate. So re-registering through the same connection is refused identically, for ever.
        Only a new connection creates a new client entry.

        THE OLD CLIENT IS DISCONNECTED FIRST, and the order is the whole correctness of this
        method. Hypha refuses a second LIVE client under an id that is already connected --
        ``check_client`` pings the existing one and aborts with ``Client already exists and is
        active`` -- so connecting before disconnecting guarantees the refusal, at the first
        attempt, every time. Measured against a real server: with the old order the reconnect
        raised ``ConnectionAbortedError`` immediately and the attempt budget was never reached,
        and because ``async_init`` re-runs from the health check the replica could never
        self-heal.

        Holding the old client as a fallback was the reason for the old order, and it does not
        apply: in the state that brings us here the server is not honouring that client's
        registrations, so keeping it buys nothing and costs the reconnect.
        """
        previous = getattr(self, "hypha_client", None)
        if previous is not None:
            try:
                await previous.disconnect()
            except Exception as exc:  # noqa: BLE001
                # A failed teardown must never mask the registration outcome.
                logger.warning(
                    "could not disconnect the previous Hypha client cleanly: %s: %s",
                    type(exc).__name__,
                    exc,
                )
        self.hypha_client = await self._connect_pinned()

    async def _connect_pinned(self):
        """Connect under the pinned id, tolerating a server that still sees the old client.

        Disconnecting is not instantaneous server-side: the id can still be held when the new
        connection is attempted, and that is answered with ``Client already exists and is
        active`` rather than a retryable error. So the active-client refusal specifically is
        waited out; anything else propagates.

        DEFENSIVE, and deliberately so: against a real server the disconnect-then-connect pair
        was admitted on the first attempt every time, so this wait has never been observed to
        fire and no test pins it. It is kept because the alternative failure -- a replica that
        cannot re-register under its own pinned id -- is the outage this whole module exists to
        prevent, and one extra attempt costs a single handshake.
        """
        last: Optional[BaseException] = None
        for attempt in range(1, _RECONNECT_ATTEMPTS + 1):
            try:
                return await connect_to_server(
                    {
                        "server_url": self.server_url,
                        "token": self._token,
                        "client_id": self.client_id,
                    }
                )
            except Exception as exc:  # noqa: BLE001
                # One refusal is retryable; every other error propagates.
                if "already exists and is active" not in str(exc).lower():
                    raise
                last = exc
                logger.warning(
                    "the server still holds client %r as active (attempt %d/%d); waiting for "
                    "it to drop before reconnecting.",
                    self.client_id,
                    attempt,
                    _RECONNECT_ATTEMPTS,
                )
                if attempt < _RECONNECT_ATTEMPTS:
                    await asyncio.sleep(_REGISTER_RETRY_SECONDS)
        raise RuntimeError(
            f"could not reconnect as client {self.client_id!r}: the server reports it still "
            f"active after {_RECONNECT_ATTEMPTS} attempts. Last error: {last}"
        )

    @staticmethod
    def _reads_as_absent(exc: BaseException) -> bool:
        """Is this exception the server saying the service is NOT THERE?

        ``get_service`` raises for an absent service, so absence and failure arrive the same way
        and have to be told apart: absence justifies reconnecting and re-registering, while a
        transport failure means ``cannot tell`` and must not trigger either.
        """
        text = f"{type(exc).__name__}: {exc}".lower()
        return "service not found" in text or "keyerror" in text

    async def _confirm_registered(self) -> Tuple[bool, bool, Optional[str]]:
        """Ask the SERVER what it holds. -> (present, reads_as_absent, note).

        The query is CLIENT-SCOPED, and that is the whole point. A bare service id expands to
        ``<workspace>/*:<name>@*``, i.e. ANY client's service of that name -- and the worker's
        proxy registers ``<proxy-client>:omezarr-view`` in this same workspace. So a bare
        read-back finds the proxy's service and reports success in exactly the state this guard
        exists for, and once BOTH are present it matches two keys and asserts
        ``Multiple services found``, failing the healthy case. Neither is a thing this method may
        do.
        """
        scoped = f"{self.hypha_client.config.client_id}:{SERVICE_ID}"
        try:
            found = await self.hypha_client.get_service(scoped)
        except Exception as exc:  # noqa: BLE001 - classified, not swallowed
            return False, self._reads_as_absent(exc), f"{type(exc).__name__}: {exc}"
        return found is not None, False, None

    async def _register_once(self) -> None:
        """Register the ASGI service, treating ``already exists`` as NOT an error.

        That error is raised by the CLIENT, out of its own local service table, before the server
        is contacted -- so it is evidence that this process already registered the id, and no
        evidence at all about what the server holds. Client and server disagreeing is the whole
        defect this method exists for, so the error must not be read as success; it is simply not
        a reason to fail. The read-back that follows is the only authority. Every other error
        propagates.
        """
        try:
            await self.hypha_client.register_service(
                {
                    "id": SERVICE_ID,
                    "name": "OME-Zarr view",
                    "description": "Serves existing image files as lazy OME-Zarr views",
                    "type": "asgi",
                    "config": {"visibility": "public", "require_context": False},
                    "serve": self._serve,
                }
            )
        except Exception as exc:  # noqa: BLE001 - one specific message is not a failure
            if "already exists" in str(exc).lower():
                logger.info(
                    "register_service reports %r already exists; the read-back decides.",
                    SERVICE_ID,
                )
                return
            raise

    async def _register_and_confirm(self, public_url: str) -> None:
        """Register the ASGI service and CONFIRM the server kept it.

        ``register_service`` returning is not evidence the service exists. Measured on this app on
        2026-11-30: the call returned, the caller logged "serving at <url>", and the workspace held
        nothing under the pinned client id -- every HTTP path 404'd with "Service not found" for
        hours while Ray Serve reported the application RUNNING. A register against a client the
        server has already torn down is answered with a log line and a plain return, not an error,
        so a caller judging success by the absence of an exception cannot tell "registered" from
        "silently dropped".

        The client id here is PINNED, which is what exposes this app to it: a replica inherits the
        previous replica's client identity, so a teardown keyed on that id can delete the keys this
        replica just wrote. Every other app in this repository lets the server assign a fresh id
        per connection and cannot reach the state.

        So the registration is read back, CLIENT-SCOPED, and on a confirmed absence the client is
        RECONNECTED before trying again -- retrying through the same connection is refused
        identically however many times it is repeated. A reading that merely fails is treated as
        "cannot tell" and only the read is retried: reconnecting on a transient error would churn
        connections under the very identity whose collision is the suspected trigger.
        """
        note: Optional[str] = None
        for attempt in range(1, _REGISTER_ATTEMPTS + 1):
            await self._register_once()
            present, reads_absent, note = await self._confirm_registered()
            if present:
                if attempt > 1:
                    logger.warning(
                        "ASGI service for %r was confirmed only on attempt %d; an earlier "
                        "register returned without the server keeping the service.",
                        SERVICE_ID,
                        attempt,
                    )
                return
            logger.warning(
                "register_service for %r returned but the server does not hold it under %r "
                "(attempt %d/%d, %s). %s",
                SERVICE_ID,
                self.hypha_client.config.client_id,
                attempt,
                _REGISTER_ATTEMPTS,
                "absent" if reads_absent else "could not tell",
                note or "get_service returned nothing.",
            )
            if attempt < _REGISTER_ATTEMPTS:
                if reads_absent:
                    # Confirmed absent under our own client id: the client entry is the suspect,
                    # and only a new connection recreates it.
                    await self._open_client()
                await asyncio.sleep(_REGISTER_RETRY_SECONDS)

        raise RuntimeError(
            f"Registered the ASGI service {SERVICE_ID!r} {_REGISTER_ATTEMPTS} times, "
            f"reconnecting on each confirmed absence, and the server does not hold it under "
            f"client {self.hypha_client.config.client_id!r}; {public_url} would 404 while this "
            f"replica reported healthy. Last confirmation result: "
            f"{note or 'get_service returned nothing.'}"
        )

    async def _serve(self, args: Dict[str, Any]) -> None:
        """Bridge Hypha's ASGI transport to the FastAPI app."""
        await self._asgi(args["scope"], args["receive"], args["send"])

    @bioengine.method()
    async def get_service_url(self) -> Dict[str, Any]:
        """Where the view catalog is reachable, for clients that only speak RPC."""
        return {
            "service_url": self.service_url,
            "catalog": self.service_url,
            "datasets_api": f"{self.service_url}/api/datasets",
            "note": "zarr endpoints are at {service_url}/zarr/{dataset_id}",
        }

    @bioengine.health_check
    async def _health(self) -> Dict[str, Any]:
        return {"status": "ok" if self._asgi is not None else "starting"}
