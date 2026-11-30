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
from typing import Any, Dict, List, Optional

import bioengine
from hypha_rpc import connect_to_server

logger = bioengine.logger

APP_DIR = Path(__file__).resolve().parent

# How hard to insist the server actually kept the ASGI registration. A register that returns
# while the server keeps nothing is the measured failure (see `_register_and_confirm`), and
# losing that race once is ordinary, so retry briefly before failing the replica.
_REGISTER_ATTEMPTS = 3
_REGISTER_RETRY_SECONDS = 2.0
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
        self.hypha_client = await connect_to_server(
            {
                "server_url": self.server_url,
                "token": self._token,
                "client_id": self.client_id,
            }
        )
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

    async def _register_and_confirm(self, public_url: str) -> None:
        """Register the ASGI service and CONFIRM the server kept it.

        `register_service` returning is not evidence the service exists. Measured on this app on
        2026-11-30: the call returned, this method's caller logged "serving at <url>", and the
        workspace held no service at all under the client id — every HTTP path 404'd with
        "Service not found" for hours while Ray Serve reported the application RUNNING. A
        register against a client the server has already torn down is answered by a log line and
        a plain return on the server side, not by an error, so a caller that judges success by
        the absence of an exception cannot tell "registered" from "silently dropped".

        The client id here is PINNED (see `self.client_id`), which is what exposes this app to it:
        a replica inherits the previous replica's client identity, so a teardown keyed on that id
        can delete the keys this replica just wrote. Every other app in this repository lets the
        server assign a fresh id per connection and cannot reach the state.

        So the registration is read back. A missing service raises, which fails `async_init` and
        leaves the replica unhealthy -- loud and retried, instead of a healthy replica serving
        nothing. Retried a few times first, because losing the race once is the expected failure
        and re-registering is cheap.
        """
        last_seen: Optional[str] = None
        for attempt in range(1, _REGISTER_ATTEMPTS + 1):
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
            # Ask the SERVER what it holds, rather than trusting the call that just returned.
            try:
                found = await self.hypha_client.get_service(SERVICE_ID)
            except (
                Exception
            ) as exc:  # noqa: BLE001 - any failure here means "cannot confirm"
                last_seen = f"{type(exc).__name__}: {exc}"
                found = None
            if found is not None:
                if attempt > 1:
                    logger.warning(
                        "ASGI service for %r was confirmed only on attempt %d; the earlier "
                        "register(s) returned without the server keeping the service.",
                        SERVICE_ID,
                        attempt,
                    )
                return
            logger.warning(
                "register_service for %r returned but the server does not hold it "
                "(attempt %d/%d). %s",
                SERVICE_ID,
                attempt,
                _REGISTER_ATTEMPTS,
                last_seen or "get_service returned nothing.",
            )
            await asyncio.sleep(_REGISTER_RETRY_SECONDS)

        raise RuntimeError(
            f"Registered the ASGI service {SERVICE_ID!r} {_REGISTER_ATTEMPTS} times and the "
            f"server does not hold it, so {public_url} would 404 while this replica reported "
            f"healthy. Last confirmation error: {last_seen or 'get_service returned nothing.'}"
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
