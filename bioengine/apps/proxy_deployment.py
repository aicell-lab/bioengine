from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import os
import threading
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, Callable, Dict, List, Optional, Tuple

import ray
from pydantic import Field
from ray.exceptions import GetTimeoutError, RayActorError, RayTaskError
from ray.serve import deployment, get_replica_context
from ray.serve.handle import DeploymentHandle

from bioengine._app.mixin import PROXY_TOKEN_KEY
from bioengine.apps.usage_ledger import (
    UsageLedger,
    classify_caller,
    ledger_dir_for_app,
    read_usage,
)
from bioengine.utils.hypha_manager import calls_an_old_manager, follow_manager
from bioengine.utils.registration_verdict import (
    RegistrationVerdict,
    is_definitive_absence,
    verify_registration,
)

# The Ray Serve controller imports this module to register the
# deployment, but runs in the base Python env Ray was started with —
# which may not have hypha_rpc. Replicas re-import in their own venv
# (runtime_env.pip) where hypha_rpc is available; the no-op fallbacks
# below let the module load on the controller without exercising any
# of the deferred symbols.
try:
    from hypha_rpc import connect_to_server, register_rtc_service
    from hypha_rpc.rpc import RemoteService
    from hypha_rpc.utils.schema import schema_function, schema_method
except ImportError:
    connect_to_server = None
    register_rtc_service = None
    RemoteService = None  # only referenced in PEP 563 string annotations

    def schema_function(*args, **kwargs):
        func = kwargs.get("func") or (args[0] if args and callable(args[0]) else None)
        if func is not None:
            return func
        return lambda fn: fn

    def schema_method(fn):
        return fn


logger = logging.getLogger("ray.serve")

# Hypha connection upkeep runs in a background task:
# a slow or restarting Hypha server is a *server* problem and must not
# condemn a Ray replica. The loop wakes on this interval to notice a lost
# connection quickly, but only spends a Hypha round trip every
# _REACHABILITY_PROBE_INTERVAL_S.
_MAINTENANCE_TICK_S = 5
# hypha-rpc keeps the websocket alive itself (ping_interval=20s) and
# re-registers our services on every reconnect, so this probe exists only to
# catch the one case the library cannot signal: Hypha has dropped our
# registration while our socket stays open, so nothing here ever notices.
# Rare, so it is cheap to look for slowly.
_REACHABILITY_PROBE_INTERVAL_S = 60
# The probe's OWN bound, rather than hypha_rpc's 30 s default method_timeout,
# which it used to inherit silently. Sized at one maintenance tick and not more:
# _maintenance_tick flushes the usage ledger FIRST and runs behind the sibling
# gate, so a blocking probe stalls both for its whole duration — at the
# inherited 30 s that is six ticks of the "counts taken before a sibling dropped
# out must still reach disk" guarantee. A healthy server answers this probe in
# ~0.0 s (measured 2026-11-27 against the hypha-server production image with
# hypha_rpc 0.21.40), so 5 s is effectively unbounded for the case we care about,
# and a server slower than that is by definition the SLOW case below — which is
# now handled without touching the connection, so classifying it early is safe.
_PROBE_TIMEOUT_S = 5.0
# How many in-place re-assert attempts may fail before we stop insisting the
# connection is usable and fall back to a full rebuild. The in-place repair
# assumes the transport is fine and only the registration was lost; if that
# assumption is wrong there is no other path back, because the rebuild branch
# is reached through _connection_lost, which a failure does not set by itself.
# Three attempts at _REREGISTER_BACKOFF_S apart is ~90 s of insisting. If the
# server answers right after the register that it has no such service, it has
# removed this client, and the rebuild follows at once.
_INPLACE_FAILURES_BEFORE_REBUILD = 3

# How many CONSECUTIVE unanswered verifies before the in-place path gives up.
# Deliberately looser than _INPLACE_FAILURES_BEFORE_REBUILD: a verify that times
# out says nothing about the registration, so it must not be counted as a failed
# re-assert -- that is the probe's own rule, and counting it here would reinstate
# exactly the teardown that rule removed. But a verify that NEVER answers while
# the service is believed absent is its own stuck state, so the path cannot
# insist for ever either.
_VERIFY_TIMEOUTS_BEFORE_REBUILD = 6
# Backoff between re-registration attempts, so a Hypha outage costs a retry per
# interval rather than a reconnect storm. It is NOT what clears a stale client:
# Hypha's check_client pings the existing client and reaps it on the spot if it
# doesn't answer, so 'Client already exists and is active' means the old client
# is genuinely still alive and no amount of backoff will clear it.
_REREGISTER_BACKOFF_S = 30

#: How long a new replica waits until the worker has made a token for it.
_PROXY_TOKEN_WAIT_S = 60
# Ceiling on a usage-shard write. The maintenance loop flushes before it does
# anything else, so a wedged PVC must cost it two tick periods, not the rest of
# the replica's life.
_USAGE_FLUSH_TIMEOUT_S = 10
# How long a dropped socket is left to hypha-rpc before we probe it. The
# library reconnects and re-registers on its own; rebuilding our client while
# it is mid-reconnect abandons the connection it is repairing and starts a
# rebuild storm, so a drop only brings the next probe forward.
_RECONNECT_GRACE_S = 30
# How long the Serve controller gets to answer a status read before the read is
# treated as wedged. A local controller call normally takes milliseconds, so
# this is not a latency tolerance — it is the line past which "still running"
# stops being a slow answer and starts being no answer. Comfortably longer than
# the three consecutive failed checks (~2 x health_check_period_s) it takes
# Serve to condemn today, so a replica that is merely slow is never caught by
# it.
_SIBLING_READ_DEADLINE_S = 60.0

# How often the off-loop watchdog re-reads the two unrecoverable conditions.
# Both are latched or timestamped state rather than a probe, so this only
# bounds how long an already-doomed replica lingers.
_LIVENESS_WATCHDOG_TICK_S = 2.0

# Hypha reports a workspace we may not use as a plain exception with no
# error code, from two different call sites in hypha_rpc. The message is the
# only discriminator available at this boundary.
_PERMANENT_ERROR_MARKERS = ("wrong workspace",)


class _PermanentRegistrationError(RuntimeError):
    """Registration failed for a reason no amount of retrying will fix."""


# Zero replicas is the correct idle state under ``min_replicas: 0``, so a replica
# count alone cannot tell a crash from a deliberate scale-down. UPSCALING is the
# state a scaled-to-zero deployment enters when a request wakes it; deregistering
# there would remove the service during the very wake-up it is meant to allow.
_SERVICEABLE_AT_ZERO_REPLICAS = ("HEALTHY", "UPSCALING", "DOWNSCALING")


def _fetch_proxy_token(proxy_actor_handle: Any, application_id: str) -> str:
    """The token with which this proxy connects to Hypha.

    From the BioEngineProxyActor, so that a replica which starts later gets a valid one.
    If Ray has restarted that actor, it has no token until the worker has put a new one
    there, which it does while it monitors its applications.
    """
    if proxy_actor_handle is None:
        raise RuntimeError(
            f"The proxy of '{application_id}' cannot get its token for Hypha: there is "
            "no BioEngineProxyActor."
        )
    deadline = time.monotonic() + _PROXY_TOKEN_WAIT_S
    while True:
        why = None
        try:
            stored = ray.get(
                proxy_actor_handle.get_app_secret_env_vars.remote(
                    application_id=application_id
                ),
                timeout=30,
            )
            if stored.get(PROXY_TOKEN_KEY):
                return stored[PROXY_TOKEN_KEY]
        except (RayActorError, GetTimeoutError) as exc:
            why = exc  # Ray may be restarting the actor.
        if time.monotonic() > deadline:
            raise RuntimeError(
                f"The BioEngineProxyActor has no token for the proxy of "
                f"'{application_id}'. A worker that knows this application makes a new "
                "one within a minute. If no such worker runs, deploy it again."
            ) from why
        time.sleep(2)


def _issued_at(token: str, otherwise: float) -> float:
    """When a token says it was issued, read without checking its signature."""
    try:
        payload = token.split(".")[1]
        claims = base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4))
        return float(json.loads(claims)["iat"])
    except (IndexError, KeyError, TypeError, ValueError):
        return otherwise


def _is_serviceable(running: int, status: str) -> bool:
    """Whether a sibling deployment can serve a request, now or after an upscale."""
    return running > 0 or status in _SERVICEABLE_AT_ZERO_REPLICAS


# ``ray_actor_options`` is intentionally minimal here. The proxy needs a
# ``runtime_env.pip`` list (aiortc, httpx, hypha-rpc, pydantic + their pins
# from ``[worker]``), but computing it requires ``importlib.metadata`` to
# find bioengine's dist-info — which exists on the worker pod but NOT on
# the Ray actor pod, where bioengine ships as raw source via
# ``runtime_env.py_modules``. Evaluating that call at module import time
# crashed the actor with ``PackageNotFoundError: No package metadata was
# found for bioengine``. The memory reservation, runtime_env.pip, and
# runtime_env.py_modules are assembled on the worker in
# :func:`bioengine._app.bootstrap.build_and_run_application` and applied
# via ``ProxyDeployment.options(ray_actor_options=…)`` at bind time, so
# this module stays importable in any environment.
@deployment(
    # Fixed at one replica. ProxyDeployment is a 0-CPU Hypha bridge — actual
    # compute scaling lives in the inner deployments. Concurrency is bounded
    # by the in-actor semaphore sized by the per-app max_ongoing_requests
    # parameter; WebSocket and WebRTC calls both go through it.
    num_replicas=1,
    max_ongoing_requests=10,
    health_check_period_s=10,
    health_check_timeout_s=5,
    # ``num_cpus`` must be set explicitly: omitting ``ray_actor_options`` lets
    # Ray Serve's decorator backfill ``{"num_cpus": 1}``, which then shadows
    # any 0-default set later in bootstrap and reserves 1 CPU per proxy.
    ray_actor_options={"num_cpus": 0},
)
class ProxyDeployment:
    """
    A Ray Serve deployment that acts as a proxy for BioEngine applications.

    This deployment bridges BioEngine applications running in Ray Serve with external
    clients by registering both WebSocket and WebRTC services with the Hypha server.
    It enables efficient data handling through direct peer-to-peer WebRTC connections
    while also supporting standard RPC communication over WebSocket.

    Key Features:
    - Service discovery through Hypha registration
    - User authentication and authorization
    - Health monitoring for Ray Serve
    - Request load management and throttling
    - Dual connection support (WebSocket + WebRTC)

    Connection Types:

    1. WebSocket Connections
       - Standard RPC communication for broad compatibility
       - Always available when deployment is healthy
       - Registered using the application ID as service ID
       - All method calls routed through proxy functions

    2. WebRTC Connections
       - Direct peer-to-peer connections for high-performance data transfer
       - Optional feature - deployment works without it
       - Registered as "{application_id}-rtc" service
       - Uses custom ICE servers when available
       - Bypasses server for direct client communication

    Architecture:
    External Clients → Hypha Server → ProxyDeployment → BioEngine Application
                                           (Ray Cluster)             (Ray Cluster)
    """

    # Admission defaults at CLASS level, not only in __init__, so an instance built without
    # running the constructor still has a working admission path — the test doubles construct via
    # __new__, and an AttributeError raised from inside the request path would surface as a failed
    # call rather than as a missing attribute. The values chosen are the pre-queue behaviour:
    # zero queue depth means refuse as soon as the semaphore is full, and no timeout means wait
    # indefinitely. So a half-built instance degrades to what this file did before, never to
    # something new. The constructor overwrites both.
    max_queued_requests = 0
    request_timeout_s = None
    _queued_requests = 0

    def __init__(
        self,
        application_id: str,
        application_name: str,
        application_description: str,
        app_data: Dict[str, Any],
        entry_deployment_handle: DeploymentHandle,
        method_schemas: List[Dict[str, Any]],
        max_ongoing_requests: int,
        server_url: str,
        workspace: str,
        # Required, not defaulted. A default would have to be a zero TTL, which
        # disables renewal — so a caller that forgot to pass these would get a
        # proxy that looks fine and expires unseen, which is the bug.
        proxy_service_token_issued_at: float,
        proxy_service_token_ttl_seconds: float,
        worker_client_id: str,
        authorized_users: Dict[str, List[str]],
        proxy_actor_name: str,
        debug: bool,
        ice_servers: Optional[List[Dict[str, Any]]] = None,
        max_queued_requests: Optional[int] = None,
        request_timeout_s: Optional[float] = 600.0,
    ):
        """
        Initialize the BioEngine proxy deployment.

        Sets up the deployment state and prepares for service registration with the Hypha server.
        The deployment will automatically register WebSocket and WebRTC services when health
        checks are performed.

        Args:
            application_id: Unique identifier for the BioEngine application. Used as the
                          primary service ID in Hypha. Must be unique within the workspace.

            application_name: Human-readable name displayed in service discovery interfaces.

            application_description: Detailed description of the application's functionality
                                   for documentation and service catalogs.

            entry_deployment_handle: Ray Serve handle to the actual BioEngine application.
                                   All method calls are forwarded to this deployment.

            method_schemas: JSON schema definitions for application methods. Each schema
                          needs 'name', 'description', and 'parameters' fields for
                          automatic proxy function generation.

            server_url: Hypha server endpoint URL. Usually 'https://hypha.aicell.io'
                       for production or custom server for development.

            workspace: Hypha workspace identifier for service organization. Can be None
                      for default workspace. Used for multi-tenancy.

            worker_client_id: Client ID of the worker that created this deployment.

            authorized_users: Per-method access control dictionary. Keys are method names
                            or "*" (applies to all methods). Values are lists of user IDs
                            or emails allowed to call that method; use ["*"] for public
                            access. Method-specific entries take precedence over "*".
                            Example: {"*": ["admin@lab.edu"], "run": ["*"]}

            proxy_actor_name: Actor name of the BioEngineProxyActor for replica registration.
            debug: Set to true to enable debug logging.
            ice_servers: Optional list of ICE server configurations to use for WebRTC
                        connections. If provided, these are used instead of fetching from
                        the default URL. Example:
                        [{"urls": "stun:stun.example.com:19302"},
                         {"urls": "turn:turn.example.com:3478", "username": "u", "credential": "p"}]
        """
        logger.setLevel("DEBUG" if debug else "INFO")
        logger.info(
            f"🚀 Initializing {self.__class__.__name__} for application: '{application_id}'"
        )
        logger.info(f"🔗 Server URL: {server_url}")
        logger.info(f"🏢 Workspace: '{workspace}'")
        logger.info(f"👥 Authorized users: {authorized_users}")
        logger.info(f"⚙️ Max ongoing requests: {max_ongoing_requests}")

        # Register this serve replica with the BioEngineProxyActor for tracking
        proxy_actor_handle = None
        replica_id = None

        try:
            proxy_actor_handle = ray.get_actor(
                name=proxy_actor_name, namespace="bioengine"
            )
            logger.info(
                f"✅ Successfully retrieved BioEngineProxyActor '{proxy_actor_name}'"
            )
        except ValueError as e:
            logger.error(f"❌ BioEngineProxyActor '{proxy_actor_name}' not found: {e}")
        except Exception as e:
            logger.error(
                f"❌ Unexpected error getting BioEngineProxyActor '{proxy_actor_name}': {e}",
                exc_info=True,
            )

        if proxy_actor_handle:
            try:
                replica_context = get_replica_context()
                deployment_name = replica_context.deployment
                replica_id = replica_context.replica_tag

                # Get timezone at replica level
                replica_timezone = time.strftime("%Z")

                logger.debug(
                    f"Retrieved replica context: tag={replica_id}, "
                    f"deployment={replica_context.deployment}, "
                    f"app={replica_context.app_name}, "
                    f"timezone={replica_timezone}"
                )

                proxy_actor_handle.register_serve_replica.remote(
                    application_id=application_id,
                    deployment_name=deployment_name,
                    replica_id=replica_id,
                    timezone=replica_timezone,
                )
                logger.info(
                    f"✅ Registered replica '{replica_id}' with BioEngineProxyActor."
                )
            except ValueError as e:
                logger.error(f"❌ Invalid replica registration parameters: {e}")
            except Exception as e:
                logger.error(
                    f"❌ Unable to register replica with BioEngineProxyActor: {e}",
                    exc_info=True,
                )

        self._proxy_actor_handle = proxy_actor_handle
        self._replica_id = replica_id

        # BioEngine application metadata
        self.application_id = application_id
        self.application_name = application_name
        self.application_description = application_description
        self.app_data = app_data
        self.entry_deployment_handle = entry_deployment_handle
        self.method_schemas = method_schemas
        self.max_ongoing_requests = max_ongoing_requests
        self.authorized_users = authorized_users

        # Hypha server connection parameters
        self.server_url = server_url
        self.workspace = workspace
        self.proxy_service_token = _fetch_proxy_token(
            proxy_actor_handle, application_id
        )
        # The token may be newer than the deployment.
        self._token_issued_at = _issued_at(
            self.proxy_service_token, float(proxy_service_token_issued_at)
        )
        self._token_ttl_seconds = float(proxy_service_token_ttl_seconds)

        # Deterministic client_id derived from the application_id — stable across
        # replica restarts so consumers holding a service handle auto-route to
        # the new replica once it registers under the same client_id. Using a
        # hash (not the raw application_id) keeps the segment fixed-length and
        # immune to whatever characters a user picks for the application_id.
        app_hash = hashlib.sha1(application_id.encode("utf-8")).hexdigest()[:8]
        self.client_id = f"{worker_client_id}-{app_hash}"

        # App-serviceable gate: the proxy registers its Hypha service only once
        # every sibling deployment (all deployments in this app but the proxy
        # itself) is serviceable, read out-of-band from the Serve controller so
        # a saturated app never blocks or fails the check.
        self.entry_deployment_ready = False
        self._own_deployment_name: Optional[str] = None
        # Per-sibling "seen serviceable at least once" latch, so a slow initial
        # start doesn't deregister a not-yet-ready app.
        self._dep_seen_ready: Dict[str, bool] = {}
        # Single-in-flight guard for the controller read, plus enough state to
        # tell a wedged read from a starved event loop. Ray never cancels an
        # abandoned health check, so without this a wedged serve.status() parks
        # one thread of the 5-slot user-code executor per probe period.
        self._sibling_read_started_at: Optional[float] = None
        self._sibling_read_job_running = False

        # Custom ICE servers for WebRTC (None means fetch from default URL)
        self.ice_servers = ice_servers

        # Service state
        self.server: RemoteService = None
        self.websocket_service_id: str = None
        self.mcp_service_id: str = None
        self.rtc_service_id: str = None
        self.service_semaphore = asyncio.Semaphore(self.max_ongoing_requests)
        # Queue depth defaults to the concurrency cap rather than to a constant, so an app that
        # declares a big cap gets a proportionate queue and a small one does not get a backlog
        # many times its own size.
        self.max_queued_requests = (
            self.max_ongoing_requests
            if max_queued_requests is None
            else max_queued_requests
        )
        self.request_timeout_s = request_timeout_s
        self._queued_requests = 0

        # Hypha connection upkeep — owned by the background maintenance task.
        # ``_connection_lost`` requests a full CLIENT rebuild (reconnect);
        # ``_registration_absent`` requests only a re-assert of the services on
        # the connection we already hold, which is the weaker and far commoner
        # remedy — see _maintenance_tick for why conflating the two cost a
        # 22-minute outage. ``_registration_failure`` holds a permanent
        # config/permission error for _liveness_watchdog to act on.
        self._maintenance_task: Optional[asyncio.Task] = None
        self._liveness_thread: Optional[threading.Thread] = None
        self._connection_lost = False
        self._registration_absent = False
        # Counted, not just logged: the probe's "is it gone" test matches a
        # server-side message format, so if that format ever changes this
        # degrades to "never re-registers after a real eviction" — an
        # availability loss that is otherwise SILENT. Exposed through
        # get_usage_stats so an operator can see it without the replica log.
        self._probe_timeouts = 0
        self._probe_timeouts_consecutive = 0
        self._inplace_failures = 0
        self._verify_timeouts = 0
        self._registration_failure: Optional[BaseException] = None
        self._probe_due_at = 0.0
        self._next_register_at = 0.0

        # WebRTC peer connection tracking
        self._active_peer_connections: Dict[str, Dict[str, Any]] = {}

        # WebRTC ICE rotation state — populated by _register_services.
        # hypha_rpc.register_rtc_service captures our rtc_config dict by
        # reference inside its offer callback, so mutating
        # ``self._rtc_config["ice_servers"]`` here is picked up by every
        # subsequent WebRTC connection request without re-registering the
        # RTC service. See _refresh_ice_if_expiring for the refresh logic.
        self._rtc_config: Optional[Dict[str, Any]] = None
        self._ice_expires_at: Optional[float] = None

        # Lock for service registration
        self._registration_lock = asyncio.Lock()

        self._usage_flush_lock = asyncio.Lock()
        self._usage_ledger = self._open_usage_ledger(replica_id)

        # No Hypha service exists until _register_services succeeds, so open the
        # worker-visible record as unregistered rather than leaving it unknown.
        self._claim_service_registration()

        self._start_background_workers()

    def _start_background_workers(self) -> None:
        """Start the maintenance loop, which in turn starts the watchdog.

        ``check_health`` used to do this. Serve runs the constructor on the
        user-code event loop, so the task can be created here.
        """
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return
        self._ensure_maintenance_task()

    def _claim_service_registration(self) -> None:
        """Take over the app's registration record for this replica.

        A tagged ``False`` report would be dropped whenever the record still
        belongs to a predecessor — the state a replica that was SIGKILLed or
        lost with its node leaves behind, since Ray never ran its ``__del__``.
        Claiming is unconditional because only a starting replica can claim.

        Fire-and-forget for the same reason as ``_report_service_registration``.
        """
        handle = getattr(self, "_proxy_actor_handle", None)
        if handle is None:
            return
        try:
            handle.claim_service_registration.remote(
                application_id=self.application_id,
                replica_id=self._replica_id,
            )
        except Exception as e:
            logger.warning(
                f"⚠️ Could not claim the service registration record for "
                f"'{self.application_id}': {e}"
            )

    def _report_service_registration(self, registered: bool) -> None:
        """Tell the proxy actor whether our Hypha services exist right now.

        Tagged with our replica id so the actor can drop a departing replica's
        deregistration that lands after its successor has already registered.

        Fire-and-forget: the worker reads this to decide whether to advertise
        this app's service address, and a failed report must never affect the
        replica. Reachable from ``__del__`` after a part-built ``__init__``,
        hence the tolerant attribute read.
        """
        handle = getattr(self, "_proxy_actor_handle", None)
        if handle is None:
            return
        try:
            handle.report_service_registration.remote(
                application_id=self.application_id,
                registered=registered,
                replica_id=self._replica_id,
                # The deploy-time issue time is the only one the worker has,
                # and renewal makes it wrong — a renewed app would read as
                # nearly expired and page a watcher that is working correctly.
                token_issued_at=getattr(self, "_token_issued_at", None),
            )
        except Exception as e:
            logger.warning(
                f"⚠️ Could not report service registration state for "
                f"'{self.application_id}': {e}"
            )

    async def get_app_data(self) -> Dict[str, Any]:
        """Return non-secret application metadata used for worker recovery."""
        return self.app_data

    async def request_reregistration(self, reason: str = "") -> Dict[str, Any]:
        """Rebuild the Hypha client and register again, at the worker's request.

        Called by the worker (through the Serve handle, never over Hypha) once
        Hypha has answered "Service not found" for this proxy's service several
        times in a row over minutes while this replica is alive. That is the case
        this replica's own probe cannot repair: when the probe keeps timing out it
        deliberately does nothing, and a client Hypha has evicted cannot be trusted
        to report its own eviction.

        A full rebuild rather than the in-place re-assert: the in-place path exists
        so a registration that might still be fine is never torn down, and the
        worker only asks after Hypha has definitively answered that it is gone, so
        there is nothing left to protect. Takes effect on the next maintenance tick.
        Does nothing while the sibling gate holds the service down on purpose.
        """
        if not self.entry_deployment_ready:
            logger.info(
                f"Re-registration of '{self.application_id}' requested but not "
                f"applied: the service is deregistered on purpose (a sibling "
                f"deployment is not serviceable). Reason given: {reason}"
            )
            return {"accepted": False, "reason": "entry deployment not ready"}
        logger.warning(
            f"⚠️ Re-registration of '{self.application_id}' requested by the "
            f"worker: {reason}. Rebuilding the Hypha client on the next tick."
        )
        self._connection_lost = True
        self._next_register_at = 0.0
        return {"accepted": True}

    # ===== Usage Accounting =====
    # The proxy is the only place every Hypha-exposed call to every app passes
    # through, and the only one holding the caller context, so it is where a
    # count that outlives the Ray session can be taken. See
    # :mod:`bioengine.apps.usage_ledger`.

    def _open_usage_ledger(self, replica_id: Optional[str]) -> Optional[UsageLedger]:
        app_dir = os.environ.get("BIOENGINE_APP_DIR")
        if not app_dir:
            logger.info(
                f"ℹ️ BIOENGINE_APP_DIR is unset; usage for '{self.application_id}' "
                f"will not be counted."
            )
            return None
        try:
            return UsageLedger(
                directory=ledger_dir_for_app(app_dir),
                writer_id=replica_id or f"pid{os.getpid()}-{uuid.uuid4().hex[:8]}",
                metadata={
                    "application_id": self.application_id,
                    "workspace": self.workspace,
                    "artifact_id": self.app_data.get("artifact_id"),
                    "app_version": self.app_data.get("version"),
                    "worker_service_id": os.environ.get("BIOENGINE_WORKER_SERVICE_ID"),
                },
            )
        except Exception as e:
            logger.warning(
                f"⚠️ Could not open the usage ledger for '{self.application_id}': {e}"
            )
            return None

    def _record_usage(self, method_name: str, caller_class: str, event: str) -> None:
        if self._usage_ledger is None:
            return
        try:
            self._usage_ledger.record(method_name, caller_class, event)
        except Exception as e:
            logger.warning(f"⚠️ Could not record '{event}' usage: {e}")

    async def _flush_usage(self) -> None:
        """Persist pending counts without touching the event loop's thread.

        Shards live on cluster storage that can stall; a synchronous write here
        would put that stall on the request path, and an unbounded wait for the
        executor would put it on the maintenance loop instead — which calls this
        first and is the only thing that re-registers a dropped Hypha client.
        """
        if self._usage_ledger is None or not self._usage_ledger.dirty:
            return
        try:
            async with self._usage_flush_lock:
                revision, payload = self._usage_ledger.serialize()
                await asyncio.wait_for(
                    asyncio.get_event_loop().run_in_executor(
                        None, self._usage_ledger.write, revision, payload
                    ),
                    timeout=_USAGE_FLUSH_TIMEOUT_S,
                )
        except Exception as e:
            logger.warning(
                f"⚠️ Could not flush the usage ledger for '{self.application_id}': {e}"
            )

    async def update_authorized_users(
        self, authorized_users: Dict[str, List[str]]
    ) -> None:
        """Update authorized_users in place on the live deployment.

        Internal method — called via Ray actor handle from the manager only,
        never exposed as a Hypha service method.
        """
        self.authorized_users = authorized_users
        self.app_data["authorized_users"] = authorized_users
        logger.info(
            f"✅ Updated authorized_users for '{self.application_id}': {authorized_users}"
        )

    # ===== Hypha Service Registration =====
    # Handles registration of WebSocket and WebRTC services with Hypha.

    async def _check_permissions(
        self, context: Dict[str, Any], method_name: str = "*"
    ) -> None:
        """
        Verify that a user is authorized to call a specific method on this deployment.

        Resolves the effective authorized-users list for the given method:
        1. Method-specific entry in authorized_users takes precedence.
        2. Falls back to the wildcard "*" entry if no method-specific entry exists.
        3. If neither exists, access is denied.

        Args:
            context: Request context containing user information from Hypha.
            method_name: Name of the method being called. Defaults to "*" for
                        app-level checks (e.g. health check).

        Raises:
            PermissionError: If user is not authorized or context is invalid.
        """
        logger.debug(
            f"🔒 Checking permissions for '{method_name}' on application: {self.application_id}"
        )

        if not isinstance(context, dict) or "user" not in context:
            logger.error(f"❌ Invalid context without user information")
            raise PermissionError("Invalid context without user information")

        user = context["user"]
        if not isinstance(user, dict) or ("id" not in user and "email" not in user):
            logger.error(f"❌ Invalid user information in context")
            raise PermissionError("Invalid user information in context")

        user_id = user.get("id", "")
        user_email = user.get("email", "")

        # Resolve the effective authorized list: method-specific > wildcard > deny
        allowed = self.authorized_users.get(method_name) or self.authorized_users.get(
            "*"
        )
        if not allowed:
            logger.error(
                f"❌ No authorization rule for method '{method_name}' and no wildcard '*' rule"
            )
            raise PermissionError(
                f"User '{user_id}' ({user_email}) is not authorized to call "
                f"'{method_name}' on application '{self.application_id}'"
            )

        if "*" in allowed:
            logger.debug(
                f"✅ Public access granted for '{method_name}' to user: {user_id}"
            )
            return

        if user_id in allowed or user_email in allowed:
            logger.debug(
                f"✅ User authorized for '{method_name}': {user_id} ({user_email})"
            )
            return

        logger.error(
            f"❌ User not authorized for '{method_name}': {user_id} ({user_email})"
        )
        raise PermissionError(
            f"User '{user_id}' ({user_email}) is not authorized to call "
            f"'{method_name}' on application '{self.application_id}'"
        )

    @asynccontextmanager
    async def _admission_slot(self):
        """Hold one admission slot, counting the wait so the queue can be bounded.

        The wait is counted separately from the slot because the two bounds answer different
        questions: ``max_ongoing_requests`` is how many calls may be in flight, and
        ``max_queued_requests`` is how many callers may be parked holding a decoded payload in
        this actor's memory. Decrementing in a ``finally`` keeps the count honest for a waiter
        that never gets a slot.
        """
        self._queued_requests += 1
        try:
            await self.service_semaphore.acquire()
        finally:
            self._queued_requests -= 1
        try:
            yield
        finally:
            self.service_semaphore.release()

    def _create_deployment_function(
        self, method_schema: Dict[str, Any]
    ) -> Callable[..., Any]:
        """
        Create a proxy function that forwards RPC requests to the Ray deployment.

        This method generates proxy functions that enable BioEngine applications
        to be accessed through Hypha's RPC system while maintaining proper
        authentication, logging, and error handling.

        The generated proxy function:
        - Validates user permissions before processing requests
        - Logs method calls for auditing and debugging
        - Forwards requests to the actual Ray Serve deployment
        - Handles Ray-specific errors appropriately
        - Uses @schema_function decorator for Hypha RPC integration
        - Maintains method schema compliance for validation

        Args:
            method_schema: Schema definition containing:
                - name: Method name
                - description: Method description
                - parameters: Parameter schema for validation

        Returns:
            Callable proxy function decorated with @schema_function
        """
        method_name = method_schema["name"]
        # Methods declared with @bioengine.method(context=True) receive the
        # Hypha caller context as a kwarg. The flag is set by the
        # introspect task; default False keeps legacy methods unchanged.
        wants_context = bool(method_schema.get("wants_context", False))

        def _context_to_plain_dict(obj: Any) -> Any:
            """Convert Hypha's munch-style context proxy into a plain dict.

            Hypha auto-injects ``context`` as a ``munch.Munch`` (attribute-
            accessible dict subclass) on the service side. Cloudpickling that
            across the ServeHandle to a replica that has no ``hypha_rpc``
            install would leave the user with a broken proxy; walking the
            tree once here produces a plain dict the replica can
            ``isinstance(context, dict)``-check, ``json.dumps``-round-trip,
            and store without surprise.
            """
            if isinstance(obj, dict) or hasattr(obj, "items"):
                try:
                    return {k: _context_to_plain_dict(v) for k, v in obj.items()}
                except Exception:
                    pass
            if isinstance(obj, (list, tuple)):
                return [_context_to_plain_dict(v) for v in obj]
            return obj

        async def deployment_function(*args, context: Dict[str, Any], **kwargs) -> Any:
            # Semaphore bounds concurrency for both WebSocket and WebRTC entry paths —
            # they share this single wrapper, so a long-running call from either
            # transport consumes one slot until it returns.
            #
            # QUEUE FIRST, REFUSE ONLY WHEN THE QUEUE IS ALSO FULL. Refusing the moment the
            # semaphore filled destroyed the only input Ray Serve's autoscaler reads: a refused
            # request never becomes an ongoing request, so a saturated app never asked for a
            # second replica. Waiting lets the request reach the entry handle and be counted.
            # The queue stays BOUNDED because a waiter still holds its decoded payload in this
            # actor's memory, so an open-ended backlog grows proxy memory without limit.
            if (
                self.service_semaphore.locked()
                and self._queued_requests >= self.max_queued_requests
            ):
                # Counted, because attempted saturates at max_ongoing_requests
                # once a deployment wedges — without this every further real
                # call during the wedge leaves no trace at all.
                self._record_usage(
                    method_name,
                    classify_caller(context, self.workspace, self.authorized_users),
                    "rejected",
                )
                logger.warning(
                    f"⚠️ '{self.application_id}' at capacity "
                    f"({self.max_ongoing_requests} concurrent requests) with "
                    f"{self._queued_requests} queued (max {self.max_queued_requests}); "
                    f"rejecting '{method_name}'."
                )
                raise RuntimeError(
                    f"Application '{self.application_id}' has reached its maximum "
                    f"of {self.max_ongoing_requests} concurrent requests and its "
                    f"queue of {self.max_queued_requests} is full. Please try "
                    f"again in a moment."
                )
            async with self._admission_slot():
                try:
                    await self._check_permissions(context, method_name=method_name)

                    user_info = context.get("user", {}) if context else {}
                    user_id = user_info.get("id", "unknown")
                    logger.info(
                        f"🎯 User '{user_id}' calling method '{method_name}' on app '{self.application_id}'"
                    )

                    method = getattr(self.entry_deployment_handle, method_name, None)
                    if method is None:
                        logger.error(
                            f"❌ Method '{method_name}' not found on entry deployment"
                        )
                        raise AttributeError(
                            f"Method '{method_name}' not found on entry deployment"
                        )

                    if wants_context:
                        kwargs = {**kwargs, "context": _context_to_plain_dict(context)}

                    caller_class = classify_caller(
                        context, self.workspace, self.authorized_users
                    )
                    # Recorded before dispatch, so a call the entry deployment
                    # never returns still shows up as attempted — the gap
                    # between attempted and answered is the signal a wedged
                    # deployment leaves behind.
                    self._record_usage(method_name, caller_class, "attempted")
                    try:
                        # BOUNDED, because nothing outside this actor will ever end the wait.
                        # Measured 2026-11-12 against the worker image's hypha_rpc 0.21.40: a
                        # caller that times out does NOT cancel this coroutine, and neither does
                        # one that disconnects outright — the slot stayed held for the full
                        # observation window in both cases, well past the heartbeat interval that
                        # could have cancelled it. So without a timeout here a wedged call keeps
                        # its slot until the work finishes, which with queueing enabled above
                        # would make saturation outlast every caller that caused it.
                        if self.request_timeout_s:
                            response = method.remote(*args, **kwargs)
                            try:
                                result = await asyncio.wait_for(
                                    response, timeout=self.request_timeout_s
                                )
                            except asyncio.TimeoutError as timeout_exc:
                                # An app that raises its OWN TimeoutError lands here too: Ray
                                # delivers a remote exception as a dynamic subclass of both
                                # RayTaskError and the cause's type, and on 3.11
                                # asyncio.TimeoutError IS builtins.TimeoutError. That is the app
                                # failing, not our bound expiring, so there is nothing to cancel
                                # — the call already finished.
                                if isinstance(timeout_exc, RayTaskError):
                                    raise
                                # Cancel the call, do not merely stop waiting for it. Measured
                                # 2026-11-12 on Ray Serve 2.55.1: without this the replica runs
                                # the abandoned work to completion — observed `CALL work OK
                                # 8028.5ms` after the proxy gave up at 2 s. That matters here
                                # specifically because the queue above frees slots faster, so
                                # abandoned work would accumulate on a deployment nobody is
                                # waiting for. Cancelling on a response ``wait_for`` has already
                                # abandoned is safe and does reach the replica (`CALL work
                                # CANCELLED`), so the timeout bounds the WORK, not just the wait.
                                response.cancel()
                                raise
                        else:
                            result = await method.remote(*args, **kwargs)
                    # RayTaskError FIRST, and the order is load-bearing: a remote exception
                    # satisfies isinstance for both clauses, so whichever is written first claims
                    # an app's own TimeoutError. Behind asyncio.TimeoutError, the app's message is
                    # discarded and the caller is told a bound expired that was never reached.
                    except RayTaskError as e:
                        self._record_usage(method_name, caller_class, "failed")
                        logger.error(
                            f"❌ Ray task error in method '{method_name}': {e}"
                        )
                        raise
                    except asyncio.TimeoutError:
                        self._record_usage(method_name, caller_class, "failed")
                        logger.error(
                            f"❌ Method '{method_name}' on '{self.application_id}' exceeded "
                            f"{self.request_timeout_s}s; releasing its slot."
                        )
                        raise TimeoutError(
                            f"Method '{method_name}' on application "
                            f"'{self.application_id}' did not complete within "
                            f"{self.request_timeout_s} seconds."
                        )
                    except BaseException:
                        self._record_usage(method_name, caller_class, "failed")
                        raise
                    self._record_usage(method_name, caller_class, "answered")
                    logger.info(
                        f"✅ Successfully executed method '{method_name}' for user {user_id}"
                    )
                    return result

                except PermissionError as e:
                    logger.warning(
                        f"⚠️ Permission denied for method '{method_name}': {e}"
                    )
                    raise
                except Exception as e:
                    logger.error(f"❌ Error in proxy function '{method_name}': {e}")
                    raise

        # What a client finds in ``method.__doc__``, apart from the schema.
        deployment_function.__doc__ = (
            f"{(method_schema['description'] or '').strip()}\n\n"
            "Parameters, types and defaults: see .__schema__"
        ).strip()
        return schema_function(
            func=deployment_function,
            arbitrary_types_allowed=True,  # to support type Callable
            name=method_schema["name"],
            description=method_schema["description"],
            parameters=method_schema["parameters"],
        )

    async def _on_webrtc_init(self, peer_connection: "RTCPeerConnection") -> None:
        """
        Initialize and monitor a new WebRTC peer connection.

        This callback is invoked by hypha-rpc when a client establishes a WebRTC
        connection. It sets up connection monitoring, tracks active connections,
        and manages the connection lifecycle.

        Connection State Monitoring:
        The method registers handlers to track WebRTC connection state changes:
        - "connected": Peer-to-peer connection successfully established
        - "failed": Connection failed due to network, NAT, or other issues
        - "closed": Connection terminated by either peer
        - "disconnected": Connection interrupted (may be temporary)

        Connection Tracking:
        Active connections are tracked with:
        - Unique connection identifiers for debugging
        - State-based lifecycle management
        - Automatic cleanup when connections close or fail
        - Memory leak prevention through proper reference management

        Note: WebRTC connections are automatically cleaned up when the Ray Serve
        process terminates, so no explicit cleanup handlers are needed.

        Args:
            peer_connection: The WebRTC peer connection object from aiortc
        """
        try:
            # Generate unique connection ID
            connection_id = str(uuid.uuid4())
            current_time = time.time()

            logger.info(
                f"🔗 WebRTC peer connection initialized for '{self.application_id}' "
                f"(Connection ID: {connection_id[:8]}...)"
            )

            # Add to active connections tracking. ``state_changed_at`` is
            # bumped on every connectionstatechange so the periodic sweep
            # can distinguish "in this state briefly" from "stuck here for
            # ages" (browser tab closed without emitting close, mobile
            # network vanished, etc.).
            self._active_peer_connections[connection_id] = {
                "peer_connection": peer_connection,
                "created_at": current_time,
                "state_changed_at": current_time,
                "state": "new",
            }

            # Set up connection state monitoring
            @peer_connection.on("connectionstatechange")
            def on_connection_state_change():
                state = peer_connection.connectionState
                logger.info(
                    f"🔄 WebRTC connection state changed to '{state}' "
                    f"for '{self.application_id}' (Connection ID: {connection_id[:8]}...)"
                )

                # Update connection state
                if connection_id in self._active_peer_connections:
                    self._active_peer_connections[connection_id]["state"] = state
                    self._active_peer_connections[connection_id][
                        "state_changed_at"
                    ] = time.time()

                    # Remove connection if it's closed or failed
                    if state in ["closed", "failed"]:
                        logger.info(
                            f"🚫 Removing WebRTC connection '{connection_id[:8]}...' "
                            f"for '{self.application_id}' (State: {state})"
                        )
                        del self._active_peer_connections[connection_id]

                        logger.info(
                            f"📊 Active WebRTC connections: {len(self._active_peer_connections)}"
                        )

            logger.info(
                f"📊 Active WebRTC connections: {len(self._active_peer_connections)}"
            )

        except Exception as e:
            logger.error(
                f"❌ Failed to initialize WebRTC connection for '{self.application_id}': {e}"
            )

    _ICE_SERVERS_SERVICE = "turn-server/coturn"

    async def _fetch_ice_servers(self) -> Optional[List[Dict[str, Any]]]:
        """
        Resolve ICE servers for WebRTC connections.

        ICE (Interactive Connectivity Establishment) servers help establish
        WebRTC connections through NAT and firewall traversal.

        Resolution order:
        1. If custom ICE servers were provided at deploy time, use them directly.
        2. Otherwise, call the Hypha ``turn-server/coturn`` service through the
           authenticated ``self.server`` connection. The endpoint requires auth
           — raw HTTP (which used to be the code path here) always 403'd.
        3. If the RPC fails, fall back to ``None`` and let hypha-rpc /
           aiortc use built-in STUN defaults. WebRTC then works P2P for
           friendly networks but has no TURN relay for restrictive NATs.

        Returns:
            List of ICE server configurations, or None to use defaults.

        Example ICE server format:
            [{"urls": "stun:stun.server.com:19302"},
             {"urls": "turn:turn.server.com:3478", "username": "...", "credential": "..."}]
        """
        if self.ice_servers is not None:
            logger.info(
                f"✅ Using custom ICE servers provided at deploy time for '{self.application_id}'"
            )
            return self.ice_servers

        if self.server is None:
            # We only reach here from _register_services, which sets
            # self.server just above. Defensive check kept anyway so a
            # future refactor doesn't silently break WebRTC by rearranging
            # the callsite.
            logger.warning(
                f"⚠️ No Hypha connection while fetching ICE servers for "
                f"'{self.application_id}'; using aiortc built-in defaults."
            )
            return None

        try:
            coturn = await self.server.get_service(self._ICE_SERVERS_SERVICE)
            ice_servers = await coturn.get_rtc_ice_servers()
            logger.info(
                f"✅ Fetched {len(ice_servers)} ICE server(s) from "
                f"'{self._ICE_SERVERS_SERVICE}' for '{self.application_id}'"
            )
            return ice_servers
        except Exception as e:
            # Non-fatal: WebRTC still works with aiortc's built-in STUN
            # defaults, just without the private TURN relay. Log at
            # warning so operators can still notice — but no traceback,
            # since the fallback path is well-defined.
            logger.warning(
                f"⚠️ Could not fetch ICE servers via '{self._ICE_SERVERS_SERVICE}' "
                f"for '{self.application_id}': {e}. Falling back to aiortc "
                f"built-in defaults (P2P only, no TURN relay)."
            )
            return None

    # Refresh the ICE list once we're inside this many seconds of the
    # coturn-returned expiration. 15 min gives us enough buffer to survive
    # a couple of failed fetches at the periodic health-check cadence
    # (10 s) without letting the credentials go stale on live peers.
    _ICE_REFRESH_MARGIN_SECONDS = 900

    # WebRTC peers can vanish without ever emitting a ``closed`` or
    # ``failed`` state (mobile network cut, browser tab killed, kernel
    # SIGKILL of the client process). The state-change handler only
    # cleans up on those two events, so a long-running ProxyDeployment
    # would otherwise accumulate ghost RTCPeerConnection objects in
    # ``_active_peer_connections`` forever. These bounds put a lid on
    # how long each transient state may persist before we consider the
    # peer dead and close the connection ourselves.
    _PEER_STUCK_HANDSHAKE_TIMEOUT_SECONDS = 120
    _PEER_STUCK_DISCONNECTED_TIMEOUT_SECONDS = 300

    @staticmethod
    def _parse_ice_expiry(ice_servers: List[Dict[str, Any]]) -> Optional[float]:
        """Extract the credential expiry timestamp from a coturn response.

        Coturn returns TURN entries whose ``username`` field is
        ``"<unix_timestamp>:<user>"`` — the timestamp is when the shared
        secret HMAC becomes invalid. Multiple entries in the same
        response share the same timestamp (verified live), so we return
        the first one we can parse. Returns ``None`` when no entry has a
        parseable timestamp — e.g. a custom ice_servers list supplied at
        deploy time via the ``ice_servers`` constructor kwarg — which
        disables refresh for that deployment.
        """
        for entry in ice_servers or []:
            username = entry.get("username", "")
            if not isinstance(username, str) or ":" not in username:
                continue
            head = username.split(":", 1)[0]
            if head.isdigit():
                return float(head)
        return None

    async def _refresh_ice_if_expiring(self) -> None:
        """If our TURN credentials are close to expiring, fetch a fresh
        set and mutate the shared RTC config in place.

        ``register_rtc_service`` captured ``self._rtc_config`` by
        reference inside its offer callback; any WebRTC connection
        opened AFTER this call sees the new ``ice_servers`` list without
        re-registering the service (verified against
        hypha_rpc.webrtc_client._create_offer, which reads
        ``config["ice_servers"]`` on each invocation). Existing
        connections keep the credentials they were established with,
        which is fine — RTCPeerConnection only consults ice servers
        during the initial negotiation.

        No-op when:
        - WebRTC was disabled at deploy time (rtc_config is None)
        - The current ice_servers had no parseable expiry (custom static
          list — nothing to refresh against)
        - We still have more than _ICE_REFRESH_MARGIN_SECONDS of validity
        """
        if self._rtc_config is None:
            return
        if "ice_servers" not in self._rtc_config:
            return
        if self._ice_expires_at is None:
            return
        remaining = self._ice_expires_at - time.time()
        if remaining > self._ICE_REFRESH_MARGIN_SECONDS:
            return

        logger.info(
            f"🔄 Refreshing ICE credentials for '{self.application_id}' "
            f"({int(remaining)}s until current credentials expire)."
        )
        new_ice = await self._fetch_ice_servers()
        if not new_ice:
            # _fetch_ice_servers already logged a warning; leave the
            # existing (possibly-expired) list in place so late-arriving
            # WebRTC connections at least have SOMETHING to try. The
            # health-check tick will retry ~10 s later.
            return
        new_expiry = self._parse_ice_expiry(new_ice)
        # Mutate the shared dict in place — do NOT replace it, or we'd
        # break the closure reference hypha_rpc captured at registration.
        self._rtc_config["ice_servers"] = new_ice
        self._ice_expires_at = new_expiry
        logger.info(
            f"✅ Rotated ICE credentials for '{self.application_id}' "
            + (
                f"(next expiry in {int(new_expiry - time.time())}s)."
                if new_expiry is not None
                else "(new credentials have no parseable expiry — refresh disabled)."
            )
        )

    async def _sweep_stale_peer_connections(self) -> None:
        """Close and drop WebRTC peers stuck in a transient state too long.

        Called from ``_rotate_webrtc_state``. The state-change handler installed
        in ``_on_webrtc_init`` cleans up on ``closed`` and ``failed``
        events, but the peer's browser tab (or mobile app, or Python
        client) can vanish without emitting either — the ICE connection
        just goes silent. Without this sweep, a long-running deployment
        accumulates ghost ``RTCPeerConnection`` objects forever:

        - ``new`` / ``connecting`` older than
          ``_PEER_STUCK_HANDSHAKE_TIMEOUT_SECONDS``: never completed the
          handshake — client abandoned before the datachannel opened.
        - ``disconnected`` older than
          ``_PEER_STUCK_DISCONNECTED_TIMEOUT_SECONDS``: temporary
          disconnect never recovered. aiortc normally emits ``failed``
          within its own ICE consent-freshness deadline, but silent
          network death defeats that.

        ``connected`` peers are never touched no matter their age — we
        only close what looks abandoned.
        """
        if not self._active_peer_connections:
            return
        now = time.time()
        stale: List[str] = []
        for connection_id, entry in list(self._active_peer_connections.items()):
            state = entry.get("state", "new")
            since = entry.get("state_changed_at") or entry.get("created_at") or now
            age = now - since
            if state in ("new", "connecting"):
                if age > self._PEER_STUCK_HANDSHAKE_TIMEOUT_SECONDS:
                    stale.append(connection_id)
            elif state == "disconnected":
                if age > self._PEER_STUCK_DISCONNECTED_TIMEOUT_SECONDS:
                    stale.append(connection_id)
        for connection_id in stale:
            entry = self._active_peer_connections.pop(connection_id, None)
            if entry is None:
                continue
            pc = entry.get("peer_connection")
            state = entry.get("state", "?")
            logger.info(
                f"🧹 Closing abandoned WebRTC peer '{connection_id[:8]}...' for "
                f"'{self.application_id}' (state='{state}', stuck {int(now - (entry.get('state_changed_at') or entry.get('created_at') or now))}s)."
            )
            if pc is not None:
                try:
                    await asyncio.wait_for(pc.close(), timeout=2.0)
                except Exception as e:
                    logger.warning(
                        f"⚠️ Error closing abandoned peer connection '{connection_id[:8]}...': {e}"
                    )
        if stale:
            logger.info(
                f"📊 Active WebRTC connections: {len(self._active_peer_connections)}"
            )

    @schema_method
    async def _get_service_load(
        self,
        context: Dict[str, Any] = Field(
            ...,
            description="Authentication context containing user information, automatically provided by Hypha during service calls.",
        ),
    ) -> float:
        """
        Returns the current load of the BioEngine application service as a float value between 0 and 1.
        This method is used by Hypha's load balancing system to distribute requests
        across multiple service instances and for monitoring service capacity.

        Load Calculation:
        - 0.0: No active requests, service is idle and ready to handle new requests
        - 1.0: Maximum capacity reached, all semaphore slots occupied
        - Values between 0 and 1 indicate partial load based on active request ratio

        The load is calculated based on the number of active requests being processed
        through the service semaphore, which limits concurrent request processing to prevent overload.

        Returns:
            float: Current service load between 0.0 (idle) and 1.0 (at capacity)
        """
        # Calculate load based on available vs. total semaphore capacity
        available_slots = self.service_semaphore._value
        total_slots = self.max_ongoing_requests
        active_requests = total_slots - available_slots
        load = active_requests / total_slots

        return min(1.0, max(0.0, load))  # Ensure load is between 0 and 1

    @schema_method
    async def _get_num_pcs(
        self,
        context: Dict[str, Any] = Field(
            ...,
            description="Authentication context containing user information, automatically provided by Hypha during service calls.",
        ),
    ) -> int:
        """
        Returns the current number of active WebRTC peer connections for this BioEngine application.
        This method is used for monitoring connection status, debugging WebRTC connectivity issues,
        and understanding real-time usage patterns of the application.

        WebRTC peer connections enable direct peer-to-peer communication between clients and the
        BioEngine application, bypassing traditional server-mediated communication for better
        performance with large data transfers.

        Connection States Tracked:
        - Only counts connections in "connected" state
        - Excludes failed, closed, or disconnected connections
        - Updates automatically as connections are established or terminated

        Returns:
            int: Number of currently active WebRTC peer connections (0 or positive integer)
        """
        num_connections = len(self._active_peer_connections)

        return num_connections

    @schema_method
    async def _get_rtc_service_id(
        self,
        context: Dict[str, Any] = Field(
            ...,
            description="Authentication context containing user information, automatically provided by Hypha during service calls.",
        ),
    ) -> Optional[str]:
        """
        Returns the registered WebRTC service identifier if the WebRTC service is successfully registered.
        This method is used to verify WebRTC service availability and obtain the service ID for
        direct peer-to-peer connections to the BioEngine application.

        WebRTC Service Registration:
        - WebRTC services are registered separately from the main WebSocket service
        - Service ID follows the pattern: "{application_id}-rtc"
        - Registration may fail due to network issues or server constraints
        - Main application remains functional even if WebRTC registration fails

        Use Cases:
        - Verify WebRTC capability before attempting peer-to-peer connections
        - Troubleshoot WebRTC service registration issues
        - Provide service discovery information to clients

        Returns:
            Optional[str]: WebRTC service ID string if registered, None if registration failed or pending
        """
        return self.rtc_service_id

    @schema_method
    async def get_usage_stats(
        self,
        context: Dict[str, Any] = Field(
            ...,
            description="Authentication context containing user information, automatically provided by Hypha during service calls.",
        ),
    ) -> Dict[str, Any]:
        """
        Returns this application's cumulative call counts since it was first deployed on this site.

        The counts outlive replica restarts, pod rolls and version bumps — unlike Ray Serve
        replica logs, which are destroyed whenever the Ray session restarts. They are read from
        durable per-writer shards on the cluster's application storage and summed on every call.

        Four counters are kept per method and per caller class:
        - attempted: the call was authorized and dispatched to the application
        - answered: the application returned a result. This is application completion, not
          client receipt — a caller whose own RPC timed out still increments it.
        - failed: the application raised, or the call was cancelled
        - rejected: the call was turned away because both the concurrency limit and the queue
          behind it were full, and was never dispatched

        attempted minus answered minus failed is the number of calls that were dispatched and
        never came back — the signature of a deployment that wedged mid-request. attempted
        stops rising at max_ongoing_requests once that happens, so rejected is what carries
        the size of the demand the wedge is refusing — now the demand beyond the queue, since a
        call that waits and then runs is attempted rather than rejected.

        Caller classes are coarse by design, and no caller identity is ever recorded:
        - internal: the caller holds a grant on the workspace hosting the application, or is
          named in a non-public authorized-users rule. Read access counts, so the external
          figure is a floor rather than an estimate.
        - external: any other authenticated caller
        - anonymous: the caller was not authenticated by Hypha

        Counts are per site. A deployment of the same application on another cluster keeps its
        own independent counters; a cross-site total means asking each site and adding them up.

        Returns:
            Dict[str, Any]: Cumulative totals, the same figures split by caller class and by
                            method, the application versions observed, and how many shards
                            were read.
        """
        await self._check_permissions(context, method_name="get_usage_stats")
        # Reported whether or not durable storage exists, and reported here
        # rather than only logged: an unanswered reachability probe is handled
        # by doing NOTHING (see _maintenance_tick), so a Hypha too slow to
        # answer leaves no trace an operator would otherwise look at. A rising
        # total with a healthy-looking app is the signature to chase.
        probe = {
            "probe_timeouts": self._probe_timeouts,
            "probe_timeouts_consecutive": self._probe_timeouts_consecutive,
        }
        if self._usage_ledger is None:
            return {
                "available": False,
                "reason": "no durable application storage",
                **probe,
            }
        await self._flush_usage()
        loop = asyncio.get_event_loop()
        stats = await loop.run_in_executor(
            None, read_usage, self._usage_ledger.directory
        )
        return {
            "available": True,
            "application_id": self.application_id,
            **probe,
            **stats,
        }

    async def _deregister_services(self) -> None:
        """Unregister all Hypha services and reset connection state.

        Called when the entry deployment is detected as unhealthy so the service
        disappears from Hypha immediately rather than staying registered but broken.
        """
        if self.server:
            for svc_id, svc_name in [
                (self.websocket_service_id, "WebSocket"),
                (self.rtc_service_id, "WebRTC"),
                (self.mcp_service_id, "MCP"),
            ]:
                if svc_id:
                    try:
                        # hypha-rpc's unregister_service helper drops the
                        # workspace and client id off the id it is given, so the
                        # server resolves "<workspace>/*:<name>" and refuses with
                        # "Multiple services found" as soon as a second worker
                        # runs the same app. The manager accepts the fully
                        # qualified id we registered under. Retries are bounded
                        # because this also runs in the replica's destructor.
                        manager = await self.server.rpc.get_manager_service(
                            {"timeout": 20, "case_conversion": "snake"},
                            max_retries=1,
                        )
                        await manager.unregister_service(svc_id)
                        logger.info(
                            f"🔌 Unregistered {svc_name} service '{svc_id}' "
                            f"for '{self.application_id}'"
                        )
                    except Exception as e:
                        logger.warning(
                            f"⚠️ Failed to unregister {svc_name} service '{svc_id}': {e}"
                        )

        self.websocket_service_id = None
        self.rtc_service_id = None
        self.mcp_service_id = None
        # Clear the RTC-refresh state so a fresh registration re-populates
        # both the config reference and the expiry timestamp.
        self._rtc_config = None
        self._ice_expires_at = None
        # Reset so the next successful entry health check triggers re-registration
        self.entry_deployment_ready = False
        self._report_service_registration(False)

    async def _reset_server_connection(self) -> None:
        """Cleanly disconnect ``self.server`` before we forget about it.

        Nulling ``self.server`` without telling Hypha we're gone leaves a
        registration lingering server-side. Hypha's ``check_client`` then pings
        that predecessor on our next ``connect_to_server``: if it answers we are
        rejected with 'Client already exists and is active', and since the ping
        succeeds for as long as the old client lives, nothing clears it on a
        timer. Calling ``disconnect`` here is what frees the client_id.

        Idempotent — safe to call even when ``self.server`` is already None.
        Bounded timeout so a wedged transport can't stall the caller.
        """
        if self.server is not None:
            try:
                await asyncio.wait_for(self.server.disconnect(), timeout=2.0)
            except Exception as e:
                logger.warning(
                    f"⚠️ Disconnect during connection reset failed "
                    f"for '{self.application_id}': {e}"
                )
        self.server = None
        self._connection_lost = False

    def _on_connection_lost(self, reason: str) -> None:
        """hypha-rpc on_disconnected hook — must stay synchronous and cheap.

        The library calls this from inside its listen task's ``finally``
        block without awaiting it, including for drops it goes on to
        reconnect and re-register by itself. So this only reschedules the
        reachability probe; whether a rebuild is needed is decided there,
        once the library has had its chance. Probing a socket we have just
        been told is down can only fail, and rebuilding on that answer
        abandons the connection hypha-rpc is repairing.
        """
        logger.warning(
            f"🔌 Hypha connection closed for '{self.application_id}': {reason}. "
            f"Probing in {_RECONNECT_GRACE_S}s."
        )
        self._probe_due_at = time.time() + _RECONNECT_GRACE_S

    async def _register_services(self, reuse_connection: bool = False) -> None:
        """
        Register WebSocket, WebRTC, and MCP services with the Hypha server.

        This method performs the complete service registration process:
        1. Connects to the Hypha server using the provided credentials
        2. Fetches custom ICE servers for WebRTC (optional)
        3. Registers WebRTC service for peer-to-peer connections (optional)
        4. Creates proxy functions from method schemas
        5. Registers the main WebSocket service (required)
        6. Registers MCP (Model Context Protocol) service

        WebRTC registration is optional - if it fails, the deployment remains
        functional with WebSocket-only communication. The main WebSocket service
        registration is required for the deployment to be considered healthy.
        """
        # Any prior connection under our client_id must be released before
        # ``connect_to_server`` — otherwise Hypha pings it, finds it alive, and
        # refuses us with 'Client already exists and is active' for as long as
        # it keeps answering. See _reset_server_connection for details.
        # A reuse_connection=True caller has a LIVE connection whose services
        # Hypha has forgotten; rebuilding it would reintroduce the very gap
        # this path exists to avoid, so skip straight to re-registering. Note
        # _reset_server_connection is also what clears _connection_lost, which
        # is why the in-place caller clears _registration_absent itself.
        if reuse_connection and self.server is None:
            # Nothing to reuse — fall back to building the connection.
            reuse_connection = False
        if not reuse_connection:
            await self._reset_server_connection()
            # Connect to Hypha server
            try:
                # Connect to the Hypha server
                self.server = await connect_to_server(
                    {
                        "server_url": self.server_url,
                        "token": self.proxy_service_token,
                        "workspace": self.workspace,
                        "client_id": self.client_id,
                    }
                )
                follow_manager(self.server)
                connected_workspace = self.server["config"]["workspace"]
                if connected_workspace != self.workspace:
                    raise _PermanentRegistrationError(
                        f"Workspace mismatch: expected '{self.workspace}', got '{connected_workspace}'"
                    )
                registered_client_id = self.server["config"]["client_id"]
                if registered_client_id != self.client_id:
                    raise _PermanentRegistrationError(
                        f"Client ID mismatch: expected '{self.client_id}', got '{registered_client_id}'"
                    )
                try:
                    self.server.rpc._connection.on_disconnected(
                        self._on_connection_lost
                    )
                except Exception as e:
                    # Losing the hook costs latency, not correctness — the
                    # reachability probe still finds a dead connection.
                    logger.warning(
                        f"⚠️ Could not attach the Hypha disconnect hook for "
                        f"'{self.application_id}': {e}"
                    )
                logger.info(
                    f"✅ Successfully connected to Hypha server as client "
                    f"'{self.client_id}' for '{self.application_id}'"
                )
            except Exception as e:
                self.server = None
                logger.error(
                    f"❌ Error connecting to Hypha server for '{self.application_id}': {e}"
                )
                raise

        try:
            # Create service functions from method schemas
            service_functions = {}
            for method_schema in self.method_schemas:
                method_name = method_schema["name"]
                service_functions[method_name] = self._create_deployment_function(
                    method_schema
                )

            # Add load check function - for service load balancing (https://docs.amun.ai/#/service-load-balancing)
            service_functions["get_load"] = self._get_service_load

            # Add peer connection count function - for WebRTC connection monitoring
            service_functions["get_num_pcs"] = self._get_num_pcs

            # Add RTC service ID function - for WebRTC service ID retrieval
            service_functions["get_rtc_service_id"] = self._get_rtc_service_id

            # Add cumulative usage counts - survives the Ray session
            service_functions["get_usage_stats"] = self.get_usage_stats

            # Register the main service.
            #
            # ``overwrite`` is REQUIRED on the reuse path and must stay off the
            # fresh one. Measured 2026-11-27 against the hypha-server
            # production image: re-registering an id this client already holds,
            # on the same live connection, is NOT an upsert — it raises
            # ``Exception: Service already exists: <id>, please specify a
            # different id (not <id>) or overwrite=True``. With it, the
            # re-assert returns the same service id in 0.01 s and the service
            # stays resolvable and callable. A fresh connection has no prior
            # registration of its own to clobber, so it does not ask for the
            # flag: the id is namespaced by client_id, which means the only
            # thing ``overwrite`` can ever replace here is this client's own
            # earlier registration.
            # Passed ONLY on the reuse path, rather than always with a boolean:
            # the fresh path's call then stays exactly what it was, so nothing
            # that already speaks to this signature — including test doubles
            # standing in for a Hypha server — has to learn a keyword it never
            # needs. Found in review: the always-pass form broke
            # tests/apps/test_usage_ledger.py's _FakeServer with
            # "unexpected keyword argument 'overwrite'".
            overwrite_kwargs = {"overwrite": True} if reuse_connection else {}
            websocket_service_info = await self.server.register_service(
                {
                    "id": self.application_id,
                    "name": self.application_name,
                    "description": self.application_description,
                    "type": "bioengine-app",
                    "config": {"visibility": "public", "require_context": True},
                    **service_functions,
                },
                **overwrite_kwargs,
            )
            self.websocket_service_id = (
                f"{self.workspace}/{self.client_id}:{self.application_id}"
            )
            if websocket_service_info["id"] != self.websocket_service_id:
                raise _PermanentRegistrationError(
                    f"Service ID mismatch: expected '{self.websocket_service_id}', got '{websocket_service_info['id']}'"
                )

        except Exception as e:
            self.service_id = None
            logger.error(
                f"❌ Error registering WebSocket service for '{self.application_id}': {e}"
            )
            raise

        # Register WebRTC service with custom ICE servers or fallback to defaults
        try:
            # Prepare WebRTC config
            rtc_config = {
                "visibility": "public",
                "require_context": True,
                "on_init": self._on_webrtc_init,  # Add WebRTC connection handler
            }

            # Fetch custom ICE servers
            ice_servers = await self._fetch_ice_servers()

            # Add custom ICE servers if available, otherwise hypha-rpc will use defaults
            if ice_servers:
                rtc_config["ice_servers"] = ice_servers
                self._ice_expires_at = self._parse_ice_expiry(ice_servers)

            # Hold a reference to the config dict so we can update
            # ``ice_servers`` on it later without re-registering the RTC
            # service (see _refresh_ice_if_expiring). The offer callback
            # inside hypha_rpc.register_rtc_service captures this exact
            # dict via partial(...), so a mutation here is picked up by
            # every subsequent WebRTC connection request.
            self._rtc_config = rtc_config

            # On the reuse path the WebRTC service needs the local entry
            # dropped first, and unlike the main service there is no other way
            # to do it: ``register_rtc_service(server, service_id, config)``
            # takes no ``overwrite``, and underneath it calls
            # ``register_service`` without one, so the client's own
            # ``_services`` dict refuses the id.
            #
            # Measured 2026-11-27 on the throwaway hypha-server (production
            # image, hypha_rpc 0.21.40): re-asserting the RTC id on a live
            # connection raises "Service already exists: <id>-rtc ... or
            # overwrite=True". That exception is swallowed by the warn-only
            # handler below — WebRTC is optional and must not fail the
            # deployment — so without this the in-place repair would leave the
            # ``-rtc`` service unregistered for the life of the replica, with
            # nothing to retry it: the probe only ever asks about the main id.
            # After the unregister, re-registering succeeds and BOTH ids
            # resolve. Found in review; the first version of this repair
            # restored only the main service.
            if reuse_connection:
                try:
                    # notify=False IS THE POINT, and the default is True.
                    #
                    # With notify=True hypha_rpc asks the SERVER to unregister
                    # first and deletes the client-local ``_services`` entry
                    # only afterwards. This path runs exactly when the probe
                    # reported "Service not found" — i.e. when the server has
                    # ALREADY forgotten us — so the server's unregister raises
                    # KeyError, the local entry survives, and the
                    # register_rtc_service below raises "already exists" again
                    # into the warn-only handler. The repair would be a no-op
                    # in precisely the situation it exists for.
                    #
                    # notify=False drops only the client-local entry, which is
                    # the thing blocking re-registration; register_rtc_service
                    # then re-notifies the server itself. Measured on a
                    # throwaway hypha-server across BOTH scenarios — server
                    # still holding the id, and server having forgotten it —
                    # and only this form ends with both ids resolving. Found in
                    # round-2 review: my first attempt measured only the
                    # scenario where nothing was wrong.
                    await self.server.unregister_service(
                        f"{self.application_id}-rtc", notify=False
                    )
                except Exception as e:
                    # Nothing to drop is the normal case the first time, and a
                    # failure here only costs us the re-registration below,
                    # which is already optional.
                    logger.info(
                        f"ℹ️ No prior WebRTC registration to clear for "
                        f"'{self.application_id}': {e}"
                    )

            # Register WebRTC service
            rtc_service_info = await register_rtc_service(
                self.server,
                service_id=f"{self.application_id}-rtc",
                config=rtc_config,
            )
            self.rtc_service_id = (
                f"{self.workspace}/{self.client_id}:{self.application_id}-rtc"
            )
            if rtc_service_info["id"] != self.rtc_service_id:
                raise RuntimeError(
                    f"RTC Service ID mismatch: expected '{self.rtc_service_id}', got '{rtc_service_info['id']}'"
                )
            logger.info(
                f"ℹ️ Asked Hypha to register the WebRTC service for '{self.application_id}' with ID: {self.rtc_service_id}"
            )

        except Exception as e:
            logger.warning(
                f"⚠️ Warning: Failed to register WebRTC service for '{self.application_id}': {e}"
            )
            # Don't fail the entire deployment if WebRTC registration fails

        # Log registered service functions
        logger.info(
            f"📋 Service functions registered: {list(service_functions.keys())}"
        )

    # ===== Hypha Connection Maintenance =====
    # Keeps the Hypha connection and registration alive off the health-check
    # path. A slow, restarting or unreachable Hypha server is a server-side
    # problem: it must never condemn this replica. Only a registration that
    # cannot succeed no matter how often it is retried — bad workspace, bad
    # client id, rejected credentials — is allowed to fail the deployment.

    @staticmethod
    def _is_permanent_registration_error(exc: BaseException) -> bool:
        """Whether retrying this registration failure is pointless.

        ``ConnectionAbortedError`` is how hypha-rpc surfaces a handshake the
        *server actively refused* — bad token, missing permission, unusable
        protocol — as opposed to one it could not deliver; hypha-rpc itself
        treats it as terminal and stops its own reconnect loop on it. The one
        refusal that does clear on its own is a client_id still held by a live
        predecessor, which Hypha releases once that predecessor stops answering
        its ping — so it clears when the old client dies, not on a timer.

        Everything else is assumed transient. That asymmetry is deliberate:
        retrying a genuine misconfiguration forever is merely quiet, while
        misreading a Hypha restart as permanent kills a replica that can
        still serve — which is the failure this whole design removes.
        """
        text = str(exc).lower()
        if "already exists" in text:
            return False
        if isinstance(exc, _PermanentRegistrationError):
            return True
        if isinstance(exc, ConnectionAbortedError):
            return True
        return any(marker in text for marker in _PERMANENT_ERROR_MARKERS)

    @staticmethod
    def _is_definitive_absence(exc: BaseException) -> bool:
        """Whether Hypha has ANSWERED that our service is not registered.

        This is the whole of the "slow vs gone" distinction, and it is the
        difference between re-registering and tearing down a registration that
        was never lost.

        Measured 2026-11-27 against the hypha-server production image with
        ``hypha_rpc`` 0.21.40: a service Hypha does not have — whether it never
        existed or was unregistered out from under us — comes back in ~0.0 s as
        ``hypha_rpc.rpc.RemoteException`` whose message ends
        ``KeyError: 'Service not found: <id>@*'``. A server that is merely SLOW
        instead gives ``asyncio.TimeoutError`` at the probe's bound, and says
        nothing whatsoever about whether the registration still exists.

        Only the first is evidence. Everything else — a timeout, a transport
        error, an unrecognised server error — is the ABSENCE of an answer, and
        absence of an answer must never be read as absence of the service: that
        inversion is what turned a slow Hypha into a 22-minute outage, because
        the remedy for eviction (disconnect and rebuild) applied to a healthy
        registration destroys it.

        So this deliberately fails CLOSED: an unrecognised error answers False
        and nothing is torn down. The cost of that direction is an eviction we
        do not notice until a later probe, which is why the caller counts
        timeouts and exposes the count rather than only logging it. Matching a
        server-side message format will rot across Hypha versions, and when it
        does, it rots towards leaving a working service alone.

        THE DEFINITION NOW LIVES IN ONE PLACE —
        ``bioengine.utils.registration_verdict.is_definitive_absence``. An app
        that registers its own service under a pinned client id asks exactly
        this question and had its own copy, which had already drifted wider.
        This method stays as the name its call sites and arms use, and delegates
        so the two layers cannot diverge again.
        """
        return is_definitive_absence(exc)

    async def _collect_renewed_token(self) -> None:
        """Adopt a replacement Hypha token the worker has left for us.

        The proxy cannot mint its own: ``generate_token`` requires admin on the
        target workspace and this replica holds ``read_write``, so Hypha answers
        ``PermissionError: Only admin can generate token.`` The worker decides
        when a token is due and deposits the replacement in the proxy actor; all
        that is left here is to collect it. See
        ``BioEngineProxyActor.take_pending_token`` and
        ``BioEngineAppsManager._renew_proxy_tokens``.

        Advisory. A failure here leaves the existing token in place and the next
        tick tries again, which is the right shape: there are days of margin,
        and failing the replica over a renewal that can be retried would be a
        worse outcome than the expiry this prevents.
        """
        handle = getattr(self, "_proxy_actor_handle", None)
        if handle is None:
            return

        try:
            pending = await handle.take_pending_token.remote(self.application_id)
        except Exception as e:
            logger.warning(
                f"⚠️ Could not check for a renewed Hypha token for "
                f"'{self.application_id}': {e}. Keeping the current token; the "
                f"next tick retries."
            )
            return

        if not pending:
            return

        self.proxy_service_token = pending["token"]
        self._token_issued_at = pending["issued_at"]
        self._token_ttl_seconds = pending["ttl_seconds"]
        # For the next connection. The open one is left alone, since Hypha asks for the
        # token only when a client connects, and closing it would take the answer away
        # from everybody who waits for one. If there is none, connect without waiting.
        if self.server is None or self._connection_lost:
            self._next_register_at = 0.0
        else:
            # Now, not at the next probe: until the worker reads this, it takes the token
            # for the old one and makes another.
            self._report_service_registration(not self._registration_absent)
        logger.info(
            f"🔑 Collected a renewed Hypha token for '{self.application_id}' "
            f"({self._token_ttl_seconds / 3600:.0f} h) for its next connection."
        )

    async def _apply_sibling_gate(self) -> None:
        """Gate the Hypha service on every sibling deployment being serviceable.

        The sibling status is read out-of-band from the Serve controller, so the
        check never issues an in-band request and a saturated app can neither
        block nor fail it.
        """
        states = await self._sibling_states()

        if not self.entry_deployment_ready:
            if states and all(_is_serviceable(*s) for s in states.values()):
                self.entry_deployment_ready = True
                for dep in states:
                    self._dep_seen_ready[dep] = True
                logger.info(
                    f"✅ All deployments of app '{self.application_id}' are serviceable."
                )
            else:
                pending = (
                    [dep for dep, s in states.items() if not _is_serviceable(*s)]
                    if states
                    else "unknown"
                )
                logger.info(
                    f"⏳ Waiting for app '{self.application_id}' deployments to run "
                    f"(pending: {pending})."
                )
            return

        if states is None:
            return

        # Deregister so the service disappears from Hypha, and re-gate. The
        # outage stays visible in the app status via the down deployment
        # itself, so the proxy need not fail its own health.
        for dep, (running, status) in states.items():
            if _is_serviceable(running, status):
                self._dep_seen_ready[dep] = True
            elif self._dep_seen_ready.get(dep):
                logger.error(
                    f"❌ Deployment '{dep}' of app '{self.application_id}' has "
                    f"no RUNNING replica and is not serviceable (status: "
                    f"{status}). Deregistering Hypha service until it recovers."
                )
                await self._deregister_services()
                return

    async def _rotate_webrtc_state(self) -> None:
        """Rotate TURN credentials before they expire and sweep abandoned peers.

        Both halves swallow their own failures: a stale ICE list or an
        un-swept peer is better than taking the replica down, which is what
        raising from here used to risk.
        """
        try:
            await self._refresh_ice_if_expiring()
        except Exception as e:
            logger.warning(
                f"⚠️ ICE credential refresh raised for '{self.application_id}': {e}. "
                f"Existing credentials remain in place; will retry next tick."
            )

        try:
            await self._sweep_stale_peer_connections()
        except Exception as e:
            logger.warning(
                f"⚠️ Peer-connection sweep raised for '{self.application_id}': {e}. "
                f"Will retry next tick."
            )

    def _note_inplace_failure(self, stage: str, error: BaseException) -> None:
        """Count a CONFIRMED in-place failure and escalate once it is hopeless.

        ``_registration_absent`` is intentionally LEFT SET so the next tick
        retries — but not forever. If the cause is a connection Hypha has
        actually reaped, re-asserting on it can never succeed, and retrying
        every ``_REREGISTER_BACKOFF_S`` would be an unrecoverable state with no
        path back to the full rebuild. After ``_INPLACE_FAILURES_BEFORE_REBUILD``
        attempts we stop insisting the connection is fine and hand it over.

        ``stage`` names which call failed, because the two read differently:
        the re-assert itself raising, and the server declining to confirm it.
        The exception type is included because ``str(TimeoutError())`` is the
        empty string, which would otherwise log a bare colon.

        A confirmable failure also resets the slow-verify counter: the server
        answered, so what it answered is the thing to act on.
        """
        self._verify_timeouts = 0
        self._inplace_failures += 1
        detail = f"{type(error).__name__}: {error}"
        if self._inplace_failures >= _INPLACE_FAILURES_BEFORE_REBUILD:
            logger.warning(
                f"⚠️ In-place re-registration for '{self.application_id}' "
                f"failed {self._inplace_failures} times ({stage}); escalating "
                f"to a full client rebuild: {detail}"
            )
            self._registration_absent = False
            self._inplace_failures = 0
            self._connection_lost = True
        else:
            logger.warning(
                f"⚠️ In-place re-registration for '{self.application_id}' "
                f"failed ({self._inplace_failures}/"
                f"{_INPLACE_FAILURES_BEFORE_REBUILD}, {stage}); retrying in "
                f"{_REREGISTER_BACKOFF_S}s: {detail}"
            )

    async def _rebuild_client(self) -> None:
        """Connect to Hypha again and register, not more often than the backoff allows."""
        if time.time() < self._next_register_at:
            return
        async with self._registration_lock:
            try:
                await self._register_services()
            except Exception as e:
                if self._is_permanent_registration_error(e):
                    logger.error(
                        f"❌ Hypha registration for '{self.application_id}' failed "
                        f"permanently and will not be retried: {e}"
                    )
                    self._registration_failure = e
                else:
                    logger.warning(
                        f"⚠️ Hypha registration for '{self.application_id}' failed; "
                        f"retrying in {_REREGISTER_BACKOFF_S}s: {e}"
                    )
                    # From now, not from the start: a slow server takes longer than
                    # the backoff for one attempt.
                    self._next_register_at = time.time() + _REREGISTER_BACKOFF_S
                return

            # Before the question: if the worker asks for a rebuild meanwhile, it counts.
            self._connection_lost = False
            # A server that has removed our client refuses the service without an error.
            verdict, error = await self._ask_for_our_service()
            if verdict is RegistrationVerdict.ABSENT:
                logger.warning(
                    f"⚠️ Hypha does not have the service of '{self.application_id}' "
                    f"right after its registration on a new connection; connecting "
                    f"again in {_REREGISTER_BACKOFF_S}s: {error}"
                )
                self._connection_lost = True
                self._next_register_at = time.time() + _REREGISTER_BACKOFF_S
                return
            if verdict is RegistrationVerdict.PRESENT:
                logger.info(
                    f"✅ Successfully registered WebSocket service for "
                    f"'{self.application_id}' with ID: {self.websocket_service_id}"
                )
            else:
                logger.warning(
                    f"⚠️ Registered '{self.websocket_service_id}', but Hypha has not "
                    f"confirmed it yet; the next probe asks again: "
                    f"{type(error).__name__}: {error}"
                )
            self._probe_due_at = time.time() + _REACHABILITY_PROBE_INTERVAL_S
            self._next_register_at = 0.0
            self._report_service_registration(True)

    async def _ask_for_our_service(
        self,
    ) -> Tuple[RegistrationVerdict, Optional[BaseException]]:
        """Ask the server, not ourselves, whether it has our service."""
        verdict, error, _ = await verify_registration(
            lambda: self.server.get_service_info(self.websocket_service_id),
            timeout=_PROBE_TIMEOUT_S,
        )
        return verdict, error

    async def _maintenance_tick(self) -> None:
        """One pass of connection upkeep. Never raises.

        Kept separate from the sleeping loop so it can be driven directly.
        """
        # Ahead of the readiness gate: counts taken before a sibling dropped out
        # must still reach disk.
        await self._flush_usage()

        if not self.entry_deployment_ready:
            # Not serviceable yet, or deregistered because a sibling went down.
            # ``_apply_sibling_gate`` owns that latch, ahead of this in the loop.
            return

        await self._collect_renewed_token()

        needs_registration = (
            self.server is None
            or self.websocket_service_id is None
            or self._connection_lost
        )

        if needs_registration:
            await self._rebuild_client()
            return

        # Hypha answered that our services are gone while the CONNECTION is
        # still good. Re-assert them on the connection we already hold: no
        # disconnect, so there is no window in which the service is
        # unregistered — where the old path cost 23-44 s of absence per cycle
        # (#1061), this costs none. Kept as its own branch rather than folded
        # into ``needs_registration`` above, because that branch calls
        # ``_register_services()`` with no arguments, which is exactly the
        # destructive rebuild being removed here.
        if self._registration_absent:
            now = time.time()
            if now < self._next_register_at:
                return
            self._next_register_at = now + _REREGISTER_BACKOFF_S
            refused = False
            # Same lock as the full rebuild: an in-flight rebuild and an
            # in-place re-assert must not interleave on ``self.server``.
            async with self._registration_lock:
                # THE REGISTER AND THE VERIFY GET SEPARATE ``try`` BLOCKS, and
                # that separation is load-bearing rather than cosmetic. hypha_rpc
                # rejects a timed-out RPC with the builtin ``TimeoutError``,
                # which on Python 3.11 IS ``asyncio.TimeoutError`` — the very
                # type the slow-verify branch below catches. Sharing one
                # ``try`` therefore made a timed-out REGISTER (exactly what a
                # half-dead connection does) log "Hypha did not answer the
                # verify" when no verify had run, and raised its escalation
                # from three cycles to six.
                stage = "the re-assert itself"
                try:
                    await self._register_services(reuse_connection=True)
                except Exception as e:
                    self._note_inplace_failure(stage, e)
                    return

                stage = "the server's confirmation"
                # THE CLASSIFICATION COMES FROM THE SHARED HELPER, not from a
                # second copy of it here. An app that registers its own service
                # asks the same question one layer up, and two copies of
                # "absence before timeout before the rest" drift -- they already
                # had, on the substring test. The POLICY below stays
                # proxy-specific, because what to do with the answer differs:
                # this path rebuilds a client, an app re-registers in place.
                #
                # One deliberate behaviour change, not a refactor: the helper
                # reports a call that RETURNS None as ABSENT, where the old
                # ``try`` body treated any non-raising return as confirmation.
                # Reading a non-raising call as a registration that took is the
                # exact bug this verify was added to close, so the stricter
                # reading is the correct one here.
                verdict, verify_error = await self._ask_for_our_service()
                if verdict is RegistrationVerdict.PRESENT:
                    # A REGISTER THAT DID NOT RAISE IS NOT A REGISTER THAT
                    # WORKED, and treating it as one cost a 10-minute KTH
                    # outage of the public model runner. When Hypha has reaped this
                    # client's server-side record while leaving the socket
                    # open, ``register_service`` still returns normally: it
                    # writes this client's own ``_services`` dict and notifies
                    # a connection the server no longer has a record for.
                    # Serve stays HEALTHY and cached handles keep working, so
                    # nothing else notices either.
                    #
                    # The loop that follows was self-sustaining BECAUSE THE
                    # THING THAT WOULD BREAK IT WAS RESET BY THE THING THAT
                    # SHOULD TRIP IT: the success path zeroed
                    # ``_inplace_failures``, so the escalation below — which
                    # only ever counted exceptions — could never reach
                    # _INPLACE_FAILURES_BEFORE_REBUILD. Production showed nine
                    # cycles under a three-cycle threshold, which is only
                    # arithmetically possible if the counter resets each cycle.
                    #
                    # So ASK THE SERVER before believing ourselves. This is the
                    # same question the probe asks, and a definitive absence
                    # here means the re-assert did not take. The ask itself is
                    # the shared helper's, above.
                    # Cleared HERE and only here, and only now that the server
                    # has confirmed it. ``_reset_server_connection`` is what
                    # clears ``_connection_lost``, and this path deliberately
                    # does not call it — so without this line the flag would
                    # stay set and every later tick would re-register for the
                    # life of the replica.
                    self._registration_absent = False
                    self._inplace_failures = 0
                    # Reset HERE as well, or "consecutive" is a lie: five slow
                    # verifies in one episode, a confirmed one, then a single
                    # slow verify in a later episode would read as six in a row
                    # and tear down a connection that was fine.
                    self._verify_timeouts = 0
                    self._probe_due_at = time.time() + _REACHABILITY_PROBE_INTERVAL_S
                    self._next_register_at = 0.0
                    self._report_service_registration(True)
                    # Logged only on the confirmed path, so the success line
                    # can no longer outrun the fact.
                    logger.info(
                        f"✅ Re-asserted Hypha services for '{self.application_id}' "
                        f"in place, without dropping the connection"
                    )
                elif verdict is RegistrationVerdict.UNANSWERED:
                    # A SLOW VERIFY IS NOT A FAILED RE-ASSERT, and must not be
                    # counted as one. The probe's whole rule is that a timeout
                    # means the server did not answer, NOT that the service is
                    # gone; counting it here would put back exactly what that
                    # rule removed — a slow Hypha tearing down a connection
                    # that was fine.
                    #
                    # It cannot be free either. We are in the believed-absent
                    # state, so never being able to confirm is its own stuck
                    # state, just a much less likely one. Hence a separate and
                    # deliberately looser counter.
                    self._verify_timeouts += 1
                    if self._verify_timeouts >= _VERIFY_TIMEOUTS_BEFORE_REBUILD:
                        logger.warning(
                            f"⚠️ Hypha did not answer the re-assert verify for "
                            f"'{self.application_id}' {self._verify_timeouts} "
                            f"times running, so the re-assert can neither be "
                            f"confirmed nor ruled out; escalating to a full "
                            f"client rebuild"
                        )
                        self._registration_absent = False
                        self._inplace_failures = 0
                        self._verify_timeouts = 0
                        self._connection_lost = True
                    else:
                        logger.warning(
                            f"⚠️ Hypha did not answer the re-assert verify for "
                            f"'{self.application_id}' within "
                            f"{_PROBE_TIMEOUT_S}s "
                            f"({self._verify_timeouts}/"
                            f"{_VERIFY_TIMEOUTS_BEFORE_REBUILD}). NOT counting "
                            f"it as a failed re-assert: a slow server is not an "
                            f"absent registration. Retrying in "
                            f"{_REREGISTER_BACKOFF_S}s"
                        )
                elif verdict is RegistrationVerdict.UNREACHABLE:
                    # Something answered fast and badly, which is a confirmed
                    # in-place failure.
                    self._note_inplace_failure(
                        stage, verify_error or RuntimeError(verdict.value)
                    )
                else:
                    # ABSENT right after our register: the server has removed this
                    # client and refuses every service on this connection, so another
                    # try cannot work. The service is gone for its users already, so a
                    # rebuild takes nothing from them.
                    logger.warning(
                        f"⚠️ Hypha does not have the service of "
                        f"'{self.application_id}' right after its registration, so "
                        f"it has removed this client; connecting again now: "
                        f"{verify_error}"
                    )
                    self._registration_absent = False
                    self._inplace_failures = 0
                    self._verify_timeouts = 0
                    self._connection_lost = True
                    self._next_register_at = 0.0
                    refused = True
            if refused:  # Outside the lock, which the rebuild takes itself.
                await self._rebuild_client()
            return

        if time.time() < self._probe_due_at:
            return
        # Ask whether Hypha still knows our service, not merely whether the
        # socket answers: a freeze long enough for Hypha to evict the client
        # leaves the socket open from this side, so an echo keeps succeeding
        # against a server that has dropped the registration.
        #
        # The four-way classification is the SHARED one, so this layer and an
        # app that registers its own service cannot drift apart on what counts
        # as gone. The remedies below stay exactly as they were.
        verdict, e, _ = await verify_registration(
            lambda: self.server.get_service_info(self.websocket_service_id),
            timeout=_PROBE_TIMEOUT_S,
        )
        if verdict is RegistrationVerdict.PRESENT:
            self._probe_due_at = time.time() + _REACHABILITY_PROBE_INTERVAL_S
            self._probe_timeouts_consecutive = 0
            # Re-assert rather than assume the record still says what we last
            # wrote: a successor's init-time claim replaces it with False, and
            # if that successor never registers nothing else would ever put it
            # back. Having just confirmed the address resolves, we are the
            # replica entitled to say so.
            #
            # Re-read the gate: the sibling gate can deregister us while the
            # probe above is in flight, and answering a question asked before that
            # would leave a deregistered app advertised with no path back —
            # every later tick returns at the gate.
            if self.entry_deployment_ready:
                self._report_service_registration(True)
        else:
            # Never a health-check failure either way — but WHICH remedy this
            # earns depends entirely on whether Hypha ANSWERED. Only a
            # definitive "Service not found" is evidence the registration is
            # gone. A timeout is the absence of an answer, and the old code's
            # single ``_connection_lost = True`` for both is what made a slow
            # Hypha self-amplifying: the probe timed out, the proxy
            # disconnected a registration that was fine, the rebuild took
            # 23-44 s against the already-slow server, and 60 s later the probe
            # timed out again.
            if verdict is RegistrationVerdict.ABSENT:
                logger.warning(
                    f"⚠️ Hypha reports '{self.websocket_service_id}' is not "
                    f"registered; re-asserting it on the existing connection: {e}"
                )
                self._registration_absent = True
            elif verdict is RegistrationVerdict.UNANSWERED:
                self._probe_timeouts += 1
                self._probe_timeouts_consecutive += 1
                if self._probe_timeouts_consecutive >= 2 and calls_an_old_manager(
                    self.server
                ):
                    # Not a slow server: nobody is there who could answer. The first
                    # time it may still be the library that is at it.
                    logger.warning(
                        f"⚠️ The Hypha calls of '{self.application_id}' go to a manager "
                        f"that is gone since the server was restarted; rebuilding the "
                        f"client"
                    )
                    self._probe_timeouts_consecutive = 0
                    self._connection_lost = True
                    return
                # Loud, and counted: this is the branch that does NOTHING, so
                # without a running total a server that is permanently too slow
                # to answer looks identical to a healthy one.
                logger.warning(
                    f"⚠️ Hypha did not answer the reachability probe for "
                    f"'{self.websocket_service_id}' within {_PROBE_TIMEOUT_S}s "
                    f"({self._probe_timeouts_consecutive} consecutive, "
                    f"{self._probe_timeouts} total). NOT rebuilding: a slow "
                    f"server is not a lost registration. {type(e).__name__}: {e}"
                )
                self._probe_due_at = time.time() + _REACHABILITY_PROBE_INTERVAL_S
            else:
                # ONLY a timeout earns the do-nothing branch. Anything else that
                # is not a definitive absence is a transport that answered
                # FAST and badly — and the commonest of those is a connection
                # hypha_rpc has already given up on: once it marks the socket
                # closed, every call raises ConnectionError("Connection is
                # closed") immediately, which is not a slow server and will
                # never recover on its own.
                #
                # Narrowing the previous behaviour to only the timeout case was
                # the point of #1061; widening it to swallow everything would
                # have left _connection_lost with no setter but token renewal,
                # so a dead transport would be retried in place for the life of
                # the replica while this logged "did not answer within 5.0s"
                # about an error that came back in 0 s. The rebuild stays
                # exactly where it was for every case except the one that was
                # shown to be harmful.
                logger.warning(
                    f"⚠️ Reachability probe for '{self.websocket_service_id}' "
                    f"failed without answering and without timing out; "
                    f"rebuilding the client: {type(e).__name__}: {e}"
                )
                self._connection_lost = True

    async def _maintenance_loop(self) -> None:
        # Started here rather than from the constructor, and deliberately:
        # the watchdog ends the process, so it must not exist for an instance
        # nobody is actually serving from. Reaching this line means Serve
        # scheduled the loop on a live replica. Measured 2026-11-14 — starting
        # it in __init__ instead left a thread behind in unit tests that
        # construct a real proxy, and it killed the test process after the run
        # (tests/apps/test_service_id_registration_gate.py: 28 passed, exit 1).
        if self._liveness_thread is None:
            self._liveness_thread = threading.Thread(
                target=self._liveness_watchdog,
                name=f"bioengine-liveness-{self.application_id}",
                daemon=True,
            )
            self._liveness_thread.start()

        while True:
            # The gate runs first: it owns ``entry_deployment_ready``, which the
            # tick returns at. All three used to be driven by check_health.
            for step in (
                self._apply_sibling_gate,
                self._maintenance_tick,
                self._rotate_webrtc_state,
            ):
                try:
                    await step()
                except asyncio.CancelledError:
                    raise
                except Exception as e:
                    logger.warning(
                        f"⚠️ Hypha maintenance step '{step.__name__}' raised "
                        f"for '{self.application_id}': {e}"
                    )
            if self._registration_failure is not None:
                return
            await asyncio.sleep(_MAINTENANCE_TICK_S)

    def _ensure_maintenance_task(self) -> None:
        """Start the maintenance loop, or restart it if it ever exited."""
        if self._maintenance_task is None or self._maintenance_task.done():
            if self._registration_failure is not None:
                return
            self._maintenance_task = asyncio.get_event_loop().create_task(
                self._maintenance_loop()
            )

    # ===== Ray Serve Health Check =====
    # Implements periodic health checks for Ray Serve.

    async def _sibling_states(self) -> Optional[Dict[str, Tuple[int, str]]]:
        """``(RUNNING replica count, deployment status)`` for every sibling
        deployment (all deployments in this app but the proxy itself), read
        out-of-band from the Serve controller.

        The controller already health-checks every replica; this reads that
        collected state and never issues an in-band request, so a saturated app
        can't affect the reading or count against ``max_ongoing_requests``.
        Returns ``None`` when the status can't be determined (controller
        mid-restart, app not yet in the view, or a previous read still
        outstanding) — the caller treats ``None`` as "unknown" and never
        deregisters on it.

        The status is carried because the replica count alone cannot separate a
        deployment idling at ``min_replicas: 0`` from one that crashed to zero.

        At most one read is in flight at a time. ``serve.status()`` is sync and
        runs in the user-code executor, which the proxy sizes at 5 threads
        (``num_cpus: 0``), and Ray re-arms the health check without cancelling
        the abandoned one — so an unguarded read parks a thread per probe period
        until the pool is exhausted, after which later calls block in the
        executor queue with no log signature at all.

        Suppressing the duplicate dispatch alone would trade that for a silent
        permanent failure: the replica would report "unknown" promptly forever
        and never finish gating. So an outstanding read is only tolerated while
        the executor job itself is still running *and* inside
        ``_SIBLING_READ_DEADLINE_S``. Past that the controller read is genuinely
        wedged, and ``_liveness_watchdog`` reads the same two attributes off the
        event loop and ends the replica — bounded, named in the log, and reached
        without exhausting the pool first.

        A job that has *finished* while the coroutine has not resumed is the
        other case entirely — the event loop is starved, the replica is fine,
        and condemning it would destroy healthy capacity. That reports unknown
        for as long as the starvation lasts and clears itself when the abandoned
        coroutine finally resumes.
        """
        from ray import serve as _serve

        if self._sibling_read_started_at is not None:
            elapsed = time.monotonic() - self._sibling_read_started_at
            logger.debug(
                f"Sibling status read for '{self.application_id}' still "
                f"outstanding after {elapsed:.1f}s (executor job "
                f"{'running' if self._sibling_read_job_running else 'finished'}); "
                f"reporting unknown rather than queueing another."
            )
            return None

        if self._own_deployment_name is None:
            try:
                self._own_deployment_name = _serve.get_replica_context().deployment
            except Exception:
                self._own_deployment_name = None

        def _query() -> Optional[Dict[str, Tuple[int, str]]]:
            app = _serve.status().applications.get(self.application_id)
            if app is None:
                return None
            states: Dict[str, Tuple[int, str]] = {}
            for name, deployment in app.deployments.items():
                if name == self._own_deployment_name:
                    continue
                running = sum(
                    count
                    for state, count in deployment.replica_states.items()
                    if str(getattr(state, "value", state)) == "RUNNING"
                )
                status = str(getattr(deployment.status, "value", deployment.status))
                states[name] = (running, status)
            return states

        def _read() -> Optional[Dict[str, Tuple[int, str]]]:
            try:
                try:
                    return _query()
                except Exception:
                    # A restarted Serve controller leaves serve.status() wedged
                    # on a dead cached client handle; drop it so the retry
                    # reconnects.
                    _serve.context._set_global_client(None)
                    return _query()
            finally:
                # Set from the executor thread; the guard above reads it to tell
                # a wedged controller from a starved loop.
                self._sibling_read_job_running = False

        self._sibling_read_started_at = time.monotonic()
        self._sibling_read_job_running = True
        try:
            loop = asyncio.get_event_loop()
            return await loop.run_in_executor(None, _read)
        except Exception as e:
            logger.debug(
                f"Could not read sibling status for '{self.application_id}': {e}"
            )
            return None
        finally:
            self._sibling_read_started_at = None
            self._sibling_read_job_running = False

    def _unrecoverable_reason(self) -> Optional[str]:
        """Why this replica can never serve again, or ``None`` while it can.

        Read from the watchdog thread, so it must touch plain attributes only
        and never await. Both conditions are latched or timestamped state
        rather than a liveness probe: neither asks whether the event loop is
        currently free, which is exactly why a saturated data path cannot
        trigger them.
        """
        if self._registration_failure is not None:
            return (
                f"Hypha service registration for '{self.application_id}' failed "
                f"permanently: {self._registration_failure}"
            )

        started_at = self._sibling_read_started_at
        if started_at is not None and self._sibling_read_job_running:
            elapsed = time.monotonic() - started_at
            if elapsed > _SIBLING_READ_DEADLINE_S:
                return (
                    f"Serve controller status read for '{self.application_id}' "
                    f"has been outstanding for {elapsed:.0f}s "
                    f"(deadline {_SIBLING_READ_DEADLINE_S:.0f}s); the controller "
                    f"is not answering."
                )

        return None

    def _liveness_watchdog(self) -> None:
        """Condemn this replica off the event loop, or not at all.

        ``ProxyDeployment`` deliberately defines no ``check_health``. Ray Serve
        dispatches a user health check onto the user-code event loop
        (``asyncio.run_coroutine_threadsafe``), so while that loop relays a
        WebRTC bulk transfer the check cannot be answered and the replica is
        condemned for being busy -- measured, and independent of what the check
        body does. With no user health check defined Serve skips the user
        callable entirely and a saturated replica survives.

        That leaves the app-level signal to this thread, which is not on the
        loop and so is not starved by it. Termination skips ``__del__``, which
        matches what a failed Serve health check already did.
        """
        while True:
            time.sleep(_LIVENESS_WATCHDOG_TICK_S)
            try:
                reason = self._unrecoverable_reason()
            except Exception:
                continue
            if reason is None:
                continue
            logger.error(f"\u274c {reason} Terminating replica.")
            for handler in list(logger.handlers) + list(logging.root.handlers):
                try:
                    handler.flush()
                except Exception:
                    pass
            os._exit(1)

    async def __del__(self) -> None:
        """Free the Hypha client_id before Ray Serve tears the replica down.

        Ray Serve awaits async destructors on replica shutdown. Unregistering
        the services and disconnecting here means the client_id is released
        immediately — the next replica (rolling update, health-driven restart,
        node reschedule) can reconnect under the same stable id without
        hitting 'Client already exists and is active'.
        """
        if self._maintenance_task is not None:
            self._maintenance_task.cancel()
            self._maintenance_task = None
        await self._flush_usage()
        try:
            await self._deregister_services()
        except Exception as e:
            logger.warning(f"⚠️ __del__ deregister failed: {e}")
        had_server = self.server is not None
        await self._reset_server_connection()
        if had_server:
            logger.info(
                f"👋 Disconnected Hypha client '{self.client_id}' on replica shutdown."
            )


if __name__ == "__main__":

    class MockMethod:
        def __init__(self, name: str):
            self.name = name

        async def remote(self, *args, **kwargs):
            print(
                f"Mocked method '{self.name}' called with args={args}, kwargs={kwargs}"
            )
            return {"status": "success", "data": "mocked data"}

    class MockHandle:
        def __getattr__(self, name):
            return MockMethod(name)

    # Example usage of ProxyDeployment
    async def test_proxy_deployment():
        rtc_deployment_class = ProxyDeployment.func_or_class
        entry_deployment_handle = MockHandle()
        method_schema = {
            "name": "test_method",
            "description": "A test method for demonstration",
            "parameters": {
                "properties": {"test": {"description": "test", "type": "string"}},
                "required": ["test"],
                "type": "object",
            },
        }

        server_url = "https://hypha.aicell.io"
        token = os.environ["HYPHA_TOKEN"]
        worker_client = await connect_to_server(
            {
                "server_url": server_url,
                "token": token,
            }
        )
        workspace = worker_client["config"]["workspace"]
        worker_client_id = worker_client["config"]["client_id"]

        deployment = rtc_deployment_class(
            application_id="test-app",
            application_name="Test Application",
            application_description="A test application for demonstration",
            app_data={},
            entry_deployment_handle=entry_deployment_handle,
            method_schemas=[method_schema],
            max_ongoing_requests=10,
            server_url=server_url,
            workspace=workspace,
            proxy_service_token_issued_at=time.time(),
            proxy_service_token_ttl_seconds=3600 * 12,
            worker_client_id=worker_client_id,
            authorized_users=["*"],
            proxy_actor_name="mock_actor",
            debug=True,
        )

        await deployment._maintenance_tick()

        print("Deployment is healthy and services are registered")

    asyncio.run(test_proxy_deployment())
