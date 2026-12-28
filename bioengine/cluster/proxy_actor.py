import functools
import logging
import os
import re
import threading
import time
import json
import http.client
import urllib.request
from dataclasses import asdict, is_dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import ray
from ray.util.state import StateApiClient, get_log

from bioengine._app.mixin import PROXY_TOKEN_KEY
from bioengine.cluster._ray_compat import (
    GcsClientOptions,
    GlobalState,
    get_dashboard_url_fallback,
)
from ray.util.state.common import (
    DEFAULT_LIMIT,
    DEFAULT_RPC_TIMEOUT,
    ListApiOptions,
    StateResource,
)
from ray.util.state.exception import RayStateApiException, ServerUnavailable

logger = logging.getLogger("ray")

#: For each of the three lists of what is pending. The worker waits for the whole state of
#: the cluster no longer than ``CLUSTER_STATE_TIMEOUT_S``, so all three have to fit into it.
#: A list may be read twice, so do not raise this without counting. Ray takes off a second.
_PENDING_LIST_TIMEOUT_S = 4

#: How many DEAD actors one death-cause query may return. The query is filtered
#: to dead actors and the result is intersected with this deployment's own
#: replicas, so this is a safety bound on the response size rather than a tuning
#: knob: 94 dead replicas were measured on a single live worker, so the ceiling
#: is set well above the largest number actually seen.
_DEAD_ACTOR_QUERY_LIMIT = 10_000

#: How many bytes of ONE log stream a single actor-log read may RETURN.
#:
#: ⚠ IT BOUNDS WHAT IS RETAINED AND RETURNED, NOT WHAT IS TRANSFERRED. Review
#: caught an earlier version of this comment claiming it bounded "the read",
#: which is false and worth stating plainly because the distinction decides how
#: expensive ``tail=-1`` is. Every chunk is still pulled over HTTP from the log
#: agent; this constant only caps how much of it is kept. So ``-1`` on a replica
#: with a 500 MiB ``.err`` transfers all 500 MiB -- twice per replica, once per
#: stream -- and ``requests.get`` in Ray's ``get_log`` passes no client timeout.
#: Before the whole-stream read, a single ``next()`` transferred 64 KiB. Bounding
#: the transfer as well would mean abandoning the stream partway, which returns a
#: silently partial log, so the trade-off is deliberate and the cost is
#: documented wherever ``-1`` is: it reads the whole file and can be slow on a
#: long-lived replica.
#:
#: What this constant is for is the reply and this actor's memory. Ray rotates
#: each worker log at ``LOGGING_ROTATE_BYTES = 512 * 1024 * 1024`` with 5 backups
#: (``ray/_common/ray_constants.py``, ray 2.55.1), so ONE replica's ``.out`` file
#: can be half a gigabyte, and ``get_app_status`` reads two streams for every
#: replica of every deployment of every application. Holding all of that and then
#: serialising it into one RPC reply is not a reply anyone receives.
#:
#: 4 MiB is 64x the 64 KiB that a whole-file read in fact returned before this
#: limit existed -- the first chunk and nothing more -- and 128x below Ray's own
#: rotation ceiling. The largest real stream measured while this was written was
#: a few hundred lines, so it is far above anything seen in practice.
#:
#: When it does bite, the OLDEST bytes are the ones dropped and the first line
#: says how many bytes went. It is a stated limit, not a silent one.
#:
#: The stream then resumes at a whole line WHENEVER ONE SURVIVES. Two details
#: make that hold as far as it does. The trim is keyed on whether any bytes were
#: dropped, not on whether the retained total came out over this number -- those
#: differ, because the whole-chunk eviction stops at ``>=`` and so can leave the
#: total exactly here, where a trim conditioned on ``> this`` is skipped just
#: when the front has in fact been cut. And it is skipped when the last dropped
#: byte was itself a newline, since the retained bytes then already begin on a
#: whole line and trimming would discard an intact one.
#:
#: What it does NOT guarantee: a single line longer than the retained window
#: leaves no newline to trim to, so the stream opens mid-line -- possibly on
#: U+FFFD, from a split multi-byte character. Nothing is dropped silently, the
#: omitted-bytes line is still there, but that first line is a fragment. One
#: Ray log line is normally well under a megabyte; a multi-megabyte single line
#: means something upstream printed a payload rather than a message.
_MAX_LOG_BYTES_PER_STREAM = 4 * 1024 * 1024

date_format = "%Y-%m-%d %H:%M:%S %Z"


def _mask_secret_env_vars(value: Any) -> Any:
    """Replace every ``env_vars`` value found anywhere in ``value``.

    A detailed Ray state record carries the pending actor/task/job's entire
    runtime env, ``env_vars`` included, under a different key for each
    record type: ``serialized_runtime_env`` (actors, holding JSON as a
    string), ``runtime_env_info`` (tasks) and ``runtime_env`` (jobs). This
    walks the record rather than naming those keys, so neither a Ray rename
    nor a fourth record type can silently reopen the leak.

    Every value is masked, not only the ``_``-prefixed ones that
    ``AppBuilder`` marks as injected secrets and that
    ``ApplicationManager._filter_secret_env_vars`` recognises: a disclosure
    boundary should not depend on a naming convention applied in another
    module. Keys survive, so the rest of the runtime env stays readable for
    diagnosing a stuck deploy.
    """
    if isinstance(value, dict):
        return {
            key: (
                {name: "*****" for name in entry}
                if key == "env_vars" and isinstance(entry, dict)
                else _mask_secret_env_vars(entry)
            )
            for key, entry in value.items()
        }
    if isinstance(value, list):
        return [_mask_secret_env_vars(entry) for entry in value]
    if isinstance(value, str) and "env_vars" in value:
        try:
            parsed = json.loads(value)
        except ValueError:
            # Unparseable means its contents cannot be shown to be safe.
            return "*****"
        return json.dumps(_mask_secret_env_vars(parsed))
    return value


def _pending_records(records: List[Any]) -> List[Dict[str, Any]]:
    """Convert Ray state records to masked dicts for the status payload.

    Every pending-resource collector goes through here so none of them can
    forget the masking. ``asdict`` is not enough on its own: ``JobState`` is
    a pydantic model, not a dataclass, and ``asdict`` raises on it.
    """
    return [
        _mask_secret_env_vars(asdict(record) if is_dataclass(record) else record.dict())
        for record in records
    ]


def _touch_on_call(method: Callable) -> Callable:
    """Decorator that updates ``self._last_called_at`` on every method invocation.

    Used to drive the actor's idle self-eviction timer: any public method
    that gets called from outside the actor counts as activity and resets
    the clock. Internal helpers (whose names start with ``_``) are not
    wrapped — they are reached only via calls that already touched the
    timer at the public-method boundary.

    ⚠ ``@ray.method(...)`` MUST GO *BELOW* THIS DECORATOR, NOT ABOVE IT.
    It looks backwards and it is load-bearing. Ray collects a method's
    ``@ray.method`` metadata in ``_ActorClassMethodMetadata.create``, which
    calls ``inspect.unwrap(method)`` first. ``functools.wraps`` below sets
    ``__wrapped__``, so that unwrap walks straight past the wrapper to the
    undecorated function — and if ``@ray.method`` sat on top, the attribute it
    set would be on the wrapper, which Ray has just discarded.

    MEASURED on Ray 2.55.1: with ``@ray.method(concurrency_group="reads")``
    written ABOVE ``@_touch_on_call`` on 15 methods,
    ``__ray_metadata__.method_meta.concurrency_group_for_methods`` held exactly
    ONE entry — ``get_gpu_memory_sizing``, the only one of the 15 with no
    ``@_touch_on_call`` and therefore no ``__wrapped__``. The other 14
    assignments were silently dropped while each function still reported
    ``__ray_concurrency_group__ == "reads"``, so reading the attribute off the
    method confirms nothing. Below the decorator, all 15 appear. Assert the
    MAP, which is what Ray dispatches on; see
    ``test_the_proxy_actor_widens_reads_but_not_mutators``.
    """

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        self._last_called_at = time.time()
        return method(self, *args, **kwargs)

    return wrapper


# How many of this actor's read-only methods may run at once.
#
# Ray gives an actor ONE worker thread unless told otherwise, and every method
# here is a plain ``def``, so without this a single slow read serialises every
# other caller behind it. A per-application status read reaches this actor three
# times, so a worker holding N applications can have up to 3N reads in flight;
# 16 covers the deployments these clusters actually run with room to spare.
#
# It is a BOUND, not an absence of one: the 17th concurrent read queues, so a
# fix described as "a stall no longer costs the other applications their status"
# is true up to this many simultaneous stalls and not beyond. That is a
# deliberate trade — an unbounded group would let a pathological fan-out spawn
# threads without limit.
_READ_CONCURRENCY = 16


@ray.remote(
    num_cpus=0,
    resources={"node:__internal_head__": 0.001},
    max_restarts=-1,  # Allow unlimited restarts
    # Read-only methods run in their own group so a slow one cannot hold the
    # thread every other caller needs. MUTATORS ARE DELIBERATELY LEFT IN THE
    # DEFAULT GROUP, which Ray keeps strictly serialised: that is what
    # ``claim_service_registration`` relies on, and widening it would break the
    # mutual exclusion its whole purpose is to provide.
    #
    # MEASURED on Ray 2.55.1 (the shipping pin is ``>=2.53.0,<3.0.0``), with a
    # sync actor shaped like this one: reads in a widened group returned while a
    # default-group call was blocked; three 0.4s reads completed in 0.49s on
    # three DISTINCT threads; and a default-group method did NOT run while
    # another default-group call was blocked. The second of those is why
    # ``_state_lock`` exists — see ``__init__``.
    concurrency_groups={"reads": _READ_CONCURRENCY},
)
class BioEngineProxyActor:
    """
    Ray actor for monitoring cluster resources and deployment state.

    This actor provides a centralized way to query the Ray cluster for resource
    availability, node information, and deployment status. It acts as a "cluster
    dashboard" that other components can use to make informed decisions about
    resource allocation and scaling.

    Key Features:
    • Real-time cluster resource monitoring (CPU, GPU, memory)
    • Node-by-node resource breakdown with IP addresses
    • Pending resource tracking (jobs, actors, tasks)
    • Deployment replica status monitoring
    • SLURM job integration for HPC environments

    The actor runs on the head node with minimal resource requirements and
    automatically restarts if it fails.
    """

    # Idle self-eviction: if no public method has been called for this long
    # the actor terminates itself. Workers heartbeat via get_cluster_state()
    # in their monitor loop, so under normal use the timer is always reset
    # well within this window. Reaches the threshold only when every worker
    # that was using this version has stopped using it for an extended
    # period (e.g. all workers upgraded to a different version).
    IDLE_EVICTION_SECONDS: float = 24 * 60 * 60  # 24 hours
    IDLE_CHECK_INTERVAL_SECONDS: float = 10 * 60  # 10 minutes

    # Freshness window for a GPU replica's pushed cuMemGetInfo sample. Beyond
    # it a GPU node's used-VRAM reports "NA" (idle / no live reporter). Sized
    # for ~3 missed Serve health cadences (~10s each).
    GPU_SAMPLE_STALE_SECONDS: float = 30

    def __getattr__(self, name: str):
        """Supply `_state_lock` to an instance whose `__init__` never ran.

        Python calls this only when normal attribute lookup has already failed,
        so a constructed actor never reaches it: `__init__` puts the lock in
        the instance dict. It exists for the 55 test files that build this
        actor with `object.__new__` to avoid needing a live Ray cluster.

        ⚠ WHY NOT A CLASS ATTRIBUTE, MEASURED on Ray 2.55.1 (the shipping pin).
        Ray cloudpickles the actor class BY VALUE to export it, and a
        `threading.RLock` in the class dict cannot be pickled, so
        `BioEngineProxyActor.remote(...)` dies with "Could not serialize the
        actor class ... cannot pickle '_thread.RLock' object" -- the whole
        status path, not just this lock. A module-level lock referenced from a
        method body fails the SAME way, also measured, because cloudpickle
        captures the globals a by-value class reaches. Only a per-instance
        lock survives export, and only this fallback keeps `object.__new__`
        construction working alongside it.

        `dict.setdefault` rather than a check-then-set: it is atomic under the
        GIL, so concurrent first touches all get the SAME lock object (measured:
        24 threads, one object). A check-then-set would hand out several locks,
        each serialising against nothing.
        """
        if name == "_state_lock":
            return self.__dict__.setdefault(name, threading.RLock())
        raise AttributeError(
            f"{type(self).__name__!r} object has no attribute {name!r}"
        )

    def __init__(
        self,
        bioengine_version: str,
        exclude_head_node: bool = False,
        check_pending_resources: bool = False,
        dashboard_url: Optional[str] = None,
    ):
        """
        Initialize the proxy actor with Ray GCS connection and monitoring options.

        Sets up connections to Ray's Global Control Service (GCS) for querying
        cluster state and configures monitoring behavior.

        Args:
            bioengine_version: BioEngine version of the worker that constructed
                this actor. The worker reads its own ``bioengine.__version__``
                locally (where the package is properly pip-installed) and
                passes it in. The actor cannot rely on ``importlib.metadata``
                because BioEngine reaches the cluster via Ray's ``py_modules``
                upload, which adds the source to ``sys.path`` without
                installing dist-info — so a self-introspected version would
                always be ``None``.
            exclude_head_node: Skip head node in resource calculations (useful for worker-only metrics)
            check_pending_resources: Include pending jobs/actors/tasks in cluster state reports
            dashboard_url: Ray dashboard base URL (e.g. "http://127.0.0.1:8265"). When BioEngine
                starts the cluster (single-machine/SLURM modes), the caller knows the URL and
                passes it in. In external-cluster mode the caller passes None and the actor
                falls back to a private-API lookup via ``get_dashboard_url_fallback``.
        """
        # Get the GCS address via public API
        self.gcs_address = ray.get_runtime_context().gcs_address
        self.dashboard_url = dashboard_url
        self.bioengine_version: str = bioengine_version

        # Create GCS client options
        gcs_options = GcsClientOptions.create(
            self.gcs_address,
            None,
            allow_cluster_id_nil=True,
            fetch_cluster_id_if_nil=False,
        )

        # Initialize global state for cluster resources
        self.global_state = GlobalState()
        self.global_state._initialize_global_state(gcs_options)

        # Initialize the state API client for querying states
        self.state_api_client = StateApiClient(self.gcs_address)
        self.exclude_head_node = exclude_head_node
        self.check_pending_resources = check_pending_resources

        # Initialize per application actor ID tracking
        # Structure: {app_id: {deployment_name: {replica_id: (actor_id, timestamp, timezone)}}}
        self.application_replicas: Dict[
            str, Dict[str, Dict[str, Tuple[str, float, str]]]
        ] = {}

        # Baked artifact identity each replica booted with, pushed once at
        # replica init. Read out-of-band by the worker's status poll so the
        # stale-replica check never round-trips the data plane.
        # Structure: {app_id: {deployment_name: {replica_id: identity_dict}}}
        self.replica_identities: Dict[
            str, Dict[str, Dict[str, Dict[str, Optional[str]]]]
        ] = {}

        # Whether each application's ProxyDeployment currently has its Hypha
        # services registered, pushed by the proxy replica itself. A missing
        # entry means "never reported", which is not the same as False — an app
        # that predates this actor keeps serving without ever reporting here.
        # The replica id is kept so a departing replica cannot overwrite its
        # successor's verdict; see report_service_registration and
        # claim_service_registration.
        # Structure: {app_id: {"replica_id": str|None, "registered": bool,
        #                      "token_issued_at": float|None}}
        self.service_registrations: Dict[str, Dict[str, Any]] = {}

        # What an app says about the registration IT owns, as opposed to the
        # one the proxy owns above. An app that registers its own service under
        # a pinned client id can have that record reaped server-side while the
        # replica stays healthy and Serve stays RUNNING, and nothing re-asks
        # after startup — so the app re-checks and reports here.
        #
        # A SEPARATE dict on purpose. service_registrations answers "may the
        # worker advertise this app's proxy address", and the worker ACTS on a
        # False there. This record must never act: the whole point of routing it
        # here instead of through the app's health check is that Ray Serve's only
        # lever is replica replacement, which does not fix a server-side reap and
        # kills the RPC surface the fault is diagnosed with. Writing it into the
        # acting record would reinstate exactly that.
        #
        # Structure: {app_id: {"verdict": str, "checked_at": float,
        #                      "recoveries": int, "repairs_total": int,
        #                      "last_absence_at": float|None, "giving_up": bool,
        #                      "replica_id": str|None, "note": str|None}}
        self.app_self_registrations: Dict[str, Dict[str, Any]] = {}

        # Renewed Hypha tokens the worker has minted but no replica has picked
        # up yet. Deliberately NOT inside service_registrations: that record is
        # read by several getters and a future "return the whole record" change
        # would publish a live credential. Nothing here is readable except
        # take_pending_token, which consumes.
        # Structure: {app_id: {"token": str, "issued_at": float,
        #                      "ttl_seconds": float}}
        self._pending_tokens: Dict[str, Dict[str, Any]] = {}

        # Deploy-time secret env vars, held here so they never have to travel
        # in a replica's runtime_env — Ray writes a runtime_env verbatim into
        # every node's runtime_env_agent.log, which outlives the replica.
        # Unlike _pending_tokens this is read without consuming, because every
        # replica of the app needs it and a restarting replica needs it again;
        # get_app_secret_env_vars is the only reader and no status getter
        # touches it.
        # Structure: {app_id: {"HYPHA_TOKEN": str, ...}}
        self._app_secret_env_vars: Dict[str, Dict[str, str]] = {}

        self._cached_geo_location: Optional[Dict[str, Optional[Union[str, float]]]] = (
            None
        )

        # Last successful per-node GPU read (memory and device names) from the
        # Ray dashboard. The dashboard sits behind a KubeRay auth proxy where a
        # cold one-shot fetch can time out; a single miss must not erase the
        # cluster's (static) GPU capacity, which get_gpu_memory_sizing() needs
        # at deploy time. The
        # frequently-polled status path keeps this warm, so a deploy-time sizing
        # read reuses the last good snapshot instead of a fresh cold fetch.
        self._last_per_node_gpu_info: Dict[str, Dict[str, Any]] = {}

        # Real device-wide VRAM usage pushed by GPU app replicas via
        # report_gpu_memory (cuMemGetInfo, truthful on vGPU where NVML is
        # blind). Keyed by node_id, last-write-wins across co-located replicas.
        # Structure: {node_id: {"used_gpu_memory": int, "timestamp": float}}
        self.node_gpu_memory: Dict[str, Dict[str, float]] = {}

        # Guards every attribute above that is mutated after construction:
        # application_replicas, replica_identities, service_registrations,
        # app_self_registrations, _pending_tokens, _app_secret_env_vars,
        # node_gpu_memory, _cached_geo_location and _last_per_node_gpu_info.
        #
        # WHY, given mutators stay serialised: the "reads" concurrency group
        # runs read-only methods on several threads at once (measured: three
        # concurrent reads on three distinct threads), so a read can now
        # interleave with a mutator and with another read. Two consequences the
        # old single-thread guarantee used to rule out for free:
        #   - a read could iterate a dict a mutator is changing, which raises
        #     "dictionary changed size during iteration" rather than returning
        #     a wrong answer;
        #   - a read could return a live inner dict that then changes WHILE RAY
        #     SERIALISES IT for the reply, which fails the same way after the
        #     method has already returned successfully.
        # So reads copy what they return, under this lock.
        #
        # TWO INVARIANTS, both load-bearing:
        #   1. NEVER hold this across I/O. register_serve_replica makes a Ray
        #      state-API call between its duplicate check and its write, and
        #      get_deployment_logs reads logs after consulting the registry;
        #      holding the lock across either would serialise every reader
        #      behind exactly the stall this group exists to prevent, turning a
        #      liveness fix back into a liveness bug with extra steps.
        #   2. No lock body may call another method of this actor. That is what
        #      keeps invariant 1 checkable by reading one method at a time, and
        #      it currently holds: of the methods that take this lock, none
        #      calls a `self.` method inside a lock body. RLock rather than Lock
        #      so that adding such a call is a bug to find later rather than an
        #      immediate self-deadlock — it is insurance, NOT a path anything
        #      takes today. (An earlier version of this comment claimed
        #      `get_cluster_state` re-enters it via a helper. That was wrong:
        #      `_get_per_node_gpu_info()` is called OUTSIDE the lock.)
        #
        # _last_called_at is deliberately NOT guarded: it is a lone float whose
        # store and load are each atomic, and concurrent writers racing to the
        # newest timestamp is the correct outcome, since any call counts as
        # activity.
        #
        # Assigned HERE, per instance, and NOT as a class attribute: Ray
        # cloudpickles the actor class by value, and an RLock in the class dict
        # makes the class unexportable. See `__getattr__` above for the measured
        # failure and for how `object.__new__` instances still get a lock.
        self._state_lock = threading.RLock()

        # Idle self-eviction state. Counts construction as "activity" so
        # the actor is not killed before any worker has a chance to call it.
        #
        # Note this loop has ALWAYS run on its own thread, so this actor was
        # never single-threaded as a process -- only its Ray-dispatched calls
        # were serialised.
        self._last_called_at: float = time.time()
        self._idle_stop_event = threading.Event()
        self._idle_thread = threading.Thread(
            target=self._idle_check_loop,
            name="bioengine-proxy-idle-check",
            daemon=True,
        )
        self._idle_thread.start()

        logger.info(f"ClusterState initialized with GCS address: {self.gcs_address}")
        logger.info(f"BioEngine version: {self.bioengine_version}")

    @_touch_on_call
    @ray.method(concurrency_group="reads")
    def get_bioengine_version(self) -> str:
        """Return the BioEngine version recorded when this actor was constructed."""
        return self.bioengine_version

    def _idle_check_loop(self) -> None:
        """Background thread loop that self-evicts the actor after long idleness.

        Runs in a daemon thread (so it dies with the actor process). Wakes
        every ``IDLE_CHECK_INTERVAL_SECONDS`` and, if no public method has
        been called for ``IDLE_EVICTION_SECONDS``, calls
        ``ray.actor.exit_actor()`` which terminates the actor gracefully
        and frees the named slot so a future worker can construct a fresh
        one. ``max_restarts`` does not apply to ``exit_actor`` exits.
        """
        while not self._idle_stop_event.wait(self.IDLE_CHECK_INTERVAL_SECONDS):
            try:
                idle_seconds = time.time() - self._last_called_at
                if idle_seconds >= self.IDLE_EVICTION_SECONDS:
                    logger.warning(
                        f"BioEngineProxyActor (version {self.bioengine_version}) "
                        f"idle for {idle_seconds / 3600:.1f} h "
                        f"(threshold {self.IDLE_EVICTION_SECONDS / 3600:.1f} h); "
                        f"self-evicting."
                    )
                    ray.actor.exit_actor()
                    return
            except Exception as e:
                logger.error(f"Idle-check loop error (continuing): {e}", exc_info=True)

    @_touch_on_call
    @ray.method(concurrency_group="reads")
    def get_geo_location(self) -> Dict[str, Optional[Union[str, float]]]:
        """Return the head node's geographic location, fetched from the actor's egress IP.

        The first successful result is cached for the lifetime of the actor;
        results where every provider returned all-None are not cached, so the
        next call retries.

        Two callers arriving on the "reads" group's distinct threads with a cold
        cache will both fetch, and the second one's result wins. That is
        accepted rather than prevented: holding ``_state_lock`` across the fetch
        would serialise every other reader behind a network round trip, which is
        the stall this group exists to avoid. The duplicated work is one extra
        HTTP call, once per actor lifetime, and either answer is equally valid.
        """
        with self._state_lock:
            cached = self._cached_geo_location
        if cached is not None:
            return cached

        import asyncio
        from bioengine.utils import fetch_geolocation

        # Deliberately OUTSIDE the lock -- see the docstring.
        geo = asyncio.run(fetch_geolocation(logger=logger))
        if geo.get("country_name"):
            with self._state_lock:
                self._cached_geo_location = geo
        return geo

    # The lists that Ray could not give completely when they were last read.
    _incomplete_lists = frozenset()

    def _list_state(
        self,
        resource: StateResource,
        filters: List[Tuple[str, str, Any]],
        detail: bool,
        timeout: int = DEFAULT_RPC_TIMEOUT,
    ) -> Tuple[List[Any], bool]:
        """Records from Ray's state API, and whether they are all there are.

        Ray keeps a limited number of records. Once it has dropped some, it says so with
        every answer until its head restarts, so an error here would never end.
        """

        def read(raise_on_missing_output: bool) -> List[Any]:
            return self.state_api_client.list(
                resource=resource,
                options=ListApiOptions(
                    limit=DEFAULT_LIMIT,
                    timeout=timeout,
                    filters=filters,
                    detail=detail,
                    explain=False,
                ),
                raise_on_missing_output=raise_on_missing_output,
            )

        try:
            return read(raise_on_missing_output=True), True
        except ServerUnavailable:
            raise
        except RayStateApiException:
            return read(raise_on_missing_output=False), False

    def _pending(
        self, name: str, resource: StateResource, filters: List[Tuple[str, str, Any]]
    ) -> List[Dict[str, Any]]:
        """Pending records for the state of the cluster, as many as Ray can give.

        Never raises: the monitoring of the cluster needs the rest of the state as well.
        ``_incomplete_lists`` has the name of a list that is not complete.
        """
        try:
            records, complete = self._list_state(
                resource, filters, detail=True, timeout=_PENDING_LIST_TIMEOUT_S
            )
            why = "Ray has dropped some of its records"
        except Exception as exc:
            records, complete, why = [], False, repr(exc)
        if complete and name in self._incomplete_lists:
            self._incomplete_lists = self._incomplete_lists - {name}
            logger.info(f"Ray's list of pending {name} is complete again.")
        elif not complete and name not in self._incomplete_lists:
            self._incomplete_lists = self._incomplete_lists | {name}
            logger.warning(
                f"Ray's list of pending {name} is not complete, going on with the "
                f"{len(records)} that it has: {why}. This is not repeated until the "
                "list is complete again."
            )
        return _pending_records(records)

    def _get_pending_jobs(self) -> List[Dict[str, Any]]:
        """Get list of jobs waiting to start in the cluster.

        Returns:
            List of dictionaries containing job information for pending jobs.
        """
        return self._pending("jobs", StateResource.JOBS, [("status", "=", "PENDING")])

    def _get_pending_actors(self) -> List[Dict[str, Any]]:
        """Get list of actors whose creation is genuinely blocked on resources.

        Returns actors in ``PENDING_CREATION`` *that actually demand CPU, GPU,
        or memory*. The router/proxy actors that bioengine wraps every Ray
        Serve app with (``ProxyDeployment``, ``BioEngineProxyActor``, the
        Serve ``ProxyActor``) declare ``num_cpus=0`` and can schedule onto
        the head — they appear in ``PENDING_CREATION`` for a few ticks at
        deploy time and would otherwise inflate the count seen by the
        SLURM scale-up loop (one user app then reports two "pending" actors).

        Returns:
            List of dictionaries containing actor information for pending
            actors that need additional cluster capacity.
        """
        pending_actors = self._pending(
            "actors", StateResource.ACTORS, [("state", "=", "PENDING_CREATION")]
        )
        filtered: List[Dict[str, Any]] = []
        for entry in pending_actors:
            req = entry.get("required_resources") or {}
            # A 0-CPU, 0-GPU, 0-memory actor never needs a new worker node;
            # it will schedule onto whatever node has any spare bytes — in
            # practice the head. Exclude it from the pending-resources view.
            cpu = float(req.get("CPU", 0) or 0)
            gpu = float(req.get("GPU", 0) or 0)
            mem = float(req.get("memory", 0) or 0)
            if cpu <= 0 and gpu <= 0 and mem <= 0:
                continue
            filtered.append(entry)
        return filtered

    # Whether the last read of Ray's unplaced requests failed; see below.
    _demand_view_failing = False

    def _get_resource_demands(self) -> Optional[List[Dict[str, Any]]]:
        """Resource requests that Ray could not place on any current node.

        Read from Ray's autoscaler view of the GCS, which is what Ray's own
        autoscaler scales on. A request whose resources a node has already
        granted is NOT in it, even while that actor is still
        ``PENDING_CREATION`` building its runtime environment. The state API
        lists cannot make that distinction: such an actor carries no node id
        there, while its GPU is already reserved on the node.

        Returns:
            One ``{"required_resources": {...}}`` entry per unplaced request
            (placement-group bundles included, one entry per bundle), or None if
            the view could not be read.
        """
        try:
            from ray.autoscaler.v2.sdk import get_cluster_status

            summary = get_cluster_status(self.gcs_address).resource_demands
            requests = [
                (dict(request.bundle), int(request.count))
                for demand in (
                    *summary.ray_task_actor_demand,
                    *summary.placement_group_demand,
                )
                for request in demand.bundles_by_count
            ]
        except Exception as e:
            # Read on every poll, so say it once per outage, not every time.
            log = logger.debug if self._demand_view_failing else logger.warning
            log(
                f"Could not read Ray's unplaced resource requests: {e}. Scaling on "
                "pending actors, tasks and jobs instead, which also counts replicas "
                "that already have a node."
            )
            self._demand_view_failing = True
            return None
        self._demand_view_failing = False

        demands: List[Dict[str, Any]] = []
        for bundle, count in requests:
            # Same rule as _get_pending_actors: a request for no CPU, GPU or
            # memory (a router actor, a probe pinned to one node) never
            # needs a new worker node.
            if not any(
                float(bundle.get(key, 0) or 0) > 0 for key in ("CPU", "GPU", "memory")
            ):
                continue
            demands.extend({"required_resources": dict(bundle)} for _ in range(count))
        return demands

    def _get_pending_tasks(self) -> List[Dict[str, Any]]:
        """Get list of tasks waiting for node assignment in the cluster.

        Returns:
            List of dictionaries containing task information for pending tasks.
            Excludes actor creation tasks to avoid duplicates with _get_pending_actors.
        """
        return self._pending(
            "tasks",
            StateResource.TASKS,
            [
                ("state", "=", "PENDING_NODE_ASSIGNMENT"),
                # Avoid duplicates with `_get_pending_actors`
                ("type", "!=", "ACTOR_CREATION_TASK"),
            ],
        )

    def _get_node_ip(self, resources: Dict[str, float]) -> Optional[str]:
        """Extract the IP address from a node's resource dictionary.

        Args:
            resources: Node resource dictionary with resource names as keys.

        Returns:
            IP address string if found (e.g., "192.168.1.1"), None otherwise.
        """
        ip_pattern = r"^node:(\d+\.\d+\.\d+\.\d+)$"
        for resource_name in resources:
            if resource_name.startswith("node:"):
                # Use regex to extract IP address from node resource name
                # (there might be multiple resources starting with "node:")
                match = re.match(ip_pattern, resource_name)
                if match:
                    return match.group(1)

    def _get_accelerator_type(self, resources: Dict[str, float]) -> Optional[str]:
        """Extract the GPU/accelerator type from a node's resource dictionary.

        This returns whatever follows ``accelerator_type:`` in the node's
        resources, verbatim and whatever produced it. It is NOT NVIDIA-specific:
        each of Ray's accelerator managers builds its own label, so an AMD node
        reports e.g. "AMD-Instinct-MI300A" and an Intel one "Intel-GPU-Max-1550"
        -- vendor prefixes and all. Those pass through unchanged.

        On NVIDIA nodes the label comes from the NVML device name via the regex
        ``\\w+\\s+([A-Z0-9]+)``: skip the first word, keep the leading run of
        capitals and digits of the SECOND. Measured on Ray 2.55.1::

            "NVIDIA A40-16C"          -> "A40"
            "Tesla T4"                -> "T4"
            "NVIDIA GeForce RTX 3090" -> "G"

        So a consumer card truncating to "G" is correct, and so is a datacentre
        card reporting "A40" -- the rule is not "keep the uppercase letters",
        which would predict "NVIDIAGEFORCERTX3090" and makes the A40 case look
        like a bug. Note this NVIDIA rule produces no vendor prefix, which is
        why an NVIDIA label looks unlike the AMD and Intel ones above.

        That NVIDIA derivation CHANGES AT RAY 2.56.0, and ``pyproject.toml``
        allows ``ray>=2.53,<3``. From 2.56.0, a name that does not match at all
        OR matches only one character falls back to the name with a leading
        "NVIDIA " stripped and spaces hyphenated, so the same card reports
        "GeForce-RTX-3090" rather than "G"; 2.57.0 then replaces the pattern
        outright. The datacentre cases above are unaffected. Read from Ray's
        source at those tags, not from a running worker, so check against the Ray
        the worker actually runs.

        Whatever its origin, the value is the exact string
        ``@ray.remote(accelerator_type=...)`` matches on, so it is reported
        verbatim; the untruncated device name is reported separately as
        ``gpu_device_name``.

        Args:
            resources: Node resource dictionary with resource names as keys.

        Returns:
            The accelerator type the node advertises -- e.g. "A100" for an
            "NVIDIA A100-SXM4-40GB" node -- or None when the node has no
            ``accelerator_type:`` key, which is also what happens when Ray's own
            derivation yielded nothing for the device.
        """
        for resource_name in resources:
            if resource_name.startswith("accelerator_type:"):
                return resource_name.removeprefix("accelerator_type:")

    def _get_slurm_job_id(self, resources: Dict[str, float]) -> Optional[str]:
        """Extract the SLURM job ID from a node's resource dictionary.

        Args:
            resources: Node resource dictionary with resource names as keys.

        Returns:
            SLURM job ID string if found, None otherwise.
        """
        for resource_name in resources:
            if resource_name.startswith("slurm_job_id:"):
                return resource_name.split(":")[-1]

    def _is_head_node(self, resources: Dict[str, float]) -> bool:
        """Check if a node resource map belongs to the head node."""
        return "node:__internal_head__" in resources

    def _get_dashboard_webui_url(self) -> Optional[str]:
        """Resolve the local Ray dashboard URL for node summary queries.

        Uses the URL passed in by the caller (single-machine / SLURM modes set
        this from their known dashboard port). In external-cluster mode no URL
        is known up front, so we fall back to the private-API lookup which is
        confined to ``_ray_compat.get_dashboard_url_fallback``.
        """
        webui_url = self.dashboard_url or get_dashboard_url_fallback()
        if not webui_url:
            return None
        if "://" not in webui_url:
            webui_url = f"http://{webui_url}"
        return webui_url

    def _last_good_per_node_gpu_info(self) -> Tuple[Dict[str, Dict[str, Any]], bool]:
        """The last good dashboard snapshot, copied, with whether there is one.

        Every fallback path in ``_get_per_node_gpu_info`` returns this, so the
        snapshot and the "is it available" flag are always read together under
        one lock acquisition. Reading them as two separate expressions would let
        a concurrent refresh land in between and return an empty mapping
        alongside ``True`` -- a combination no caller expects, and one the
        single-threaded actor could never produce.
        """
        with self._state_lock:
            snapshot = {
                node_id: dict(info)
                for node_id, info in self._last_per_node_gpu_info.items()
            }
        return snapshot, bool(snapshot)

    def _get_per_node_gpu_info(
        self,
    ) -> Tuple[Dict[str, Dict[str, Any]], bool]:
        """Fetch per-node GPU memory usage and device names from the Ray dashboard.

        Returns:
            Mapping {node_id: {"total_gpu_memory": int, "used_gpu_memory": int,
            "gpu_device_name": Optional[str]}} with memory values in bytes, and
            a bool indicating if dashboard data is currently available.
        """
        webui_url = self._get_dashboard_webui_url()
        if not webui_url:
            return self._last_good_per_node_gpu_info()

        url = f"{webui_url}/nodes?view=summary"
        # KubeRay (and some other managed Ray distributions) put the dashboard
        # behind a Bearer-auth proxy that requires the token even from inside
        # the head pod. Ray Client auto-propagates RAY_AUTH_TOKEN to actor
        # envs, so we just forward it if present. Local Ray clusters started
        # by BioEngine itself have no auth and ignore the header.
        headers = {}
        auth_token = os.environ.get("RAY_AUTH_TOKEN")
        if auth_token:
            headers["Authorization"] = f"Bearer {auth_token}"
        request = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=2.0) as response:
                payload = json.loads(response.read().decode("utf-8"))
        # OSError covers URLError, TimeoutError and the raw socket errors urllib
        # leaves unwrapped; HTTPException covers the ones it does not, which
        # getresponse() re-raises unwrapped.
        except (OSError, http.client.HTTPException, json.JSONDecodeError, ValueError):
            logger.debug(
                "Failed to fetch Ray node summary from dashboard endpoint %s",
                url,
                exc_info=True,
            )
            return self._last_good_per_node_gpu_info()

        if not payload.get("result"):
            return self._last_good_per_node_gpu_info()

        summary = payload.get("data", {}).get("summary", [])
        per_node_gpu_info: Dict[str, Dict[str, Any]] = {}
        for node in summary:
            node_id = node.get("raylet", {}).get("nodeId")
            if not node_id:
                continue

            total_gpu_memory_mb = 0
            used_gpu_memory_mb = 0
            device_names: List[str] = []
            for gpu in node.get("gpus") or []:
                total_gpu_memory_mb += int(gpu.get("memoryTotal", 0) or 0)
                used_gpu_memory_mb += int(gpu.get("memoryUsed", 0) or 0)
                device_name = gpu.get("name")
                if device_name and device_name not in device_names:
                    device_names.append(device_name)

            per_node_gpu_info[node_id] = {
                "total_gpu_memory": total_gpu_memory_mb * 1024 * 1024,
                "used_gpu_memory": used_gpu_memory_mb * 1024 * 1024,
                "gpu_device_name": ", ".join(device_names) or None,
            }

        with self._state_lock:
            self._last_per_node_gpu_info = per_node_gpu_info
        return per_node_gpu_info, True

    @ray.method(concurrency_group="reads")
    def get_gpu_memory_sizing(self) -> Dict[str, Any]:
        """GPU sizing hints for VRAM-based deployment (used by AppBuilder).

        Returns:
            {
                "vram_resource_advertised": bool,   # any node exposes VRAM_MB
                "min_gpu_total_mb": Optional[int],  # smallest per-GPU VRAM (MB)
            }

        ``min_gpu_total_mb`` is the divisor for the fraction fallback, so it is
        the smallest single-GPU capacity in the cluster — a replica sized for it
        fits on any node. ``None`` when no GPU has reported memory yet.
        """
        vram_advertised = float(ray.cluster_resources().get("VRAM_MB", 0) or 0) > 0

        per_node, dashboard_available = self._get_per_node_gpu_info()
        min_gpu_total_mb: Optional[int] = None
        if dashboard_available:
            totals = self.global_state.total_resources_per_node()
            for node_id, info in per_node.items():
                gpu_count = int(totals.get(node_id, {}).get("GPU", 0) or 0)
                total_bytes = info.get("total_gpu_memory", 0) or 0
                if gpu_count <= 0 or total_bytes <= 0:
                    continue
                per_gpu_mb = int((total_bytes / (1024 * 1024)) / gpu_count)
                if per_gpu_mb > 0:
                    min_gpu_total_mb = (
                        per_gpu_mb
                        if min_gpu_total_mb is None
                        else min(min_gpu_total_mb, per_gpu_mb)
                    )

        return {
            "vram_resource_advertised": vram_advertised,
            "min_gpu_total_mb": min_gpu_total_mb,
        }

    def report_gpu_memory(self, node_id: str, used_gpu_memory: int) -> None:
        """Record a GPU replica's real device-wide VRAM usage.

        Pushed from each GPU replica's ``check_health`` via ``cuMemGetInfo``
        (device-wide, truthful on vGPU where NVML ``memoryUsed`` is blind and
        latches stale values). Last-write-wins per node: co-located replicas
        on the same GPU read the same device-wide value, and a surviving
        replica keeps the node fresh when another dies. Deliberately *not*
        ``@_touch_on_call`` — a background telemetry push must not keep an
        otherwise-idle proxy alive past its eviction window.
        """
        with self._state_lock:
            self.node_gpu_memory[node_id] = {
                "used_gpu_memory": used_gpu_memory,
                "timestamp": time.time(),
            }

    @_touch_on_call
    @ray.method(concurrency_group="reads")
    def get_cluster_state(self) -> Dict[str, Any]:
        """
        Get comprehensive cluster resource information including per-node breakdown.

        Returns a detailed snapshot of cluster resources showing both total capacity
        and currently used resources across all alive nodes. Useful for
        capacity planning and resource allocation decisions.

        Returns:
            Dictionary with the following structure:
            {
                "cluster": {
                    "total_cpu": float,
                    "used_cpu": float,
                    "total_gpu": float,
                    "used_gpu": float,
                    # Summed over the nodes. 0 means NO NODE ADVERTISED
                    # VRAM_MB, not "this cluster has no GPU memory" -- read
                    # total_gpu_memory for that. See the comment at the
                    # assignment below for what advertises it.
                    "total_vram_mb": float,
                    "used_vram_mb": float,
                    # Physical GPU memory, summed over the nodes, in BYTES.
                    "total_gpu_memory": int,
                    # A LOWER BOUND, not a total. The rollup skips a node whose
                    # per-node value is "NA" -- no live GPU replica has pushed a
                    # fresh sample -- while that node still counts in
                    # total_gpu_memory, and nothing here says how many were
                    # skipped. Read the per-node values when the gap matters.
                    "used_gpu_memory": int,
                    "total_memory": float,
                    "used_memory": float,
                    "total_object_store_memory": float,
                    "used_object_store_memory": float,
                    "pending_resources": {  # if check_pending_resources=True
                        "actors": List[Dict],
                        "jobs": List[Dict],
                        "tasks": List[Dict],
                        "total": int,
                        # Requests that no node can take, absent if not known.
                        "demands": List[Dict],
                        # Names of the lists above that Ray could not give
                        # completely, so "total" is too small. Absent if none.
                        "incomplete": List[str]
                    }
                },
                "nodes": {
                    node_id: {
                        "node_ip": Optional[str],
                        "head": bool,
                        "total_cpu": float,
                        "used_cpu": float,
                        "total_gpu": float,
                        "used_gpu": float,
                        # 0 means THIS NODE ADVERTISED NO VRAM_MB, not "this
                        # node has no GPU memory" -- read total_gpu_memory for
                        # that. See the comment at the assignment below.
                        "total_vram_mb": float,
                        "used_vram_mb": float,   # VRAM_MB booked by the scheduler
                        "total_gpu_memory": Union[int, str],  # in bytes or "NA"
                        "used_gpu_memory": Union[int, str],  # in bytes or "NA"
                        "total_memory": float,
                        "used_memory": float,
                        "total_object_store_memory": float,
                        "used_object_store_memory": float,
                        "accelerator_type": Optional[str],  # schedulable label
                        "gpu_device_name": Optional[str],  # display only
                        "slurm_job_id": Optional[str]
                    }
                }
            }
        """
        total_resources_per_node = self.global_state.total_resources_per_node()
        try:
            available_resources_per_node = (
                self.global_state.available_resources_per_node()
            )
        except Exception:
            # Private-API safety net: if Ray ever removes
            # available_resources_per_node, report availability as "unknown"
            # (used = 0) so the rest of the cluster_state structure still
            # populates and callers don't crash. The cluster-level total/used
            # via ray.cluster_resources/available_resources would be the
            # public fallback, but that doesn't give per-node values — so
            # we degrade gracefully rather than guess.
            logger.warning(
                "GlobalState.available_resources_per_node() unavailable; "
                "per-node 'used' values will report 0 until a public API exists.",
                exc_info=True,
            )
            available_resources_per_node = {}
        gpu_info_per_node, dashboard_available = self._get_per_node_gpu_info()
        now = time.time()

        cluster_state = {
            "cluster": {
                "total_cpu": 0,
                "used_cpu": 0,
                "total_gpu": 0,
                "used_gpu": 0,
                "total_vram_mb": 0,
                "used_vram_mb": 0,
                "total_memory": 0,
                "used_memory": 0,
                "total_gpu_memory": 0,
                "used_gpu_memory": 0,
                "total_object_store_memory": 0,
                "used_object_store_memory": 0,
            },
            "nodes": {},
        }

        # Process each node's resources
        for node_id, total_resources in total_resources_per_node.items():
            if (
                self.exclude_head_node
                and "node:__internal_head__" in total_resources.keys()
            ):
                continue

            available_resources = available_resources_per_node.get(node_id, {})

            # Add per-node resources to the cluster state
            total_cpu = total_resources.get("CPU", 0)
            available_cpu = available_resources.get("CPU", 0)
            total_gpu = total_resources.get("GPU", 0)
            available_gpu = available_resources.get("GPU", 0)
            # Where the node advertises VRAM_MB, that resource — not GPU — is
            # what bounds packing: the AppBuilder books a 0.01 GPU handle per
            # replica purely to bind a device, so used_gpu reads as near-idle on
            # a GPU whose VRAM is fully reserved.
            # The 0 default is load-bearing and is NOT "no GPU memory". VRAM_MB
            # exists only where a node DECLARED it at `ray start`, and BioEngine
            # declares it from exactly two places, both on nodes it starts
            # itself: the single-machine head (ray_cluster.py) and a SLURM worker
            # job (slurm_workers.py). Both require the node to have exactly ONE
            # GPU -- a node-level total on a multi-GPU node would be a sum Ray
            # could satisfy across devices, letting a replica claim more memory
            # than any one card has -- and both need nvidia-smi to answer. But
            # THEY DIFFER ON WHICH CARD THEY BELIEVE, and the difference matters
            # on a host whose cards are not all the same size:
            #   * the head (_detect_gpu_vram_mb) asks nvidia-smi for the
            #     CUDA_VISIBLE_DEVICES subset IF THAT IS SET, and otherwise for
            #     every card on the host. It GIVES UP, returning None, when the
            #     cards it asked about differ in size -- it cannot tell which one
            #     Ray took. So what decides this is the VISIBLE set, not the
            #     host: on a mixed-GPU host `--num-gpus=1` with
            #     CUDA_VISIBLE_DEVICES unset advertises nothing, while the same
            #     host pinned to one card advertises that card's VRAM.
            #   * the SLURM job script has NO size check. It takes `nvidia-smi
            #     ... | head -n 1`, i.e. the FIRST card listed, and advertises
            #     that if it is a positive integer. On a node where nvidia-smi
            #     is not confined to the allocated device, that need not be the
            #     allocated card. Measured on a 2048/24576/24576 MiB host: the
            #     head path returns None, the SLURM pipeline returns 2048.
            # Anything else is 0: a multi-GPU node, a host without nvidia-smi,
            # a HEAD whose visible GPUs disagree on size, and every
            # external-cluster node -- KubeRay starts those pods, and BioEngine
            # never puts VRAM_MB in their rayStartParams (an operator editing the
            # chart could, which is the only way a 0 here becomes non-zero
            # without the two paths above).
            # Measured 2026-11-30 on both reachable modes (SLURM: NOT MEASURED,
            # read from source only):
            #   external cluster, two production workers: every GPU node 0 here
            #     with a real total_gpu_memory beside it (3x A40-16C at
            #     17179869184 bytes, 4x Tesla T4 at 16106127360); aggregate 0.
            #   single machine, head_num_gpus=1 on a host whose visible GPUs are
            #     2048 and 24576 MiB: 0, the mixed-size case above.
            #   single machine, same worker with CUDA_VISIBLE_DEVICES pinned to
            #     one 24576 MiB card: 24576. Only the visible set changed.
            # Anything that wants a GPU size must divide total_gpu_memory; this
            # field answers the narrower question of what Ray will schedule a
            # VRAM_MB request against.
            total_vram_mb = total_resources.get("VRAM_MB", 0)
            available_vram_mb = available_resources.get("VRAM_MB", 0)
            accelerator_type = (
                "NA" if total_gpu == 0 else self._get_accelerator_type(total_resources)
            )
            gpu_device_name = (
                "NA"
                if total_gpu == 0
                else gpu_info_per_node.get(node_id, {}).get("gpu_device_name")
            )
            total_memory = total_resources.get("memory", 0)
            available_memory = available_resources.get("memory", 0)
            total_object_store_memory = total_resources.get("object_store_memory", 0)
            available_object_store_memory = available_resources.get(
                "object_store_memory", 0
            )
            if total_gpu == 0:
                total_gpu_memory: Union[int, str] = 0
                used_gpu_memory: Union[int, str] = 0
            else:
                # NVML's memoryTotal is correct even on vGPU, so it is kept as
                # the capacity. NVML's memoryUsed is blind there (stuck/phantom
                # values) and is never served: the only numeric "used" is a
                # fresh cuMemGetInfo sample pushed by a live GPU replica, else
                # "NA" (idle node / no live reporter).
                if dashboard_available:
                    total_gpu_memory = gpu_info_per_node.get(
                        node_id, {"total_gpu_memory": 0}
                    )["total_gpu_memory"]
                else:
                    total_gpu_memory = "NA"
                with self._state_lock:
                    sample = self.node_gpu_memory.get(node_id)
                    # Copy: the value is read twice below, and a concurrent
                    # report_gpu_memory replaces the whole entry.
                    sample = None if sample is None else dict(sample)
                if (
                    sample is not None
                    and now - sample["timestamp"] <= self.GPU_SAMPLE_STALE_SECONDS
                ):
                    used_gpu_memory = sample["used_gpu_memory"]
                else:
                    used_gpu_memory = "NA"

            cluster_state["nodes"][node_id] = {
                "node_ip": self._get_node_ip(total_resources),
                "head": self._is_head_node(total_resources),
                "total_cpu": total_cpu,
                "used_cpu": max(0, total_cpu - available_cpu),
                "total_gpu": total_gpu,
                "used_gpu": max(0, total_gpu - available_gpu),
                "total_vram_mb": total_vram_mb,
                "used_vram_mb": max(0, total_vram_mb - available_vram_mb),
                "total_gpu_memory": total_gpu_memory,
                "used_gpu_memory": used_gpu_memory,
                "total_memory": total_memory,  # in bytes
                "used_memory": max(0, total_memory - available_memory),  # in bytes
                "total_object_store_memory": total_object_store_memory,  # in bytes
                "used_object_store_memory": max(
                    0, total_object_store_memory - available_object_store_memory
                ),  # in bytes
                "accelerator_type": accelerator_type,
                "gpu_device_name": gpu_device_name,
                "slurm_job_id": self._get_slurm_job_id(total_resources),
            }

            # Accumulate cluster resources. Per-node GPU memory can be the
            # string "NA" when the Ray dashboard is unavailable — skip
            # non-numeric values so the rest of the rollup still works.
            for resource_name in cluster_state["cluster"].keys():
                node_value = cluster_state["nodes"][node_id][resource_name]
                if isinstance(node_value, (int, float)):
                    cluster_state["cluster"][resource_name] += node_value

        if self.check_pending_resources:
            cluster_state["cluster"]["pending_resources"] = {
                "actors": self._get_pending_actors(),
                "jobs": self._get_pending_jobs(),
                "tasks": self._get_pending_tasks(),
            }
            cluster_state["cluster"]["pending_resources"]["total"] = sum(
                len(pending_resources)
                for pending_resources in cluster_state["cluster"][
                    "pending_resources"
                ].values()
            )
            # What actually needs a NEW node. The three lists above also hold
            # an actor that already has its node and is only building its
            # runtime environment (it stays PENDING_CREATION throughout), so
            # scaling on them provisions a node for work that is already
            # placed. Added after "total" so it is not counted twice; absent
            # when it could not be read, so callers can tell that apart from
            # "nothing to place".
            demands = self._get_resource_demands()
            if demands is not None:
                cluster_state["cluster"]["pending_resources"]["demands"] = demands
            if self._incomplete_lists:
                cluster_state["cluster"]["pending_resources"]["incomplete"] = sorted(
                    self._incomplete_lists
                )

        return cluster_state

    @_touch_on_call
    @ray.method(concurrency_group="reads")
    def get_deployment_replicas(
        self, application_id: str, deployment_name: str
    ) -> Dict[str, str]:
        """
        Get the list of active replica IDs for a specific Ray Serve deployment.

        Queries the Ray cluster for all ALIVE replicas of the specified deployment
        and returns their replica IDs mapped to actor IDs. Useful for monitoring
        deployment health and scaling status.

        Args:
            application_id: Name of the Ray Serve application.
            deployment_name: Name of the specific deployment within the app.

        Returns:
            Mapping of replica ID strings to their actor IDs for replicas
            currently in ALIVE state. Example: {"replica_1": "actor_abc123"}.
        """
        class_name = f"ServeReplica:{application_id}:{deployment_name}"
        deployment_actors, complete = self._list_state(
            StateResource.ACTORS,
            [("class_name", "=", class_name), ("state", "=", "ALIVE")],
            detail=False,
        )
        if not deployment_actors and not complete:
            # A replica that is found is alive, whatever else is missing. But none found
            # in an incomplete list does not mean that there is none.
            raise RuntimeError(
                f"Ray cannot say whether '{deployment_name}' of '{application_id}' has "
                "a replica: it has dropped some of its records of actors."
            )
        replica_info = {
            actor.name.split("#")[-1]: actor.actor_id for actor in deployment_actors
        }
        return replica_info

    @_touch_on_call
    @ray.method(concurrency_group="reads")
    def get_serve_instance_details(self) -> Dict[str, Any]:
        """Fetch the Serve controller's full instance details.

        Returns the dict form of `ServeInstanceDetails`, including per-replica
        `ReplicaDetails` (`node_id`, `node_ip`, `node_instance_id`, `state`,
        `pid`, `start_time_s`, ...) for every deployment — the single source
        of truth for application + deployment status and replica placement.
        Returns an empty dict on failure so callers can render a degraded but
        still-valid status payload.
        """
        try:
            from ray import serve

            client = serve.context._get_global_client()
            details = ray.get(client._controller.get_serve_instance_details.remote())
            if hasattr(details, "model_dump"):
                return details.model_dump()
            if isinstance(details, dict):
                return details
            return {}
        except Exception as e:
            logger.error(f"Failed to fetch Serve instance details: {e}", exc_info=True)
            return {}

    @_touch_on_call
    def register_serve_replica(
        self,
        application_id: str,
        deployment_name: str,
        replica_id: str,
        timezone: str,
        identity: Optional[Dict[str, Optional[str]]] = None,
    ) -> None:
        """
        Register a Ray Serve replica for tracking and log retrieval.

        Registers a replica's actor ID, timestamp, and timezone for later log retrieval,
        especially useful for accessing logs from replicas that have died.
        Validates that the replica exists in the Ray cluster before registration.

        Args:
            application_id: Name of the Ray Serve application.
            deployment_name: Name of the deployment within the application.
            replica_id: Unique identifier for the replica (e.g., "replica_1").
            timezone: Timezone string for the replica (e.g., "Europe/Stockholm").
            identity: Optional baked artifact identity this replica booted with
                (``{artifact_id, version, code_hash}``), cached for the worker's
                out-of-band stale-replica check.

        Raises:
            ValueError: If the replica is already registered, not found in the
                       cluster, or if multiple actors with the same name exist.
        """
        registration_time = time.time()

        # Check if the replica is already registered.
        #
        # This no longer creates the containers on the way in. It used to
        # setdefault its way down and then make the Ray state-API call below,
        # which published an EMPTY deployment entry that readers could see for
        # the duration of that call -- and left one behind for good if the call
        # raised. Nothing needs the entry to exist before the write, so it is
        # created with the write instead, and a failed registration now leaves
        # the registry exactly as it found it.
        with self._state_lock:
            existing = (
                self.application_replicas.get(application_id, {})
                .get(deployment_name, {})
                .get(replica_id)
            )
        if existing is not None:
            _, prior_registration_time, _ = existing
            formatted_time = time.strftime(
                date_format, time.localtime(prior_registration_time)
            )
            raise ValueError(
                f"Replica '{replica_id}' already registered for application "
                f"'{application_id}', deployment '{deployment_name}' at {formatted_time}."
            )

        # Query Ray cluster for the actor ID using the naming convention
        actor_name = f"SERVE_REPLICA::{application_id}#{deployment_name}#{replica_id}"
        actor, complete = self._list_state(
            StateResource.ACTORS, [("name", "=", actor_name)], detail=False
        )
        if len(actor) == 0:
            raise ValueError(
                f"Actor with name '{actor_name}' not found in Ray cluster."
                + ("" if complete else " Ray has dropped some of its records.")
            )
        if len(actor) > 1:
            raise ValueError(
                f"Multiple actors with name '{actor_name}' found in Ray cluster."
            )
        actor_id = actor[0].actor_id

        # Register the replica with timestamp, actor ID, and timezone.
        # One lock acquisition for both maps: a reader must not be able to see
        # the replica registered but its identity still missing.
        with self._state_lock:
            self.application_replicas.setdefault(application_id, {}).setdefault(
                deployment_name, {}
            )[replica_id] = (
                actor_id,
                registration_time,
                timezone,
            )
            if identity is not None:
                self.replica_identities.setdefault(application_id, {}).setdefault(
                    deployment_name, {}
                )[replica_id] = identity
        logger.info(
            f"Registered replica '{replica_id}' for application '{application_id}', "
            f"deployment '{deployment_name}' with actor ID '{actor_id}' (replica timezone: {timezone})."
        )

    @_touch_on_call
    def clear_application_replicas(self, application_id: str) -> None:
        """
        Clear all registered replicas for a specific application.

        Removes all replica registration data for the given application,
        typically called when an application is deleted or redeployed.

        Args:
            application_id: Name of the Ray Serve application to clear.
        """
        # One acquisition for all six: a reader must not see the app cleared
        # from one map and still present in another.
        with self._state_lock:
            self.application_replicas.pop(application_id, None)
            self.replica_identities.pop(application_id, None)
            self.service_registrations.pop(application_id, None)
            self.app_self_registrations.pop(application_id, None)
            # An undeployed app has nobody left to collect its token.
            self._pending_tokens.pop(application_id, None)
            self._app_secret_env_vars.pop(application_id, None)
        logger.info(
            f"Cleared all registered replicas for application '{application_id}'."
        )

    @_touch_on_call
    def claim_service_registration(
        self, application_id: str, replica_id: Optional[str] = None
    ) -> None:
        """Hand an application's record to a replica that is starting right now.

        Pushed from ``ProxyDeployment.__init__``, and unconditional: only a
        starting replica can claim, so it is by construction the newest one,
        and it has no Hypha services of its own yet.

        This is what a plain ``False`` report cannot do. The tag guard in
        ``report_service_registration`` drops a ``False`` whenever the record
        still belongs to a predecessor — which is exactly the state a replica
        that died without running ``__del__`` leaves behind (SIGKILL, lost
        node, health-driven restart). The record would stay ``True`` under a
        dead replica's tag and the worker would keep advertising an address
        that answers nothing until the new replica finishes starting.
        """
        with self._state_lock:
            self.service_registrations[application_id] = {
                "replica_id": replica_id,
                "registered": False,
                # Not yet known for the incoming replica, and deliberately not
                # carried over from its predecessor: a new replica is
                # constructed with the deploy-time token and may renew to a
                # different time.
                "token_issued_at": None,
            }
        logger.info(
            f"Replica '{replica_id}' claimed the Hypha registration record of "
            f"application '{application_id}'; no services registered yet."
        )

    @_touch_on_call
    def report_service_registration(
        self,
        application_id: str,
        registered: bool,
        replica_id: Optional[str] = None,
        token_issued_at: Optional[float] = None,
    ) -> None:
        """Record whether an application's Hypha services exist right now.

        Pushed by ``ProxyDeployment``: True once ``_register_services``
        succeeds, False again on deregistration. The worker reads it before
        advertising the app's service address, so a client is never handed an
        id that nothing answers yet. The record itself is opened by
        ``claim_service_registration`` at replica init.

        A ``False`` is honoured only from the replica this record already
        belongs to. Across a replica generation the two reports race: the
        incoming replica claims the record, registers and reports True, and the
        outgoing one's ``__del__`` deregisters afterwards. Taking that last
        write would leave a healthy app reading False until the serving
        replica's next reachability probe re-asserts True. A ``True``, and any
        report about an app with no record, always takes over — those can only
        come from a replica that is serving now.

        That periodic re-assert, not this guard, is what makes the record
        self-correcting: a claim from a successor that then never registers
        would otherwise hold a serving app at False indefinitely.
        """
        # The guard and the write are ONE atomic read-modify-write. Split, two
        # reports could both read the same `current`, both decide they may
        # write, and the loser's view of who owns the record would decide the
        # outcome -- which is exactly the ownership question this guard exists
        # to settle. Mutators are serialised in the default concurrency group,
        # so this is uncontended in practice; the lock states the requirement
        # rather than relying on that grouping staying as it is.
        with self._state_lock:
            current = self.service_registrations.get(application_id)
            if (
                current is not None
                and not registered
                and replica_id != current["replica_id"]
            ):
                owner = current["replica_id"]
                logger.info(
                    f"Ignoring deregistration of '{application_id}' from replica "
                    f"'{replica_id}': the record belongs to replica "
                    f"'{owner}'."
                )
                return

            self.service_registrations[application_id] = {
                "replica_id": replica_id,
                "registered": registered,
                # When the serving replica last minted its Hypha token. The
                # worker only knows the deploy-time value, which renewal makes
                # stale, so this is the one that says whether the app is really
                # near a 401.
                "token_issued_at": token_issued_at,
            }
        logger.info(
            f"Application '{application_id}' reported its Hypha services as "
            f"{'registered' if registered else 'not registered'} "
            f"(replica '{replica_id}')."
        )

    def report_app_self_registration(
        self,
        application_id: str,
        verdict: str,
        checked_at: float,
        recoveries: int = 0,
        repairs_total: int = 0,
        last_absence_at: Optional[float] = None,
        giving_up: bool = False,
        replica_id: Optional[str] = None,
        note: Optional[str] = None,
    ) -> None:
        """Record what an app found when it re-checked its OWN registration.

        Last-write-wins, like ``report_gpu_memory`` and for the same reason: the
        freshest reading is the useful one and there is nothing to reconcile
        between replicas of a one-replica app. No replica-id gate, because unlike
        ``report_service_registration`` nothing acts on this, so a departing
        replica's late report costs a stale diagnostic line and not a withdrawn
        address.

        Deliberately NOT ``@_touch_on_call``, exactly as ``report_gpu_memory``
        is not: a background telemetry push must never keep an otherwise-idle
        proxy actor alive past its eviction window. A periodic self-check that
        extended every app's lifetime would be a resource leak dressed as
        observability.

        ``verdict`` is a ``bioengine.utils.registration_verdict.RegistrationVerdict``
        value, passed as its string so the actor needs no import of it.
        """
        with self._state_lock:
            self.app_self_registrations[application_id] = {
                "verdict": verdict,
                "checked_at": checked_at,
                "recoveries": recoveries,
                # MONOTONIC across this replica's life. `recoveries` is the CONSECUTIVE count and
                # a success clears it, so a loss repaired inside one pass leaves no trace in it.
                "repairs_total": repairs_total,
                # When an absence was last CONFIRMED. This record is last-write-wins, so the
                # report made at the moment of the absence is overwritten by the one made after
                # the repair in the same pass; without a field that survives that, the durable
                # record would show a healthy app and no sign the loss ever happened.
                "last_absence_at": last_absence_at,
                "giving_up": giving_up,
                "replica_id": replica_id,
                "note": note,
            }

    @_touch_on_call
    @ray.method(concurrency_group="reads")
    def get_app_self_registration(
        self, application_id: str
    ) -> Optional[Dict[str, Any]]:
        """What the app last said about its own registration, or None if never.

        None means NEVER REPORTED and is not a verdict: an app that does not
        register a service of its own, or one running a version without the
        self-check, serves perfectly well and will never appear here. A caller
        must not render a missing record as a problem.
        """
        with self._state_lock:
            record = self.app_self_registrations.get(application_id)
            return None if record is None else dict(record)

    @_touch_on_call
    @ray.method(concurrency_group="reads")
    def get_service_registration(self, application_id: str) -> Optional[bool]:
        """Last reported Hypha registration state, or None if never reported.

        None is not False: an app whose proxy replica started before this actor
        existed — a different BioEngine version, or an actor recreated after
        eviction — serves perfectly well without ever reporting here.
        """
        with self._state_lock:
            record = self.service_registrations.get(application_id)
            return None if record is None else record["registered"]

    @_touch_on_call
    @ray.method(concurrency_group="reads")
    def get_reported_token_issued_at(self, application_id: str) -> Optional[float]:
        """When the serving replica last minted its Hypha token, if it said.

        None covers three different things and the caller must not distinguish
        them: never reported, reported by a replica too old to send the field,
        and no record at all. In every one of them the deploy-time value the
        worker already holds is the best available answer.
        """
        with self._state_lock:
            record = self.service_registrations.get(application_id)
            return None if record is None else record.get("token_issued_at")

    @_touch_on_call
    def set_pending_token(
        self,
        application_id: str,
        token: str,
        issued_at: float,
        ttl_seconds: float,
    ) -> None:
        """Leave a freshly minted Hypha token for an app's proxy to collect.

        Only the worker can mint one: Hypha requires admin to call
        ``generate_token`` and the proxy holds a ``read_write`` token, so it
        cannot replace its own credential. This actor is the drop point because
        it outlives the worker (``lifetime="detached"``) and the proxy already
        polls it.

        Overwrites any uncollected token for the same app. The newest is always
        the one with the most life left, and both were minted with the same
        scope, so there is nothing to preserve in the older one.
        """
        with self._state_lock:
            self._pending_tokens[application_id] = {
                "token": token,
                "issued_at": issued_at,
                "ttl_seconds": ttl_seconds,
            }
        self.keep_tokens(application_id, {PROXY_TOKEN_KEY: token})
        # No token value, here or anywhere: these logs are readable through
        # get_app_status.
        logger.info(
            f"Stored a renewed Hypha token for application '{application_id}' "
            f"(TTL {ttl_seconds / 86400:.0f} days), awaiting collection by its "
            f"proxy replica."
        )

    @_touch_on_call
    def keep_tokens(self, application_id: str, tokens: Dict[str, str]) -> None:
        """Hold the tokens that the new replicas of an app start with, by their names in
        ``mixin.OF_THE_FRAMEWORK``. The secrets of the app stay as they are.

        Unlike a pending token they stay there for the next replica, and a proxy that
        runs does not collect them.
        """
        with self._state_lock:
            self._app_secret_env_vars.setdefault(application_id, {}).update(tokens)

    @_touch_on_call
    @ray.method(concurrency_group="reads")
    def has_proxy_token(self, application_id: str) -> bool:
        """Whether a new proxy replica of an app could start. False after Ray has
        restarted this actor, until the worker has made a new token."""
        with self._state_lock:
            return PROXY_TOKEN_KEY in self._app_secret_env_vars.get(application_id, {})

    @_touch_on_call
    @ray.method(concurrency_group="reads")
    def has_pending_token(self, application_id: str) -> bool:
        """Whether a minted token is still waiting to be collected.

        Lets the worker skip minting a second one while the first is in flight,
        without consuming it. The proxy polls every few seconds, so this is
        normally False.
        """
        with self._state_lock:
            return application_id in self._pending_tokens

    @_touch_on_call
    def take_pending_token(self, application_id: str) -> Optional[Dict[str, Any]]:
        """Hand the app's renewed token to its proxy replica, once.

        Consuming on read is what keeps a replica that restarts between mint
        and collection from adopting a token its predecessor already took. The
        loss is self-correcting: the replica goes on reporting the old issue
        time, so the worker's next pass mints again.
        """
        with self._state_lock:
            return self._pending_tokens.pop(application_id, None)

    @_touch_on_call
    def set_app_secret_env_vars(
        self, application_id: str, secret_env_vars: Dict[str, str]
    ) -> None:
        """Hold an app's deploy-time secrets for its replicas to fetch at startup.

        The worker calls this instead of putting them in the replicas'
        ``runtime_env``: Ray's runtime_env_agent writes every runtime_env it
        materialises into a plaintext log on each node, so a credential
        delivered that way is readable by anything that can read the log and
        outlives the replica that used it.

        Overwrites, so a redeploy's secrets replace the previous ones; the
        replicas holding the old values are being replaced along with them.
        """
        with self._state_lock:
            self._app_secret_env_vars[application_id] = dict(secret_env_vars)
        # Names only. These logs are readable through get_app_status.
        logger.info(
            f"Stored {len(secret_env_vars)} secret env var(s) for application "
            f"'{application_id}', awaiting collection by its replicas: "
            f"{sorted(secret_env_vars)}."
        )

    @_touch_on_call
    @ray.method(concurrency_group="reads")
    def get_app_secret_env_vars(self, application_id: str) -> Dict[str, str]:
        """Hand an app's secrets to one of its starting replicas.

        Read without consuming, unlike ``take_pending_token``: every replica
        of the app needs these at ``__init__``, and one that restarts needs
        them again. An empty dict means the worker deployed the app without
        secrets — the caller decides whether that is a failure, since only it
        knows what it was told to expect.
        """
        with self._state_lock:
            return dict(self._app_secret_env_vars.get(application_id) or {})

    @_touch_on_call
    @ray.method(concurrency_group="reads")
    def get_replica_identities(
        self, application_id: str
    ) -> Dict[str, Dict[str, Dict[str, Optional[str]]]]:
        """Baked artifact identities of an application's replicas.

        Returns ``{deployment_name: {replica_id: identity}}`` pushed by each
        replica at init. Entries for replicas that have since died linger until
        the app is cleared; the caller cross-references live replica IDs from
        the Serve controller and ignores the rest.

        COPIED, two levels down, unlike the single-level copies its siblings
        make. This used to hand back the live inner mapping. On a serialised
        actor that was merely untidy; now that reads run concurrently with
        register_serve_replica, a caller would be holding a mapping that grows
        under it -- and because the value is handed to Ray to serialise AFTER
        this method returns, a replica registering in that window raises
        "dictionary changed size during iteration" from inside Ray, where no
        try block here can see it and the traceback names none of this code.
        """
        with self._state_lock:
            return {
                deployment_name: dict(replicas)
                for deployment_name, replicas in self.replica_identities.get(
                    application_id, {}
                ).items()
            }

    def _get_actor_death_cause(self, actor_id: str) -> Optional[Dict[str, str]]:
        """Why Ray says this actor died, or None if Ray does not say.

        The Serve controller logs only "crashed, marking it unhealthy
        immediately" and keeps no cause, so a replica that dies while serving
        leaves nothing an operator can read. The GCS does hold one, and it
        discriminates: ``reason`` is ``OOM`` (Ray's own memory monitor),
        ``RAY_KILL`` (a deliberate stop), ``NODE_DIED``, or ``WORKER_DIED``
        (the process exited on its own — a signal, or a crash). Returns None
        for a live actor and for one the GCS has already evicted.
        """
        try:
            actors = self.state_api_client.list(
                resource=StateResource.ACTORS,
                options=ListApiOptions(
                    limit=1,
                    timeout=DEFAULT_RPC_TIMEOUT,
                    filters=[("actor_id", "=", actor_id)],
                    detail=True,
                    explain=False,
                ),
                raise_on_missing_output=False,
            )
        except Exception as e:
            logger.warning(f"Failed to fetch death cause for actor {actor_id}: {e}")
            return None

        if not actors:
            return None
        return self._parse_death_cause(getattr(actors[0], "death_cause", None))

    def _get_actor_death_causes(
        self, actor_ids: List[str]
    ) -> Dict[str, Optional[Dict[str, str]]]:
        """Death causes for MANY actors in ONE GCS call.

        This exists because picking a single dead replica is not a thing that
        can be done correctly. Ray's ``ActorState`` carries **no death
        timestamp** — measured against ray 2.55, the dataclass has no
        end-time field at all — so "the most recently dead replica" is not
        derivable from this data source, and the registration order that was
        used instead let a deliberate scale-down mask a crash that happened
        first.

        Fetching every dead actor in one call removes the choice without the
        per-replica cost that motivated making one: the expense was one GCS
        lookup PER dead replica (94 dead replicas measured on one live
        worker), and this is a single query however many there are.
        """
        wanted = set(actor_ids)
        if not wanted:
            return {}
        all_causes = self._all_dead_actor_causes()
        if all_causes is None:
            return None
        return {aid: cause for aid, cause in all_causes.items() if aid in wanted}

    @_touch_on_call
    @ray.method(concurrency_group="reads")
    def get_all_death_causes(self) -> Optional[Dict[str, Optional[Dict[str, str]]]]:
        """Every dead actor's cause, in ONE cluster-wide query. None if the query failed.

        Public so ``AppsManager`` can fetch it once per ``get_app_status`` and hand the
        same map to every deployment. The query does not take a deployment filter -- it
        lists all DEAD actors regardless -- so calling it per deployment did identical
        work N times for an application with N deployments.
        """
        return self._all_dead_actor_causes()

    def _all_dead_actor_causes(self) -> Optional[Dict[str, Optional[Dict[str, str]]]]:
        """The raw cluster-wide query. None on failure, never an empty dict for it."""
        try:
            actors = self.state_api_client.list(
                resource=StateResource.ACTORS,
                options=ListApiOptions(
                    limit=_DEAD_ACTOR_QUERY_LIMIT,
                    timeout=DEFAULT_RPC_TIMEOUT,
                    filters=[("state", "=", "DEAD")],
                    detail=True,
                    explain=False,
                ),
                raise_on_missing_output=False,
            )
        except Exception as e:
            # None, not {}. An empty dict is indistinguishable from "the query ran and
            # none of these actors has a recorded cause", and the caller turns that into
            # one unexplained-death entry PER dead replica -- so a single failed lookup
            # would invent N incidents out of nothing. The caller must be able to tell
            # "we do not know" from "nothing died unexpectedly".
            logger.warning(f"Failed to fetch death causes: {e}")
            return None
        causes = {}
        for actor in actors or []:
            actor_id = getattr(actor, "actor_id", None)
            if actor_id is not None:
                causes[actor_id] = self._parse_death_cause(
                    getattr(actor, "death_cause", None)
                )
        return causes

    @staticmethod
    def _parse_death_cause(
        death_cause: Optional[Dict[str, Any]],
    ) -> Optional[Dict[str, str]]:
        """Ray's nested death-cause payload, flattened to reason + message."""
        if not death_cause:
            return None

        # Ray nests the cause under exactly one of two keys, and only the OOM
        # one carries no `reason` field of its own.
        if "oom_context" in death_cause:
            return {
                "reason": "OOM",
                "message": death_cause["oom_context"].get("error_message", ""),
            }
        context = death_cause.get("actor_died_error_context") or {}
        if not context:
            return None
        reason = context.get("reason") or "UNKNOWN"
        message = context.get("error_message", "")
        node_death_info = context.get("node_death_info") or {}
        if node_death_info:
            message = (
                f"{message} (node: {node_death_info.get('reason', '')} "
                f"{node_death_info.get('reason_message', '')})".strip()
            )
        return {"reason": reason, "message": message}

    @_touch_on_call
    @ray.method(concurrency_group="reads")
    def get_actor_logs(
        self,
        actor_id: str,
        tail: int = 100,
        timezone: Optional[str] = None,
        creation_timestamp: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Get logs for a specific Ray actor by its actor ID.

        Retrieves both stdout and stderr logs from the specified actor.
        This is useful for debugging actor issues and monitoring behavior.
        Error messages are returned in place of logs if retrieval fails.

        Args:
            actor_id: Ray actor ID to retrieve logs from.
            tail: Number of lines to retrieve from the end of each log.
                  Use 0 for no log lines at all: the returned dict still carries
                  the metadata below and empty ``stdout``/``stderr``, and no log
                  query is issued. Use -1 to get the entire log, up to
                  ``_MAX_LOG_BYTES_PER_STREAM`` per stream; past that the oldest
                  bytes are dropped and the first line returned says how many,
                  so a truncated stream always says it is truncated.
                  Default is 100.
            timezone: Optional timezone string for the replica.
            creation_timestamp: Optional Unix timestamp when the replica was created.

        Returns:
            Dictionary with log information. Always includes "stdout" and "stderr" keys.
            If timezone is provided, also includes "timezone" key.
            If creation_timestamp is provided, also includes "creation_timestamp" key.
            A stream that could not be retrieved carries one ``Error retrieving
            <stream> logs: ...`` line IN THAT STREAM ONLY: the other stream and
            the metadata keys are returned as normal, because one stream failing
            is not a reason to discard a stream that succeeded.
            Bytes that are not valid UTF-8 are replaced rather than dropped, so a
            stream holding binary output or a line half-written at a crash still
            comes back.
            Example:
            {
                "creation_timestamp": 1234567890.123,  # if provided
                "timezone": "Europe/Stockholm",  # if provided
                "stdout": ["line1", "line2", ...],
                "stderr": ["error1", ...],
            }
        """
        logs = {}

        # Add optional metadata
        if creation_timestamp is not None:
            logs["creation_timestamp"] = creation_timestamp
        if timezone is not None:
            logs["timezone"] = timezone

        # ⚠ ZERO LINES MEANS ASK FOR NOTHING, NOT ASK RAY FOR ZERO.
        #
        # `tail` is forwarded to Ray's state API as `lines`, and Ray's log agent
        # (ray/dashboard/modules/log/log_agent.py, ray 2.55.1) opens with
        #
        #     lines = request.lines if request.lines else 1000
        #
        # so 0 is FALSY there and becomes a THOUSAND lines -- while the
        # `if lines != -1` below it is what gives -1 its "whole file" meaning.
        # Our own parameter documents -1 and says nothing about 0, so a caller
        # reaching for 0 to shrink a reply got the largest reply of any value.
        # Measured on a live external-cluster worker, one app, log LINES in the
        # reply: tail=0 -> 1052, tail=1 -> 6, tail=30 -> 96, tail=-1 -> 622.
        # It was the single worst value available, and the API offered it as a
        # worked example of a per-deployment override.
        #
        # Returning here rather than translating 0 into some other number is
        # deliberate: a translation re-inherits whatever Ray decides falsy
        # `lines` means next release, and there is no number to send anyway --
        # zero lines needs no query. The metadata above is still returned,
        # because suppressing a replica's logs is not suppressing the replica.
        if tail == 0:
            logs["stdout"] = []
            logs["stderr"] = []
            return logs

        # ⚠ ONE STREAM'S FAILURE MUST NOT TAKE THE OTHER ONE WITH IT.
        #
        # These used to catch `RayStateApiException` only. Anything else -- a
        # `UnicodeDecodeError` from the log text itself was the measured case --
        # escaped this method entirely, and the broad `except Exception` in
        # `get_deployment_logs` then replaced the WHOLE replica entry with an
        # empty stdout and one error line. So a reader lost the stream that had
        # already been fetched successfully, plus `creation_timestamp` and
        # `timezone`, and could not tell "this replica printed nothing on stdout"
        # from "we had its stdout and threw it away".
        #
        # `Exception` is deliberately broad: what reaches here is whatever the
        # log file happens to contain plus whatever the state API does about it,
        # neither of which this method can enumerate. A failure is reported in
        # the stream it belongs to and nowhere else.
        for stream, suffix in (("stdout", "out"), ("stderr", "err")):
            try:
                logs[stream] = self._read_log_stream(
                    actor_id=actor_id, tail=tail, suffix=suffix
                )
            except Exception as e:
                # Also logged, so a failure is visible to an operator reading the
                # worker log and not only to whoever happens to read this reply.
                logger.warning(
                    f"Failed to retrieve {stream} of actor {actor_id}: "
                    f"{type(e).__name__}: {e}"
                )
                logs[stream] = [f"Error retrieving {stream} logs: {str(e)}"]

        return logs

    def _read_log_stream(self, actor_id: str, tail: int, suffix: str) -> List[str]:
        """Read one of an actor's log streams and return it as lines.

        Args:
            actor_id: Ray actor ID to retrieve the stream from.
            tail: Number of lines to retrieve from the end of the stream, or -1
                  for the whole stream. Never 0 -- the caller returns before here.
            suffix: ``"out"`` or ``"err"``.

        Returns:
            The stream's lines. If the stream was longer than
            ``_MAX_LOG_BYTES_PER_STREAM`` the OLDEST bytes are dropped and the
            first returned line says how many, so a short answer always says it
            is short.
        """
        # ⚠ READ EVERY CHUNK, AND DECODE ONCE AFTER JOINING THEM.
        #
        # Two separate defects lived in the single `next(get_log(...))` this
        # replaces. Both are in how Ray's generator works
        # (ray/util/state/api.py, ray 2.55.1):
        #
        #     for chunk in r.iter_content(chunk_size=None):
        #         if encoding is not None:
        #             chunk = chunk.decode(encoding=encoding, errors=errors)
        #         yield chunk
        #
        # 1. IT YIELDS MANY CHUNKS, and `next()` took the first one only. The
        #    log agent sends 64 KiB blocks, so `tail=-1` -- the value documented
        #    as "all available logs" -- returned the first 64 KiB of the file and
        #    stopped. Measured on a real local Ray actor whose log file was
        #    244,035 B / 4,002 lines: `tail=-1` returned 1,076 lines, 26.9% of
        #    it. Worse, a whole-file read starts at offset 0, so those were the
        #    OLDEST lines: the first line returned was `:job_id:...` and the last
        #    was line 1073, while `tail=30` correctly returned lines 3970-3999.
        #    So `-1` was not a bigger tail than 30 -- it was the wrong end of the
        #    file, which is the opposite of what someone chasing a crash needs.
        #
        # 2. IT DECODES EACH CHUNK SEPARATELY, with `errors="strict"` by default.
        #    A multi-byte UTF-8 character that straddles a chunk boundary is
        #    therefore split across two `.decode()` calls and raises. `-1` is the
        #    only value that reads from offset 0, so it is the only one that
        #    crosses the boundary at 65536. Measured on a live external-cluster
        #    worker: `Error retrieving logs: 'utf-8' codec can't decode bytes in
        #    position 65534-65535: unexpected end of data`, on a replica that
        #    returned its log fine at every smaller tail. Reproduced locally
        #    with a run of 3-byte characters: `'utf-8' codec can't decode byte
        #    0xe2 in position 65535`.
        #
        # Asking for `encoding=None` gets the raw bytes, and decoding the joined
        # bytes ONCE fixes (2) properly: a character split across a boundary is
        # whole again before anything tries to decode it. Passing
        # `errors="replace"` per chunk instead would stop the exception while
        # still corrupting every boundary character, which is why it is not what
        # this does. `errors="replace"` is still used on the joined bytes,
        # because a log file really can hold bytes that are not UTF-8 at all
        # (binary output, a half-written line at a crash) and one such byte must
        # not cost the reader the whole stream.
        # ⚠ A STREAM THAT DIES PARTWAY THROUGH MUST STILL YIELD WHAT ARRIVED.
        #
        # This is an exposure the whole-stream read CREATES, and review caught it
        # here rather than in production. The old `next(...)` read one 64 KiB
        # chunk, so there was no "partway" to fail at. Reading the whole file
        # over HTTP means a drop mid-transfer is possible, and it is MOST likely
        # on exactly the long-lived, large logs this method exists to return. If
        # the exception simply propagated, the per-stream handler above would
        # replace the stream with one error line and discard every byte already
        # in hand -- the same "we had it and threw it away" failure this change
        # removes between streams, reintroduced inside one.
        #
        # So the iteration is guarded: anything raised after at least one chunk
        # has arrived is reported as a line APPENDED to what did arrive, and the
        # lines are returned. Appended rather than prepended because it happened
        # after that output, and a log reader reads downwards.
        #
        # A failure BEFORE the first chunk is deliberately left to propagate.
        # There is nothing partial to preserve, and the per-stream handler's
        # single error line is the right answer -- it is also what keeps a whole
        # stream failing behave exactly as the isolation cases pin it.
        kept: List[bytes] = []
        kept_bytes = 0
        dropped_bytes = 0
        # Whether the LAST byte dropped off the front was itself a newline, in
        # which case what survives already starts at a whole line and the trim
        # below must not run. Without this, dropping a chunk that happens to end
        # on a newline costs the whole first retained line.
        dropped_ended_on_newline = False
        truncated_by: Optional[str] = None
        try:
            for chunk in get_log(
                address=self.gcs_address,
                actor_id=actor_id,
                tail=tail,
                timeout=DEFAULT_RPC_TIMEOUT,
                suffix=suffix,
                encoding=None,  # raw bytes; see above -- we decode once, below
            ):
                kept.append(chunk)
                kept_bytes += len(chunk)
                # Evict whole chunks from the front while the ones behind the
                # oldest already cover the limit. Whole-chunk eviction is what
                # keeps this cheap: the alternative, trimming a single buffer on
                # every chunk, re-copies the retained bytes once per chunk read.
                while kept and kept_bytes - len(kept[0]) >= _MAX_LOG_BYTES_PER_STREAM:
                    evicted = kept.pop(0)
                    dropped_bytes += len(evicted)
                    kept_bytes -= len(evicted)
                    if evicted:
                        dropped_ended_on_newline = evicted.endswith(b"\n")
        except Exception as e:
            if not kept:
                raise
            truncated_by = f"{type(e).__name__}: {e}"
            logger.warning(
                f"Reading {suffix} of actor {actor_id} stopped after "
                f"{kept_bytes} bytes: {truncated_by}"
            )

        raw = b"".join(kept)
        if len(raw) > _MAX_LOG_BYTES_PER_STREAM:
            overflow = len(raw) - _MAX_LOG_BYTES_PER_STREAM
            # This cut is the later one, so it, not the eviction above, decides
            # where the retained region now begins. ``overflow >= 1`` here.
            dropped_ended_on_newline = raw[overflow - 1 : overflow] == b"\n"
            raw = raw[overflow:]
            dropped_bytes += overflow
        if dropped_bytes and not dropped_ended_on_newline:
            # Start at a whole line. The cut lands wherever the byte count falls,
            # so without this the first line is a fragment of one -- and, if the
            # cut split a multi-byte character, a fragment opening with U+FFFD.
            # A reader cannot tell that from a line the replica really wrote.
            #
            # ⚠ KEYED ON dropped_bytes, NOT ON len(raw) > the limit. The two are
            # not the same condition, and the difference was a live defect. The
            # fragment comes from dropping bytes off the FRONT, which the
            # whole-chunk eviction above also does -- and that loop stops at
            # ``>=``, so it can leave the retained bytes EXACTLY at the limit.
            # ``len(raw) > limit`` is then false, no trim ran, and the stream
            # opened on a fragment: with full 64 KiB chunks that is every
            # stream over the limit whose read also stopped partway, not a rare
            # boundary case. Keying on "did anything get dropped" also leaves a
            # COMPLETE log of exactly the limit alone -- which a bare ``>=``
            # here would have trimmed and then mislabelled as truncated, since
            # the notice below fires on the same counter.
            #
            # ⚠ AND SKIPPED when the last dropped byte was a newline: the
            # retained bytes already open on a whole line, so trimming would
            # throw an intact line away. "Some bytes were dropped" does not
            # imply "the front is now mid-line".
            #
            # The one case this cannot honour is a single line longer than the
            # retained window: ``find`` returns -1, there is no newline to trim
            # to, and the stream opens mid-line. Discarding everything would be
            # worse than a fragment, so the fragment is kept and the limit is
            # stated rather than guaranteed away -- see the note on
            # _MAX_LOG_BYTES_PER_STREAM.
            newline = raw.find(b"\n")
            if newline != -1:
                dropped_bytes += newline + 1
                raw = raw[newline + 1 :]
        lines = raw.decode("utf-8", errors="replace").splitlines()
        if dropped_bytes:
            # Say what was dropped, in the data. A truncated log that does not
            # admit it is worse than no log: a reader concludes the replica
            # started here.
            lines.insert(
                0,
                f"[{dropped_bytes} earlier bytes of this stream were omitted: "
                f"over the {_MAX_LOG_BYTES_PER_STREAM} byte per-stream limit. "
                f"The newest output is below.]",
            )
        if truncated_by is not None:
            lines.append(
                f"[Reading this stream stopped early after {kept_bytes} bytes "
                f"and the rest could not be read: {truncated_by}. "
                f"The output above did arrive.]"
            )
        return lines

    def _replica_metadata(
        self, application_id: str, deployment_name: str, replica_id: str
    ) -> Tuple[Optional[float], Optional[str]]:
        """Look up a replica's ``(creation_timestamp, timezone)``, or ``(None, None)``.

        Never raises. That is the point of it existing: it is called OUTSIDE the
        try block that guards log retrieval, so the handler there can still
        report when a replica was created and in which timezone. A registration
        record of an unexpected shape yields no metadata rather than an
        exception, which is the same outcome as no record at all.
        """
        with self._state_lock:
            record = (
                self.application_replicas.get(application_id, {})
                .get(deployment_name, {})
                .get(replica_id)
            )
        if not record:
            return None, None
        try:
            # Unpack: (actor_id, timestamp, timezone)
            _, creation_timestamp, timezone = record
        except (TypeError, ValueError):
            logger.warning(
                f"Replica registration for '{replica_id}' of deployment "
                f"'{deployment_name}' has an unexpected shape; reporting its logs "
                f"without a timestamp or timezone."
            )
            return None, None
        return creation_timestamp, timezone

    @staticmethod
    def _log_error_entry(
        error: BaseException,
        creation_timestamp: Optional[float] = None,
        timezone: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Build the replica entry used when log retrieval failed outright.

        Carries whatever metadata the caller already had. Before this existed the
        entry was ``{"stdout": [], "stderr": [one error line]}`` and nothing else,
        so a failure took the replica's timestamp and timezone with it even though
        they were never the thing that failed.

        Note this is the LAST resort: ``get_actor_logs`` now isolates a failure to
        the stream it happened in, so reaching here means something outside either
        stream's retrieval went wrong.
        """
        entry: Dict[str, Any] = {}
        if creation_timestamp is not None:
            entry["creation_timestamp"] = creation_timestamp
        if timezone is not None:
            entry["timezone"] = timezone
        entry["stdout"] = []
        entry["stderr"] = [f"Error retrieving logs: {str(error)}"]
        return entry

    @_touch_on_call
    @ray.method(concurrency_group="reads")
    def get_deployment_logs(
        self,
        application_id: str,
        deployment_name: str,
        n_previous_replica: int = 0,
        tail: int = 30,
        death_causes: Optional[Dict[str, Optional[Dict[str, str]]]] = None,
        death_cause_query_failed: bool = False,
    ) -> Dict[str, Dict[str, List[str]]]:
        """
        Get logs for all replicas of a Ray Serve deployment.

        Retrieves stdout and stderr logs from all active replicas and optionally
        from recently terminated replicas. This provides a comprehensive view of
        deployment behavior across all instances.

        Args:
            application_id: Name of the Ray Serve application.
            deployment_name: Name of the deployment within the application.
            n_previous_replica: Number of most recent dead replicas to include.
                               Set to 0 to omit replica LOGS; the death cause of
                               every abnormally-dead replica is still reported,
                               and deliberate stops are returned as a count under
                               ``_deliberately_stopped_replicas``.
                               Set to -1 to get logs from all dead replicas.
                               Default is 0.
            tail: Number of lines to retrieve from the end of each log.
                  Use 0 for no log lines from any replica, active or dead, while
                  still listing which replicas exist and why any of them died.
                  Use -1 to get the entire log. Default is 30.
            death_causes: A pre-fetched actor-id -> cause map, or None to fetch one.
                  The underlying query is CLUSTER-WIDE -- it lists every dead actor
                  whatever deployment it belonged to -- so running it once per
                  deployment repeats identical work for each one of an application's
                  deployments. ``AppsManager`` fetches it ONCE per ``get_app_status``
                  and passes it to every deployment. ``None`` here means "no map was
                  supplied", which is not the same as the map being EMPTY: an empty
                  map is a successful query that matched nothing, while a failed
                  query also yields None from ``_get_actor_death_causes`` and makes
                  this method report no deaths at all rather than invent unexplained
                  ones.
            death_cause_query_failed: set by the caller when the HOISTED query failed.
                  ``death_causes=None`` cannot express that on its own -- it already means
                  "no map supplied" -- and treating the two alike made a failed hoist
                  re-query once per deployment.

        Returns:
            Dictionary mapping replica IDs to their log dictionaries:
            {
                "replica_1": {
                    "stdout": ["line1", "line2", ...],
                    "stderr": ["error1", ...]
                },
                "replica_2": {...}
            }
            Error messages are included in stderr if log retrieval fails.
            Dead replicas additionally carry ``death_cause``
            (``{"reason", "message"}``, or None if Ray no longer holds one).
            At the default ``n_previous_replica=0`` EVERY abnormally-dead replica is
            reported -- not one chosen replica -- each with empty log lists and
            ``logs_omitted: True``, so a caller using defaults learns that something
            died and why without paying for its logs. Replicas that were stopped
            DELIBERATELY (scale-down, redeploy) are not listed individually; they are
            returned as a count under ``_deliberately_stopped_replicas``.

            That count is the one key in this mapping whose value is NOT a replica
            dict. ``AppsManager`` LIFTS it into a sibling ``deliberately_stopped_replicas``
            field on the deployment before any consumer sees it -- rebuilding this
            mapping rather than mutating the one returned here -- because every consumer
            iterates it as replica-id -> stream-dict and an int in it raises
            ``AttributeError``. A caller invoking this method DIRECTLY gets the raw
            shape and must skip the key itself.
        """
        logs = {}

        # Get active replicas from Ray Serve
        active_replicas = self.get_deployment_replicas(
            application_id=application_id, deployment_name=deployment_name
        )

        # Logs of active replicas
        for replica_id, actor_id in active_replicas.items():
            # Read the metadata BEFORE the try, so the handler below still has it.
            # It used to be read inside, which meant a failure anywhere in the
            # block returned an entry with no `creation_timestamp` and no
            # `timezone` -- and a log line cannot be placed in time without them.
            replica_creation, replica_tz = self._replica_metadata(
                application_id, deployment_name, replica_id
            )
            try:
                logs[replica_id] = self.get_actor_logs(
                    actor_id=actor_id,
                    tail=tail,
                    timezone=replica_tz,
                    creation_timestamp=replica_creation,
                )
            except Exception as e:
                logs[replica_id] = self._log_error_entry(
                    e, replica_creation, replica_tz
                )

        # Logs of previously registered replicas.
        #
        # Snapshotted under the lock, not iterated in place: a replica
        # registering while this comprehension runs would raise "dictionary
        # changed size during iteration". The lock is released before any log
        # is read -- holding it across the log reads would put every other
        # caller back behind the slowest one.
        with self._state_lock:
            registered_replicas = dict(
                self.application_replicas.get(application_id, {}).get(
                    deployment_name, {}
                )
            )
        dead_replica_ids = [
            replica_id
            for replica_id in registered_replicas.keys()
            if replica_id not in active_replicas
        ]

        if n_previous_replica == 0:
            # Report THAT a replica died and why, without its logs.
            #
            # The default used to return here outright, so a caller using default
            # arguments saw no dead replica and no death_cause and concluded nothing
            # had died — the same wrong-layer diagnosis this field exists to prevent,
            # one level up.
            #
            # EVERY abnormal death is reported, not one chosen replica.
            #
            # This used to describe only `dead_replica_ids[-1]`, to hold the cost
            # to a single GCS lookup. That is registration order, not death
            # order, and review measured what it costs: A registers and later
            # dies of OOM, B is added by autoscaling and then deliberately
            # scaled down, and the default reports B's RAY_KILL while A's OOM
            # never appears. The operator reads "deliberate stop" and concludes
            # nothing crashed — the wrong-layer diagnosis this field exists to
            # prevent, reintroduced one level up.
            #
            # Ordering cannot be repaired: ray's ActorState carries no death
            # timestamp, so "most recent" is not knowable here. So the choice is
            # removed instead, and the cost objection is answered by fetching
            # every dead actor in ONE query rather than one per replica.
            #
            # A deliberate RAY_KILL is still summarised rather than listed: it is
            # the routine case, it is what floods a long-lived deployment, and
            # it is never the thing an operator is hunting. A crash is never
            # dropped to make room for one.
            #
            # No log lines are fetched, which is the expensive half: asking "did
            # something die, and why" is one query, and asking "show me its
            # output" stays behind n_previous_replica > 0.
            if dead_replica_ids:
                actor_ids = {
                    replica_id: registered_replicas[replica_id][0]
                    for replica_id in dead_replica_ids
                }
                if death_cause_query_failed:
                    # The HOISTED query already failed. `death_causes=None` cannot carry that:
                    # it is overloaded with "no map was supplied", so falling through here
                    # re-ran the cluster-wide query ONCE PER DEPLOYMENT -- five lookups for one
                    # get_app_status, each able to block for the full RPC timeout, in exactly
                    # the case where the query is slow. A separate flag is the whole fix.
                    return logs
                causes = (
                    death_causes
                    if death_causes is not None
                    else self._get_actor_death_causes(list(actor_ids.values()))
                )
                if causes is None:
                    # The lookup FAILED. Reporting every dead replica as an unexplained
                    # death would turn one failed GCS call into N fabricated incidents,
                    # and an operator cannot tell those from real ones. Say nothing about
                    # deaths rather than saying something false; the warning is already
                    # in the worker log.
                    return logs
                deliberate = 0
                for replica_id, actor_id in actor_ids.items():
                    cause = causes.get(actor_id)
                    if cause and cause.get("reason") == "RAY_KILL":
                        deliberate += 1
                        continue
                    logs[replica_id] = {
                        "stdout": [],
                        "stderr": [],
                        "death_cause": cause,
                        "logs_omitted": True,
                    }
                if deliberate:
                    logs["_deliberately_stopped_replicas"] = deliberate
            return logs
        # Add logs of the n most recent dead replicas (or all if n_previous_replica is -1)
        dead_replicas_to_fetch = (
            dead_replica_ids[::-1]
            if n_previous_replica == -1
            else dead_replica_ids[::-1][:n_previous_replica]
        )
        for replica_id in dead_replicas_to_fetch:
            actor_id, replica_creation, replica_tz = registered_replicas[replica_id]
            try:
                actor_logs = self.get_actor_logs(
                    actor_id=actor_id,
                    tail=tail,
                    timezone=replica_tz,
                    creation_timestamp=replica_creation,
                )
                logs[replica_id] = actor_logs
            except Exception as e:
                logs[replica_id] = self._log_error_entry(
                    e, replica_creation, replica_tz
                )
            # A replica killed mid-request writes no traceback, so its own logs
            # just stop. The cause lives in the GCS instead.
            logs[replica_id]["death_cause"] = self._get_actor_death_cause(actor_id)

        return logs
