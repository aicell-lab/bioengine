"""Build BioEngine apps for Ray Serve from v0.6.0 artifacts.

In the v0.11.4 model the worker never imports user code AND never touches
the filesystem. The worker only handles:

* manifest loading + ``format_version`` / ``authorized_users`` gate
* runtime_env composition (base pip + env_vars for the introspect task)
* mint a read-only Hypha download token (public artifacts need none)
* submit :func:`bioengine._app.bootstrap.introspect_app_in_ray_task` —
  that Ray task syncs source from Hypha and walks the type-hint composition
  graph, returning ``{spec}``
* kwargs validation against the returned spec
* resource accounting + ``_check_resources`` (the SLURM-aware gate)
* authorisation-rule resolution + ``ProxyDeployment`` argument assembly
* submit :func:`bioengine._app.bootstrap.build_and_run_application` — that
  Ray task does ``cls.bind(...)`` + ``serve.run(blocking=False)``

Every replica syncs its own source **per file from Hypha** (durable) using
the ``BIOENGINE_ARTIFACT_FILES_URL`` (+ optional token) in its ``env_vars`` —
no Ray-GCS package for the app source.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect as _inspect
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import ray
import yaml
from hypha_rpc.rpc import RemoteService
from hypha_rpc.utils import ObjectProxy
from ray import serve
from ray._private.runtime_env.packaging import get_uri_for_directory

import bioengine
from bioengine._app.bootstrap import (
    SPEC_FORMAT_VERSION,
    _ensure_jsonable,
    build_and_run_application,
    introspect_app_in_ray_task,
    validate_kwargs_against_spec,
)
from bioengine._app.replica_init import TASK_SYNCS_ITSELF
from bioengine._app.errors import BioEngineUserError
from bioengine._app.mixin import PROXY_TOKEN_KEY
from bioengine.apps.proxy_deployment import ProxyDeployment
from bioengine.apps.unchanged import (
    RENEWED_TOKEN_LIFE_S,
    framework_id,
    settings_fingerprint,
    token_dates,
)
from bioengine.cluster.head_preference import (
    head_preference,
    prefer_head,
    serve_accepts_preference,
)
from bioengine.utils import (
    create_logger,
    get_pip_requirements,
    latest_committed_version,
    update_requirements,
    validate_manifest,
)

#: Packages the worker dictates for every user replica venv, pinned to the
#: worker's *installed* distribution by :func:`get_pip_requirements`.
#:
#: Membership turns on one measured property of the Ray node image, because
#: Ray builds runtime_env venvs with ``--system-site-packages``. Measured on
#: ``rayproject/ray:2.55.1-py311-cpu``: ``pydantic`` and ``h2`` present,
#: ``httpx`` and ``httpcore`` absent.
#:
#: ``pydantic`` is therefore inherited, and pinning it would install a
#: venv-local copy shadowing the inherited one — fighting the inheritance
#: rather than complementing it. It stays out.
#:
#: ``httpx`` is the opposite case. ``hypha-rpc`` declares it *bare*, so the
#: hypha-rpc pin alone already pip-installs an unpinned httpx into every
#: replica, re-resolved against PyPI on each build (#0020's mechanism), and
#: ``import hypha_rpc`` loads it eagerly on the cloudpickle-load path. Naming
#: it here changes which version lands, not whether it lands: with and without
#: ``httpx[http2]==…`` the venv holds the same eight distributions, ``h2``
#: resolving from system site-packages.
#:
#: Open, and not fixable in this list: the inherited ``pydantic`` is only
#: *observed* inside bioengine's declared ``pydantic~=2.12.0`` band (node
#: 2.12.4 vs worker 2.12.0), never constrained to it, so a Ray base-image bump
#: can move it out with no signal. That check belongs at cluster connect — a
#: replica cannot read the band, bioengine reaching it as raw source with no
#: dist-info — and must warn, never refuse.
_USER_REPLICA_FRAMEWORK_PACKAGES = ["httpx", "hypha-rpc"]

#: Env-var name carrying the read-only token for the source of an app. Named rather than spelled inline because
#: it has to be *excluded* from one composed ``runtime_env`` while staying in
#: the dicts handed to Ray tasks as arguments — see
#: :meth:`AppBuilder._build_submit_runtime_env`. It is deliberately NOT
#: ``_SECRET_ENV_VAR_PREFIX``-prefixed: the setup hook reads it from
#: ``os.environ`` before ``__init__``, so it cannot come through the proxy
#: actor like the other secrets do.
_ARTIFACT_DOWNLOAD_TOKEN_KEY = "BIOENGINE_ARTIFACT_DOWNLOAD_TOKEN"

#: Prefix marking an env var as a deploy-time secret. Values under it are kept
#: out of every ``runtime_env`` the worker composes and are delivered to
#: replicas through the proxy actor instead; ``bioengine._app.mixin`` strips the
#: prefix replica-side. Spelled out there too — the replica gets bioengine as
#: raw source and must not import this module to learn one string.
_SECRET_ENV_VAR_PREFIX = "_BIOENGINE_SECRET_"


def split_secret_env_vars(
    env_vars: Dict[str, str],
) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Separate the replicas' env_vars from their secrets.

    Returns ``(replica_env_vars, secret_env_vars)``: the first is safe to put
    in a ``runtime_env``, the second must not be. Ray's runtime_env_agent
    writes every runtime_env it materialises into a plaintext per-node log, so
    a credential delivered that way is readable by anything that can read the
    log and outlives the replica that used it. The secrets go to the proxy
    actor instead (``AppBuilder.submit``) and the replica fetches them there
    (``bioengine._app.mixin``), with the prefix stripped since nothing is
    being hidden from a UI any more.

    ``BIOENGINE_SECRET_KEYS`` names what was sent, values excluded, so a
    replica whose fetch comes back short can say which key it was missing
    rather than letting the user's ``__init__`` run without it.

    The token for the source of the app goes to the proxy actor too. A replica needs it
    before ``__init__``, so ``bioengine._app.replica_init`` fetches it, only for the
    download, if ``BIOENGINE_ARTIFACT_TOKEN_STORED`` is set.

    One function because this is the single invariant the fix rests on: every
    dict reaching a ``runtime_env`` comes out of here.
    """
    replica_env_vars = {
        key: value
        for key, value in env_vars.items()
        if not key.startswith(_SECRET_ENV_VAR_PREFIX)
        and key != _ARTIFACT_DOWNLOAD_TOKEN_KEY
    }
    secret_env_vars = {
        key[len(_SECRET_ENV_VAR_PREFIX) :]: value
        for key, value in env_vars.items()
        if key.startswith(_SECRET_ENV_VAR_PREFIX)
    }
    if secret_env_vars:
        replica_env_vars["BIOENGINE_SECRET_KEYS"] = ",".join(sorted(secret_env_vars))
    if env_vars.get(_ARTIFACT_DOWNLOAD_TOKEN_KEY):
        secret_env_vars[_ARTIFACT_DOWNLOAD_TOKEN_KEY] = env_vars[
            _ARTIFACT_DOWNLOAD_TOKEN_KEY
        ]
        replica_env_vars["BIOENGINE_ARTIFACT_TOKEN_STORED"] = "1"
    return replica_env_vars, secret_env_vars


#: Tiny GPU reservation used only to bind a physical device (and populate
#: ``CUDA_VISIBLE_DEVICES``) when packing is driven by the ``VRAM_MB`` custom
#: resource. The ``VRAM_MB`` reservation — not this fraction — bounds how many
#: replicas share one GPU on a cluster that advertises real per-node VRAM.
_GPU_HANDLE_EPSILON = 0.01

#: Fraction-fallback sizing (no ``VRAM_MB`` advertised): round the derived
#: ``num_gpus`` to this many decimals for clean, predictable packing, and clamp
#: a request up to ``_GPU_FRACTION_GRACE`` over a whole GPU to 1.0 rather than
#: rejecting it — a "16 GB" card typically reports ~15360 MB, so a literal
#: ``gpu_memory_mb=16384`` would otherwise fail to deploy.
_GPU_FRACTION_DECIMALS = 2
_GPU_FRACTION_GRACE = 0.1


# How long to wait for a cancelled build task to actually finish. ``ray.cancel``
# only REQUESTS cancellation, so the ref becoming ready is the first evidence the
# task has stopped. Bounded so a task wedged in a runtime_env install cannot hold
# an undeploy open; a timeout is reported as "not confirmed", never as success.
_BUILD_CANCEL_WAIT_SECONDS = 30.0


#: The limit for the packages that the worker needs to look at an application.
FIRST_LOOK_TIMEOUT_SECONDS = 600


class AppBuilder:
    """Build BioEngine apps from artifact storage for Ray Serve.

    See module docstring for the v0.6.0 design. The public surface
    (``__init__``, ``complete_initialization``, ``update_data_server_url``,
    ``build``) is unchanged from v0.5; the implementation has been replaced.
    """

    def __init__(
        self,
        apps_workdir: Union[str, Path],
        server_url: str,
        log_file: Optional[str] = None,
        proxy_actor_name: Optional[str] = None,
        elastic_gpu_cluster: bool = False,
        setup_timeout_seconds: int = 3600,
        debug: bool = False,
    ) -> None:
        self.logger = create_logger(
            name="AppBuilder",
            level=logging.DEBUG if debug else logging.INFO,
            log_file=log_file,
        )
        self.apps_workdir = Path(apps_workdir)
        self.server: Optional[RemoteService] = None
        self.artifact_manager: Optional[ObjectProxy] = None
        self.worker_service_id: Optional[str] = None
        self.proxy_actor_name: Optional[str] = proxy_actor_name
        self.elastic_gpu_cluster: bool = elastic_gpu_cluster
        # Ray ends an installation after 600 s if nobody says otherwise, and then starts
        # from nothing: an application with large packages would never get ready.
        self.setup_timeout_seconds: int = setup_timeout_seconds
        self.server_url: str = server_url
        self.data_server_url: Optional[str] = None
        # Application ids whose cancelled build task was NOT confirmed finished. Such a task
        # may still reach ``serve.run`` and re-create the application after the undeploy has
        # deleted it, so the undeploy has to be able to ASK — a log line it cannot read is not
        # a signal. Drained by ``take_unconfirmed_build_cancellation``.
        self._unconfirmed_build_cancellations: Set[str] = set()

    def complete_initialization(
        self,
        server: RemoteService,
        artifact_manager: ObjectProxy,
        worker_service_id: str,
    ) -> None:
        self.server = server
        self.artifact_manager = artifact_manager
        self.worker_service_id = worker_service_id

    def update_data_server_url(self, data_server_url: str) -> None:
        self.data_server_url = data_server_url

    def take_unconfirmed_build_cancellation(self, application_id: str) -> bool:
        """Report AND clear whether this app's cancelled build task was left unconfirmed.

        Draining is deliberate: the answer describes one teardown, and the caller acts on it by
        keeping the tracking entry. Leaving it set would make every later stop of the same id
        report the same stale hazard.
        """
        if application_id in self._unconfirmed_build_cancellations:
            self._unconfirmed_build_cancellations.remove(application_id)
            return True
        return False

    # ────────────────────────── manifest ─────────────────────────────────

    async def _load_manifest(
        self, artifact_id: str, version: Optional[str] = None
    ) -> tuple[Dict[str, Any], Optional[str]]:
        """Load the manifest from the artifact (or local dev path) and validate."""
        manifest: Optional[Dict[str, Any]] = None
        resolved_version: Optional[str] = version

        if os.environ.get("BIOENGINE_LOCAL_ARTIFACT_PATH"):
            artifact_folder = artifact_id.split("/")[1]
            local_path = (
                Path(os.environ["BIOENGINE_LOCAL_ARTIFACT_PATH"])
                / artifact_folder
                / "manifest.yaml"
            )
            if local_path.exists():
                with open(local_path, "r") as f:
                    manifest = yaml.safe_load(f)
                # No artifact history to resolve a version against, but every
                # downstream consumer (introspect task, replica setup hook)
                # requires a non-empty BIOENGINE_ARTIFACT_VERSION to key the
                # source cache on.
                resolved_version = version or manifest.get("version") or "local"
            else:
                self.logger.warning(
                    f"Local manifest file not found: {local_path}. "
                    f"Fetching from remote artifact manager."
                )

        if manifest is None:
            artifact = await self.artifact_manager.read(artifact_id, version=version)
            manifest = artifact.get("manifest")
            if manifest is None:
                raise ValueError(f"Manifest not found in artifact {artifact_id}.")
            if version is None:
                resolved_version = latest_committed_version(artifact)

        validate_manifest(manifest)
        return manifest, resolved_version

    # ─────────────────────── runtime_env compose ─────────────────────────

    def _build_env_vars(
        self,
        application_id: str,
        artifact_id: str,
        version: Optional[str],
        non_secret_env_vars: Dict[str, str],
        secret_env_vars: Dict[str, str],
        hypha_token: Optional[str],
        download_token: Optional[str],
    ) -> Dict[str, str]:
        """Compose the env_vars dict the replica's runtime_env will receive.

        The replica setup hook (``bioengine._app.replica_init``) reads
        ``BIOENGINE_APP_DIR`` + ``BIOENGINE_ARTIFACT_FILES_URL`` +
        ``BIOENGINE_ARTIFACT_VERSION`` from this dict to materialise the user source. The
        token for it is here for :func:`split_secret_env_vars`, which takes it out.

        ``HOME`` and ``TMPDIR`` are set here *as well as* by the setup hook,
        which computes the same paths under ``BIOENGINE_APP_DIR`` so they
        survive app version bumps and stay per-app-per-node (shared across
        replicas of the same app on the same node by design; see
        :doc:`v0.11.4 release notes`). The hook alone is not sufficient:
        Ray Serve does not honour
        ``runtime_env.worker_process_setup_hook`` for its replicas, so the
        hook is reached only through the ``sys.meta_path`` finder installed
        in ``bioengine/__init__.py``. That finder fires on the first
        *unresolved* import, at most once per process, and swallows its own
        failures — so a replica whose imports all resolve, or whose source
        sync raises, never receives ``HOME`` and writes to the image's read-only
        ``/home/ray``. ``runtime_env`` env_vars are applied by Ray before any
        user code imports, so this leg cannot be skipped.
        """
        env_vars: Dict[str, str] = {}
        env_vars.update(non_secret_env_vars)
        for key, value in secret_env_vars.items():
            env_vars[f"{_SECRET_ENV_VAR_PREFIX}{key}"] = value

        # Empty string is the caller's explicit "deploy without a token" — it
        # must leave HYPHA_TOKEN genuinely absent, not present and empty.
        if hypha_token:
            env_vars[f"{_SECRET_ENV_VAR_PREFIX}HYPHA_TOKEN"] = hypha_token

        worker_workspace = (
            self.server.config.workspace if self.server is not None else "local"
        )
        # Worker-workspace prefix so two workers serving the same Ray
        # cluster but different Hypha workspaces don't share state on disk.
        app_dir_name = f"{worker_workspace}-{application_id}"
        app_dir = self.apps_workdir / app_dir_name
        env_vars["BIOENGINE_APP_DIR"] = str(app_dir)
        # Must match the paths the setup hook computes, so a replica sees the
        # same HOME whether or not the hook ran. See the docstring for why the
        # hook alone is not enough.
        env_vars["HOME"] = str(app_dir / "home")
        env_vars["TMPDIR"] = str(app_dir / "tmp")
        env_vars["TMP"] = env_vars["TMPDIR"]
        env_vars["TEMP"] = env_vars["TMPDIR"]
        # Create them from here too, so HOME exists even for a replica whose
        # hook never fires. Best-effort: on a venue where the worker cannot
        # write `apps_workdir` the replica side still creates them, and
        # refusing the deploy over it would break deployments that work today.
        for _path in (app_dir / "home", app_dir / "tmp"):
            try:
                _path.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                self.logger.warning(
                    f"Could not pre-create {_path} for '{application_id}' "
                    f"({exc}); the replica will have to create it itself."
                )

        if self.server is not None:
            env_vars["HYPHA_SERVER_URL"] = self.server_url
            env_vars["HYPHA_WORKSPACE"] = worker_workspace
        env_vars["HYPHA_ARTIFACT_ID"] = artifact_id
        env_vars["BIOENGINE_ARTIFACT_ID"] = artifact_id
        if version is not None:
            env_vars["HYPHA_ARTIFACT_VERSION"] = version
            env_vars["BIOENGINE_ARTIFACT_VERSION"] = version
            artifact_workspace, alias = artifact_id.split("/", 1)
            # Files endpoint: lists files (name/type/size/last_modified) for the
            # per-file incremental sync, and serves each file at
            # ``{files_url}/{relpath}?version=&token=``. See replica_init.py.
            env_vars["BIOENGINE_ARTIFACT_FILES_URL"] = (
                f"{self.server_url.rstrip('/')}/{artifact_workspace}"
                f"/artifacts/{alias}/files"
            )
            if download_token:
                env_vars[_ARTIFACT_DOWNLOAD_TOKEN_KEY] = download_token

        if self.worker_service_id:
            env_vars["BIOENGINE_WORKER_SERVICE_ID"] = self.worker_service_id
        if self.proxy_actor_name:
            env_vars["BIOENGINE_PROXY_ACTOR_NAME"] = self.proxy_actor_name
        if self.data_server_url:
            env_vars["BIOENGINE_DATA_SERVER_URL"] = self.data_server_url
        env_vars["BIOENGINE_APPLICATION_ID"] = application_id

        for key, value in list(env_vars.items()):
            if not isinstance(value, str):
                env_vars[key] = str(value)
        return env_vars

    @staticmethod
    def _bioengine_gcs_uri() -> str:
        """Content-hashed ``gcs://_ray_pkg_<hash>.zip`` URI for the worker's
        ``bioengine`` package.

        :func:`get_uri_for_directory` is a pure-Python hash — no upload
        happens here. The bytes were already pushed to the Ray cluster's
        internal GCS by the worker's ``ray.init`` job-level py_modules
        (:meth:`bioengine.cluster.ray_cluster.RayCluster.connect`); we
        just re-derive the same URI so Ray Serve replica runtime_envs
        can point at the cached package without going back through the
        ray-client gRPC bridge that wedges on per-deploy uploads.

        ``include_gitignore`` switched from optional to required between
        Ray patch versions; the inspect gate keeps us cross-compatible.
        """
        import inspect

        bioengine_dir = str(Path(bioengine.__file__).parent.resolve())
        kwargs: Dict[str, Any] = {}
        if "include_gitignore" in inspect.signature(get_uri_for_directory).parameters:
            kwargs["include_gitignore"] = False
        return get_uri_for_directory(bioengine_dir, **kwargs)

    def _build_submit_runtime_env(
        self,
        env_vars: Dict[str, str],
    ) -> Dict[str, Any]:
        """Compose the runtime_env for the ``build_and_run_application`` Ray task.

        No ``py_modules`` is set here: the task imports ``bioengine`` via
        Ray's per-field inheritance of the worker's job-level py_modules
        (set by :meth:`bioengine.cluster.ray_cluster.RayCluster.connect`).
        It materialises the user app source itself via
        :func:`bioengine._app.replica_init._ensure_source` — same flow as Ray
        Serve replicas. It reads the ``BIOENGINE_*`` keys from its own
        ``os.environ``, which it populates from the env mapping it is handed as
        a task *argument*; most of those keys are also in the dict below, but
        the download token deliberately is not (next paragraph).

        Task-level ``py_modules`` would need a ``gcs://`` URI Ray could
        accept; producing one requires ``upload_package_if_needed``, which
        in external-cluster mode wedges the worker's asyncio loop talking
        to the ray-client gRPC bridge. Hypha downloads sidestep that.

        ``BIOENGINE_ARTIFACT_DOWNLOAD_TOKEN`` is deliberately **excluded** from
        this dict, and no consumer depends on it. Both tasks composed from this dict receive their
        env mapping as a plain task **argument** and apply it onto their own
        ``os.environ`` *before* calling ``_ensure_source``:
        ``introspect_app_in_ray_task`` gets ``task_env_vars`` (derived in
        :meth:`_introspect_via_ray_task` from the full ``env_vars``, not from
        here), and ``build_and_run_application`` gets
        ``BuiltApp.replica_env_vars``, which say that the token is in the proxy
        actor. A task argument travels through the
        object store; only ``runtime_env`` is materialised by Ray's
        ``runtime_env_agent``, which writes what it materialises into a
        plaintext per-node log. So dropping the key here removes a
        workspace-read credential from that log without removing it from any
        process that reads it.

        This rests on the apply-before-``_ensure_source`` ordering in both
        tasks. ``tests/apps/test_submit_runtime_env_excludes_download_token.py``
        asserts that ordering alongside the exclusion, so a refactor that drops
        an apply loop fails there rather than silently breaking source sync.

        A Serve replica has no argument channel. It fetches the token from the
        proxy actor, see :func:`split_secret_env_vars`.

        ``pip`` is the BioEngine baseline only — every module containing
        ``@bioengine.app`` (and anything they transitively import at top
        level) is required to be importable with just ``bioengine[worker]``
        and the standard library. Heavy application dependencies belong in
        the decorator's ``pip=`` arg (where Ray Serve installs them once
        per replica) and are imported lazily inside method bodies or from
        sibling modules that aren't imported during introspection.
        """
        base_pip = update_requirements(
            [],
            select=["httpx", "hypha-rpc", "pydantic"],
            extras=["worker"],
        )
        task_env = {
            k: v
            for k, v in env_vars.items()
            if not k.startswith(_SECRET_ENV_VAR_PREFIX)
            and k != _ARTIFACT_DOWNLOAD_TOKEN_KEY
        }
        return {
            "pip": base_pip,
            "env_vars": {**task_env, TASK_SYNCS_ITSELF: "1"},
            # Only small packages, and the worker deploys nothing else meanwhile: a hang
            # here must end sooner than the installation of an application may take.
            "config": {
                "setup_timeout_seconds": min(
                    self.setup_timeout_seconds, FIRST_LOOK_TIMEOUT_SECONDS
                )
            },
        }

    async def _introspect_via_ray_task(
        self,
        entry_id: str,
        env_vars: Dict[str, str],
        submit_runtime_env: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Submit :func:`introspect_app_in_ray_task` as a Ray task.

        The task syncs the user package from Hypha (token in ``env_vars``),
        walks the type-hint composition graph, and returns the
        ``{spec, source_signature}`` payload. We never touch the worker's
        filesystem.

        Strips the ``_BIOENGINE_SECRET_*`` keys from ``env_vars`` before
        passing into the task to keep secrets out of Ray's logs; the
        introspect task only needs the download URL/token + APP_DIR +
        VERSION, none of which is secret-prefixed.

        ``task_env_vars`` is derived from ``env_vars`` — the full dict — and
        **must not** be derived from ``submit_runtime_env["env_vars"]``, which
        deliberately has ``BIOENGINE_ARTIFACT_DOWNLOAD_TOKEN`` removed (see
        :meth:`_build_submit_runtime_env`). This argument is the channel that
        carries the token to the task; the task applies it onto its own
        ``os.environ`` before syncing source. Sourcing it from the runtime_env
        instead would make every private-artifact introspect sync anonymously
        and fail, and would do so silently.
        """
        task_env_vars = {
            k: v
            for k, v in env_vars.items()
            if not k.startswith(_SECRET_ENV_VAR_PREFIX)
        }
        try:
            return await asyncio.to_thread(
                ray.get,
                # max_calls=1 forces a fresh worker process per introspect:
                # Ray pools task workers, and _load_app_class imports the user
                # modules into that process's sys.modules. A reused worker
                # would return a stale cached module (Python resolves imports
                # from sys.modules before sys.path), so the spec — and the
                # by-value-pickled deployment class — would capture old code
                # even after the on-disk source is refreshed.
                ray.remote(num_cpus=0, max_calls=1, runtime_env=submit_runtime_env)(
                    introspect_app_in_ray_task
                ).remote(entry_id, task_env_vars),
            )
        except ray.exceptions.RayTaskError as exc:
            cause = exc.cause if isinstance(exc.cause, Exception) else exc
            raise BioEngineUserError(str(cause)) from exc

    # ───────────────────────── kwargs translation ────────────────────────

    @staticmethod
    def _translate_kwargs_keys(
        spec: Dict[str, Any], kwargs: Dict[str, Dict[str, Any]]
    ) -> Dict[str, Dict[str, Any]]:
        """Accept ``{ClassName: ...}`` or ``{module:qualname: ...}`` and
        return the canonical ``{module:qualname: ...}`` form.

        Class names must be unambiguous; ambiguous names raise so the user
        switches to the full form.
        """
        if not kwargs:
            return {}

        by_qualname: Dict[str, Optional[str]] = {}
        for cid, meta in spec["classes"].items():
            q = meta["qualname"]
            by_qualname[q] = cid if q not in by_qualname else None

        translated: Dict[str, Dict[str, Any]] = {}
        for key, value in kwargs.items():
            if ":" in key:
                if key not in spec["classes"]:
                    raise BioEngineUserError(
                        f"Unknown class id {key!r}. Known: {sorted(spec['classes'])}."
                    )
                translated[key] = value
                continue
            target = by_qualname.get(key)
            if target is None:
                if key in by_qualname:
                    raise BioEngineUserError(
                        f"Class name {key!r} is ambiguous in this app. "
                        f"Use the full 'module:qualname' form."
                    )
                raise BioEngineUserError(
                    f"Unknown class name {key!r}. Known: "
                    f"{sorted(q for q in by_qualname if by_qualname[q] is not None)}."
                )
            translated[target] = value
        return translated

    # ──────────────────────────── resources ──────────────────────────────

    @staticmethod
    def _sum_resources(
        spec: Dict[str, Any], proxy_memory_in_gb: float
    ) -> Dict[str, int]:
        totals: Dict[str, Union[int, float]] = {
            "num_cpus": 0,
            "num_gpus": 0,
            "memory": 0,
            "VRAM_MB": 0,
        }
        for meta in spec["classes"].values():
            opts = meta.get("ray_actor_options", {})
            totals["num_cpus"] += opts.get("num_cpus", 0)
            totals["num_gpus"] += opts.get("num_gpus", 0)
            totals["memory"] += opts.get("memory", 0)
            # VRAM-based packing carries GPU demand as a custom resource with a
            # near-zero num_gpus, so sum it separately for the SLURM autoscaler.
            totals["VRAM_MB"] += (opts.get("resources") or {}).get("VRAM_MB", 0)
        # ProxyDeployment overhead — CPU/GPU come from the decorator;
        # memory reservation is the deploy-time ``proxy_memory_in_gb``.
        proxy_opts = getattr(ProxyDeployment, "ray_actor_options", {}) or {}
        totals["num_cpus"] += proxy_opts.get("num_cpus", 0)
        totals["num_gpus"] += proxy_opts.get("num_gpus", 0)
        totals["memory"] += int(proxy_memory_in_gb * (1024**3))
        # num_gpus stays a float: fractional and epsilon reservations round to
        # zero as ints, which would understate the app's GPU demand.
        return {k: (float(v) if k == "num_gpus" else int(v)) for k, v in totals.items()}

    async def _get_cluster_gpu_sizing(self) -> Dict[str, Any]:
        """Ask the proxy actor how to size GPU reservations on this cluster.

        Returns ``{"vram_resource_advertised": bool, "min_gpu_total_mb":
        Optional[int], "elastic_gpu_cluster": bool}``. Falls back to a "nothing
        known" answer (whole-GPU reservation downstream) if the proxy is
        unreachable or has no GPU view yet — safer than guessing a fraction
        from stale data.
        """
        default = {"vram_resource_advertised": False, "min_gpu_total_mb": None}
        sizing = default
        if self.proxy_actor_name:
            try:
                proxy = ray.get_actor(name=self.proxy_actor_name, namespace="bioengine")
                sizing = await asyncio.to_thread(
                    ray.get, proxy.get_gpu_memory_sizing.remote()
                )
            except Exception:
                self.logger.warning(
                    "Could not query cluster GPU sizing from the proxy actor; "
                    "GPU apps will reserve a whole GPU each.",
                    exc_info=True,
                )
        sizing = dict(sizing)
        sizing["elastic_gpu_cluster"] = self.elastic_gpu_cluster
        return sizing

    async def make_download_token(
        self, artifact_id: str, or_raise: bool = False
    ) -> Optional[str]:
        """A read-only token for the source of an app. None if the worker may not make
        one; then the artifact is read anonymously, which works if it is public. After
        any other error too, unless ``or_raise``."""
        artifact_workspace = artifact_id.split("/", 1)[0]
        try:
            return await self.server.generate_token(
                {
                    "workspace": artifact_workspace,
                    "permission": "read",
                    "expires_in": RENEWED_TOKEN_LIFE_S,
                }
            )
        except Exception as exc:
            # The common expected case: this worker's token has no permission
            # on the artifact's workspace (e.g. a personal-workspace worker
            # deploying a public artifact from a shared collection). Hypha
            # wraps the server-side PermissionError in a RemoteException, so
            # we match on the message text — it's stable across recent Hypha
            # versions and the alternative (matching on RemoteError attrs) is
            # more fragile. Public artifacts still work via anonymous read.
            # A worker with some right there, but not that of an admin, gets the second.
            if any(
                answer in str(exc)
                for answer in (
                    "any permission for workspace",
                    "Only admin can generate token",
                )
            ):
                self.logger.info(
                    f"No cross-workspace grant on '{artifact_workspace}'; "
                    f"downloading '{artifact_id}' anonymously "
                    f"(works for public artifacts)."
                )
            elif or_raise:
                raise
            else:
                self.logger.warning(
                    f"generate_token for '{artifact_workspace}' failed ({exc}); "
                    "proceeding without a download token (works for public "
                    "artifacts)."
                )
            return None

    async def _store_replica_secrets(
        self, application_id: str, secret_env_vars: Dict[str, str]
    ) -> None:
        """Hand the app's secrets to the proxy actor for its replicas to fetch.

        Raises rather than letting the deploy proceed: every replica would
        reach ``__init__`` without the credential it was promised, which fails
        per replica with an error pointing at the user's code instead of here.
        Unlike :meth:`_get_cluster_gpu_sizing` there is no safe fallback — a
        whole GPU is a worse reservation, a missing token is a broken app.
        """
        if not secret_env_vars:
            return
        if not self.proxy_actor_name:
            raise RuntimeError(
                f"Cannot deploy '{application_id}' with "
                f"{len(secret_env_vars)} secret env var(s) "
                f"({', '.join(sorted(secret_env_vars))}): no proxy actor is "
                "configured to deliver them to the replicas."
            )
        proxy = ray.get_actor(name=self.proxy_actor_name, namespace="bioengine")
        await asyncio.to_thread(
            ray.get,
            proxy.set_app_secret_env_vars.remote(
                application_id=application_id,
                secret_env_vars=secret_env_vars,
            ),
        )

    def _keep_small_replicas_on_head(self, spec: Dict[str, Any]) -> Dict[str, Any]:
        """On SLURM, let the replicas without a GPU ask for the head node first.

        Call it once the GPU reservations are settled. Returns the options for the
        proxy, which holds the application's Hypha service. Both stay as they are
        on a cluster whose nodes this worker does not give back.
        """
        if not self.elastic_gpu_cluster:
            return {}
        if not serve_accepts_preference():
            self.logger.warning(
                f"Ray {ray.__version__} cannot place a replica on the head node by "
                "preference (Ray 2.54 or newer can). A replica without a GPU may land "
                "on a GPU job and stop with it when the job is given back."
            )
            return {}
        for meta in spec["classes"].values():
            prefer_head(meta["ray_actor_options"])
        return head_preference()

    @staticmethod
    def _apply_gpu_memory(
        spec: Dict[str, Any],
        disable_gpu: bool,
        gpu_sizing: Dict[str, Any],
        logger: logging.Logger,
    ) -> None:
        """Translate each class's ``gpu_memory_mb`` into a Ray GPU reservation.

        The decorator records the VRAM requirement but leaves the reservation
        to deploy time, where the target cluster's GPUs are known. Hybrid:
        when the cluster advertises a ``VRAM_MB`` custom resource, request it
        and let Ray pack by real memory (a tiny ``num_gpus`` only binds a
        device); otherwise derive a safe fraction from the smallest GPU so the
        replica fits on any node.
        """
        vram_advertised = bool(gpu_sizing.get("vram_resource_advertised"))
        min_gpu_mb = gpu_sizing.get("min_gpu_total_mb")

        for meta in spec["classes"].values():
            opts = meta.setdefault("ray_actor_options", {})
            gmb = meta.get("gpu_memory_mb")

            # The worker is the sole authority on the GPU reservation; clear any
            # residual so re-derivation is idempotent.
            opts.pop("num_gpus", None)
            resources = opts.get("resources")
            if isinstance(resources, dict):
                resources.pop("VRAM_MB", None)
                if not resources:
                    opts.pop("resources", None)

            if disable_gpu or not gmb:
                opts["num_gpus"] = 0
                continue

            # -1 is the portable "whole GPU": book the entire device on any
            # node regardless of its VRAM, so it never joins VRAM_MB packing.
            if gmb == -1:
                opts["num_gpus"] = 1.0
                continue

            # An elastic cluster (SLURM) may have no GPU node at deploy time, but
            # every worker it launches advertises VRAM_MB. Requesting VRAM up
            # front keeps the replica pending until the autoscaler provides such
            # a node, instead of locking in a whole-GPU reservation that would
            # then never be repacked.
            if vram_advertised or (
                gpu_sizing.get("elastic_gpu_cluster") and not min_gpu_mb
            ):
                opts["num_gpus"] = _GPU_HANDLE_EPSILON
                opts.setdefault("resources", {})["VRAM_MB"] = int(gmb)
            elif min_gpu_mb:
                fraction = round(int(gmb) / min_gpu_mb, _GPU_FRACTION_DECIMALS)
                if fraction > 1.0 + _GPU_FRACTION_GRACE:
                    raise BioEngineUserError(
                        f"gpu_memory_mb={gmb} does not fit the smallest GPU on "
                        f"the cluster ({min_gpu_mb} MB). Reduce gpu_memory_mb or "
                        f"deploy on a cluster with a larger GPU."
                    )
                opts["num_gpus"] = min(1.0, fraction)
            else:
                opts["num_gpus"] = 1.0
                logger.warning(
                    "No GPU VRAM visible on the cluster yet; app requesting "
                    "%s MB will reserve a whole GPU until a GPU node reports in.",
                    gmb,
                )

    # ────────────────────────── auth resolution ──────────────────────────

    @staticmethod
    def _resolve_authorized_users(
        manifest: Dict[str, Any],
        override: Optional[Union[Dict[str, List[str]], List[str]]],
        deploying_user: Optional[tuple],
        admin_users: Optional[List[str]],
    ) -> Dict[str, List[str]]:
        """Merge deploy-time override → manifest → injected admin/deploying user."""
        if override is not None:
            effective = override if isinstance(override, dict) else {"*": override}
        else:
            users = manifest.get("authorized_users", ["*"])
            effective = users if isinstance(users, dict) else {"*": users}

        deploying_entries: List[str] = []
        if deploying_user:
            dep_id, dep_email = deploying_user
            deploying_entries = [v for v in [dep_id, dep_email] if v]

        for key in list(effective):
            rule = list(effective[key])
            if "*" not in rule:
                additions = list(deploying_entries)
                if admin_users:
                    additions.extend(admin_users)
                for user in additions:
                    if user not in rule:
                        rule.append(user)
            seen: set[str] = set()
            effective[key] = [u for u in rule if not (u in seen or seen.add(u))]

        if "*" not in effective:
            fallback = list(deploying_entries)
            if admin_users:
                fallback.extend(admin_users)
            seen2: set[str] = set()
            effective["*"] = [u for u in fallback if not (u in seen2 or seen2.add(u))]
        return effective

    # ──────────────────────────── env sanitiser ──────────────────────────

    @staticmethod
    def _sanitize_recovery_env_vars(
        application_env_vars: Dict[str, Dict[str, str]],
    ) -> Tuple[Dict[str, Dict[str, str]], Dict[str, List[str]]]:
        """Strip secret-like keys from proxy app_data, and name what was stripped.

        The names ride along so an adopting worker can tell a complete env var
        dict from a reduced one; without them the reduced copy is
        indistinguishable from an app that declared no secrets.
        """
        kept: Dict[str, Dict[str, str]] = {}
        redacted: Dict[str, List[str]] = {}
        for cls_key, env in application_env_vars.items():
            kept[cls_key] = {
                k: v
                for k, v in env.items()
                if not k.startswith("_") and k != "HYPHA_TOKEN"
            }
            dropped = sorted(set(env) - set(kept[cls_key]))
            if dropped:
                redacted[cls_key] = dropped
        return kept, redacted

    # ────────────────────────────── build ────────────────────────────────

    async def build(
        self,
        application_id: str,
        artifact_id: str,
        version: str,
        application_kwargs: Dict[str, Dict[str, Any]],
        application_env_vars: Dict[str, Dict[str, Any]],
        hypha_token: Optional[str],
        disable_gpu: bool,
        max_ongoing_requests: int,
        proxy_memory_in_gb: float,
        debug: bool,
        started_at: Optional[float] = None,
        last_updated_at: Optional[float] = None,
        last_updated_by: Optional[str] = None,
        auto_redeploy: bool = False,
        ice_servers: Optional[List[Dict[str, Any]]] = None,
        authorized_users: Optional[Union[Dict[str, List[str]], List[str]]] = None,
        deploying_user: Optional[tuple] = None,
        admin_users: Optional[List[str]] = None,
        scaling: Optional[Dict[str, Dict[str, Any]]] = None,
        runs_as: str = "caller",
        source_digest: Optional[str] = None,
    ) -> "BuiltApp":
        """Construct the Ray Serve application for a v0.6.0 BioEngine app.

        ``runs_as`` says whose ``hypha_token`` it is: "worker" if the worker made it for
        an application of its start, else "caller". ``source_digest``: build from the
        files with this digest and no others.
        """
        self.logger.info(
            f"Building application '{application_id}' from artifact "
            f"'{artifact_id}' (version: {version})"
        )

        manifest, resolved_version = await self._load_manifest(artifact_id, version)
        version = resolved_version
        entry_id = manifest["entry"]
        self.logger.info(
            f"Resolved application '{application_id}' artifact '{artifact_id}' "
            f"to version '{version}', entry '{entry_id}'."
        )

        # Default per-deployment dicts to empty so downstream stays consistent.
        application_kwargs = dict(application_kwargs or {})
        application_env_vars = dict(application_env_vars or {})

        # 1. Mint a read-only token for the introspect task AND every replica's
        # per-file Hypha source sync.
        download_token = await self.make_download_token(artifact_id)

        # 2. Compose env_vars + the introspect-task runtime_env.
        flat_env_vars: Dict[str, str] = {}
        for env_dict in application_env_vars.values():
            for k, v in env_dict.items():
                flat_env_vars[k] = v
        secret_env_vars = {
            k[1:]: v for k, v in flat_env_vars.items() if k.startswith("_")
        }
        non_secret_env_vars = {
            k: v for k, v in flat_env_vars.items() if not k.startswith("_")
        }
        env_vars = self._build_env_vars(
            application_id,
            artifact_id,
            version,
            non_secret_env_vars,
            secret_env_vars,
            hypha_token,
            download_token,
        )
        runtime_env = self._build_submit_runtime_env(env_vars)

        # 3. Introspect the user package via a Ray task — the task syncs the
        # source from Hypha and walks the @bioengine.app composition. Returns
        # the spec plus a content hash of the synced source; replicas sync their
        # own source per file from Hypha.
        if source_digest:
            env_vars["BIOENGINE_SOURCE_DIGEST"] = source_digest
        introspect_result = await self._introspect_via_ray_task(
            entry_id, env_vars, runtime_env
        )
        spec = introspect_result["spec"]
        source_signature = introspect_result.get("source_signature")
        env_vars["BIOENGINE_SOURCE_DIGEST"] = introspect_result["source_digest"]
        self.logger.info(f"Introspect task returned for '{application_id}'")

        # Sanity check: format_version round-trip.
        if spec.get("format_version") != SPEC_FORMAT_VERSION:
            raise RuntimeError(
                f"AppSpec format_version mismatch: bootstrap produced "
                f"{spec.get('format_version')!r}, worker expects "
                f"{SPEC_FORMAT_VERSION!r}."
            )

        # 4. Translate user-friendly kwargs keys and validate against spec.
        translated_kwargs = self._translate_kwargs_keys(spec, application_kwargs)
        validate_kwargs_against_spec(spec, translated_kwargs)

        # 5. Derive GPU reservations from each class's gpu_memory_mb (honouring
        # disable_gpu), then sum resource totals.
        gpu_sizing = await self._get_cluster_gpu_sizing()
        self._apply_gpu_memory(spec, disable_gpu, gpu_sizing, self.logger)
        proxy_placement = self._keep_small_replicas_on_head(spec)
        required_resources = self._sum_resources(spec, proxy_memory_in_gb)

        # 6. Generate the proxy service token.
        proxy_service_token_ttl_seconds = RENEWED_TOKEN_LIFE_S
        proxy_service_token_issued_at = time.time()
        proxy_service_token = await self.server.generate_token(
            {
                "workspace": self.server.config.workspace,
                "permission": "read_write",
                "expires_in": proxy_service_token_ttl_seconds,
            }
        )

        # 7. Authorisation resolution.
        effective_authorized_users = self._resolve_authorized_users(
            manifest, authorized_users, deploying_user, admin_users
        )

        # 8. Build the proxy_args; submit happens later in AppBuilder.submit().
        recovery_env_vars, redacted_env_var_keys = self._sanitize_recovery_env_vars(
            application_env_vars
        )

        method_schemas = spec["classes"][spec["entry_id"]]["method_schemas"]
        available_methods = [m["name"] for m in method_schemas]
        spec_hash = hashlib.sha256(
            json.dumps(spec, sort_keys=True, default=str).encode()
        ).hexdigest()

        # What the next worker compares, see ``unchanged.py``. Not under the name of a
        # token, since only the dates are kept.
        bioengine_uri = self._bioengine_gcs_uri()
        framework = framework_id(bioengine_uri)
        fingerprint = settings_fingerprint(
            application_kwargs=application_kwargs,
            application_env_vars=application_env_vars,
            disable_gpu=disable_gpu,
            max_ongoing_requests=max_ongoing_requests,
            proxy_memory_in_gb=proxy_memory_in_gb,
            scaling=scaling or {},
            resources=required_resources,
            authorized_users={
                method: sorted(users)
                for method, users in effective_authorized_users.items()
            },
            auto_redeploy=auto_redeploy,
            ice_servers=ice_servers,
            debug=debug,
            hypha_server=self.server_url,
            data_server=self.data_server_url,
            runs_as=runs_as,
        )
        dates_of_tokens = token_dates(hypha_token)

        # worker_workspace stamps the app with the Hypha workspace of the
        # worker that deployed it. On recovery after a worker restart,
        # AppsManager.recover_deployed_applications skips apps whose
        # worker_workspace differs from this worker's — so multiple
        # workers from different workspaces sharing a Ray cluster don't
        # adopt each other's apps.
        app_data = {
            "format_version": SPEC_FORMAT_VERSION,
            "worker_workspace": self.server.config.workspace,
            "deployed_by_worker_client_id": self.server.config.client_id,
            # The actor an app's proxy fetches its token from is named with the
            # version that deployed it (ray_cluster.py). Carried in the blob so a
            # newer worker that ADOPTS the app refills that same actor, not its own
            # -- see AppsManager._proxy_actor_for.
            "proxy_actor_name": self.proxy_actor_name,
            "proxy_service_token_issued_at": proxy_service_token_issued_at,
            "proxy_service_token_ttl_seconds": proxy_service_token_ttl_seconds,
            "entry": entry_id,
            "spec_hash": spec_hash,
            "source_signature": source_signature,
            "source_digest": introspect_result["source_digest"],
            "framework_id": framework,
            "settings_fingerprint": fingerprint,
            "token_dates": dates_of_tokens,
            "display_name": manifest["name"],
            "description": manifest["description"],
            # Carried so a worker adopting this app can tell it has a frontend
            # and rebuild the static site URL; there is no manifest read on the
            # recovery path.
            "frontend_entry": manifest.get("frontend_entry"),
            "artifact_id": artifact_id,
            "version": version,
            "application_kwargs": application_kwargs,
            "application_env_vars": recovery_env_vars,
            "redacted_env_var_keys": redacted_env_var_keys,
            "disable_gpu": disable_gpu,
            "max_ongoing_requests": max_ongoing_requests,
            "proxy_memory_in_gb": proxy_memory_in_gb,
            "scaling": dict(scaling or {}),
            "application_resources": required_resources,
            "authorized_users": effective_authorized_users,
            "available_methods": available_methods,
            "started_at": started_at if started_at is not None else time.time(),
            "last_updated_at": (
                last_updated_at if last_updated_at is not None else time.time()
            ),
            "last_updated_by": (
                last_updated_by
                if last_updated_by is not None
                else self.server.config.user["id"]
            ),
            "auto_redeploy": auto_redeploy,
            "debug": debug,
        }

        proxy_args = {
            "application_id": application_id,
            "application_name": manifest["name"],
            "application_description": manifest["description"],
            "app_data": app_data,
            "max_ongoing_requests": max_ongoing_requests,
            "server_url": self.server_url,
            "workspace": self.server.config.workspace,
            "worker_client_id": self.server.config.client_id,
            # The proxy renews its own token before this TTL runs out. Without
            # these it has no way to know when that is: a deploy is the only
            # thing that mints one, so an adopted app would 401 at its end.
            "proxy_service_token_issued_at": proxy_service_token_issued_at,
            "proxy_service_token_ttl_seconds": proxy_service_token_ttl_seconds,
            "authorized_users": effective_authorized_users,
            "proxy_actor_name": self.proxy_actor_name,
            "debug": debug,
            "ice_servers": ice_servers,
        }

        metadata = {
            "framework_id": framework,
            "settings_fingerprint": fingerprint,
            "token_dates": dates_of_tokens,
            "artifact_id": artifact_id,
            "name": manifest["name"],
            "description": manifest["description"],
            "version": version,
            "source_signature": source_signature,
            "source_digest": introspect_result["source_digest"],
            "resources": required_resources,
            "authorized_users": effective_authorized_users,
            "available_methods": available_methods,
            "application_kwargs": application_kwargs,
            "application_env_vars": application_env_vars,
            "frontend_entry": manifest.get("frontend_entry"),
            "deployed_by_worker_client_id": self.server.config.client_id,
            # The actor an app's proxy fetches its token from is named with the
            # version that deployed it (ray_cluster.py). Carried here so a newer
            # worker that ADOPTS the app refills that same actor, not its own --
            # see AppsManager._proxy_actor_for.
            "proxy_actor_name": self.proxy_actor_name,
            "proxy_service_token_issued_at": proxy_service_token_issued_at,
            "proxy_service_token_ttl_seconds": proxy_service_token_ttl_seconds,
        }
        self.logger.info(
            f"Introspected '{application_id}' " f"(methods: {available_methods})"
        )
        # Compute the proxy + user-replica pip lists here on the worker.
        # ``get_pip_requirements`` uses ``importlib.metadata`` which only
        # finds bioengine on a host where it was pip-installed; on the
        # Ray actor bioengine arrives as raw source via ``py_modules``,
        # so ``importlib.metadata`` raises. The lists are passed through
        # ``BuiltApp`` to bootstrap, where they are applied at bind time.
        proxy_pip = get_pip_requirements(
            select=["aiortc", "httpx", "hypha-rpc", "pydantic"],
            extras=["worker"],
        )
        # User deployments' ``runtime_env.pip`` only contains what the
        # author declared via ``@bioengine.app(pip=…)``. But ``@bioengine
        # .method`` wraps each method with ``hypha_rpc.utils.schema
        # .schema_method``, and that wrapping creates a cloudpickle
        # reference into ``hypha_rpc``. When Ray Serve cold-starts a
        # replica it ``cloudpickle.loads`` the deployment definition,
        # which re-imports any module the references point at —
        # so without ``hypha-rpc`` on the replica's venv, the replica
        # crashes at ``__init__`` with ``ModuleNotFoundError: No module
        # named 'hypha_rpc'``. Same story as Fix #7, just one layer
        # deeper. Injected at bind time.
        #
        # See ``_USER_REPLICA_FRAMEWORK_PACKAGES`` for why ``httpx`` is in
        # this list and ``pydantic`` is not.
        user_replica_framework_pip = get_pip_requirements(
            select=_USER_REPLICA_FRAMEWORK_PACKAGES,
            extras=[],
        )
        # The env_vars dict the worker assembled above (HYPHA_SERVER_URL,
        # HYPHA_WORKSPACE, HYPHA_ARTIFACT_*, BIOENGINE_*) only made it
        # onto the introspect Ray task's ``runtime_env``. The per-replica
        # deployments don't carry it: the @bioengine.app decorator
        # preserves whatever static ``env_vars`` the author put in
        # ``ray_actor_options`` but cannot see anything computed at deploy
        # time. Pass the worker-side env_vars through so bootstrap merges
        # them into every deployment's runtime_env at bind time.
        #
        # The secrets deliberately do NOT travel this way — see
        # ``split_secret_env_vars``.
        replica_env_vars, replica_secret_env_vars = split_secret_env_vars(env_vars)
        replica_secret_env_vars[PROXY_TOKEN_KEY] = proxy_service_token

        return BuiltApp(
            metadata=metadata,
            spec=spec,
            translated_kwargs=translated_kwargs,
            proxy_args=proxy_args,
            runtime_env=runtime_env,
            bioengine_uri=bioengine_uri,
            proxy_pip=proxy_pip,
            user_replica_framework_pip=user_replica_framework_pip,
            replica_env_vars=replica_env_vars,
            replica_secret_env_vars=replica_secret_env_vars,
            proxy_memory_in_gb=proxy_memory_in_gb,
            scaling=dict(scaling or {}),
            proxy_placement=proxy_placement,
        )

    async def submit(self, built_app: "BuiltApp", application_id: str) -> None:
        """Fire the ``build_and_run_application`` Ray task.

        ``build()`` returns metadata only (after the introspect Ray task);
        the manager runs ``_check_resources`` against that metadata and
        then calls this to actually claim the cluster resources. Splitting
        the steps means the resource check happens *before* ``serve.run``,
        not after — and preserves the SLURM-scaling fallback.

        No worker-side cleanup needed: the worker never wrote anything to
        its own filesystem. Replicas sync source per file from Hypha.
        """
        # Before serve.run, because that is what starts the replicas that
        # fetch them.
        await self._store_replica_secrets(
            application_id, built_app.replica_secret_env_vars
        )
        # The Ray Client server unpickles ``.remote(...)`` args in a
        # per-client runtime_env that ships bioengine via ``py_modules``
        # but no ``pip`` — so any class ref in the pickle stream whose
        # module top-level imports ``hypha_rpc`` crashes the unpickle.
        # Sanitising dict args to primitives here keeps the
        # worker↔cluster RPC contract pure-data and cluster-env-agnostic.
        # The ObjectRef is held in a NAME rather than inlined into ``ray.get``,
        # because cancelling the caller has to be able to reach the Ray task.
        # ``.remote(...)`` submits it immediately and ``asyncio.to_thread`` only
        # WAITS for it, so cancelling this coroutine stops the wait and leaves
        # the task running on the cluster — where it finishes by calling
        # ``serve.run`` and re-creating the application.
        #
        # That is not hypothetical. Measured on a Kubernetes site: an operator
        # undeployed an app whose build was in flight, the worker logged
        # "Deployment task ... was cancelled", deleted the Serve application
        # ("Deleted Ray Serve application ... in 0.03 seconds") and cleared its
        # own tracking — and four seconds later this task reconnected and
        # registered its replicas. Ray Serve then held an application the
        # worker did not list, pinning 2 GPUs that nothing could attribute or
        # free, because every tool that could have freed it works from the
        # worker's list.
        ref = ray.remote(
            # max_calls=1: same reason as the introspect task — a fresh
            # process guarantees the deployment class is imported from the
            # refreshed source, not a stale sys.modules entry cached on a
            # reused worker (the class is cloudpickled by value to the
            # replicas, so the build worker's import is what they run).
            num_cpus=0,
            max_calls=1,
            runtime_env=built_app.runtime_env,
        )(build_and_run_application).remote(
            _ensure_jsonable(built_app.spec),
            _ensure_jsonable(built_app.translated_kwargs),
            _ensure_jsonable(built_app.proxy_args),
            application_id,
            f"/{application_id}",
            built_app.bioengine_uri,
            built_app.proxy_pip,
            built_app.user_replica_framework_pip,
            _ensure_jsonable(built_app.replica_env_vars),
            built_app.proxy_memory_in_gb,
            _ensure_jsonable(built_app.scaling),
            _ensure_jsonable(built_app.proxy_placement),
            self.setup_timeout_seconds,
        )
        try:
            await asyncio.to_thread(ray.get, ref)
        except asyncio.CancelledError:
            # force=True kills the worker process running the task. A plain
            # cancel only interrupts between lines of Python, and this task
            # spends its time inside ``serve.run``, so the gentler form can
            # return while the application is already being created.
            self.logger.info(
                f"Deployment of '{application_id}' was cancelled; cancelling the "
                "in-flight build task so it cannot re-create the application."
            )
            cancelled_cleanly = False
            # RECORD FIRST, clear only on a CONFIRMED end. The record is the undeploy's only
            # way to learn this outcome — it cannot read a log line — so it is written in the
            # fail-safe direction: "not confirmed" until something proves otherwise.
            #
            # Writing it after the wait lost it entirely whenever the wait did not return
            # normally, and there is a reachable way for that to happen now: since the
            # tracking entry stays listed for the whole teardown, `stop_app` on an id that is
            # already stopping is ACCEPTED where it used to raise "not currently deployed". A
            # second undeploy then calls `deployment_task.cancel()` again while this coroutine
            # is parked on the wait below, and `asyncio.CancelledError` derives from
            # BaseException, so neither the `except Exception` nor anything after it runs. The
            # record and the ERROR were both skipped and the app was untracked with its build
            # task still alive.
            self._unconfirmed_build_cancellations.add(application_id)
            try:
                ray.cancel(ref, force=True)
                # ``ray.cancel`` RETURNING is not the task ENDING. Wait for the ref to
                # become ready — the task is then genuinely finished (it raises
                # TaskCancelledError on the cancelled path, which ``ray.get`` would
                # surface and which is exactly the outcome wanted here).
                #
                # Bounded, because a task wedged inside a runtime_env install must not
                # hold the undeploy open. If the wait times out the task is still alive
                # and may yet call serve.run, so that is reported as NOT cancelled
                # rather than assumed away: a fixed post-delete poll window cannot cover
                # a multi-minute pip install, which is how the orphan is created.
                done, _pending = await asyncio.to_thread(
                    ray.wait, [ref], timeout=_BUILD_CANCEL_WAIT_SECONDS
                )
                cancelled_cleanly = bool(done)
                if cancelled_cleanly:
                    # The ONLY thing that clears the record: positive proof the task ended.
                    self._unconfirmed_build_cancellations.discard(application_id)
            except Exception as cancel_error:
                self.logger.warning(
                    f"Could not cancel the build task for '{application_id}': "
                    f"{cancel_error}."
                )
            finally:
                # In a `finally`, so an aborted wait still SAYS so. A second cancellation
                # delivered while the wait is parked unwinds this frame with a BaseException,
                # and a plain `if` after the try would never run — leaving the quietest
                # possible version of the loudest thing here.
                if not cancelled_cleanly:
                    self._report_unconfirmed_build_cancellation(application_id)
            raise
        except ray.exceptions.RayTaskError as exc:
            cause = exc.cause if isinstance(exc.cause, Exception) else exc
            raise BioEngineUserError(str(cause)) from exc
        self.logger.info(f"Submitted '{application_id}' to Ray Serve")

    def _report_unconfirmed_build_cancellation(self, application_id: str) -> None:
        """Say LOUDLY that a cancelled build task was never confirmed finished.

        Reported LOUDLY and attributed, never swallowed: this is the state in which an
        application can still appear in Ray Serve after the worker has deleted it and stopped
        tracking it.

        A method rather than an inline block only so the caller can reach it from a
        ``finally`` without repeating it on two paths.
        """
        self.logger.error(
            f"The build task for '{application_id}' was NOT confirmed finished "
            f"within {_BUILD_CANCEL_WAIT_SECONDS}s of cancelling it. It may still "
            "call serve.run and re-create the application after the undeploy has "
            "deleted it, which would leave an application Ray Serve holds and "
            "this worker does not list."
        )


class BuiltApp:
    """Carries the introspected spec + metadata until the manager submits.

    ``AppBuilder.build()`` previously returned a ``serve.Application`` that
    the manager passed to ``serve.run``. In v0.11, ``serve.run`` is invoked
    inside a Ray task (see :func:`bioengine._app.bootstrap.
    build_and_run_application`) because Ray Serve's
    ``Deployment.__getattr__`` falls into unbounded recursion when an
    unpickled deployment is re-accessed; the graph can't ride back to the
    worker. The Built object stashes everything the submit task needs so
    the manager can do ``build → check_resources → submit`` and keep the
    resource check on the right side of the actual claim.

    ``bioengine_uri`` is the content-hashed ``gcs://_ray_pkg_<hash>.zip`` URI
    for the framework package (re-derived from the worker's ``ray.init``
    upload). The user app source is NOT carried here — replicas sync it per
    file from Hypha via the coords in ``replica_env_vars``.
    """

    __slots__ = (
        "metadata",
        "spec",
        "translated_kwargs",
        "proxy_args",
        "runtime_env",
        "bioengine_uri",
        "proxy_pip",
        "user_replica_framework_pip",
        "replica_env_vars",
        "replica_secret_env_vars",
        "proxy_memory_in_gb",
        "scaling",
        "proxy_placement",
    )

    def __init__(
        self,
        metadata: Dict[str, Any],
        spec: Dict[str, Any],
        translated_kwargs: Dict[str, Dict[str, Any]],
        proxy_args: Dict[str, Any],
        runtime_env: Dict[str, Any],
        bioengine_uri: str,
        proxy_pip: List[str],
        user_replica_framework_pip: List[str],
        replica_env_vars: Dict[str, str],
        replica_secret_env_vars: Dict[str, str],
        proxy_memory_in_gb: float,
        scaling: Optional[Dict[str, Dict[str, Any]]] = None,
        proxy_placement: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.metadata = metadata
        self.spec = spec
        self.translated_kwargs = translated_kwargs
        self.proxy_args = proxy_args
        self.runtime_env = runtime_env
        self.bioengine_uri = bioengine_uri
        self.proxy_pip = proxy_pip
        self.user_replica_framework_pip = user_replica_framework_pip
        self.replica_env_vars = replica_env_vars
        # Never merged into a runtime_env. ``AppBuilder.submit`` hands these to
        # the proxy actor, which is where replicas fetch them.
        self.replica_secret_env_vars = replica_secret_env_vars
        self.proxy_memory_in_gb = proxy_memory_in_gb
        # Map of {user_deployment_class_name: {num_replicas, autoscaling_config}}.
        # An absent class gets no override, so it keeps what its own
        # @bioengine.app decorator declared — an empty map is NOT "one replica
        # with no autoscaling" for a class that declares autoscaling_config.
        self.scaling = dict(scaling or {})
        self.proxy_placement = dict(proxy_placement or {})
