"""Replica-side wiring installed by ``@bioengine.app``.

Replaces the worker-side ``_update_init`` / ``_update_async_init`` /
``_update_test_deployment`` / ``_update_health_check`` monkey-patching that
used to live in ``bioengine/apps/builder.py``. Everything in this module
runs *inside* a Ray Serve replica process — the worker never imports it.

The decorator (``bioengine/app/decorators.py``) calls ``_setup_replica`` from
inside the wrapped ``__init__``, then installs ``_make_check_health(...)`` as
the class's ``check_health`` method that Ray Serve polls.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import inspect
import logging
import os
import secrets
import tempfile
import time
from functools import wraps
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple


def _setup_replica(instance: Any) -> None:
    """Configure the replica process before the user's ``__init__`` runs.

    Reads its configuration from environment variables set by the BioEngine
    worker in the replica's ``runtime_env``:

    * ``BIOENGINE_APPLICATION_ID`` — the deploy-time application id
    * ``BIOENGINE_PROXY_ACTOR_NAME`` — Ray named-actor for replica tracking
    * ``BIOENGINE_DATA_SERVER_URL`` — for ``bioengine.datasets``
    * ``HOME`` — the application's isolated working directory
    * ``BIOENGINE_SECRET_KEYS`` — names of the secrets to fetch from the
      proxy actor; the values never ride in the runtime_env

    All state added to ``instance`` is namespaced under ``_bioengine_*`` so
    user code can use the rest of the attribute namespace freely.
    """
    os.environ["BIOENGINE_REPLICA"] = "1"

    from bioengine._app import replica_init

    if replica_init.REFUSED:
        raise replica_init.SourceChangedError(str(replica_init.REFUSED))

    logger = logging.getLogger("ray.serve")
    if os.environ.get("BIOENGINE_DEBUG") == "1":
        logger.setLevel(logging.DEBUG)

    instance._bioengine_replica_initialized = False
    instance._bioengine_replica_test_failed = False
    instance._bioengine_test_task: Optional[asyncio.Task] = None
    instance._bioengine_health_check_lock = asyncio.Lock()

    instance._bioengine_has_gpu = False
    instance._bioengine_node_id = None
    instance._bioengine_proxy_handle = None
    instance._bioengine_gpu_sampler = None
    instance._bioengine_gpu_init_failed = False

    _register_with_proxy_actor(instance, logger)
    _ensure_working_directory(logger)
    _purge_stale_app_modules(logger)
    # Must stay after _register_with_proxy_actor: the handle it stores is how
    # the secrets are fetched.
    _install_secret_env_vars(instance, logger)
    _note_environment()


def _baked_identity(cls: type) -> Dict[str, Optional[str]]:
    """Artifact identity baked into the class at build time.

    The baked value travels *with the code* (captured by pickle-by-value), so a
    reused replica running stale in-memory code reports the stale identity even
    though its runtime_env env var was refreshed — the signal the worker uses to
    detect and force a real restart. Falls back to the env var only if the build
    didn't bake the identity.
    """
    from bioengine._app import replica_init

    return {
        "artifact_id": getattr(cls, "_bioengine_baked_artifact_id", None)
        or os.environ.get("BIOENGINE_ARTIFACT_ID"),
        "version": getattr(cls, "_bioengine_baked_version", None)
        or os.environ.get("BIOENGINE_ARTIFACT_VERSION"),
        "code_hash": getattr(cls, "_bioengine_baked_code_hash", None),
        "published_files_changed": replica_init.RUNS_FROM_ITS_COPY,
    }


def _register_with_proxy_actor(instance: Any, logger: logging.Logger) -> None:
    """Register this replica with the worker's ``BioEngineProxyActor``.

    Pushes the replica's baked artifact identity alongside its actor tracking
    so the worker's status poll reads identity out-of-band instead of issuing an
    in-band ``bioengine_runtime_version`` request per app.

    A best-effort call: if the actor isn't reachable (e.g. local unit test
    without a Ray cluster) we log and move on.
    """
    proxy_actor_name = os.environ.get("BIOENGINE_PROXY_ACTOR_NAME")
    application_id = os.environ.get("BIOENGINE_APPLICATION_ID")
    if not proxy_actor_name or not application_id:
        return

    try:
        import ray
        from ray import serve
    except ImportError:
        return

    try:
        proxy_actor_handle = ray.get_actor(name=proxy_actor_name, namespace="bioengine")
    except ValueError as e:
        logger.error(f"❌ BioEngineProxyActor '{proxy_actor_name}' not found: {e}")
        return
    except Exception as e:
        logger.error(
            f"❌ Unexpected error getting BioEngineProxyActor '{proxy_actor_name}': {e}",
            exc_info=True,
        )
        return

    instance._bioengine_has_gpu = len(ray.get_gpu_ids()) > 0
    instance._bioengine_node_id = ray.get_runtime_context().get_node_id()
    instance._bioengine_proxy_handle = proxy_actor_handle

    try:
        replica_context = serve.get_replica_context()
        proxy_actor_handle.register_serve_replica.remote(
            application_id=application_id,
            deployment_name=replica_context.deployment,
            replica_id=replica_context.replica_tag,
            timezone=time.strftime("%Z"),
            identity=_baked_identity(type(instance)),
        )
        logger.info(
            f"✅ Registered replica '{replica_context.replica_tag}' "
            f"with BioEngineProxyActor."
        )
    except Exception as e:
        logger.error(
            f"❌ Unable to register replica with BioEngineProxyActor: {e}",
            exc_info=True,
        )


def _purge_stale_app_modules(logger: logging.Logger) -> None:
    """Drop cached app-source modules from ``sys.modules`` so a redeploy that
    reuses this Ray worker process re-imports the freshly-synced source.

    A redeploy can land a fresh replica on a *reused* worker process — forced
    when the deployment holds a single-slot resource (``num_gpus=1`` on a
    one-GPU node), or when the runtime_env is unchanged. The per-file Hypha
    sync already refreshed ``<app_dir>/source`` on disk, but the reused
    interpreter still has the *previous* deploy's app modules in
    ``sys.modules``, so a lazy ``import entry`` returns stale code. Purging the
    app's modules (framework and site-packages untouched) forces a fresh
    import. Runs per replica instance via :func:`_setup_replica`, before user
    ``__init__``.

    Purge by module *name* — the top-level names the app defines at its source
    root — not just by ``__file__`` under the current source: a stale module
    may have been imported earlier under a different path (a 0.11.29-era Ray
    ``py_modules`` ``_ray_pkg`` dir, or a prior ``app_dir``), so a path-only
    match misses it and Python keeps serving the cached copy.
    """
    import sys

    app_dir = os.environ.get("BIOENGINE_APP_DIR")
    if not app_dir:
        return
    source_root = str(Path(app_dir).resolve() / "source")
    prefix = source_root + os.sep
    app_names = set()
    try:
        for item in os.listdir(source_root):
            item_path = os.path.join(source_root, item)
            if item.endswith(".py") and item != "__init__.py":
                app_names.add(item[:-3])
            elif os.path.isdir(item_path) and os.path.exists(
                os.path.join(item_path, "__init__.py")
            ):
                app_names.add(item)
    except OSError:
        pass
    purged = []
    for name, module in list(sys.modules.items()):
        path = getattr(module, "__file__", None)
        if name.split(".", 1)[0] in app_names or (path and path.startswith(prefix)):
            del sys.modules[name]
            purged.append(name)
    if source_root not in sys.path:
        sys.path.insert(0, source_root)
    if purged:
        import importlib

        importlib.invalidate_caches()
        logger.info(
            f"BioEngine: purged {len(purged)} stale app module(s) from "
            f"sys.modules for a fresh import: {sorted(purged)}"
        )


def _ensure_working_directory(logger: logging.Logger) -> None:
    """Anchor the replica process at the per-app directory.

    Reads ``BIOENGINE_APP_DIR`` populated by the worker — the replica setup
    hook (:mod:`bioengine._app.replica_init`) created the directory tree
    (``source/``, ``home/``, ``tmp/``) before this runs and pointed ``HOME``
    + ``TMPDIR`` at the right subdirs.

    Falls back to ``$HOME`` only on legacy single-machine deployments where
    no app dir was passed (the worker still injects ``HOME`` in that case,
    pointing at the v0.10-style ``apps_workdir/<app_id>`` layout).
    """
    app_dir_env = os.environ.get("BIOENGINE_APP_DIR")
    if app_dir_env:
        workdir = Path(app_dir_env).resolve()
    else:
        workdir = Path.home().resolve()
        os.environ["HOME"] = str(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    try:
        os.chdir(workdir)
    except OSError:
        pass
    logger.info(f"📁 Working directory: {workdir}/")
    if app_dir_env:
        _ensure_home_under_app_dir(workdir, logger)


def _effective_value(var: str, *, refresh: bool = False) -> Path:
    """What this process will ACTUALLY use for ``var``, not what was just written to it.

    The difference is the whole point of the verify step, and it is real for one of the two
    variables:

    * ``TMPDIR`` — ``tempfile`` resolves its directory ONCE, on first use, and caches it in
      ``tempfile.tempdir``. Every ``mkstemp``/``mkdtemp``/``NamedTemporaryFile`` in the process
      then goes there, whatever the environment says afterwards; and any library that touched a
      temporary file at import time has already triggered that resolution. So the cache is
      CLEARED here before asking — which both makes the repair take effect and makes the answer
      describe the process rather than the variable. Re-reading ``os.environ`` instead reads
      back the value written one line earlier and therefore always agrees: measured by review,
      the function logged "TMPDIR repaired to <app>/tmp" while ``tempfile.gettempdir()`` stayed
      ``/tmp`` and ``mkdtemp()`` kept returning ``/tmp/tmp…``. A reported repair that did not
      happen is exactly what this step exists to prevent.

    * ``HOME`` — ``Path.home()`` reads ``os.environ["HOME"]`` and only consults the password
      database when it is UNSET, which it cannot be one line after the assignment. So for HOME
      this cannot fail in production, and the check is a REGRESSION GUARD rather than a runtime
      check: it holds the contract "a repair is verified, never assumed" in place for whoever
      edits this next, and its arm has to monkeypatch ``Path.home`` to fire it. Labelled as
      such rather than justified by a fallback that does not apply.

    ``refresh`` says whether to CLEAR the cache before asking:

    * ``False`` — the DETECTION read. It answers "what would this process use right now", which
      is the question the early-return needs: a variable that is already correct while the cache
      is stale is still a replica that writes to the wrong place, and comparing ``os.environ``
      there reported nothing at all. Measured by review on the hook-only path, where
      ``replica_init`` assigns ``TMPDIR`` in-process after something has already warmed
      ``tempfile``: zero ERROR lines, ``TMPDIR`` correct in the environment, and
      ``gettempdir()`` still ``/tmp``.
    * ``True`` — the read after a repair, which must also MAKE the repair take.

    Not clearing on the detection read is deliberate. ``tempfile.tempdir`` holding a value is
    indistinguishable through the public API from an app having set it on purpose, so clearing
    it on every replica start would overwrite that choice even when nothing is wrong. On the
    REPAIR path it is still overwritten — an app that points ``tempfile`` outside the per-app
    directory loses that, exactly as it loses a ``TMPDIR`` pointing elsewhere, because forcing
    the per-app directory is this function's job.
    """
    if var == "HOME":
        return Path.home()
    if refresh:
        tempfile.tempdir = None
    return Path(tempfile.gettempdir())


def _ensure_home_under_app_dir(app_dir: Path, logger: logging.Logger) -> None:
    """Check, IN THE SERVING PROCESS, that ``HOME`` and ``TMPDIR`` point under the per-app
    directory — and say so loudly and repair them if not.

    WHAT WAS MEASURED, and only that — stated so neither instrument is read past what it answers.
    On a live external-cluster site, a scan of ``/proc/<pid>/environ`` found eight of eight
    ``ray::ServeReplica:*`` processes for a freshly deployed app had been **started** with
    ``HOME=/home/ray``, the read-only image default. That is all ``/proc`` can say: it reports the
    environment a process was started with, and an in-process ``os.environ["HOME"] = ...`` never
    appears there (measured, with a control: after the assignment the string is absent from
    ``/proc/self/environ`` while ``PATH=`` is present).

    What establishes the EFFECTIVE value is the app's own refusal:
    ``[Errno 30] Read-only file system: '/home/ray/.bioengine'``. An in-process assignment *does*
    steer ``Path.home()``, so a process with it in effect would have resolved the per-app home; the
    one that produced that error had not. The symptom is two steps from the cause.

    The identical scan on another site showed six of six serving replicas under the per-app home,
    and there ``/proc`` is the right instrument: a value visible in it can only have arrived WITH
    the process — through the runtime_env — which is exactly the leg that version adds.

    WHY THE TWO SITES DIFFERED — the cause, read out of the versions they actually run rather than
    out of ``main``. The broken site ran worker 0.16.130, the healthy one 0.16.131:

    * at 0.16.130 ``bioengine/apps/builder.py`` composes **no** ``env_vars["HOME"]`` at all, so the
      per-actor leg does not exist there; and
    * at 0.16.130 ``replica_init`` assigns ``HOME`` *after* ``_ensure_source``, so a sync that
      raises leaves ``HOME`` at the image default — the ordering hazard that version's own
      docstring warns about.

    So on that site there was exactly ONE leg and it was order-dependent. Rolling the worker to
    0.16.131 or later is the remedy for the cause; this function is defence in depth, not that
    remedy. It is useful because it runs in the process that will do the writing, so it also covers
    a future delivery path failing silently — but it does not pretend to explain anything beyond
    what is written above.

    CHECK AND REPAIR, not refuse: an app that can be made to work should work, and raising here
    would turn a recoverable environment into a dead deployment. ERROR-level because a silent
    repair would hide a real bootstrap defect; the repair keeps the site serving, the log is what
    gets the delivery fixed.

    ORDER MATTERS INSIDE HERE TOO. Each directory is created *before* its variable is assigned, and
    each is reported separately. An earlier version assigned ``HOME`` first and then created
    ``tmp``; when the ``tmp`` creation failed it logged "could NOT repair HOME" — while ``HOME`` had
    in fact already been repaired, and ``TMPDIR`` had been pointed at a directory that did not
    exist. The message contradicted the state.

    AND THE FAILURE MESSAGE CARRIES THE STATE, for the same reason. The two ways this can fail
    leave different state behind — a directory that could not be created leaves the variable
    untouched, a re-read that disagrees means the variable was written and something else did not
    follow — so a single "<var> is unchanged" sentence was false in the second case. See
    :func:`_effective_value` for what "re-read" asks, and why it is a real runtime check for
    ``TMPDIR`` and only a regression guard for ``HOME``.
    """
    repaired, failed = [], []

    for var, target in (("HOME", app_dir / "home"), ("TMPDIR", app_dir / "tmp")):
        current = os.environ.get(var)
        effective = None
        try:
            # DETECTED through what the process will USE, not through the variable. Comparing
            # os.environ here meant a replica whose TMPDIR was right but whose `tempfile`
            # cache was stale matched, returned early, and was never told — while every
            # temporary file it created still went to the old directory.
            # BOTH must be right, and neither check subsumes the other. Enumerating the
            # (variable, cache) states showed each single check has its own blind spot:
            #
            #  * the VARIABLE alone misses a correct variable with a stale `tempfile` cache —
            #    the hook-only path, where every temporary file still goes to the old
            #    directory while nothing is logged (review's R4-2);
            #  * the EFFECTIVE value alone misses a WRONG variable that the cache happens to
            #    mask. That one is not harmless: `os.environ["TMPDIR"]` is what every child
            #    process and every library reading the environment inherits, so it stays
            #    wrong for them while this process looks fine.
            effective = _effective_value(var)
            ok = (
                current is not None
                and Path(current).resolve() == target.resolve()
                and effective.resolve() == target.resolve()
            )
        except OSError:
            ok = False
        if ok:
            continue

        # Name BOTH values when they disagree. The decision above is made on the EFFECTIVE
        # value, so a message that printed only the variable could read "TMPDIR was <target>,
        # not <target>" — true about nothing and pointing the reader at the wrong thing. That
        # is the same class of defect as the repair message review rejected earlier on this
        # branch, and it appeared the moment detection stopped reading the variable.
        was = current if current else "<unset>"
        if (
            current is not None
            and effective is not None
            and str(effective) != str(Path(current))
        ):
            was = f"{current}, which this process would resolve to {effective},"
        # `setdefault` is deliberately NOT used: a TMPDIR that is present but points somewhere
        # unwritable is exactly the case worth repairing, and setdefault would leave it alone.
        logger.error(
            "BioEngine: %s was %s not %s, in the process that serves this replica. Repairing it "
            "now; a write under it would otherwise have failed against a path this process cannot "
            "write, and the cause would have looked like an application bug.",
            var,
            was,
            target,
        )
        # Create first, assign second. Assigning a variable to a directory that does not exist
        # replaces one failure with a less obvious one.
        try:
            target.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            # The assignment below never ran, so the variable really IS unchanged here. This is
            # the only one of the two failure modes where that wording is true.
            failed.append(
                (
                    var,
                    f"the directory {target} could not be created ({exc}), so {var} is "
                    f"unchanged and this replica will fail on its first write under it",
                )
            )
            continue

        try:
            os.environ[var] = str(target)
            observed = _effective_value(var, refresh=True)
            match = observed.resolve() == target.resolve()
        except OSError as exc:
            failed.append(
                (
                    var,
                    f"{var} was set to {target}, but reading back what this process will "
                    f"actually use raised {exc}",
                )
            )
            continue

        if match:
            repaired.append(var)
        else:
            # Truthful about what did and did not change. The variable WAS written; what reads
            # it did not follow. Saying "<var> is unchanged" here was false — measured by
            # review, with Path.home pinned: the log said HOME was unchanged while
            # os.environ["HOME"] held the new value.
            failed.append(
                (
                    var,
                    f"{var} was set to {target}, but the value this process will actually use "
                    f"is {observed}. The variable changed; what reads it did not, so a "
                    "write under it still lands in the wrong place",
                )
            )

    for var in repaired:
        logger.error("BioEngine: %s repaired to %s", var, os.environ[var])
    for var, detail in failed:
        # The detail carries the state, because the two failure modes leave DIFFERENT state: a
        # directory that could not be created leaves the variable untouched, while a re-read
        # that disagrees means the variable was written and something else did not follow. One
        # fixed sentence for both was false in the second case.
        logger.error("BioEngine: could NOT repair %s. %s.", var, detail)


#: The token with which the proxy of an app connects to Hypha.
PROXY_TOKEN_KEY = "BIOENGINE_PROXY_SERVICE_TOKEN"

#: The proxy actor of each version of the worker is named with this and the version.
PROXY_ACTOR_NAME_PREFIX = "BIOENGINE_PROXY_ACTOR_"

#: Renewed by the worker, and not for the environment of an app. The first one is fetched
#: by ``replica_init``, the second one by ``ProxyDeployment``.
OF_THE_FRAMEWORK = ("BIOENGINE_ARTIFACT_DOWNLOAD_TOKEN", PROXY_TOKEN_KEY)


#: The environment that this replica started with: of each variable a random number and
#: the HMAC of it with the value as key, so not the value. Empty where no app runs.
ENVIRONMENT_AT_START: Dict[str, Tuple[bytes, str]] = {}


def _note_environment() -> None:
    """Note what this replica starts with, before any method of the app runs.

    A worker that starts asks for it, to see whether the app runs with the values of
    today. An app may change or remove a variable afterwards.
    """
    for name, value in os.environ.items():
        number = secrets.token_bytes(16)
        mac = hmac.new(os.fsencode(value), number, hashlib.sha256).hexdigest()
        ENVIRONMENT_AT_START[name] = (number, mac)


def _install_secret_env_vars(instance: Any, logger: logging.Logger) -> None:
    """Put the app's deploy-time secrets into this replica's environment.

    Fetched from the ``BioEngineProxyActor`` rather than read out of
    ``runtime_env.env_vars``: Ray's runtime_env_agent writes every runtime_env
    it materialises into a plaintext per-node log, so a credential delivered
    that way is readable by anything that can read the log and outlives the
    replica that used it. Masking in the actor-config UI never covered that.

    The worker names what it sent in ``BIOENGINE_SECRET_KEYS``, so a failed
    fetch raises here instead of letting the user's ``__init__`` run without
    the credential it asked for — or, worse, run as whatever stale identity a
    reused Ray worker process left in ``os.environ``.

    The ``_BIOENGINE_SECRET_`` loop stays for a replica still being handed
    env vars by a pre-0.16.113 worker; such a worker sets no
    ``BIOENGINE_SECRET_KEYS``, so nothing is fetched and the old path is the
    only one that runs.
    """
    prefix = "_BIOENGINE_SECRET_"
    for key, value in list(os.environ.items()):
        if key.startswith(prefix):
            os.environ[key[len(prefix) :]] = value

    expected = [
        key for key in os.environ.get("BIOENGINE_SECRET_KEYS", "").split(",") if key
    ]
    if not expected:
        return

    application_id = os.environ.get("BIOENGINE_APPLICATION_ID")
    proxy_handle = getattr(instance, "_bioengine_proxy_handle", None)
    if proxy_handle is None or not application_id:
        raise RuntimeError(
            f"This replica was told to expect {len(expected)} secret env var(s) "
            f"({', '.join(expected)}) but the BioEngineProxyActor that holds "
            "them is unreachable, so they cannot be delivered."
        )

    import ray

    secret_env_vars = ray.get(
        proxy_handle.get_app_secret_env_vars.remote(application_id=application_id)
    )
    missing = [key for key in expected if key not in secret_env_vars]
    if missing:
        raise RuntimeError(
            f"The BioEngineProxyActor holds no value for {', '.join(missing)}, "
            f"which this replica was told to expect. The actor was restarted or "
            f"evicted between the deploy and this replica's start; redeploy "
            f"'{application_id}' to store them again."
        )

    for name in OF_THE_FRAMEWORK:
        secret_env_vars.pop(name, None)
    os.environ.update(secret_env_vars)
    # Names only, never values: replica logs are readable through
    # get_app_status.
    logger.info(
        f"🔑 Installed {len(secret_env_vars)} secret env var(s) from the "
        f"BioEngineProxyActor: {sorted(secret_env_vars)}"
    )


def _wrap_runtime_handles(user_cls: type, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Replace incoming ``DeploymentHandle`` kwargs with ``BioEngineRuntimeHandle``.

    The decorator scans ``user_cls.__init__``'s type hints once at decoration
    time and records which parameter names are composition handles. At
    construction time we look them up and wrap the handles so user code never
    sees ``.remote()``.
    """
    from ray.serve.handle import DeploymentHandle

    from bioengine._app.runtime_handle import BioEngineRuntimeHandle

    composition_params: Dict[str, str] = getattr(
        user_cls, "_bioengine_composition_params", {}
    )
    if not composition_params:
        return kwargs

    wrapped = dict(kwargs)
    for param_name, target_cls_id in composition_params.items():
        if param_name not in wrapped:
            continue
        value = wrapped[param_name]
        if isinstance(value, DeploymentHandle):
            wrapped[param_name] = BioEngineRuntimeHandle(value, target_cls_id)
    return wrapped


def _make_check_health(user_cls: type, lifecycle: Dict[str, Any]) -> Callable[..., Any]:
    """Build the orchestrating ``check_health`` method installed on the class.

    Ray Serve calls ``check_health`` repeatedly; on the first call we run
    one-shot ``async_init`` + ``smoke_test`` hooks, then on every call we
    run the user's ``health_check`` (if any). Concurrency-safe via an
    asyncio lock pre-installed by ``_setup_replica``.
    """
    async_init_name: Optional[str] = lifecycle.get("async_init")
    smoke_test_name: Optional[str] = lifecycle.get("smoke_test")
    health_check_name: Optional[str] = lifecycle.get("health_check")

    async def check_health(self: Any) -> None:
        logger = logging.getLogger("ray.serve")
        async with self._bioengine_health_check_lock:
            if not self._bioengine_replica_initialized and async_init_name:
                await _invoke_lifecycle(self, async_init_name, "async_init", logger)
                self._bioengine_replica_initialized = True
            elif not self._bioengine_replica_initialized:
                self._bioengine_replica_initialized = True

            if (
                self._bioengine_has_gpu
                and self._bioengine_gpu_sampler is None
                and not self._bioengine_gpu_init_failed
            ):
                from bioengine._app.gpu_memory import CudaMemorySampler

                try:
                    self._bioengine_gpu_sampler = await asyncio.to_thread(
                        CudaMemorySampler
                    )
                except Exception as e:
                    self._bioengine_gpu_init_failed = True
                    raise RuntimeError(
                        "GPU deployment was assigned a GPU but could not "
                        "initialize a CUDA context"
                    ) from e

            if self._bioengine_test_task is None and smoke_test_name:
                logger.info("🚀 Launching smoke test in the background...")
                self._bioengine_test_task = asyncio.create_task(
                    _invoke_lifecycle(self, smoke_test_name, "smoke_test", logger)
                )

            if (
                self._bioengine_test_task is not None
                and self._bioengine_test_task.done()
            ):
                exc = self._bioengine_test_task.exception()
                if exc is not None:
                    self._bioengine_replica_test_failed = True
                    raise RuntimeError(f"Smoke test failed: {exc}") from exc

            if self._bioengine_replica_test_failed:
                raise RuntimeError(
                    "Smoke test failed previously — replica is unhealthy"
                )

            if health_check_name:
                hook = getattr(self, health_check_name)
                if inspect.iscoroutinefunction(hook):
                    await hook()
                else:
                    await asyncio.to_thread(hook)

            sampler = self._bioengine_gpu_sampler
            handle = self._bioengine_proxy_handle
            if sampler is not None and handle is not None:
                used, _total = await asyncio.to_thread(sampler.sample)
                handle.report_gpu_memory.remote(
                    node_id=self._bioengine_node_id,
                    used_gpu_memory=used,
                )

    return check_health


def _make_runtime_version(user_cls: type) -> Callable[..., Any]:
    """Build the ``bioengine_runtime_version`` method installed on the class.

    Returns the artifact identity this replica *actually booted with*, read
    from attributes **baked into the class at build time** (captured by
    pickle-by-value), not from the runtime_env env var. This is the crucial
    difference: a REUSED replica running stale in-memory code still has the
    fresh env var (the worker set it in the new runtime_env), so an env-var
    read reports the new version while the code is old — the exact blind spot
    that let a reused entry replica serve stale code undetected. The baked
    value travels *with the code*, so a stale replica reports the stale
    identity and the worker's monitor can detect + force a real restart.
    Falls back to the env var only if the build didn't bake the identity.
    """

    async def bioengine_runtime_version(self: Any) -> Dict[str, Optional[str]]:
        return _baked_identity(type(self))

    return bioengine_runtime_version


async def _invoke_lifecycle(
    instance: Any, method_name: str, label: str, logger: logging.Logger
) -> None:
    """Invoke a lifecycle hook (``async_init`` / ``smoke_test``) by name."""
    hook = getattr(instance, method_name)
    logger.info(f"⚡ Running @bioengine.{label} ({method_name})...")
    start = time.time()
    try:
        if inspect.iscoroutinefunction(hook):
            await hook()
        else:
            await asyncio.to_thread(hook)
    except Exception as e:
        elapsed = time.time() - start
        logger.error(f"❌ @bioengine.{label} failed after {elapsed:.2f}s: {e}")
        raise
    elapsed = time.time() - start
    logger.info(f"✅ @bioengine.{label} done in {elapsed:.2f}s")


def wrap_init(user_cls: type, orig_init: Callable[..., None]) -> Callable[..., None]:
    """Wrap the user class's ``__init__`` so framework setup runs first."""

    @wraps(orig_init)
    def __init__(self: Any, *args: Any, **kwargs: Any) -> None:
        _setup_replica(self)
        kwargs = _wrap_runtime_handles(user_cls, kwargs)
        orig_init(self, *args, **kwargs)

    return __init__
