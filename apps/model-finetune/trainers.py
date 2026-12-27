"""The trainer interface: how model-finetune reaches anything that trains.

A *trainer* owns a set of ``model_type`` strings and implements four stages:

    prepare_data(session_id, train, val, params) -> data   materialise the pairs
    train(session_id, model_type, params)                   fit; terminal status
    evaluate(images, model_type, checkpoint, generate_kwargs) -> masks
    export(session_id, request) -> {zip, zip_size, files, package_dir}

``entry.py`` reaches a trainer ONLY through `TrainerRegistry`, by model type
(or by the trainer name a session recorded). Nothing in ``entry.py`` or
``training.py`` asks "is this cellpose?"; what differs between trainers is
DATA on the trainer's `TrainerSpec` -- which model types it owns, which
``start_training`` parameters it honours, where it leaves its checkpoint,
which optional features (embeddings, an ONNX prompt decoder, the base-
checkpoint preflight, pool contributions) it offers.

TWO KINDS OF TRAINER, ONE INTERFACE.

* **Built-in** (`BuiltinTrainer`): micro-SAM and Cellpose-SAM. Each runs in its
  own composed Ray deployment, because their dependency sets cannot share a
  process (micro-sam needs ``numpy>=2``, cellpose pins ``numpy==1.26.4``).
  BioEngine wires a sub-deployment from ONE named ``EntryApp.__init__``
  parameter annotated with the concrete app class, and a container annotation
  over an app class cannot even be constructed, so the composition graph cannot
  hold a variable set of trainers. The built-ins are therefore the fixed set
  the app is composed with; their handles are wrapped here and registered like
  any other trainer.

* **External** (`RemoteTrainer`): any other trainer is ITS OWN BioEngine app,
  reached over Hypha RPC. It is registered by deployment configuration, never
  by editing this app:

      MODEL_FINETUNE_TRAINERS='[{"name": "stardist", "service": "my-ws/stardist-trainer",
                                 "model_types": ["stardist-2d"]}]'
      MODEL_FINETUNE_TRAINER_ALLOWLIST='microsam,cellpose,stardist'

  ``service`` is ``<workspace>/<application_id>`` -- NEVER a full service id.
  A BioEngine service id embeds the worker's client id, and on Kubernetes that
  is the pod name, so a stored id goes stale the moment the pod is replaced
  (three times on one site so far). The service is resolved AT CALL TIME by
  `resolve_trainer_service`, which also refuses the one ambiguity that is not
  harmless: two matching services on two different Ray clusters.

THE ALLOW-LIST decides which registered trainers may TRAIN (and so which the
training page may offer). Unset, it allows the built-ins and nothing else, so
registering an external trainer is not by itself enough to make it trainable.
``*`` allows every registered trainer. A trainer that is not on it is refused
with `TrainerNotAllowed`, naming the trainer. Serving is not gated by it.

This module imports nothing heavy at import time: ``training.py`` imports it,
and ``training.py`` is imported by the GPU runtimes and their subprocesses.
"""

from __future__ import annotations

import asyncio
import io
import json
import os
import re
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    FrozenSet,
    Iterable,
    List,
    Mapping,
    Optional,
    Tuple,
)

#: The four stages every trainer implements, in the order a run uses them.
STAGES: Tuple[str, ...] = ("prepare_data", "train", "evaluate", "export")

ENV_TRAINERS = "MODEL_FINETUNE_TRAINERS"
ENV_ALLOWLIST = "MODEL_FINETUNE_TRAINER_ALLOWLIST"

# Optional features a trainer may offer beyond the four stages. Entry methods
# that need one ask the trainer's spec, rather than asking which trainer it is.
FEATURE_EMBEDDING = "embedding"  # compute_embedding / infer(embeddings=...)
FEATURE_ONNX_DECODER = "onnx_decoder"  # get_onnx_model
FEATURE_BASE_CHECKPOINT_PREFLIGHT = "base_checkpoint_preflight"
FEATURE_POOL_CONTRIBUTION = "pool_contribution"  # contribute / aggregate
# Masks with no prompt: infer / evaluate on images or embeddings. A trainer
# that fine-tunes only the interactive prompt head has no decoder to do it.
FEATURE_AUTOMATIC_SEGMENTATION = "automatic_segmentation"
# Training that leaves unannotated pixels out of the loss. WHICH trainers offer
# it is answered by `training.TRAINER_FEATURES` rather than by a spec's
# `features`, because it is a property of the trainer's loss and is decided
# inside `training.py`; the name lives HERE so that `refusal_feature_of` can
# resolve it, which is what makes an ignore-mask refusal readable by the same
# parser as every other refusal.
FEATURE_IGNORE_MASK = "ignore_mask"
FEATURES: Tuple[str, ...] = (
    FEATURE_EMBEDDING,
    FEATURE_ONNX_DECODER,
    FEATURE_BASE_CHECKPOINT_PREFLIGHT,
    FEATURE_POOL_CONTRIBUTION,
    FEATURE_AUTOMATIC_SEGMENTATION,
    FEATURE_IGNORE_MASK,
)


class RefusalCode:
    """Machine-readable reasons a trainer, or a training request, is refused.

    ⚠ THESE STRINGS ARE A PUBLISHED CONTRACT. Pages branch on them (the Colab
    page shows "micro-SAM only" before a user annotates, keyed off them), so
    renaming or removing one is a BREAKING CHANGE for every consumer. Add new
    codes; never rename or reuse one. Every refusal names one of these and
    nothing else: `TrainerRefusal` rejects a code that is not listed here.

    They reach a caller two ways, and both carry the same code:
    * an exception raised over Hypha RPC: the caller receives a STRING (the
      class does not survive the wire), and the message carries
      ``[refusal:<code>]`` -- find it with `REFUSAL_PATTERN` / `refusal_code_of`;
    * ``get_training_capabilities``: each model's ``reason_code``, so a page
      knows a training call will be refused without making one.
    """

    UNKNOWN_MODEL_TYPE = "unknown_model_type"
    TRAINER_NOT_ALLOWLISTED = "trainer_not_allowlisted"
    TRAINER_NOT_DEPLOYED = "trainer_not_deployed"
    TRAINER_UNAVAILABLE = "trainer_unavailable"
    TRAINER_UNREACHABLE = "trainer_unreachable"
    TRAINER_AMBIGUOUS = "trainer_ambiguous"
    TRAINER_CONFIG_INVALID = "trainer_config_invalid"
    FEATURE_UNSUPPORTED = "feature_unsupported"
    FIXED_TILE_SIZE = "fixed_tile_size"
    NO_GPU = "no_gpu"
    INSUFFICIENT_GPU_MEMORY = "insufficient_gpu_memory"
    STORE_UNWRITABLE = "store_unwritable"
    BASE_CHECKPOINT_UNAVAILABLE = "base_checkpoint_unavailable"
    # An external trainer's answer about a running job did not let the app
    # record an outcome. Each ends the run FAILED with the code in its message.
    TRAINER_LOST_RUN = "trainer_lost_run"
    TRAINER_STATUS_INVALID = "trainer_status_invalid"
    TRAINER_NO_CHECKPOINT = "trainer_no_checkpoint"
    TRAINING_DISABLED = "training_disabled"
    # A GeoJSON label whose only features are regions (properties.kind ==
    # "region"): regions are not drawn, so there is no object to train on.
    ANNOTATION_ONLY_REGIONS = "annotation_only_regions"
    # A run carrying an ignore mask (pixels nobody annotated, which must stay
    # out of the loss) that could not be honoured. Raised as
    # `training.IgnoreMaskRefused`, which is NOT a `TrainerRefusal` subclass --
    # it predates this enumeration -- but writes the same `[refusal:<code>]
    # [feature:ignore_mask]` prefix, so one parser reads both.
    # The data was not declared as the trainer needs it: 3D for a 2D trainer, or a
    # volumetric trainer without the word that the data is 3D.
    IMAGE_DIMENSIONS_MISMATCH = "image_dimensions_mismatch"
    IGNORE_MASK_MISSING = "ignore_mask_missing"
    IGNORE_MASK_SHAPE_MISMATCH = "ignore_mask_shape_mismatch"
    IGNORE_MASK_DTYPE_INVALID = "ignore_mask_dtype_invalid"
    IGNORE_MASK_NOT_APPLIED = "ignore_mask_not_applied"


REFUSAL_CODES: FrozenSet[str] = frozenset(
    v for k, v in vars(RefusalCode).items() if k.isupper()
)
#: How a refusal's code appears in its message: first, in a fixed form.
REFUSAL_PATTERN = re.compile(r"\[refusal:([a-z_]+)\]")


def refusal_code_of(text: Any) -> Optional[str]:
    """The refusal code in an error as a caller sees it (any string or
    exception, including a Hypha ``RemoteException``), or None."""
    m = REFUSAL_PATTERN.search(str(text))
    return m.group(1) if m and m.group(1) in REFUSAL_CODES else None


#: A ``feature_unsupported`` refusal also names the missing feature, so a
#: caller can tell "no automatic segmentation" from "no embeddings".
FEATURE_PATTERN = re.compile(r"\[feature:([a-z_]+)\]")


def refusal_feature_of(text: Any) -> Optional[str]:
    """The missing feature a refusal names, or None."""
    m = FEATURE_PATTERN.search(str(text))
    return m.group(1) if m and m.group(1) in FEATURES else None


class TrainerRefusal(Exception):
    """Base of every refusal: carries ``code`` and puts it in the message.

    Concrete refusals also subclass the builtin type they always were
    (ValueError, PermissionError, RuntimeError), so existing handlers still
    catch them."""

    default_code: Optional[str] = None

    def __init__(
        self,
        message: str,
        *,
        code: Optional[str] = None,
        feature: Optional[str] = None,
    ) -> None:
        code = code or self.default_code
        if code not in REFUSAL_CODES:
            raise ValueError(f"{code!r} is not a listed RefusalCode")
        if feature is not None and feature not in FEATURES:
            raise ValueError(f"{feature!r} is not a listed feature")
        self.code = code
        self.feature = feature
        self.detail = message
        tag = f" [feature:{feature}]" if feature else ""
        super().__init__(f"[refusal:{code}]{tag} {message}")


class UnknownModelType(TrainerRefusal, ValueError):
    """No registered trainer owns the requested model type."""

    default_code = RefusalCode.UNKNOWN_MODEL_TYPE


class TrainerNotAllowed(TrainerRefusal, PermissionError):
    """A registered trainer is not on this deployment's allow-list."""

    default_code = RefusalCode.TRAINER_NOT_ALLOWLISTED


class TrainerNotDeployed(TrainerRefusal, ValueError):
    """The built-in that owns the model type is not composed on this worker."""

    default_code = RefusalCode.TRAINER_NOT_DEPLOYED


class TrainerUnavailable(TrainerRefusal, RuntimeError):
    """The trainer is registered but cannot take the request right now."""

    default_code = RefusalCode.TRAINER_UNAVAILABLE


class TrainingRequestRefused(TrainerRefusal, ValueError):
    """The trainer cannot do what this request asks (a feature it lacks, a tile
    size it rejects, more GPU memory than it has)."""


class TrainerResolutionError(TrainerRefusal, RuntimeError):
    """An external trainer's service could not be resolved unambiguously."""

    default_code = RefusalCode.TRAINER_UNREACHABLE


class TrainerConfigError(TrainerRefusal, ValueError):
    """``MODEL_FINETUNE_TRAINERS`` / ``..._ALLOWLIST`` is malformed."""

    default_code = RefusalCode.TRAINER_CONFIG_INVALID


@dataclass(frozen=True)
class TrainerSpec:
    """Everything the app needs to know about a trainer without calling it."""

    name: str
    model_types: Tuple[str, ...]
    builtin: bool = False
    features: FrozenSet[str] = frozenset()
    #: Which ``start_training`` parameters this trainer honours (drives the UI).
    training_params: Tuple[str, ...] = ()
    #: model_type -> the only training tile size it accepts.
    fixed_tile_size: Mapping[str, int] = field(default_factory=dict)
    #: Where a finished run leaves its checkpoint, relative to the session
    #: directory (``{session_id}`` is substituted). None: the trainer keeps the
    #: checkpoint itself and returns a reference from `train`.
    checkpoint_relpath: Optional[str] = None
    #: Serving a session uses the model type the session TRAINED, not the one
    #: the caller passed.
    serve_session_model_type: bool = False
    #: Training parameter -> generate kwarg, applied when serving a session, so
    #: live masks match what the exported package does.
    session_generate_kwargs: Mapping[str, str] = field(default_factory=dict)
    #: Books a whole local GPU (composed runtime). External trainers do not.
    local_gpu: bool = False
    #: External trainers only.
    service: Optional[str] = None
    min_gpu_memory_mb: int = 0
    family: str = "unknown"
    size: str = "unknown"
    #: The composed runtime this built-in rides on when it shares one with
    #: another built-in; None means its own name. Specs sharing a runtime are
    #: one GPU and one ``MODEL_FINETUNE_BACKENDS`` entry.
    runtime: Optional[str] = None
    #: Public model type -> the name the runtime knows it by.
    runtime_model_types: Mapping[str, str] = field(default_factory=dict)
    #: Trains and segments 3D volumes, (Z, Y, X). Every other trainer takes 2D images,
    #: whose third axis is a channel, so a call has to SAY that its data is 3D.
    volumetric: bool = False
    #: A built-in composed only where ``MODEL_FINETUNE_BACKENDS`` names it: a new one
    #: must not book a GPU on every worker that leaves the setting empty.
    opt_in: bool = False
    #: Written into a run's training params over the caller's, so the
    #: training subprocess can tell this trainer's runs apart.
    training_overrides: Mapping[str, Any] = field(default_factory=dict)

    def has(self, feature: str) -> bool:
        return feature in self.features

    @property
    def runtime_name(self) -> str:
        return self.runtime or self.name

    def runtime_model_type(self, model_type: Optional[str]) -> Optional[str]:
        return self.runtime_model_types.get(model_type, model_type)

    def run_params(self, model_type: str) -> Dict[str, Any]:
        """What this trainer adds to a run's training params. Empty for a
        trainer whose model types are the runtime's own."""
        if not self.runtime_model_types and not self.training_overrides:
            return {}
        return {
            "runtime_model_type": self.runtime_model_type(model_type),
            **self.training_overrides,
        }

    def checkpoint_location(self, session_dir: Path, session_id: str) -> Optional[Path]:
        if self.checkpoint_relpath is None:
            return None
        return session_dir / self.checkpoint_relpath.format(session_id=session_id)


_COMMON_PARAMS = (
    "n_epochs",
    "batch_size",
    "learning_rate",
    "val_fraction",
    "n_samples",
)

_MICROSAM_MODEL_TYPES = (
    "vit_l_lm",
    "vit_b_lm",
    "vit_t_lm",
    "vit_l_em_organelles",
    "vit_b_em_organelles",
    "vit_t_em_organelles",
    "vit_b",
    "vit_l",
    "vit_h",
)

MICROSAM = TrainerSpec(
    name="microsam",
    model_types=_MICROSAM_MODEL_TYPES,
    builtin=True,
    features=frozenset(
        {
            FEATURE_EMBEDDING,
            FEATURE_ONNX_DECODER,
            FEATURE_BASE_CHECKPOINT_PREFLIGHT,
            FEATURE_AUTOMATIC_SEGMENTATION,
        }
    ),
    training_params=_COMMON_PARAMS + ("n_objects_per_batch", "patch_size"),
    # torch_em writes <dir>/checkpoints/<name>/best.pt
    checkpoint_relpath="checkpoints/{session_id}/best.pt",
    local_gpu=True,
)

CELLPOSE = TrainerSpec(
    name="cellpose",
    model_types=("cpsam", "cpdino", "cpdino-vitb"),
    builtin=True,
    features=frozenset({FEATURE_POOL_CONTRIBUTION, FEATURE_AUTOMATIC_SEGMENTATION}),
    training_params=_COMMON_PARAMS + ("diam_mean", "train_tile_size"),
    # cpsam raises for any bsize != 256 (cellpose/train.py); cpdino is free.
    fixed_tile_size={"cpsam": 256},
    # cellpose's train_seg(save_path=<dir>, model_name='model')
    checkpoint_relpath="models/model",
    serve_session_model_type=True,
    session_generate_kwargs={"diam_mean": "diameter"},
    local_gpu=True,
)

#: micro-SAM, fine-tuning ONLY the interactive prompt head: the same composed
#: runtime as MICROSAM, trained with ``with_segmentation_decoder=False``. Its
#: checkpoint has no AIS decoder, so it serves embeddings and the ONNX prompt
#: decoder but refuses automatic segmentation. Its model types are micro-SAM's
#: with an ``-interactive`` suffix, translated back before the runtime sees
#: them; the registry matches model types exactly, so the suffix cannot route
#: to the automatic trainer.
MICROSAM_INTERACTIVE = TrainerSpec(
    name="microsam-interactive",
    model_types=tuple(f"{m}-interactive" for m in _MICROSAM_MODEL_TYPES),
    builtin=True,
    features=frozenset(
        {FEATURE_EMBEDDING, FEATURE_ONNX_DECODER, FEATURE_BASE_CHECKPOINT_PREFLIGHT}
    ),
    training_params=MICROSAM.training_params,
    checkpoint_relpath=MICROSAM.checkpoint_relpath,
    local_gpu=True,
    runtime=MICROSAM.name,
    runtime_model_types={f"{m}-interactive": m for m in _MICROSAM_MODEL_TYPES},
    training_overrides={"with_segmentation_decoder": False},
)

#: PlantSeg's 3D U-Net and its clustering, on a runtime of its own. The last model type
#: is the same network with random weights.
PLANTSEG = TrainerSpec(
    name="plantseg",
    model_types=(
        "plantseg-confocal-3d",
        "plantseg-lightsheet-3d",
        "plantseg-scratch-3d",
    ),
    builtin=True,
    features=frozenset({FEATURE_AUTOMATIC_SEGMENTATION}),
    training_params=_COMMON_PARAMS
    + ("patch_shape_3d", "train_brightness_3d", "val_brightness_3d"),
    checkpoint_relpath="models/plantseg.pytorch",
    serve_session_model_type=True,
    local_gpu=True,
    volumetric=True,
    opt_in=True,
)

#: The built-ins, in the order the app has always listed them.
BUILTINS: Tuple[TrainerSpec, ...] = (
    MICROSAM,
    CELLPOSE,
    MICROSAM_INTERACTIVE,
    PLANTSEG,
)
BUILTIN_NAMES: Tuple[str, ...] = tuple(s.name for s in BUILTINS)
#: The composed runtimes behind the built-ins -- what MODEL_FINETUNE_BACKENDS
#: names and what costs a GPU each.
BUILTIN_RUNTIMES: Tuple[str, ...] = tuple(
    dict.fromkeys(s.runtime_name for s in BUILTINS)
)
#: What a worker composes when ``MODEL_FINETUNE_BACKENDS`` is not set.
DEFAULT_RUNTIMES: Tuple[str, ...] = tuple(
    dict.fromkeys(s.runtime_name for s in BUILTINS if not s.opt_in)
)
BUILTIN_MODEL_TYPES: Tuple[str, ...] = tuple(m for s in BUILTINS for m in s.model_types)
#: The trainer a record with no ``backend`` field used (every record predating
#: that field), and the one a call with no model type routes to.
DEFAULT_TRAINER = MICROSAM.name


def check_image_dimensions(spec: TrainerSpec, image_dimensions: str) -> None:
    """Refuse data whose declared dimensions are not what *spec* takes.

    Nothing is guessed from an array: (3, Y, X) is a colour image for one trainer and
    three planes for another.
    """
    if image_dimensions not in ("2D", "3D"):
        raise TrainingRequestRefused(
            f"image_dimensions must be '2D' or '3D', got {image_dimensions!r}.",
            code=RefusalCode.IMAGE_DIMENSIONS_MISMATCH,
        )
    needed = "3D" if spec.volumetric else "2D"
    if image_dimensions == needed:
        return
    if spec.volumetric:
        why = (
            f"the {spec.name} trainer takes 3D volumes with axes (Z, Y, X). If your "
            "arrays are that, pass image_dimensions='3D'."
        )
    else:
        volumetric = ", ".join(
            m for s in BUILTINS if s.volumetric for m in s.model_types
        )
        why = (
            f"the {spec.name} trainer takes 2D images. For 3D volumes use one of: "
            f"{volumetric}."
        )
    raise TrainingRequestRefused(why, code=RefusalCode.IMAGE_DIMENSIONS_MISMATCH)


def builtin_spec(name: str) -> Optional[TrainerSpec]:
    return next((s for s in BUILTINS if s.name == name), None)


def training_param_trainers(specs: Iterable[TrainerSpec]) -> Dict[str, List[str]]:
    """``{param: [trainer names that honour it]}``, params in first-seen order."""
    out: Dict[str, List[str]] = {}
    for spec in specs:
        for p in spec.training_params:
            out.setdefault(p, []).append(spec.name)
    return out


# ── configuration ─────────────────────────────────────────────────────────────

_NAME_RE = re.compile(r"\A[a-z][a-z0-9_-]{0,63}\Z")
_SERVICE_RE = re.compile(r"\A[\w.-]+/[\w.-]+\Z")


def parse_external(raw: Optional[str]) -> Tuple[TrainerSpec, ...]:
    """External trainer specs from ``MODEL_FINETUNE_TRAINERS`` (a JSON list).

    Raises `TrainerConfigError` on anything malformed, so a misconfigured
    deployment fails at import instead of silently offering nothing.
    """
    if not raw or not raw.strip():
        return ()
    try:
        items = json.loads(raw)
    except json.JSONDecodeError as e:
        raise TrainerConfigError(f"{ENV_TRAINERS} is not valid JSON: {e}") from e
    if not isinstance(items, list):
        raise TrainerConfigError(f"{ENV_TRAINERS} must be a JSON list of objects")
    seen_names = set(BUILTIN_NAMES)
    seen_types = set(BUILTIN_MODEL_TYPES)
    specs = []
    for i, item in enumerate(items):
        where = f"{ENV_TRAINERS}[{i}]"
        if not isinstance(item, dict):
            raise TrainerConfigError(f"{where} must be an object")
        name = item.get("name")
        if not isinstance(name, str) or not _NAME_RE.match(name):
            raise TrainerConfigError(
                f"{where}.name must be a lowercase identifier, got {name!r}"
            )
        if name in seen_names:
            raise TrainerConfigError(
                f"{where}.name {name!r} is already registered (built-in or duplicate)"
            )
        service = item.get("service")
        if not isinstance(service, str) or ":" in service:
            raise TrainerConfigError(
                f"{where}.service must be '<workspace>/<application_id>', got "
                f"{service!r}. A full service id embeds the worker's client id, "
                "which changes whenever the worker pod is replaced, so it is "
                "resolved at call time instead of stored."
            )
        if not _SERVICE_RE.match(service):
            raise TrainerConfigError(
                f"{where}.service must be '<workspace>/<application_id>', got {service!r}"
            )
        types = item.get("model_types")
        if (
            not isinstance(types, list)
            or not types
            or not all(isinstance(t, str) and t for t in types)
        ):
            raise TrainerConfigError(
                f"{where}.model_types must be a non-empty list of strings"
            )
        clash = sorted(set(types) & seen_types)
        if clash or len(set(types)) != len(types):
            raise TrainerConfigError(
                f"{where}.model_types {clash or types} are already owned by "
                "another trainer; a model type routes to exactly one trainer"
            )
        params = item.get(
            "training_params", ["n_epochs", "batch_size", "learning_rate"]
        )
        if not isinstance(params, list) or not all(isinstance(p, str) for p in params):
            raise TrainerConfigError(
                f"{where}.training_params must be a list of strings"
            )
        vram = item.get("min_gpu_memory_mb", 0)
        if not isinstance(vram, int) or isinstance(vram, bool) or vram < 0:
            raise TrainerConfigError(f"{where}.min_gpu_memory_mb must be an int >= 0")
        seen_names.add(name)
        seen_types.update(types)
        specs.append(
            TrainerSpec(
                name=name,
                model_types=tuple(types),
                builtin=False,
                training_params=tuple(params),
                serve_session_model_type=True,
                # `evaluate` is a required stage, so every external trainer
                # segments without a prompt.
                features=frozenset({FEATURE_AUTOMATIC_SEGMENTATION}),
                service=service,
                min_gpu_memory_mb=vram,
                family=str(item.get("family", "unknown")),
                size=str(item.get("size", "unknown")),
            )
        )
    return tuple(specs)


def parse_allowlist(raw: Optional[str]) -> Optional[FrozenSet[str]]:
    """Allowed trainer names, or None for every registered trainer (``*``).

    Unset or empty means the built-ins only: registering an external trainer
    must be followed by naming it here before it can train.
    """
    if raw is None or not raw.strip():
        return frozenset(BUILTIN_NAMES)
    names = {n.strip() for n in raw.split(",") if n.strip()}
    if "*" in names:
        return None
    return frozenset(names)


# ── service resolution ───────────────────────────────────────────────────────


async def resolve_trainer_service(server, service: str, *, trainer: str = "?"):
    """Find the external trainer's Hypha service, at call time.

    Pattern copied from ``apps/federated-unet/workers.py``: match by
    ``<workspace>/…:<application_id>`` instead of storing an id, because the
    id carries the worker's client id and goes stale when the pod is replaced.
    During a rolling replacement two pods are registered at once and they front
    the SAME Ray cluster, so several matches with one head address are
    harmless. Matches on DIFFERENT clusters would silently split a run, so they
    are refused -- and so are several matches that do not all report a head
    address, since then the harmless case cannot be told from the dangerous one.
    """
    if server is None:
        raise TrainerResolutionError(
            f"trainer {trainer!r}: no Hypha connection to resolve {service!r} through"
        )
    workspace, app_id = service.split("/", 1)
    matches = [
        s["id"]
        for s in await server.list_services(workspace)
        if str(s.get("id", "")).startswith(f"{workspace}/")
        and str(s.get("id", "")).endswith(f":{app_id}")
    ]
    if not matches:
        raise TrainerResolutionError(
            f"trainer {trainer!r}: no service in workspace {workspace!r} for "
            f"application {app_id!r} -- is the trainer app deployed?"
        )
    services = [await server.get_service(m) for m in matches]
    if len(services) == 1:
        return services[0]
    heads = []
    for svc in services:
        try:
            desc = await svc.describe()
        except Exception:
            desc = {}
        heads.append((desc or {}).get("head_address"))
    if any(not h for h in heads):
        raise TrainerResolutionError(
            code=RefusalCode.TRAINER_AMBIGUOUS,
            message=f"trainer {trainer!r}: {service!r} matches {len(matches)} services "
            f"and not all report their Ray head address, so whether they front one "
            f"cluster cannot be told -- refusing rather than risk splitting a run: "
            f"{matches}",
        )
    if len(set(heads)) != 1:
        raise TrainerResolutionError(
            code=RefusalCode.TRAINER_AMBIGUOUS,
            message=f"trainer {trainer!r}: {service!r} matches services on DIFFERENT Ray "
            f"clusters {sorted(set(heads))}: {matches} -- refusing rather than "
            "silently splitting a run across them",
        )
    return services[0]


# ── trainers ──────────────────────────────────────────────────────────────────


class Trainer:
    """Base class: the four stages plus the operational probes the app needs."""

    def __init__(self, spec: TrainerSpec, *, enabled: bool = True) -> None:
        self.spec = spec
        self.enabled = enabled

    @property
    def name(self) -> str:
        return self.spec.name

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.name}>"

    # The four stages.
    async def prepare_data(self, *, session_id, train, val, params) -> Dict[str, Any]:
        raise NotImplementedError

    async def train(self, *, session_id, model_type, params) -> Any:
        raise NotImplementedError

    async def evaluate(
        self, *, images, model_type, checkpoint=None, generate_kwargs=None
    ):
        raise NotImplementedError

    async def export(self, *, session_id, request, export_id) -> Dict[str, Any]:
        """Build the package under ``training.export_dir(session_id, export_id)``."""
        raise NotImplementedError

    # Operational probes.
    async def ping(self) -> Dict[str, Any]:
        raise NotImplementedError

    async def store_status(self, *args, **kwargs) -> Dict[str, Any]:
        return {}

    async def stop(self, session_id: str) -> None:
        """Forward a user stop. A built-in's training subprocess watches the
        run's stop file itself, so the base does nothing."""
        return None

    async def gpu_memory_info(self) -> Dict[str, Any]:
        return {}

    def min_training_vram_mb(self, model_type: str) -> int:
        return self.spec.min_gpu_memory_mb

    def model_family(self, model_type: str) -> str:
        return self.spec.family

    def model_size(self, model_type: str) -> str:
        return self.spec.size


_MICROSAM_TRAINERS = (MICROSAM.name, MICROSAM_INTERACTIVE.name)


class BuiltinTrainer(Trainer):
    """A composed GPU runtime (micro-SAM or Cellpose) as a trainer.

    The four stages map onto the runtime's verbs. Anything else the runtime
    offers (``encode``, ``export_onnx``, ``base_checkpoint_status``, the pool
    verbs ...) is forwarded as-is: those are trainer-specific FEATURES, and the
    entry only reaches for one after the spec says the trainer has it.
    """

    def __init__(self, spec: TrainerSpec, handle: Any, *, enabled: bool = True) -> None:
        super().__init__(spec, enabled=enabled)
        self.handle = handle

    def __getattr__(self, item: str):
        # Only reached for names not defined on this class.
        if item.startswith("_") or item in STAGES:
            raise AttributeError(item)
        handle = self.__dict__.get("handle")
        spec = self.__dict__["spec"]
        if handle is None:
            raise AttributeError(f"the {spec.name!r} runtime is not composed here")
        attr = getattr(handle, item)
        mapping = spec.runtime_model_types
        if not mapping or not callable(attr):
            return attr

        # A trainer over a shared runtime (microsam-interactive) owns model
        # types the runtime does not know; translate them on the way in.
        def call(*args, **kwargs):
            args = tuple(mapping.get(a, a) if isinstance(a, str) else a for a in args)
            if isinstance(kwargs.get("model_type"), str):
                kwargs["model_type"] = mapping.get(
                    kwargs["model_type"], kwargs["model_type"]
                )
            return attr(*args, **kwargs)

        return call

    async def prepare_data(self, *, session_id, train, val, params) -> Dict[str, Any]:
        # Runs on the CPU entry, exactly as before the interface existed: both
        # built-ins train from the same on-disk pair layout.
        import training

        if self.spec.volumetric:
            return await asyncio.to_thread(
                training.materialize_volumes,
                session_id,
                train,
                val,
                params["val_fraction"],
                params.get("patch_shape_3d"),
                params.get("train_brightness_3d"),
                params.get("val_brightness_3d"),
            )
        return await asyncio.to_thread(
            training.materialize_pairs,
            session_id,
            train,
            val,
            params["val_fraction"],
            params["patch_shape"],
            # SAM's encoder takes 1 or 3 channels; Cellpose takes them all.
            one_or_three_channels=self.spec.name in _MICROSAM_TRAINERS,
        )

    async def train(self, *, session_id, model_type, params) -> Any:
        return await self.handle.train(
            session_id=session_id,
            model_type=self.spec.runtime_model_type(model_type),
            params=params,
        )

    async def evaluate(
        self, *, images, model_type, checkpoint=None, generate_kwargs=None
    ):
        return await self.handle.auto_segment(
            images=images,
            model_type=self.spec.runtime_model_type(model_type),
            checkpoint=checkpoint,
            generate_kwargs=generate_kwargs or {},
        )

    async def export(self, *, session_id, request, export_id) -> Dict[str, Any]:
        return await self.handle.export_bioimageio(
            session_id=session_id, request=request, export_id=export_id
        )

    async def ping(self) -> Dict[str, Any]:
        return await self.handle.ping()

    async def store_status(self, *args, **kwargs) -> Dict[str, Any]:
        return await self.handle.store_status(*args, **kwargs)

    async def gpu_memory_info(self) -> Dict[str, Any]:
        return await self.handle.gpu_memory_info()

    def min_training_vram_mb(self, model_type: str) -> int:
        import training

        return training.min_training_vram_mb(self.spec.runtime_model_type(model_type))

    def model_family(self, model_type: str) -> str:
        import training

        return training.model_family(self.spec.runtime_model_type(model_type))

    def model_size(self, model_type: str) -> str:
        import training

        return training.model_size(self.spec.runtime_model_type(model_type))


class RemoteTrainer(Trainer):
    """An external trainer app, reached over Hypha RPC.

    The service it calls must expose ``describe``, ``prepare_data``, ``train``,
    ``status``, ``evaluate`` and ``export``, and may expose ``stop`` (see the
    README). The service is resolved on EVERY call -- never cached -- so a
    replaced pod is found again instead of answering from a stale id.

    TRAINING IS START-THEN-POLL, NOT ONE HELD CALL. ``train`` returns once the
    job has started, and `watch` polls ``status`` until a terminal answer. Three
    reasons, all of which a single held RPC got wrong:

    * The record. This app's ``status.json`` is swept to STOPPED after
      ``training.STATUS_STALE_SECONDS`` without an update, and an external
      trainer cannot write it, so each answered poll refreshes it. A trainer
      that stops answering lets the record go quiet, which is the truth.
    * The owner of the outcome. The entry replica scales to zero and its run
      task dies with it. A run is a job on the trainer, not a call, so a fresh
      replica re-attaches to it (`EntryApp._reattach_remote_runs`) and records
      the outcome; a held call would have been lost with the replica.
    * No RPC is held open across Hypha for the length of a fine-tune.
    """

    #: Seconds between polls of an external trainer's ``status``. Well inside
    #: the stale window, so a live run never reads stale. Class attribute so a
    #: test can shorten it.
    POLL_S = 30.0

    TERMINAL = ("COMPLETED", "FAILED", "STOPPED")

    def __init__(
        self, spec: TrainerSpec, server: Callable[[], Any], *, http=None
    ) -> None:
        super().__init__(spec, enabled=True)
        self._server = server
        self._http = http

    async def _svc(self):
        return await resolve_trainer_service(
            self._server(), self.spec.service, trainer=self.name
        )

    async def ping(self) -> Dict[str, Any]:
        desc = await (await self._svc()).describe()
        return dict(desc or {})

    async def gpu_memory_info(self) -> Dict[str, Any]:
        desc = await self.ping()
        gpu = desc.get("gpu")
        if isinstance(gpu, dict) and gpu:
            return gpu
        if self.spec.min_gpu_memory_mb == 0:
            # Needs no particular GPU, and the trainer reports none: it fits.
            return {"available": True, "total_mb": 0, "device_name": "remote"}
        return {}

    async def prepare_data(self, *, session_id, train, val, params) -> Dict[str, Any]:
        svc = await self._svc()
        # Before any data leaves: a trainer that could never report a run
        # finishing is refused here, not after the dataset was sent to it.
        if not callable(getattr(svc, "status", None)):
            raise self._no_status(session_id)
        data = await svc.prepare_data(
            session_id=session_id,
            train=[[img, lbl] for img, lbl in train],
            val=[[img, lbl] for img, lbl in val] if val else None,
            params=_json_safe(params),
        )
        data = dict(data or {})
        # The keys the app records for every run; a trainer may return opaque
        # references (strings) in them.
        data.setdefault("patch_shape", list(params.get("patch_shape") or ()))
        for key in ("train_images", "train_labels", "val_images", "val_labels"):
            data.setdefault(key, [])
        return data

    async def train(self, *, session_id, model_type, params) -> Any:
        import training

        svc = await self._svc()
        # Checked BEFORE the job starts: training is start-then-poll, so a
        # trainer without `status` would start a job nobody can ever see
        # finish, and read as unreachable for the whole stale window.
        if not callable(getattr(svc, "status", None)):
            raise self._no_status(session_id)
        training.write_status(
            session_id,
            status="TRAINING",
            start_time=time.time(),
            n_epochs=params.get("n_epochs"),
            device=f"remote:{self.name}",
        )
        await svc.train(
            session_id=session_id,
            model_type=model_type,
            params=_json_safe(training.read_training_params(session_id) or params),
        )
        return await self.watch(session_id)

    async def watch(self, session_id: str) -> Dict[str, Any]:
        """Poll the trainer until the run is terminal, keeping the record live,
        and write the outcome. Also the re-attach path after a replica restart.

        A poll that fails does not refresh the record, so a trainer that stays
        unreachable lets the run read STOPPED after the stale window, exactly as
        a dead built-in run does. After that long without an answer the run is
        recorded FAILED rather than polled for ever.
        """
        import training

        last_answer = time.time()
        while True:
            try:
                svc = await self._svc()
                status = getattr(svc, "status", None)
                if not callable(status):
                    # The method is MISSING from a service that did resolve
                    # (e.g. redeployed without it): a contract error, not an
                    # unanswered call. Checked on its own, so an exception from
                    # resolution or transport -- whatever its type -- is still
                    # retried for the stale window below.
                    raise self._no_status(session_id)
                st = await status(session_id=session_id)
                last_answer = time.time()
            except (asyncio.CancelledError, TrainingRequestRefused):
                raise
            except Exception as exc:
                if time.time() - last_answer > training.STATUS_STALE_SECONDS:
                    raise TrainerUnavailable(
                        f"trainer {self.name!r} did not answer for "
                        f"{training.STATUS_STALE_SECONDS}s while running session "
                        f"{session_id}: {type(exc).__name__}: {str(exc)[:200]}",
                        code=RefusalCode.TRAINER_UNREACHABLE,
                    ) from exc
                await asyncio.sleep(self.POLL_S)
                continue
            state = self._state_of(session_id, st)
            progress = {
                k: st[k]
                for k in ("n_epochs_completed", "message", "metrics")
                if st.get(k) is not None
            }
            if state == "COMPLETED":
                checkpoint = st.get("checkpoint")
                if not isinstance(checkpoint, str) or not checkpoint.strip():
                    # Never substituted: a COMPLETED with nothing to serve or
                    # export is not a finished fine-tune, and recording one
                    # would let "reached COMPLETED" pass on a trainer that
                    # produced no weights.
                    raise TrainingRequestRefused(
                        f"trainer {self.name!r} reported session {session_id} "
                        f"COMPLETED without a 'checkpoint' (got {checkpoint!r}); "
                        "a finished run must name the checkpoint it produced",
                        code=RefusalCode.TRAINER_NO_CHECKPOINT,
                    )
                training.write_status(
                    session_id,
                    status="COMPLETED",
                    end_time=time.time(),
                    checkpoint_ref=checkpoint,
                    **{"message": "completed", **progress},
                )
                return st
            if state in ("FAILED", "STOPPED"):
                training.write_status(
                    session_id,
                    status=state,
                    end_time=time.time(),
                    terminated_by="trainer",
                    **{"message": f"trainer reported {state}", **progress},
                )
                return st
            # state == "TRAINING", said explicitly: only that is a heartbeat.
            training.write_status_best_effort(session_id, **progress)
            await asyncio.sleep(self.POLL_S)

    #: The only words ``status`` may answer. TRAINING is the ONLY one that keeps
    #: a run alive; anything else ends it, so an answer this app cannot read
    #: never refreshes the record and never holds a run open for ever.
    STATES = ("TRAINING", "COMPLETED", "FAILED", "STOPPED", "UNKNOWN")

    def _no_status(self, session_id: str) -> "TrainingRequestRefused":
        return TrainingRequestRefused(
            f"trainer {self.name!r} has no status() method, which is required: "
            f"training is start-then-poll, so session {session_id} could never "
            "be seen to finish",
            code=RefusalCode.TRAINER_STATUS_INVALID,
        )

    def _state_of(self, session_id: str, st: Any) -> str:
        """The state word in a ``status`` answer, refusing anything else."""
        word = st.get("status") if isinstance(st, dict) else None
        if not isinstance(word, str) or word.upper() not in self.STATES:
            raise TrainingRequestRefused(
                f"trainer {self.name!r} answered status for session {session_id} "
                f"with {st!r}; expected 'status' to be one of {', '.join(self.STATES)}",
                code=RefusalCode.TRAINER_STATUS_INVALID,
            )
        word = word.upper()
        if word == "UNKNOWN":
            # E.g. its pod was replaced and lost its job table. The run cannot
            # finish, so it ends here instead of reading TRAINING for ever.
            raise TrainerUnavailable(
                f"trainer {self.name!r} does not know session {session_id} "
                "any more, so the run cannot complete",
                code=RefusalCode.TRAINER_LOST_RUN,
            )
        return word

    async def stop(self, session_id: str) -> None:
        """Forward a user stop to the trainer, if it offers one. Best-effort,
        and bounded as a whole: resolving the service is a Hypha round trip
        per matching service, and a stop must not hang on it."""

        async def _stop():
            svc = await self._svc()
            stop = getattr(svc, "stop", None)
            if stop is not None:
                await stop(session_id=session_id)

        try:
            await asyncio.wait_for(_stop(), timeout=10.0)
        except Exception:
            pass

    async def evaluate(
        self, *, images, model_type, checkpoint=None, generate_kwargs=None
    ):
        svc = await self._svc()
        return await svc.evaluate(
            images=images,
            model_type=model_type,
            checkpoint=checkpoint,
            generate_kwargs=generate_kwargs or {},
        )

    async def export(self, *, session_id, request, export_id) -> Dict[str, Any]:
        """Ask the trainer for a package and land it locally, so the app stages
        and pushes it exactly as it does a built-in's."""
        import training

        svc = await self._svc()
        status = training.read_status(session_id)
        res = dict(
            await svc.export(
                session_id=session_id,
                request=_json_safe(request),
                checkpoint=status.get("checkpoint_ref"),
            )
            or {}
        )
        if res.get("zip_bytes") is not None:
            content = bytes(res["zip_bytes"])
        elif res.get("download_url"):
            import httpx

            async with httpx.AsyncClient(timeout=600.0) as http:
                resp = await http.get(res["download_url"])
                resp.raise_for_status()
                content = resp.content
        else:
            raise RuntimeError(
                f"trainer {self.name!r} returned no package (expected "
                "'zip_bytes' or 'download_url')"
            )
        out = training.export_dir(session_id, export_id)
        out.mkdir(parents=True)  # raises if it exists: never share a folder
        pkg = out / "package"
        pkg.mkdir()
        zpath = out / f"{_safe_name(request.get('name') or self.name)}.zip"
        zpath.write_bytes(content)
        with zipfile.ZipFile(io.BytesIO(content)) as zf:
            for member in zf.namelist():
                target = (pkg / member).resolve()
                if not str(target).startswith(str(pkg.resolve()) + os.sep):
                    raise RuntimeError(
                        f"trainer {self.name!r} package has an unsafe path {member!r}"
                    )
            zf.extractall(pkg)
            files = [n for n in zf.namelist() if not n.endswith("/")]
        return {
            "package_dir": str(pkg),
            "zip": str(zpath),
            "zip_size": len(content),
            "files": files,
        }


def _safe_name(name: str) -> str:
    return re.sub(r"[^\w.-]", "_", str(name))[:80] or "package"


def _json_safe(value: Any) -> Any:
    """Params cross the RPC boundary; tuples become lists, the rest as-is."""
    return json.loads(json.dumps(value, default=str))


# ── the registry ──────────────────────────────────────────────────────────────


class TrainerRegistry:
    """Every trainer this deployment knows, and which of them may train."""

    def __init__(
        self,
        trainers: Iterable[Trainer],
        allowlist: Optional[FrozenSet[str]] = frozenset(BUILTIN_NAMES),
        *,
        allowlist_raw: Optional[str] = None,
    ) -> None:
        self._trainers: Dict[str, Trainer] = {}
        self._by_model_type: Dict[str, str] = {}
        for t in trainers:
            if t.name in self._trainers:
                raise TrainerConfigError(f"trainer {t.name!r} registered twice")
            for m in t.spec.model_types:
                if m in self._by_model_type:
                    raise TrainerConfigError(
                        f"model type {m!r} claimed by both {self._by_model_type[m]!r} "
                        f"and {t.name!r}"
                    )
                self._by_model_type[m] = t.name
            self._trainers[t.name] = t
        unknown = sorted(set(allowlist or ()) - set(self._trainers))
        if unknown:
            # A typo here would otherwise leave the intended trainer refused
            # with nothing saying why, so it fails as loudly as a bad
            # MODEL_FINETUNE_TRAINERS does.
            raise TrainerConfigError(
                f"{ENV_ALLOWLIST} names {unknown}, which no registered trainer "
                f"is called (registered: {', '.join(self._trainers)})"
            )
        self._allowlist = allowlist
        # What the allow-list was built from, so a refusal quotes the setting
        # that actually decided it.
        self._allowlist_raw = allowlist_raw

    def trainers(self) -> List[Trainer]:
        return list(self._trainers.values())

    def names(self) -> List[str]:
        return list(self._trainers)

    def get(self, name: str) -> Optional[Trainer]:
        return self._trainers.get(name)

    def model_types(self) -> List[str]:
        return list(self._by_model_type)

    def for_model_type(self, model_type: Optional[str]) -> Trainer:
        if model_type is None:
            return self._trainers[DEFAULT_TRAINER]
        name = self._by_model_type.get(model_type)
        if name is None:
            raise UnknownModelType(
                f"no registered trainer owns model_type {model_type!r}; known model "
                f"types: {', '.join(self._by_model_type)}"
            )
        return self._trainers[name]

    def for_name(self, name: str) -> Trainer:
        t = self._trainers.get(name)
        if t is None:
            raise UnknownModelType(
                f"trainer {name!r} is not registered on this deployment "
                f"(registered: {', '.join(self._trainers)})"
            )
        return t

    def is_allowed(self, name: str) -> bool:
        return self._allowlist is None or name in self._allowlist

    def refusal(self, name: str) -> Optional[str]:
        if self.is_allowed(name):
            return None
        listed = self._allowlist_raw
        shown = (
            repr(listed)
            if listed is not None
            else f"unset (built-ins only: {','.join(BUILTIN_NAMES)})"
        )
        return (
            f"trainer {name!r} is not allow-listed on this deployment, so it may "
            f"not train here ({ENV_ALLOWLIST} is {shown}). Add {name!r} to "
            f"{ENV_ALLOWLIST} to offer it."
        )

    def require_allowed(self, name: str) -> None:
        msg = self.refusal(name)
        if msg is not None:
            raise TrainerNotAllowed(msg)


def build_registry(
    *,
    handles: Mapping[str, Any],
    enabled: Iterable[str],
    server: Callable[[], Any] = lambda: None,
    environ: Optional[Mapping[str, str]] = None,
) -> TrainerRegistry:
    """The registry for one app instance.

    *handles* maps each built-in name to its composed runtime handle (None when
    the built-in is not composed); *enabled* is the set the deployment composes.
    External trainers and the allow-list come from the environment, read on
    every build so a test or a redeploy changes them without a code edit.
    """
    env = os.environ if environ is None else environ
    enabled = set(enabled)
    trainers: List[Trainer] = [
        BuiltinTrainer(
            spec, handles.get(spec.runtime_name), enabled=spec.runtime_name in enabled
        )
        for spec in BUILTINS
    ]
    trainers += [
        RemoteTrainer(spec, server) for spec in parse_external(env.get(ENV_TRAINERS))
    ]
    raw = env.get(ENV_ALLOWLIST)
    return TrainerRegistry(trainers, parse_allowlist(raw), allowlist_raw=raw)


def validate_config(environ: Mapping[str, str]) -> None:
    """Fail on a malformed MODEL_FINETUNE_TRAINERS or an allow-list naming a
    trainer that is not registered. Called at import, so the deployment fails
    rather than offering the wrong set."""
    build_registry(handles={}, enabled=(), environ=environ)
