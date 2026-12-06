"""Whether this deployment may TRAIN, independently of whether it may SERVE.

A site that should only serve models (inference, embeddings, automatic
segmentation) sets this switch off. The GPU runtimes stay deployed and keep
answering; only starting a fine-tuning run is refused.

This is a different layer from ``MODEL_FINETUNE_BACKENDS``. That one decides
which backend RUNTIMES are composed at all, so leaving a backend out removes
its serving and its training together. This switch leaves every composed
runtime up and refuses training on all of them.

Two places can turn training off, and EITHER one is enough:

``MODEL_FINETUNE_TRAINING`` (environment variable, per worker)
    ``enabled`` (the default when unset or empty) or ``disabled``; the
    spellings ``true/false``, ``1/0``, ``yes/no`` and ``on/off`` are accepted
    too. Anything else is a configuration error and fails the deployment
    loudly rather than guessing, because guessing "enabled" would let a
    serve-only site train on a typo. Set it in the worker image or container
    environment, or pass it to every deployment of the app with
    ``application_env_vars={"*": {"MODEL_FINETUNE_TRAINING": "disabled"}}``.

``training_enabled`` (deploy-time argument, per application)
    ``application_kwargs={"EntryApp": {"training_enabled": False}}``. ``None``
    (the default) defers to the environment variable.

The two are combined so that OFF WINS: a deployment trains only when neither
says it must not. A per-application ``training_enabled=True`` therefore cannot
re-enable training on a worker whose environment disables it, which is what a
site operator who marked the worker serve-only would expect.

Pure standard library on purpose: the CPU entry and both GPU runtimes import
it, and those run in three different Python environments.
"""

import os
from typing import Optional

ENV_VAR = "MODEL_FINETUNE_TRAINING"
APP_KWARG = "training_enabled"

_ON = {"enabled", "enable", "true", "1", "yes", "on"}
_OFF = {"disabled", "disable", "false", "0", "no", "off"}


class TrainingDisabled(PermissionError):
    """Training was refused because the training switch is off here."""


def parse_env(raw: Optional[str]) -> bool:
    """``True`` when the environment value allows training. Unset/empty → True."""
    if raw is None or not raw.strip():
        return True
    value = raw.strip().lower()
    if value in _ON:
        return True
    if value in _OFF:
        return False
    raise ValueError(
        f"{ENV_VAR}={raw!r} is not a recognised value; use 'enabled' or "
        "'disabled' (unset means enabled)."
    )


def env_allows_training() -> bool:
    return parse_env(os.getenv(ENV_VAR))


def refusal_reason(env_allows: bool, app_setting: Optional[bool]) -> Optional[str]:
    """Why training is off, naming the setting that turned it off, or ``None``
    when training is allowed."""
    off = []
    if not env_allows:
        off.append(f"the worker environment sets {ENV_VAR}={os.getenv(ENV_VAR)!r}")
    if app_setting is False:
        off.append(f"this application was deployed with {APP_KWARG}=False")
    if not off:
        return None
    return (
        "Training is disabled on this worker ("
        + " and ".join(off)
        + "); it serves models only. Inference, embeddings and automatic "
        "segmentation remain available. To train, use a worker that allows it, "
        f"or redeploy with {ENV_VAR} unset or 'enabled' and without "
        f"{APP_KWARG}=False."
    )


def check(env_allows: bool, app_setting: Optional[bool]) -> None:
    """Raise :class:`TrainingDisabled` when training is off."""
    reason = refusal_reason(env_allows, app_setting)
    if reason is not None:
        raise TrainingDisabled(reason)
