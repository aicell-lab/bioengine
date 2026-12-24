"""Whether a pinned application that runs already is the one a starting worker would deploy.

A worker that starts deploys its pinned applications. Most of them run already, with the
same version, settings and framework, and deploying them again would only interrupt them
and end the jobs that run there. So each deployment stores what it was made of, and the
next worker compares.

What is not known counts as changed. A needless deployment is a short interruption, but
an application that is left alone by mistake runs something else than its pin says.
"""

import base64
import hashlib
import json
import re
import time
from typing import Any, Dict, Optional, Tuple

import ray

from bioengine import __version__
from bioengine.utils import is_secret_env_var

# For the tokens of an application, and for that of its proxy, which the worker renews.
TOKEN_RENEW_AFTER_FRACTION = 2 / 3


# Beside the names with an underscore in front, which BioEngine keeps secret itself.
_SECRET_NAME = re.compile(r"(token|key|password|secret|credential)s?(_|$)", re.I)


def _holds_secret(settings: Any, name: str = "") -> bool:
    if isinstance(settings, dict):
        return any(_holds_secret(value, str(key)) for key, value in settings.items())
    if isinstance(settings, (list, tuple)):
        return any(_holds_secret(value, name) for value in settings)
    return bool(_SECRET_NAME.search(name)) or is_secret_env_var(name, settings)


def settings_fingerprint(**settings: Any) -> Optional[str]:
    """A hash of the settings, or None if they cannot be compared.

    That is the case if one of them may be a secret: a change could not be seen without
    storing something from which the secret can be guessed.
    """
    if _holds_secret(settings):
        return None
    try:
        text = json.dumps(settings, sort_keys=True)
    except (TypeError, ValueError):
        return None
    return hashlib.sha256(text.encode()).hexdigest()


def framework_id(package_uri: str) -> str:
    """What the application gets from the worker: BioEngine's code and Ray.

    The version is part of it although the URI is a hash of the code, because replicas
    fetch their secrets from an actor that is named after the version.
    """
    return f"{__version__} {package_uri} ray-{ray.__version__}"


def token_dates(token: Optional[str]) -> Optional[Tuple[float, float]]:
    """When a token was issued and when it ends, read without checking its signature."""
    try:
        payload = token.split(".")[1]
        claims = json.loads(
            base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4))
        )
        return float(claims["iat"]), float(claims["exp"])
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        return None


def token_renewal_is_due(dates: Any, now: Optional[float] = None) -> bool:
    """Whether two thirds of the life of a token are over. True if it is not known."""
    try:
        issued, ends = dates
        return (time.time() if now is None else now) >= issued + (
            ends - issued
        ) * TOKEN_RENEW_AFTER_FRACTION
    except (TypeError, ValueError):
        return True


def what_changed(running: Dict[str, Any], wanted: Dict[str, Any]) -> Optional[str]:
    """The first reason to deploy again, None if there is none.

    Args:
        running: What was stored with the application that runs
        wanted: The metadata of the application this worker has built
    """
    for key, name in (
        ("artifact_id", "artifact"),
        ("version", "version"),
        ("source_signature", "source"),
        ("framework_id", "BioEngine or Ray version"),
        ("settings_fingerprint", "settings"),
    ):
        old, new = running.get(key), wanted.get(key)
        if old is None or new is None:
            return f"it cannot be compared in its {name}"
        if old != new:
            return f"it differs in its {name}"
    if token_renewal_is_due(running.get("token_dates")):
        return "its token has to be renewed"
    return None
