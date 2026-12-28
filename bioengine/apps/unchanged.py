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
import hmac
import json
import re
import secrets
import time
from typing import Any, Dict, List, Optional, Tuple

import ray

from bioengine import __version__
from bioengine._app.mixin import OF_THE_FRAMEWORK
from bioengine.utils import is_secret_env_var

# For the tokens of an application, and for that of its proxy, which the worker renews.
TOKEN_RENEW_AFTER_FRACTION = 2 / 3

#: Life of the two tokens that the worker makes for each application and renews while it
#: runs: that of its proxy and that for its source. A worker may be down for a third of
#: it before the first one ends.
#: An open connection to Hypha does not need its token any more, only a new one does.
RENEWED_TOKEN_LIFE_S = 12 * 3600


# Beside the names with an underscore in front, which BioEngine keeps secret itself.
_SECRET_NAME = re.compile(r"(token|key|password|secret|credential)s?(_|$)", re.I)


def _holds_secret(settings: Any, name: str = "") -> bool:
    if _SECRET_NAME.search(name) or is_secret_env_var(name, settings):
        return True
    if isinstance(settings, dict):
        return any(_holds_secret(value, str(key)) for key, value in settings.items())
    if isinstance(settings, (list, tuple)):
        return any(_holds_secret(value, name) for value in settings)
    return False


def settings_fingerprint(
    application_env_vars: Dict[str, Dict[str, Any]], **settings: Any
) -> Optional[str]:
    """A hash of the settings, or None if they cannot be compared.

    Of a variable that may be a secret, only the name is in it: the secret could be
    guessed from a hash. Its value is compared by ``what_differs_in_the_secrets``. Any
    other setting that may be a secret cannot be compared.
    """
    if _holds_secret(settings):
        return None
    variables = {
        deployment: {
            name: {"secret": True} if _holds_secret(value, name) else str(value)
            for name, value in variables.items()
        }
        for deployment, variables in application_env_vars.items()
    }
    try:
        text = json.dumps([variables, settings], sort_keys=True)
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
    """When the Hypha token of an application has to be renewed, and when it ends.

    Only a new deployment can renew it. The tokens that the worker renews while the
    application runs do not count.

    Args:
        token: Its Hypha token, read without checking the signature

    Returns:
        None if the token does not say when it was issued and when it ends
    """
    try:
        payload = token.split(".")[1]
        claims = json.loads(
            base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4))
        )
        issued, ends = float(claims["iat"]), float(claims["exp"])
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        return None
    return issued + (ends - issued) * TOKEN_RENEW_AFTER_FRACTION, ends


def token_renewal_is_due(dates: Any, now: Optional[float] = None) -> bool:
    """Whether the tokens have to be renewed. True if that is not known."""
    try:
        renewal, _ = dates
        return (time.time() if now is None else now) >= renewal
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
        return "its tokens have to be renewed"
    return None


def secrets_of(app: Any, runs_as: str) -> Dict[str, str]:
    """The secret variables that the replicas of a build would have.

    Every replica gets those of all deployments. A Hypha token that the worker has made
    is not among them, since each worker makes a new one.
    """
    found = dict(app.replica_secret_env_vars)
    for name in OF_THE_FRAMEWORK:  # New with each build.
        found.pop(name, None)
    if runs_as == "worker":
        found.pop("HYPHA_TOKEN", None)
    for variables in app.metadata["application_env_vars"].values():
        for name, value in variables.items():
            if _holds_secret(value, name) and name in app.replica_env_vars:
                found.setdefault(name, app.replica_env_vars[name])
    return found


def what_differs_in_the_secrets(
    replicas: List[str], wanted: Dict[str, str]
) -> Optional[str]:
    """Ask running replicas whether they have these secrets. None if all of them do.

    A replica answers with an HMAC of a random number, for which its value is the key. So
    no value leaves it. It is the value that the replica started with, since the app may
    have removed the variable from its environment. A replica of an older version has not
    noted it and answers with what is there now. The question goes to its process and not
    through Ray Serve, where it would wait behind the jobs that run.

    Args:
        replicas: The names of their Ray actors
        wanted: The secret variables and their values
    """
    if not wanted:
        return None
    if not replicas:
        return "no replica runs that could compare its secrets"
    nonce = secrets.token_bytes(32)

    # Defined here, so that Ray sends its code and the cluster imports nothing for it.
    def ask(replicas, names, nonce):
        import ray

        def answer(replica, names, nonce):
            import hashlib
            import hmac
            import os
            import sys

            mixin = sys.modules.get("bioengine._app.mixin")
            now = {
                name: (
                    nonce,
                    hmac.new(
                        os.environ[name].encode(), nonce, hashlib.sha256
                    ).hexdigest(),
                )
                for name in names
                if name in os.environ
            }
            at_start = getattr(mixin, "ENVIRONMENT_AT_START", None) or now
            return {name: at_start[name] for name in names if name in at_start}

        actors = [ray.get_actor(name, namespace="serve") for name in replicas]
        return ray.get(
            [actor.__ray_call__.remote(answer, names, nonce) for actor in actors],
            timeout=10,
        )

    question = ray.remote(num_cpus=0, max_retries=0)(ask)
    answers = ray.get(question.remote(replicas, sorted(wanted), nonce), timeout=60)
    for name, value in sorted(wanted.items()):
        for answer in answers:
            number, mac = answer.get(name, (nonce, ""))
            right = hmac.new(value.encode(), number, hashlib.sha256).hexdigest()
            if not hmac.compare_digest(mac, right):
                return f"it differs in its variable {name}"
    return None
