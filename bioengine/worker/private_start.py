"""The worker keeps its credentials to itself.

``python -m bioengine.worker`` calls ``take_credentials`` first. If the worker was
given credentials by its environment or its arguments, the process starts itself once
more without them and receives them from its predecessor. It keeps its process id, so
signals, exit codes and restart policies work as before. Everything the worker starts
afterwards, Ray included, therefore starts without the worker's credentials. An app
gets a token only from the ``hypha_token`` it is deployed with.

Imports nothing heavy, because it runs before the worker is loaded.
"""

import contextlib
import ctypes
import hashlib
import json
import os
import re
import sys
import tempfile
from typing import Any, Dict, Iterator, List, Optional, Set

from bioengine.utils.redaction import SECRET_ENV_VAR_PREFIX, is_secret_env_var

_HANDOVER_FD = "BIOENGINE_CREDENTIALS_FD"
_TOKEN_VARIABLES = ("HYPHA_TOKEN", "BIOENGINE_TOKEN")
_REFERENCE = re.compile(r"\$(?:\{(\w+)\}|(\w+))")
_PR_SET_DUMPABLE = 4

_environment_token_hash: Optional[str] = None


class Credentials:
    """The arguments as they were typed, and the variables taken out of the environment."""

    def __init__(self, args: List[str], variables: Dict[str, str]):
        self.args = args
        self._variables = variables

    @contextlib.contextmanager
    def in_environment(self) -> Iterator[None]:
        """Put the variables back while the options that refer to them are read."""
        os.environ.update(self._variables)
        try:
            yield
        finally:
            for name in self._variables:
                os.environ.pop(name, None)


def _hash(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def is_environment_token(token: Optional[str]) -> bool:
    """Whether ``token`` is the value the worker found in ``HYPHA_TOKEN``."""
    if not token:
        return False
    return (
        token == os.environ.get("HYPHA_TOKEN")
        or _hash(token) == _environment_token_hash
    )


def _startup_applications(args: List[str]) -> Iterator[Any]:
    """The JSON objects among the arguments. Only ``--startup-applications`` takes any."""
    for arg in args:
        text = arg.partition("=")[2] if arg.startswith("--") else arg
        if text.lstrip().startswith("{"):
            with contextlib.suppress(json.JSONDecodeError):
                yield json.loads(text)


def _secret_references(value: Any, secret: bool = False) -> Set[str]:
    """Names of the variables that a startup application uses for a secret."""
    if isinstance(value, dict):
        return set().union(
            *(
                _secret_references(
                    v,
                    secret or k == "hypha_token" or k.startswith(SECRET_ENV_VAR_PREFIX),
                )
                for k, v in value.items()
            )
        )
    if isinstance(value, list):
        return set().union(*(_secret_references(v, secret) for v in value))
    if not isinstance(value, str):
        return set()
    names = {a or b for a, b in _REFERENCE.findall(value)}
    return {n for n in names if secret or is_secret_env_var(n, os.environ.get(n))}


def _without_credentials(args: List[str]) -> List[str]:
    """The arguments without the value of ``--token`` and without startup applications."""
    kept: List[str] = []
    skip = False
    for arg in args:
        name, separator, value = arg.partition("=")
        if skip:
            skip = False
        elif arg == "--token":
            skip = True
        elif name == "--token" and separator:
            pass
        elif arg.startswith("--") and value.lstrip().startswith("{"):
            kept.append(f"{name}={{...}}")
        else:
            kept.append("{...}" if arg.lstrip().startswith("{") else arg)
    return kept


def _start_again(args: List[str], variables: Dict[str, str]) -> None:
    """Replace this process by one that has the credentials only in its memory."""
    data = json.dumps({"args": args, "variables": variables}).encode()
    if hasattr(os, "memfd_create"):
        fd = os.memfd_create("bioengine")
    else:
        with tempfile.TemporaryFile() as file:
            fd = os.dup(file.fileno())
    with os.fdopen(os.dup(fd), "wb") as file:
        file.write(data)
    os.lseek(fd, 0, os.SEEK_SET)
    os.set_inheritable(fd, True)

    environment = {k: v for k, v in os.environ.items() if k not in variables}
    environment[_HANDOVER_FD] = str(fd)
    interpreter_args = sys.orig_argv[1 : len(sys.orig_argv) - len(args)]
    sys.stdout.flush()
    sys.stderr.flush()
    os.execve(
        sys.executable,
        [sys.executable, *interpreter_args, *_without_credentials(args)],
        environment,
    )


def _close_process() -> None:
    """Ask Linux to keep other processes of this user out of this one."""
    if not sys.platform.startswith("linux"):
        return
    if ctypes.CDLL(None, use_errno=True).prctl(_PR_SET_DUMPABLE, 0, 0, 0, 0) != 0:
        print(
            "WARNING: the worker could not close its process to others: "
            f"{os.strerror(ctypes.get_errno())}",
            file=sys.stderr,
        )


def take_credentials() -> Credentials:
    """Take the credentials out of the environment and the arguments of this process.

    Returns in the process that goes on to be the worker, and before anything else of
    the worker has started.
    """
    global _environment_token_hash

    handover = os.environ.pop(_HANDOVER_FD, None)
    if handover is not None:
        _close_process()
        with os.fdopen(int(handover), "rb") as file:
            data = json.loads(file.read())
        token = data["variables"].get("HYPHA_TOKEN")
        _environment_token_hash = _hash(token) if token else None
        return Credentials(data["args"], data["variables"])

    args = sys.argv[1:]
    names = set(_TOKEN_VARIABLES).union(
        *(_secret_references(app) for app in _startup_applications(args))
    )
    variables = {n: os.environ[n] for n in names if n in os.environ}
    if variables or _without_credentials(args) != args:
        _start_again(args, variables)
    _close_process()
    return Credentials(args, {})
