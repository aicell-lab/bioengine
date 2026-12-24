"""Which worker looks after an application, when two of them share a Ray cluster.

While a worker is replaced, the old and the new one run side by side. Each used to delete
the version that the other had deployed. Now a worker writes a claim before it deploys or
stops an application, and leaves an application alone that another living worker claimed
later.

Claims are kept in the key-value store of the Ray head. It does not depend on the version
of a worker, unlike the proxy actor. A claim has a number, and only one worker can create
a given number, so their order does not depend on any clock.
"""

import asyncio
import json
import logging
import math
import time
import uuid
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from ray.experimental import internal_kv

_NAMESPACE = b"bioengine-app-claims"

# A worker writes a sign of life in each turn of its monitor. After an error the turns are
# up to 60 s apart, so one that is silent for twice as long is gone.
WORKER_SILENT_AFTER_S = 120.0
# A worker that crashed is usually started again and claims its applications anew. For so
# long, what it has deployed is left running, if it works.
KEEP_VERSION_FOR_S = 600.0
# The store answers within milliseconds. A Ray that does not answer must not stop repairs.
_STORE_TIMEOUT_S = 5.0


class AppClaims:
    """The claims of one worker process.

    Nothing here raises. If the store does not answer, no claim is known, and the worker
    does what it would do if it were alone.
    """

    def __init__(self, logger: logging.Logger):
        self.logger = logger
        # Beside the client id, which a worker that is started again may keep.
        self.instance = uuid.uuid4().hex
        self.workspace = ""
        self.client_id = ""
        self._beats = 0
        # The claims that a former process under this client id has left.
        self._former_claims: Optional[Set[bytes]] = None
        self._store_failing = False
        # instance -> (its last sign of life, when this worker first saw that one)
        self._seen: Dict[str, Tuple[Optional[bytes], float]] = {}

    def _prefix(self, application_id: str) -> bytes:
        return f"claim/{json.dumps([self.workspace, application_id])}/".encode()

    async def _store(self, function: Callable, *args) -> Tuple[bool, Any]:
        """Run a blocking call to the store. Returns whether it worked, and its result."""
        try:
            async with asyncio.timeout(_STORE_TIMEOUT_S):
                result = await asyncio.to_thread(function, *args)
        except Exception as e:
            log = self.logger.debug if self._store_failing else self.logger.warning
            log(
                "The claims of the workers on this Ray cluster cannot be read or "
                f"written: {e!r}. This worker goes on as if it were the only one."
            )
            self._store_failing = True
            return False, None
        self._store_failing = False
        return True, result

    async def beat(self) -> None:
        """Give a sign of life."""
        await self._note_former_claims()
        self._beats += 1
        await self._store(self._put_beat, str(self._beats).encode())

    def _put_beat(self, beat: bytes) -> None:
        internal_kv._internal_kv_put(
            f"alive/{self.instance}".encode(), beat, namespace=_NAMESPACE
        )

    async def leave(self) -> None:
        """Say that this worker ends, so that nobody has to wait for its silence."""
        await self._store(self._forget, self.instance)

    def _forget(self, instance: str) -> None:
        internal_kv._internal_kv_del(f"alive/{instance}".encode(), namespace=_NAMESPACE)

    async def claim(
        self, application_id: str, action: str, version: str = "", artifact_id: str = ""
    ) -> None:
        """Claim an application, just before it is deployed or stopped here.

        Args:
            action: "deploy" or "stop"
        """
        await self.beat()
        value = {
            "instance": self.instance,
            "client_id": self.client_id,
            "action": action,
            "version": version,
            "artifact_id": artifact_id,
        }
        await self._store(
            self._put_claim, self._prefix(application_id), json.dumps(value).encode()
        )

    def _put_claim(self, prefix: bytes, value: bytes) -> None:
        old = self._claims(prefix)
        number = int(old[-1][len(prefix) :]) + 1 if old else 1
        # True means that the key existed: another worker has just taken this number.
        while internal_kv._internal_kv_put(
            prefix + b"%012d" % number, value, overwrite=False, namespace=_NAMESPACE
        ):
            number += 1
        for key in old:
            internal_kv._internal_kv_del(key, namespace=_NAMESPACE)

    @staticmethod
    def _claims(prefix: bytes) -> List[bytes]:
        return sorted(internal_kv._internal_kv_list(prefix, namespace=_NAMESPACE))

    async def of_another_worker(self, application_id: str) -> Optional[Dict[str, Any]]:
        """The last claim, if another worker made it. None if not, or if unknown.

        Returns what it claimed, and in ``silent_for`` the seconds since its last sign of
        life. That is ``inf`` for a worker that has said that it ends. ``former`` marks
        the claim that an earlier process under this client id has left.
        """
        await self._note_former_claims()
        worked, claim = await self._store(
            self._last_claim, self._prefix(application_id)
        )
        if not worked or claim is None or claim["instance"] == self.instance:
            return None
        worked, beat = await self._store(self._last_beat, claim["instance"])
        if not worked:
            return None
        claim["silent_for"] = self._silent_for(claim["instance"], beat)
        return claim

    async def _note_former_claims(self) -> None:
        """Before the first look or claim, since a later one is from a living process."""
        if self._former_claims is None:
            _, former = await self._store(self._claims_of_this_client)
            self._former_claims = former or set()

    def _claims_of_this_client(self) -> Set[bytes]:
        return {
            key
            for key in self._claims(b"claim/")
            if json.loads(
                internal_kv._internal_kv_get(key, namespace=_NAMESPACE) or b"{}"
            ).get("client_id")
            == self.client_id
        }

    def _last_claim(self, prefix: bytes) -> Optional[Dict[str, Any]]:
        keys = self._claims(prefix)
        value = keys and internal_kv._internal_kv_get(keys[-1], namespace=_NAMESPACE)
        if not value:
            return None
        return {**json.loads(value), "former": keys[-1] in self._former_claims}

    @staticmethod
    def _last_beat(instance: str) -> Optional[bytes]:
        return internal_kv._internal_kv_get(
            f"alive/{instance}".encode(), namespace=_NAMESPACE
        )

    def _silent_for(self, instance: str, beat: Optional[bytes]) -> float:
        if beat is None:
            return math.inf
        now = time.monotonic()
        last, since = self._seen.get(instance, (None, now))
        if beat != last:
            since = now
        self._seen[instance] = (beat, since)
        return now - since
