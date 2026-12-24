"""How the memory of a SLURM job is divided between Ray and the rest.

Left to itself, Ray looks at the whole machine, of which a job has only a part. It
then books more memory for replicas than the job may use, and plans up to 200 GB of
shared memory for objects. Shared memory counts against the job's limit. When it
fills up, the kernel ends one process after another, and that frees nothing as long
as the owner of the objects lives. With a size that fits, Ray writes the surplus to
disk instead.
"""

from typing import Tuple

# Ray's own share for replicas. The object store gets less than Ray would give it,
# since a job is small and Ray's own processes need room too: about 5 GB on a head.
REPLICA_SHARE = 0.7
OBJECT_STORE_SHARE = 0.1


# Ray refuses to start with less than 75 MiB.
OBJECT_STORE_MINIMUM = 80 * 1024**2


def ray_memory_of_job(job_bytes: int, replica_bytes: int = 0) -> Tuple[int, int]:
    """The bytes for replicas and for the object store in a job of this size.

    ``replica_bytes`` is what the replica needs that the job is for. If that is more
    than the usual share, it still gets it, or it would never be placed: first from
    what is kept for Ray's own processes, then from the object store.
    """
    replicas = max(int(job_bytes * REPLICA_SHARE), int(replica_bytes))
    object_store = min(int(job_bytes * OBJECT_STORE_SHARE), job_bytes - replicas)
    return replicas, max(object_store, OBJECT_STORE_MINIMUM)
