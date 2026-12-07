import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional

# Running a script puts the SCRIPT'S directory on sys.path, not the caller's cwd, so `bioengine`
# is unimportable from a plain `python3 scripts/upload_app.py` even in a perfectly good checkout.
# Appended, not inserted, so an installed bioengine still wins over this checkout.
sys.path.append(str(Path(__file__).resolve().parent.parent))

from hypha_rpc import connect_to_server, login

import bioengine
from bioengine.utils import (
    create_application_from_files,
    create_file_list_from_directory,
    create_logger,
)

_REPO_ROOT = Path(__file__).resolve().parent.parent


def describe_packer() -> str:
    """One line naming the `bioengine` that will assemble the upload.

    Printed on EVERY run, success or refusal. Without it the two cases below are
    indistinguishable in a log: the exclusions live in this repository, so when a
    different copy does the packing the protection is present in the source and
    absent at run time, and nothing in the output says so.
    """
    return (
        f"packer: bioengine {getattr(bioengine, '__version__', '?')} "
        f"from {getattr(bioengine, '__file__', '?')}"
    )


def assert_packer_is_this_checkout() -> None:
    """Refuse to upload when the imported `bioengine` is not this checkout's.

    WHY REFUSE RATHER THAN REORDER THE IMPORT. The append above is deliberate and
    tested: an installed `bioengine` is meant to win, so that `pip install
    "bioengine[cli]"` gives you the package you installed. Reordering it to an
    insert would overturn that decision to fix a different problem. This check
    leaves the import order exactly as it is and refuses afterwards.

    WHY REFUSING IS SAFE FOR THE INSTALLED-ONLY USER. They do not run this file —
    it only exists inside a checkout. They use the `bioengine` CLI, which is
    unaffected.

    WHY IT FAILS CLOSED. The exclusions that keep `.git`, `.env` and bytecode out
    of an immutable artifact version live in this checkout's packer. An older
    installed copy may not have them at all, and a published version can never be
    edited or removed — so the cost of wrongly refusing is a re-run, and the cost
    of wrongly proceeding is permanent.
    """
    # The RAW STRING is tested before `Path` touches it. `Path("").resolve()`
    # is the current directory and a `Path` is always truthy, so a check written
    # as `if not Path(...)` can never fire -- and with no `__file__` the guard
    # would then compare the CWD, which from inside the checkout PASSES. That
    # is a fail-OPEN branch in the one place that must fail closed.
    module_file = getattr(bioengine, "__file__", None)
    if not module_file:
        raise SystemExit(
            "Refusing to upload: cannot tell which `bioengine` was imported "
            "(no __file__), so cannot confirm the packer excludes .git/.env.\n"
            f"  {describe_packer()}"
        )
    # EXACT FILE IDENTITY, not "somewhere under the repository root". Asking
    # whether the module is under `_REPO_ROOT` accepts a stale copy installed
    # INSIDE the checkout -- and `.venv/lib/python3.*/site-packages/bioengine/`
    # is exactly that: uv's default layout, git-ignored here, so the normal case
    # rather than a contrived one. Measured: 0.16.1 unpacked there passed the
    # `relative_to` form of this guard and went on to connect. A nested
    # worktree's `bioengine/` would have been accepted for the same reason.
    packer = Path(module_file).resolve()
    expected = (_REPO_ROOT / "bioengine" / "__init__.py").resolve()
    if packer != expected:
        raise SystemExit(
            "Refusing to upload: the imported `bioengine` is NOT this checkout's, "
            "so the file-exclusion rules in this repository are not the ones that "
            "would pack the upload. A published artifact version is immutable, so "
            "a `.git`, `.env` or stale bytecode swept in now could never be "
            "removed.\n"
            f"  {describe_packer()}\n"
            f"  this checkout: {_REPO_ROOT}\n"
            f"  expected the packer at: {expected}\n"
            "Re-run with this checkout first on the import path:\n"
            f"  PYTHONPATH={_REPO_ROOT} python scripts/upload_app.py ...\n"
            "or upgrade/remove the older `bioengine` installed in the environment "
            "you are running from."
        )


async def upload_app(
    directory: str,
    server_url: str,
    workspace: str = None,
    token: str = None,
    worker_service_id: str = None,
    permissions: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Creates or updates a BioEngine application artifact in the Hypha artifact manager.

    Args:
        directory: Path to the artifact directory
        server_url: URL of the Hypha server
        workspace: Hypha workspace to connect to
        token: Authentication token for Hypha server
        worker_service_id: Optional worker service ID to use creating/updating the artifact
        permissions: Optional permissions to set on the artifact

    Returns:
        str: ID of the created artifact

    Raises:
        Exception: If any step in the process fails
    """
    logger = create_logger("ArtifactManager")

    # Connect to Hypha and get artifact manager
    token = token or os.environ.get("HYPHA_TOKEN")
    if not token:
        token = await login({"server_url": server_url})
    server = await connect_to_server(
        {
            "server_url": server_url,
            "workspace": workspace,
            "token": token,
        }
    )
    workspace = server.config.workspace
    user_id = server.config.user["id"]

    logger.info(
        f"Connected to workspace {workspace} as user {user_id} (client {server.config.client_id})"
    )

    artifact_manager = await server.get_service("public/artifact-manager")
    logger.info("Connected to artifact manager")

    # Create file list from directory
    try:
        files = create_file_list_from_directory(
            directory_path=directory,
        )
        logger.info(f"Created file list with {len(files)} files")
    except Exception as e:
        logger.error(f"Failed to create file list from directory: {e}")
        raise

    if worker_service_id is not None:
        logger.info(f"Using worker service ID: {worker_service_id}")
        try:
            bioengine_service = await server.get_service(worker_service_id)
        except KeyError:
            logger.error(f"Worker service {worker_service_id} not found")
            raise
        except Exception as e:
            logger.error(f"Failed to get worker service {worker_service_id}: {e}")
            raise

        # Create or update the artifact using the bioengine service
        try:
            artifact_id = await bioengine_service.upload_app(files=files)
            logger.info(
                f"Successfully created/updated application artifact '{artifact_id}'."
            )
            return artifact_id
        except Exception as e:
            logger.error(f"Failed to create/update artifact: {e}")
            raise

    else:
        # Create or update the artifact using the utility function
        try:
            create_kwargs = {
                "artifact_manager": artifact_manager,
                "files": files,
                "workspace": workspace,
                "user_id": user_id,
                "logger": logger,
            }
            if permissions is not None:
                create_kwargs["permissions"] = permissions

            try:
                artifact_id = await create_application_from_files(**create_kwargs)
            except TypeError as e:
                if "permissions" in str(e):
                    create_kwargs.pop("permissions", None)
                    artifact_id = await create_application_from_files(**create_kwargs)
                else:
                    raise
            return artifact_id
        except Exception as e:
            logger.error(f"Failed to create/update artifact: {e}")
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Create or update a deployment artifact",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "-d",
        "--directory",
        type=Path,
        required=True,
        help="Path to the deployment directory",
    )
    parser.add_argument(
        "--server-url",
        default="https://hypha.aicell.io",
        type=str,
        help="URL of the Hypha server",
    )
    parser.add_argument(
        "--workspace",
        type=str,
        help="Hypha workspace to connect to",
    )
    parser.add_argument(
        "--token",
        type=str,
        help="Authentication token for Hypha server",
    )
    parser.add_argument(
        "--worker-service-id",
        type=str,
        help="Optional worker service ID to use creating/updating the artifact",
    )
    parser.add_argument(
        "--public",
        action="store_true",
        help="Make the artifact publicly matching",
    )
    parser.add_argument(
        "--permissions",
        type=str,
        help="JSON string of permissions to set on the artifact",
    )

    args = parser.parse_args()

    # Named on every run, and checked BEFORE anything is read or uploaded, so a
    # wrong-copy run cannot get as far as committing an immutable version.
    print(describe_packer())
    assert_packer_is_this_checkout()

    permissions = None
    if args.permissions:
        permissions = json.loads(args.permissions)
    elif args.public:
        permissions = {"*": "r"}

    asyncio.run(
        upload_app(
            directory=args.directory,
            server_url=args.server_url,
            workspace=args.workspace,
            token=args.token,
            worker_service_id=args.worker_service_id,
            permissions=permissions,
        )
    )
