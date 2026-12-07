import argparse
import asyncio
import importlib.metadata
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional

# Running a script puts the SCRIPT'S directory on sys.path, not the caller's cwd, so `bioengine`
# is unimportable from a plain `python3 scripts/upload_app.py` even in a perfectly good checkout.
# Appended, not inserted, so an installed bioengine still wins over this checkout.
_CHECKOUT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(_CHECKOUT_ROOT))

from hypha_rpc import connect_to_server, login

import bioengine
from bioengine.utils import (
    create_application_from_files,
    create_file_list_from_directory,
    create_logger,
)

# Which `bioengine` assembles the upload is a SECURITY property, not a convenience.
#
# The append above is deliberate and tested: an installed copy wins, so that someone who
# ran `pip install "bioengine[cli]"` gets the package they installed. The cost was never
# priced. The code that decides which files leave the machine lives in that package, so an
# older installed copy silently un-applies every exclusion added since it was built --
# including the one that keeps `.git/config` and `.env` out of an immutable artifact
# version. Measured on a development machine 2026-12-07: a system-wide bioengine 0.16.1 won
# over the checkout, and its packer had no exclusions of any kind, so an upload published a
# directory of stale bytecode into a version that can never be edited or removed.
#
# Nothing in the output said which copy did it. That is the part that makes it dangerous
# rather than merely wrong: the protection is visible in the source and absent at run time.
#
# So the ordering is left alone and the mismatch is REFUSED instead. Reordering to `insert`
# would fix this case by breaking the installed-CLI case; refusing fixes both, because the
# installed-CLI user has no checkout beside the script and never reaches this branch.


def _assert_packer_is_this_checkout() -> str:
    """Refuse to upload with a `bioengine` that is not the one beside this script.

    Returns a one-line description of the packer for the run log. Fails CLOSED:
    if the location cannot be determined at all, that is a refusal too, because
    "I could not tell which code will decide what to publish" is not a pass.
    """
    module_file = getattr(bioengine, "__file__", None)
    try:
        version = importlib.metadata.version("bioengine")
    except Exception:
        version = getattr(bioengine, "__version__", "unknown")

    if not module_file:
        raise SystemExit(
            "Refusing to upload: cannot tell which `bioengine` would assemble the "
            "file list (the imported module reports no location). The packer decides "
            "which files leave this machine and a committed artifact version is "
            "immutable, so this is not a check worth skipping."
        )

    resolved = Path(module_file).resolve()
    expected = (_CHECKOUT_ROOT / "bioengine" / "__init__.py").resolve()
    if resolved != expected:
        raise SystemExit(
            f"Refusing to upload: the imported `bioengine` is not this checkout's.\n"
            f"  would pack with : {resolved}  (version {version})\n"
            f"  expected        : {expected}\n"
            f"An older installed copy silently loses the exclusions that keep .git, "
            f".env and stray bytecode out of a published version, and a committed "
            f"artifact version can never be edited or removed.\n"
            f"Fix it with either:\n"
            f"  PYTHONPATH={_CHECKOUT_ROOT} python {Path(__file__).name} ...\n"
            f"  pip install -e {_CHECKOUT_ROOT}   # in the environment you are using"
        )
    return f"{resolved} (version {version})"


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

    # Clause 1: refuse BEFORE connecting or reading anything, so a wrong packer costs
    # nothing and cannot half-upload.
    packer = _assert_packer_is_this_checkout()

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
        # Clause 2: say WHICH bioengine is about to decide what leaves this machine,
        # before it does, so a future reader of this log can tell the two cases apart.
        logger.info(f"Packing files with bioengine at {packer}")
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
