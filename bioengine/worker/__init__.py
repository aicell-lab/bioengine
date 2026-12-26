from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .worker import BioEngineWorker


def __getattr__(name: str) -> Any:
    """Load the worker on first use, so that ``private_start`` can run before it."""
    if name == "BioEngineWorker":
        from .worker import BioEngineWorker

        return BioEngineWorker
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
