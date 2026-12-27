"""Where the ``bioengine`` command starts. Needs nothing but the standard library."""

import sys

_INSTALL = (
    'pip install "bioengine[cli] @ git+https://github.com/aicell-lab/bioengine.git"'
)


def main() -> None:
    try:
        from bioengine.cli.cli import main as command_line
    except ModuleNotFoundError as e:
        if (e.name or "").split(".")[0] == "bioengine":
            raise
        sys.exit(
            f"Error: the bioengine command needs the package '{e.name}', which is not "
            f"installed.\nHint:  {_INSTALL}"
        )
    command_line()
