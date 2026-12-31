"""``music``, or ``python -m music``: what is installed, where to read about
it, how to cite it, and who supports its development. ``music check`` says
whether sound files are what was asked for. ``music mcp`` starts the MCP
server, as ``music-mcp`` does: a client that takes its servers from the MCP
Registry runs the command that has the package's own name."""

from __future__ import annotations

import argparse
import sys
import textwrap
from collections.abc import Sequence
from importlib.metadata import PackageNotFoundError, metadata

from . import __credits__, __version__

#: The article the package implements, which CITATION.cff names as the
#: citation to give.
ARTICLE = ("Fabbri, R., Vieira da Silva Junior, V., Pessotti, A. C. S., "
           "Corrêa, D. C., & Oliveira Jr., O. N. (2017). Musical elements "
           "in the discrete-time representation of sound. arXiv:1412.6853")


def about() -> str:
    """The version, the project's links as the installed metadata lists
    them, the article to cite, and the credit."""
    try:
        links = metadata("music").get_all("Project-URL") or []
    except PackageNotFoundError:  # run from a checkout nobody installed
        links = []
    pairs = [link.split(", ", 1) for link in links]
    width = max((len(label) for label, _ in pairs), default=0)
    lines = [f"music {__version__}: extreme-fidelity synthesis of musical "
             "elements", ""]
    lines += [f"{label:<{width}}  {url}" for label, url in pairs]
    lines += ["", "If you use it, please cite the article it implements:",
              textwrap.fill(ARTICLE, 76, initial_indent="  ",
                            subsequent_indent="  "),
              "", f"{__credits__}."]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    """Say what is installed, check sound files or start the MCP server.

    Parameters
    ----------
    argv : list of str, optional
        The command line's arguments, as ``sys.argv[1:]`` holds them. Those
        after ``mcp`` are the server's, and those after ``check`` are
        :func:`music.check.main`'s, whose answer is the exit status.
    """
    arguments = sys.argv[1:] if argv is None else list(argv)
    if arguments[:1] == ["mcp"]:
        from .mcp import main as serve
        serve(arguments[1:])
        return
    if arguments[:1] == ["check"]:
        from .check import main as check
        sys.exit(check(arguments[1:]))
    parser = argparse.ArgumentParser(
        prog="music", usage="music [-h] [--version] [check ... | mcp ...]",
        description="Say what is installed, where to read about it and how "
                    "to cite it.",
        epilog="music check says whether sound files are what was asked "
               "for, and music mcp starts the MCP server, for AI agents: "
               "each says what it takes with --help.")
    parser.add_argument("--version", action="version",
                        version=f"music {__version__}")
    parser.parse_args(arguments)
    print(about())


if __name__ == "__main__":
    main()
