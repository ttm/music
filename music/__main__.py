"""``python -m music``: what is installed, where to read about it, how to
cite it, and who supports its development."""

import textwrap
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


if __name__ == "__main__":
    print(about())
