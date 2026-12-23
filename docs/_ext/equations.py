"""The article's equations, numbered, wherever a docstring names one.

A docstring names an equation by its label in the article's LaTeX source,
``eq:lut``: the label stays when the equations are renumbered, and
``help(music.note)`` can show it. Nobody can look it up in the article's
PDF, which prints numbers. So in the API reference a label becomes the
number arXiv's PDF gives it, "equation 32", linked to its row of
``docs/equations.rst``, which has the label too. The numbers are read off
that page, so there is one place that says them.

It is "equation" in full, not "eq.", because autosummary takes a routine's
one line to end at the first full stop, and cut the link in two there.
"""

from pathlib import Path
import re

from sphinx.util import logging

PAGE = Path(__file__).resolve().parent.parent / "equations.rst"
#: A row's anchor and its number, or "Table 1" for the table of intervals.
_ROW = re.compile(r"^   \* - \.\. _eq-([\w-]+):\n\n {7}(?:Table )?(\d+)",
                  re.M)
_NAMED = re.compile(r"``eq:([\w-]+)``")
logger = logging.getLogger(__name__)


def numbers():
    """What to call each label's equation: "equation 32", or "table 1"."""
    return {match.group(1): ("table " if "Table" in match.group(0)
                             else "equation ") + match.group(2)
            for match in _ROW.finditer(PAGE.read_text())}


def linked(line, called):
    """`line` with each label it names as a link to its equation's row."""
    return _NAMED.sub(
        lambda match: f":ref:`{called[match.group(1)]} "
                      f"<eq-{match.group(1)}>`", line)


def _document(app, what, name, obj, options, lines):
    for i, line in enumerate(lines):
        try:
            lines[i] = linked(line, app.equation_numbers)
        except KeyError as error:
            logger.warning("%s names eq:%s, which docs/equations.rst does "
                           "not have", name, error.args[0])


def _read(app):
    app.equation_numbers = numbers()


def setup(app):
    app.connect("builder-inited", _read)
    # After numpydoc, which rewrites the docstring at the default priority.
    app.connect("autodoc-process-docstring", _document, priority=900)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
