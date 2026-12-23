"""The documentation's page of the article's equations, held to its sources.

``docs/equations.rst`` takes each numbered equation to the routine that
computes it, and the docstrings name the equations by their labels. Written
twice, the two would drift apart, so here each is read against the other:
the page has every equation the article numbers, once and in order, and
names for each the routines whose docstrings name it, no more and no fewer.
"""
import importlib.util
import inspect
from pathlib import Path
import re

import pytest

import music
from tools import article_coverage
from tools.mass_reference import ReferenceNotFound, locate

ROOT = Path(__file__).parent.parent
PAGE = (ROOT / "docs" / "equations.rst").read_text()

_ROW = re.compile(
    r"^   \* - \.\. _eq-(?P<anchor>[\w-]+):\n\n {7}(?P<number>(?:Table )?\d+)"
    r"(?P<dagger> †)?\n     - ``eq:(?P<label>[\w-]+)``\n"
    r"     - (?P<states>(?:.+\n)+?)     - (?P<who>(?:.+\n)+?)"
    r"(?=   \* - |\n|\Z)", re.M)
ROWS = {match["label"]: match for match in _ROW.finditer(PAGE)}


def _naming():
    """The labels each documented routine's docstring names."""
    for name in dir(music):
        value = getattr(music, name)
        if name.startswith("_") or not callable(value):
            continue
        docstring = inspect.getdoc(value) or ""
        # A deprecated alias shows the docstring of what replaced it.
        if not docstring.startswith("Deprecated"):
            yield name, set(re.findall(r"eq:([\w-]+)", docstring))


def test_the_page_has_every_equation_the_article_numbers_in_order():
    """88 equations and one table, as arXiv's PDF numbers them."""
    assert PAGE.count(".. _eq-") == len(ROWS) == 89
    numbers = [row["number"] for row in ROWS.values()]
    assert [n for n in numbers if n != "Table 1"] == [
        str(n) for n in range(1, 89)]
    assert ROWS["intervalos"]["number"] == "Table 1"
    for label, row in ROWS.items():
        assert row["anchor"] == label


def test_the_page_names_the_routines_that_name_each_equation():
    documented = {label: set() for label in ROWS}
    for name, labels in _naming():
        for label in labels:
            documented[label].add(name)
    # A step in a derivation is computed by none, and the page says so.
    for label, row in ROWS.items():
        assert set(re.findall(r":(?:func|class):`music\.(\w+)`",
                              row["who"])) == documented[label], label
        assert bool(documented[label]) != row["who"].startswith("Nothing")


def test_the_labels_are_the_article_s_and_each_is_checked_or_said_not_to_be():
    assert set(ROWS) - article_coverage.cited() == set()
    assert article_coverage.NOT_A_CHECK.keys() == {"vinculos"}
    assert ROWS["vinculos"]["number"] == "73"
    assert "except 73," in PAGE
    try:
        doc = locate().parent.parent.parent / "doc"
    except ReferenceNotFound:
        pytest.skip("the article's source is in ttm/mass, which is not here")
    assert set(ROWS) == set(article_coverage.equations(doc))


def test_a_dagger_marks_what_the_discrepancies_have_an_entry_on():
    """Every equation in a heading of that file's comparison with the
    article is marked, and nothing is marked that it does not mention."""
    text = (ROOT / "DISCREPANCIES.md").read_text()
    compared = text.split("\n## The article and the code disagree\n")[1]
    compared = compared.split("\n## ")[0]
    marked = {label for label, row in ROWS.items() if row["dagger"]}
    headed = {label for heading in re.findall(r"^### (.+)$", compared, re.M)
              for label in re.findall(r"`eq:([\w-]+)`", heading)}
    stepped = {label for cells in re.findall(r"^\| (`eq:[^|]+)\|", compared,
                                             re.M)
               for label in re.findall(r"`eq:([\w-]+)`", cells)}
    assert headed | stepped <= marked
    for label in marked:
        assert re.search(rf"`(?:eq:)?{label}`", compared), label


# --- In the API reference, a label is a link that shows the number --------

@pytest.fixture(scope="module")
def equations():
    pytest.importorskip("sphinx", reason="the hook logs through Sphinx")
    spec = importlib.util.spec_from_file_location(
        "equations", ROOT / "docs" / "_ext" / "equations.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_label_is_called_by_its_number_on_the_page(equations):
    called = equations.numbers()
    assert set(called) == set(ROWS)
    assert called["lut"] == "equation 32"
    assert called["intervalos"] == "table 1"


def test_a_docstring_s_labels_become_links_to_their_rows(equations):
    line = "as the article's ``eq:lut`` writes it, over ``eq:dur``'s samples"
    assert equations.linked(line, equations.numbers()) == (
        "as the article's :ref:`equation 32 <eq-lut>` writes it, over "
        ":ref:`equation 1 <eq-dur>`'s samples")


def test_no_docstring_says_equation_before_a_label():
    """In the API reference it would read "equation equation 32"."""
    for name in dir(music):
        docstring = inspect.getdoc(getattr(music, name)) or ""
        assert not re.search(r"quations?\s+``eq:", docstring), name


def test_a_label_the_page_lacks_is_reported(equations, monkeypatch):
    said = []
    monkeypatch.setattr(equations.logger, "warning",
                        lambda message, *given: said.append(message % given))

    class App:
        equation_numbers = equations.numbers()

    # In two pieces, or article_coverage counts it as an equation checked.
    absent = "eq:" + "nosuch"
    lines = ["``eq:dur``", f"``{absent}``"]
    equations._document(App, "function", "music.note", None, {}, lines)
    assert lines == [":ref:`equation 1 <eq-dur>`", f"``{absent}``"]
    assert said == [f"music.note names {absent}, which docs/equations.rst "
                    "does not have"]
