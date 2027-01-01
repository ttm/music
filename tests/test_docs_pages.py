"""Run the code on the documentation's other pages.

`test_tutorial.py` runs the tutorial, `test_readme.py` the README and
`test_recipes.py` the recipes; these are the rest, which held fifteen
blocks that nothing ran. Each page's blocks run here in order, in one
namespace for the page, as a reader working down it would run them. Those
of the common problems run by section besides: a reader goes to a symptom
there, and has the page's imports and that section's code.

A block that needs an extra the environment lacks is left out: SciPy for
`render_oversampled`, and RDFLib for the whole SSTIM page. The SSTIM page
reads a fixture by its path in the repository, so the scratch directory
holds a copy at that path. And it validates a description, which fetches
SSTIM's release from the network the first time: the suite does not use
the network, so a validator that passes stands in, and the page's own
steps around it run. Conformance itself is checked where ``SSTIM_LIVE=1``
lets the network be used, in `test_sstim_stimuli.py`.
"""

import ast
import importlib.util
import pathlib
import re
import shutil
import sys
import textwrap
from types import SimpleNamespace

import pytest

DOCS = pathlib.Path(__file__).parent.parent / "docs"
_BLOCK = re.compile(
    r"^\.\. code-block:: python\n\n((?:(?:[ \t]+[^\n]*)?\n)+)", re.M)

#: Each page, and how many blocks it is known to hold, so a change of the
#: directive's formatting cannot leave this testing nothing.
PAGES = {"bandlimited_synthesis.rst": 5, "sstim.rst": 9, "index.rst": 1,
         "agents.rst": 2, "fidelity.rst": 4, "troubleshooting.rst": 11,
         "playground.rst": 1, "sound_checker.rst": 2}


def _blocks_in(text):
    return [textwrap.dedent(match.group(1)).strip("\n")
            for match in _BLOCK.finditer(text)]


def _blocks(page):
    return _blocks_in((DOCS / page).read_text())


#: The page of common problems: what it opens with, then each section.
_OPENING, *_PROBLEMS = re.split(
    r"\n(?=[^\n]+\n-{5,}\n)", (DOCS / "troubleshooting.rst").read_text())
_PROBLEMS_WITH_CODE = {problem.partition("\n")[0]: _blocks_in(problem)
                       for problem in _PROBLEMS if _blocks_in(problem)}


class _Bare(ast.NodeTransformer):
    """Code without its types, its docstrings and its private names' mark."""

    def visit_FunctionDef(self, node):
        self.generic_visit(node)
        node.name, node.returns = node.name.lstrip("_"), None
        if ast.get_docstring(node) is not None:
            node.body = node.body[1:]
        return node

    def visit_arg(self, node):
        node.annotation = None
        return node

    def visit_Name(self, node):
        node.id = node.id.lstrip("_")
        return node

    def visit_AnnAssign(self, node):
        return ast.Assign([self.visit(node.target)], self.visit(node.value))


def _parts(code):
    """Each function and constant of some code, by its name, bare."""
    parts = {}
    for node in ast.parse(code).body:
        if isinstance(node, ast.FunctionDef):
            parts[node.name.lstrip("_")] = ast.dump(_Bare().visit(node))
        elif isinstance(node, ast.Assign) and ast.unparse(
                node.targets[0]).isupper():
            parts[ast.unparse(node.targets[0])] = ast.dump(node.value)
    return parts


def test_the_sound_checker_shows_the_code_that_music_check_runs():
    from music import check

    shown = _parts(_blocks("sound_checker.rst")[0])
    runs = _parts(pathlib.Path(check.__file__).read_text(encoding="utf-8"))
    assert len(shown) == 20 and set(runs) - set(shown) == {"described", "main"}
    for name, code in shown.items():
        assert runs[name] == code, name


def _has(module):
    return importlib.util.find_spec(module) is not None


@pytest.mark.parametrize("page", sorted(PAGES))
def test_the_page_has_the_blocks_this_test_thinks_it_has(page):
    assert len(_blocks(page)) == PAGES[page]


@pytest.mark.parametrize("page", sorted(PAGES))
def test_every_block_on_the_page_runs(page, tmp_path, monkeypatch):
    if page == "sstim.rst":
        if not _has("rdflib"):
            pytest.skip("the SSTIM page needs the sstim extra")
        monkeypatch.setitem(sys.modules, "sstim", SimpleNamespace(
            validate=lambda graph, **options: SimpleNamespace(ok=True)))
    fixture = pathlib.Path("tests") / "fixtures"
    shutil.copytree(pathlib.Path(__file__).parent / "fixtures",
                    tmp_path / fixture)
    monkeypatch.chdir(tmp_path)
    namespace: dict = {}
    for index, block in enumerate(_blocks(page)):
        if "render_oversampled" in block and not _has("scipy"):
            continue
        try:
            exec(compile(block, f"{page}[block {index}]", "exec"), namespace)
        except Exception as error:  # pragma: no cover - the failure report
            pytest.fail(f"block {index} of {page} failed with "
                        f"{type(error).__name__}: {error}\n\n{block}")


def test_the_common_problems_with_code_are_the_ones_this_test_runs():
    assert len(_PROBLEMS_WITH_CODE) == 9


@pytest.mark.parametrize("problem", _PROBLEMS_WITH_CODE)
def test_a_common_problem_runs_with_the_page_s_imports_alone(
        problem, tmp_path, monkeypatch):
    code = "\n".join(_blocks_in(_OPENING) + _PROBLEMS_WITH_CODE[problem])
    if "render_oversampled" in code and not _has("scipy"):
        pytest.skip("this section needs the antialias extra")
    monkeypatch.chdir(tmp_path)
    exec(compile(code, f"troubleshooting.rst: {problem}", "exec"), {})


#: The pages that give a GitHub workflow, and the command each is for.
WORKFLOWS = {"recipes/testing_audio_code.rst": "python -m pytest",
             "sound_checker.rst": "music check stimuli"}


def test_a_workflow_to_copy_installs_a_released_version():
    found = {}
    for page in sorted([*DOCS.glob("*.rst"), *DOCS.glob("recipes/*.rst")]):
        for body in re.findall(
                r"^\.\. code-block:: yaml\n\n((?: {3}[^\n]*\n|\n)+)",
                page.read_text(), re.M):
            found[page.relative_to(DOCS).as_posix()] = textwrap.dedent(body)
    assert sorted(found) == sorted(WORKFLOWS)
    released = (DOCS.parent / "CHANGELOG.md").read_text()
    for page, workflow in found.items():
        version, = re.findall(r'"music==([\d.]+)"', workflow)
        assert re.search(rf"^## \[{version}\]", released, re.M), page
        # Each step begins at one depth, in spaces, and the last is the
        # command the page is about.
        steps = re.findall(r"^( *)- (.+)$", workflow, re.M)
        assert len(steps) == 4 and len({depth for depth, _ in steps}) == 1
        assert steps[-1][1] == f"run: {WORKFLOWS[page]}"
        assert "\t" not in workflow
