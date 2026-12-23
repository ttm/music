# Notes for coding agents

`music` is a Python package for sound synthesis whose claim is fidelity:
a routine's samples are the equation it documents. [CONTRIBUTING.md](CONTRIBUTING.md)
says why, and is the longer version of what follows.

## Setting up and checking a change

```console
sudo apt install espeak-ng        # or: brew install espeak-ng
pip install -e '.[dev,docs,antialias,mcp,plot,singing,sstim]'
pytest --cov=music --cov-branch --cov-fail-under=100  # the suite, at 100% line and branch coverage
mypy music                                   # type check
ruff check music tests examples tools conftest.py  # lint, at PEP 8's 79 columns
sphinx-build -b html -W docs docs/_build/html
python tools/run_examples.py                 # run every example
python tools/assessment_figures.py --fast    # the figures the docs quote
```

The checks need every extra there: with `dev` and `docs` alone the suite
stops while collecting. `pytest` without the `--cov` options passes at any
coverage; CI fails below 100%. It runs the lint, the type check and the
suite on Python 3.10 to 3.14, the rest once, and the suite again against
the exact lower bounds `pyproject.toml` declares.

## What a change must do

- **Test the samples, not the shape.** A test asserts what a routine
  computes against the equation, the article or a measurement, not only
  its length or type.
- **Display the equation of a routine that computes a sound** in its
  docstring, and compare each option with it, computed apart from the
  package, in `tests/test_documented_equations.py`. An equation of the
  article is named by its label and has a row in `docs/equations.rst`.
- **Run every example you write.** `--doctest-modules` runs each `>>>`, and
  the tests run every code block in the README, the documentation and
  the recipes, in order. Write the example, run it, then believe it.
- **Docstrings are numpydoc**, sections in numpydoc's order, and a role
  such as `` :func:`name` `` must name something the API reference
  documents. `sphinx-build -W` fails otherwise.
- **Warn through `music._warn.warn`**, never `warnings.warn`.
- **Retire a name in two steps**, through `music._deprecation`: it warns
  for at least one minor release, and is removed only in a major one.
- **No new work in `legacy/`.**
- **Comments say why**, not what.
- **Every changelog entry opens with a bold headline**, under
  `## [Unreleased]` in `CHANGELOG.md`; the release notes are built from
  those headlines.
- **Do not restate measured figures in prose.** `ASSESSMENT.md` has one
  table that `tools/assessment_figures.py --write` writes.
- **The sponsor's credit lives where `tests/test_credits.py` lists it**,
  and nowhere in what the package does or the files it writes.
- **Make no claim about what a sound does to a listener.** The package
  describes and renders stimuli; it is not a medical device.

## Where things are

- `music/`: the package; `music/__init__.py` re-exports the public API flat.
- `music/mcp.py`: the MCP server, `music-mcp`, for AI agents.
- `docs/`: Sphinx; `docs/recipes/` holds task pages, whose sounds
  `tools/listen.py` runs and writes notebooks for in `examples/recipes/`.
  Run `python tools/listen.py` after changing a sound block.
- `tests/`: pytest; `tests/fixtures/` holds files the tests read.
- `tools/`: release, audit and documentation scripts.
- `ROADMAP.md`: what is open, in order of priority, then the record of
  what each review and release did.
- `plugins/music/`: the Claude Code plugin, with a skill for using the
  package.

Releases are the maintainer's, by [RELEASING.md](RELEASING.md).
