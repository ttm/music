<!-- Thank you. CONTRIBUTING.md has the detail; this is the short version. -->

## What this changes

<!-- And why. If it fixes something, what was wrong. -->

## How you know it works

<!--
A test that asserts the samples rather than their shape is worth more here
than any amount of description. If the routine implements something the MASS
article states, cite the equation.
-->

## Checks

- [ ] `pytest --cov=music --cov-branch --cov-fail-under=100` passes, including the doctests
- [ ] `mypy music` and `ruff check music tests examples tools conftest.py` are clean
- [ ] `sphinx-build -b html -W docs docs/_build/html` builds
- [ ] `python tools/run_examples.py` runs every example
- [ ] A new recipe has everything [CONTRIBUTING.md](https://github.com/ttm/music/blob/master/CONTRIBUTING.md#adding-an-example-a-recipe-or-a-page) lists
- [ ] `python tools/assessment_figures.py --fast` agrees; the measured figures are written at release
- [ ] `CHANGELOG.md` has an entry under `[Unreleased]`
- [ ] If this closes a known limitation, `ASSESSMENT.md` moved it to **No longer true**
