# Contributing

Thank you for looking. This is a small project with a specific idea of what
"working" means, and this file is about that idea more than about process.

The [README's Contributing section](README.md#contributing) has the commands:
what to install, which checks exist, what runs in CI, and what runs at release
time. Read that first. What follows is the part that is harder to guess. For
something to work on, [ROADMAP.md](ROADMAP.md) opens with the tasks now open.

## What a change has to survive

Six checks you can run from a checkout also run in CI, for every push to
master and every pull request -- a branch pushed on its own runs none of
them until a pull request is opened from it. Three look at the package, one
at the documentation, one at its callers, and one at what the documents
quote:

```console
pytest --cov=music --cov-branch --cov-fail-under=100   # tests and doctests
mypy music                # types, with function bodies inspected
ruff check ...            # lint, at PEP 8's 79 columns
sphinx-build -W ...       # docs, with warnings as errors
python tools/run_examples.py         # every example in examples/
python tools/assessment_figures.py --fast   # the figures prose quotes
```

Run them with those options: a bare `pytest` passes at any coverage, and
without `-W` the documentation builds over a docstring numpydoc cannot
parse.

Lint, types and tests run on **Python 3.10 through 3.14**, and on 3.15 in a
job that is on trial, whose failure fails nothing. The docs build, the
examples and the figures check run once each. CI has three jobs besides, for
what a checkout does not show:

- The exact lower bounds `pyproject.toml` declares, installed and tested
  against, so the floors cannot drift into fiction.
- Both singing backends, measured against the score. The tests of the
  eCantorix engine skip where it is not installed.
- The wheel, built, installed and run outside the checkout on Linux, macOS
  and Windows.

Two workflows run once a week, for what depends on someone else and should
hold no push up: the SSTIM tests against that project's newest release, and
what other servers hold, the measured head-related responses and the pages
the documentation links to.

Coverage is at 100% and the gate fails below it. That is not a claim that
every routine is correct — it is a claim that no line is unreached, which is
a much smaller thing, and this project has found most of its real defects by
asking the larger question instead.

## The larger question

**A test that checks the shape of the output is worth little here.** The
package's claim is fidelity to a published framework, so the tests that
matter assert the *samples* against the equation the routine documents.

That is not an aspiration; it is the existing practice, and there is a lot of
it to read before writing more:

- [`RECONCILIATION.md`](RECONCILIATION.md) compares each routine the MASS
  reference implements with this package's, sample for sample.
- [`tests/test_article.py`](tests/test_article.py) checks routines against the
  article's numbered equations, citing each by its LaTeX label.
- [`tests/test_documented_equations.py`](tests/test_documented_equations.py)
  computes the equation each docstring displays, apart from the package, and
  compares every option with it.
- [`DISCREPANCIES.md`](DISCREPANCIES.md) records where the article, the
  reference and this package disagree, and which one the package follows.

If you add a routine that computes a sound, display its equation in the
docstring and compare each option with it, in
`tests/test_documented_equations.py`: computed from the equation, not by
calling what the routine calls, since a test that repeats the code repeats
its mistakes. Two tests there keep watch: one fails on a routine that
displays no equation and is not listed with the reason, and one on an
option that no comparison gives.

If the equation is the article's, name it by its label, as in
``` ``eq:lut`` ```, which the site turns into the equation's number, and add
the routine to its row in [`docs/equations.rst`](docs/equations.rst).
`tools/article_coverage.py` will tell you what is already covered.

## Examples are tests

`--doctest-modules` is on, so every `>>>` in a docstring is executed. An
example that does not run fails the build. So does a code block in the
README or in a page of the documentation: the tests run every one, in
order, as a reader working down the page would.

This matters more than it sounds. Six of the thirty examples added most
recently were wrong when first written, because they were guesses about what a
routine returned — and every guess was caught the moment it ran. Write the
example, then run it, then believe it.

`tests/test_docstring_references.py` additionally fails on an example that
does not parse, that names something the package does not export, or that
passes a parameter the signature does not have.

## Adding an example, a recipe or a page

What the documentation shows is code that runs, so an addition to it is
held to the same tests from the start.

**An example** is a script in `examples/`. `tools/run_examples.py` runs
every one there is, in a scratch folder, so a new one is covered as soon as
it exists. It has to finish on its own, with what the extras install.

**A recipe** answers one question, with sounds to hear and code to run. It
is a page, `docs/recipes/<name>.rst`, and what leads to it:

1. The page opens with an `:og:description:` line of at most 300
   characters, which is what a search result shows.
2. Each sound is a `.. sound::` block that leaves a 1 to 20 second array in
   `sound`. It runs on its own, with its own imports, and its name is one
   that no other page uses. `:needs:` names the extra it needs.
3. Where the page claims something of a sound, a code block measures it.
   The tests run a page's blocks in order, in one namespace.
4. The page links to its notebook in Colab, which `python tools/listen.py`
   writes from its sounds. Run it again after changing one.
5. `PAGES`, in `tests/test_recipes.py`, says how many code and sound blocks
   the page has, so that a change of formatting cannot leave it untested.
6. `docs/index.rst` lists the page twice, among the recipes and in the
   `toctree`, and `docs/_extra/llms.txt` once.

**Any other page** goes in that `toctree` and in `llms.txt`, and in `PAGES`
in `tests/test_docs_pages.py` if it has Python blocks.

`MUSIC_DOCS_SOUNDS=strict` makes the documentation's build fail, as it does
in CI, on a sound it could not render, which by default it only reports.

## Reporting something that sounds wrong

This is the most useful kind of issue and the hardest to write. What helps:

- The **code that produced it**, short enough to run.
- What you **expected**, and where that expectation comes from — an equation,
  a section of the article, another implementation, or your ears.
- What you **got**: a number, a shape, a spectrum, a described sound.

"It sounds wrong" is a legitimate report and has led to real fixes here. It is
just much easier to act on with a frequency, a duration and a routine name
attached.

## Documents that measure themselves

`ASSESSMENT.md` records what the package does *not* do. It is meant to be
uncomfortable, and its figures -- the package's size, its tests, coverage,
annotation and docstring coverage, the extended lint count -- are one table
that `tools/assessment_figures.py --write` writes whole. The release gate
measures it again and refuses a stale one, so you do not need to touch it:
a change that adds a test or a line no longer has to be a change to that
file too. Do not restate those numbers in prose; refer to the table.

What prose does still quote -- the version each of the three living
documents stamps itself with, and the reconciliation register's counts in
the README, `RECONCILIATION.md`, `ASSESSMENT.md` and the Zenodo metadata --
changes only when something meaningful does, and `--fast` checks it in
CI. If you reword a sentence holding one of those,
`tests/test_assessment_figures.py` is what tells you the script can no
longer find it. If your change moves one, run:

```console
python tools/assessment_figures.py --write --fast
```

If it closes a known limitation, move the entry to **No longer true** rather
than deleting it. The record reading worse than the code is a smaller problem
than the record being wrong.

## Retiring a name

A public name -- a routine, an alias, a parameter -- is retired in two
steps, never one. First it keeps working under its old spelling and warns
with a `DeprecationWarning` naming what replaced it, through
`music._deprecation`: `alias` for a second name of a routine,
`renamed_arguments` for a parameter, and `under_old_names` for one without
a default. It stays that way for at least one minor release. Then it is
removed, and only in a major release, with the changelog saying so under
**Note for anyone upgrading**.

None of them is used as a decorator, deliberately. The mutation audit
cannot reach a decorated function, so a routine whose parameter is renamed
takes its old names through `**renamed` and asks `renamed_arguments` what
was given; the docstring documents `**renamed` and what it accepts. A
parameter without a default cannot be taken so, since Python asks for it by
its new name before the routine runs: a line after the routine wraps it,
`stretches = under_old_names(stretches, x='sonic_vector')`, and the
parameter's own entry in the docstring says what it was called.
`tests/test_deprecation.py` checks that each old name still works and
warns, and that no export uses one itself.

## Warnings

Warn through `music._warn.warn`, never `warnings.warn`. Python shows a
warning with the line it names, once for each line, and `stacklevel`
names a line by counting frames, which is right for one route in only;
`warn` names the first line outside the package, the caller's, however
deep the call. `tests/test_warnings.py` takes every route to each of the
package's warnings, and fails if any other module calls `warnings.warn`.

## Style

- Docstrings are [numpydoc](https://numpydoc.readthedocs.io/en/latest/format.html),
  and `sphinx-build -W` fails on ones it cannot parse. Their sections come
  in numpydoc's order -- Parameters, Returns, Raises, See Also, Notes,
  References, Examples -- which a test checks. The build fails, too, on a
  reference that leads nowhere: a role such as `` :func:`name` `` must name
  something the API reference documents, so a helper the reference does
  not list is described in words rather than linked to.
- A docstring says what the routine does now. What it used to do, and why
  that changed, is the changelog's to tell.
- Code follows [PEP 8](https://peps.python.org/pep-0008/), 79 columns.
- Comments explain *why*, not *what*. A comment that restates the line above it
  is noise; a comment recording why an obvious approach was rejected is the
  most valuable thing in the file.
- New work does not go in `legacy/`.

## The sponsor

[BioSynCare](https://biosyncare.com) supports the package's development.
`tests/test_credits.py` lists every place the package credits it, so a change
to the credit changes them all together. BioSynCare's logo and mark in
`docs/_static/` are BioSynCare's, and the package's license does not cover
them. `logo.svg` there is the package's own mark, under its license.

## Releasing

Maintainers only, and [`RELEASING.md`](RELEASING.md) is the procedure. The
gate refuses to publish unless the version agrees across three files, the
working tree is clean and in sync, every check above passes, `ASSESSMENT.md`
still describes the package it ships with, and the source distribution passes
its own tests from inside itself.

## Code of conduct

By participating you agree to the [Code of Conduct](CODE_OF_CONDUCT.md).
