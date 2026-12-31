#!/usr/bin/env python3
"""Check, build and publish a release.

The steps are not hard, but they are easy to do in the wrong order or to
half-do: the version lives in three files that must agree, the tag has to
point at the commit the artifacts were built from rather than wherever
master has since moved to, and PyPI will not let a version number be
reused if any of it goes wrong.

So ``check`` refuses to proceed on any disagreement, and ``publish``
re-checks before it touches anything outside this machine.

Usage
-----
::

    python tools/release.py            # check and build; publish nothing
    python tools/release.py publish    # tag, upload, release
    python tools/release.py announce   # the release alone, if it stopped there
    python tools/release.py verify     # checks/build, even after a release

``publish`` is not reversible. It pushes a tag, from which GitHub builds the
package and uploads it to PyPI, which never releases a version number back,
and creates a GitHub release, which is what triggers Zenodo.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request

if __package__:
    from .mass_reference import ReferenceNotFound, locate
    from .zenodo_sync import (changelog_section, ssl_context,
                              unheaded_entries)
else:
    from mass_reference import ReferenceNotFound, locate
    from zenodo_sync import changelog_section, ssl_context, unheaded_entries

ROOT = pathlib.Path(__file__).parent.parent


class ReleaseError(RuntimeError):
    """A problem the caller should read, not a traceback."""


def run(*command, capture=True, check=True):
    """Run a command in the repository root."""
    result = subprocess.run(command, cwd=ROOT, check=False,
                            capture_output=capture, text=True)
    if check and result.returncode:
        output = "\n".join(part.strip() for part in
                           (result.stdout, result.stderr) if part).strip()
        raise ReleaseError(f"{' '.join(command)} failed:\n{output}")
    return (result.stdout or "").strip()


def step(message):
    print(f"  {message}")


# ---------------------------------------------------------------------
# What the version is, and whether everything agrees about it
# ---------------------------------------------------------------------

def declared_version():
    """The version in pyproject.toml, which is the one that counts."""
    text = (ROOT / "pyproject.toml").read_text()
    match = re.search(r"^version = '([^']+)'", text, re.MULTILINE)
    if not match:
        raise ReleaseError("no version found in pyproject.toml")
    return match.group(1)


def check_versions_agree(version):
    """The same version must appear in every file that states one."""
    citation = (ROOT / "CITATION.cff").read_text()
    if f"version: {version}\n" not in citation:
        raise ReleaseError(
            f"CITATION.cff does not say version: {version}")

    changelog = (ROOT / "CHANGELOG.md").read_text()
    if not re.search(rf"^## \[{re.escape(version)}\]", changelog,
                     re.MULTILINE):
        raise ReleaseError(
            f"CHANGELOG.md has no section for {version}")

    server = json.loads((ROOT / "server.json").read_text())
    stated = {server["version"], *(package["version"]
                                   for package in server["packages"])}
    if stated != {version}:
        raise ReleaseError(
            f"server.json does not say {version} in both places: "
            f"{', '.join(sorted(stated))}")
    step(f"pyproject, CITATION.cff, CHANGELOG and server.json all say "
         f"{version}")


def check_release_notes(version):
    """Every entry the Zenodo record will summarise has a headline.

    The record is synced after publication, which is too late to find
    that its summary is empty: at 1.8.3 it was caught only by reading the
    dry run.
    """
    notes = changelog_section(version, ROOT / "CHANGELOG.md") or ""
    missing = unheaded_entries(notes)
    if missing:
        raise ReleaseError(
            f"{len(missing)} CHANGELOG.md entries for {version} open with "
            "no bold headline, so the Zenodo summary would drop them: "
            + "; ".join(repr(entry[:60]) for entry in missing))
    step("every changelog entry opens with a headline")


def check_repository_state(version):
    """A release comes off a clean, pushed master."""
    branch = run("git", "rev-parse", "--abbrev-ref", "HEAD")
    if branch != "master":
        raise ReleaseError(f"on branch {branch}, not master")
    if run("git", "status", "--porcelain"):
        raise ReleaseError("the working tree has uncommitted changes")
    run("git", "fetch", "--quiet", "origin")
    if run("git", "rev-parse", "HEAD") != run("git", "rev-parse",
                                              "origin/master"):
        raise ReleaseError("master and origin/master have diverged")
    if run("git", "tag", "-l", f"v{version}"):
        raise ReleaseError(f"tag v{version} already exists")
    step(f"on master, clean, in sync with origin, v{version} untagged")


def check_not_on_pypi(version):
    """PyPI never releases a version number back, so ask first."""
    url = f"https://pypi.org/pypi/music/{version}/json"
    try:
        urllib.request.urlopen(url, timeout=30,
                               context=ssl_context()).read()
    except urllib.error.HTTPError as error:
        if error.code == 404:
            step(f"PyPI does not have {version} yet")
            return
        raise ReleaseError(f"asking PyPI about {version}: {error}") from None
    except urllib.error.URLError as error:
        raise ReleaseError(f"cannot reach PyPI: {error.reason}") from None
    raise ReleaseError(f"PyPI already has music {version}")


# ---------------------------------------------------------------------
# The gate
# ---------------------------------------------------------------------

def run_external_checks(reference):
    """Check the article, live reference and archival subject identifiers.

    Their summaries are part of the result: registered reference
    divergences and the two known vocabulary exceptions must be visible.
    Nothing is silently skipped if a checkout or service is unavailable.
    """
    checks = [
        ("article", "article_coverage.py", "--strict", "--mass", reference),
        ("MASS", "mass_reconcile.py", "--mass", reference),
        ("subjects", "verify_subjects.py", "--strict"),
    ]
    for name, script, *options in checks:
        output = run(sys.executable, str(ROOT / "tools" / script), *options)
        if output:
            print(output)
        step(f"{name} check completed; see its summary above")


def run_gate(mass=None):
    """Local and external checks, before anything leaves the machine."""
    try:
        reference = str(locate(mass).resolve())
    except ReferenceNotFound as error:
        raise ReleaseError(str(error)) from None
    step(f"MASS reference: {reference}")
    checks = [
        ("lint", (sys.executable, "-m", "ruff", "check", "music", "tests",
                  "examples", "tools", "conftest.py")),
        ("types", (sys.executable, "-m", "mypy", "music")),
        # --cov-branch: 100% of lines left twelve conditions that had
        # only ever gone one way, and three defects were in them.
        ("tests", (sys.executable, "-m", "pytest", "-q", "--cov=music",
                   "--cov-branch", "--cov-fail-under=100")),
        ("docs", (sys.executable, "-m", "sphinx", "-b", "html", "-W",
                  "docs", "docs/_build/html")),
        ("examples", (sys.executable, str(ROOT / "tools"
                                          / "run_examples.py"))),
        # ASSESSMENT.md goes out with the release and is the file that
        # tells a reader what the package does not do. It went stale
        # four times in two days when keeping it current was a habit
        # rather than a check, once with the wrong test count already
        # committed during a release.
        ("figures", (sys.executable, str(ROOT / "tools"
                                         / "assessment_figures.py"))),
        # The sdist ships tests/. Working-tree checks have conftest.py,
        # pytest.ini, tools/ and docs/ available; 1.5.0 shipped
        # thirty-eight test files that could
        # not collect without them. This runs the suite from inside the
        # unpacked tarball, which is the only place that shows.
        ("sdist", (sys.executable, str(ROOT / "tools"
                                       / "check_sdist.py"))),
    ]
    for name, command in checks:
        output = run(*command)
        if name == "examples" and output:
            print(output)
        step(f"{name} passed")
    run_external_checks(reference)


def build():
    """Build the artifacts, from nothing, and validate them."""
    # The egg-info too: setuptools reads the SOURCES.txt it left there
    # rather than re-reading MANIFEST.in, so a build "from nothing" that
    # keeps it is not from nothing.
    for stale in ("dist", "build", "music.egg-info"):
        shutil.rmtree(ROOT / stale, ignore_errors=True)
    run(sys.executable, "-m", "build")
    run(sys.executable, "-m", "twine", "check",
        *[str(path) for path in sorted((ROOT / "dist").iterdir())])
    names = sorted(path.name for path in (ROOT / "dist").iterdir())
    step(f"built and validated {', '.join(names)}")
    wheels = sorted((ROOT / "dist").glob("*.whl"))
    if len(wheels) != 1:
        raise ReleaseError(f"expected one built wheel, found {len(wheels)}")
    output = run(sys.executable, str(ROOT / "tools" / "check_wheel.py"),
                 "--wheel", str(wheels[0]))
    if output:
        print(output)
    step("installed-wheel smoke check passed outside the checkout")
    return names


# ---------------------------------------------------------------------
# Publishing
# ---------------------------------------------------------------------

def release_notes(version):
    """The changelog's section for this version, as the release body.

    The extraction is zenodo_sync's, so the notes on the GitHub release
    and the notes on the Zenodo deposit come from one implementation
    rather than two that can disagree.

    The sponsorship footer is generated here rather than typed at release
    time, so it cannot be put on one release and forgotten on the next. It
    sits below the changelog so it never displaces what the release is
    actually about.
    """
    body = changelog_section(version)
    if body is None:
        raise ReleaseError(f"no changelog section for {version}")
    return (
        f"```console\npip install -U music\n```\n\n"
        f"[Tutorial](https://ttm.github.io/music/tutorial.html) · "
        f"[API reference](https://ttm.github.io/music/api.html) · "
        f"[Changelog]"
        f"(https://github.com/ttm/music/blob/master/CHANGELOG.md)\n\n"
        f"---\n\n{body}\n"
        f"\n---\n\n"
        f"*Maintained in the open since 2016, now with support from "
        f"[BioSynCare](https://biosyncare.com). If `music` is useful to you "
        f"or your institution, consider "
        f"[sponsoring its development]"
        f"(https://github.com/sponsors/ttm). BioSynCare also offers "
        f"teaching, consultancy, help in projects and companies, and "
        f"commissioned features: "
        f"[what to ask for]"
        f"(https://ttm.github.io/music/made_to_order.html).*\n"
    )


def upload_run(version, attempts=30, pause=4):
    """The run of publish.yml that the version's tag started, by its id."""
    for _ in range(attempts):
        found = run("gh", "run", "list", "--workflow", "publish.yml",
                    "--branch", f"v{version}", "--limit", "1",
                    "--json", "databaseId", "--jq", ".[].databaseId")
        if found:
            return found
        time.sleep(pause)
    raise ReleaseError(
        f"GitHub started no run of publish.yml for v{version}. Nothing was "
        f"uploaded: see https://github.com/ttm/music/actions, and once PyPI "
        f"has {version}, run `python tools/release.py announce`")


def wait_for_upload(version):
    """Wait until GitHub has built the tag and uploaded it to PyPI."""
    started = upload_run(version)
    step(f"GitHub builds and uploads it: "
         f"https://github.com/ttm/music/actions/runs/{started}")
    try:
        run("gh", "run", "watch", started, "--exit-status",
            "--interval", "10")
    except ReleaseError:
        # Its output is every state the run went through; the run's own
        # page says what failed.
        raise ReleaseError(
            f"the upload of {version} failed, and no release was made. See "
            f"https://github.com/ttm/music/actions/runs/{started}. If the "
            f"cause is outside the code, `gh run rerun {started} --failed` "
            f"tries again, and `python tools/release.py announce` then makes "
            f"the release") from None
    step(f"uploaded to PyPI as {version}")


def publish(version):
    """Tag, upload, release. None of this can be taken back."""
    commit = run("git", "rev-parse", "HEAD")

    step(f"tagging {commit[:7]} as v{version}")
    run("git", "tag", "-a", f"v{version}", commit,
        "-m", f"music {version}\n\n"
              f"Built from {commit[:7]}. See CHANGELOG.md.")
    run("git", "push", "--quiet", "origin", f"v{version}")
    wait_for_upload(version)
    announce(version)


def announce(version):
    """The GitHub release of a version that is tagged and uploaded."""
    notes = ROOT / "dist" / "release-notes.md"
    notes.parent.mkdir(exist_ok=True)
    notes.write_text(release_notes(version))
    step("creating the GitHub release, which is what triggers Zenodo")
    run("gh", "release", "create", f"v{version}", "--verify-tag",
        "--title", f"music {version}", "--notes-file", str(notes))

    print()
    step(f"https://pypi.org/project/music/{version}/")
    step(f"https://github.com/ttm/music/releases/tag/v{version}")
    print("\nZenodo mints the DOI within a minute or two. Then:")
    print("    python tools/zenodo_sync.py            # see what it sends")
    print("    python tools/zenodo_sync.py --write    # apply it")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", nargs="?", default="check",
                        choices=["check", "publish", "announce", "verify"])
    parser.add_argument("--mass", help="path to a MASS checkout or its "
                        "src/aux/functions.py (otherwise use MASS_SRC "
                        "or the usual checkout locations)")
    parser.add_argument("--skip-gate", action="store_true",
                        help="skip ALL source and external checks; build "
                        "validation and wheel smoke still run")
    args = parser.parse_args(argv)

    version = declared_version()
    print(f"music {version}\n")

    check_versions_agree(version)
    check_release_notes(version)
    if args.action == "announce":
        # What `publish` does last, for when the upload before it had to be
        # tried again.
        wait_for_upload(version)
        announce(version)
        return 0
    if args.action != "verify":
        check_repository_state(version)
        check_not_on_pypi(version)
    if not args.skip_gate:
        run_gate(args.mass)
    else:
        step("SKIPPED the entire source/external gate (--skip-gate); "
             "this invocation does not provide a complete verification")
    build()

    if args.action == "verify":
        print("\nverification/build completed; nothing was published. "
              "Release readiness was not checked.")
        return 0

    if args.action == "check":
        print(f"\nready. `python {pathlib.Path(__file__).name} publish` "
              f"uploads it, and that cannot be undone.")
        return 0

    print()
    publish(version)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except ReleaseError as error:
        print(f"error: {error}", file=sys.stderr)
        sys.exit(1)
