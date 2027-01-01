"""Where the package credits BioSynCare, which supports its development.

The credit is in a dozen places -- the README, the documentation, the
archival record, the package's metadata, the package itself and the
release notes -- so this lists them, and changing its wording, its address
or the sponsor is one decision rather than a search. A place removed there
is removed here.
"""

import importlib
import json
import pathlib
import re
import runpy
import sys
from importlib.metadata import PackageNotFoundError, metadata
from urllib.parse import parse_qs, urlsplit

import pytest

import music

ROOT = pathlib.Path(__file__).parent.parent
SITE = "https://biosyncare.com"
ORDERS = "https://ttm.github.io/music/made_to_order.html"
#: Where the author reads orders, which is not the address on PyPI.
WRITE_TO = "renato@junto.space"

#: Each file that carries the credit, and what it says there.
PLACES = {
    "README.md": [
        "[![Supported by BioSynCare](https://img.shields.io/badge/"
        f"supported%20by-BioSynCare-00424E.svg)]({SITE})",
        f'<a href="{SITE}"><picture>',
        f"now supported by [BioSynCare]({SITE})",
        f"[Sounds made to order]({ORDERS})",
        f"[BioSynCare]({SITE}) makes sessions",
    ],
    "docs/index.rst": [f"BioSynCare <{SITE}>", f":target: {SITE}"],
    "docs/tutorial.rst": [f"<{SITE}>`__", ":doc:`made_to_order`"],
    # What can be ordered, and where to write: the other pages that offer work
    # link to it.
    "docs/made_to_order.rst": [f"<{SITE}>`__"],
    "docs/conf.py": [f'"url": "{SITE}"'],
    "CITATION.cff": ["BioSynCare.com"],
    "pyproject.toml": [f"BioSynCare = '{SITE}'"],
    "CONTRIBUTING.md": [f"[BioSynCare]({SITE}) supports the package's"],
    "examples/listen.ipynb": [f"[BioSynCare]({SITE}), which its author leads"],
    # The pages for someone who has a sound to make or to put right, and the
    # recipes for work a lab or a company might want help with.
    "docs/sound_checker.rst": [f"<{SITE}>`__", "<made_to_order>`"],
    "docs/sound_maker.rst": [f"<{SITE}>`__", "<made_to_order>`"],
    **{f"docs/recipes/{page}.rst": [f"<{SITE}>`__", "<../made_to_order>`"]
       for page in ("binaural_beats", "psychopy_bids", "test_signals",
                    "testing_audio_code", "vibration", "walking_cues")},
    # Every recipe's notebook, which tools/listen.py writes with the
    # credit. Read from the recipes, not listed: a list kept by hand
    # missed the three recipes that came after it.
    **{f"examples/recipes/{page.stem}.ipynb": [
        f"[BioSynCare]({SITE}), which its author leads"]
       for page in sorted((ROOT / "docs" / "recipes").glob("*.rst"))},
}


@pytest.mark.parametrize("path", sorted(PLACES))
def test_each_place_carries_the_credit(path):
    text = (ROOT / path).read_text()
    for expected in PLACES[path]:
        assert expected in text, f"{path} no longer says {expected!r}"


def test_the_logos_the_readme_and_the_docs_show_are_there():
    """The README shows them from GitHub by their full address, so that
    PyPI shows them too, and a logo moved or renamed would leave a hole."""
    static = ROOT / "docs" / "_static"
    if not static.exists():
        pytest.skip("the source distribution does not carry the images")
    readme = (ROOT / "README.md").read_text()
    raw = "https://raw.githubusercontent.com/ttm/music/master/docs/_static/"
    for name in ("biosyncare-logo.png", "biosyncare-logo-white.png"):
        assert (static / name).exists()
        assert raw + name in readme


def test_github_lists_biosyncare_beside_github_sponsors():
    funding = ROOT / ".github" / "FUNDING.yml"
    if not funding.exists():
        pytest.skip("the source distribution does not carry .github/")
    assert f"custom: ['{SITE}']" in funding.read_text()


def test_the_new_issue_page_offers_commissioned_work():
    chooser = ROOT / ".github" / "ISSUE_TEMPLATE" / "config.yml"
    if not chooser.exists():
        pytest.skip("the source distribution does not carry .github/")
    assert f"url: {ORDERS}" in chooser.read_text()


def test_an_order_is_written_to_the_author_from_one_page():
    """BioSynCare's contact form reaches somebody else, who works on another
    project, so nothing here leads to it."""
    pages = {path.name: path.read_text()
             for path in (ROOT / "docs").rglob("*.rst")}
    assert [name for name, text in pages.items() if WRITE_TO in text] == [
        "made_to_order.rst"]
    release = (ROOT / "tools" / "release.py").read_text()
    for text in (*pages.values(), (ROOT / "README.md").read_text(), release):
        assert "work-with-us" not in text


def test_the_email_an_order_opens_has_the_list_the_page_shows():
    page = (ROOT / "docs" / "made_to_order.rst").read_text()
    (block,) = re.findall(r"code-block:: text\n\n((?: {3}.+\n)+)", page)
    link = urlsplit(re.search(r"mailto:\S+", page).group())
    assert link.path == WRITE_TO and WRITE_TO in page.split("mailto:")[0]
    assert parse_qs(link.query) == {
        "subject": ["Sounds made to order"],
        "body": ["\r\n".join(line.strip() for line in block.splitlines())]}


def test_the_archival_record_names_it_first_and_as_a_sponsor():
    record = json.loads((ROOT / ".zenodo.json").read_text())
    author = record["creators"][0]
    assert author["affiliation"].startswith("BioSynCare.com,")
    assert author["affiliations"][0] == {"name": "BioSynCare.com"}
    sponsor = {"name": "BioSynCare", "type": "Sponsor"}
    assert sponsor in record["contributors"]


def test_every_release_note_ends_with_it():
    from tools.release import release_notes

    footer = release_notes("2.2.0").rsplit("---", 1)[1]
    assert f"[BioSynCare]({SITE})" in footer


def test_pypi_and_pip_show_list_it():
    assert f"BioSynCare, {SITE}" in metadata("music").get_all("Project-URL")


def test_help_names_the_authors_and_the_credit():
    authors = re.findall(r"([^,<]+?)\s*<", metadata("music")["Author-email"])
    assert music.__author__ == ", ".join(name.strip() for name in authors)
    assert SITE in music.__credits__
    assert SITE in music.__doc__


def test_python_m_music_prints_links_article_and_credit(
        capsys, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["music"])
    runpy.run_module("music", run_name="__main__")
    shown = capsys.readouterr().out
    assert shown.startswith(f"music {music.__version__}: ")
    assert re.search(rf"^BioSynCare +{re.escape(SITE)}$", shown, re.M)
    assert "arXiv:1412.6853" in shown
    assert shown.rstrip().endswith(f"{music.__credits__}.")


def test_python_m_music_lays_out_the_links_and_the_article():
    """Each link beside its label, in a column, and the article wrapped
    and indented under the line that asks for it to be cited."""
    from music.__main__ import ARTICLE, about

    links = [link.split(", ", 1)
             for link in metadata("music").get_all("Project-URL")]
    width = max(len(label) for label, _ in links)
    shown = about().split("\n")
    assert shown[:2] == [f"music {music.__version__}: extreme-fidelity "
                         "synthesis of musical elements", ""]
    assert shown[2:2 + len(links)] == [
        label + " " * (width - len(label) + 2) + url for label, url in links]
    rest = shown[2 + len(links):]
    assert rest[:2] == [
        "", "If you use it, please cite the article it implements:"]
    assert rest[2:-2] == [
        "  Fabbri, R., Vieira da Silva Junior, V., Pessotti, A. C. S., "
        "Corrêa, D. C.,",
        "  & Oliveira Jr., O. N. (2017). Musical elements in the "
        "discrete-time",
        "  representation of sound. arXiv:1412.6853"]
    assert " ".join(line.strip() for line in rest[2:-2]) == ARTICLE
    assert rest[-2:] == ["", f"{music.__credits__}."]


def test_python_m_music_works_in_a_checkout_that_is_not_installed(
        monkeypatch):
    """There is no metadata to read the links from there, and what does not
    need it is said all the same."""
    import music.__main__ as entry

    def nothing(name):
        raise PackageNotFoundError(name)

    monkeypatch.setattr(entry, "metadata", nothing)
    shown = [line for line in entry.about().split("\n") if line]
    assert shown[:2] == [
        f"music {music.__version__}: extreme-fidelity synthesis of musical "
        "elements", "If you use it, please cite the article it implements:"]
    assert " ".join(line.strip() for line in shown[2:-1]) == entry.ARTICLE
    assert shown[-1] == f"{music.__credits__}."


def test_music_mcp_starts_the_server_with_what_follows(monkeypatch):
    import music.mcp
    from music.__main__ import main

    given = []
    monkeypatch.setattr(music.mcp, "main", given.append)
    main(["mcp", "--out", "renders"])
    monkeypatch.setattr(sys, "argv", ["music", "mcp"])
    main()
    assert given == [["--out", "renders"], []]


def test_the_command_says_its_version_and_how_the_server_starts(capsys):
    from music.__main__ import about, main

    main([])
    assert capsys.readouterr().out == f"{about()}\n"
    with pytest.raises(SystemExit) as raised:
        main(["--version"])
    assert raised.value.code == 0
    assert capsys.readouterr().out == f"music {music.__version__}\n"
    with pytest.raises(SystemExit):
        main(["--help"])
    shown = " ".join(capsys.readouterr().out.split())
    assert shown.startswith(
        "usage: music [-h] [--version] [check ... | mcp ...]")
    assert (" Say what is installed, where to read about it and how to cite "
            "it. options: ") in shown
    assert shown.endswith(
        " music check says whether sound files are what was asked for, and "
        "music mcp starts the MCP server, for AI agents: each says what it "
        "takes with --help.")
    with pytest.raises(SystemExit) as raised:
        main(["sing"])
    assert raised.value.code == 2
    assert capsys.readouterr().err.endswith(
        "\nmusic: error: unrecognized arguments: sing\n")


def test_importing_the_entry_point_prints_nothing(capsys):
    importlib.import_module("music.__main__")
    assert capsys.readouterr().out == ""


def test_the_article_is_the_one_citation_cff_names():
    from music.__main__ import ARTICLE

    cff = (ROOT / "CITATION.cff").read_text()
    preferred = cff.split("preferred-citation:")[1]
    title = re.search(r"title: (.+)", preferred).group(1).strip()
    assert title in ARTICLE
    assert "1412.6853" in preferred
