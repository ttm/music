"""What search engines are given: titles, descriptions, addresses, notices.

The pages had descriptions written for a search result, with a test that
each recipe had one, and no search engine was given them: they went into
the preview of a shared link alone.
"""
import importlib.util
import json
from pathlib import Path
import re
import subprocess
from types import SimpleNamespace

import pytest

from tools import indexnow

ROOT = Path(__file__).parent.parent
DOCS = ROOT / "docs"
PAGES = sorted([*DOCS.glob("*.rst"), *(DOCS / "recipes").glob("*.rst")])
BASE = "https://ttm.github.io/music/"

_spec = importlib.util.spec_from_file_location(
    "found", DOCS / "_ext" / "found.py")
assert _spec is not None and _spec.loader is not None
found = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(found)


def _app(**more):
    return SimpleNamespace(config=SimpleNamespace(
        root_doc="index", html_baseurl=BASE,
        sitemap_filename="sitemap.xml"), **more)


def _fields(page):
    return dict(re.findall(r"^:(og:\w+): (.+)$",
                           page.read_text().split("\n\n")[0], re.M))


@pytest.mark.parametrize("page", PAGES, ids=lambda page: page.stem)
def test_each_page_says_what_it_is_for_a_search(page):
    fields = _fields(page)
    assert 60 <= len(fields["og:description"]) <= 300
    assert len(fields.get("og:title", "")) <= 80


def test_no_two_pages_say_the_same():
    said = [_fields(page) for page in PAGES]
    for name in ("og:title", "og:description"):
        given = [fields[name] for fields in said if name in fields]
        assert len(set(given)) == len(given)


def test_a_page_s_fields_reach_its_title_and_description():
    context = {"title": "Sound checker", "metatags": "<meta a>",
               "pageurl": BASE + "x.html",
               "meta": {"og:title": "Check R&D sounds",
                        "og:description": 'Levels & "clipping"'}}
    found.head(_app(), "x", "page.html", context, None)
    assert context["title"] == "Check R&amp;D sounds"
    assert context["metatags"] == (
        '<meta a>\n<meta name="description" '
        'content="Levels &amp; &quot;clipping&quot;" />')
    assert context["pageurl"] == BASE + "x.html"


class _Node:
    """As much of a docutils node as the extension reads."""

    def __init__(self, tagname, *children, text=""):
        self.tagname, self.children, self.text = tagname, children, text

    def findall(self, wanted):
        for child in self.children:
            if wanted(child):
                yield child
            yield from child.findall(wanted)

    def astext(self):
        return self.text


def test_a_page_of_the_reference_has_its_routine_s_first_paragraph():
    first = _Node("paragraph", text="Synthesize a\nnote.")
    second = _Node("paragraph", text="More of it.")
    bases = _Node("paragraph", text="Bases: object")
    page = _Node("document", _Node("paragraph", text="Before."), _Node(
        "desc", _Node("desc_content", bases, first, second)))
    context = {"title": "music.note", "meta": {}}
    found.head(_app(), "generated/music.note", "page.html", context, page)
    assert context["title"] == "music.note"
    assert context["metatags"] == (
        '\n<meta name="description" '
        'content="music.note in Python: Synthesize a note." />')
    for empty in (_Node("document"), _Node("document", _Node("desc", _Node(
            "desc_content")))):
        context = {"title": "music.note", "meta": {}}
        found.head(_app(), "generated/music.note", "page.html", context,
                   empty)
        assert context == {"title": "music.note", "meta": {}}


def test_a_page_without_fields_keeps_what_it_had():
    for meta in ({}, None):
        context = {"title": "music.note", "meta": meta}
        found.head(_app(), "generated/music.note", "page.html", context, None)
        assert context == {"title": "music.note", "meta": meta}


def test_the_first_page_has_the_site_s_address(tmp_path):
    context = {"title": "music", "pageurl": BASE + "index.html"}
    found.head(_app(), "index", "page.html", context, None)
    assert context["pageurl"] == BASE
    path = tmp_path / "sitemap.xml"
    kept = f"<loc>{BASE}recipes/index.html</loc>"
    path.write_text(f"<loc>{BASE}index.html</loc>{kept}")
    found.sitemap(_app(outdir=tmp_path), ValueError("the build failed"))
    assert "music/index.html" in path.read_text()
    found.sitemap(_app(outdir=tmp_path), None)
    assert path.read_text() == f"<loc>{BASE}</loc>{kept}"
    path.unlink()
    found.sitemap(_app(outdir=tmp_path), None)
    assert not path.exists()


def test_the_key_s_file_is_named_after_it_and_holds_it():
    assert re.fullmatch(r"[0-9a-f]{32}", indexnow.KEY)
    path = DOCS / "_extra" / f"{indexnow.KEY}.txt"
    assert path.read_text().strip() == indexnow.KEY


def test_the_file_google_reads_stays_where_it_looks():
    """Google asks for it again, and closes Search Console's reports on the
    site to its owner once it is gone."""
    (path,) = (DOCS / "_extra").glob("google*.html")
    assert path.read_text().strip() == (
        f"google-site-verification: {path.name}")


def test_a_notice_names_the_pages_whose_text_changed(
        tmp_path, monkeypatch, capsys):
    def git(*what):
        subprocess.run(["git", "-c", "user.name=a", "-c", "user.email=a@b",
                        "-c", "commit.gpgsign=false", *what], cwd=tmp_path,
                       check=True, capture_output=True)

    (tmp_path / "docs" / "recipes").mkdir(parents=True)
    git("init")
    for name in ("index", "tutorial", "gone", "same"):
        (tmp_path / "docs" / f"{name}.rst").write_text(name)
    git("add", ".")
    git("commit", "-m", "before")
    for name in ("index", "tutorial", "recipes/sweeps"):
        (tmp_path / "docs" / f"{name}.rst").write_text("changed")
    (tmp_path / "docs" / "gone.rst").unlink()
    (tmp_path / "docs" / "conf.py").write_text("")
    git("add", ".")
    git("commit", "-m", "after")
    told = [BASE, BASE + "recipes/sweeps.html", BASE + "tutorial.html"]
    assert indexnow.changed("HEAD~1", root=tmp_path) == told

    sent = []

    class Answer:
        status = 202

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

    def urlopen(request, timeout):
        sent.append(request)
        return Answer()

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    monkeypatch.setattr(indexnow, "changed", lambda since: told)
    indexnow.main(["--since", "HEAD~1", "--dry-run"])
    assert sent == []
    indexnow.main(["--since", "HEAD~1"])
    assert "IndexNow answered 202." in capsys.readouterr().out
    (request,) = sent
    assert request.full_url == "https://api.indexnow.org/indexnow"
    assert request.get_method() == "POST"
    assert json.loads(request.data) == {
        "host": "ttm.github.io", "key": indexnow.KEY,
        "keyLocation": f"{BASE}{indexnow.KEY}.txt", "urlList": told}

    monkeypatch.setattr(indexnow, "changed", lambda since: [])
    indexnow.main(["--since", "HEAD"])
    assert len(sent) == 1
    assert "No page's text changed." in capsys.readouterr().out
