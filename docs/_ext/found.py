"""What a search engine reads of a page, from the fields at its top.

A page's first lines may give it ``:og:title:`` and ``:og:description:``.
sphinxext.opengraph puts them in the preview a link shows in a chat, and
only there: the page's ``<title>`` stayed its heading, "Sound checker", and
its description the first lines of its text, cut short. Here the same two
fields reach what a search engine shows. A heading can then be the short name
the menu needs while the title says what somebody would type.

A page of the reference has no such fields, and had no description at all. It
gets the first sentence or two of its docstring, which numpydoc asks to say
what the routine does.

The first page is served at the site's address and at ``index.html``. Links
use the first and the canonical link named the second, so both that link and
the sitemap now say the first.
"""

from html import escape
from pathlib import Path


def summary(doctree):
    """The first paragraph of the first docstring, if there is one."""
    for body in doctree.findall(lambda node: node.tagname == "desc_content"):
        for text in body.findall(lambda node: node.tagname == "paragraph"):
            said = " ".join(text.astext().split())
            # autodoc names a class's bases before its docstring.
            if not said.startswith("Bases: "):
                return said
    return None


def head(app, pagename, templatename, context, doctree):
    """Give the page's context its title and its description."""
    fields = dict(context.get("meta") or {})
    if pagename.startswith("generated/") and doctree is not None:
        does = summary(doctree)
        if does:
            name = pagename.removeprefix("generated/")
            fields.setdefault("og:description", f"{name} in Python: {does}")
    if "og:title" in fields:
        context["title"] = escape(fields["og:title"], quote=False)
    if "og:description" in fields:
        said = escape(fields["og:description"])
        context["metatags"] = (context.get("metatags") or "") + (
            f'\n<meta name="description" content="{said}" />')
    if pagename == app.config.root_doc:
        context["pageurl"] = app.config.html_baseurl


def sitemap(app, exception):
    """Call the first page by the site's address in the sitemap too."""
    path = Path(app.outdir) / app.config.sitemap_filename
    if exception is None and path.exists():
        base = app.config.html_baseurl
        path.write_text(path.read_text(encoding="utf-8").replace(
            f"<loc>{base}{app.config.root_doc}.html</loc>",
            f"<loc>{base}</loc>"), encoding="utf-8")


def setup(app):
    # Before sphinxext.opengraph, which writes a description of its own where
    # it finds none, and after sphinx_sitemap has written the file.
    app.connect("html-page-context", head, priority=400)
    app.connect("build-finished", sitemap, priority=900)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
