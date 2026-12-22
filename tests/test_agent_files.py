"""Hold the files written for AI agents to the package they describe.

``AGENTS.md`` tells a coding agent how to check a change, the Claude Code
plugin starts the MCP server and carries a skill on using the package,
and ``docs/_extra/llms.txt`` maps the documentation for a language model.
Each says things the package can contradict: a command, a page's address,
a skill's example. Here the commands are the README's, the plugin starts
the server ``pyproject.toml`` installs, the skill's examples run, and
llms.txt lists every page and only pages that exist.
"""
import json
from pathlib import Path
import re
import textwrap

import pytest

ROOT = Path(__file__).parent.parent
DOCS = ROOT / "docs"
SITE = "https://ttm.github.io/music/"
PLUGIN = ROOT / "plugins" / "music"
SKILL = PLUGIN / "skills" / "music-synthesis" / "SKILL.md"
LLMS = DOCS / "_extra" / "llms.txt"


def _fenced(text, language):
    return [match.group(1) for match in re.finditer(
        rf"^```{language}\n(.*?)^```", text, re.M | re.S)]


def _frontmatter(text):
    head = text.split("---\n")[1]
    return dict(line.split(": ", 1) for line in head.strip().splitlines())


# --- AGENTS.md ---------------------------------------------------------------

def test_agents_md_gives_the_readmes_commands():
    readme = "\n".join(_fenced((ROOT / "README.md").read_text(), "console"))
    (commands,) = _fenced((ROOT / "AGENTS.md").read_text(), "console")
    for line in commands.splitlines():
        assert line in readme.splitlines(), line


def test_the_documented_install_brings_every_extra_ci_installs():
    """The line a contributor starts with. It named ``dev`` and ``docs``
    alone while CI installed four extras more, so the suite it was written
    for stopped while collecting, and the documentation did not build."""
    workflows = ROOT / ".github" / "workflows"
    if not workflows.is_dir():
        pytest.skip("the source distribution does not carry .github/")
    line = re.compile(r"pip install -e '\.\[([\w,]+)\]'")
    needed = {extra for path in workflows.glob("*.yml")
              for extras in line.findall(path.read_text())
              for extra in extras.split(",")}
    # What one extra brings of another, as dev brings the structures.
    needed -= set(re.findall(r"'music\[(\w+)\]'",
                             (ROOT / "pyproject.toml").read_text()))
    assert {"dev", "docs", "mcp", "sstim"} <= needed
    for document in ("README.md", "AGENTS.md", "RELEASING.md"):
        (extras,) = line.findall((ROOT / document).read_text())
        assert needed <= set(extras.split(",")), document


def test_agents_md_names_only_paths_that_exist():
    text = (ROOT / "AGENTS.md").read_text()
    for path in re.findall(r"`((?:music|docs|tests|tools|plugins|examples)"
                           r"/[\w/.]*)`", text):
        assert (ROOT / path).exists(), path


# --- The Claude Code plugin --------------------------------------------------

def test_the_marketplace_lists_the_plugin_by_its_own_name():
    marketplace = json.loads(
        (ROOT / ".claude-plugin" / "marketplace.json").read_text())
    (entry,) = marketplace["plugins"]
    manifest = json.loads(
        (ROOT / entry["source"] / ".claude-plugin" / "plugin.json")
        .read_text())
    assert entry["name"] == manifest["name"] == marketplace["name"] == "music"
    assert re.fullmatch(r"\d+\.\d+\.\d+", manifest["version"])


def test_the_plugin_starts_the_server_the_package_installs():
    servers = json.loads((PLUGIN / ".mcp.json").read_text())["mcpServers"]
    assert servers == {"music": {
        "command": "uvx", "args": ["--from", "music[mcp]", "music-mcp"]}}
    pyproject = (ROOT / "pyproject.toml").read_text()
    assert "music-mcp = 'music.mcp:main'" in pyproject
    assert "], mcp = [" in pyproject


def test_the_skill_names_itself_as_its_folder_does():
    meta = _frontmatter(SKILL.read_text())
    assert meta["name"] == SKILL.parent.name
    assert 0 < len(meta["description"]) <= 1024


def test_every_example_in_the_skill_runs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    namespace: dict = {}
    blocks = _fenced(SKILL.read_text(), "python")
    assert len(blocks) == 3
    for index, block in enumerate(blocks):
        exec(compile(textwrap.dedent(block), f"SKILL.md[{index}]", "exec"),
             namespace)
    assert {path.name for path in tmp_path.iterdir()} == {
        "melody.wav", "chord.wav"}


# --- llms.txt ----------------------------------------------------------------

def _linked_pages():
    return [link[len(SITE):] for link in re.findall(
        r"\]\((https://ttm\.github\.io/music/[^)]*)\)", LLMS.read_text())]


def test_llms_txt_opens_as_the_format_asks():
    lines = LLMS.read_text().splitlines()
    assert lines[0] == "# music"
    assert lines[2].startswith("> Extreme-fidelity sound synthesis")


@pytest.mark.parametrize("page", _linked_pages())
def test_llms_txt_links_only_to_pages_that_exist(page):
    assert page.endswith(".html")
    assert (DOCS / page.replace(".html", ".rst")).is_file()


def test_llms_txt_lists_every_page():
    pages = {path.relative_to(DOCS).with_suffix(".html").as_posix()
             for path in [*DOCS.glob("*.rst"), *DOCS.glob("recipes/*.rst")]}
    assert set(_linked_pages()) == pages


def test_the_site_serves_llms_txt_from_its_root():
    assert 'html_extra_path = ["_extra"]' in (DOCS / "conf.py").read_text()
