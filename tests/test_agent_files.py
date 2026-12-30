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
    for stopped while collecting, and the documentation did not build. The
    two bring those extras themselves now."""
    workflows = ROOT / ".github" / "workflows"
    if not workflows.is_dir():
        pytest.skip("the source distribution does not carry .github/")
    line = re.compile(r"pip install -e '\.\[([\w,]+)\]'")
    needed = {extra for path in workflows.glob("*.yml")
              for extras in line.findall(path.read_text())
              for extra in extras.split(",")}
    assert {"dev", "docs", "singing", "sstim"} <= needed
    declared = (ROOT / "pyproject.toml").read_text()
    brings = {extra: set(others.split(",")) for extra, others in re.findall(
        r"\b(\w+) = \[\n(?:    #.*\n)*    'music\[([\w,]+)\]'", declared)}
    assert set(brings) == {"dev", "docs"}
    for document in ("README.md", "AGENTS.md", "RELEASING.md"):
        (extras,) = line.findall((ROOT / document).read_text())
        installed = set(extras.split(","))
        installed |= {other for extra in installed
                      for other in brings.get(extra, ())}
        assert needed <= installed, document


def test_the_versions_ci_runs_are_the_ones_named_everywhere():
    """In the classifiers, which an installer shows, and in the prose."""
    workflow = ROOT / ".github" / "workflows" / "ci.yml"
    if not workflow.is_file():
        pytest.skip("the source distribution does not carry .github/")
    (matrix,) = re.findall(r"python-version: \[(.*)\]", workflow.read_text())
    versions = re.findall(r"3\.\d+", matrix)
    declared = (ROOT / "pyproject.toml").read_text()
    assert re.findall(r"Python :: (3\.\d+)'", declared) == versions
    assert f"requires-python = '>={versions[0]}'" in declared
    for document in ("README.md", "AGENTS.md", "CONTRIBUTING.md",
                     "ASSESSMENT.md"):
        text = " ".join((ROOT / document).read_text().split())
        ranges = set(re.findall(
            r"on \**Python (3\.\d+) (?:to|through) (3\.\d+)", text))
        assert ranges == {(versions[0], versions[-1])}, document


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


# --- The MCP Registry --------------------------------------------------------

def test_the_registry_s_entry_is_this_package():
    entry = json.loads((ROOT / "server.json").read_text())
    pyproject = (ROOT / "pyproject.toml").read_text()
    version = re.search(r"^version = '([^']+)'", pyproject, re.M).group(1)
    (package,) = entry["packages"]
    assert entry["version"] == package["version"] == version
    assert (package["registryType"], package["identifier"]) == (
        "pypi", "music")
    assert package["transport"] == {"type": "stdio"}
    assert 0 < len(entry["description"]) <= 100
    page = entry["websiteUrl"].removeprefix(SITE).replace(".html", ".rst")
    assert (DOCS / page).is_file()


def test_the_registry_finds_the_server_s_name_in_the_readme():
    """It reads the README on PyPI for the name, alone in its comment, to
    know that the package's owner is the one who lists it."""
    name = json.loads((ROOT / "server.json").read_text())["name"]
    assert name == "io.github.ttm/music"
    readme = (ROOT / "README.md").read_text()
    assert readme.count("mcp-name:") == 1
    assert f"<!-- mcp-name: {name} -->\n" in readme


def test_the_registry_s_clients_run_a_command_that_exists():
    """`uvx --with 'music[mcp]' music mcp`: uvx runs the command that has
    the package's name, and the first argument starts the server."""
    (package,) = json.loads((ROOT / "server.json").read_text())["packages"]
    assert package["runtimeHint"] == "uvx"
    (extra,) = package["runtimeArguments"]
    assert (extra["name"], extra["value"]) == ("--with", "music[mcp]")
    first, out = package["packageArguments"]
    assert (first["type"], first["value"]) == ("positional", "mcp")
    assert out["name"] == "--out" and not out["isRequired"]
    pyproject = (ROOT / "pyproject.toml").read_text()
    assert "\nmusic = 'music.__main__:main'\n" in pyproject


def test_the_registry_s_workflow_asks_for_no_more_than_it_needs():
    path = ROOT / ".github" / "workflows" / "mcp-registry.yml"
    if not path.exists():
        pytest.skip("the source distribution does not carry .github/")
    text = path.read_text()
    assert "secrets." not in text
    assert re.search(r"SHA256: [0-9a-f]{64}\n", text)
    assert "sha256sum --check --strict" in text
    assert "contents: write" not in text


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
