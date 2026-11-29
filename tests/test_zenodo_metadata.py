""".zenodo.json has to satisfy Zenodo's release-time validator.

A malformed field there does not degrade the deposit, it *fails the
archive*: 1.2.0's first two attempts died with "Extra metadata load
failed" because ``dates`` used the REST API's shape -- ``date`` and a
lowercase type -- in a file that Zenodo validates against its legacy
schema, which wants ``start`` and a capitalised one.

Nothing catches that until a release has already gone out, so these
check statically what the validator would have said.
"""

import json
import pathlib
import re

import pytest

ZENODO = pathlib.Path(__file__).parent.parent / ".zenodo.json"

#: Keys Zenodo's legacy deposit metadata accepts, plus custom_fields,
#: which the REST API reads and the ingestion tolerates.
KNOWN_KEYS = {
    "upload_type", "publication_type", "image_type", "publication_date",
    "title", "creators", "description", "access_right", "license",
    "embargo_date", "access_conditions", "doi", "prereserve_doi",
    "keywords", "notes", "related_identifiers", "contributors",
    "references", "communities", "grants", "subjects", "version",
    "language", "locations", "dates", "method", "custom_fields",
}

#: The four the legacy schema documents for a date entry.
DATE_TYPES = {"Collected", "Valid", "Withdrawn", "Created"}


@pytest.fixture(scope="module")
def metadata():
    return json.loads(ZENODO.read_text())


def test_every_key_is_one_zenodo_knows(metadata):
    unknown = set(metadata) - KNOWN_KEYS
    assert not unknown, f"Zenodo will not recognise {sorted(unknown)}"


def test_dates_use_the_shape_the_ingestion_validates(metadata):
    """Regression: `date` and a lowercase type failed the whole archive."""
    for entry in metadata.get("dates", []):
        assert "start" in entry, (
            f"{entry} needs 'start'; 'date' is the REST API's spelling"
        )
        assert "date" not in entry, f"{entry} must not use 'date'"
        assert entry.get("type") in DATE_TYPES, (
            f"{entry.get('type')!r} is not one of {sorted(DATE_TYPES)}"
        )


def test_creators_and_contributors_are_named_family_first(metadata):
    """Zenodo reads these family-name-first, which is how a contributor
    once ended up recorded with his given name as his surname. An
    organisation has no family name, and is exempt only by being listed
    as one."""
    from tools.zenodo_sync import ORGANISATIONS

    for group in ("creators", "contributors"):
        for person in metadata.get(group, []):
            if person["name"] in ORGANISATIONS:
                continue
            assert "," in person["name"], (
                f"{person['name']!r} should read 'Family, Given'"
            )


def test_an_organisation_is_sent_as_one():
    """BioSynCare is a sponsor, not a person whose surname is BioSynCare."""
    from tools.zenodo_sync import as_person, describe

    sponsor = as_person({"name": "BioSynCare", "type": "Sponsor"})
    assert sponsor == {
        "person_or_org": {"type": "organizational", "name": "BioSynCare"},
        "role": {"id": "sponsor"},
    }
    shown = describe({"title": "music", "contributors": [sponsor],
                      "subjects": []})
    assert "contributor   BioSynCare  [sponsor]" in shown


def test_subjects_carry_a_scheme_and_a_resolvable_identifier(metadata):
    for entry in metadata.get("subjects", []):
        assert entry["scheme"] and entry["term"]
        assert entry["identifier"].startswith("http"), entry


# --------------------------------------------------------------------------
# The release notes that go onto the archival record
# --------------------------------------------------------------------------

def test_the_release_notes_are_summarised_rather_than_reproduced():
    """The record gets the headlines; the changelog keeps the reasoning.

    1.5.0 put fourteen thousand characters of changelog on its Zenodo
    landing page. This repository writes an entry as a bolded headline and
    then several paragraphs of why, which is right for a file a maintainer
    reads and wrong for a record someone lands on.
    """
    from tools.zenodo_sync import changelog_section, summarise

    notes = changelog_section("1.5.0")
    assert notes is not None
    summary = summarise(notes)

    assert len(summary) < len(notes) / 3
    assert "CHANGELOG.md" in summary          # the rest is a link away


def test_a_wrapped_headline_survives_the_summary_whole():
    """A bullet runs over several source lines, and must not be cut at one.

    Reading the changelog a line at a time truncates a headline wherever
    the paragraph happened to wrap, which is what the first version of
    this did: it produced "the scales, chords and harmonic series of the
    MASS" and stopped.
    """
    from tools.zenodo_sync import summarise

    notes = (
        "### Added\n"
        "- **A thing**, which is described across\n"
        "  more than one line of the source file.\n"
        "\n"
        "  And then a paragraph of reasoning that should not appear.\n"
    )
    summary = summarise(notes)

    assert "described across more than one line" in summary
    assert "reasoning that should not appear" not in summary


@pytest.mark.parametrize("entry, headline", [
    ("- **A thing**, which goes on. Reasoning.\n",
     "- **A thing**, which goes on."),
    ("- **A thing,** which goes on. Reasoning.\n",
     "- **A thing,** which goes on."),
])
def test_a_headline_that_ends_mid_sentence_is_finished(entry, headline):
    """With the comma inside the bold, the record showed "A thing," and
    stopped; outside it, the sentence was already carried on."""
    from tools.zenodo_sync import summarise

    summary = summarise("### Fixed\n" + entry)
    assert headline in summary.splitlines()
    assert "Reasoning" not in summary


def test_the_upgrade_note_is_kept_whole():
    """It is the part a reader of the record needs in front of them."""
    from tools.zenodo_sync import summarise

    notes = (
        "### Note for anyone upgrading\n"
        "**Something changed.** Here is exactly what, at length, because a\n"
        "caller needs it before they upgrade rather than after.\n"
        "\n"
        "### Added\n"
        "- **A routine**, with paragraphs of reasoning below it.\n"
        "\n"
        "  The reasoning, which is dropped.\n"
    )
    summary = summarise(notes)

    assert "at length" in summary
    assert "before they upgrade" in summary
    assert "The reasoning, which is dropped" not in summary


def test_summarising_a_section_with_no_bullets_says_nothing_extra():
    from tools.zenodo_sync import summarise

    summary = summarise("### Added\n\nProse with no entries in it.\n")
    assert "Prose with no entries" not in summary
    assert "CHANGELOG.md" in summary


def test_an_entry_without_a_headline_is_reported_rather_than_dropped():
    """The summary keeps headlines only, so an entry without one vanished
    from the record without a word: four of eight at 1.8.1, and all
    eleven at 1.8.3 until the dry run was read."""
    from tools.zenodo_sync import unheaded_entries

    notes = (
        "### Note for anyone upgrading\n"
        "- Kept whole, so it needs no headline.\n"
        "\n"
        "### Fixed\n"
        "- **Headed.** And explained.\n"
        "  - A nested detail, which needs none.\n"
        "- Unheaded, and would be dropped.\n"
    )
    assert unheaded_entries(notes) == ["Unheaded, and would be dropped."]


def test_the_newest_changelog_section_gives_every_entry_a_headline():
    """Checked on every push rather than at release, where it is late."""
    from tools.zenodo_sync import changelog_section, unheaded_entries

    changelog = (ZENODO.parent / "CHANGELOG.md").read_text()
    newest = re.search(r"^## \[([^\]]+)\]", changelog, re.MULTILINE)
    assert unheaded_entries(changelog_section(newest.group(1))) == []


def test_the_sync_refuses_to_send_a_summary_that_drops_entries(monkeypatch):
    """1.8.1's section has four entries without headlines."""
    from tools import zenodo_sync

    monkeypatch.setattr(zenodo_sync, "latest_record_id", lambda: 1)
    monkeypatch.setattr(zenodo_sync, "record_version", lambda _: "v1.8.1")
    with pytest.raises(zenodo_sync.SyncError, match="4 changelog entries"):
        zenodo_sync.main([])


def test_bold_around_a_code_span_is_bold():
    from tools.zenodo_sync import _inline

    assert (_inline("**`render_oversampled` renders a generator,** then")
            == "<strong><code>render_oversampled</code> renders a "
               "generator,</strong> then")


def test_asterisks_inside_a_code_span_stay_asterisks():
    from tools.zenodo_sync import _inline

    assert (_inline("`2 ** (bit_depth - 1)` and **this** & [a](b)")
            == "<code>2 ** (bit_depth - 1)</code> and <strong>this</strong>"
               ' &amp; <a href="b">a</a>')


def test_no_headline_reaches_the_record_with_its_asterisks():
    """1.11.0's record showed three, each bold around a code span."""
    from tools.zenodo_sync import (changelog_section, markdown_to_html,
                                   summarise)

    changelog = (ZENODO.parent / "CHANGELOG.md").read_text()
    for version in re.findall(r"^## \[([^\]]+)\]", changelog, re.MULTILINE):
        notes = markdown_to_html(summarise(changelog_section(version)))
        assert "**" not in re.sub(r"<code>.*?</code>", "", notes), version
