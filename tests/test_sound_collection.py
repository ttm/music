"""The sound collection is what its manifest and its README say.

`tools/sound_collection.py` makes the files that Zenodo keeps for good, so
the whole collection is made here once, read back, and compared with the
code and the values its manifest gives. The upload is rehearsed against a
stand-in: nothing here reaches the network.
"""
import csv
import hashlib
import json
import pathlib
import re
import zipfile

import numpy as np
import pytest
import soundfile

import music
from tools import sound_collection as collection

FIXTURES = pathlib.Path(__file__).parent / "fixtures" / "roeber_oshea_2026"


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    folder = tmp_path_factory.mktemp("collection") / "sounds"
    before = music.get_sample_rate(), music.get_table_reading()
    collection.build(folder)
    assert (music.get_sample_rate(), music.get_table_reading()) == before
    with open(folder / "manifest.csv", encoding="utf-8") as table:
        return folder, list(csv.DictReader(table))


def test_every_file_has_a_row_and_every_row_a_file(made):
    folder, rows = made
    files = {path.relative_to(folder).as_posix()
             for path in folder.rglob("*.wav")}
    assert files == {row["file"] for row in rows}
    assert len(rows) == len(files) == 80


def test_the_rows_say_what_the_files_hold(made):
    folder, rows = made
    for row in rows:
        path = folder / row["file"]
        info = soundfile.info(str(path))
        assert info.samplerate == int(row["sample_rate"])
        assert info.channels == int(row["channels"])
        assert info.subtype == f"PCM_{row['bits']}"
        assert info.duration == pytest.approx(float(row["seconds"]))
        assert row["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        sound, _ = soundfile.read(str(path), always_2d=True)
        assert np.abs(sound).max() < 1
        assert float(row["peak_dbfs"]) == pytest.approx(
            20 * np.log10(np.abs(sound).max()), abs=0.01)


def test_a_row_s_values_in_the_collection_s_code_make_the_file_again(
        made, tmp_path, monkeypatch):
    """What the README tells the reader to do."""
    folder, rows = made
    monkeypatch.chdir(tmp_path)
    picked = {row["sound"]: row for row in rows
              if (folder / "code" / f"{row['sound']}.py").exists()}
    assert set(picked) == set(collection.maker_blocks())
    before = music.get_table_reading()
    try:
        for sound, row in picked.items():
            code = (folder / "code" / f"{sound}.py").read_text()
            exec(collection.fill(code, json.loads(row["values"])), {})
            assert (tmp_path / f"{sound}.wav").read_bytes() == (
                folder / row["file"]).read_bytes()
    finally:
        music.set_table_reading(before)


@pytest.mark.parametrize("number", [1, 21])
def test_the_shepard_tones_are_the_study_s_to_one_step(made, number):
    folder, _ = made
    ours, theirs = (soundfile.read(str(path), dtype="int16")[0].astype(int)
                    for path in (
                        folder / f"shepard_tones/shepard_{number:02d}of36.wav",
                        FIXTURES / f"{number:02d}of36.wav"))
    assert np.abs(ours - theirs).max() <= 1
    assert np.mean(ours == theirs) > 0.99


def test_the_headphone_trials_hold_the_target_their_names_say(made):
    folder, rows = made
    for row in rows:
        if not row["file"].startswith("headphone"):
            continue
        sound, rate = soundfile.read(str(folder / row["file"]))
        place = int(row["file"][-5])
        assert json.loads(row["values"])["target"] == place
        every = 2 * rate if "huggins" in row["file"] else 3 * rate // 2
        parts = [sound[i * every:i * every + rate] for i in range(3)]
        odd = [np.abs(part[:, 0] - part[:, 1]).max() > 0 if "huggins" in
               row["file"] else np.abs(part).max() < 0.1 for part in parts]
        assert odd == [i + 1 == place for i in range(3)]


def test_nothing_but_the_study_s_own_level_is_near_full_scale(made):
    _, rows = made
    for row in rows:
        loudest = max(map(float, row["rms_dbfs"].split()))
        level = {"shepard_tones": -10, "tones": -20, "noises": -30}.get(
            row["file"].split("/")[0])
        if level:
            assert loudest == pytest.approx(level, abs=0.1)
        else:
            assert loudest < -19.9


def test_the_readme_counts_the_files_and_names_the_studies(made):
    folder, rows = made
    text = (folder / "README.md").read_text(encoding="utf-8")
    assert f"{len(rows)} WAV files" in text
    counted = {name: int(count) for name, count in re.findall(
        r"^\| `(\w+)/` \| (\d+) \|", text, re.M)}
    assert sum(counted.values()) == len(rows)
    for name, study in collection.STUDIES.items():
        assert name in counted and f"https://doi.org/{study}" in text


def test_a_folder_with_something_in_it_is_left_alone(tmp_path):
    (tmp_path / "mine.txt").write_text("keep")
    with pytest.raises(SystemExit, match="not empty"):
        collection.build(tmp_path)
    assert [path.name for path in tmp_path.iterdir()] == ["mine.txt"]


def test_the_archive_is_the_folder_and_the_same_each_time(made, tmp_path):
    folder, rows = made
    first, second = tmp_path / "a.zip", tmp_path / "b.zip"
    collection.pack(folder, first)
    collection.pack(folder, second)
    assert first.read_bytes() == second.read_bytes()
    with zipfile.ZipFile(first) as archive:
        names = archive.namelist()
        assert archive.testzip() is None
    assert all(name.startswith(f"{collection.NAME}/") for name in names)
    assert len(names) == len(rows) + 2 + len(collection.maker_blocks())


def test_the_record_is_published_last_and_names_its_own_doi(
        tmp_path, monkeypatch):
    """The order matters: published, a record's files are there for good."""
    monkeypatch.setattr(collection, "FILES", collection.FILES[:1])
    monkeypatch.setattr(collection, "readme",
                        lambda rows, doi="none": f"cite {doi}")
    done = []

    def request(path, *, method="GET", payload=None, token=None):
        assert token == "key"
        done.append((method, path))
        if path.endswith("depositions"):
            return {"id": 7, "links": {"bucket": "https://bucket"},
                    "metadata": {"prereserve_doi": {"doi": "10.5281/z.7"}}}
        if method == "PUT":
            assert payload == {"metadata": collection.record_metadata()}
        return {}

    def put(url, path, token):
        assert token == "key"
        done.append(("FILE", url))
        if path.name == "README.md":
            assert path.read_text() == "cite 10.5281/z.7"

    doi, _ = collection.deposit(tmp_path / "sounds", "key", request, put)
    assert doi == "10.5281/z.7"
    assert done == [
        ("POST", "/deposit/depositions"),
        ("FILE", f"https://bucket/{collection.NAME}.zip"),
        ("FILE", "https://bucket/README.md"),
        ("FILE", "https://bucket/manifest.csv"),
        ("PUT", "/deposit/depositions/7"),
        ("POST", "/deposit/depositions/7/actions/publish")]


def test_the_record_s_metadata_credits_the_studies():
    said = collection.record_metadata()
    related = {entry["identifier"]: entry["relation"]
               for entry in said["related_identifiers"]}
    assert related.pop(collection.PACKAGE_DOI) == "isCompiledBy"
    assert related == dict.fromkeys(collection.STUDIES.values(), "references")
    assert said["license"] == "cc-by-4.0"


@pytest.mark.parametrize("arguments, message", [
    (["--write"], "goes with --deposit"),
    (["--deposit", "--write"], "needs ZENODO_TOKEN")])
def test_publishing_is_never_the_default(
        arguments, message, tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("ZENODO_TOKEN", raising=False)
    monkeypatch.setattr(collection, "deposit", lambda *_: pytest.fail("no"))
    with pytest.raises(SystemExit):
        collection.main([str(tmp_path / "new"), *arguments])
    assert message in capsys.readouterr().err
