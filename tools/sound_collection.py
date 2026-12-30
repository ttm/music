#!/usr/bin/env python3
"""The sound collection: ready-made sounds, with the values that made them.

Tones, sweeps, noises, beats, amplitude-modulated tones, headphone checks
and the Shepard tones of a published experiment, as WAV files that a study
can use and cite without computing anything. Nothing here says how a sound
is made: the sounds are the code blocks of ``docs/sound_maker.rst``, run with
the values listed below, and the functions of the recipes on published
stimuli. Each file has a row in ``manifest.csv`` with its values, what was
measured in it and its SHA-256.

    python tools/sound_collection.py FOLDER            # make the files
    python tools/sound_collection.py FOLDER --deposit  # say what Zenodo gets
    python tools/sound_collection.py FOLDER --deposit --write

The last one creates the record on Zenodo and publishes it, which cannot be
taken back. It needs ``ZENODO_TOKEN``, as ``tools/zenodo_sync.py`` does.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import textwrap
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tools import listen, zenodo_sync  # noqa: E402

VERSION = "1.0"
NAME = f"music-sound-collection-{VERSION}"
TITLE = ("Reference sounds for listening experiments and audio tests, "
         "computed with music")
MAKER = ROOT / "docs" / "sound_maker.rst"
SITE = "https://ttm.github.io/music/"

#: The concept DOI of the package, and the studies whose stimuli are here.
PACKAGE_DOI = "10.5281/zenodo.22151793"
STUDIES = {
    "headphone_huggins": "10.3758/s13428-020-01514-0",
    "headphone_antiphase": "10.3758/s13414-017-1361-2",
    "beats": "10.1523/ENEURO.0232-19.2020",
    "shepard_tones": "10.1111/ejn.70624",
}


def maker_blocks():
    """The sound maker's blocks of code, by the name of the file each
    writes."""
    found = re.findall(
        r"^\.\. container:: maker\n\n {3}\.\. code-block:: python\n\n"
        r"((?: {6}[^\n]*\n|\n)+)", MAKER.read_text(encoding="utf-8"), re.M)
    codes = [textwrap.dedent(code).strip("\n") + "\n" for code in found]
    return {re.search(r'"(\w+)\.wav"', code).group(1): code
            for code in codes}


def fill(code, values):
    """The code with these values, as the page's controls write them in."""
    for name, value in values.items():
        written = f'"{value}"' if isinstance(value, str) else repr(value)
        code, count = re.subn(rf"^{name} = \S+", f"{name} = {written}", code,
                              flags=re.M)
        if count != 1:
            raise ValueError(f"the code has {count} lines that set {name!r}")
    return code


def _made(block, folder, names, **fixed):
    """Files of one block: each name, and the values that differ."""
    return [(f"{folder}/{name}.wav", block, {**fixed, **values})
            for name, values in names.items()]


#: Each file the sound maker's code writes: its path, block and values. What
#: is not given keeps the value the page has.
FILES = [
    *_made("tone", "tones", {
        f"tone_{hertz}Hz": {"frequency": float(hertz)}
        for hertz in (125, 250, 500, 1000, 2000, 4000, 8000)}),
    *_made("tone", "tones", {
        "reference_1000Hz_30s": {"frequency": 1000.0, "seconds": 30.0}}),
    *_made("sweep", "sweeps", {
        "sweep_exponential_20-20000Hz_5s": {},
        "sweep_exponential_20-20000Hz_10s": {"seconds": 10.0},
        "sweep_linear_20-20000Hz_10s": {"shape": "linear",
                                        "seconds": 10.0}}),
    *_made("noise", "noises", {
        f"noise_{colour}": {"colour": colour}
        for colour in ("white", "pink", "brown", "blue", "violet")},
        seconds=10.0),
    *_made("beat", "beats", {
        f"beat_{kind}_{rate}Hz": {"kind": kind, "beat": float(rate)}
        for rate in (7, 40)
        for kind in ("binaural", "monaural", "isochronic")}),
    *_made("am_tone", "am_tones", {
        f"am_1000Hz_{rate}Hz": {"modulation": float(rate)}
        for rate in (4, 10, 40, 80)}, seconds=5.0),
    *_made("headphone_check", "headphone_huggins", {
        f"huggins_{trial + 1:02d}_{1 + trial % 3}": {
            "target": 1 + trial % 3, "seed": trial + 1}
        for trial in range(12)}),
]


@contextlib.contextmanager
def _settings_kept(folder="."):
    """Work in `folder`, and leave the package's rate and table reading,
    and the folder worked in, as they were."""
    import music

    rate, reading = music.get_sample_rate(), music.get_table_reading()
    before = os.getcwd()
    os.chdir(folder)
    try:
        yield
    finally:
        os.chdir(before)
        music.set_sample_rate(rate)
        music.set_table_reading(reading)


def run_block(name, values, folder):
    """Run one of the sound maker's blocks, and return the file it wrote."""
    with _settings_kept(folder):
        exec(compile(fill(maker_blocks()[name], values), name, "exec"), {})
    return Path(folder) / f"{name}.wav"


def _recipe(name):
    """What the first block of a recipe that defines `name` defines."""
    pages = {"shepard": "shepard_oddball",
             "antiphase_trial": "headphone_check"}
    page = listen.RECIPES / f"{pages[name]}.rst"
    (code, *_) = (block.code for block in listen.blocks(page=page)
                  if f"def {name}(" in block.code)
    names: dict = {}
    with _settings_kept():
        exec(compile(code, page.name, "exec"), names)
    return names[name]


def make(folder):
    """Write every sound into `folder`; the manifest's rows."""
    import music

    folder = Path(folder)
    rows = []

    def add(path, sound, values):
        rows.append({"file": path, "sound": sound,
                     "values": json.dumps(values), **measured(folder / path)})

    with tempfile.TemporaryDirectory() as scratch:
        for path, block, values in FILES:
            (folder / path).parent.mkdir(parents=True, exist_ok=True)
            written = run_block(block, values, scratch)
            (folder / path).write_bytes(written.read_bytes())
            shown = dict(re.findall(r"^(\w+) = (\S+) +# ",
                                    fill(maker_blocks()[block], values),
                                    re.M))
            add(path, block, {name: json.loads(value)
                              for name, value in shown.items()})

    trial = _recipe("antiphase_trial")
    (folder / "headphone_antiphase").mkdir(exist_ok=True)
    for order in ("STF", "SFT", "TSF", "TFS", "FST", "FTS"):
        place = 1 + order.index("T")
        path = f"headphone_antiphase/antiphase_{order}_{place}.wav"
        # The standard at the level of the tones: the recipe's peaks at 0.99.
        music.write_wav_stereo(trial(order) * np.sqrt(2) / 10 / 0.99,
                               str(folder / path),
                               sample_rate=44100, bit_depth=24,
                               normalize=False)
        add(path, "antiphase_trial", {"order": order, "target": place})

    # In 16 bits, as the files of the study, which these are to one step.
    # Full scale is 32,767 there, and 32,768 in this package's files.
    tone = _recipe("shepard")
    (folder / "shepard_tones").mkdir(exist_ok=True)
    for number in range(36):
        path = f"shepard_tones/shepard_{number + 1:02d}of36.wav"
        music.write_wav_mono(tone(number) * 32767 / 32768, str(folder / path),
                             sample_rate=44100, normalize=False)
        add(path, "shepard", {"i": number})
    return rows


def measured(path):
    """What a file holds: its format, its levels and its hash."""
    import soundfile

    sound, rate = soundfile.read(str(path), always_2d=True)
    rms = 20 * np.log10(np.sqrt(np.mean(sound ** 2, axis=0)))
    return {
        "sample_rate": rate,
        "bits": int(soundfile.info(str(path)).subtype.removeprefix("PCM_")),
        "channels": sound.shape[1],
        "samples": len(sound),
        "seconds": len(sound) / rate,
        "peak_dbfs": round(float(20 * np.log10(np.abs(sound).max())), 2),
        "rms_dbfs": " ".join(f"{level:.2f}" for level in rms),
        "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
    }


def readme(rows, doi="the DOI of this record"):
    """The collection's README: what each folder holds and how to cite."""
    import music

    counts = {}
    for row in rows:
        top = row["file"].split("/")[0]
        counts[top] = counts.get(top, 0) + 1
    says = {
        "tones": "sine tones from 125 to 8000 Hz, one second each, and a "
                 "reference tone of 1000 Hz that lasts 30 s",
        "sweeps": "sine sweeps from 20 Hz to 20 kHz, exponential and linear",
        "noises": "ten seconds of white, pink, brown, blue and violet noise, "
                  "20 Hz to 20 kHz",
        "beats": "binaural, monaural and isochronic beats of 7 and 40 Hz on "
                 "a 400 Hz carrier, the binaural and monaural ones with the "
                 "frequencies of Orozco Perez et al. (2020)",
        "am_tones": "a 1000 Hz tone, fully modulated in amplitude at 4, 10, "
                    "40 and 80 Hz",
        "headphone_huggins": "trials of the Huggins pitch headphone check of "
                             "Milne et al. (2021), newly drawn",
        "headphone_antiphase": "the six orders of the anti-phase headphone "
                               "check of Woods et al. (2017): S is the "
                               "standard, T the quieter target, F the foil",
        "shepard_tones": "the 36 Shepard tones of Roeber and O'Shea (2026), "
                         "computed from their description and checked "
                         "against the study's files",
    }
    assert set(says) == set(counts)
    table = "\n".join(f"| `{name}/` | {counts[name]} | {says[name]} |"
                      for name in says)
    studies = "\n".join(f"- `{name}/`: https://doi.org/{study}"
                        for name, study in STUDIES.items())
    return f"""# {TITLE}

Version {VERSION}. {len(rows)} WAV files computed by the Python package
[music](https://github.com/ttm/music), version {music.__version__}, from
values that are written down, for anyone who needs a sound to be exactly what
its description says: listening experiments, teaching, and tests of audio
software and equipment.

| Folder | Files | What it holds |
|---|---|---|
{table}

In the names of the headphone checks, the last digit is the interval that
holds the target.

`manifest.csv` has a row for each file: the values that made it, its sample
rate, bits, channels and length, its peak and RMS in decibels relative to
full scale, measured in the file, and its SHA-256.

## Before you play them

The levels are digital. How loud a file is depends on your amplifier and
headphones, so start low, and calibrate if the level matters to your study.
The Shepard tones reach full scale, as the study's do, and are 10 dB stronger
than the tones and 20 dB stronger than the noises. The isochronic beats go on
and off at once, so each edge clicks.
Play the headphone checks and the binaural beats over headphones, from
lossless files. The collection describes sounds and makes no claim about what
they do to a listener.

## Making others, or these again

The [sound maker]({SITE}sound_maker.html) computes the sounds of the first
six folders at any values, in a browser, with nothing to install, and shows
the code. `code/` holds that code as it was for these files: put a row's
values in, run it with `music` installed, and you have the row's file. The
other two folders come from the pages on [the headphone
check]({SITE}recipes/headphone_check.html) and [the Shepard
tones]({SITE}recipes/shepard_oddball.html).

## Citing

Renato Fabbri ({_year()}). *{TITLE}* (version {VERSION}). Zenodo.
https://doi.org/{doi}

Four folders follow published studies. If you use them, cite the study too:

{studies}

None of the studies' own files are here, and their authors had no part in
this collection.

## Licence

Creative Commons Attribution 4.0 International (CC BY 4.0),
https://creativecommons.org/licenses/by/4.0/
"""


def _year():
    import datetime

    return datetime.datetime.now(datetime.timezone.utc).year


def build(folder, doi=None):
    """Make the whole collection in `folder`, and return its rows."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if any(folder.iterdir()):
        raise SystemExit(f"{folder} is not empty: give a new folder")
    rows = make(folder)
    with open(folder / "manifest.csv", "w", newline="",
              encoding="utf-8") as table:
        writer = csv.DictWriter(table, fieldnames=list(rows[0]),
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (folder / "code").mkdir()
    for name, code in maker_blocks().items():
        (folder / "code" / f"{name}.py").write_text(code, encoding="utf-8")
    text = readme(rows, doi) if doi else readme(rows)
    (folder / "README.md").write_text(text, encoding="utf-8")
    return rows


def pack(folder, archive):
    """One archive of the folder, the same bytes each time it is made."""
    folder = Path(folder)
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as made:
        for path in sorted(folder.rglob("*")):
            if path.is_file():
                entry = zipfile.ZipInfo(
                    f"{NAME}/{path.relative_to(folder).as_posix()}",
                    date_time=(2026, 1, 1, 0, 0, 0))
                entry.compress_type = zipfile.ZIP_DEFLATED
                entry.external_attr = 0o644 << 16
                made.writestr(entry, path.read_bytes())


def record_metadata():
    """What the record on Zenodo says of itself."""
    author = json.loads((ROOT / ".zenodo.json").read_text())["creators"][0]
    return {
        "title": TITLE,
        "upload_type": "dataset",
        "version": VERSION,
        "language": "eng",
        "access_right": "open",
        "license": "cc-by-4.0",
        "creators": [{"name": author["name"], "orcid": author["orcid"],
                      "affiliation": author["affiliation"]}],
        "description":
            "<p>Ready-made WAV files for listening experiments, teaching and "
            "tests of audio software: tones, sweeps, noises, binaural, "
            "monaural and isochronic beats, amplitude-modulated tones, "
            "trials of two headphone checks, and the 36 Shepard tones of a "
            "published experiment. The Python package music computed each "
            "from values that the manifest lists, beside its measured level "
            "and its SHA-256.</p><p>To make others, at any values and with "
            f"nothing to install, use the <a href=\"{SITE}sound_maker.html\">"
            "sound maker</a>. Four folders follow published studies, which "
            "the README names and asks you to cite; none of the studies' own "
            "files are included.</p>",
        "keywords": ["auditory stimuli", "psychoacoustics", "psychophysics",
                     "test signals", "pure tone", "sine sweep", "noise",
                     "binaural beats", "Shepard tones", "Huggins pitch",
                     "headphone check"],
        "communities": [{"identifier": "biosyncare"}],
        "related_identifiers": [
            {"identifier": PACKAGE_DOI, "relation": "isCompiledBy",
             "resource_type": "software"},
            *({"identifier": study, "relation": "references",
               "resource_type": "publication-article"}
              for study in STUDIES.values())],
    }


def deposit(folder, token, request=zenodo_sync.request, put=None):
    """Create the record, with its own DOI in its README, and publish it."""
    put = _put if put is None else put
    draft = request("/deposit/depositions", method="POST", payload={},
                    token=token)
    doi = draft["metadata"]["prereserve_doi"]["doi"]
    rows = build(folder, doi)
    archive = Path(folder).parent / f"{NAME}.zip"
    pack(folder, archive)
    for path in (archive, Path(folder) / "README.md",
                 Path(folder) / "manifest.csv"):
        put(f"{draft['links']['bucket']}/{path.name}", path, token)
    place = f"/deposit/depositions/{draft['id']}"
    request(place, method="PUT", token=token,
            payload={"metadata": record_metadata()})
    request(f"{place}/actions/publish", method="POST", token=token)
    return doi, rows


def _put(url, path, token):
    import urllib.request

    asked = urllib.request.Request(
        url, data=Path(path).read_bytes(), method="PUT",
        headers={"Authorization": f"Bearer {token}",
                 "Content-Type": "application/octet-stream"})
    with urllib.request.urlopen(
            asked, timeout=600, context=zenodo_sync.ssl_context()) as answer:
        answer.read()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("folder", type=Path, help="a new or empty folder")
    parser.add_argument("--deposit", action="store_true",
                        help="say what the record on Zenodo would hold")
    parser.add_argument("--write", action="store_true",
                        help="with --deposit, create the record and publish "
                             "it, for good")
    options = parser.parse_args(argv)
    if options.write and not options.deposit:
        parser.error("--write goes with --deposit")
    if options.write:
        token = os.environ.get("ZENODO_TOKEN")
        if not token:
            parser.error("--write needs ZENODO_TOKEN")
        doi, rows = deposit(options.folder, token)
        print(f"published {len(rows)} sounds: https://doi.org/{doi}")
        return
    rows = build(options.folder)
    size = sum((options.folder / row["file"]).stat().st_size for row in rows)
    print(f"{len(rows)} sounds, {size / 1e6:.1f} MB, in {options.folder}")
    if options.deposit:
        archive = options.folder.parent / f"{NAME}.zip"
        pack(options.folder, archive)
        print(f"would upload {archive.name}, "
              f"{archive.stat().st_size / 1e6:.1f} MB, README.md and "
              f"manifest.csv, and publish this record:")
        print(json.dumps(record_metadata(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
