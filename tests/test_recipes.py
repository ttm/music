"""Run the recipe pages, and hold their notebooks and links to them.

Each page under ``docs/recipes`` answers one question a search would
ask, with sounds and code. Its blocks, sounds and code alike, run here in
the order the page shows them, in one namespace for the page, as a
reader working down it would run them, in a scratch directory. Each sound
also runs on its own, as the documentation's build runs it, and must
leave what a page can play.

What the environment lacks is left out: the extra a sound names, RDFLib
for the SSTIM blocks. Two blocks never run here: the HRTF one fetches a
measured set from the network, which the suite does not use, and the
PsychoPy one needs PsychoPy and a sound device.

The sounds of every page are written into one folder of the built site,
so their names must differ across pages, the Listen page's included.
Each recipe with sounds has a notebook, written from its blocks by
``tools/listen.py``, and links to it in Colab.
"""
import importlib.util
import json
import re
import textwrap

import numpy as np
import pytest

from tools import listen

RECIPES = sorted(listen.RECIPES.glob("*.rst"))

_CODE = re.compile(
    r"^\.\. code-block:: python\n\n(?P<body>(?:(?:[ \t]+[^\n]*)?\n)+)", re.M)

#: Each page, and how many code blocks and sounds it holds, so a change of
#: a directive's formatting cannot leave this testing nothing.
PAGES = {
    "beats_and_control.rst": (2, 1),
    "binaural_beats.rst": (3, 4),
    "change_ringing.rst": (1, 2),
    "headphone_check.rst": (2, 2),
    "psychopy_bids.rst": (5, 1),
    "recorded_waveforms.rst": (3, 3),
    "shepard_oddball.rst": (2, 2),
    "shepard_tones.rst": (1, 2),
    "singing.rst": (0, 3),
    "sonification.rst": (1, 2),
    "spatial_audio.rst": (1, 2),
    "sweeps.rst": (4, 1),
    "temperament.rst": (2, 3),
    "test_signals.rst": (3, 2),
    "testing_audio_code.rst": (2, 1),
    "vibration.rst": (6, 2),
    "walking_cues.rst": (3, 2),
}

#: Blocks the suite never runs, by what marks them, and why.
NEVER = {"setup_hrtf": "fetches a measured HRTF set from the network",
         "from psychopy": "needs PsychoPy and a sound device"}


def _blocks(page):
    """The page's blocks in order: ``(kind, code, needs, name)``."""
    text = page.read_text()
    found = [(match.start(), "code",
              textwrap.dedent(match.group("body")).strip("\n"), (), None)
             for match in _CODE.finditer(text)]
    found += [(match.start(), "sound", block.code, block.needs, block.name)
              for match, block in zip(listen._SOUND.finditer(text),
                                      listen.blocks(page=page))]
    return [block[1:] for block in sorted(found)]


def _has(module):
    return importlib.util.find_spec(module) is not None


def _playable(sound, rate):
    assert rate == 44100
    assert np.isfinite(sound).all() and np.abs(sound).max() > 0
    assert 1 <= sound.shape[-1] / rate <= 20
    assert sound.ndim == 1 or sound.shape[0] == 2


def test_the_recipes_are_the_pages_this_test_knows():
    assert [page.name for page in RECIPES] == sorted(PAGES)


@pytest.mark.parametrize("page", RECIPES, ids=lambda page: page.stem)
def test_the_page_has_the_blocks_this_test_thinks_it_has(page):
    blocks = _blocks(page)
    kinds = [kind for kind, *_ in blocks]
    assert (kinds.count("code"), kinds.count("sound")) == PAGES[page.name]


@pytest.mark.parametrize("page, rdflib", [
    *[pytest.param(page, True, id=page.stem) for page in RECIPES],
    # CI's singing job has no rdflib, so it leaves out the blocks that
    # need it, and what they would have defined must not be needed later.
    *[pytest.param(page, False, id=f"{page.stem}-without-rdflib")
      for page in RECIPES
      if "music.stimulation.sstim" in page.read_text(encoding="utf-8")]])
def test_every_block_on_the_page_runs(page, rdflib, tmp_path, monkeypatch):
    import music

    work, alone = tmp_path / "page", tmp_path / "sound"
    work.mkdir()
    alone.mkdir()
    blocks = _blocks(page)
    last_code = max((index for index, (kind, *_) in enumerate(blocks)
                     if kind == "code"), default=-1)
    rate = music.get_sample_rate()
    namespace: dict = {}
    ran = 0
    for index, (kind, code, needs, name) in enumerate(blocks):
        if any(mark in code for mark in NEVER):
            continue
        if kind == "sound":
            if listen.missing(needs):
                continue
            monkeypatch.chdir(alone)
            _playable(*listen.run(code, name))
            assert list(alone.iterdir()) == [], f"{name} wrote a file"
            if index > last_code:
                ran += 1
                continue
        elif "music.stimulation.sstim" in code and not (
                rdflib and _has("rdflib")):
            continue
        monkeypatch.chdir(work)
        try:
            exec(compile(code, f"{page.name}[block {index}]", "exec"),
                 namespace)
        except Exception as error:  # pragma: no cover - the failure report
            pytest.fail(f"block {index} of {page.name} failed with "
                        f"{type(error).__name__}: {error}\n\n{code}")
        finally:
            music.set_sample_rate(rate)
        ran += 1
    if not ran:
        pytest.skip("every block here needs what this environment lacks")


def test_only_the_blocks_meant_to_be_left_out_are():
    left_out = {mark: [page.name for page in RECIPES
                       for kind, code, *_ in _blocks(page) if mark in code]
                for mark in NEVER}
    assert left_out == {"setup_hrtf": ["spatial_audio.rst"],
                        "from psychopy": ["psychopy_bids.rst"]}


def test_the_bids_recipe_writes_what_it_says(tmp_path, monkeypatch):
    if not _has("rdflib"):
        pytest.skip("the descriptions need the sstim extra")
    import soundfile

    monkeypatch.chdir(tmp_path)
    page = listen.RECIPES / "psychopy_bids.rst"
    namespace: dict = {}
    for kind, code, *_ in _blocks(page):
        if kind == "code" and "from psychopy" not in code:
            exec(compile(code, page.name, "exec"), namespace)
    dataset = tmp_path / "dataset"
    table = (dataset / "sub-01/beh/sub-01_task-beats_events.tsv").read_text()
    header, *rows = [line.split("\t") for line in table.splitlines()]
    assert header == ["onset", "duration", "trial_type", "stim_file",
                      "sstim_description"]
    assert len(rows) == 12
    sidecar = json.loads((dataset / "task-beats_events.json").read_text())
    assert set(sidecar) == set(header) - {"duration"}
    for onset, duration, kind, stim_file, description in rows:
        assert sidecar["trial_type"]["Levels"][kind]
        assert (dataset / "stimuli" / stim_file).is_file()
        assert (dataset / "stimuli" / description).is_file()
        info = soundfile.info(str(dataset / "stimuli" / stim_file))
        assert (info.samplerate, info.subtype, info.duration) == (
            48000, "PCM_24", float(duration))


def test_the_bids_recipe_gives_each_file_s_level_as_it_is(tmp_path,
                                                           monkeypatch):
    """The page quotes each stimulus's RMS; read them from the files."""
    import soundfile

    monkeypatch.chdir(tmp_path)
    page = listen.RECIPES / "psychopy_bids.rst"
    prose = " ".join(page.read_text().split())
    quoted = re.search(r"the binaural beat's RMS is (\d\.\d\d) in each ear, "
                       r"the monaural one's (\d\.\d\d) and the isochronic "
                       r"one's (\d\.\d\d)\.", prose)
    assert quoted, "the sentence giving the levels has changed"
    kind, code, *_ = next(block for block in _blocks(page)
                          if block[0] == "code")
    exec(compile(code, page.name, "exec"), {})
    folder = tmp_path / "dataset/stimuli/beats"
    for name, stated in zip(("binaural", "monaural", "isochronic"),
                            quoted.groups()):
        sound, _ = soundfile.read(str(folder / f"{name}.wav"),
                                  always_2d=True)
        rms = np.sqrt(np.mean(sound ** 2, axis=0))
        assert [f"{level:.2f}" for level in rms] == [stated] * len(rms)


def test_the_sweep_page_s_inverse_filter_makes_a_flat_pulse():
    """What the page says of the inverse filter, measured: the sweep and
    the filter make a pulse whose spectrum is flat where the sweep
    played, and without the filter's envelope the spectrum falls 3 dB an
    octave for the sweep and 3 dB for its reversal."""
    page = listen.RECIPES / "sweeps.rst"
    namespace: dict = {}
    for _, code, *_ in _blocks(page):
        exec(compile(code, page.name, "exec"), namespace)
    sound, inverse = namespace["sound"], namespace["inverse"]
    convolve, rate = namespace["convolve"], namespace["rate"]

    def level_db(pulse):
        freqs = np.fft.rfftfreq(len(pulse), 1 / rate)
        return freqs, 20 * np.log10(np.abs(np.fft.rfft(pulse)))

    # The fades thin the band's last few hertz at each end, so the
    # flatness is measured from 100 Hz to 15 kHz.
    freqs, flat = level_db(convolve(sound, inverse))
    inside = flat[(freqs >= 100) & (freqs <= 15000)]
    assert np.ptp(inside) < 0.5
    freqs, tilted = level_db(convolve(sound, sound[::-1]))
    octaves = np.log2(10000 / 100)
    fall = (tilted[np.argmin(np.abs(freqs - 100))]
            - tilted[np.argmin(np.abs(freqs - 10000))])
    assert fall / octaves == pytest.approx(6.02, abs=0.1)


def test_sound_names_differ_across_every_page():
    """The build writes every page's clips into one folder, by name."""
    names = [block.name for block in listen.blocks()]
    names += [name for page in RECIPES
              for kind, _, _, name in _blocks(page) if kind == "sound"]
    assert len(names) == len(set(names))


@pytest.mark.parametrize("page", RECIPES, ids=lambda page: page.stem)
def test_each_recipe_says_what_it_is_for_a_search(page):
    first = page.read_text().splitlines()[0]
    assert first.startswith(":og:description: ")
    assert len(first) <= 300


def test_every_recipe_with_sounds_has_its_notebook_and_links_to_it():
    found = listen.recipes()
    assert sorted(page.name for page, *_ in found) == sorted(PAGES)
    for page, title, blocks, notebook in found:
        assert notebook.read_text() == listen.recipe_notebook(
            page, title, blocks), (
            f"{notebook.name} is stale; run python tools/listen.py")
        assert f"<{listen.colab(notebook)}>`_" in page.read_text(), (
            f"{page.name} does not link to its notebook in Colab")


def test_a_notebook_installs_the_singer_once():
    singing = listen.RECIPES / "singing.rst"
    found = listen.blocks(page=singing)
    cells = json.loads(listen.recipe_notebook(singing, "Singing", found))
    setups = [cell for cell in cells["cells"]
              if "apt-get" in "".join(cell["source"])]
    assert len(found) == 3 and len(setups) == 1


def test_the_index_lists_every_recipe():
    index = (listen.RECIPES.parent / "index.rst").read_text()
    for page in RECIPES:
        assert f"recipes/{page.stem}\n" in index
