"""The metronome cues of `docs/recipes/walking_cues.rst`, against what a
published study played.

Marmelat et al. (2014) published samples of their cues and the intervals of
every one. `tests/fixtures/marmelat_2014` holds an excerpt, and its README
says of what. The page has the code twice: in a form, whose values this fills
as the form does, and in pieces. Both are tested, and that they agree.
"""
import pathlib
import re
import textwrap

import numpy as np
import pytest
import soundfile

import music
from tools import listen, sound_collection

FIXTURES = pathlib.Path(__file__).parent / "fixtures" / "marmelat_2014"
PAGE = listen.RECIPES / "walking_cues.rst"
TEXT = PAGE.read_text()
FORM = textwrap.dedent(re.search(
    r"^\.\. container:: maker\n\n {3}\.\. code-block:: python\n\n"
    r"((?: {6}[^\n]*\n|\n)+)", TEXT, re.M).group(1)).strip("\n")
CONTROLS = re.findall(
    r"^(\w+) = (\S+) +# (?:.+, )?([\d.]+) to ([\d.]+)(?:, whole)?$", FORM,
    re.M)


@pytest.fixture(autouse=True)
def _own_folder_and_settings(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    before = music.get_table_reading()
    yield
    music.set_table_reading(before)


@pytest.fixture(scope="module")
def page():
    """What the page defines: `cue`, `fractal`, `beats` and the analysis."""
    names: dict = {}
    for block in listen.blocks(page=PAGE):
        exec(block.code, names)
    for name in ("beats", "fluctuation_exponent"):
        code = re.search(rf"^   def {name}\(.*?\n\n(?! {{4}})", TEXT,
                         re.M | re.S).group()
        exec(textwrap.dedent(code), names)
    return names


def make(**values):
    """Run the form's code with these values, and read its two files."""
    exec(compile(sound_collection.fill(FORM, values), "form", "exec"), {})
    assert soundfile.info("walking_cue.wav").subtype == "PCM_16"
    sound, rate = soundfile.read("walking_cue.wav")
    table = pathlib.Path("walking_cue_beats.csv").read_text().split()
    assert table[0] == "seconds"
    return sound, rate, np.array(table[1:], dtype=float)


def test_the_form_s_values_are_controls():
    head = FORM.split("\n\n")[1].splitlines()
    assert len(CONTROLS) == len(head) - 2          # kind and rate are choices
    assert head[2].endswith("# regular, random or fractal")
    assert head[-1].endswith("# 44100 or 48000")
    for name, value, low, high in CONTROLS:
        assert float(low) <= float(value) <= float(high), name


@pytest.mark.parametrize("kind", ["regular", "random", "fractal"])
@pytest.mark.parametrize("control", [control[0] for control in CONTROLS])
def test_the_form_runs_at_the_ends_of_each_control(kind, control):
    _, _, low, high = next(c for c in CONTROLS if c[0] == control)
    for value in (low, high):
        if (control, value) == ("level", "0"):
            continue
        values = {"minutes": 0.5, "kind": kind, control: float(value)}
        if control == "seed":
            values["seed"] = int(value)
        sound, rate, times = make(**values)
        assert 0 < np.abs(sound).max() <= 1
        # The beeps do not run into each other, at whatever values.
        assert np.diff(times).min() * rate > rate * 0.1


def test_a_level_a_beep_cannot_have_is_refused():
    with pytest.raises(ValueError, match="past"):
        make(level=0)


def test_the_regular_cue_is_its_equation():
    """A sine of 50 ms, sin^2 ramps of 5 ms, 60 / 107 s apart, written out
    here sample by sample."""
    sound, rate, times = make(minutes=1)
    assert rate == 44100 and len(times) == 108
    np.testing.assert_allclose(times, np.arange(108) * 60 / 107,
                               atol=0.5 / rate + 1e-6)
    n = np.arange(2205)
    steps = 5e-3 * rate + 1
    ramp = np.sin(np.pi / 2 * np.minimum(
        np.minimum(n + 1, 2205 - n) / steps, 1)) ** 2
    beep = np.sqrt(2) / 10 * ramp * np.sin(2 * np.pi * 600 * n / rate)
    expected = np.zeros(len(sound))
    for beat in range(108):
        start = round(beat * 60 / 107 * rate)
        expected[start:start + 2205] = beep
    np.testing.assert_allclose(sound, expected, atol=2e-5)


def test_the_beep_has_the_pitch_length_and_level_typed():
    sound, rate, times = make(minutes=0.5, pitch=1234.5, beep=20, ramp=0,
                              level=12, rate=48000)
    beep = sound[:960]
    n = np.arange(960)
    np.testing.assert_allclose(
        beep / np.abs(beep).max(), np.sin(2 * np.pi * 1234.5 * n / 48000),
        atol=1e-3)
    assert 20 * np.log10(np.sqrt(np.mean(beep ** 2))) == pytest.approx(
        -12, abs=1e-3)
    assert rate == 48000 and not sound[960:round(times[1] * rate)].any()


def test_the_percent_is_of_the_cadence():
    _, _, times = make(minutes=1, cadence=100, percent=110)
    np.testing.assert_allclose(np.diff(times), 60 / 110, atol=3e-5)


@pytest.mark.parametrize("kind, hurst", [("random", 0.5), ("fractal", 0.9)])
def test_the_form_and_the_functions_make_the_same_cue(page, kind, hurst):
    sound, rate, times = make(kind=kind, minutes=1, seed=5, ramp=0, spread=3)
    mean = 60 / 107
    drawn = page["fractal"](107, hurst=hurst, seed=5)
    theirs, onsets = page["cue"](mean * (1 + 0.03 * drawn))
    np.testing.assert_allclose(times, onsets, atol=1e-6)
    np.testing.assert_allclose(sound, theirs * np.sqrt(2) / 10, atol=2e-5)
    assert np.diff(onsets).mean() == pytest.approx(mean, abs=1e-6)
    assert np.diff(onsets).std() == pytest.approx(0.03 * mean, abs=1e-5)


@pytest.mark.parametrize("hurst", [0.1, 0.5, 0.9, 0.99])
def test_the_intervals_have_exactly_the_covariance_shown(monkeypatch, hurst):
    """Before the mean and the SD are set, the numbers are a matrix times
    independent ones. Drawing each unit vector gives that matrix, and it
    times its transpose is the covariance."""
    last = "return (varied - varied.mean()) / varied.std()"
    code = listen.blocks(page=PAGE)[1].code
    assert code.count(last) == 1
    names: dict = {}
    exec(code.replace(last, "return varied"), names)
    count = 20

    class Unit:
        def __init__(self, position):
            self.position = position

        def standard_normal(self, shape):
            return np.eye(np.prod(shape))[self.position].reshape(shape)

    monkeypatch.setattr(np.random, "default_rng", Unit)
    matrix = np.array([names["fractal"](count, hurst, position)
                       for position in range(4 * count)])
    k = np.abs(np.subtract.outer(np.arange(count), np.arange(count)))
    expected = (abs(k + 1.0) ** (2 * hurst) - 2 * abs(k) ** (2.0 * hurst)
                + abs(k - 1.0) ** (2 * hurst)) / 2
    np.testing.assert_allclose(matrix.T @ matrix, expected, atol=1e-12)


def test_the_beep_is_the_published_one(page, monkeypatch):
    published = np.loadtxt(FIXTURES / "beep_6000hz.csv")
    rate = music.get_sample_rate()
    monkeypatch.setitem(page, "rate", 6000)
    try:
        music.set_sample_rate(6000)
        sound, _ = page["cue"]([1.0])
    finally:
        music.set_sample_rate(rate)
    np.testing.assert_allclose(sound[:310], published, atol=1e-4)
    assert np.flatnonzero(published)[-1] == 299         # 50 ms, no ramp


@pytest.mark.parametrize("file, hurst, theirs, ours, between", [
    ("intervals_h05.csv", 0.5, (0.50, 0.40, 0.55), 0.49, (0.42, 0.56)),
    ("intervals_h09.csv", 0.9, (0.91, 0.72, 1.15), 0.87, (0.78, 0.95))])
def test_the_exponents_are_as_the_page_compares_them(
        page, file, hurst, theirs, ours, between):
    exponent = page["fluctuation_exponent"]
    series = np.loadtxt(FIXTURES / file, delimiter=",").T / 300
    assert series.shape == (12, 256)
    found = [exponent(one) for one in series]
    measured = np.mean(found), min(found), max(found)
    assert np.round(measured, 2) == pytest.approx(theirs)
    # Their intervals spread by 1 % of the mean, as the article says.
    spreads = 100 * series.std(axis=1) / series.mean(axis=1)
    assert spreads.mean() == pytest.approx(1, abs=0.01)
    drawn = np.array([exponent(page["fractal"](256, hurst, seed))
                      for seed in range(600)])
    assert drawn.mean() == pytest.approx(ours, abs=0.01)
    twelves = drawn.reshape(-1, 12).mean(axis=1)
    assert between[0] <= twelves.min() and twelves.max() <= between[1]
    assert between[0] < np.mean(found) < between[1]


def test_a_recording_s_beats_are_read_to_a_tenth_of_a_millisecond(page):
    """In a room: an echo that dies away, and noise 20 dB below the beep."""
    rate = music.get_sample_rate()
    mean = 60 / 107
    sound, times = page["cue"](mean * (1 + 0.02 * page["fractal"](40, .9, 3)))
    rng = np.random.default_rng(1)
    after = np.arange(1, rate // 2) / rate
    echo = np.append(1, 0.01 * rng.standard_normal(len(after))
                     * 10 ** (-3 * after / 0.5))
    size = 2 ** 21
    heard = np.fft.irfft(np.fft.rfft(sound, size) * np.fft.rfft(echo, size),
                         size)[:len(sound) + rate]
    heard += 0.1 * rng.uniform(-1, 1, len(heard))
    read = page["beats"](heard, rate)
    assert len(read) == len(times)
    np.testing.assert_allclose(np.diff(read), np.diff(times), atol=1e-4)


def test_a_recording_at_another_rate_gives_the_same_tempo(page):
    """A phone records at 48,000 samples a second, and the package works at
    44,100: the lines of the page must take the file's own rate."""
    make(cadence=107, minutes=0.5, rate=48000)
    pathlib.Path("walking_cue.wav").rename("walk_07.wav")
    lines = re.search(r"^   recording, its_rate = .*?\n\n", TEXT,
                      re.M | re.S).group()
    names = dict(page)
    exec(textwrap.dedent(lines), names)
    assert names["tempo"] == pytest.approx(107, abs=0.01)
    assert names["spread"] < 0.02


def test_the_form_s_script_offers_the_table_too():
    script = PAGE.parents[1] / "_static" / "sound-maker.js"
    if not script.exists():
        pytest.skip("the source distribution does not carry the scripts")
    pattern = r"\w+\.(?:wav|csv)"
    assert f'/"({pattern})"/g' in script.read_text()
    assert re.findall(f'"({pattern})"', FORM) == [
        "walking_cue.wav", "walking_cue_beats.csv"]
    assert TEXT.count("../_static/sound-maker.js") == 1
