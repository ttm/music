"""The sound maker's code, run as its controls would run it.

`docs/sound_maker.rst` shows a block of Python for each sound. Its script
makes a control of each line that ends in a comment such as `# Hz, 20 to
20000`, writes what is typed into that line, and runs the text in the
browser. So what is tested here is that text: read by the same rules, run as
it stands and at the ends of its controls, and compared with the sound's
equation.
"""
import pathlib
import re

import numpy as np
import pytest
import soundfile

import music
from tools import listen, sound_collection

DOCS = pathlib.Path(__file__).parent.parent / "docs"
PAGE = (DOCS / "sound_maker.rst").read_text()
BLOCKS = sound_collection.maker_blocks()
_CONTROL = re.compile(r"^(\w+) = (\S+) +# (.+)$", re.M)
_RANGE = re.compile(r"^(?:(.+), )?([\d.]+) to ([\d.]+)(, whole)?$")


def controls(name):
    """Each control: its value on the page, and its range or its choices."""
    found = {}
    for variable, value, comment in _CONTROL.findall(BLOCKS[name]):
        between = _RANGE.match(comment)
        quote = '"' if value.startswith('"') else ""
        found[variable] = (value, between.group(2, 3) if between else [
            quote + choice + quote
            for choice in re.split(r", | or ", comment)])
    return found


@pytest.fixture(autouse=True)
def _own_folder_and_settings(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    before = music.get_table_reading()
    yield
    music.set_table_reading(before)


def make(name, **values):
    """Run a block with these values, and read the file it writes."""
    exec(compile(sound_collection.fill(BLOCKS[name], values), name, "exec"),
         {})
    sound, rate = soundfile.read(f"{name}.wav", always_2d=True)
    assert soundfile.info(f"{name}.wav").subtype == "PCM_24"
    return sound.T, rate


def _db(sound):
    return 10 * np.log10(np.mean(sound ** 2))


def test_the_page_has_the_sounds_this_test_thinks_it_has():
    assert list(BLOCKS) == ["tone", "sweep", "noise", "beat", "am_tone",
                            "headphone_check"]
    assert PAGE.count(".. container:: maker") == len(BLOCKS)


@pytest.mark.parametrize("name", BLOCKS)
def test_every_line_with_a_value_is_a_control(name):
    head = BLOCKS[name].split("\n\n")[1]
    found = controls(name)
    assert len(found) == len(head.splitlines()) >= 6
    for value, allowed in found.values():
        if isinstance(allowed, tuple):
            low, high = map(float, allowed)
            assert low <= float(value) <= high and low < high
        else:
            assert value in allowed and len(allowed) >= 3 or allowed == [
                '"exponential"', '"linear"']


#: Values within their range that make no sound beside the page's others:
#: a band that ends below where it starts, and a beat wider than its carrier.
REFUSED = {("noise", "highest", "1"), ("beat", "beat", "1000")}


@pytest.mark.parametrize("name", BLOCKS)
def test_the_code_runs_at_the_ends_of_each_control(name):
    """One control at a time at its ends, the others as the page has them
    but short, and quiet enough for any sound's peaks."""
    found = controls(name)
    calm = {"level": 40}
    if "seconds" in found:
        calm["seconds"] = 0.2
    for variable, (_, allowed) in found.items():
        if variable == "seconds":
            allowed = allowed[:1]         # the long end is only longer
        for value in allowed:
            if variable == "level" and value == "0":
                continue
            code = value.strip('"')
            other = {**calm, variable: code if '"' in value else float(value)
                     if "." in value else int(value)}
            if (name, variable, value) in REFUSED:
                with pytest.raises(ValueError, match="above|must lie"):
                    make(name, **other)
                continue
            sound, rate = make(name, **other)
            assert np.isfinite(sound).all() and np.abs(sound).max() <= 1
            if variable != "level":
                assert np.abs(sound).max() > 0


@pytest.mark.parametrize("name", BLOCKS)
def test_a_level_it_cannot_hold_is_refused_not_clipped(name):
    with pytest.raises(ValueError, match="past"):
        make(name, level=0)


@pytest.mark.parametrize("freq, rate", [(1000, 48000), (440.5, 44100),
                                        (12345.6, 96000)])
def test_the_tone_is_its_equation(freq, rate):
    (sound,), read = make("tone", frequency=freq, rate=rate, seconds=0.5,
                          ramp=50)
    assert read == rate and len(sound) == rate // 2
    t = np.arange(len(sound)) / rate
    # The ramp's samples lie between silence and the tone, touching neither.
    steps = round(0.05 * rate) + 1
    ramp = np.ones(len(t))
    ramp[:steps] = np.sin(np.pi / 2 * np.arange(1, steps + 1) / steps) ** 2
    ramp[-steps:] = ramp[:steps][::-1]
    expected = np.sqrt(2) / 10 * ramp * np.sin(2 * np.pi * freq * t)
    np.testing.assert_allclose(sound, expected, atol=2e-5)


@pytest.mark.parametrize("waveform", ["triangle", "square", "sawtooth"])
def test_the_other_waveforms_hold_only_their_harmonics(waveform):
    (sound,), rate = make("tone", waveform=waveform, frequency=3000.0, ramp=0)
    spectrum = np.abs(np.fft.rfft(sound)) / len(sound)
    strong = np.flatnonzero(spectrum > 1e-5)
    assert np.all(strong % 3000 == 0) and strong[0] == 3000
    assert _db(sound) == pytest.approx(-20, abs=0.001)


@pytest.mark.parametrize("shape, start, end", [
    ("exponential", 20, 20000), ("exponential", 5000, 100),
    ("linear", 100, 8000), ("exponential", 700, 700)])
def test_the_sweep_s_frequency_is_what_it_says(shape, start, end):
    (sound,), rate = make("sweep", shape=shape, start=start, end=end,
                          seconds=2, ramp=0)
    t = np.arange(len(sound)) / rate
    # The frequency, integrated here by Gauss-Legendre rather than in closed
    # form: exact to a millionth of a cycle.
    points, weights = np.polynomial.legendre.leggauss(40)
    at = t[:, None] * (points + 1) / 2
    along = at / 2
    frequency = (start + (end - start) * along if shape == "linear"
                 else start * (end / start) ** along)
    cycles = t / 2 * (frequency @ weights)
    np.testing.assert_allclose(
        sound, np.sin(2 * np.pi * cycles) * np.abs(sound).max(), atol=1e-4)
    assert _db(sound) == pytest.approx(-20, abs=0.001)


@pytest.mark.parametrize("colour, slope", [
    ("white", 0), ("pink", -3), ("brown", -6), ("blue", 3), ("violet", 6)])
def test_the_noise_has_its_colour_and_band(colour, slope):
    (sound,), rate = make("noise", colour=colour, lowest=200, highest=6400,
                          seconds=4, ramp=0)
    power = np.abs(np.fft.rfft(sound)) ** 2
    hertz = np.fft.rfftfreq(len(sound), 1 / rate)
    inside = (hertz >= 200) & (hertz <= 6400)
    assert power[~inside].sum() < 1e-9 * power.sum()
    found = np.polyfit(np.log2(hertz[inside]),
                       10 * np.log10(power[inside]), 1)[0]
    assert found == pytest.approx(slope * 10 * np.log10(2) / 3, abs=0.05)
    assert _db(sound) == pytest.approx(-30, abs=0.001)


def test_a_seed_draws_the_same_noise_again_and_another_does_not():
    first, _ = make("noise", seed=3, seconds=0.2)
    again, _ = make("noise", seed=3, seconds=0.2)
    other, _ = make("noise", seed=4, seconds=0.2)
    np.testing.assert_array_equal(first, again)
    assert abs(np.corrcoef(first[0], other[0])[0, 1]) < 0.1


def test_the_beats_put_each_tone_where_it_belongs():
    sound, rate = make("beat", seconds=2, ramp=0)
    t = np.arange(2 * rate) / rate
    tones = np.sin(2 * np.pi * np.outer([396.5, 403.5], t))
    np.testing.assert_allclose(sound, tones * np.sqrt(2) / 10, atol=1e-4)
    sound, _ = make("beat", kind="monaural", seconds=2, ramp=0)
    expected = tones.sum(0) / np.sqrt(np.mean(tones.sum(0) ** 2)) / 10
    np.testing.assert_allclose(sound, [expected] * 2, atol=1e-4)
    sound, _ = make("beat", kind="isochronic", beat=10, seconds=1, ramp=0)
    np.testing.assert_array_equal(sound[0], sound[1])
    halves = np.abs(sound[0]).reshape(20, -1).max(axis=1) > 0
    assert halves.tolist() == [True, False] * 10


@pytest.mark.parametrize("depth", [0, 50, 100])
def test_the_modulated_tone_is_its_equation(depth):
    (sound,), rate = make("am_tone", depth=depth, seconds=1, ramp=0)
    t = np.arange(rate) / rate
    expected = ((1 + depth / 100 * np.sin(2 * np.pi * 40 * t))
                * np.sin(2 * np.pi * 1000 * t))
    expected /= 10 * np.sqrt(np.mean(expected ** 2))
    np.testing.assert_allclose(sound, expected, atol=1e-4)


def test_the_headphone_check_is_the_recipe_s(tmp_path):
    sound, rate = make("headphone_check", target=3, seed=7)
    names: dict = {}
    page = listen.RECIPES / "headphone_check.rst"
    exec(listen.blocks(page=page)[0].code, names)
    recipe = names["huggins_trial"](target=3, seed=7)
    scale = np.sqrt(np.mean(sound ** 2) / np.mean(recipe ** 2))
    np.testing.assert_allclose(sound, recipe * scale, atol=1e-6)


def test_the_script_reads_the_code_by_these_rules():
    script = DOCS / "_static" / "sound-maker.js"
    if not script.exists():
        pytest.skip("the source distribution does not carry the scripts")
    text = script.read_text()
    assert r"/^(\w+) = (\S+) +# (.+)$/" in text
    assert _RANGE.pattern in text
    assert 'querySelectorAll(".maker")' in text
    assert text.count("split(/, | or /)") == 1
