"""The signals of `docs/recipes/vibration.rst`, against their equations and
what the articles it cites say of theirs.

No study named there published its signal, so the numbers here are the
articles' own: levels, times and spectral peaks. The page has the code twice,
in a form and in pieces, and the pieces also read a device's strength back
from a recording, which is tested on signals of known strength.
"""
import re
import textwrap

import numpy as np
import pytest
import soundfile

import music
from tools import listen, sound_collection

PAGE = listen.RECIPES / "vibration.rst"
TEXT = PAGE.read_text()
FORM = textwrap.dedent(re.search(
    r"^\.\. container:: maker\n\n {3}\.\. code-block:: python\n\n"
    r"((?: {6}[^\n]*\n|\n)+)", TEXT, re.M).group(1)).strip("\n")
CONTROLS = re.findall(
    r"^(\w+) = (\S+) +# (?:.+, )?([\d.]+) to ([\d.]+)$", FORM, re.M)


@pytest.fixture(scope="module")
def page(tmp_path_factory):
    """Every name the page's blocks define, run in order as a reader does,
    with each sound kept under its own name."""
    names: dict = {}
    before = music.get_table_reading()
    folder = tmp_path_factory.mktemp("vibration")
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(folder)
        for block in re.finditer(
                r"^\.\. (code-block:: python|sound:: (\S+))\n\n"
                r"((?: {3}[^\n]*\n|\n)+)", TEXT, re.M):
            exec(textwrap.dedent(block.group(3)), names)
            if block.group(2):
                names[block.group(2)] = names["sound"]
    assert music.get_table_reading() == before
    names["folder"] = folder
    return names


@pytest.fixture(autouse=True)
def _own_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


def make(**values):
    """Run the form's code with these values, and read its file."""
    exec(compile(sound_collection.fill(FORM, values), "form", "exec"), {})
    return soundfile.read("vibration.wav")


def tone(sound, rate, frequency):
    """The amplitude of a sound at one frequency, over all its length."""
    t = np.arange(len(sound)) / rate
    return 2 * abs(np.mean(sound * np.exp(-2j * np.pi * frequency * t)))


def test_the_form_s_values_are_controls():
    head = FORM.split("\n\n")[1].splitlines()
    assert len(CONTROLS) == len(head) - 3    # kind, rate and bits: choices
    assert head[0].endswith("# steady, swell or pair")
    assert head[-2].endswith("# 44100 or 48000")
    assert head[-1].endswith("# 16 or 24")
    for name, value, low, high in CONTROLS:
        assert float(low) <= float(value) <= float(high), name


@pytest.mark.parametrize("kind", ["steady", "swell", "pair"])
@pytest.mark.parametrize("control", [control[0] for control in CONTROLS])
def test_the_form_runs_at_the_ends_of_each_control(kind, control):
    _, _, low, high = next(c for c in CONTROLS if c[0] == control)
    for value in (low, high):
        for rest in (0.0, 0.3):
            values = {"minutes": 0.05, "kind": kind, "rest": rest,
                      "cycle": 1.0, control: float(value)}
            if control == "minutes" and value == high:
                values["minutes"] = 1.0       # five are run in a browser
            sound, rate = make(**values)
            assert len(sound) == round(values["minutes"] * 60 * rate)
            assert 0 < np.abs(sound).max() <= 1
            assert not np.isnan(sound).any()


@pytest.mark.parametrize("bits", [16, 24])
@pytest.mark.parametrize("rate", [44100, 48000])
def test_the_steady_sine_is_its_equation(rate, bits):
    sound, theirs = make(kind="steady", frequency=40, minutes=0.1, fade=0,
                         level=6, rate=rate, bits=bits)
    assert theirs == rate
    assert soundfile.info("vibration.wav").subtype == f"PCM_{bits}"
    n = np.arange(6 * rate)
    expected = 10 ** (-6 / 20) * np.sin(2 * np.pi * 40 * n / rate)
    np.testing.assert_allclose(sound, expected, atol=1.01 / 2 ** (bits - 1))


def test_the_swell_is_the_equation_shown():
    sound, rate = make(kind="swell", frequency=40, cycle=2, depth=70,
                       minutes=0.1, fade=0, level=0)
    t = np.arange(6 * rate) / rate
    expected = ((1 - 0.7 / 2 * (1 + np.cos(2 * np.pi * t / 2)))
                * np.sin(2 * np.pi * 40 * t))
    np.testing.assert_allclose(sound, expected, atol=1e-6)
    # Lowest at the start, highest in the middle, over whole cycles of 40 Hz.
    strength = np.abs(sound).reshape(-1, rate // 40).max(axis=1)
    assert strength[0] == pytest.approx(0.3, abs=0.005)
    assert strength[40] == pytest.approx(1, abs=0.005)


def test_the_swell_with_rests_and_ramps_written_out():
    sound, rate = make(kind="swell", frequency=50, cycle=0.5, depth=60,
                       rest=0.25, ramp=20, minutes=0.05, fade=0.5, level=12)
    expected = np.zeros(3 * rate)
    for n in range(3 * rate):
        t = n / rate
        since = t - int(t / 0.75) * 0.75
        if since >= 0.5:
            continue
        edge = min(since, 0.5 - since) / 0.02
        ends = min(t, (3 * rate - 1) / rate - t) / 0.5
        expected[n] = (
            10 ** (-12 / 20) * np.sin(2 * np.pi * 50 * since)
            * (1 - 0.3 * (1 + np.cos(2 * np.pi * since / 0.5)))
            * np.sin(np.pi / 2 * min(edge, 1)) ** 2
            * np.sin(np.pi / 2 * min(ends, 1)) ** 2)
    np.testing.assert_allclose(sound, expected, atol=1e-6)


def test_the_pair_is_two_sines_that_beat_once_a_cycle():
    sound, rate = make(kind="pair", frequency=40, cycle=2, minutes=0.1, fade=0,
                       level=0)
    assert tone(sound, rate, 40) == pytest.approx(0.5, abs=1e-5)
    assert tone(sound, rate, 40.5) == pytest.approx(0.5, abs=1e-5)
    t = np.arange(len(sound)) / rate
    np.testing.assert_allclose(
        np.abs(sound),
        np.abs(np.sin(np.pi * t / 2) * np.cos(2 * np.pi * 40.25 * t)),
        atol=1e-6)


def test_the_taps_the_page_describes():
    """250 Hz, a cycle of 0.05 s and a rest of 0.45 s: a tap of 50 ms twice
    a second, every one the same."""
    sound, rate = make(kind="steady", frequency=250, cycle=0.05, rest=0.45,
                       minutes=0.05, fade=0, level=6)
    taps = sound.reshape(6, rate // 2)
    np.testing.assert_allclose(taps, taps[:1].repeat(6, axis=0), atol=2e-7)
    n = np.arange(rate // 20)
    ramp = np.sin(np.pi / 2 * np.minimum(
        np.minimum(n, rate // 20 - n) / (0.01 * rate), 1)) ** 2
    np.testing.assert_allclose(
        taps[0, :rate // 20], 10 ** (-6 / 20) * ramp
        * np.sin(2 * np.pi * 250 * n / rate), atol=1e-6)
    assert not taps[:, rate // 20:].any()


def test_with_no_fade_the_file_s_end_runs_into_its_beginning():
    long, rate = make(kind="swell", cycle=3, minutes=0.1, fade=0)
    short, _ = make(kind="swell", cycle=3, minutes=0.05, fade=0)
    np.testing.assert_allclose(np.tile(short, 2), long, atol=2.5e-7)


def test_the_form_and_the_function_make_the_same_swell(page):
    sound, _ = make(kind="swell", cycle=1.5, depth=70, minutes=0.05, fade=0,
                    level=0, rate=44100)
    np.testing.assert_allclose(sound, page["swell"](40, 1.5, 0.7, 3),
                               atol=2e-7)
    np.testing.assert_allclose(page["vibration-swell"],
                               page["swell"](40, 10, 0.7, 20), atol=1e-9)


def test_the_first_five_minutes_of_vilimek_et_al(page):
    """Swells of 14 s and rests of 14 s: ten of each, one more swell, and
    6 s of its rest."""
    first, rate = page["first"], page["rate"]
    assert len(first) == 300 * rate
    seconds = np.abs(first).reshape(300, rate).max(axis=1)
    playing = seconds > 0
    expected = [second % 28 < 14 for second in range(300)]
    np.testing.assert_array_equal(playing, expected)
    starts = np.flatnonzero(np.diff(playing.astype(int), prepend=0) == 1)
    assert len(starts) == 11 and not playing[-6:].any() and playing[-7]
    assert tone(first[:14 * rate], rate, 40) > 0.6
    # "82 to 86 %", from an index of 70 to 75 %.
    index = np.array([0.70, 0.75])
    np.testing.assert_array_equal(np.round(200 * index / (1 + index)),
                                  [82, 86])


def test_the_signal_of_braun_janzen_et_al(page):
    """Its numbers are the article's: 40 Hz; 160 Hz modulated at 40, with
    peaks at 120 and 200; from 2.73 dB to -8 in 5.5 s, and back in 5.5."""
    skin, ears = 2 * page["vibration-published"]
    rate = page["rate"]
    assert len(skin) == 11 * rate                  # one turn of the volume
    # The volume, read off each 25 ms of the 40 Hz sine by its own RMS.
    pieces = skin[:len(skin) // 2205 * 2205].reshape(-1, 2205)
    measured = 20 * np.log10(np.sqrt(2 * np.mean(pieces ** 2, axis=1)))
    middle = (np.arange(len(pieces)) + 0.5) * 2205 / rate
    stated = np.interp(middle, [0, 5.5, 11], [2.73, -8, 2.73])
    np.testing.assert_allclose(measured, stated, atol=0.03)
    assert 100 * (1 - 10 ** (-10.73 / 20)) == pytest.approx(71, abs=0.5)
    peaks = {f: tone(ears, rate, f) for f in range(40, 401, 40)}
    assert sorted(sorted(peaks, key=peaks.get)[-3:]) == [120, 160, 200]
    assert peaks[120] / peaks[160] == pytest.approx(0.5, abs=1e-3)
    assert peaks[200] / peaks[160] == pytest.approx(0.5, abs=1e-3)
    assert max(peaks[f] for f in peaks if f not in (120, 160, 200)) < 1e-4
    apart = 20 * np.log10(np.abs(skin).max() / np.abs(ears).max())
    assert apart == pytest.approx(0.3, abs=0.05)     # "within half a decibel"
    assert np.abs(page["vibration-published"]).max() < 1


def test_the_beating_tones_are_40_and_40_5_and_still_in_between(page):
    beating, rate = page["beating"], page["rate"]
    for frequency in (40, 40.5):
        assert tone(beating, rate, frequency) == pytest.approx(0.5, abs=1e-3)
    strength = np.abs(beating).reshape(80, -1).max(axis=1)
    assert strength[[0, 20, 40, 60]] == pytest.approx(1, abs=0.02)
    assert strength[[9, 10, 29, 30, 49, 50]].max() < 0.17
    around = np.abs(beating[rate - rate // 100:rate + rate // 100])
    assert around.max() < 0.02


def test_the_low_pass_is_the_one_described(page):
    rate = page["rate"]
    t = np.arange(4 * rate) / rate

    def through(frequency):
        out = page["for_a_shaker"](np.sin(2 * np.pi * frequency * t))
        return 2 * np.mean(out[rate:] * np.exp(
            -2j * np.pi * frequency * t[rate:])) * 1j

    for frequency, taken in ((40, 0), (100, 0), (200, 3), (400, 36)):
        decibels = -20 * np.log10(abs(through(frequency)))
        assert decibels == pytest.approx(taken, abs=0.2), frequency
    for frequency, late in ((20, 3.1), (100, 3.4), (200, 5.0)):
        turned = np.angle(through(frequency + 1) / through(frequency))
        assert -1000 * turned / (2 * np.pi) == pytest.approx(late, abs=0.1)
    np.testing.assert_array_equal(page["low"],
                                  page["for_a_shaker"](page["ears"]))


def test_the_test_file_and_its_reading_agree(page):
    """Each step's own amplitude comes back as an RMS, at the package's rate
    and at another."""
    freqs = page["freqs"]
    drives = np.linspace(0.05, 0.9, len(freqs))
    np.testing.assert_allclose(
        page["strengths"](page["steps"](freqs, drives), freqs, page["rate"]),
        drives / np.sqrt(2), rtol=1e-9)
    written, rate = soundfile.read(page["folder"] / "device_test.wav")
    assert rate == page["rate"] and len(written) == 2 * len(freqs) * rate
    np.testing.assert_allclose(page["strengths"](written, freqs, rate),
                               0.1 / np.sqrt(2), rtol=1e-6)
    other = 51200                       # a rate accelerometers are sampled at
    t = np.arange(2 * other) / other
    recording = np.concatenate([np.sin(2 * np.pi * f * t) for f in freqs])
    np.testing.assert_allclose(page["strengths"](recording, freqs, other),
                               1 / np.sqrt(2), rtol=1e-9)


@pytest.mark.parametrize("shift", [-0.2, 0.5])
def test_a_recording_that_starts_early_or_late_reads_right(page, shift):
    freqs, rate = page["freqs"], page["rate"]
    played = page["steps"](freqs, np.full(len(freqs), 0.5))
    away = round(abs(shift) * rate)
    recording = (np.append(np.zeros(away), played) if shift > 0
                 else np.append(played[away:], np.zeros(away)))
    np.testing.assert_allclose(page["strengths"](recording, freqs, rate),
                               0.5 / np.sqrt(2), rtol=1e-6)


def test_hum_counts_only_at_its_frequency_and_its_multiples(page):
    freqs, rate = page["freqs"], page["rate"]
    played = page["steps"](freqs, np.full(len(freqs), 0.1))
    t = np.arange(len(played)) / rate
    hum = sum(0.1 / k * np.sin(2 * np.pi * 50 * k * t + k)
              for k in range(1, 8))
    clean = page["strengths"](played, freqs, rate)
    found = page["strengths"](played + hum, freqs, rate)
    apart = np.abs(found / clean - 1)
    assert apart[freqs % 50 != 0].max() < 1e-6
    assert apart[freqs % 50 == 0].min() > 0.05


def test_the_simulated_device_is_a_weight_on_a_spring(page):
    """`strengths` finds what the filter's own transfer function says, and
    the page's numbers are those: 0.3 to 6 m/s²."""
    freqs, rate = page["freqs"], page["rate"]
    near = np.exp(-np.pi * 30 / rate)
    z = np.exp(-2j * np.pi * freqs / rate)
    gain = np.abs(40 * (1 - z) ** 2 / (
        1 - 2 * near * np.cos(2 * np.pi * 60 / rate) * z + near ** 2 * z ** 2))
    np.testing.assert_allclose(page["before"], 0.1 * gain / np.sqrt(2),
                               rtol=1e-6)
    assert page["before"].min() == pytest.approx(0.3, abs=0.05)
    assert page["before"].max() == pytest.approx(6, abs=0.05)
    fine = np.arange(20, 251)
    z = np.exp(-2j * np.pi * fine / rate)
    peak = fine[np.argmax(np.abs((1 - z) ** 2 / (
        1 - 2 * near * np.cos(2 * np.pi * 60 / rate) * z
        + near ** 2 * z ** 2)))]
    assert abs(peak - 60) <= 10


def test_the_corrected_steps_move_the_same_at_every_frequency(page):
    np.testing.assert_allclose(page["after"], page["wanted"], rtol=1e-6)
    assert page["drives"].max() < 1
    # The movement, from the acceleration, integrated twice as a spectrum.
    rate = page["rate"]
    moved = page["device"](page["steps"](page["freqs"], page["drives"]))
    for step, frequency in enumerate(page["freqs"]):
        start = round((2 * step + 0.75) * rate)
        spectrum = np.fft.rfft(moved[start:start + rate])
        hertz = np.arange(len(spectrum))
        hertz[0] = 1
        path = np.fft.irfft(-spectrum * (hertz > 5)
                            / (2 * np.pi * hertz) ** 2, rate)
        assert np.abs(path).max() == pytest.approx(5e-6, rel=5e-3), frequency


def test_the_conversions_the_page_states():
    def acceleration(frequency, movement):
        return (2 * np.pi * frequency) ** 2 * movement

    assert acceleration(40, 5e-6) == pytest.approx(0.3, abs=0.05)
    assert acceleration(250, 5e-6) == pytest.approx(12, abs=0.5)
    # What an accelerometer calibrator gives: 10 m/s² and 10 micrometres
    # at 1000 radians a second.
    assert acceleration(1000 / (2 * np.pi), 10e-6) == pytest.approx(10)
    assert 2 * np.sqrt(2) == pytest.approx(2.8, abs=0.05)


def test_the_form_s_script_offers_the_file():
    assert re.findall(r'"(\w+\.(?:wav|csv))"', FORM) == ["vibration.wav"]
    assert TEXT.count("../_static/sound-maker.js") == 1
