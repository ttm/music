"""The sound checker's code, on sounds whose answers are known.

`docs/sound_checker.rst` shows the code that its page runs in the browser on
the files a visitor chooses. That text is what runs here, on files made with
a level, a delay, a modulation or a fault put there on purpose, so that what
the report should say is known beforehand. The mistakes it names are made here
too: ears swapped, half a rate, samples saved at another rate than theirs.

`music check` has the same functions, so each test runs twice: on what the
page's code finds, and on what the package's does.
"""
import csv
import pathlib
import re
import textwrap

import numpy as np
import pytest
import soundfile

import music
from music import check

DOCS = pathlib.Path(__file__).parent.parent / "docs"
PAGE = (DOCS / "sound_checker.rst").read_text()
CHECK, REPAIR = [
    textwrap.dedent(block) for block in re.findall(
        r"^\.\. code-block:: python\n\n((?:(?: +[^\n]*)?\n)+)", PAGE, re.M)]
RATE = 48000
T = np.arange(RATE) / RATE


def _faded(sound, milliseconds=10):
    steps = round(milliseconds * RATE / 1000)
    ramp = np.sin(np.pi / 2 * np.arange(1, steps + 1) / (steps + 1)) ** 2
    sound = np.array(sound, dtype=float)
    sound[..., :steps] *= ramp
    sound[..., -steps:] *= ramp[::-1]
    return sound


def _sine(freq, amplitude=0.25, delay=0.0):
    return amplitude * np.sin(2 * np.pi * freq * (T - delay))


def _noise(seed=1):
    return _faded(0.1 * np.random.default_rng(seed).standard_normal(RATE))


@pytest.fixture(params=["page", "package"])
def folder(request, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(_RUNS, "by", request.param)
    (tmp_path / "stimuli").mkdir()
    return tmp_path / "stimuli"


def _write(folder, name, sound, subtype="PCM_24", rate=RATE):
    soundfile.write(folder / name, np.atleast_2d(sound).T, rate,
                    subtype=subtype)


#: Whose findings `_run` returns.
_RUNS = {"by": "page"}


def _run(*blocks):
    names: dict = {}
    for block in blocks:
        exec(compile(block, "sound_checker.rst", "exec"), names)
    if _RUNS["by"] == "package":
        asked = pathlib.Path("stimuli", "asked.csv")
        rows, problems = check.examine(
            sorted(set(asked.parent.iterdir()) - {asked}), check.read_asked(
                asked.read_text("utf-8-sig") if asked.exists() else ""))
        check.write_report(rows, "report.csv")
        names.update(rows=rows, problems=problems, summary=check.methods(rows),
                     differ=list(check.differences(rows)))
    return names


def _row(folder, sound, **options):
    _write(folder, "sound.wav", sound, **options)
    names = _run(CHECK)
    assert names["problems"] == []
    (row,) = names["rows"]
    return row


def test_a_faded_tone_has_its_level_and_nothing_to_look_at(folder):
    row = _row(folder, _faded(_sine(1000)))
    assert row["file"] == "sound.wav"
    assert (row["sample_rate"], row["channels"]) == (RATE, 1)
    assert (row["format"], row["samples"]) == ("WAV", "Signed 24 bit PCM")
    assert (row["seconds"], row["parts"]) == (1.0, 1)
    assert row["silence_before_ms"] == row["silence_after_ms"] == 0
    assert row["peak_dbfs"] == pytest.approx(20 * np.log10(0.25), abs=0.01)
    written = _faded(_sine(1000))
    assert row["rms_dbfs"] == pytest.approx(
        10 * np.log10(np.mean(written ** 2)), abs=0.01)
    assert row["tone_left_hz"] == pytest.approx(1000, abs=0.02)
    assert row.get("swells_left_hz") is None
    assert row["look_at"] == "" and "ears" not in row


@pytest.mark.parametrize("sound, note", [
    (_sine(1000), "no fade in; no fade out"),
    (np.clip(1.4 * _faded(_sine(440, 1)), -1, 1 - 2 ** -15),
     "at full scale for three samples in a row: clipped?"),
    (_faded(_sine(1000)) + 0.05, "an offset of 5.0 % of full scale"),
])
def test_a_fault_is_named(folder, sound, note):
    assert _row(folder, sound, subtype="PCM_16")["look_at"] == note


def test_an_offset_is_found_where_the_ears_cancel_it(folder):
    tone = _faded(_sine(1000))
    row = _row(folder, [tone + 0.05, tone - 0.05])
    assert "an offset of 5.0 % of full scale" in row["look_at"]


def test_a_peak_that_only_touches_full_scale_is_not_called_clipped(folder):
    assert _row(folder, _faded(_sine(1000, 1 - 2 ** -15)),
                subtype="PCM_16")["look_at"] == ""


def test_silence_at_the_ends_is_timed_and_left_out_of_the_level(folder):
    tone = _faded(_sine(1000))
    alone = _row(folder, tone)
    row = _row(folder, np.concatenate([np.zeros(480), tone, np.zeros(960)]))
    # The fade's first samples are below the limit too, 0.08 ms of them.
    assert (row["silence_before_ms"], row["silence_after_ms"]) == (
        10.08, 20.08)
    assert row["rms_dbfs"] == pytest.approx(alone["rms_dbfs"], abs=0.01)


@pytest.mark.parametrize("rate, depth", [(4, 1), (40, 0.8), (7.3, 0.3)])
def test_a_modulation_has_its_rate_and_depth(folder, rate, depth):
    swell = 1 + depth * np.sin(2 * np.pi * rate * T)
    row = _row(folder, _faded(_sine(1000, 0.1) * swell))
    assert row["swells_left_hz"] == pytest.approx(rate, abs=0.05)
    assert row["swells_left_percent"] == pytest.approx(100 * depth, abs=0.3)


def test_a_modulated_noise_has_its_rate_and_a_plain_one_has_none(folder):
    swell = 1 + np.sin(2 * np.pi * 40 * T)
    row = _row(folder, 0.5 * _noise() * swell)
    assert row["swells_left_hz"] == pytest.approx(40, abs=0.1)
    assert row["tone_left_hz"] is None
    for seed in range(5):
        row = _row(folder, _noise(seed))
        assert row.get("swells_left_hz") is None
        assert row["tone_left_hz"] is None


def test_a_sweep_over_an_octave_has_no_tone(folder):
    for start in (100, 700, 3000):
        cycles = start * T + start * T ** 2 / 2
        row = _row(folder, _faded(0.25 * np.sin(2 * np.pi * cycles)))
        assert row["tone_left_hz"] is None


def test_a_short_noise_seldom_swells_and_a_short_modulation_always_does(
        folder):
    """In a tenth of a second few rates can be told apart, and seven of
    their twenty are within reach of any one of them."""
    swells = [bool(_row(folder, _noise(seed)[:4800] * 0.5).get(
        "swells_left_hz")) for seed in range(40)]
    assert sum(swells) <= 6
    for rate in (45, 80, 150):
        swell = 1 + np.sin(2 * np.pi * rate * T)
        row = _row(folder, _faded(_sine(1000, 0.1) * swell)[:4800])
        assert row["swells_left_hz"] == pytest.approx(rate, abs=0.5)


def test_under_four_cycles_are_no_modulation(folder):
    swell = 1 + np.sin(2 * np.pi * 3 * T)
    assert _row(folder, _faded(_sine(1000, 0.1) * swell)).get(
        "swells_left_hz") is None


def test_a_beat_in_the_ears_is_two_tones(folder):
    row = _row(folder, _faded([_sine(396.5), _sine(403.5)]))
    assert row["tone_left_hz"] == pytest.approx(396.5, abs=0.02)
    assert row["tone_right_hz"] == pytest.approx(403.5, abs=0.02)
    assert row["ears"] == "different" and row["right_later_us"] is None
    assert 390 < row["differ_from_hz"] < 397
    assert 403 < row["differ_to_hz"] < 410


@pytest.mark.parametrize("carrier", [100, 200, 250, 440])
@pytest.mark.parametrize("beat", [4, 10, 40])
def test_a_beat_whose_tones_have_nothing_in_common_is_measured(
        folder, carrier, beat):
    """Over whole cycles the tones' correlation is nil, or just below."""
    row = _row(folder, _faded([_sine(carrier), _sine(carrier + beat)]))
    assert row["tone_left_hz"] == pytest.approx(carrier, abs=0.03)
    assert row["tone_right_hz"] == pytest.approx(carrier + beat, abs=0.03)
    assert row["ears"] == "different" and row["right_later_us"] is None


@pytest.mark.parametrize("microseconds", [-1000, -700, -137.5, 0, 10, 300,
                                          1000])
@pytest.mark.parametrize("kind", ["noise", "tone"])
def test_a_delay_and_a_level_between_the_ears_are_found(
        folder, kind, microseconds):
    delay = microseconds / 1e6
    if kind == "tone":
        left, right = _faded(_sine(400)), _faded(_sine(400, delay=delay))
    else:
        left = _noise()
        hertz = np.fft.rfftfreq(RATE, 1 / RATE)
        right = np.fft.irfft(np.fft.rfft(left) * np.exp(
            -2j * np.pi * hertz * delay), RATE)
    row = _row(folder, [left, right * 10 ** (-6 / 20)])
    assert row["right_later_us"] == pytest.approx(microseconds, abs=0.2)
    assert row["left_louder_db"] == pytest.approx(6, abs=0.02)


@pytest.mark.parametrize("microseconds", [-870, -245.3, 93, 457])
@pytest.mark.parametrize("kind", ["swelling", "vibrato", "narrow noise"])
def test_a_delay_is_found_to_the_right_cycle_of_a_tone(
        folder, kind, microseconds):
    """Peaks of the correlation a cycle apart differ by less than a part in
    a thousand here, and only what the tone does slowly tells them apart."""
    def made(delay):
        t = T - delay
        if kind == "swelling":
            return np.sin(2 * np.pi * 4100 * t) * (
                1 + np.sin(2 * np.pi * 40 * t)) / 9
        if kind == "vibrato":
            return np.sin(2 * np.pi * 4100 * t
                          + 3 * np.sin(2 * np.pi * 25 * t)) / 9
        hertz = np.arange(4070, 4131, 3)
        phases = np.random.default_rng(1).uniform(0, 7, len(hertz))
        return np.sin(2 * np.pi * np.outer(t, hertz) + phases).sum(1) / 99

    row = _row(folder, _faded([made(0), made(microseconds / 1e6)]))
    assert row["right_later_us"] == pytest.approx(microseconds, abs=0.2)


def test_ears_that_are_the_same_opposite_silent_or_unrelated(folder):
    noise = _noise()
    assert _row(folder, [noise, noise])["ears"] == "identical"
    assert _row(folder, [noise, -noise])["ears"] == "opposite in sign"
    assert _row(folder, [noise, -0.7 * noise])["ears"] == "different"
    assert _row(folder, [noise, 0 * noise])["ears"] == "one silent"
    row = _row(folder, [noise, _noise(2)])
    assert row["ears"] == "different" and row["right_later_us"] is None


@pytest.mark.parametrize("seed", range(12))
def test_a_headphone_check_differs_in_its_band_and_has_three_parts(
        folder, seed):
    rng = np.random.default_rng(seed)
    parts = []
    for target in (False, True, False):
        left = right = 0.1 * rng.standard_normal(RATE)
        if target:
            spectrum = np.fft.rfft(left)
            spectrum[564:637] *= -1
            right = np.fft.irfft(spectrum, RATE)
        parts += [np.stack([left, right]), np.zeros((2, RATE))]
    row = _row(folder, np.concatenate(parts[:-1], axis=1))
    assert row["parts"] == 3 and "tone_left_hz" not in row
    assert row["differ_from_hz"] == pytest.approx(564, abs=6)
    assert row["differ_to_hz"] == pytest.approx(636, abs=6)


def test_what_cannot_be_measured_is_said_and_the_rest_is_measured(folder):
    _write(folder, "a.wav", _faded(_sine(1000)))
    _write(folder, "empty.wav", np.zeros(0))
    _write(folder, "long.wav", np.zeros(121 * 8000), rate=8000)
    _write(folder, "silent.wav", np.zeros(100))
    (folder / "text.wav").write_text("not a sound")
    names = _run(CHECK)
    assert [row["file"] for row in names["rows"]] == ["a.wav"]
    empty, long, silent, text = names["problems"]
    assert empty == "empty.wav was not measured: it is silent"
    assert long.endswith("it is longer than two minutes")
    assert silent == "silent.wav was not measured: it is silent"
    assert text.startswith("text.wav was not measured: ")


def test_the_shortest_sounds_and_three_channels_are_measured(folder):
    assert _row(folder, np.full(1, 0.5))["peak_dbfs"] == -6.02
    assert _row(folder, np.full((2, 2), 0.5))["ears"] == "identical"
    assert _row(folder, [[0.5, 0.1, 0.2], [0.1, 0.5, 0.3]])["parts"] == 1
    assert "ears" not in _row(folder, [_noise(k) for k in range(3)])


def test_a_lossy_file_is_called_one(folder):
    if "OGG" not in soundfile.available_formats():  # pragma: no cover
        pytest.skip("this libsndfile does not write OGG")
    soundfile.write(folder / "a.ogg", _faded(_sine(1000)), RATE)
    (row,) = _run(CHECK)["rows"]
    assert row["look_at"].startswith("a lossy format")


def test_an_mp3_is_called_lossy(folder):
    if "MP3" not in soundfile.available_formats():
        pytest.skip("this libsndfile does not write MP3")
    soundfile.write(folder / "a.mp3", _faded(_sine(1000)), RATE)
    (row,) = _run(CHECK)["rows"]
    assert row["format"] == "MP3" and "a lossy format" in row["look_at"]


def test_a_set_s_differences_are_named_and_a_uniform_one_has_none(folder):
    _write(folder, "a.wav", _faded(_sine(1000)))
    _write(folder, "b.wav", _faded(_sine(500)))
    assert _run(CHECK)["differ"] == []
    _write(folder, "c.wav", _faded([_sine(1000, 0.5)] * 2), subtype="PCM_16",
           rate=44100)
    assert _run(CHECK)["differ"] == [
        "The sample rates differ: 44100, 48000.",
        "The sample formats differ: Signed 16 bit PCM, Signed 24 bit PCM.",
        "The numbers of channels differ: 1, 2.",
        "The RMS levels go from \N{MINUS SIGN}15.1 to \N{MINUS SIGN}9.1 dB."]


def test_levels_are_said_to_differ_from_half_a_decibel(folder):
    _write(folder, "a.wav", _faded(_sine(1000)))
    for name, louder in (("b.wav", 0.4), ("c.wav", 1), ("d.wav", 0.7)):
        _write(folder, name, _faded(_sine(1000)) * 10 ** (louder / 20))
        assert _run(CHECK)["differ"] == ([] if louder == 0.4 else [
            "The RMS levels go from \N{MINUS SIGN}15.1 to \N{MINUS SIGN}14.1 "
            "dB."])


def test_the_paragraph_says_what_was_measured(folder):
    assert _run(CHECK)["summary"] == ""
    _write(folder, "a.wav", _faded([_sine(1000)] * 2))
    end = (", 1.000 s long, with an RMS level of \N{MINUS SIGN}15.1 dB and a "
           "peak of \N{MINUS SIGN}12.0 dB re full scale, where a full-scale "
           "sine has an RMS level of \N{MINUS SIGN}3.0 dB. ")
    measured = (" These values were measured in the files with the Python "
                f"package music {music.__version__} (Fabbri et al., 2017).")
    kind = " (2 channels, WAV, Signed 24 bit PCM, 48000 samples per second)"
    assert _run(CHECK)["summary"] == (
        f"The stimulus was a sound file{kind}{end}The strongest component in "
        "the left channel was at 1000.0 Hz and in the right at 1000.0 Hz. "
        f"Both channels were identical.{measured}")
    (folder / "a.wav").unlink()
    swell = 1 + np.sin(2 * np.pi * 40 * T)
    for name, freq in (("b.wav", 500), ("c.wav", 2000)):
        _write(folder, name, _faded(_sine(freq, 0.1) * swell))
    summary = _run(CHECK)["summary"]
    assert summary.startswith("The stimuli were 2 sound files (1 channel, ")
    assert ("The strongest component was at 500.0 to 2000.0 Hz. The loudness "
            "rose and fell at 40.0 Hz.") in summary


def test_the_report_has_a_row_for_each_file_and_every_value(folder):
    _write(folder, "a.wav", _faded(_sine(1000)))
    _write(folder, "b, stereo.wav", _faded([_sine(396.5), _sine(403.5)]))
    rows = _run(CHECK)["rows"]
    with open("report.csv", encoding="utf-8", newline="") as file:
        written = list(csv.DictReader(file))
    assert [row["file"] for row in written] == ["a.wav", "b, stereo.wav"]
    for row, line in zip(rows, written):
        for name, value in row.items():
            assert line[name] == ("" if value is None else str(value))


def test_a_set_put_right_has_nothing_left_to_look_at(folder):
    _write(folder, "a.wav", _sine(1000) + 0.05)
    _write(folder, "b.wav", [_sine(500), _sine(500, 0.125)])
    names = _run(CHECK, REPAIR)
    assert all(row["look_at"] for row in names["rows"]) and names["differ"]
    for path in folder.iterdir():
        path.unlink()
    for path in (folder.parent / "corrected").iterdir():
        path.rename(folder / path.name)
    names = _run(CHECK)
    assert [row["look_at"] for row in names["rows"]] == ["", ""]
    assert [row["rms_dbfs"] for row in names["rows"]] == [-25, -25]
    # A mono file stays one.
    assert names["differ"] == ["The numbers of channels differ: 1, 2."]
    # The six decibels between the ears are part of the stimulus.
    assert names["rows"][1]["left_louder_db"] == pytest.approx(6.02, abs=0.01)


def _asked(folder, sound, request, rate=RATE):
    """What the report says of a sound, asked for in one line of a table."""
    names, values = zip(*request.items())
    (folder / "asked.csv").write_text(
        ",".join(names) + "\n" + ",".join(map(str, values)))
    return _row(folder, sound, rate=rate)["asked"]


BEAT = {"seconds": 1, "tone_left_hz": 200, "tone_right_hz": 210,
        "rms_dbfs": -15.1}


def test_a_file_that_is_what_was_asked_for_is_said_to_be(folder):
    assert _asked(folder, _faded([_sine(200), _sine(210)]), BEAT) == "as asked"
    swell = 1 + 0.8 * np.sin(2 * np.pi * 40 * T)
    assert _asked(folder, _faded([_sine(1000, 0.1) * swell] * 2), {
        "tone_hz": 1000, "swells_hz": 40, "swells_percent": 80,
        "left_louder_db": 0, "right_later_us": 0, "sample_rate": RATE,
        "ears": "identical", "silence_before_ms": 0}) == "as asked"
    assert _asked(folder, _faded(_sine(500)), {"tone_hz": 500}) == "as asked"


@pytest.mark.parametrize("sound, request_, said", [
    ([_sine(210), _sine(200)], BEAT,
     "the ears are swapped; left tone: 210 Hz, not 200 Hz; right tone: 200 "
     "Hz, not 210 Hz"),
    ([_sine(210), _sine(200)], {"tone_left_hz": 200},
     "the ears are swapped; left tone: 210 Hz, not 200 Hz"),
    ([_sine(210), _sine(200)], {"tone_right_hz": 210},
     "the ears are swapped; right tone: 200 Hz, not 210 Hz"),
    ([_sine(200), _sine(200)], {"tone_left_hz": 300},
     "left tone: 200 Hz, not 300 Hz"),
    (_sine(1000), {"rms_dbfs": -9},
     "RMS level: -15.11 dB, not -9 dB"),
    (_sine(501.2), {"tone_hz": 1000},
     "left tone: 501.21 Hz, not 1000 Hz (half)"),
    ([_sine(500), _sine(500, 0.125)], {"left_louder_db": -6},
     "the ears are swapped; left over right level: 6.02 dB, not -6 dB"),
    ([_sine(500), _sine(500, delay=3e-4)], {"right_later_us": -300},
     "the ears are swapped; right ear's delay: 300 \N{MICRO SIGN}s, not -300 "
     "\N{MICRO SIGN}s"),
    ([_sine(200), _sine(200)], BEAT,
     "both ears have the same sound; right tone: 200 Hz, not 210 Hz"),
    ([_sine(500), _sine(500)], {"tone_hz": 1000},
     "left tone: 500 Hz, not 1000 Hz (half); right tone: 500 Hz, not 1000 Hz "
     "(half)"),
    (_sine(500), {"tone_right_hz": 500},
     "right tone: none found, not 500 Hz"),
    (_sine(1000), {"rms_dbfs": -12.04},
     "RMS level: -15.11 dB, not -12.04 dB (3 dB: counted from a full-scale "
     "sine?)"),
    (_sine(1000), {"sample_rate": 44100, "channels": 1},
     "sample rate: 48000, not 44100"),
])
def test_what_differs_and_the_mistake_it_looks_like_are_named(
        folder, sound, request_, said):
    assert _asked(folder, _faded(sound), request_) == said


@pytest.mark.parametrize("hertz", [250, 1000, 1500, 4000])
@pytest.mark.parametrize("microseconds", [-700, -250, 100, 600])
def test_a_steady_tone_s_delay_is_met_whatever_the_cycle(
        folder, hertz, microseconds):
    tones = [_sine(hertz), _sine(hertz, delay=microseconds / 1e6)]
    asked = {"tone_hz": hertz, "right_later_us": microseconds}
    assert _asked(folder, _faded(tones), asked) == "as asked"
    # The report gives the shortest of the delays that are the same.
    (folder / "asked.csv").unlink()
    cycle = 1e6 / hertz
    row = _row(folder, _faded(tones))
    # A whole cycle later is no delay at all, and the ears are identical.
    assert row.get("right_later_us", 0) == pytest.approx(
        microseconds - round(microseconds / cycle) * cycle, abs=0.2)
    asked["right_later_us"] += 40
    assert "right ear's delay: " in _asked(folder, _faded(tones), asked)


def test_a_modulated_tone_s_delay_is_not_met_a_cycle_away(folder):
    def swelling(delay):
        t = T - delay
        return 0.1 * np.sin(2 * np.pi * 4000 * t) * (
            1 + np.sin(2 * np.pi * 128 * t))

    sound = _faded([swelling(0), swelling(0.0005)])
    assert _asked(folder, sound, {"right_later_us": 500}) == "as asked"
    assert _asked(folder, sound, {"right_later_us": 250}).startswith(
        "right ear's delay: 500")


@pytest.mark.parametrize("made, said", [
    (20, "left loudness rate: 20 Hz, not 40 Hz (half)"),
    (80, "left loudness rate: 80 Hz, not 40 Hz (twice)"),
    (43, "left loudness rate: 43 Hz, not 40 Hz"),
])
def test_a_modulation_at_another_rate_is_named(folder, made, said):
    swell = 1 + np.sin(2 * np.pi * made * T)
    assert _asked(folder, _faded(_sine(1000, 0.1) * swell),
                  {"swells_hz": 40, "swells_percent": 100}) == said


def test_samples_saved_at_another_rate_than_theirs_are_named(folder):
    turns = np.arange(44100) / 44100
    sound = _faded(0.25 * np.sin(2 * np.pi * 1000 * turns))
    said = _asked(folder, sound, {"seconds": 1, "tone_hz": 1000})
    assert said.startswith("as if computed for 44100 samples a second, "
                           "not 48000; length: 0.91875 s, not 1 s; left "
                           "tone: 1088.4")
    assert _asked(folder, sound, {"seconds": 1, "tone_hz": 1000},
                  rate=44100) == "as asked"
    # A sound that is only too short was not.
    assert _asked(folder, sound, {"seconds": 1, "tone_hz": 1088.4354}) == \
        "length: 0.91875 s, not 1 s"


@pytest.mark.parametrize("seconds", [0.02, 0.05, 0.2, 1])
@pytest.mark.parametrize("hertz", [417.3, 1000, 3021.7])
def test_a_short_tone_is_held_to_what_its_length_decides(
        folder, seconds, hertz):
    sound = _faded(_sine(hertz)[:round(seconds * RATE)], 5)
    assert _asked(folder, sound, {"tone_hz": hertz}) == "as asked"
    off = max(0.1, hertz / 1000, 0.1 / seconds) * 1.2
    assert _asked(folder, sound, {"tone_hz": hertz + off}) != "as asked"


def test_a_high_tone_may_be_off_by_a_thousandth(folder):
    sound = _faded(_sine(4000))
    assert _asked(folder, sound, {"tone_hz": 4003}) == "as asked"
    assert _asked(folder, sound, {"tone_hz": 4005}) == \
        "left tone: 4000 Hz, not 4005 Hz"


def test_a_set_is_compared_with_its_table(folder):
    _write(folder, "a.wav", _faded(_sine(1000)))
    _write(folder, "b.wav", _faded(_sine(500)))
    _write(folder, "c.ogg.wav", _faded(_sine(300)))
    # As a spreadsheet writes it where a comma is the decimal sign.
    (folder / "asked.csv").write_text(
        "file;seconds;tone_hz;look_at\n?.wav;1,0;1000,0;\n"
        "b.wav;;500;no fade\nd.wav;1;;\n", encoding="utf-8-sig")
    names = _run(CHECK)
    assert [row.get("asked") for row in names["rows"]] == [
        "as asked", "as asked", None]
    assert names["problems"] == ["d.wav was asked for, and is not here"]
    for table, said in (
            ("tone\n1000\n", "the report has no 'tone' to ask for"),
            ("seconds\n1,2\n", "has no 'value without a name' to ask for"),
            ("seconds\ninf\n", "seconds cannot be inf")):
        (folder / "asked.csv").write_text(table)
        with pytest.raises(ValueError, match=said):
            _run(CHECK)
    # Only the first line says what separates the values.
    _write(folder, "a;b.wav", _faded(_sine(500)))
    (folder / "asked.csv").write_text("file,tone_hz\na;b.wav,500\n")
    assert _run(CHECK)["rows"][1]["asked"] == "as asked"


def test_a_report_can_be_the_request_for_the_next_set(folder):
    swell = 1 + np.sin(2 * np.pi * 40 * T)
    _write(folder, "a.wav", _faded(_sine(1000, 0.1) * swell))
    _write(folder, "b.wav", _faded([_sine(396.5), _sine(403.5)]))
    _write(folder, "c.wav", [_noise(), 0.5 * _noise()])
    assert "asked" not in _run(CHECK)["rows"][0]
    (folder.parent / "report.csv").rename(folder / "asked.csv")
    assert [row["asked"] for row in _run(CHECK)["rows"]] == ["as asked"] * 3
    _write(folder, "b.wav", _faded([_sine(403.5), _sine(396.5)]))
    a, b, c = _run(CHECK)["rows"]
    assert a["asked"] == c["asked"] == "as asked"
    assert b["asked"].startswith("the ears are swapped; ")
    # What a report says of an earlier request is not one.
    (folder.parent / "report.csv").rename(folder / "asked.csv")
    assert [row["asked"] for row in _run(CHECK)["rows"]] == ["as asked"] * 3


def test_the_page_s_example_of_a_table_is_read(folder):
    (example,) = re.findall(
        r"^\.\. code-block:: text\n\n((?: +[^\n]*\n)+)", PAGE, re.M)
    (folder / "asked.csv").write_text(textwrap.dedent(example))
    t = np.arange(10 * 8000) / 8000
    for name, left, right in (("beat_10.wav", 200, 210),
                              ("control.wav", 205, 205)):
        sound = np.sin(2 * np.pi * np.outer([left, right], t))
        _write(folder, name, sound * np.sqrt(2) * 10 ** (-25 / 20), rate=8000)
    names = _run(CHECK)
    assert names["problems"] == []
    assert [row["asked"] for row in names["rows"]] == ["as asked"] * 2


def test_the_form_asks_by_names_the_code_knows(folder):
    form = PAGE.partition('<details class="checker-asked">')[2]
    asked = re.findall(r'<input [^>]*name="(\w+)"',
                       form.partition("</details>")[0])
    assert len(asked) == 8
    said = _asked(folder, _faded([_sine(1000)] * 2),
                  dict.fromkeys(asked, 0.5))
    assert said.count("; ") >= len(asked)


def test_the_script_uses_the_names_the_code_leaves(folder):
    path = DOCS / "_static" / "sound-checker.js"
    if not path.exists():
        pytest.skip("the source distribution does not carry the scripts")
    script = path.read_text()
    worker = (path.parent / "playground-worker.js").read_text()
    assert 'querySelector("form.checker")' in script
    assert '<form class="playground checker"' in PAGE
    assert 'querySelector("#the-code pre")' in script
    assert "\nThe code\n--------\n" in PAGE
    assert 'folder: "stimuli"' in script
    assert "const { run, code, files, draw, folder, inputs, take" in worker
    assert 'inputs["asked.csv"] = request' in script
    assert 'querySelectorAll(".checker-asked input")' in script
    (folder / "asked.csv").write_text("tone_hz\n400\n")
    swell = 1 + np.sin(2 * np.pi * 40 * T)
    row = _row(folder, _faded([_sine(400) * swell / 2,
                               _sine(400, 0.1) * swell]))
    names = _run(CHECK)
    taken = re.search(r'take: \[(.*)\]', script).group(1)
    assert set(re.findall(r'"(\w+)"', taken)) <= set(names)
    used = set(re.findall(r"\brow\.(\w+)", script))
    used |= {name.replace("*", side)
             for name in re.findall(r'pair\(row, "([\w*]+)"', script)
             for side in ("left", "right")}
    used |= {f"silence_{end}_ms" for end in ("before", "after")}
    assert used <= set(row)
