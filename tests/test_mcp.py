"""The MCP server's tools: what they render, measure, write and refuse.

An agent cannot listen, so the measurements each tool returns are what it
checks a render by. They are tested here against stimuli whose answer is
known: a binaural beat's channels 10 Hz apart, a monaural beat's loudness
moving at 10 Hz, an amplitude modulation's depth. The renders are tested
through those measurements and through the files read back.

The server itself needs the ``mcp`` extra; its tests skip without it.
"""
import asyncio
import hashlib
import inspect
import json
from pathlib import Path
import re
import runpy
import sys
import textwrap

import numpy as np
import pytest
import soundfile

import music
from music import mcp as tools_module
from music.mcp import Tools, level, measure

FIXTURES = Path(__file__).parent / "fixtures"
AGENTS = Path(__file__).parent.parent / "docs" / "agents.rst"


@pytest.fixture
def tools(tmp_path):
    return Tools(tmp_path / "renders")


def _read(found):
    sound, rate = soundfile.read(found["file"], always_2d=True)
    return sound.T, rate


# --- Levels and measurements ----------------------------------------------

def test_level_brings_a_sound_to_an_rms_of_minus_20_db():
    levelled = level(0.01 * music.note(440, duration=1))
    assert 20 * np.log10(np.sqrt(np.mean(levelled ** 2))) == \
        pytest.approx(-20)


def test_level_stops_at_the_peak_when_the_rms_would_pass_it():
    click = np.zeros(44100)
    click[100] = 0.3
    assert np.max(np.abs(level(click))) == pytest.approx(10 ** (-1 / 20))


def test_level_scales_both_channels_by_one_factor():
    stereo = np.vstack([music.note(440, duration=1),
                        0.25 * music.note(440, duration=1)])
    levelled = level(stereo)
    assert np.max(np.abs(levelled[1])) / np.max(np.abs(levelled[0])) == \
        pytest.approx(0.25)


@pytest.mark.parametrize("sound, refusal", [
    (np.zeros(100), "^the sound is silent$"),
    (np.array([1.0, np.nan]), "^the sound holds a value that is not finite$")])
def test_level_refuses_silence_and_what_is_not_finite(sound, refusal):
    with pytest.raises(ValueError, match=refusal):
        level(sound)


def test_a_binaural_beat_measures_one_tone_to_each_ear_10_hz_apart():
    found = measure(music.binaural_beats(200, 10, duration=2), 44100)
    left, right = found["channels"]
    assert (left["strongest_hz"], right["strongest_hz"]) == (195.0, 205.0)
    assert left["loudness_moves_hz"] is None
    assert left["loudness_depth"] == 0.0
    assert found["seconds"] == 2.0 and found["sample_rate"] == 44100


@pytest.mark.parametrize("stimulus, rate", [
    (music.monaural_beats(200, 10, duration=2), 10.0),
    (music.isochronic_tones(200, 6, duration=2), 6.0),
    (music.amplitude_modulation(200, 7, 0.5, duration=2), 7.0),
])
def test_a_modulated_tone_measures_the_rate_its_loudness_moves_at(
        stimulus, rate):
    (channel,) = measure(stimulus, 44100)["channels"]
    assert channel["loudness_moves_hz"] == rate


def test_a_sound_of_an_odd_length_is_measured_as_one_of_an_even_one():
    # The analytic signal has no Nyquist bin to halve at an odd length.
    odd = music.monaural_beats(200, 10, number_of_samples=88201)
    (channel,) = measure(odd, 44100)["channels"]
    assert channel["loudness_moves_hz"] == 10.0
    assert channel["loudness_depth"] == pytest.approx(
        measure(odd[:-1], 44100)["channels"][0]["loudness_depth"], abs=1e-3)


@pytest.mark.parametrize("depth", [0.2, 0.5, 0.8])
def test_an_amplitude_modulation_measures_its_depth(depth):
    stimulus = music.amplitude_modulation(200, 7, depth, duration=2)
    (channel,) = measure(stimulus, 44100)["channels"]
    assert channel["loudness_depth"] == pytest.approx(depth, abs=0.01)


def test_a_tone_between_bins_is_measured_between_them():
    # 2 s at 44.1 kHz puts a bin every 0.5 Hz; 440.2 Hz lies between two.
    found = measure(music.note(440.2, duration=2), 44100)
    assert found["channels"][0]["strongest_hz"] == pytest.approx(440.2,
                                                                 abs=0.02)


def test_the_strongest_frequency_can_be_the_last_bin():
    nyquist = np.tile([1.0, -1.0], 500)
    assert measure(nyquist, 1000)["channels"][0]["strongest_hz"] == 500.0


def test_a_steady_tone_measures_no_movement_and_its_level():
    found = measure(0.5 * music.bandlimited_note(440, duration=1), 44100)
    assert found["peak_dbfs"] == pytest.approx(-6.02, abs=0.01)
    assert found["rms_dbfs"] == pytest.approx(-9.03, abs=0.01)
    assert found["channels"][0]["loudness_moves_hz"] is None


def test_silence_measures_none_where_it_has_no_value():
    found = measure(np.zeros(4410), 44100)
    (channel,) = found["channels"]
    assert found["peak_dbfs"] is None and found["rms_dbfs"] is None
    assert channel == {"strongest_hz": None, "loudness_moves_hz": None,
                       "loudness_depth": 0.0}


def test_a_sound_too_short_for_two_cycles_of_movement_names_none():
    # A tenth of a second has no two cycles below 20 Hz, and nothing
    # in it moves faster.
    found = measure(music.note(440, duration=0.004), 44100)
    assert found["channels"][0]["loudness_moves_hz"] is None


def test_the_measurements_are_plain_numbers_json_can_carry():
    found = measure(music.binaural_beats(200, 10, duration=1), 44100)
    assert json.loads(json.dumps(found)) == found


# --- Where the tools write ---------------------------------------------

def test_the_folder_is_the_one_given(tmp_path):
    assert Tools(tmp_path).out == tmp_path.resolve()


def test_without_one_the_environment_names_it(tmp_path, monkeypatch):
    monkeypatch.setenv("MUSIC_MCP_OUT", str(tmp_path / "elsewhere"))
    assert Tools().out == (tmp_path / "elsewhere").resolve()


def test_without_either_it_is_a_folder_in_the_working_directory(
        tmp_path, monkeypatch):
    monkeypatch.delenv("MUSIC_MCP_OUT", raising=False)
    monkeypatch.chdir(tmp_path)
    assert Tools().out == (tmp_path / "music-renders").resolve()


def test_the_folder_is_made_when_a_tool_first_writes(tools):
    assert not tools.out.exists()
    tools.render_noise(duration=0.2, seed=1)
    assert tools.out.is_dir()


def test_asking_again_finds_the_same_file_and_asking_otherwise_another(
        tools):
    first = tools.render_noise("pink", duration=0.5, seed=3)
    again = tools.render_noise("pink", duration=0.5, seed=3)
    other = tools.render_noise("pink", duration=0.5, seed=4)
    assert first["file"] == again["file"] != other["file"]
    assert len(list(tools.out.iterdir())) == 2


def test_a_file_is_written_at_its_rate_and_level_as_16_bit_wav(tools):
    found = tools.render_notes([{"freq": 440, "duration": 1}],
                               sample_rate=48000)
    sound, rate = _read(found)
    info = soundfile.info(found["file"])
    assert (info.format, info.subtype, rate) == ("WAV", "PCM_16", 48000)
    assert 20 * np.log10(np.sqrt(np.mean(sound ** 2))) == \
        pytest.approx(-20, abs=0.01)
    assert found["rms_dbfs"] == -20.0


@pytest.mark.parametrize("rate", [4000, 7999, 384001, 500000, 44100.5,
                                  "44100", True])
def test_a_rate_out_of_range_or_not_a_number_is_refused(tools, rate):
    with pytest.raises(ValueError, match="sample_rate"):
        tools.render_noise(duration=0.2, sample_rate=rate)


def test_without_a_rate_the_package_default_is_used(tools):
    with music.set_sample_rate(22050):
        found = tools.render_noise(duration=0.2, seed=1)
    assert found["sample_rate"] == 22050


# --- render_notes -------------------------------------------------------

def test_a_note_is_rendered_at_its_frequency_and_length(tools):
    found = tools.render_notes([{"freq": 330, "duration": 1.5}])
    assert found["channels"][0]["strongest_hz"] == pytest.approx(330,
                                                                 abs=0.1)
    assert found["seconds"] == 1.5


def test_notes_without_a_start_follow_each_other(tools):
    found = tools.render_notes([{"freq": 440, "duration": 0.5},
                                {"freq": 550, "duration": 0.25},
                                {"freq": 660, "duration": 0.25}])
    sound, rate = _read(found)
    assert found["seconds"] == 1.0
    # The second note sounds in its quarter second, and only there.
    second = sound[0, int(0.55 * rate):int(0.7 * rate)]
    assert measure(second, rate)["channels"][0]["strongest_hz"] == \
        pytest.approx(550, abs=4)


def test_notes_with_one_start_sound_together_at_their_gains(tools):
    found = tools.render_notes([
        {"freq": 440, "duration": 1, "start": 0},
        {"freq": 660, "duration": 1, "start": 0, "gain_db": -12}])
    sound, rate = _read(found)
    spectrum = np.abs(np.fft.rfft(sound[0] * np.hanning(sound.shape[1])))
    bins = np.fft.rfftfreq(sound.shape[1], 1 / rate)
    ratio = spectrum[np.argmin(np.abs(bins - 660))] / \
        spectrum[np.argmin(np.abs(bins - 440))]
    assert 20 * np.log10(ratio) == pytest.approx(-12, abs=0.1)
    assert found["seconds"] == 1.0


def test_a_later_start_leaves_silence_before_it(tools):
    found = tools.render_notes([{"freq": 440, "duration": 0.5,
                                 "start": 0.5}])
    sound, rate = _read(found)
    assert found["seconds"] == 1.0
    assert not sound[0, :int(0.5 * rate)].any()


def test_a_fixed_pitch_has_no_partial_above_the_nyquist_frequency(tools):
    # A sawtooth at 5 kHz: its fourth harmonic and above would fold.
    found = tools.render_notes([{"freq": 5000, "duration": 1}],
                               waveform="sawtooth")
    sound, rate = _read(found)
    spectrum = np.abs(np.fft.rfft(sound[0] * np.hanning(sound.shape[1])))
    bins = np.fft.rfftfreq(sound.shape[1], 1 / rate)
    harmonics = np.min(np.abs(bins[:, None] % 5000 - [0, 5000]), axis=1)
    between = spectrum[(harmonics > 200) & (bins > 1000)]
    assert np.max(between) < 1e-3 * np.max(spectrum)


def test_a_note_with_a_vibrato_moves_around_its_pitch(tools):
    found = tools.render_notes([{"freq": 440, "duration": 2,
                                 "vibrato_freq": 5,
                                 "vibrato_semitones": 1}])
    sound, rate = _read(found)
    # Its instantaneous frequency, from the phase of the analytic signal,
    # swings a semitone each way about 440 Hz.
    n = sound.shape[1]
    gain = np.zeros(n)
    gain[0], gain[1:n // 2], gain[n // 2] = 1, 2, 1
    phase = np.unwrap(np.angle(np.fft.ifft(np.fft.fft(sound[0]) * gain)))
    inst = np.diff(phase)[rate // 4:-rate // 4] * rate / (2 * np.pi)
    assert np.max(inst) == pytest.approx(440 * 2 ** (1 / 12), rel=0.01)
    assert np.min(inst) == pytest.approx(440 * 2 ** (-1 / 12), rel=0.01)


def test_a_vibrato_of_no_depth_is_a_fixed_pitch(tools):
    plain = tools.render_notes([{"freq": 440, "duration": 0.5}])
    still = tools.render_notes([{"freq": 440, "duration": 0.5,
                                 "vibrato_freq": 5}])
    np.testing.assert_array_equal(_read(plain)[0], _read(still)[0])


@pytest.mark.parametrize("notes, refusal", [
    ([], "between 1 and"),
    ([{"freq": 440}], "needs a freq and a duration"),
    ([{"duration": 1}], "needs a freq and a duration"),
    ([{"freq": 440, "duration": 1, "pitch": 3}], r"\['pitch'\]"),
    ([{"freq": 30000, "duration": 1}], "freq must be at most 22050"),
    ([{"freq": 0, "duration": 1}], "freq must be more than 0"),
    ([{"freq": 440, "duration": -1}], "duration must be more than 0"),
    ([{"freq": 440, "duration": 1, "start": -1}], "start must be at least"),
    ([{"freq": 440, "duration": 1, "gain_db": 3}], "gain_db must be at"),
    ([{"freq": 440, "duration": 1, "vibrato_semitones": 13}],
     "vibrato_semitones must be at most 12"),
    ([{"freq": 440, "duration": 1, "vibrato_freq": -1}],
     "vibrato_freq must be at least 0"),
    ([{"freq": "440", "duration": 1}], "freq must be a number"),
])
def test_render_notes_refuses_what_it_cannot_render(tools, notes, refusal):
    with pytest.raises(ValueError, match=refusal):
        tools.render_notes(notes)


def test_render_notes_refuses_a_waveform_there_is_not(tools):
    with pytest.raises(ValueError, match="no waveform 'organ'; there are "
                                         "sine, sawtooth, square, triangle"):
        tools.render_notes([{"freq": 440, "duration": 1}], waveform="organ")


def test_render_notes_refuses_more_notes_than_it_takes(tools, monkeypatch):
    monkeypatch.setattr(tools_module, "MAX_EVENTS", 2)
    with pytest.raises(ValueError, match="between 1 and 2 notes"):
        tools.render_notes([{"freq": 440, "duration": 0.1}] * 3)


def test_render_notes_refuses_notes_that_last_too_long(tools, monkeypatch):
    monkeypatch.setattr(tools_module, "MAX_SECONDS", 1.0)
    with pytest.raises(ValueError, match="the notes last 1.5 s"):
        tools.render_notes([{"freq": 440, "duration": 0.75}] * 2)


# --- render_noise -------------------------------------------------------

@pytest.mark.parametrize("colour, slope", [("white", 0), ("pink", -3),
                                           ("brown", -6), (3.0, 3)])
def test_noise_has_its_colour_s_slope(tools, colour, slope):
    found = tools.render_noise(colour, duration=4, seed=1)
    sound, rate = _read(found)
    spectrum = np.abs(np.fft.rfft(sound[0])) ** 2
    bins = np.fft.rfftfreq(sound.shape[1], 1 / rate)
    octaves = [np.mean(spectrum[(bins >= low) & (bins < 2 * low)])
               for low in (500, 1000, 2000, 4000)]
    per_octave = 10 * np.diff(np.log10(octaves))
    assert np.mean(per_octave) == pytest.approx(slope, abs=0.5)


def test_noise_with_a_seed_is_the_same_noise_again(tools, tmp_path):
    other = Tools(tmp_path / "other")
    np.testing.assert_array_equal(
        _read(tools.render_noise(duration=0.3, seed=9))[0],
        _read(other.render_noise(duration=0.3, seed=9))[0])


@pytest.mark.parametrize("colour", ["grey", "3"])
def test_noise_refuses_a_colour_there_is_not(tools, colour):
    with pytest.raises(ValueError):
        tools.render_noise(colour, duration=0.2)


def test_noise_refuses_a_duration_too_long(tools):
    with pytest.raises(ValueError, match="duration must be at most 600"):
        tools.render_noise(duration=601)


def _power(found):
    sound, rate = _read(found)
    return (np.abs(np.fft.rfft(sound[0])) ** 2,
            np.fft.rfftfreq(sound.shape[1], 1 / rate))


def _down_db(power, freqs, outside, inside):
    return 10 * np.log10(power[outside(freqs)].sum()
                         / power[inside(freqs)].sum())


def test_a_band_keeps_the_noise_inside_it_and_nothing_outside(tools):
    # The same seed draws the same noise with a band and without one, so
    # inside the band the two spectra match, up to the level, and outside
    # it the band takes the power away. The 20 ms fades spread each
    # component over about 1 / 0.02 s = 50 Hz, so the measurement starts
    # 50 Hz past each edge.
    banded, freqs = _power(tools.render_noise(
        "pink", duration=4, seed=1, band=(500, 2000)))
    plain, _ = _power(tools.render_noise("pink", duration=4, seed=1))
    inside = (freqs >= 500) & (freqs <= 2000)
    assert np.corrcoef(banded[inside], plain[inside])[0, 1] > 0.999
    for low, high in ((0, 450), (2050, freqs[-1])):
        def outside(f):
            return (f >= low) & (f <= high)

        def band(f):
            return (f >= 500) & (f <= 2000)

        removed = (_down_db(banded, freqs, outside, band)
                   - _down_db(plain, freqs, outside, band))
        assert removed < -40, (low, high, removed)


def test_an_open_edge_runs_to_zero_or_to_nyquist(tools):
    # Without a band the noise stops at 15 kHz, as music.noise does; an
    # open top runs on to the Nyquist frequency, 22,050 Hz.
    top, freqs = _power(tools.render_noise(
        "white", duration=1, seed=2, band=(500, None)))
    plain, _ = _power(tools.render_noise("white", duration=1, seed=2))
    high = (freqs >= 16000) & (freqs <= 22000)
    assert top[high].mean() > 0.5 * top[(freqs >= 1000)
                                        & (freqs <= 15000)].mean()
    assert plain[high].sum() < 1e-4 * plain.sum()
    assert top[freqs <= 450].sum() < 1e-4 * top.sum()
    bottom, freqs = _power(tools.render_noise(
        "white", duration=1, seed=2, band=(None, 300)))
    assert bottom[freqs >= 350].sum() < 1e-4 * bottom.sum()
    assert bottom[(freqs >= 2) & (freqs <= 15)].sum() > 0


def test_a_band_open_below_starts_at_zero_hertz(tools):
    # Four seconds have components at 0.25, 0.5 and 0.75 Hz, which a band
    # starting anywhere above 0 Hz would lose.
    rate = 48000
    found = tools.render_noise("white", duration=4, seed=2, sample_rate=rate,
                               band=(None, 300))
    _same(found, music.adsr(
        sonic_vector=music.noise("white", duration=4, min_freq=0,
                                 max_freq=300, sample_rate=rate, seed=2),
        attack_ms=20, decay_ms=0, sustain_level=0, release_ms=20,
        sample_rate=rate), rate)


def test_two_bands_of_the_same_noise_are_two_files(tools):
    first, second, again = (
        tools.render_noise("pink", duration=1, seed=1, band=band)["file"]
        for band in ((500, 2000), (500, 2001), (500, 2000)))
    assert first != second
    assert first == again


def test_noise_without_a_band_keeps_the_name_it_had(tools):
    # Files already rendered keep answering to the same request.
    found = tools.render_noise("pink", duration=1, seed=1)
    digest = hashlib.sha256(json.dumps(
        ["pink", 1.0, 1, 44100], sort_keys=True).encode()).hexdigest()
    assert Path(found["file"]).name == f"noise-{digest[:12]}.wav"
    assert tools.render_noise("pink", duration=1, seed=1,
                              band=(500, None))["file"] != found["file"]


@pytest.mark.parametrize("band, said", [
    ((2000, 500), "must be below its high edge"),
    ((500, 500), "must be below its high edge"),
    ((500, 30000), "above the Nyquist frequency, 22050 Hz"),
    ((25000, None), "above the Nyquist frequency"),
    ((-1, 500), "low edge must be at least 0"),
    ((None, 0), "high edge must be more than 0"),
    ((500, float("nan")), "must be finite"),
    ((True, 500), "must be a number"),
    ((500,), "two edges"),
    ("500-2000", "two edges"),
])
def test_a_band_that_cannot_be_rendered_is_refused(tools, band, said):
    with pytest.raises(ValueError, match=said):
        tools.render_noise("pink", duration=0.2, band=band)


# --- render_stimulus ----------------------------------------------------

def test_a_binaural_beat_is_rendered_as_asked(tools):
    found = tools.render_stimulus(
        "binaural_beats", 2, {"carrier_freq": 300, "beat_freq": 6})
    left, right = found["channels"]
    assert (left["strongest_hz"], right["strongest_hz"]) == (297.0, 303.0)
    assert "sstim" not in found


def test_a_stimulus_takes_the_package_defaults_for_what_is_left_out(tools):
    found = tools.render_stimulus("isochronic_tones", 2)
    assert found["channels"][0]["loudness_moves_hz"] == 10.0


def test_modulated_noise_takes_its_colour_by_name(tools):
    found = tools.render_stimulus("modulated_noise", 3, {
        "noise_type": "pink", "modulation_freq": 4, "seed": 2})
    assert found["channels"][0]["loudness_moves_hz"] == 4.0


@pytest.mark.parametrize("technique, parameters, refusal", [
    ("binaural", {}, "no stimulus named 'binaural'; the seven are "
                     "binaural_beats, monaural_beats"),
    ("binaural_beats", {"beat": 4}, "binaural_beats has no parameter "
                                    "'beat'; it takes carrier_freq, "
                                    "beat_freq$"),
    ("binaural_beats", {"waveform_table": 1}, "no parameter "
                                              "'waveform_table'"),
    ("binaural_beats", {"beat_freq": "4"}, "beat_freq must be a number"),
    ("amplitude_modulation", {"noise_type": "pink"}, "no parameter"),
])
def test_render_stimulus_refuses_what_it_cannot_render(
        tools, technique, parameters, refusal):
    with pytest.raises(ValueError, match=refusal):
        tools.render_stimulus(technique, 1, parameters)


def test_a_stimulus_is_described_in_sstim_beside_its_file(tools):
    pytest.importorskip("rdflib")
    from music.stimulation.sstim import from_sstim_graph, render_sstim

    found = tools.render_stimulus(
        "binaural_beats", 2, {"carrier_freq": 300, "beat_freq": 6},
        describe=True, base="https://lab.example/stimuli/")
    assert found["sstim"] == found["file"][:-4] + ".ttl"
    described = from_sstim_graph(found["sstim"])
    assert described.generator == "binaural_beats"
    assert "lab.example/stimuli/" in open(found["sstim"]).read()
    np.testing.assert_allclose(
        level(render_sstim(found["sstim"])), _read(found)[0],
        atol=2 ** -14)


def test_the_seven_stimuli_are_sstim_s_and_the_package_s():
    from music.stimulation import stimuli

    assert set(tools_module.STIMULI) == set(stimuli.__all__)
    if __import__("importlib").util.find_spec("rdflib"):
        from music.stimulation.sstim import STIMULI

        assert tools_module.STIMULI == STIMULI


def test_a_stimulus_renders_without_the_sstim_extra(tools, monkeypatch):
    monkeypatch.setitem(sys.modules, "music.stimulation.sstim", None)
    found = tools.render_stimulus("monaural_beats", 1, {"beat_freq": 4})
    assert found["channels"][0]["loudness_moves_hz"] == 4.0


def test_an_integer_parameter_stays_one(tools, monkeypatch):
    given = {}
    real = music.modulated_noise

    @__import__("functools").wraps(real)
    def recorded(**arguments):
        given.update(arguments)
        return real(**arguments)

    monkeypatch.setattr(music, "modulated_noise", recorded)
    tools.render_stimulus("modulated_noise", 1, {"seed": 7,
                                                 "modulation_freq": 4})
    assert type(given["seed"]) is int and given["seed"] == 7
    assert type(given["modulation_freq"]) is int


def test_describing_without_the_sstim_extra_says_what_to_install(
        tools, monkeypatch):
    monkeypatch.setitem(sys.modules, "music.stimulation.sstim", None)
    with pytest.raises(ValueError, match=r"pip install 'music\[sstim\]'"):
        tools.render_stimulus("binaural_beats", 1, describe=True)


# --- render_session -----------------------------------------------------

PHASES = [
    {"technique": "binaural_beats", "duration": 2,
     "parameters": {"carrier_freq": 200, "beat_freq": 10}},
    {"technique": "modulated_noise", "duration": 2, "ramp": 0.5,
     "label": "pink", "parameters": {"noise_type": "pink", "seed": 1}},
]


def test_a_session_lasts_the_sum_of_its_phases_and_lists_them(tools):
    found = tools.render_session(PHASES, end_ramp=0.25)
    assert found["seconds"] == 4.0
    assert found["phases"] == [
        {"technique": "binaural_beats", "duration": 2.0,
         "carrier_freq": 200.0, "beat_freq": 10.0},
        {"technique": "modulated_noise", "duration": 2.0,
         "noise_type": "pink", "seed": 1.0}]


def test_a_session_plays_its_phases_in_order(tools):
    found = tools.render_session(PHASES)
    sound, rate = _read(found)
    first = measure(sound[:, :int(1.2 * rate)], rate)["channels"]
    assert [channel["strongest_hz"] for channel in first] == \
        pytest.approx([195, 205], abs=1)


def test_a_session_is_described_in_sstim_and_reads_back(tools):
    pytest.importorskip("rdflib")
    from music.stimulation.sstim import render_sstim

    found = tools.render_session(PHASES, describe=True)
    np.testing.assert_allclose(level(render_sstim(found["sstim"])),
                               _read(found)[0], atol=2 ** -14)


@pytest.mark.parametrize("phases, refusal", [
    ([], "at least one phase"),
    ([{"technique": "binaural_beats"}], "needs a technique and a duration"),
    ([{"duration": 1}], "needs a technique and a duration"),
    ([{"technique": "binaural_beats", "duration": 1, "volume": 1}],
     r"\['volume'\]"),
    ([{"technique": "binaural_beats", "duration": 1, "gain": -1}],
     "gain must be at least 0"),
    ([{"technique": "binaural_beats", "duration": 1, "ramp": -1}],
     "ramp must be at least 0"),
    ([{"technique": "binaural_beats", "duration": 0}],
     "duration must be more than 0"),
])
def test_render_session_refuses_what_it_cannot_render(tools, phases,
                                                      refusal):
    with pytest.raises(ValueError, match=refusal):
        tools.render_session(phases)


def test_render_session_refuses_a_session_too_long(tools, monkeypatch):
    monkeypatch.setattr(tools_module, "MAX_SECONDS", 3.0)
    with pytest.raises(ValueError, match="the session lasts 4 s"):
        tools.render_session(PHASES)


def test_render_session_refuses_a_negative_end_ramp(tools):
    with pytest.raises(ValueError, match="end_ramp must be at least 0"):
        tools.render_session(PHASES, end_ramp=-1)


# --- render_sstim -------------------------------------------------------

def test_a_description_another_tool_wrote_is_rendered_with_its_controls(
        tools):
    pytest.importorskip("rdflib")
    from music.stimulation.sstim import render_sstim

    given = json.loads((FIXTURES / "sstim_third_party_am.render.json")
                       .read_text())
    path = str(FIXTURES / "sstim_third_party_am.ttl")
    found = tools.render_sstim(path, controls=given["controls"],
                               sample_rate=given["sample_rate"])
    # The description states 40 ms: too short for its 9 Hz modulation to
    # show, so the file is checked against the package's own render.
    assert (found["seconds"], found["sample_rate"]) == (0.04, 48000)
    np.testing.assert_allclose(
        _read(found)[0][0],
        level(render_sstim(path, controls=given["controls"],
                           sample_rate=48000)), atol=2 ** -14)


def test_a_duration_the_description_contradicts_is_refused(tools):
    pytest.importorskip("rdflib")
    with pytest.raises(ValueError, match=r"the description states 0.04 "
                                         r"\(a stimulus, rendered as "
                                         r"amplitude_modulation; it needs "
                                         r"sample_rate, modulation_depth\)"):
        tools.render_sstim(str(FIXTURES / "sstim_third_party_am.ttl"),
                           duration=2.0)


def test_a_description_short_of_a_control_says_what_it_needs(tools):
    pytest.importorskip("rdflib")
    with pytest.raises(ValueError, match=r"a stimulus, rendered as "
                                         r"amplitude_modulation; it needs "
                                         r"sample_rate, modulation_depth"):
        tools.render_sstim((FIXTURES / "sstim_third_party_am.ttl")
                           .read_text())


def test_what_is_not_turtle_is_refused_with_the_reader_s_reason(tools):
    pytest.importorskip("rdflib")
    with pytest.raises(ValueError, match="URI RDF input denied"):
        tools.render_sstim("https://example.org/a.ttl")


def test_a_graph_naming_no_stimulus_says_it_renders_nothing_known(tools):
    pytest.importorskip("rdflib")
    turtle = ("@prefix ex: <https://example.org/> .\n"
              "ex:a ex:b ex:c .\n")
    with pytest.raises(ValueError, match="nothing known"):
        tools.render_sstim(turtle)


def test_render_sstim_takes_a_duration_and_refuses_one_too_long(tools):
    pytest.importorskip("rdflib")
    with pytest.raises(ValueError, match="duration must be at most"):
        tools.render_sstim("x", duration=601)


def test_rendering_sstim_without_the_extra_says_what_to_install(
        tools, monkeypatch):
    monkeypatch.setitem(sys.modules, "music.stimulation.sstim", None)
    with pytest.raises(ValueError, match=r"pip install 'music\[sstim\]'"):
        tools.render_sstim("x")


def test_a_duration_given_is_the_duration_rendered(tools):
    pytest.importorskip("rdflib")
    from music.stimulation.sstim import to_sstim_graph

    turtle = to_sstim_graph("isochronic_tones", duration=4.0).serialize(
        format="turtle")
    found = tools.render_sstim(turtle)
    assert found["seconds"] == 4.0
    assert tools.render_sstim(turtle, duration=4.0)["seconds"] == 4.0


# --- sing -----------------------------------------------------------------

def test_singing_without_its_programs_says_what_to_install(tools,
                                                           monkeypatch):
    from music.singing import psola

    monkeypatch.setattr(psola, "missing_requirements",
                        lambda effect=None: ["espeak-ng",
                                             "praat-parselmouth"])
    with pytest.raises(ValueError, match="singing needs espeak-ng and "
                                         "praat-parselmouth"):
        tools.sing("la", [0], [1])


def test_sing_passes_the_score_to_the_singer_in_abc_s_terms(tools,
                                                            monkeypatch):
    from music.singing import psola

    heard = {}

    def singer(**score):
        heard.update(score)
        return music.note(262, duration=1)

    monkeypatch.setattr(psola, "missing_requirements", lambda effect=None: [])
    monkeypatch.setattr(music, "sing", singer)
    found = tools.sing("Si-_lent night", [7, 9, 7, 4], [1.5, 0.5, 1, 3],
                       meter="6/8", unit="1/8", tempo=100, language="de",
                       effect="tremolo")
    assert heard == {"text": "Si-_lent night", "notes": (7, 9, 7, 4),
                     "durs": (1.5, 0.5, 1, 3), "M": "6/8", "L": "1/8",
                     "Q": 100.0, "lang": "de", "effect": "tremolo"}
    assert found["channels"][0]["strongest_hz"] == pytest.approx(262,
                                                                 abs=0.1)


def test_a_song_longer_than_a_tool_renders_is_refused(tools, monkeypatch):
    from music.singing import psola

    monkeypatch.setattr(psola, "missing_requirements", lambda effect=None: [])
    monkeypatch.setattr(music, "sing",
                        lambda **score: music.note(262, duration=2))
    monkeypatch.setattr(tools_module, "MAX_SECONDS", 1.0)
    with pytest.raises(ValueError, match="the sound would last 2 s"):
        tools.sing("la", [0], [4])


def test_sing_refuses_a_tempo_that_is_not_positive(tools, monkeypatch):
    from music.singing import psola

    monkeypatch.setattr(psola, "missing_requirements", lambda effect=None: [])
    with pytest.raises(ValueError, match="tempo must be more than 0"):
        tools.sing("la", [0], [1], tempo=0)


# --- sonify -------------------------------------------------------------

def test_the_value_furthest_from_the_mean_lies_an_octave_from_it(tools):
    found = tools.sonify([1, 2, 3])
    assert found["mapping"] == {
        "reference_value": 2.0, "reference_hz": 440.0,
        "semitones_per_unit": 12.0, "seconds_per_value": 0.1,
        "lowest_hz": 220.0, "highest_hz": 880.0}
    assert found["seconds"] == pytest.approx(0.3)


def test_each_value_sounds_at_the_pitch_its_mapping_gives(tools):
    found = tools.sonify([0, 1, 2], seconds_per_value=0.5,
                         reference_value=0, reference_hz=220,
                         semitones_per_unit=7)
    sound, rate = _read(found)
    heard = [measure(sound[:, int((i + 0.1) * 0.5 * rate):
                           int((i + 0.9) * 0.5 * rate)], rate)
             ["channels"][0]["strongest_hz"] for i in range(3)]
    assert heard == pytest.approx([220 * 2 ** (7 * i / 12)
                                   for i in range(3)], abs=1)


def test_a_scale_moves_each_note_to_its_nearest_degree_and_says_how_far(
        tools):
    found = tools.sonify([0, 1, 6, 13, -1], reference_value=0,
                         semitones_per_unit=1, scale="major")
    # 1 is a semitone from both 0 and 2; 6 is between 5 and 7; 13 is an
    # octave and a semitone; -1 is a degree, an octave down.
    assert found["largest_move_semitones"] == 1.0
    assert found["mapping"]["scale"] == "major"
    assert found["mapping"]["highest_hz"] == pytest.approx(
        440 * 2 ** (12 / 12), abs=1e-3)


def test_a_series_that_does_not_move_is_one_pitch(tools):
    found = tools.sonify([5, 5, 5])
    assert found["mapping"]["semitones_per_unit"] == 0.0
    assert found["mapping"]["lowest_hz"] == found["mapping"]["highest_hz"] \
        == 440.0


@pytest.mark.parametrize("arguments, refusal", [
    ({"values": []}, "between 1 and"),
    ({"values": [1, "a"]}, "a value must be a number"),
    ({"values": [1, float("nan")]}, "a value must be finite"),
    ({"values": [1, 2], "seconds_per_value": 0.01},
     "seconds_per_value must be at least 0.05"),
    ({"values": [0, 200], "semitones_per_unit": 1},
     "keep them from 20 Hz to below"),
    ({"values": [1, 2], "reference_hz": 0}, "reference_hz must be more"),
    ({"values": [1, 2], "scale": "blues"}, "blues"),
])
def test_sonify_refuses_what_it_cannot_render(tools, arguments, refusal):
    with pytest.raises((ValueError, KeyError), match=refusal):
        tools.sonify(**arguments)


def test_sonify_refuses_a_melody_too_long(tools, monkeypatch):
    monkeypatch.setattr(tools_module, "MAX_SECONDS", 1.0)
    with pytest.raises(ValueError, match="the melody would last 2 s"):
        tools.sonify([1] * 20)


def test_sonify_refuses_more_values_than_it_takes(tools, monkeypatch):
    monkeypatch.setattr(tools_module, "MAX_EVENTS", 2)
    with pytest.raises(ValueError, match="between 1 and 2 values"):
        tools.sonify([1, 2, 3])


# --- music_theory -------------------------------------------------------

def test_without_a_name_it_lists_the_names(tools):
    assert tools.music_theory("chord")["names"] == sorted(music.CHORDS)
    assert tools.music_theory()["names"] == sorted(music.SCALES)


def test_a_scale_s_frequencies_from_its_tonic(tools):
    found = tools.music_theory("scale", "dorian", tonic_hz=220)
    assert found["semitones"] == [0, 2, 3, 5, 7, 9, 10]
    assert found["frequencies"][4] == pytest.approx(220 * 2 ** (7 / 12),
                                                    abs=1e-4)


def test_a_chord_s_frequencies_from_its_root(tools):
    found = tools.music_theory("chord", "minor seventh", tonic_hz=110)
    assert found["semitones"] == [0, 3, 7, 10]
    assert found["frequencies"][0] == 110.0


@pytest.mark.parametrize("kind, name, refusal", [
    ("mode", None, "kind is 'scale' or 'chord'"),
    ("scale", "blues", "no scale named 'blues'; there are aeolian"),
])
def test_music_theory_refuses_what_there_is_not(tools, kind, name,
                                                refusal):
    with pytest.raises(ValueError, match=refusal):
        tools.music_theory(kind, name)


def test_music_theory_writes_nothing(tools):
    tools.music_theory("scale", "major")
    assert not tools.out.exists()


# --- measure_audio ------------------------------------------------------

def test_a_file_is_measured_as_it_was_written(tools, tmp_path):
    path = tmp_path / "beat.wav"
    soundfile.write(str(path), music.binaural_beats(250, 8, duration=2).T,
                    44100)
    found = tools.measure_audio(str(path))
    assert found["file"] == str(path.resolve())
    assert [c["strongest_hz"] for c in found["channels"]] == [246.0, 254.0]


def test_measure_audio_refuses_a_file_it_cannot_read(tools, tmp_path):
    with pytest.raises(ValueError, match="cannot read"):
        tools.measure_audio(str(tmp_path / "nothing.wav"))


def test_measure_audio_refuses_more_than_two_channels(tools, tmp_path):
    path = tmp_path / "three.wav"
    soundfile.write(str(path), np.zeros((100, 3)), 8000)
    with pytest.raises(ValueError, match="has 3 channels"):
        tools.measure_audio(str(path))


def test_measure_audio_refuses_a_file_too_long(tools, tmp_path,
                                               monkeypatch):
    path = tmp_path / "long.wav"
    soundfile.write(str(path), np.zeros(16000), 8000)
    monkeypatch.setattr(tools_module, "MAX_SECONDS", 1.0)
    with pytest.raises(ValueError, match="lasts 2 s"):
        tools.measure_audio(str(path))


# --- What the mutation audit asked --------------------------------------
#
# The first audit of this module left 292 of 1,365 mutants alive: no test
# rendered at a rate other than the default, compared a render with the
# routine it calls, read a file's name, or stood exactly on a limit. These
# do, and the measurements' edges are checked where they lie.

def _as_written(sound):
    """What a tool writes of `sound`: levelled, a row a channel."""
    return np.atleast_2d(level(sound))


def _same(found, expected, rate):
    sound, read_rate = _read(found)
    assert read_rate == rate == found["sample_rate"]
    np.testing.assert_allclose(sound, _as_written(expected), atol=2 ** -14)


def _modulated(depth=0.5, modulation=10.0, carrier=200.0, seconds=2.0,
               rate=44100):
    return music.amplitude_modulation(
        carrier_freq=carrier, modulation_freq=modulation,
        modulation_depth=depth, duration=seconds, sample_rate=rate)


@pytest.mark.parametrize("depth", [0.2, 0.5, 0.8])
def test_a_modulation_s_depth_is_the_one_its_percentiles_give(depth):
    """The loudness runs from 1 - depth to 1 as a cosine, and the measure
    is its 5th percentile below its 95th, over the 95th."""
    c = np.cos(0.05 * np.pi)
    expected = round(depth * c / (1 - depth / 2 * (1 - c)), 3)
    (channel,) = measure(_modulated(depth), 44100)["channels"]
    assert channel["loudness_depth"] == expected


def test_a_carrier_high_up_is_measured_as_one_low_down():
    low = measure(_modulated(carrier=200), 44100)["channels"][0]
    high = measure(_modulated(carrier=16000), 44100)["channels"][0]
    assert high["loudness_moves_hz"] == low["loudness_moves_hz"] == 10.0
    assert high["loudness_depth"] == low["loudness_depth"]


def test_beats_with_a_tone_at_a_third_of_the_rate_are_measured_whole():
    """The analytic signal doubles every bin between 0 Hz and the Nyquist
    frequency alike, so beats whose lower tone is 16 kHz at 48 kHz, the
    bin a third of the way, fall as far as the same beats at 2 kHz."""
    def beats(carrier):
        sound = music.monaural_beats(carrier, 10, duration=1,
                                     sample_rate=48000)
        found = measure(sound, 48000)["channels"][0]
        return found["loudness_moves_hz"], found["loudness_depth"]

    assert beats(16005) == beats(2005) == (10.0, 0.921)


@pytest.mark.parametrize("modulation, seconds", [
    (0.5, 4.0),    # the lowest rate named: half a hertz
    (1.0, 4.0),
    (2.0, 1.0),    # the lowest rate named in a second: two cycles
    (1.5, 2.0),    # between whole hertz, named to a thousandth
    (200.0, 1.0),  # the highest rate named
])
def test_movement_is_named_from_its_lowest_rate_to_200_hz(modulation,
                                                          seconds):
    found = measure(_modulated(modulation=modulation, carrier=2000,
                               seconds=seconds), 44100)
    assert found["channels"][0]["loudness_moves_hz"] == modulation


def test_movement_faster_than_200_hz_is_not_named_at_its_rate():
    found = measure(_modulated(modulation=201, carrier=2000, seconds=1),
                    44100)
    moves = found["channels"][0]["loudness_moves_hz"]
    assert moves is None or moves <= 200


@pytest.mark.parametrize("depth, moves", [(0.08, None), (0.12, 10.0)])
def test_movement_under_a_twentieth_of_the_loudness_is_not_named(depth,
                                                                  moves):
    """A depth m moves the loudness by m / 2 around 1 - m / 2: below a
    twentieth of it for 0.08, above for 0.12."""
    found = measure(_modulated(depth), 44100)
    assert found["channels"][0]["loudness_moves_hz"] == moves


def test_an_offset_is_not_the_strongest_frequency():
    t = np.arange(44100) / 44100
    found = measure(0.6 + 0.3 * np.sin(2 * np.pi * 440 * t), 44100)
    assert found["channels"][0]["strongest_hz"] == 440.0


@pytest.mark.parametrize("depth", [0.0, 0.5])
def test_an_offset_does_not_move_the_loudness(depth):
    """An offset is not heard, so a 100 Hz tone, steady or modulated,
    measures as it does without one; with the offset left in, the
    steady tone was named as moving at 100 Hz and falling by a third."""
    tone = 0.5 * _modulated(depth, carrier=100, seconds=1)
    alone = measure(tone, 44100)["channels"][0]
    offset = measure(0.1 + tone, 44100)["channels"][0]
    assert offset == alone
    assert alone["loudness_moves_hz"] == (10.0 if depth else None)


def test_a_quiet_tone_is_placed_as_a_loud_one_to_a_thousandth():
    t = np.arange(44100) / 44100
    tone = np.sin(2 * np.pi * 440.37 * t)
    loud = measure(tone, 44100)["channels"][0]["strongest_hz"]
    quiet = measure(1e-5 * tone, 44100)["channels"][0]["strongest_hz"]
    assert quiet == loud == round(loud, 3)
    assert loud == pytest.approx(440.37, abs=0.02)


def test_a_peak_in_the_first_bin_is_named_at_it():
    t = np.arange(8000) / 8000
    found = measure(np.sin(2 * np.pi * 1.3 * t), 8000)
    assert found["channels"][0]["strongest_hz"] == 1.0


def test_a_peak_in_the_second_bin_is_placed_between_bins():
    t = np.arange(8000) / 8000
    found = measure(np.sin(2 * np.pi * 2.3 * t), 8000)
    assert found["channels"][0]["strongest_hz"] == pytest.approx(2.3,
                                                                 abs=0.05)


def test_movement_seen_for_less_than_two_cycles_is_not_named_at_its_rate():
    found = measure(_modulated(modulation=1, carrier=2000, seconds=1), 44100)
    moves = found["channels"][0]["loudness_moves_hz"]
    assert moves is None or moves >= 2


def test_a_peak_next_to_the_last_bin_is_placed_between_bins():
    t = np.arange(8000) / 8000
    found = measure(np.sin(2 * np.pi * 3998.6 * t), 8000)
    assert found["channels"][0]["strongest_hz"] == pytest.approx(3998.6,
                                                                 abs=0.05)


def test_levels_are_named_to_a_hundredth_of_a_decibel():
    found = measure(np.full(1000, 0.5), 1000)
    assert found["peak_dbfs"] == found["rms_dbfs"] == -6.02


def test_a_length_is_named_to_a_microsecond():
    found = measure(music.bandlimited_note(440, number_of_samples=44101),
                    44100)
    assert found["seconds"] == 1.000023


def _description(tmp_path, seconds=1.0, rate=44100):
    pytest.importorskip("rdflib")
    from music.stimulation.sstim import to_sstim_graph

    path = tmp_path / f"beat-{seconds}-{rate}.ttl"
    to_sstim_graph(music.binaural_beats, carrier_freq=200, beat_freq=10,
                   duration=seconds, sample_rate=rate).serialize(str(path))
    return str(path)


def _sung(monkeypatch, samples=4410):
    from music.singing import psola

    monkeypatch.setattr(psola, "missing_requirements", lambda effect: [])
    monkeypatch.setattr(music, "sing", lambda **score: np.sin(
        np.arange(samples) * 2 * np.pi * 440 / 44100) * (
            1 + len(score["text"]) / 10))


@pytest.mark.parametrize("kind", ["notes", "noise", "stimulus", "session",
                                  "sstim", "sing", "sonify"])
def test_each_tool_names_its_file_for_its_kind_and_its_request(
        tools, tmp_path, monkeypatch, kind):
    _sung(monkeypatch)
    one, other = {
        "notes": lambda: (tools.render_notes([{"freq": 440, "duration": 1}]),
                          tools.render_notes([{"freq": 441, "duration": 1}])),
        "noise": lambda: (tools.render_noise(seed=1, duration=0.5),
                          tools.render_noise(seed=2, duration=0.5)),
        "stimulus": lambda: (
            tools.render_stimulus("binaural_beats", 1),
            tools.render_stimulus("binaural_beats", 1, {"beat_freq": 4})),
        "session": lambda: (
            tools.render_session([{"technique": "binaural_beats",
                                   "duration": 1}]),
            tools.render_session([{"technique": "monaural_beats",
                                   "duration": 1}])),
        "sstim": lambda: (tools.render_sstim(_description(tmp_path, 1.0)),
                          tools.render_sstim(_description(tmp_path, 2.0))),
        "sing": lambda: (tools.sing("la", [0], [1]),
                         tools.sing("la la", [0, 2], [1, 1])),
        "sonify": lambda: (tools.sonify([1, 2, 3]), tools.sonify([3, 2, 1])),
    }[kind]()
    names = [Path(found["file"]).name for found in (one, other)]
    assert all(re.fullmatch(rf"{kind}-[0-9a-f]{{12}}\.wav", name)
               for name in names)
    assert names[0] != names[1]
    assert sorted(path.name for path in tools.out.iterdir()
                  if path.suffix == ".wav") == sorted(names)


def test_the_folder_is_made_however_deep_it_lies(tmp_path):
    deep = Tools(tmp_path / "a" / "b" / "c")
    found = deep.render_noise(duration=0.5)
    assert Path(found["file"]).parent == (tmp_path / "a" / "b" / "c")


def test_a_note_is_the_band_limited_note_under_its_envelope(tools):
    found = tools.render_notes([{"freq": 330, "duration": 0.5}],
                               waveform="square", sample_rate=48000)
    _same(found, music.adsr(
        sonic_vector=music.bandlimited_note(330, 0.5, waveform="square",
                                            sample_rate=48000),
        attack_ms=20, decay_ms=0, sustain_level=0, release_ms=50,
        sample_rate=48000), 48000)


def test_a_note_with_a_vibrato_is_the_package_s_under_its_envelope(tools):
    found = tools.render_notes(
        [{"freq": 330, "duration": 0.5, "vibrato_freq": 5,
          "vibrato_semitones": 1}], waveform="sawtooth", sample_rate=48000)
    _same(found, music.adsr(
        sonic_vector=music.note_with_vibrato(
            330, 0.5, vibrato_freq=5, max_pitch_dev=1, sample_rate=48000,
            waveform_table=music.waveform_table("sawtooth")),
        attack_ms=20, decay_ms=0, sustain_level=0, release_ms=50,
        sample_rate=48000), 48000)


def test_a_vibrato_depth_without_a_rate_is_a_fixed_pitch(tools):
    found = tools.render_notes([{"freq": 330, "duration": 0.5,
                                 "vibrato_semitones": 1}])
    _same(found, music.adsr(
        sonic_vector=music.bandlimited_note(330, 0.5),
        attack_ms=20, decay_ms=0, sustain_level=0, release_ms=50), 44100)


def test_noise_is_the_package_s_noise_under_its_envelope(tools):
    found = tools.render_noise("pink", duration=1, seed=3,
                               sample_rate=48000)
    _same(found, music.adsr(
        sonic_vector=music.noise("pink", duration=1, seed=3,
                                 sample_rate=48000),
        attack_ms=20, decay_ms=0, sustain_level=0, release_ms=20,
        sample_rate=48000), 48000)


def test_noise_lasts_two_seconds_unless_asked_otherwise(tools):
    assert tools.render_noise(seed=1)["seconds"] == 2.0


def test_a_stimulus_is_the_package_s_at_the_rate_asked(tools):
    found = tools.render_stimulus(
        "binaural_beats", 1.5, {"carrier_freq": 300, "beat_freq": 6},
        sample_rate=48000)
    _same(found, music.binaural_beats(300, 6, duration=1.5,
                                      sample_rate=48000), 48000)


def test_a_stimulus_s_description_renders_the_file_s_samples(tools):
    pytest.importorskip("rdflib")
    from music.stimulation.sstim import render_sstim

    found = tools.render_stimulus(
        "isochronic_tones", 1.5, {"carrier_freq": 300, "pulse_rate": 6},
        sample_rate=48000, describe=True)
    again = render_sstim(Path(found["sstim"]).read_text())
    _same(found, again, 48000)
    np.testing.assert_array_equal(again, music.isochronic_tones(
        300, 6, duration=1.5, sample_rate=48000))


def test_a_session_is_the_package_s_session(tools):
    found = tools.render_session(
        [{"technique": "binaural_beats", "duration": 1,
          "parameters": {"beat_freq": 4}},
         {"technique": "isochronic_tones", "duration": 1, "ramp": 0.5,
          "gain": 0.5}],
        end_ramp=0.25, ramp_shape="linear", sample_rate=48000)
    session = music.StimulationSession(sample_rate=48000, end_ramp=0.25,
                                       ramp_shape="linear")
    session.add(music.binaural_beats, duration=1, beat_freq=4)
    session.add(music.isochronic_tones, duration=1, ramp=0.5, gain=0.5)
    _same(found, session.render(), 48000)


def test_a_session_takes_the_package_s_defaults_and_no_description(tools):
    found = tools.render_session(
        [{"technique": "binaural_beats", "duration": 1},
         {"technique": "monaural_beats", "duration": 1}])
    session = music.StimulationSession()
    session.add(music.binaural_beats, duration=1)
    session.add(music.monaural_beats, duration=1)
    _same(found, session.render(), 44100)
    assert "sstim" not in found


def test_a_session_s_description_keeps_its_labels_under_its_base(tools):
    rdflib = pytest.importorskip("rdflib")
    from music.stimulation.sstim import from_sstim_graph

    found = tools.render_session(
        [{"technique": "binaural_beats", "duration": 1, "label": "warm-up"},
         {"technique": "isochronic_tones", "duration": 1, "ramp": 0.2}],
        describe=True, base="https://example.org/lab/")
    turtle = Path(found["sstim"]).read_text()
    assert "https://example.org/lab/" in turtle
    session = from_sstim_graph(rdflib.Graph().parse(data=turtle))
    assert [phase.label for phase in session.phases] == ["warm-up", ""]


def test_a_melody_is_band_limited_triangles_under_their_envelopes(tools):
    found = tools.sonify([0, 1, 2], seconds_per_value=0.2,
                         reference_value=0, semitones_per_unit=2,
                         sample_rate=48000)
    _same(found, music.horizontal_stack(*[music.adsr(
        sonic_vector=music.bandlimited_note(
            440 * 2 ** (2 * value / 12), duration=0.2, waveform="triangle",
            sample_rate=48000),
        attack_ms=10, decay_ms=0, sustain_level=0, release_ms=20,
        sample_rate=48000) for value in (0, 1, 2)]), 48000)


def test_without_a_mapping_the_furthest_value_lies_an_octave_away(tools):
    found = tools.sonify([0, 4])
    assert found["mapping"]["semitones_per_unit"] == 6.0


def test_a_scale_moves_notes_across_octaves_to_their_nearest_degree(tools):
    found = tools.sonify([11.8, 25.2, 3.1234], reference_value=0,
                         reference_hz=300, semitones_per_unit=1,
                         scale="major")
    heard = [found["mapping"]["lowest_hz"], found["mapping"]["highest_hz"]]
    assert heard == [round(300 * 2 ** (4 / 12), 3),
                     round(300 * 2 ** (26 / 12), 3)] == [377.976, 1346.954]
    assert found["largest_move_semitones"] == round(4 - 3.1234, 3) == 0.877
    unmoved = tools.sonify([12, 26, 4], reference_value=0,
                           reference_hz=300, semitones_per_unit=1)
    assert _read(found)[0].tolist() == _read(unmoved)[0].tolist()


@pytest.mark.parametrize("hz", [20, 3000])
def test_notes_from_20_hz_to_below_the_nyquist_frequency_are_kept(tools,
                                                                  hz):
    found = tools.sonify([1, 2], reference_hz=hz, semitones_per_unit=0,
                         sample_rate=8000)
    assert found["mapping"]["lowest_hz"] == found["mapping"]["highest_hz"] \
        == hz


@pytest.mark.parametrize("values, hz", [([0, 1], 19.0), ([0, 1], 4000.0)])
def test_a_note_out_of_hearing_is_refused_on_its_own(tools, values, hz):
    with pytest.raises(ValueError, match="keep them from 20 Hz to below "
                                         "4000 Hz"):
        tools.sonify(values, reference_hz=hz, semitones_per_unit=0,
                     sample_rate=8000)


def test_many_short_values_make_a_melody_as_long_as_they_add_to(tools):
    found = tools.sonify(list(range(100)), seconds_per_value=0.1)
    assert found["seconds"] == 10.0


def test_exactly_the_limits_are_accepted(tools, tmp_path, monkeypatch):
    monkeypatch.setattr(tools_module, "MAX_SECONDS", 1.0)
    monkeypatch.setattr(tools_module, "MAX_EVENTS", 2)
    _sung(monkeypatch, samples=44100)
    lasting = [
        tools.render_notes([{"freq": 440, "duration": 0.5},
                            {"freq": 550, "duration": 0.5}]),
        tools.render_noise(duration=1),
        tools.render_stimulus("binaural_beats", 1),
        tools.render_session([{"technique": "binaural_beats",
                               "duration": 1}]),
        tools.sonify([1, 2], seconds_per_value=0.5),
        tools.sing("la", [0], [1]),
    ]
    assert [found["seconds"] for found in lasting] == [1.0] * len(lasting)
    measured = tools.measure_audio(lasting[1]["file"])
    assert measured["seconds"] == 1.0


def test_a_description_of_more_samples_than_sstim_s_default_renders(tools,
                                                                    tmp_path):
    """SSTIM's renderer stops at five million samples unless told
    otherwise; a tool renders up to its own limit."""
    found = tools.render_sstim(_description(tmp_path, 120.0))
    assert found["seconds"] == 120.0


@pytest.mark.parametrize("call, refusal", [
    (lambda t: t.render_notes([{"freq": 440, "duration": 2}]), "duration"),
    (lambda t: t.render_session([{"technique": "binaural_beats",
                                  "duration": 2}]), "duration"),
    (lambda t: t.sonify([1], seconds_per_value=2), "seconds_per_value"),
])
def test_a_length_too_long_on_its_own_is_refused_by_its_name(
        tools, monkeypatch, call, refusal):
    """Before anything is rendered, and by the name the agent gave it."""
    monkeypatch.setattr(tools_module, "MAX_SECONDS", 1.0)
    with pytest.raises(ValueError, match=f"^{refusal} must be at most 1.0"):
        call(tools)


@pytest.mark.parametrize("call, refusal", [
    (lambda t: t.render_noise(duration=0), "duration must be more than 0"),
    (lambda t: t.render_noise(duration=601), "duration must be at most"),
    (lambda t: t.render_noise(colour=[1]), "colour must be a number"),
    (lambda t: t.render_noise(sample_rate=4000),
     "sample_rate must be at least 8000"),
    (lambda t: t.render_stimulus("binaural_beats", 0),
     "duration must be more than 0"),
    (lambda t: t.render_stimulus("binaural_beats", "1"),
     "duration must be a number"),
    (lambda t: t.render_stimulus("binaural_beats", 601),
     "duration must be at most"),
    (lambda t: t.sonify([1, 2], reference_value="a"),
     "reference_value must be a number"),
    (lambda t: t.sonify([1, 2], semitones_per_unit="a"),
     "semitones_per_unit must be a number"),
    (lambda t: t.music_theory("chord", "major", tonic_hz=0),
     "tonic_hz must be more than 0"),
    (lambda t: t.music_theory("chord", "major", tonic_hz="a"),
     "tonic_hz must be a number"),
    (lambda t: t.render_notes([{"freq": 440, "duration": 1,
                                "vibrato_semitones": -1}]),
     "vibrato_semitones must be at least 0"),
    (lambda t: t.render_notes([{"freq": 440, "duration": 1,
                                "gain_db": 0.5}]),
     "gain_db must be at most 0"),
    (lambda t: t.render_notes([{"freq": 440, "duration": 1, "pan": 0}]),
     "a note has duration, freq, gain_db, start, vibrato_freq, "
     "vibrato_semitones$"),
    (lambda t: t.render_session([]), "^a session needs at least one phase$"),
    (lambda t: t.render_session([{"technique": "binaural_beats",
                                  "duration": 1, "pan": 0}]),
     "a phase has duration, gain, label, parameters, ramp, technique$"),
    (lambda t: t.music_theory("scale", "blues"),
     "^no scale named 'blues'; there are " + ", ".join(
         sorted(music.SCALES)) + "$"),
    # A client's SDK checks these types; a program calling the methods
    # is told what each is instead of seeing a string's letters as keys.
    (lambda t: t.render_notes([440]),
     "^note 0 is 440; a note is an object with a freq and a duration$"),
    (lambda t: t.render_session(["binaural_beats"]),
     "^phase 0 is 'binaural_beats'; a phase is an object with a technique "
     "and a duration$"),
    (lambda t: t.render_stimulus("binaural_beats", 1, [200, 10]),
     r"^the parameters of binaural_beats are an object of names and "
     r"values, not \[200, 10\]$"),
])
def test_a_refusal_names_what_it_refuses(tools, call, refusal):
    with pytest.raises(ValueError, match=refusal):
        call(tools)


def test_render_sstim_refuses_a_duration_of_nothing(tools, tmp_path):
    with pytest.raises(ValueError, match="duration must be more than 0"):
        tools.render_sstim(_description(tmp_path), duration=0)


@pytest.mark.parametrize("rate", [8000, 384000])
def test_the_rates_at_either_end_are_accepted(tools, rate):
    found = tools.render_noise(duration=0.05, sample_rate=rate)
    assert (found["sample_rate"], found["seconds"]) == (rate, 0.05)


def test_a_complete_description_that_cannot_render_needs_nothing_more(
        tools, tmp_path):
    with pytest.raises(ValueError, match=r"rendered as binaural_beats; it "
                                         r"needs nothing more\)$"):
        tools.render_sstim(_description(tmp_path, 1.0), duration=2.0)


def test_a_graph_naming_no_stimulus_renders_as_nothing_known(tools):
    pytest.importorskip("rdflib")
    with pytest.raises(ValueError, match="rendered as nothing known; it "
                                         "needs"):
        tools.render_sstim("@prefix ex: <https://example.org/> .\n"
                           "ex:a ex:b ex:c .\n")


def test_the_extras_messages_name_sstim_as_it_is_written(tools, monkeypatch):
    monkeypatch.setitem(sys.modules, "music.stimulation.sstim", None)
    with pytest.raises(ValueError, match=r"^rendering SSTIM needs pip "
                                         r"install 'music\[sstim\]'$"):
        tools.render_sstim("x")
    with pytest.raises(ValueError, match=r"^describing a stimulus in SSTIM "
                                         r"needs pip install "
                                         r"'music\[sstim\]'$"):
        tools.render_stimulus("binaural_beats", 1, describe=True)


def test_a_scale_or_chord_is_answered_whole(tools):
    assert tools.music_theory("chord", "major") == {
        "kind": "chord", "name": "major", "semitones": [0, 4, 7],
        "frequencies": [440.0, 554.3653, 659.2551]}
    assert tools.music_theory("scale") == {
        "kind": "scale", "names": sorted(music.SCALES)}


def test_sing_takes_four_four_in_quarters_at_120_in_english(tools,
                                                            monkeypatch):
    from music.singing import psola

    asked, sung = [], []
    monkeypatch.setattr(psola, "missing_requirements",
                        lambda effect: asked.append(effect) or [])
    monkeypatch.setattr(music, "sing", lambda **score: sung.append(score)
                        or music.bandlimited_note(440, 0.5))
    tools.sing("la", [0], [1])
    tools.sing("la", [0], [1], effect="flite")
    assert asked == [None, "flite"]
    assert {key: sung[0][key] for key in ("M", "L", "Q", "lang")} == {
        "M": "4/4", "L": "1/4", "Q": 120.0, "lang": "en"}


# --- The server ---------------------------------------------------------

def _server(tmp_path):
    pytest.importorskip("mcp.server.mcpserver")
    return tools_module.server(tmp_path / "renders")


def test_the_server_offers_every_tool_with_its_docstring(tmp_path):
    app = _server(tmp_path)
    listed = asyncio.run(app.list_tools())
    assert [tool.name for tool in listed] == list(Tools.OFFERED)
    for tool in listed:
        assert tool.description == inspect.getdoc(getattr(Tools, tool.name))
        assert tool.annotations.read_only_hint is Tools.OFFERED[tool.name]
        assert tool.annotations.destructive_hint is False
        assert tool.annotations.idempotent_hint is True
        assert tool.annotations.open_world_hint is False
        assert "self" not in tool.input_schema["properties"]
    sing, = (tool for tool in listed if tool.name == "sing")
    # ABC writes whole semitones, so an agent is asked for them.
    assert sing.input_schema["properties"]["notes"]["items"] == {
        "type": "integer"}


def test_the_server_names_itself_its_version_and_its_page(tmp_path):
    app = _server(tmp_path)
    assert (app.name, app.title, app.version, app.website_url) == (
        "music", "music: sound synthesis", music.__version__,
        "https://ttm.github.io/music/agents.html")
    assert app.instructions == tools_module.INSTRUCTIONS


def test_a_tool_called_through_the_server_writes_into_its_folder(tmp_path):
    app = _server(tmp_path)
    result = asyncio.run(app.call_tool("render_stimulus", {
        "technique": "binaural_beats", "duration": 1,
        "parameters": {"beat_freq": 4}}))
    assert not result.is_error
    found = result.structured_content
    assert found["file"].startswith(str((tmp_path / "renders").resolve()))
    assert [c["strongest_hz"] for c in found["channels"]] == [198.0, 202.0]


def test_a_refusal_reaches_the_agent_with_its_reason(tmp_path):
    app = _server(tmp_path)         # which skips without the extra
    from mcp.server.mcpserver.exceptions import (ToolError,
                                                 UnexpectedToolError)

    with pytest.raises(ToolError, match="no stimulus named 'binaural'") \
            as raised:
        asyncio.run(app.call_tool("render_stimulus", {
            "technique": "binaural", "duration": 1}))
    assert not isinstance(raised.value, UnexpectedToolError)


def test_the_server_says_what_to_install_without_the_extra(tmp_path,
                                                           monkeypatch):
    monkeypatch.setitem(sys.modules, "mcp.server.mcpserver", None)
    with pytest.raises(ImportError, match=r"^the MCP server needs pip "
                                          r"install 'music\[mcp\]'$"):
        tools_module.server(tmp_path)


def test_the_instructions_say_a_stimulus_is_not_a_prescription():
    assert "described, not prescribed" in tools_module.INSTRUCTIONS
    assert "no claim about what any" in " ".join(
        tools_module.INSTRUCTIONS.split())


def test_main_runs_the_server_on_the_folder_given(tmp_path, monkeypatch):
    ran = []

    class Fake:
        def __init__(self, out):
            self.out = out

        def run(self):
            ran.append(self.out)

    monkeypatch.setattr(tools_module, "server", Fake)
    tools_module.main(["--out", str(tmp_path)])
    monkeypatch.setattr(sys, "argv", ["music-mcp"])
    tools_module.main()
    assert ran == [str(tmp_path), None]


@pytest.mark.parametrize("argv", [["--version"], None])
def test_main_answers_its_version(monkeypatch, capsys, argv):
    monkeypatch.setattr(sys, "argv", ["music-mcp", "--version"])
    with pytest.raises(SystemExit) as raised:
        tools_module.main(argv)
    assert raised.value.code == 0
    assert capsys.readouterr().out == f"music-mcp {music.__version__}\n"


def test_main_says_what_it_is_and_where_it_writes(capsys):
    with pytest.raises(SystemExit):
        tools_module.main(["--help"])
    out = capsys.readouterr().out
    assert out.split("\n\n")[1] == tools_module.__doc__.split("\n")[0]
    shown = " ".join(out.split())
    assert shown.startswith("usage: music-mcp [-h] [--out OUT] [--version] ")
    assert ("--out OUT the folder renders are written to (default: "
            "$MUSIC_MCP_OUT, or ./music-renders)") in shown


def test_run_as_a_module_it_answers_its_version(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["music-mcp", "--version"])
    with pytest.raises(SystemExit) as raised:
        runpy.run_path(tools_module.__file__, run_name="__main__")
    assert raised.value.code == 0
    assert capsys.readouterr().out.strip() == \
        f"music-mcp {music.__version__}"


# --- The documentation ------------------------------------------------------

def _shown(language):
    return [textwrap.dedent(match.group(1)) for match in re.finditer(
        rf"^\.\. code-block:: {language}\n\n((?:(?:   [^\n]*)?\n)+)",
        AGENTS.read_text(), re.M)]


def test_the_agents_page_lists_every_tool_in_order():
    listed = re.findall(r"^   \* - ``(\w+)``", AGENTS.read_text(), re.M)
    assert listed == list(Tools.OFFERED)


def test_the_agents_page_configurations_start_the_same_server():
    """Each client's configuration parses, and each runs the command the
    package installs, from the extra that installs it."""
    configurations = [json.loads(block) for block in _shown("json")]
    found = [block["mcpServers"]["music"] for block in configurations
             if "mcpServers" in block]
    found += [block["servers"]["music"] for block in configurations
              if "servers" in block]
    tomllib = pytest.importorskip("tomllib")    # Python 3.11 on
    (codex,) = [tomllib.loads(block) for block in _shown("toml")]
    found.append(codex["mcp_servers"]["music"])
    assert len(found) == 3
    for server in found:
        assert server["command"] == "uvx"
        assert server["args"][:3] == ["--from", "music[mcp]", "music-mcp"]
    console = "\n".join(_shown("console"))
    assert "uvx --from 'music[mcp]' music-mcp" in console


def test_the_agents_page_shows_an_answer_the_server_gives(tools):
    """The example answer is the binaural beat the page says it is."""
    (shown,) = [block for block in map(json.loads, _shown("json"))
                if "channels" in block]
    found = tools.render_stimulus("binaural_beats", 10, {
        "carrier_freq": 200, "beat_freq": 10})
    assert Path(shown["file"]).name == Path(found["file"]).name
    del shown["file"], found["file"]
    assert shown == found
