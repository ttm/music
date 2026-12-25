"""A session written in parts is the session in one piece.

An hour of stereo is 2.5 GB, and a session took several times its size to
write, so it is rendered and written a part at a time. A part that began a
stimulus again, or a phase one sample off, would click at every seam, and
the seams fall every 24 seconds, where no short test would hear them. So
here the parts are made small and cut where no cycle ends, and what comes
out is compared with the whole, sample by sample and bit by bit: not close
to it, the same.
"""

import inspect
import tracemalloc
from functools import partial

import numpy as np
import pytest
import soundfile as sf

import music
from music.core import io
from music.core.filters.localization import _heard
from music.stimulation.stimuli import _RUNS, _run_of
from music.utils import _integrate_phase, _phase_of

_RANDOM = np.random.default_rng(20261224)
TABLE, SECOND = _RANDOM.uniform(-1, 1, 1000), _RANDOM.uniform(-1, 1, 777)
SOUND = _RANDOM.uniform(-1, 1, 40000)

#: Every stimulus, with rates that share no cycle with each other, with a
#: sample rate or with a part, and tables in which a phase one entry out
#: shows.
KINDS = [
    (music.binaural_beats, dict(carrier_freq=211.7, beat_freq=7.3,
                                waveform_table=TABLE)),
    (music.monaural_beats, dict(carrier_freq=311.3, beat_freq=9.1,
                                waveform_table=TABLE)),
    (music.isochronic_tones, dict(carrier_freq=331.7, pulse_rate=9.3,
                                  duty_cycle=0.3, ramp_duration=0.004,
                                  waveform_table=TABLE)),
    (music.isochronic_tones, dict(carrier_freq=331.7, pulse_rate=9.3)),
    (music.amplitude_modulation, dict(
        carrier_freq=97.3, modulation_freq=3.7, modulation_depth=0.6,
        waveform_table=TABLE, modulation_waveform_table=SECOND)),
    (music.amplitude_modulation, dict(carrier_freq=97.3, modulation_freq=0)),
    (music.frequency_modulation, dict(
        carrier_freq=97.3, modulation_freq=3.7, frequency_deviation=150,
        waveform_table=TABLE, modulation_waveform_table=SECOND)),
    (music.frequency_modulation, dict(carrier_freq=97.3, modulation_freq=0)),
    (music.modulated_noise, dict(modulation_freq=2.3, modulation_depth=0.4,
                                 modulation_waveform_table=SECOND, seed=5)),
    (music.modulated_noise, dict(modulation_freq=0, seed=6)),
    (music.spatial_motion, dict(carrier_freq=97.3, motion_rate=0.77,
                                theta1=33, theta2=170, dist=1.3, zeta=0.25,
                                air_temp=3, waveform_table=TABLE)),
    (music.spatial_motion, dict(sonic_vector=SOUND, motion_rate=0.9)),
]
NAMES = [f"{kind.__name__}-{index}" for index, (kind, _) in enumerate(KINDS)]


def one_piece(session):
    """What `session` documents, from each stimulus rendered whole.

    A phase begins half a ramp before the end of the one before it, and
    each is multiplied by its gain and by the curves of its two ramps. An
    array keeps its own length. Every ramp here fits its phases.
    """
    rate, phases = session.sample_rate, session.phases
    ramps = [round(phase.ramp * rate) for phase in phases]
    ramps.append(round(session.end_ramp * rate))
    placed, boundary, elapsed = [], 0, 0.0
    for index, phase in enumerate(phases):
        rise, fall = ramps[index], ramps[index + 1]
        early = rise // 2 if index else 0
        late = fall - fall // 2 if index < len(phases) - 1 else 0
        if callable(phase.stimulus):
            before, elapsed = round(elapsed * rate), elapsed + phase.duration
            length = early + round(elapsed * rate) - before + late
            sound = phase.stimulus(number_of_samples=length,
                                   sample_rate=rate, **phase.parameters)
        else:
            sound = np.asarray(phase.stimulus, dtype=float)
            length = sound.shape[-1]
        curve = np.ones(length)
        into, out = np.arange(rise) / rise, 1 - np.arange(fall) / fall
        if session.ramp_shape == "equal_power":
            into, out = np.sin(np.pi / 2 * into), np.sin(np.pi / 2 * out)
        curve[:rise] = into
        curve[length - fall:] = out
        placed.append((boundary - early, sound * phase.gain * curve))
        boundary += length - early - late
    channels = max(np.ndim(sound) for _, sound in placed)
    mix = np.zeros((channels, boundary))
    for start, sound in placed:
        mix[:, start:start + sound.shape[-1]] += sound
    return mix if channels == 2 else mix[0]


def cos_buffer(number_of_samples, sample_rate, buffer=np.zeros(9000)):
    """A stimulus from elsewhere, which returns the array it returned."""
    buffer[:number_of_samples] = np.cos(
        np.arange(number_of_samples) * number_of_samples / sample_rate)
    return buffer[:number_of_samples]


def every_kind(sample_rate=8000, shape="equal_power", stereo=True):
    """A session of every kind of stimulus a session takes, in order."""
    session = music.StimulationSession(
        sample_rate=sample_rate, end_ramp=0.0701, ramp_shape=shape)
    for index, (kind, parameters) in enumerate(KINDS):
        parameters = dict(parameters)
        if "sonic_vector" in parameters:
            # It brings a length of its own, whatever a session asks for.
            continue
        if kind is music.modulated_noise:
            parameters["max_freq"] = 3000
        if stereo or kind not in (music.binaural_beats,
                                  music.spatial_motion):
            session.add(kind, duration=0.5003, ramp=0.0917,
                        gain=0.5 + index / 20, **parameters)
    session.add(cos_buffer, duration=0.31, ramp=0.05)
    session.add(cos_buffer, duration=0.27, ramp=0.05)
    session.add((SOUND[:5001] * 1000).astype(np.int16), ramp=0.1, gain=1e-3)
    if stereo:
        session.add(np.vstack((SOUND[:3001], SOUND[3001:6002])), ramp=0.05)
    return session


# --------------------------------------------------------------------------
# a stimulus, a run of samples at a time
# --------------------------------------------------------------------------

@pytest.mark.parametrize("rate", [44100, 48000, 8000])
@pytest.mark.parametrize("kind, parameters", KINDS, ids=NAMES)
def test_a_stimulus_in_parts_is_the_stimulus_whole(kind, parameters, rate):
    """Cut at odd places, a sample long and longer than the blocks a phase
    is folded in, then asked again from the start and out of order."""
    parameters = dict(parameters)
    if kind is music.modulated_noise:
        parameters["max_freq"] = 3000
    count = len(SOUND)
    whole = kind(number_of_samples=count, sample_rate=rate, **parameters)
    run = _run_of(kind, parameters, count, rate)
    assert (run.length, run.channels) == (count, whole.ndim)
    cuts = [0, 1, 2, 37, 5002, 16383, 16384, 16385, 21001, 39999, count]
    for _ in range(2):
        parts = [run.between(*ends) for ends in zip(cuts, cuts[1:])]
        np.testing.assert_array_equal(np.concatenate(parts, axis=-1), whole)
    for start, stop in ((33333, 33334), (17, 20000), (36000, count)):
        np.testing.assert_array_equal(run.between(start, stop),
                                      whole[..., start:stop])


def test_every_stimulus_of_the_package_is_rendered_in_parts():
    """One added and left out of the table would be held whole, and
    nothing would say so."""
    from music.stimulation import stimuli
    assert {name for name in stimuli.__all__} == {
        kind.__name__ for kind, _, _ in _RUNS} == {
        kind.__name__ for kind, _ in KINDS}


def test_a_stimulus_given_its_every_parameter_is_rendered_in_parts_too():
    """Held whole, it would sound the same and take all of the memory."""
    for kind, _, defaults in _RUNS:
        every = {name: value for name, value in defaults.items()
                 if name not in ("number_of_samples", "sample_rate")}
        assert _run_of(kind, every, 100, 8000).length == 100
        assert _run_of(kind, {**every, "volume": 1}, 100, 8000) is None


def test_a_phase_is_accumulated_over_the_same_blocks_in_parts():
    """An accumulated phase is rounded where it is folded, so one folded at
    the parts' own edges would drift from the whole."""
    shifts = _RANDOM.uniform(0, 40, 1000)
    whole = _integrate_phase(shifts, 97, block=64)
    np.testing.assert_allclose(
        np.exp(2j * np.pi * whole / 97),
        np.exp(2j * np.pi * np.cumsum(shifts) / 97), atol=1e-9)
    # Asked first in the middle, as when a run is rendered on its own.
    middle = _phase_of(lambda start, stop: shifts[start:stop], 97, block=64)
    np.testing.assert_array_equal(middle(300, 1000), whole[300:])
    phase = _phase_of(lambda start, stop: shifts[start:stop], 97, block=64)
    for cuts in ([0, 63, 64, 65, 300, 1000], [0, 1, 128, 999, 1000]):
        parts = [phase(*ends) for ends in zip(cuts, cuts[1:])]
        np.testing.assert_array_equal(np.concatenate(parts), whole)


def test_a_moving_sound_is_read_as_far_back_as_the_far_ear_hears():
    """The far ear hears it half a sample short of 48 late here, and four
    more are read at each end."""
    ears = 343.42 * 47.5 / 48000
    assert _heard(1000, 2000, 9000, ears, 20, 48000) == (948, 2051)
    assert _heard(10, 8990, 9000, 0.3434, 20, 48000) == (0, 9000)
    # Ears five metres apart hear it 700 and a half samples apart.
    ears = 343.42 * 700.5 / 48000
    assert _heard(1000, 2000, 9000, ears, 20, 48000) == (295, 2704)
    # No speed of sound bounds the delay, so all of the sound is read.
    assert _heard(1000, 2000, 9000, 0.2, np.nan, 48000) == (0, 9000)


# --------------------------------------------------------------------------
# a session, a part at a time
# --------------------------------------------------------------------------

@pytest.mark.parametrize("part", [2 ** 20, 5000, 128, 37])
@pytest.mark.parametrize("shape", ["equal_power", "linear"])
@pytest.mark.parametrize("stereo", [True, False])
def test_a_session_in_parts_is_the_session_in_one_piece(
        part, shape, stereo, monkeypatch):
    session = every_kind(shape=shape, stereo=stereo)
    whole = session.render()
    np.testing.assert_allclose(whole, one_piece(session), rtol=0, atol=1e-12)
    monkeypatch.setattr(io, "_PART_SAMPLES", part)
    np.testing.assert_array_equal(every_kind(
        shape=shape, stereo=stereo).render(), whole)


def test_only_the_ends_of_a_session_are_made_silent(monkeypatch):
    """A fade of a sample or none is made at the session's first sample and
    at its last, whichever part they are in, and at no other seam."""
    monkeypatch.setattr(io, "_PART_SAMPLES", 500)
    session = music.StimulationSession(sample_rate=8000, end_ramp=1 / 8000)
    session.add(np.ones(1), ramp=1)
    session.add(np.ones(3000), ramp=1)
    session.add(np.ones(1000))
    sound = session.render()
    # The first two overlap by the one sample there is to overlap.
    assert len(sound) == 4000
    assert sound[0] == sound[-1] == 0
    np.testing.assert_array_equal(sound[1:-1], 1)


@pytest.mark.parametrize("normalize", [True, False])
@pytest.mark.parametrize("stereo", [True, False])
@pytest.mark.parametrize("suffix, bit_depth", [
    (".wav", 8), (".wav", 16), (".wav", 24), (".wav", 32),
    (".flac", 16), (".flac", 24)])
def test_a_file_written_in_parts_is_the_file_written_whole(
        suffix, bit_depth, stereo, normalize, tmp_path, monkeypatch):
    """Byte for byte, at every depth, normalized or not."""
    session = every_kind(stereo=stereo)
    if not normalize:
        for phase in session.phases:
            phase.gain *= 0.3
    # An offset, which normalizing takes out of each channel.
    session.add(0.1 + SOUND[:7001] / 9, ramp=0.05)
    whole, parts = tmp_path / ("a" + suffix), tmp_path / ("b" + suffix)
    music.write_audio(session.render(), str(whole), sample_rate=8000,
                      bit_depth=bit_depth, normalize=normalize)
    monkeypatch.setattr(io, "_PART_SAMPLES", 5000)
    session.write(str(parts), bit_depth=bit_depth, normalize=normalize)
    assert parts.read_bytes() == whole.read_bytes()
    assert sf.info(str(parts)).channels == (2 if stereo else 1)


def test_a_constant_session_is_written_as_silence(tmp_path, monkeypatch):
    """As the writers write one: it is all offset."""
    monkeypatch.setattr(io, "_PART_SAMPLES", 500)
    session = music.StimulationSession(sample_rate=8000)
    session.add(np.full(3001, 0.3))
    session.write(str(tmp_path / "constant.wav"))
    samples, _ = sf.read(str(tmp_path / "constant.wav"))
    assert samples.shape == (3001,) and not samples.any()


def test_the_parts_are_cut_where_numpy_sums_in_halves(monkeypatch):
    """So the mean of the parts is the mean of the whole to the last bit,
    where parts cut anywhere else give another: a difference too small to
    show in a short file, which moves some samples of an hour at 32 bits.
    Fifty channels, since one sum in a few comes out the same by luck."""
    monkeypatch.setattr(io, "_PART_SAMPLES", 1000)
    sound = _RANDOM.uniform(0, 1, (50, 123457))
    cuts = list(io._parts(0, 123457))
    assert cuts[0][0] == 0 and cuts[-1][1] == 123457
    assert all(before[1] == after[0] for before, after in zip(cuts, cuts[1:]))
    assert max(stop - start for start, stop in cuts) <= 1000
    total, low, high = io._measured(
        lambda start, stop: sound[:, start:stop], 0, 123457)
    whole = [row.sum() for row in sound]
    np.testing.assert_allclose(total, whole, rtol=1e-15)
    if tuple(map(int, np.__version__.split(".")[:2])) >= (2, 3):
        # An older one sets the first sample apart.
        np.testing.assert_array_equal(total, whole)
    np.testing.assert_array_equal(low, sound.min(axis=1))
    np.testing.assert_array_equal(high, sound.max(axis=1))


@pytest.mark.parametrize("level, normalize, match", [
    (3.0, False, "reaches 3, past the full scale"),
    (-3.0, False, "reaches 3, past the full scale"),
    (np.nan, True, "NaN or infinity"), (np.nan, False, "NaN or infinity"),
    (np.inf, True, "NaN or infinity"), (-np.inf, False, "NaN or infinity")])
def test_a_refused_session_leaves_the_file_there_was(
        level, normalize, match, tmp_path, monkeypatch):
    """What refuses a sound can be in its last part, and by then the first
    ones would have replaced a file that was good."""
    monkeypatch.setattr(io, "_PART_SAMPLES", 500)
    path = tmp_path / "kept.wav"
    path.write_bytes(b"what was there")
    sound = SOUND[:3000].copy()
    sound[-2] = level
    session = music.StimulationSession(sample_rate=8000)
    session.add(sound)
    with pytest.raises(ValueError, match=match):
        session.write(str(path), normalize=normalize)
    assert path.read_bytes() == b"what was there"


@pytest.mark.parametrize("normalize, match", [
    (True, "nothing here to normalize"), (False, "nothing here to write")])
def test_an_empty_session_is_refused_as_an_empty_sound_is(
        normalize, match, tmp_path):
    with pytest.raises(ValueError, match=match):
        music.StimulationSession().write(str(tmp_path / "none.wav"),
                                         normalize=normalize)


@pytest.mark.parametrize("sound", [np.zeros(0), np.full(9, 0.5)],
                         ids=["empty", "not empty"])
@pytest.mark.parametrize("name, options", [
    ("a.mp3", {}), ("a.wav", {"bit_depth": 99}),
    ("a.flac", {"bit_depth": 32})])
def test_a_session_is_refused_in_the_writers_own_words(
        sound, name, options, tmp_path):
    session = music.StimulationSession(sample_rate=8000)
    if len(sound):
        session.add(sound)
    refusals = []
    for write in (session.write, partial(music.write_audio, sound)):
        with pytest.raises(ValueError) as refusal:
            write(filename=str(tmp_path / name), **options)
        refusals.append(str(refusal.value))
    assert refusals[0] == refusals[1]


# --------------------------------------------------------------------------
# what is held whole, and what is not
# --------------------------------------------------------------------------

def test_a_long_session_is_written_without_being_held(tmp_path, monkeypatch):
    """Six minutes of stereo at 8,000 Hz are 46 MB. Parts of 65,536 samples
    are one, and the arrays a part is made with some ten more."""
    monkeypatch.setattr(io, "_PART_SAMPLES", 2 ** 16)
    session = music.StimulationSession(sample_rate=8000, end_ramp=1)
    for kind in (music.binaural_beats, music.isochronic_tones,
                 music.frequency_modulation, music.spatial_motion):
        session.add(kind, duration=90, ramp=1)
    size = 2 * 8 * 8000 * 360
    tracemalloc.start()
    try:
        session.write(str(tmp_path / "long.wav"))
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert sf.info(str(tmp_path / "long.wav")).frames == 8000 * 360
    assert peak < size / 3


def test_what_cannot_be_cut_is_rendered_once_and_whole(tmp_path,
                                                       monkeypatch):
    """The sound is rendered twice, to measure it and to write it. A
    stimulus from elsewhere may draw at random, and so does an unseeded
    noise, so each is drawn once, in the order of the phases."""
    monkeypatch.setattr(io, "_PART_SAMPLES", 500)
    asked = []

    def drawn(number_of_samples, sample_rate):
        asked.append(number_of_samples)
        return np.random.uniform(-1, 1, number_of_samples)

    session = music.StimulationSession(sample_rate=8000)
    session.add(drawn, duration=0.5)
    session.add(music.modulated_noise, duration=0.5, max_freq=3000)
    session.add(drawn, duration=0.25)
    np.random.seed(7)
    session.write(str(tmp_path / "drawn.wav"), bit_depth=24)
    assert asked == [4000, 2000]

    np.random.seed(7)
    first = np.random.uniform(-1, 1, 4000)
    bed = music.modulated_noise(number_of_samples=4000, max_freq=3000,
                                sample_rate=8000)
    last = np.random.uniform(-1, 1, 2000)
    written, _ = sf.read(str(tmp_path / "drawn.wav"))
    np.testing.assert_allclose(
        written, music.normalize_mono(np.hstack((first, bed, last))),
        rtol=0, atol=2.0 ** -23)


def test_a_number_given_for_each_sample_is_rendered_whole(monkeypatch):
    """No routine documents an array there, and numpy broadcasts one all
    the same, which a run of the samples could not."""
    monkeypatch.setattr(io, "_PART_SAMPLES", 500)
    deviation = np.linspace(0, 80, 4000)
    session = music.StimulationSession(sample_rate=8000)
    session.add(music.frequency_modulation, duration=0.5,
                frequency_deviation=deviation)
    np.testing.assert_array_equal(session.render(), music.frequency_modulation(
        number_of_samples=4000, sample_rate=8000,
        frequency_deviation=deviation))


def test_a_rewritten_signature_changes_no_default(monkeypatch):
    """Sphinx rewrites the signatures of what it documents, with the text
    of each default for its value, and renders the documentation's sessions
    afterwards."""
    def beats():
        session = music.StimulationSession(sample_rate=8000)
        session.add(music.binaural_beats, duration=0.5)
        return session.render()

    sound = beats()
    signature = inspect.signature(music.binaural_beats)
    monkeypatch.setattr(
        music.binaural_beats, "__signature__", signature.replace(parameters=[
            parameter.replace(default=str(parameter.default))
            for parameter in signature.parameters.values()]), raising=False)
    np.testing.assert_array_equal(beats(), sound)


@pytest.mark.parametrize("parameters, match", [
    # A mutation audit calls it by a name of its own, around this one.
    ({"beat_frequency": 10},
     r"^(x_)?binaural_beats(__mutmut_\w+)?\(\) got an unexpected"),
    ({"number_of_samples": 10}, "multiple values"),
    ({"sample_rate": 8000}, "multiple values")])
def test_a_parameter_a_stimulus_does_not_take_is_refused_by_name(parameters,
                                                                 match):
    session = music.StimulationSession(sample_rate=8000)
    session.add(music.binaural_beats, duration=0.5, **parameters)
    with pytest.raises(TypeError, match=match):
        session.render()


def test_a_single_number_is_a_sound_of_one_sample():
    session = music.StimulationSession(sample_rate=8000)
    session.add(0.5)
    np.testing.assert_array_equal(session.render(), [0.5])
