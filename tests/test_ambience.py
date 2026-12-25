"""A tuning sounded as an ambience, measured.

``tests/test_documented_equations.py`` computes every sample of it again.
These measure what the equation is for, in the sound itself: which
frequencies are in it and how far apart, how far below them the noise
lies, and that it enters and leaves without a step.
"""
import numpy as np
import pytest

import music


def _levels(sound, freqs, rate):
    """The amplitude of the sinusoid at each frequency, which the length
    must hold a whole number of periods of."""
    at = np.arange(len(sound)) / rate
    return np.array([2 * abs(np.mean(sound * np.exp(-2j * np.pi * freq * at)))
                     for freq in freqs])


def test_each_frequency_is_held_by_voices_spread_evenly_around_it():
    # In cents: 1200 log2(202 / 200) from the middle voice to an outer one.
    # So the voices are 198.02, 200 and 202 Hz.
    detune = 1200 * np.log2(202 / 200)
    sound = music.tuning_ambience(
        [200], duration=50, voices=3, detune=detune, max_db_dev=0,
        noise_db=-np.inf, fade_duration=0, seed=6, sample_rate=4000,
        waveform_table=music.WAVEFORM_SINE)
    spectrum = np.abs(np.fft.rfft(sound * np.hanning(len(sound))))
    peaks = [index for index in range(1, len(spectrum) - 1)
             if spectrum[index] > spectrum[index - 1]
             and spectrum[index] >= spectrum[index + 1]
             and spectrum[index] > spectrum.max() / 10]
    assert [index / 50 for index in peaks] == [198.02, 200, 202]
    # Three voices of the same amplitude, whatever their phases.
    np.testing.assert_allclose(
        _levels(sound, [200, 202], 4000) / _levels(sound, [200], 4000), 1,
        atol=1e-2)


@pytest.mark.parametrize("voices, offsets", [
    (1, [0]), (2, [-30, 30]), (4, [-30, -10, 10, 30])])
def test_the_outermost_voices_are_as_far_as_asked(voices, offsets,
                                                  monkeypatch):
    from music.core.synths import ambience

    heard = []

    def note_with_phase(freq, **given):
        heard.append(freq)
        return np.ones(given["number_of_samples"])

    monkeypatch.setattr(ambience, "note_with_phase", note_with_phase)
    music.tuning_ambience([300, 200], voices=voices, detune=30,
                          tremolo_freq=0.5, number_of_samples=10)
    cents = [1200 * np.log2(freq / near)
             for freq, near in zip([freq for freq in heard if freq != 0.5],
                                   [300] * voices + [200] * voices)]
    np.testing.assert_allclose(cents, offsets * 2, atol=1e-9)


@pytest.mark.parametrize("noise_db", [-30, -6, 3])
def test_the_noise_is_as_far_below_the_voices_as_it_was_asked(noise_db):
    """The voices are whole numbers of periods, so what the spectrum holds
    outside their frequencies is the noise."""
    sound = music.tuning_ambience(
        [300, 200], duration=2, voices=1, max_db_dev=0, noise_type="white",
        noise_db=noise_db, fade_duration=0, seed=2, sample_rate=8000,
        waveform_table=np.sin(2 * np.pi * np.arange(8000) / 8000))
    power = np.abs(np.fft.rfft(sound)) ** 2
    voices = power[[400, 600]].sum()
    noise = power.sum() - voices
    assert 10 * np.log10(noise / voices) == pytest.approx(noise_db, abs=0.05)


def test_each_voice_swells_from_a_phase_of_its_own():
    """The level of either frequency goes up and down by the decibels
    asked for, and they are not up together."""
    sound = music.tuning_ambience(
        [1000, 600], duration=4, voices=1, tremolo_freq=0.5, max_db_dev=6,
        noise_db=-np.inf, fade_duration=0, seed=3, sample_rate=8000,
        waveform_table=music.WAVEFORM_SINE)
    # Windows of 20 periods of one and 12 of the other.
    windows = sound.reshape(-1, 160)
    levels = 20 * np.log10([_levels(window, [1000, 600], 8000)
                            for window in windows])
    np.testing.assert_allclose(np.ptp(levels, axis=0), 12, atol=0.05)
    np.testing.assert_allclose(levels[:100], levels[100:], atol=0.05)
    loudest = np.argmax(levels[:100], axis=0)
    assert abs(loudest[0] - loudest[1]) > 5


def test_it_enters_and_leaves_without_a_step():
    sound = music.tuning_ambience(seed=8)
    assert sound[0] == sound[-1] == 0
    assert np.abs(sound).max() == 1
    # A second in, it is in full, and a second before the end still.
    second = 44100
    for quiet, full in ((sound[:second // 10], sound[second:2 * second]),
                        (sound[-second // 10:], sound[-2 * second:-second])):
        assert np.abs(quiet).max() < np.abs(full).max() / 5
    cut = music.tuning_ambience(seed=8, fade_duration=0)
    assert abs(cut[0]) > 0.01 and abs(cut[-1]) > 0.01


def test_a_seed_draws_the_same_ambience_and_leaves_numpy_alone():
    first = music.tuning_ambience(duration=0.1, seed=7)
    np.random.seed(5)
    before = np.random.get_state()[1].copy()
    np.testing.assert_array_equal(
        first, music.tuning_ambience(duration=0.1, seed=7))
    np.testing.assert_array_equal(np.random.get_state()[1], before)
    assert not np.array_equal(first,
                              music.tuning_ambience(duration=0.1, seed=8))
    # Without one it draws from the state NumPy's own seed sets.
    drawn = music.tuning_ambience(duration=0.1)
    assert not np.array_equal(drawn, music.tuning_ambience(duration=0.1))
    np.random.seed(5)
    np.testing.assert_array_equal(drawn, music.tuning_ambience(duration=0.1))


def test_the_noise_does_not_start_from_the_numbers_the_voices_were_given(
        monkeypatch):
    from music.core.synths import ambience

    seeds = []

    def noise(noise_type, number_of_samples, sample_rate, seed):
        seeds.append(seed)
        return np.zeros(number_of_samples)

    monkeypatch.setattr(ambience, "noise", noise)
    music.tuning_ambience(number_of_samples=10, seed=7)
    music.tuning_ambience(number_of_samples=10, seed=7)
    music.tuning_ambience(number_of_samples=10)
    assert seeds[0] == seeds[1] not in (None, 7)
    assert seeds[2] is None


def test_a_bare_call_renders_the_defaults_it_declares():
    """A violin's open strings, from the highest down."""
    np.testing.assert_array_equal(
        music.tuning_ambience(seed=4),
        music.tuning_ambience(
            [660, 440, 440 / 1.5, 440 / 1.5 / 1.5], duration=8, voices=3,
            detune=5, tremolo_freq=0.25, max_db_dev=3, noise_type="pink",
            noise_db=-30, fade_duration=1,
            waveform_table=music.WAVEFORM_TRIANGULAR, sample_rate=44100,
            seed=4))


@pytest.mark.parametrize("tuning", [
    [], [0], [220, -330], [float("nan")], [float("inf")], [[220, 330]]],
    ids=repr)
def test_a_tuning_is_one_or_more_frequencies(tuning):
    with pytest.raises(ValueError, match="tuning must be one or more"):
        music.tuning_ambience(tuning)


def test_what_was_given_for_a_tuning_is_named():
    with pytest.raises(ValueError) as refusal:
        music.tuning_ambience(iter([220, 0]))
    assert str(refusal.value) == (
        "tuning must be one or more positive and finite frequencies in "
        "Hertz; got [220, 0]")
    with pytest.raises(ValueError, match="'A4'"):
        music.tuning_ambience(["A4"])


def test_a_frequency_below_one_hertz_is_a_frequency():
    slow = music.tuning_ambience([0.5], number_of_samples=8000, voices=1,
                                 max_db_dev=0, noise_db=-np.inf,
                                 fade_duration=0, seed=2, sample_rate=2000)
    # Two periods, of a triangle: each half is the other, and each quarter
    # the one two after it upside down.
    first, second, third, fourth = slow.reshape(4, -1)
    np.testing.assert_allclose([first, second], [third, fourth], atol=1e-9)
    np.testing.assert_allclose(first, -second, atol=1e-9)


@pytest.mark.parametrize("voices", [0, -1, 2.5, True, None])
def test_voices_are_counted_in_whole_numbers(voices):
    with pytest.raises(ValueError, match="voices must be a positive whole "
                                         f"number; got {voices!r}"):
        music.tuning_ambience(voices=voices)


def test_any_iterable_of_frequencies_is_a_tuning():
    given = {"duration": 0.05, "seed": 1}
    expected = music.tuning_ambience([330, 220], **given)
    for tuning in ((330, 220), np.array([330, 220]), iter([330, 220])):
        np.testing.assert_array_equal(music.tuning_ambience(tuning, **given),
                                      expected)


@pytest.mark.parametrize("samples", [1, 2])
def test_one_too_short_for_anything_but_its_ends_is_silence(samples):
    np.testing.assert_array_equal(
        music.tuning_ambience(number_of_samples=samples, seed=1),
        np.zeros(samples))


def test_a_session_begins_with_one():
    """The bed a section begins on, crossfaded into the section."""
    session = music.StimulationSession(end_ramp=0.5, sample_rate=8000)
    session.add(music.tuning_ambience, duration=1,
                tuning=music.bell_tuning(5), seed=1)
    session.add(music.monaural_beats, duration=1, ramp=0.5)
    alone = music.tuning_ambience(music.bell_tuning(5), 1.25, seed=1,
                                  sample_rate=8000)
    np.testing.assert_allclose(session.render()[:6000], alone[:6000],
                               atol=1e-12)
