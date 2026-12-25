"""One period taken out of a recorded sound.

The recordings here are made of harmonics whose levels are known, so what
comes out is compared with the sum of those harmonics, and never with
another call to the package. What the routine does with a sound it cannot
take a period from, by its warnings and refusals, comes after.
"""

import re
import warnings

import numpy as np
import pytest

import music
from music import waveform_from_recording

RATE = 44100


@pytest.fixture(autouse=True)
def _the_same_draws():
    """Each test draws the same numbers, whichever tests ran before it."""
    global RANDOM
    RANDOM = np.random.default_rng(20261225)


def room(freq, rate):
    """The harmonics that leave half of `freq` below the Nyquist one."""
    return int((rate / 2 - freq / 2) // freq)


def levels_of(count, fall=1.0):
    """Levels and phases for `count` harmonics, falling as an instrument's."""
    return (RANDOM.uniform(0.3, 1, count) / np.arange(1, count + 1) ** fall
            * np.exp(2j * np.pi * RANDOM.uniform(size=count)))


def played(levels, freq, seconds, rate=RATE):
    turns = np.arange(round(seconds * rate)) * freq / rate
    return sum((level * np.exp(2j * np.pi * k * turns)).real
               for k, level in enumerate(levels, 1))


def period(levels, size=16384):
    """The harmonics over one period, the first a sine that rises from 0."""
    k = np.arange(1, len(levels) + 1)
    turned = levels * np.exp(-1j * k * (np.angle(levels[0]) + np.pi / 2))
    table = sum((level * np.exp(2j * np.pi * order * np.arange(size) / size)
                 ).real for order, level in zip(k, turned))
    return table / np.abs(table).max()


def heard(table, count):
    """The levels of a table's first harmonics, against its strongest."""
    levels = np.abs(np.fft.rfft(table))[1:count + 1]
    return levels / levels.max()


# --- What comes out ----------------------------------------------------------

@pytest.mark.parametrize("rate", [44100, 48000, 8000])
@pytest.mark.parametrize("freq", [82.41, 221.3, 987.77])
@pytest.mark.parametrize("off", [-0.95, 0, 0.4, 0.95])
def test_a_period_is_the_harmonics_the_recording_is_made_of(rate, freq, off):
    """Every one below the Nyquist frequency, for a freq that is off by as
    much as a semitone: one wrong by a thousandth would turn the hundredth
    harmonic of eight periods most of the way round."""
    levels = levels_of(room(freq, rate))
    table = waveform_from_recording(played(levels, freq, 0.3, rate),
                                    freq * 2 ** (off / 12), sample_rate=rate)
    assert table.shape == (16384,) and table.dtype == np.float64
    np.testing.assert_allclose(table, period(levels), rtol=0, atol=1e-7)


@pytest.mark.parametrize("periods", [2, 3, 8, 21])
def test_any_number_of_periods_gives_the_same_one(periods):
    levels = levels_of(room(311.1, RATE))
    table = waveform_from_recording(played(levels, 311.1, 0.3), 305,
                                    periods=periods)
    np.testing.assert_allclose(table, period(levels), rtol=0, atol=1e-7)


@pytest.mark.parametrize("count", [1, 2, 5])
def test_a_recording_of_few_harmonics_gives_those(count):
    """A sine's own pitch is told by nothing above it."""
    levels = levels_of(count)
    table = waveform_from_recording(played(levels, 443.7, 0.2), 440)
    np.testing.assert_allclose(table, period(levels), rtol=0, atol=1e-7)


@pytest.mark.parametrize("periods", [2, 8])
def test_a_high_note_is_found_from_the_few_harmonics_it_has(periods):
    """Four at the most, and fewer the higher the pitch tried. Counting the
    same for every pitch, those of the highest, lost one note in thirty."""
    for freq in RANDOM.uniform(5000, 12000, 150):
        levels = levels_of(room(freq, RATE))
        table = waveform_from_recording(
            played(levels, freq, 0.01),
            freq * 2 ** (RANDOM.uniform(-0.95, 0.95) / 12), periods=periods)
        np.testing.assert_allclose(table, period(levels), rtol=0, atol=1e-6)


@pytest.mark.parametrize("share", [0.02, 0.3])
def test_the_highest_pitch_there_is_room_for_is_a_sine(share):
    freq = share * RATE
    table = waveform_from_recording(played([0.7j], freq, 0.1), freq)
    np.testing.assert_allclose(table, music.WAVEFORM_SINE, rtol=0, atol=1e-9)


@pytest.mark.parametrize("periods", [2, 3, 8])
@pytest.mark.parametrize("count", [3, 6, 8, 9, 14])
@pytest.mark.parametrize("below", [1e-7, 1e-5, 1e-3])
def test_the_last_harmonic_there_is_room_for_is_never_lost(periods, count,
                                                           below):
    """From a hair sharper it would have none, so a search that came from
    there and never looked back left it out, and the pitch a little sharp."""
    freq = RATE / (2 * count + 1) * (1 - below)
    assert room(freq, RATE) == count
    levels = levels_of(count, 0.2)
    for off in (-0.6, 0.3):
        table = waveform_from_recording(
            played(levels, freq, 20 / freq), freq * 2 ** (off / 12),
            periods=periods)
        np.testing.assert_allclose(table, period(levels), rtol=0, atol=1e-6)


@pytest.mark.parametrize("gain", [1e-170, 1e170])
def test_a_recording_whose_squares_no_float_holds_is_read_all_the_same(gain):
    """As the last of a sound that faded for long."""
    levels = levels_of(12)
    np.testing.assert_allclose(
        waveform_from_recording(gain * played(levels, 221.3, 0.2), 220),
        period(levels), rtol=0, atol=1e-7)


def test_an_offset_and_a_gain_are_no_part_of_a_waveform():
    levels = levels_of(30)
    sound = played(levels, 220, 0.2)
    table = waveform_from_recording(sound, 220)
    np.testing.assert_allclose(
        waveform_from_recording(1e-4 * sound - 3, 220), table, rtol=0,
        atol=1e-7)
    assert abs(table.mean()) < 1e-15 and np.abs(table).max() == 1


def test_a_period_starts_where_its_first_harmonic_rises_through_zero():
    """So a table taken at another moment is the same one."""
    sound = played(levels_of(40), 196.4, 1)
    tables = [waveform_from_recording(sound, 196, at) for at in
              (0.1, 0.35, 0.9)]
    first = np.fft.rfft(tables[0])[1]
    assert np.angle(first) == pytest.approx(-np.pi / 2, abs=1e-9)
    for table in tables[1:]:
        np.testing.assert_allclose(table, tables[0], rtol=0, atol=1e-7)


def test_the_moment_is_the_one_asked_for_and_the_middle_by_default():
    early, late = levels_of(20), levels_of(20)
    sound = np.append(played(early, 220, 0.5), played(late, 220, 0.5))
    for at, levels in ((0.1, early), (0.47, early), (0.53, late),
                       (0.9, late)):
        np.testing.assert_allclose(waveform_from_recording(sound, 220, at),
                                   period(levels), rtol=0, atol=1e-7)
    np.testing.assert_allclose(
        waveform_from_recording(sound[:33075], 220), period(early), rtol=0,
        atol=1e-7)


def test_the_first_and_the_last_moments_there_are_can_be_asked_for():
    """The stretch is a whole number of samples, so half of its length is
    up to half a sample from the seconds that say so."""
    levels = levels_of(20)
    for freq in np.linspace(200, 240, 9):
        sound = played(levels, freq, 0.2)
        half = 8 / freq / 2
        for at in (half, 0.2 - half):
            np.testing.assert_allclose(
                waveform_from_recording(sound, freq, at), period(levels),
                rtol=0, atol=1e-7)


def test_a_stretch_never_runs_past_the_recording():
    """Eight periods of 210 Hz are 1,680 samples, so the first middle there
    is comes 840 samples in, and the last 840 from the end."""
    levels = levels_of(20)
    sound = played(levels, 210, 0.2)
    first, last = 840 / RATE, (len(sound) - 840) / RATE
    for at in (first, last):
        np.testing.assert_allclose(waveform_from_recording(sound, 210, at),
                                   period(levels), rtol=0, atol=1e-7)
    for at in (first - 1 / RATE, last + 1 / RATE):
        with pytest.raises(ValueError, match="they run past the recording"):
            waveform_from_recording(sound, 210, at)
    # Its first sample and its last are part of what is read.
    for at, bad in ((first, 0), (last, -1)):
        spoilt = sound.copy()
        spoilt[bad] = np.nan
        with pytest.raises(ValueError, match="not a finite number"):
            waveform_from_recording(spoilt, 210, at)


def test_a_middle_half_a_sample_out_is_the_nearest_there_is():
    """Eight periods of 8000 * 8 / 161 Hz are 161 samples at 8 kHz. Around
    sample 80 they would begin at -0.5, and begin at 0; around the 80th from
    the end they would end half a sample late, and end at the last."""
    freq = 8000 * 8 / 161
    levels = levels_of(6)
    sound = played(levels, freq, 0.1, rate=8000)
    for middle in (80, len(sound) - 80):
        table = waveform_from_recording(sound, freq, middle / 8000,
                                        sample_rate=8000)
        np.testing.assert_allclose(table, period(levels), rtol=0, atol=1e-6)


@pytest.mark.parametrize("size", [4, 5, 64, 65, 1000])
def test_a_table_of_any_size_holds_the_harmonics_it_has_room_for(size):
    levels = levels_of(50)
    np.testing.assert_allclose(
        waveform_from_recording(played(levels, 330, 0.2), 330, size=size),
        period(levels[:(size - 1) // 2], size), rtol=0, atol=1e-7)


@pytest.mark.parametrize("most", [1, 7, 49, 1000])
def test_the_harmonics_a_high_note_would_fold_can_be_left_out(most):
    levels = levels_of(50)
    table = waveform_from_recording(played(levels, 330, 0.2), 330,
                                    max_harmonics=most)
    np.testing.assert_allclose(table, period(levels[:most]), rtol=0,
                               atol=1e-7)


def test_a_note_of_it_at_the_recorded_pitch_is_the_recording():
    """Two seconds on from the eight periods it was taken from."""
    levels = levels_of(60)
    sound = played(levels, 261.63, 2.2)
    table = waveform_from_recording(sound, 261.63, at=0.1)
    start = -(np.angle(levels[0]) + np.pi / 2)
    with music.set_table_reading("linear"):
        copy = music.note_with_phase(261.63, 2.2, -start, table)
    copy *= np.abs(sound).max() / np.abs(copy).max()
    assert np.abs(copy - sound).max() < 2e-3 * np.abs(sound).max()


# --- A recording as recordings are -------------------------------------------

def test_what_does_not_repeat_with_the_pitch_is_left_out():
    levels = levels_of(30)
    sound = played(levels, 220, 1)
    hum = 0.1 * np.sin(2 * np.pi * 50 * np.arange(RATE) / RATE)
    bell = 0.1 * np.sin(2 * np.pi * 220 * 2.76 * np.arange(RATE) / RATE)
    table = waveform_from_recording(sound + hum + bell, 220, periods=40)
    np.testing.assert_allclose(heard(table, 30), heard(period(levels), 30),
                               atol=0.02)


def test_more_periods_average_more_of_a_noise_away():
    levels = levels_of(20)
    noise = RANDOM.normal(0, 0.05, RATE)
    sound = played(levels, 220, 1) + noise
    errors = [np.std(waveform_from_recording(sound, 220, periods=periods)
                     - period(levels)) for periods in (2, 8, 64)]
    # The noise falls as the square root of the periods averaged.
    assert errors[0] > 1.5 * errors[1] > 3 * errors[2]


def test_a_fading_note_gives_its_timbre_at_the_moment():
    """Each harmonic at the level its own decay had left it, but for the
    little of its neighbours' decay that falls on it."""
    k = np.arange(1, 21)
    t = np.arange(RATE) / RATE
    sound = np.sum([np.exp(-(1 + j / 2) * t) / j * np.sin(
        2 * np.pi * 196.4 * j * t) for j in k], axis=0)
    for at in (0.05, 0.6):
        left = np.exp(-(1 + k / 2) * at) / k
        np.testing.assert_allclose(
            heard(waveform_from_recording(sound, 196, at), 20),
            left / left.max(), atol=3e-3)


def test_fewer_periods_follow_a_pitch_that_moves():
    sound = music.note_with_vibrato(220, 1, 5.5, 0.5,
                                    music.WAVEFORM_SAWTOOTH)
    steepest = 1 / 5.5 * 2                      # the pitch passes 220 Hz
    sawtooth = 1 / np.arange(1, 31)
    wrong = [np.abs(heard(waveform_from_recording(
        sound, 220, steepest, periods=periods), 30) - sawtooth).max()
        for periods in (3, 24)]
    assert wrong[0] < 0.01 and wrong[1] > 3 * wrong[0]


# --- What it is given --------------------------------------------------------

def test_the_rate_is_the_recordings_or_the_one_in_effect():
    levels = levels_of(10)
    sound = played(levels, 220, 0.2, 48000)
    given = waveform_from_recording(sound, 220, sample_rate=48000)
    np.testing.assert_allclose(given, period(levels), rtol=0, atol=1e-7)
    with music.set_sample_rate(48000):
        np.testing.assert_array_equal(waveform_from_recording(sound, 220),
                                      given)


def test_a_recording_is_read_from_a_file_and_left_as_it_was(tmp_path):
    levels = levels_of(10)
    sound = played(levels, 220, 0.2)
    sound /= np.abs(sound).max()
    path = str(tmp_path / "recording.wav")
    music.write_wav_mono(sound, path, bit_depth=24)
    recording, rate = music.read_audio(path, return_sample_rate=True)
    before = recording.copy()
    table = waveform_from_recording(recording, 220, sample_rate=rate)
    np.testing.assert_array_equal(recording, before)
    np.testing.assert_allclose(table, period(levels), rtol=0, atol=1e-5)
    whole = np.round(sound * 32767).astype(np.int16)
    for form in (whole, whole.tolist()):
        np.testing.assert_allclose(waveform_from_recording(form, 220),
                                   table, atol=1e-3)


def test_a_recording_in_single_precision_is_computed_in_double():
    sound = played(levels_of(40), 220, 0.2).astype(np.float32)
    np.testing.assert_array_equal(
        waveform_from_recording(sound, 220),
        waveform_from_recording(sound.astype(np.float64), 220))


def test_a_period_may_last_longer_than_a_second():
    """A slow signal is a recording too: a breath, a tide."""
    levels = levels_of(12)
    table = waveform_from_recording(played(levels, 0.25, 60, 40), 0.25,
                                    sample_rate=40)
    np.testing.assert_allclose(table, period(levels), rtol=0, atol=1e-7)


@pytest.mark.parametrize("given, match", [
    (dict(sonic_vector=np.ones((2, 9000))),
     r"one channel; got shape \(2, 9000\): give one of them"),
    (dict(sonic_vector=0.5), r"one channel; got shape \(\)"),
    (dict(freq=0), "positive and at most 0.3 of the sample rate, 13230 Hz"),
    (dict(freq=-220), "got -220"),
    (dict(freq=13231), "got 13231"),
    (dict(freq=np.nan), "got nan"),
    (dict(periods=1), "periods is a whole number of at least 2; got 1"),
    (dict(periods=2.5), "periods is a whole number of at least 2; got 2.5"),
    (dict(size=3), "size is a whole number of at least 4; got 3"),
    (dict(size=None), "size is a whole number of at least 4; got None"),
    (dict(max_harmonics=0), "max_harmonics is a whole number of at least 1"),
    (dict(max_harmonics=True), "max_harmonics is .* got True"),
    (dict(periods=60), "60 periods of 220 Hz last 0.273 s, and around 0.1 s "
                       "they run past the recording, which lasts 0.2 s"),
    (dict(at=0), "around 0 s they run past"),
    (dict(at=0.2), "around 0.2 s they run past"),
    (dict(at=np.nan), "around nan s they run past"),
    (dict(sonic_vector=np.full(8820, 0.1)), "is silent at 0.1 s"),
    (dict(sonic_vector=np.append(np.full(8000, 0.1), np.ones(820)), at=0.05),
     "is silent at 0.05 s"),
    (dict(sonic_vector=np.where(np.arange(8820) == 4400, np.nan, 0.5)),
     "not a finite number"),
    (dict(sonic_vector=np.where(np.arange(8820) == 4400, np.inf, 0.5)),
     "not a finite number"),
])
def test_what_gives_no_period_is_refused(given, match):
    call = dict(sonic_vector=played([1j], 220, 0.2), freq=220)
    with pytest.raises(ValueError, match=match):
        waveform_from_recording(**{**call, **given})


def test_a_bad_sample_elsewhere_in_the_recording_does_no_harm():
    levels = levels_of(10)
    sound = played(levels, 220, 0.2)
    sound[[0, -1]] = np.nan, np.inf
    np.testing.assert_allclose(waveform_from_recording(sound, 220),
                               period(levels), rtol=0, atol=1e-7)


@pytest.mark.parametrize("periods", [2, 3, 8])
def test_a_sound_without_a_pitch_is_warned_of(periods):
    """Two periods' harmonics are half as many as their samples, and take
    half of any noise: that is no half of a waveform."""
    for _ in range(10):
        with pytest.warns(UserWarning, match=(
                r"^the harmonics of [\d.]+ Hz make up \d+% of the recording "
                r"at 0\.1 s, and the rest is not in the table")) as said:
            waveform_from_recording(RANDOM.normal(size=8820), 220,
                                    periods=periods)
        assert said[0].filename == __file__


@pytest.mark.parametrize("periods", [2, 3, 5])
def test_the_share_of_harmonics_is_weighed_by_the_samples_there_are(periods):
    """From sixteen samples up, where one more or less is seen: what is
    left, for each sample the harmonics leave free, against what the sound
    varies."""
    weighed = 0
    for _ in range(20):
        sound = RANDOM.normal(size=8 * periods)
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            waveform_from_recording(sound, 1000, periods=periods,
                                    sample_rate=8000)
        quoted = [re.match(r"the harmonics of ([\d.]+) Hz make up (\d+)%",
                           str(warning.message)) for warning in said]
        if not quoted or not quoted[0]:
            continue
        freq, share = map(float, quoted[0].groups())
        i = np.arange(len(sound)) - (len(sound) - 1) / 2
        turns = 2 * np.pi * freq / 8000 * np.outer(
            i, np.arange(1, room(freq, 8000) + 1))
        columns = np.hstack([np.ones((len(i), 1)), np.cos(turns),
                             np.sin(turns)])
        left = sound - columns @ np.linalg.lstsq(columns, sound,
                                                 rcond=None)[0]
        free = len(sound) - columns.shape[1]
        expected = 1 - left @ left / free / np.var(sound, ddof=1)
        assert share == pytest.approx(100 * max(expected, 0), abs=0.6)
        weighed += 1
    assert weighed > 5


def test_a_pitch_further_than_a_semitone_is_warned_of():
    sound = played(levels_of(20), 220, 0.4)
    with pytest.warns(UserWarning, match=(
            r"^the recording's pitch at 0\.2 s is more than a semitone from "
            r"235 Hz: give a freq nearer to it$")) as said:
        waveform_from_recording(sound, 235)
    assert said[0].filename == __file__
    with pytest.warns(UserWarning, match="more than a semitone from 206"):
        waveform_from_recording(sound, 206)


@pytest.mark.parametrize("noise", [0.3, 0.9])
def test_a_waveform_louder_than_its_noise_is_not_warned_of(noise):
    sine = np.sqrt(2) * played([1j], 220, 1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        waveform_from_recording(sine + RANDOM.normal(0, noise, RATE), 220,
                                periods=60)
    with pytest.warns(UserWarning, match=r"make up 4\d% of the recording"):
        waveform_from_recording(sine + RANDOM.normal(0, 1.15, RATE), 220,
                                periods=60)
