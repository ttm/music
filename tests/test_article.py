"""Routines checked against the article's numbered equations.

`RECONCILIATION.md` establishes that the package agrees with the MASS
*reference implementation*. It says, in its own last section, that this is
not the same as agreeing with the *article*: where the two implementations
differ, the register argues which is right, and an argument in a comment is
not a proof.

This is the other leg. Each test below names the equation it checks by the
label the article's LaTeX source gives it, so that a reader can find it:
`eq:branco` is `\\label{eq:branco}` in `doc/body.tex` of ttm/mass, and
`article.pdf` beside it is the same document typeset. About half the
labels have no prefix there, as `\\label{vbrF}` has none; they are cited
with it, `eq:vbrF`, so that a citation can be told from a word.

Only what the article actually specifies can be checked here.
`tools/article_coverage.py` measures how much of it that is.

References
----------
.. [1] Fabbri, Renato, et al. "Musical elements in the discrete-time
       representation of sound." arXiv preprint arXiv:abs/1412.6853 (2017)
"""

import inspect
import math
import re

import numpy as np
import pytest

import music
from music.core.filters.localization import localize2
from test_public_api import ZERO_ARG_EXPORTS
from tools import article_coverage

SAMPLE_RATE = 44100


def _looked_up(frequencies, table):
    """The samples of a note whose frequency is given at each of them.

    gamma_i = floor(sum_(j <= i) f_j Lambda_table / f_s), read modulo the
    table, which is how the article writes every note whose pitch moves.
    """
    steps = frequencies * len(table) / SAMPLE_RATE
    gamma = np.floor(np.cumsum(steps)).astype(np.int64)
    return table[gamma % len(table)]


def _oscillation(rate, count, table):
    """t'_i = m_(gamma'_i % Lambda_M), gamma'_i = floor(i f' Lambda_M / f_s).

    The pattern of a vibrato, a tremolo, an FM and an AM alike.
    """
    index = np.arange(count, dtype=np.int64)
    gamma = np.floor(index * rate * len(table)
                     / SAMPLE_RATE).astype(np.int64)
    return table[gamma % len(table)]


# --------------------------------------------------------------------------
# eq:branco -- the frequency a DFT coefficient stands for
# --------------------------------------------------------------------------

def test_a_coefficient_stands_for_the_frequency_equation_branco_gives_it():
    """f_i = i * f_s / Lambda, and noise's band edges land where it says.

    The article states this while defining white noise: the band is built
    by zeroing the coefficients below f_min, so where that edge falls is
    a direct reading of the spacing the routine used.
    """
    duration, min_freq = 0.5, 400.0
    length = int(duration * SAMPLE_RATE)
    spacing = SAMPLE_RATE / length            # eq:branco

    np.random.seed(0)
    samples = music.noise(noise_type="white", duration=duration,
                          min_freq=min_freq, max_freq=8000.0,
                          sample_rate=SAMPLE_RATE)
    spectrum = np.abs(np.fft.fft(samples))
    edge = int(np.floor(min_freq / spacing))

    # Silent below the edge the equation puts it at, and not silent above.
    assert spectrum[1:edge].max() < 1e-9 * spectrum.max()
    assert spectrum[edge:edge + 20].max() > 1e-6 * spectrum.max()
    # And the edge really is where min_freq falls, not at half or twice it.
    assert edge * spacing <= min_freq < (edge + 1) * spacing


@pytest.mark.parametrize("length", [8, 9, 4410, 4411])
@pytest.mark.parametrize("colour, decibels_per_octave", [("white", 0),
                                                         ("pink", -3)])
def test_noise_has_every_coefficient_below_the_nyquist_frequency(
        length, colour, decibels_per_octave):
    """eq:branco and eq:rosa give values for f_i < f_ceil(Lambda/2 - 1).

    That stops one short: the last coefficient below the Nyquist frequency
    is given none. Here it follows its colour like the one before it. See
    DISCREPANCIES.md.
    """
    samples = music.noise(colour, number_of_samples=length, seed=0,
                          max_freq=SAMPLE_RATE / 2, sample_rate=SAMPLE_RATE)
    magnitude = np.abs(np.fft.fft(samples))
    last = math.ceil(length / 2) - 1
    assert last == math.ceil(length / 2 - 1)      # where the article stops
    assert magnitude[last] / magnitude[last - 1] == pytest.approx(
        10 ** (decibels_per_octave / 20 * math.log2(last / (last - 1))))


def test_localize2_reads_its_coefficients_at_the_spacing_branco_states():
    """The crossover between its two delays falls at the frequency it names.

    `localize2` switches delay coefficient at 4000 Hz. It read the spacing
    as 2*f_s/Lambda, so every coefficient stood for twice its true
    frequency and the switch fired at a real 2000 Hz. This pins the fix to
    the equation rather than to the comment that argues for it: a tone
    either side of 2000 Hz must now be treated alike, and one either side
    of 4000 Hz must not.
    """
    def delay_between_ears(freq):
        tone = music.note(freq=freq, duration=0.1,
                          waveform_table=music.WAVEFORM_SINE,
                          sample_rate=SAMPLE_RATE)
        left, right = localize2(sonic_vector=tone, theta=-70, method="ifft",
                                sample_rate=SAMPLE_RATE)
        correlation = np.correlate(left, right, mode="full")
        return int(np.argmax(correlation)) - (len(left) - 1)

    below_old, above_old = delay_between_ears(1900), delay_between_ears(2100)
    below_new, above_new = delay_between_ears(3900), delay_between_ears(4100)

    assert below_old == above_old, (
        "the delay changed across 2000 Hz, which is where the crossover "
        "lands when the coefficient spacing is read as twice eq:branco's")
    assert below_new != above_new, (
        "the delay did not change across 4000 Hz, where this routine says "
        "its crossover is")


# --------------------------------------------------------------------------
# eq:rosa, eq:marrom, eq:azul, eq:violeta, eq:preto -- the noise colours
# --------------------------------------------------------------------------

@pytest.mark.parametrize("colour, decibels_per_octave, label", [
    ("pink", -3, "eq:rosa"),
    ("brown", -6, "eq:marrom"),
    ("blue", 3, "eq:azul"),
    ("violet", 6, "eq:violeta"),
    ("black", -12, "eq:preto"),
])
def test_noise_scales_each_coefficient_by_the_articles_alpha(
        colour, decibels_per_octave, label):
    """alpha_i = (10 ** (beta/20)) ** log2(f_i / f_min), coefficient by
    coefficient.

    `tests/test_fidelity.py` fits a slope across the band, which a
    different law with the same average tilt would also pass. This checks
    the factor the article writes, at every coefficient in the band.
    """
    duration, min_freq, max_freq = 0.5, 15.0, 15000.0
    length = int(duration * SAMPLE_RATE)
    spacing = SAMPLE_RATE / length

    seed = 12345
    np.random.seed(seed)
    coloured = music.noise(noise_type=colour, duration=duration,
                           min_freq=min_freq, max_freq=max_freq,
                           sample_rate=SAMPLE_RATE)
    np.random.seed(seed)
    white = music.noise(noise_type="white", duration=duration,
                        min_freq=min_freq, max_freq=max_freq,
                        sample_rate=SAMPLE_RATE)

    coloured_spectrum = np.abs(np.fft.fft(coloured))
    white_spectrum = np.abs(np.fft.fft(white))

    # The band holds both of its ends: 16 Hz is the first component at
    # or above 15, and 15,000 Hz is one.
    first = max(1, int(np.ceil(min_freq / spacing)))
    last = int(np.floor(max_freq / spacing)) + 1
    index = np.arange(first, last)
    freqs = index * spacing
    denom = max(min_freq, spacing)

    expected = (10. ** (decibels_per_octave / 20.)) ** np.log2(freqs / denom)
    produced = coloured_spectrum[first:last] / white_spectrum[first:last]

    # `noise` normalizes what it returns, and the two renders are each
    # scaled by their own peak, so the ratio carries one constant factor
    # that the equation says nothing about. Divide it out at one bin and
    # every other bin must then agree exactly.
    assert np.allclose(produced / produced[0], expected / expected[0],
                       rtol=1e-9, atol=1e-12), (
        f"{colour} noise does not scale its coefficients by the alpha "
        f"{label} states")


def test_black_noise_is_steeper_than_the_bound_equation_preto_puts_on_it():
    """eq:preto says only that beta > 6; the package chose 12."""
    duration = 0.3
    np.random.seed(0)
    black = music.noise(noise_type="black", duration=duration,
                        sample_rate=SAMPLE_RATE)
    np.random.seed(0)
    brown = music.noise(noise_type="brown", duration=duration,
                        sample_rate=SAMPLE_RATE)

    def slope(samples):
        spectrum = np.abs(np.fft.rfft(samples))
        freqs = np.fft.rfftfreq(len(samples), 1 / SAMPLE_RATE)
        band = (freqs >= 100) & (freqs <= 8000)
        fit, _ = np.polyfit(np.log2(freqs[band]),
                            20 * np.log10(spectrum[band] + 1e-30), 1)
        return fit

    assert slope(black) < slope(brown) < -6 + 1e-6
    assert slope(black) == pytest.approx(-12, abs=0.5)


# --------------------------------------------------------------------------
# eq:potencia and eq:dobraVol -- power, and the amplitude a decibel buys
# --------------------------------------------------------------------------

@pytest.mark.parametrize("decibels", [-80.0, -6.0, 0.5, 10.0, 35.0])
def test_a_level_is_ten_times_the_log_of_a_ratio_of_powers(decibels):
    """eq:ampDec gives the factor for a level, and eq:decibels measures it."""
    tone = music.note(freq=441, duration=0.1, sample_rate=SAMPLE_RATE)
    factor = music.db_to_amp(decibels)
    assert factor == pytest.approx(10 ** (decibels / 20), rel=1e-14)

    ratio = np.mean((factor * tone) ** 2) / np.mean(tone ** 2)
    assert 10 * np.log10(ratio) == pytest.approx(decibels)
    assert music.amp_to_db(factor) == pytest.approx(10 * np.log10(ratio))


def test_power_is_the_mean_square_equation_potencia_defines():
    """pow(T) = sum(t_i ** 2) / Lambda."""
    tone = music.note(freq=440, duration=0.1, sample_rate=SAMPLE_RATE)
    power = float(np.sum(tone ** 2) / len(tone))
    assert music.amp_to_db(np.sqrt(power)) == pytest.approx(
        10 * np.log10(power))


def test_ten_decibels_is_exactly_the_square_root_of_ten_in_amplitude():
    """eq:dobraVol derives this one exactly: t\' = sqrt(10) . t."""
    assert music.db_to_amp(10) == pytest.approx(np.sqrt(10))
    assert music.amp_to_db(np.sqrt(10)) == pytest.approx(10)


@pytest.mark.parametrize("gain, approximate_decibels", [
    (np.sqrt(2), 3),        # eq:potVol: doubling the power is *about* 3 dB
    (2.0, 6),
    (0.5, -6),
])
def test_the_articles_round_decibel_figures_are_the_approximations_it_says(
        gain, approximate_decibels):
    """eq:ampVol and eq:potVol give 3 dB with an approximately sign.

    10*log10(2) is 3.0103, not 3, so a gain of exactly 3 dB is not exactly
    sqrt(2). The article writes these as approximations and the conversions
    are exact, which is the right way round: this pins the gap rather than
    letting either side drift into the other\'s rounding.
    """
    exact = music.amp_to_db(gain)
    assert exact == pytest.approx(approximate_decibels, abs=0.021)
    assert exact != approximate_decibels
    assert music.db_to_amp(exact) == pytest.approx(gain)


def test_ten_decibels_multiplies_the_power_by_ten():
    """The statement eq:dobraVol makes, on a rendered sound."""
    tone = music.note(freq=440, duration=0.1, sample_rate=SAMPLE_RATE)
    louder = tone * music.db_to_amp(10)
    assert np.mean(louder ** 2) == pytest.approx(10 * np.mean(tone ** 2))


# --------------------------------------------------------------------------
# eq:fDoppler -- a moving source
# --------------------------------------------------------------------------

def test_the_doppler_shift_is_the_ratio_equation_fdoppler_gives():
    """f = ((s_sound + s_r) / (s_sound + s_s)) * f_0, with the receiver still.

    The listener does not move, so s_r is zero and the shift is
    s_sound / (s_sound + s_s): a source approaching at s_s < 0 raises the
    pitch, one receding lowers it, and the two are not symmetric.
    """
    air_temp = 20
    speed_of_sound = 331.3 + .606 * air_temp        # the article's v_sound

    duration, freq = 0.4, 1000.0
    stereo = music.note_with_doppler(
        freq=freq, duration=duration, x=(-10, 10), y=(0.01, 0.01),
        stereo=True, air_temp=air_temp, sample_rate=SAMPLE_RATE)

    # The source crosses from far left to far right at a constant rate, so
    # its speed along the line to the listener flips sign at the crossing.
    left = np.asarray(stereo)[0]
    first, last = left[:len(left) // 4], left[-len(left) // 4:]

    def dominant(samples):
        spectrum = np.abs(np.fft.rfft(samples * np.hanning(len(samples))))
        return float(np.fft.rfftfreq(
            len(samples), 1 / SAMPLE_RATE)[np.argmax(spectrum)])

    approaching, receding = dominant(first), dominant(last)
    assert approaching > freq > receding

    # The magnitudes follow the equation, given the source's own speed.
    source_speed = 20 / duration                      # metres per second
    predicted_high = speed_of_sound / (speed_of_sound - source_speed) * freq
    predicted_low = speed_of_sound / (speed_of_sound + source_speed) * freq
    assert approaching == pytest.approx(predicted_high, rel=0.05)
    assert receding == pytest.approx(predicted_low, rel=0.05)


# --------------------------------------------------------------------------
# eq:micro -- tuning, from the companion paper on notes in music
# --------------------------------------------------------------------------

@pytest.mark.parametrize("semitones", [0, 1, 4, 7, 12, -12, 19])
def test_a_pitch_is_the_power_of_two_equation_micro_gives(semitones):
    """f_i = f * 2 ** (s_i / eta), with eta = 12 steps to the octave.

    `notesInMusic.tex` states this while introducing microtonal tunings,
    where eta is the number of steps the octave is divided into. The
    package divides it into twelve everywhere, which is that equation with
    eta fixed.
    """
    eta, reference = 12, 220.0
    expected = reference * 2 ** (semitones / eta)

    assert music.pitch_to_freq(start_freq=reference,
                               semitones=(semitones,)) == \
        pytest.approx([expected])
    assert music.midi_to_hz_interval(semitones) == pytest.approx(
        2 ** (semitones / eta))


def test_midi_and_hertz_are_each_other_s_inverse_under_that_equation():
    """69 is a-440 in MIDI, and eq:micro fixes everything either side."""
    assert music.midi_to_hz(69) == pytest.approx(440.0)
    assert music.hz_to_midi(440.0) == pytest.approx(69.0)
    for midi in (21, 60, 69, 108):
        assert music.hz_to_midi(music.midi_to_hz(midi)) == pytest.approx(midi)
        # And the step to the next semitone is the twelfth root of two.
        assert music.midi_to_hz(midi + 1) / music.midi_to_hz(midi) == \
            pytest.approx(2 ** (1 / 12))


def test_a_change_of_tuning_rescales_the_step_count_as_equation_micro_says():
    """s' = s * eta' / eta: the same pitch, counted in a finer division.

    The package has no eta but 12, so this checks the equation holds of
    the frequencies rather than of an API it does not have -- 7 steps of
    12 to the octave is 14 steps of 24, and both must land on one pitch.
    """
    reference = 220.0
    for steps, eta, finer_eta in ((7, 12, 24), (4, 12, 36), (1, 12, 48)):
        coarse = reference * 2 ** (steps / eta)
        finer_steps = steps * finer_eta / eta
        assert reference * 2 ** (finer_steps / finer_eta) == \
            pytest.approx(coarse)
        assert music.pitch_to_freq(start_freq=reference,
                                   semitones=(steps,)) == \
            pytest.approx([coarse])


# --------------------------------------------------------------------------
# eq:dur, eq:notaBasica, eq:lut -- the note, and how long it is
# --------------------------------------------------------------------------

@pytest.mark.parametrize("duration, expected", [
    (0.1, 4410), (0.25, 11025), (1.0, 44100), (0.333, 14685),
    # The floor of the product, not of its binary rounding: 0.35 * 44100
    # is 15434.999999999998 in floating point, and int() of that made
    # these a sample short.
    (0.35, 15435), (0.7, 30870), (1.15, 50715), (2.01, 88641),
    # And the floor, where a rounding would give 44,100.
    (0.99999, 44099),
])
def test_a_sound_lasts_the_samples_equation_dur_counts(duration, expected):
    """Lambda = floor(Delta * f_s), the floor and not a rounding."""
    assert len(music.note(duration=duration,
                          sample_rate=SAMPLE_RATE)) == expected
    assert len(music.silence(duration=duration,
                             sample_rate=SAMPLE_RATE)) == expected


def _takes_a_duration_and_a_count(name):
    parameters = inspect.signature(getattr(music, name)).parameters
    return {"duration", "number_of_samples"} <= set(parameters)


DURATIONS_AND_COUNTS = sorted(
    name for name in ZERO_ARG_EXPORTS if _takes_a_duration_and_a_count(name))


def test_the_sweep_finds_the_routines_that_take_a_duration():
    assert len(DURATIONS_AND_COUNTS) >= 25
    assert {"note", "noise", "tremolo", "binaural_beats",
            "adsr_stereo"} <= set(DURATIONS_AND_COUNTS)


@pytest.mark.parametrize("name", DURATIONS_AND_COUNTS)
def test_every_routine_counts_a_duration_as_equation_dur_does(name):
    """0.35 s is 15,435 samples at 44.1 kHz, whichever routine is asked.

    Each one renders the same sound for the duration as for the count of
    samples eq:dur gives it -- a count the product's binary rounding,
    15434.999999999998, used to take one sample from.
    """
    function = getattr(music, name)
    np.random.seed(0)
    timed = function(duration=0.35, sample_rate=SAMPLE_RATE)
    np.random.seed(0)
    counted = function(number_of_samples=15435, sample_rate=SAMPLE_RATE)
    np.testing.assert_array_equal(timed, counted)


@pytest.mark.parametrize("freq", [110.0, 220.0, 443.7])
def test_the_note_is_the_lookup_equation_lut_writes(freq):
    """gamma_i = floor(i * f * Lambda_table / f_s), read modulo the table.

    eq:notaBasica states the note as a period repeated; eq:lut is how that
    is done with a table of a fixed size, which is what the package does.
    """
    duration = 0.05
    table = music.WAVEFORM_TRIANGULAR
    produced = music.note(freq=freq, duration=duration, waveform_table=table,
                          sample_rate=SAMPLE_RATE)

    count = int(np.floor(duration * SAMPLE_RATE))
    index = np.arange(count)
    table_length = len(table)
    gamma = np.floor(
        index * freq * table_length / SAMPLE_RATE).astype(np.int64)
    assert np.array_equal(produced, np.asarray(table)[gamma % table_length])


# --------------------------------------------------------------------------
# eq:distOuvidos, eq:dti, eq:dii, eq:angulo -- the geometric localization
# --------------------------------------------------------------------------

def test_localize_delays_and_attenuates_by_the_geometry_the_article_gives():
    """d, d', ITD and IID, straight from the figure the article draws.

    d = sqrt((x - zeta/2) ** 2 + y ** 2) is the near ear and d' the far one
    (eq:distOuvidos); ITD is their difference over the speed of sound
    (eq:dti); IID as a multiplier is d / d' (eq:dii, as eq:locImpl applies
    it).
    """
    x, y, zeta, air_temp = 2.0, 1.0, 0.215, 20
    speed = 331.3 + .606 * air_temp

    near = np.sqrt((x - zeta / 2) ** 2 + y ** 2)          # eq:distOuvidos
    far = np.sqrt((x + zeta / 2) ** 2 + y ** 2)
    itd = (far - near) / speed                            # eq:dti
    iid = near / far                                      # eq:dii
    expected_delay = int(itd * SAMPLE_RATE)               # eq:locImpl

    tone = music.note(freq=440, duration=0.1, sample_rate=SAMPLE_RATE)
    left, right = music.localize(sonic_vector=tone, x=x, y=y, zeta=zeta,
                                 air_temp=air_temp, sample_rate=SAMPLE_RATE)

    # The near ear carries the sound unattenuated and unmoved.
    assert np.array_equal(right[:len(tone)], tone)
    # The far one is quieter by the ratio, and later by the delay.
    delayed = left[expected_delay:expected_delay + len(tone)]
    assert np.allclose(delayed, tone * iid, atol=1e-12)
    assert np.allclose(left[:expected_delay], 0)


def test_the_azimuth_is_the_arctangent_equation_angulo_gives():
    """theta = arctan(y, x), measured from the axis through the ears.

    A source on the median plane is equidistant from both ears, so the two
    channels come out identical; one on the ear axis is as far to a side as
    the model goes. This is the convention that makes theta = 90 and
    theta = -90 the same sound, which is the cone of confusion the article
    names and the HRTF gap this package documents.
    """
    tone = music.note(freq=440, duration=0.05, sample_rate=SAMPLE_RATE)

    # x = 0 puts the source straight ahead: arctan(y, 0) is a right angle.
    ahead = music.localize(sonic_vector=tone, x=0.0, y=1.0,
                           sample_rate=SAMPLE_RATE)
    assert np.array_equal(ahead[0], ahead[1])

    # And behind, arctan(-y, 0), renders the same two channels.
    behind = music.localize(sonic_vector=tone, x=0.0, y=-1.0,
                            sample_rate=SAMPLE_RATE)
    assert np.array_equal(behind[0], behind[1])


# --------------------------------------------------------------------------
# eq:conv and eq:diferencas -- the two filters
# --------------------------------------------------------------------------

def test_fir_is_the_convolution_equation_conv_writes():
    """t'_i = sum_j h_j * t_(i-j), of length Lambda_t + Lambda_h - 1."""
    signal = music.note(freq=330, duration=0.02, sample_rate=SAMPLE_RATE)
    kernel = np.array([1.0, 0.5, -0.25, 0.125])

    produced = music.fir(samples=kernel, sonic_vector=signal, freq=False,
                         max_freq=False)
    expected = np.convolve(signal, kernel)

    assert len(produced) == len(signal) + len(kernel) - 1
    assert np.allclose(produced, expected, atol=1e-12)


def test_iir_is_the_difference_equation_diferencas_writes():
    """t'_i = (sum_j a_j t_(i-j) + sum_k b_k t'_(i-k)) / b_0."""
    signal = music.note(freq=330, duration=0.01, sample_rate=SAMPLE_RATE)
    a = np.array([0.6, 0.3])
    b = np.array([1.0, -0.4])

    produced = music.iir(sonic_vector=signal, a=a, b=b)

    expected = np.zeros(len(signal))
    for i in range(len(signal)):
        feedforward = sum(a[j] * signal[i - j]
                          for j in range(min(len(a), i + 1)))
        feedback = sum(b[k] * expected[i - k]
                       for k in range(1, min(len(b), i + 1)))
        expected[i] = (feedforward + feedback) / b[0]

    assert np.allclose(produced, expected, atol=1e-12)


# --------------------------------------------------------------------------
# eq:mixagem and eq:concatenacao -- putting sounds together
# --------------------------------------------------------------------------

def test_mixing_is_the_sample_by_sample_sum_equation_mixagem_writes():
    """t_i = sum_k t_(k,i), and nothing else."""
    first = music.note(freq=220, duration=0.05, sample_rate=SAMPLE_RATE)
    second = music.note(freq=330, duration=0.05, sample_rate=SAMPLE_RATE)
    third = music.note(freq=440, duration=0.05, sample_rate=SAMPLE_RATE)

    assert np.allclose(music.mix(first, second), first + second)
    assert np.allclose(music.mix_many([first, second, third]),
                       first + second + third)


def test_concatenation_lays_the_sounds_end_to_end_as_equation_concatenacao():
    """Sound l starts where the sum of the lengths before it ends.

    The article finds l, the smallest with Lambda_l > i - sum_(j < l)
    Lambda_j, and writes t_(l,i): another sample of that sound, or one past
    its end. What is meant is the sample that difference counts to. See
    DISCREPANCIES.md.
    """
    parts = [music.note(freq=f, duration=d, sample_rate=SAMPLE_RATE)
             for f, d in ((220, 0.03), (330, 0.05), (440, 0.02))]
    joined = music.horizontal_stack(*parts)

    assert len(joined) == sum(len(part) for part in parts)
    start = 0
    for part in parts:
        assert np.array_equal(joined[start:start + len(part)], part)
        start += len(part)

    lengths = [len(part) for part in parts]
    before = [sum(lengths[:k]) for k in range(len(parts))]
    for i in range(0, len(joined), 97):
        sound = min(k for k in range(len(parts))
                    if lengths[k] > i - before[k])
        assert joined[i] == parts[sound][i - before[sound]]
    assert sound == 2 and i >= lengths[sound]       # t_(l,i) does not exist


# --------------------------------------------------------------------------
# eq:reconsCompleta -- rebuilding a real signal from half its spectrum
# --------------------------------------------------------------------------

def test_a_real_signal_is_the_cosine_sum_equation_reconscompleta_writes():
    """t_i from half a spectrum, as `spectra.tex` derives it.

    A real signal needs only the coefficients up to the Nyquist bin,
    because the rest are their conjugates. `noise` builds exactly such a
    half spectrum and inverts it, and this is the check that its conjugate
    handling is right -- the MASS reference built the same array with a
    real dtype, silently discarding the imaginary part of every coefficient
    it set.

    Three departures from the equation as it is typeset, each established
    below by reconstructing a known spectrum:

    * The phase is ``+arctan(b_k, a_k)``, not ``-``. The line above it in
      `spectra.tex` gives the sum as ``a_k cos(w_k i) - b_k sin(w_k i)``,
      and ``a cos(x) - b sin(x)`` is ``R cos(x + arctan2(b, a))``: matching
      ``R cos(phi) = a`` and ``R sin(phi) = b`` fixes the sign.
    * The Nyquist term is ``a_(L/2) cos(pi i) / L``, not the constant
      ``a_(L/2) / L``. That coefficient stands for the alternating sequence
      at half the sample rate, so it changes sign every sample.
    * The sum runs to ``ceil(L/2) - 1``, not to the ``ceil(L/2) - 2`` that
      ``coefsPareados`` counts: every coefficient between a_0 and the
      Nyquist one has a conjugate, and the last of them is one more.

    With the three, the reconstruction is exact to 6e-15; with the Nyquist
    term as typeset it is out by 4e-3 on the spectrum used here, and with
    the sum as typeset by 2e-3.
    """
    length = 512
    rng = np.random.default_rng(0)
    coefficients = np.zeros(length, dtype=complex)
    coefficients[:length // 2] = rng.uniform(0, 1, length // 2) * np.exp(
        1j * rng.uniform(0, 2 * np.pi, length // 2))
    # a_0 and the Nyquist coefficient are real, which is what writing them
    # as a_0 and a_(Lambda/2) rather than as moduli means.
    coefficients[0] = coefficients[0].real
    coefficients[length // 2] = 1.0
    coefficients[length // 2 + 1:] = np.conj(
        coefficients[1:length // 2][::-1])

    inverted = np.fft.ifft(coefficients)
    assert np.allclose(inverted.imag, 0, atol=1e-12)   # it is real

    a, b = coefficients.real, coefficients.imag
    index = np.arange(length)
    omega = 2 * np.pi * np.arange(length) / length

    def partials(top):
        return (2 / length) * sum(
            np.sqrt(a[k] ** 2 + b[k] ** 2)
            * np.cos(omega[k] * index + np.arctan2(b[k], a[k]))
            for k in range(1, top + 1))

    paired = int(np.ceil(length / 2)) - 1
    ends = a[0] / length + a[length // 2] * np.cos(np.pi * index) / length
    assert np.allclose(inverted.real, ends + partials(paired), atol=1e-12)

    printed_top = int(np.ceil(length / 2)) - 2
    assert not np.allclose(inverted.real, ends + partials(printed_top),
                           atol=1e-6), (
        "the sum as typeset now reconstructs the signal, so this test's "
        "note about where it stops is out of date")

    as_typeset = (a[0] / length
                  + a[length // 2] / length * (1 - length % 2)
                  + partials(paired))
    assert not np.allclose(inverted.real, as_typeset, atol=1e-6), (
        "the equation as typeset now reconstructs the signal, so this "
        "test's note about the Nyquist term is out of date")


@pytest.mark.parametrize("length", [8, 9, 512, 513])
def test_the_spectrum_of_a_noise_is_paired_as_the_supplement_says(length):
    """`spectra.tex`'s statements on real signals, on one `noise` renders.

    `noise` writes the coefficients below the Nyquist frequency and leaves
    the rest to be their conjugates, so each of these is something it
    relies on: the sum that gives the samples back (eq:recomposicaoFourier),
    its real form (eq:moduloEfase), and the pairs of coefficients, which
    share a frequency (eq:equivalenciasFreqs) and are conjugate
    (eq:equavalenciasTermos), so of one modulus (eq:equivalenciasModulos)
    and of opposite phases (eq:equivalenciasFases).

    Two of them carry the errors of eq:reconsCompleta, which is built on
    them: eq:moduloEfase subtracts the phase it should add, and
    eq:coefsPareados counts one pair too few. See DISCREPANCIES.md.
    """
    samples = music.noise("pink", number_of_samples=length, seed=3,
                          sample_rate=SAMPLE_RATE)
    coefficients = np.fft.fft(samples)
    index = np.arange(length)
    omega = 2 * np.pi * index / length
    turns = np.outer(index, omega)              # w_k i, a row for each i

    recomposed = (np.exp(1j * turns) * coefficients).sum(axis=1) / length
    assert np.allclose(recomposed, samples, atol=1e-12)

    a, b = coefficients.real, coefficients.imag
    modulus, phase = np.hypot(a, b), np.arctan2(b, a)
    by_parts = (a * np.cos(turns) - b * np.sin(turns)).sum(axis=1) / length
    assert np.allclose(by_parts, samples, atol=1e-12)
    by_modulus = (modulus * np.cos(turns + phase)).sum(axis=1) / length
    assert np.allclose(by_modulus, samples, atol=1e-12)
    typeset = (modulus * np.cos(turns - phase)).sum(axis=1) / length
    assert not np.allclose(typeset, samples, atol=1e-3)

    pairs = [k for k in range(1, length) if k < length - k]
    assert len(pairs) == math.ceil(length / 2) - 1
    for k in pairs:
        mirror = length - k
        assert np.allclose(np.exp(1j * omega[k] * index),
                           np.exp(-1j * omega[mirror] * index))
        assert a[k] == pytest.approx(a[mirror], abs=1e-12)
        assert b[k] == pytest.approx(-b[mirror], abs=1e-12)
        assert modulus[k] == pytest.approx(modulus[mirror], abs=1e-12)
        if modulus[k] > 1e-6:       # a phase of rounding error has no sign
            assert phase[k] == pytest.approx(-phase[mirror], abs=1e-6)


def test_noise_comes_back_real_because_its_spectrum_is_conjugate_symmetric():
    """The consequence of eq:reconsCompleta, on the routine that uses it."""
    np.random.seed(0)
    samples = music.noise(noise_type="pink", duration=0.1,
                          sample_rate=SAMPLE_RATE)
    assert np.isrealobj(samples)
    assert np.isfinite(samples).all()

    spectrum = np.fft.fft(samples)
    upper = spectrum[1:len(spectrum) // 2]
    lower = spectrum[len(spectrum) // 2 + 1:][::-1]
    assert np.allclose(upper, np.conj(lower), atol=1e-9)


# --------------------------------------------------------------------------
# eq:groups -- the axioms the permutation structures are built on
# --------------------------------------------------------------------------

@pytest.mark.parametrize("family", ["rotations", "mirrors", "dihedral"])
def test_the_permutation_structures_satisfy_the_axioms_of_equation_groups(
        family):
    """Closure, associativity, an identity, and an inverse for each element.

    `notesInMusic.tex` states these while introducing the cyclic and
    dihedral structures the package generates. `rotations` is the cyclic
    group and `dihedral` the one it sits inside; `mirrors` is the coset of
    reflections, which is closed only under composition with itself into
    the rotations, so this checks it as a subset of the dihedral group
    rather than as a group of its own.
    """
    from sympy.combinatorics import Permutation

    structures = music.InterestingPermutations(nelements=4)
    elements = list(getattr(structures, family))
    assert elements

    identity = Permutation(list(range(4)))
    whole = set(structures.dihedral) | {identity}

    for first in elements:
        for second in elements:
            assert first * second in whole              # closure
        # an inverse, inside the same closed set
        assert first ** -1 in whole
        assert first * (first ** -1) == identity

    for a in elements[:3]:
        for b in elements[:3]:
            for c in elements[:3]:
                assert (a * b) * c == a * (b * c)       # associativity


def test_the_rotations_are_a_group_in_their_own_right():
    """The cyclic group closes on itself, which the reflections do not."""
    structures = music.InterestingPermutations(nelements=4)
    rotations = set(structures.rotations)
    for first in rotations:
        for second in rotations:
            assert first * second in rotations


# --------------------------------------------------------------------------
# eq:notaBasicaTimbre -- a note of any timbre is one period repeated
# --------------------------------------------------------------------------

@pytest.mark.parametrize("table", ["sine", "square", "triangle", "sawtooth"])
def test_a_note_of_any_timbre_is_one_period_repeated(table):
    """t_i = l_(i % (f_s / f)): the period is the timbre, and it repeats.

    eq:notaBasica writes the note for the primary waveforms; this one says
    the same of an arbitrary period `l`. The package reaches that through
    the lookup of eq:lut, so the repetition is what to check rather than
    the indexing: t_i = t_(i + lambda), which is eq:periodicidade.
    """
    freq, duration = 441.0, 0.1        # 441 Hz divides 44100 exactly
    produced = music.note(freq=freq, duration=duration,
                          waveform_table=music.waveform_table(table),
                          sample_rate=SAMPLE_RATE)

    period = int(SAMPLE_RATE / freq)
    whole_periods = len(produced) // period
    assert whole_periods > 1
    first = produced[:period]
    for k in range(1, whole_periods):
        assert np.array_equal(produced[k * period:(k + 1) * period], first)


def test_a_sampled_period_sounds_as_equation_sampleandoformadeonda_says():
    """eq:sampleandoFormaDeOnda, t_i = r_(i % lambda): any period will do.

    One cut from a recording comes out sample for sample at the frequency
    that has as many samples to a period, f_s / lambda. eq:periodoUnico is
    what is repeated: the note's first lambda samples.
    """
    period = np.random.default_rng(0).uniform(-1, 1, 100)
    produced = music.note(freq=SAMPLE_RATE / 100, duration=0.1,
                          waveform_table=period, sample_rate=SAMPLE_RATE)
    index = np.arange(len(produced))
    assert np.array_equal(produced, period[index % 100])


# --------------------------------------------------------------------------
# eq:sinusoid, eq:triangular, eq:sawTooth, eq:square -- the four waveforms
# --------------------------------------------------------------------------

PERIODS = [4, 99, 100, 16384]


@pytest.mark.parametrize("period", PERIODS)
def test_the_sine_and_the_triangle_are_the_waveforms_the_article_writes(
        period):
    """eq:sinusoid and eq:triangular, over three periods of each."""
    index = np.arange(3 * period)
    sine = np.sin(2 * np.pi * index / period)
    triangle = 1 - np.abs(2 - 4 * (index % period) / period)
    for kind, expected in (("sine", sine), ("triangle", triangle)):
        table = music.waveform_table(kind, period)
        assert np.allclose(np.tile(table, 3), expected, atol=1e-13)


@pytest.mark.parametrize("period", PERIODS)
def test_the_sawtooth_is_equation_sawtooth_without_its_last_sample(period):
    """eq:sawTooth counts ``i % (lambda + 1)``, so that the ramp ends on 1.

    That is lambda + 1 samples to a period of lambda: repeated, it falls
    behind the note eq:periodicidade describes by a sample every period.
    The package's table is the same ramp without the last sample, so it
    ends one step short of 1 and tiles. See DISCREPANCIES.md.
    """
    index = np.arange(2 * (period + 1))
    typeset = 2 * (index % (period + 1)) / period - 1
    assert typeset[period] == 1
    assert np.array_equal(typeset[period + 1:], typeset[:period + 1])

    table = music.waveform_table("sawtooth", period)
    assert np.allclose(table, typeset[:period], atol=1e-13)
    assert 1 - table[-1] == pytest.approx(2 / period)


@pytest.mark.parametrize("period", PERIODS)
def test_the_square_is_equation_square_upside_down(period):
    """eq:square is 1 for the first half of its period, then -1.

    The package's table is -1 first, as the MASS code's is, to the sample:
    `Q` in RECONCILIATION.md. See DISCREPANCIES.md.
    """
    index = np.arange(period)
    typeset = np.where(index % period < period / 2, 1, -1)
    assert np.array_equal(music.waveform_table("square", period), -typeset)


# --------------------------------------------------------------------------
# eq:freqLinear and eq:freqExponencial -- a pitch that moves along the note
# --------------------------------------------------------------------------

def test_a_linear_glissando_is_the_lookup_equation_freqlinear_feeds():
    """f_i = f_0 + (f_end - f_0) i / (Lambda - 1).

    eq:indiceLinear sums the steps through the table that those
    frequencies take, and eq:serieAmostralLin reads it there.
    """
    produced = music.note_with_glissando(
        start_freq=220, end_freq=880, duration=0.3, method="linear",
        waveform_table=music.WAVEFORM_TRIANGULAR, sample_rate=SAMPLE_RATE)
    index = np.arange(len(produced))
    frequencies = 220 + (880 - 220) * index / (len(produced) - 1)
    assert np.array_equal(
        produced, _looked_up(frequencies, music.WAVEFORM_TRIANGULAR))


def test_a_glissando_is_the_lookup_equation_freqexponencial_feeds():
    """f_i = f_0 (f_end / f_0) ** (i / (Lambda - 1)).

    With eq:indiceExponencial and eq:serieAmostralLog, which sum and read
    as the linear ones do.
    """
    produced = music.note_with_glissando(
        start_freq=220, end_freq=880, duration=0.3,
        waveform_table=music.WAVEFORM_TRIANGULAR, sample_rate=SAMPLE_RATE)
    index = np.arange(len(produced))
    frequencies = 220 * (880 / 220) ** (index / (len(produced) - 1))
    assert np.array_equal(
        produced, _looked_up(frequencies, music.WAVEFORM_TRIANGULAR))


# --------------------------------------------------------------------------
# eq:seqAmp, eq:transAmp, eq:seqAmpDB, eq:seqAmpLin -- a level that moves
# --------------------------------------------------------------------------

@pytest.mark.parametrize("alpha", [0.5, 1, 2])
def test_a_transition_of_loudness_is_the_power_equation_seqamp_writes(alpha):
    """a_i = a_end ** ((i / (Lambda - 1)) ** alpha), starting from a_0 = 1.

    eq:transAmp multiplies the sound by it, and eq:seqAmpDB writes the
    same product with the end given in decibels, which `loud` takes.
    """
    tone = music.note(freq=440, duration=0.05, sample_rate=SAMPLE_RATE)
    decibels = -20
    last = 10 ** (decibels / 20)
    progress = (np.arange(len(tone)) / (len(tone) - 1)) ** alpha
    produced = music.loud(trans_dev=decibels, alpha=alpha, sonic_vector=tone)
    assert np.allclose(produced, tone * last ** progress, atol=1e-14)
    assert np.allclose(produced, tone * 10 ** (decibels / 20 * progress),
                       atol=1e-14)


def test_a_linear_transition_is_the_line_equation_seqamplin_writes():
    """a_i = a_0 + (a_end - a_0) i / (Lambda - 1), here from 1 to 0.25."""
    envelope = music.loud(trans_dev=0.25, method="linear",
                          number_of_samples=1000)
    index = np.arange(1000)
    assert np.allclose(envelope, 1 + (0.25 - 1) * index / 999, atol=1e-14)


# --------------------------------------------------------------------------
# eq:vbrF and eq:trA -- the vibrato and the tremolo
# --------------------------------------------------------------------------

@pytest.mark.parametrize("shape", ["sine", "square"])
def test_a_vibrato_is_the_lookup_equation_vbrf_feeds(shape):
    """f_i = f ((f + mu) / f) ** t'_i = f 2 ** (t'_i nu / 12).

    t'_i is the pattern eq:vbrGamma and eq:vbrAux read from its own table,
    and the note is read where the frequencies accumulate, by eq:vbrGamma2
    and eq:vbrT. The article gives the depth both ways, mu in Hertz above
    the note and nu in semitones; `max_pitch_dev` is nu.
    """
    freq, semitones = 440, 3
    pattern_table = music.waveform_table(shape)
    produced = music.note_with_vibrato(
        freq=freq, duration=0.3, vibrato_freq=6, max_pitch_dev=semitones,
        waveform_table=music.WAVEFORM_TRIANGULAR,
        vibrato_waveform_table=pattern_table, sample_rate=SAMPLE_RATE)

    pattern = _oscillation(6, len(produced), pattern_table)
    frequencies = freq * 2 ** (pattern * semitones / 12)
    hertz = freq * 2 ** (semitones / 12) - freq
    assert np.allclose(frequencies, freq * ((freq + hertz) / freq) ** pattern)
    assert np.array_equal(
        produced, _looked_up(frequencies, music.WAVEFORM_TRIANGULAR))


def test_a_tremolo_is_the_gain_equation_tra_writes():
    """a_i = 10 ** (t'_i V_dB / 20) = a_max ** t'_i, and eq:trT is t_i a_i."""
    tone = music.note(freq=440, duration=0.3, sample_rate=SAMPLE_RATE)
    pattern = _oscillation(6, len(tone), music.WAVEFORM_SINE)
    envelope = music.tremolo(tremolo_freq=6, max_db_dev=12,
                             number_of_samples=len(tone))
    assert np.allclose(envelope, 10 ** (pattern * 12 / 20), atol=1e-14)
    assert np.allclose(envelope, music.db_to_amp(12) ** pattern, atol=1e-12)
    assert np.array_equal(
        music.tremolo(tremolo_freq=6, max_db_dev=12, sonic_vector=tone),
        tone * envelope)


# --------------------------------------------------------------------------
# eq:adsr and eq:adsrApl -- the envelope, and applying it
# --------------------------------------------------------------------------

def test_the_adsr_envelope_is_the_four_pieces_equation_adsr_writes():
    """Attack, decay, sustain and release, each its own expression.

    The article gives an exponential and a linear form for each sloped
    piece; the package's `transition="exp"` is the first of them, rising
    from xi to 1, falling to a_S, holding, and falling from a_S to xi.

    `to_zero_ms=0` because eq:adsr has no linear approach to zero: it starts
    at xi and ends at xi, and the straight millisecond the package puts at
    each end to reach silence is the package's own, not the article's.
    """
    duration, attack, decay, release = 1.0, 100.0, 100.0, 200.0
    sustain_db, db_dev = -6.0, -80.0
    envelope = music.adsr(duration=duration,
                          attack_ms=attack, decay_ms=decay,
                          sustain_level=sustain_db,
                          release_ms=release, transition="exp",
                          db_dev=db_dev, to_zero_ms=0, sample_rate=SAMPLE_RATE)

    lambda_a = int(attack * SAMPLE_RATE * 0.001)
    lambda_d = int(decay * SAMPLE_RATE * 0.001)
    lambda_r = int(release * SAMPLE_RATE * 0.001)
    xi = 10 ** (db_dev / 20)
    a_s = 10 ** (sustain_db / 20)

    i = np.arange(lambda_a)
    attack_expected = xi * (1 / xi) ** (i / (lambda_a - 1))
    assert np.allclose(envelope[:lambda_a], attack_expected)
    assert envelope[0] == pytest.approx(xi)
    assert envelope[lambda_a - 1] == pytest.approx(1.0)

    j = np.arange(lambda_d)
    decay_expected = a_s ** (j / (lambda_d - 1))
    assert np.allclose(envelope[lambda_a:lambda_a + lambda_d],
                       decay_expected)

    sustain = envelope[lambda_a + lambda_d:len(envelope) - lambda_r]
    assert np.allclose(sustain, a_s)

    # The release is where the three sources part company. eq:adsr writes
    # a_S (xi / a_S) ** t, which lands on xi; the package multiplies a fade
    # by a_S and so lands on xi * a_S, and the MASS reference does exactly
    # the same. Package and reference agree to the sample; both differ from
    # the article. See DISCREPANCIES.md -- this is the author's to settle,
    # not something to change under a sample-exact register row.
    k = np.arange(lambda_r)
    as_the_article_writes_it = a_s * (xi / a_s) ** (k / (lambda_r - 1))
    as_implemented = a_s * xi ** (k / (lambda_r - 1))
    release = envelope[len(envelope) - lambda_r:]

    assert np.allclose(release, as_implemented)
    assert not np.allclose(release, as_the_article_writes_it)
    assert release[0] == pytest.approx(a_s)
    assert release[-1] == pytest.approx(xi * a_s)
    # They part by exactly the sustain level, which is what multiplying by
    # a_S rather than interpolating to xi costs: 6 dB here, and growing
    # with any deeper sustain.
    largest_gap = np.max(np.abs(
        20 * np.log10(release / as_the_article_writes_it)))
    assert largest_gap == pytest.approx(-sustain_db, abs=1e-6)


@pytest.mark.parametrize("sustain_db", [-6.0, -20.0])
def test_the_linear_adsr_is_the_other_form_equation_adsr_gives(sustain_db):
    """i / (Lambda_A - 1), 1 - (1 - a_S) i / (Lambda_D - 1), a_S, and
    a_S - a_S i / (Lambda_R - 1).

    The decay used to take the sustain's decibels for the amplitude to end
    on, as the MASS reference does: to -6 dB it fell to -6. The article's
    attack runs to i = Lambda_A, one past its end, where it would be over 1.
    """
    envelope = music.adsr(duration=1, attack_ms=100, decay_ms=50,
                          sustain_level=sustain_db, release_ms=200,
                          transition="linear", sample_rate=SAMPLE_RATE)
    lambda_a, lambda_d, lambda_r = 4410, 2205, 8820
    a_s = 10 ** (sustain_db / 20)
    expected = np.concatenate([
        np.arange(lambda_a) / (lambda_a - 1),
        1 - (1 - a_s) * np.arange(lambda_d) / (lambda_d - 1),
        np.full(SAMPLE_RATE - lambda_a - lambda_d - lambda_r, a_s),
        a_s - a_s * np.arange(lambda_r) / (lambda_r - 1)])
    assert np.allclose(envelope, expected, atol=1e-14)
    assert envelope.min() == 0 and envelope.max() == 1


def test_each_stage_bends_by_its_own_alpha_as_the_adsr_docstring_writes():
    """The article's eq:adsr has no alpha; the docstring states where it
    goes, and that is checked here rather than trusted.

    The attack bends what remains of it, xi ** ((1 - i / (L_A - 1)) **
    alpha_A), which is the article's xi * (1 / xi) ** (i / (L_A - 1)) at
    an alpha of one and not its exponent bent; the decay and the release
    bend what has passed.
    """
    envelope = music.adsr(duration=1, attack_ms=100, decay_ms=100,
                          release_ms=200, sustain_level=-6,
                          alpha=(2.5, 0.5, 3), db_dev=-60, to_zero_ms=0,
                          sample_rate=SAMPLE_RATE)
    attack, decay, release = 4410, 4410, 8820
    xi, a_s = 10 ** (-60 / 20), 10 ** (-6 / 20)
    i, k, r = np.arange(attack), np.arange(decay), np.arange(release)
    assert np.allclose(envelope[:attack],
                       xi ** ((1 - i / (attack - 1)) ** 2.5))
    assert np.allclose(envelope[attack:attack + decay],
                       a_s ** ((k / (decay - 1)) ** 0.5))
    assert np.allclose(envelope[attack + decay:-release], a_s)
    assert np.allclose(envelope[-release:],
                       a_s * xi ** ((r / (release - 1)) ** 3))
    # Not the article's attack with its exponent bent instead.
    assert not np.allclose(envelope[:attack],
                           xi * (1 / xi) ** ((i / (attack - 1)) ** 2.5))


def test_applying_the_envelope_is_the_product_equation_adsrapl_writes():
    """t_i^ADSR = t_i . a_i, sample by sample and nothing else."""
    tone = music.note(freq=440, duration=0.5, sample_rate=SAMPLE_RATE)
    envelope = music.adsr(duration=0.5, sample_rate=SAMPLE_RATE)
    applied = music.adsr(sonic_vector=tone, sample_rate=SAMPLE_RATE)
    assert np.allclose(applied, tone * envelope)


# --------------------------------------------------------------------------
# eq:p1rev, eq:p2rev, eq:rev -- the two periods of the reverberation
# --------------------------------------------------------------------------

def test_the_reverberation_is_the_two_periods_equations_p1rev_and_p2rev():
    """Sparse reincidences, then noise, both under one decay curve.

    eq:p1rev makes the first period a train of impulses whose probability
    grows as (i/Lambda_1)**2; eq:p2rev fills the second with noise; both
    are scaled by 10 ** (V_dB/20 . i/(Lambda_R - 1)), and eq:rev joins them
    at Lambda_1.

    As typeset, nothing brings back the sound itself, whose probability is
    (0 / Lambda_1) ** 2, and eq:rev leaves out the last sample of each
    period. See DISCREPANCIES.md.
    """
    duration, first_phase, decay = 0.4, 0.1, -50.0
    lambda_r = int(duration * SAMPLE_RATE)
    lambda_1 = int(first_phase * SAMPLE_RATE)

    np.random.seed(0)
    impulse = music.reverb(duration=duration,
                           first_phase_duration=first_phase, decay=decay,
                           sample_rate=SAMPLE_RATE)
    assert len(impulse) == lambda_r

    i = np.arange(lambda_r)
    envelope = 10. ** ((decay / 20) * (i / (lambda_r - 1)))

    # The first period is sparse: most samples are exactly zero, and the
    # ones that are not sit on the decay curve.
    first = impulse[1:lambda_1]                # index 0 is the direct sound
    assert np.count_nonzero(first) < 0.75 * len(first)
    struck = first != 0
    assert np.allclose(first[struck], envelope[1:lambda_1][struck])

    # And it fills up towards its end, as p_i = (i / Lambda_1) ** 2 says.
    early = np.count_nonzero(first[:len(first) // 4])
    late = np.count_nonzero(first[-len(first) // 4:])
    assert late > 3 * early

    # The second period is not sparse, and stays under the same curve.
    second = impulse[lambda_1:]
    assert np.count_nonzero(second) > 0.99 * len(second)
    assert np.all(np.abs(second) <= envelope[lambda_1:] + 1e-12)

    assert impulse[0] == 1
    assert impulse[lambda_1 - 1] == pytest.approx(envelope[lambda_1 - 1])
    assert impulse[-1] != 0


def test_the_reverberation_decays_by_exactly_the_curve_it_documents():
    """Dividing the curve out leaves the same sound at any decay.

    The impulse response is noise under 10 ** (V_dB/20 . i/(Lambda_R - 1)),
    and that noise is not stationary -- brown noise wanders, so its local
    RMS is no measure of the envelope over it. Divide the curve out
    instead: if the decay enters only through it, two renders from the same
    seed that differ only in `decay` come back identical, and they do, to
    the sample.
    """
    duration, first_phase = 0.6, 0.1
    renders = {}
    for decay in (-20.0, -50.0, -80.0):
        np.random.seed(0)
        impulse = music.reverb(duration=duration,
                               first_phase_duration=first_phase, decay=decay,
                               sample_rate=SAMPLE_RATE)
        i = np.arange(len(impulse))
        curve = 10. ** ((decay / 20) * (i / (len(impulse) - 1)))
        renders[decay] = impulse / curve

    reference = renders[-20.0]
    for decay, divided in renders.items():
        assert np.allclose(divided, reference, atol=1e-9), (
            f'dividing out the curve for {decay} dB left a different sound, '
            f'so the decay is not entering only through that curve')

    # And the curve really does span the decibels asked for.
    for decay in renders:
        i = np.arange(int(duration * SAMPLE_RATE))
        curve = 10. ** ((decay / 20) * (i / (len(i) - 1)))
        assert music.amp_to_db(curve[-1] / curve[0]) == pytest.approx(decay)


# --------------------------------------------------------------------------
# eq:fmF and eq:amA -- modulation, as the signal it makes
# --------------------------------------------------------------------------

def test_fm_is_the_lookup_equation_fmf_feeds():
    """f_i = f + mu t'_i, in Hertz, where a vibrato's depth is a ratio.

    t'_i is read as a vibrato's is, by eq:fmGammaAux and eq:fmAux, and the
    note where the frequencies accumulate, by eq:fmGamma and eq:fmT.
    """
    produced = music.note_with_fm(
        freq=440, duration=0.3, fm=110, max_fm_deviation=50,
        waveform_table=music.WAVEFORM_TRIANGULAR, sample_rate=SAMPLE_RATE)
    pattern = _oscillation(110, len(produced), music.WAVEFORM_SINE)
    assert np.array_equal(
        produced,
        _looked_up(440 + 50 * pattern, music.WAVEFORM_TRIANGULAR))


def test_am_is_the_gain_equation_ama_writes():
    """a_i = 1 + alpha t'_i, and eq:amT is t_i a_i."""
    tone = music.note(freq=440, duration=0.3, sample_rate=SAMPLE_RATE)
    pattern = _oscillation(110, len(tone), music.WAVEFORM_SINE)
    produced = music.am(fm=110, max_amplitude=0.6, sonic_vector=tone)
    assert np.allclose(produced, tone * (1 + 0.6 * pattern), atol=1e-14)


# --------------------------------------------------------------------------
# eq:fmEsp, eq:Bessel, eq:specAM -- what modulation does in the spectrum
# --------------------------------------------------------------------------

def _spectrum(samples, sample_rate=SAMPLE_RATE):
    """Magnitudes and their frequencies, windowed."""
    windowed = samples * np.hanning(len(samples))
    magnitude = np.abs(np.fft.rfft(windowed)) * 2 / np.sum(np.hanning(
        len(samples)))
    return np.fft.rfftfreq(len(samples), 1 / sample_rate), magnitude


def _bessel(k, mu, points=20001):
    """J_k(mu), by the integral `eq:Bessel` writes it as.

    Evaluated here rather than imported so that the sideband test below
    rests on the article's own definition, and so that checking a spectrum
    costs the package no dependency it does not already have.
    """
    k_bar = k % 2
    w = np.linspace(0, np.pi / 2, points)
    integrand = (np.cos(k_bar * np.pi / 2 + mu * np.sin(w))
                 * np.cos(k_bar * np.pi / 2 + k * w))
    # The trapezoid rule written out: np.trapezoid is NumPy 2.0 and the
    # package supports 1.26, where it is np.trapz and deprecated in the one
    # after. Three lines cost less than a version branch.
    widths = np.diff(w)
    areas = widths * (integrand[:-1] + integrand[1:]) / 2
    return (2 / np.pi) * float(np.sum(areas))


def _at(freqs, magnitude, target, width=12.0):
    """The peak magnitude within `width` Hz of `target`."""
    band = np.abs(freqs - target) <= width
    return float(magnitude[band].max()) if band.any() else 0.0


@pytest.mark.parametrize("index", [0.5, 1.0, 2.0, 3.0])
def test_fm_puts_bessel_sidebands_where_equation_fmesp_says(index):
    """A carrier at f gains partials at f + k f', each J_k(mu) tall.

    The article expands the FM signal into that sum (eq:fmEsp), with the
    coefficients the Bessel integral of eq:Bessel gives. This is the
    strongest statement it makes about a spectrum, and checking it is the
    difference between rendering something that varies in pitch and
    rendering frequency modulation.
    """
    carrier, modulator, duration = 4000.0, 400.0, 0.5
    deviation = index * modulator          # mu = deviation / f'

    samples = music.note_with_fm(
        freq=carrier, duration=duration, fm=modulator,
        max_fm_deviation=deviation,
        waveform_table=music.WAVEFORM_SINE,
        fm_waveform_table=music.WAVEFORM_SINE, sample_rate=SAMPLE_RATE)

    freqs, magnitude = _spectrum(samples)
    carrier_height = _at(freqs, magnitude, carrier)
    assert carrier_height > 0

    for k in (1, 2, 3):
        expected = abs(_bessel(k, index) / _bessel(0, index))
        for side in (carrier + k * modulator, carrier - k * modulator):
            measured = _at(freqs, magnitude, side) / carrier_height
            assert measured == pytest.approx(expected, abs=0.06), (
                f'the sideband at {side} Hz is {measured:.3f} of the '
                f'carrier; J_{k}({index}) / J_0({index}) is {expected:.3f}')


@pytest.mark.parametrize("k", range(5))
@pytest.mark.parametrize("mu", [0.5, 1.0, 2.0, 3.5])
def test_the_bessel_integral_of_equation_bessel_is_the_function_it_names(
        k, mu):
    """J_k(mu) = (2/pi) int_0^(pi/2) cos(k_bar pi/2 + mu sin w)
    cos(k_bar pi/2 + k w) dw.

    The article writes the coefficients of eq:fmEsp as that integral rather
    than by name. It is the Bessel function of the first kind, and the
    series that defines that function is independent of the integral, so
    agreeing with it establishes both.
    """
    series = sum((-1) ** m / (math.factorial(m) * math.factorial(m + k))
                 * (mu / 2) ** (2 * m + k)
                 for m in range(40))
    assert _bessel(k, mu) == pytest.approx(series, abs=1e-9)


def test_am_puts_one_sideband_each_side_as_equation_specam_says():
    """(1 + M sin(f' t)) P sin(f t) is the carrier plus two partials.

    eq:specAM expands it: the carrier at P, and sidebands at f -/+ f' each
    of height P M / 2. Two partials, not the infinite family FM makes.
    """
    carrier, modulator, depth, duration = 4000.0, 300.0, 0.4, 0.5

    tone = music.note(freq=carrier, duration=duration,
                      waveform_table=music.WAVEFORM_SINE,
                      sample_rate=SAMPLE_RATE)
    modulated = music.am(duration=duration, fm=modulator,
                         max_amplitude=depth,
                         waveform_table=music.WAVEFORM_SINE,
                         sonic_vector=tone, sample_rate=SAMPLE_RATE)

    freqs, magnitude = _spectrum(modulated)
    carrier_height = _at(freqs, magnitude, carrier)

    for side in (carrier - modulator, carrier + modulator):
        ratio = _at(freqs, magnitude, side) / carrier_height
        assert ratio == pytest.approx(depth / 2, abs=0.02)

    # And nothing at twice the modulator away, where FM would have partials.
    for far in (carrier - 2 * modulator, carrier + 2 * modulator):
        assert _at(freqs, magnitude, far) / carrier_height < 0.02


def test_the_sidebands_of_am_are_cosines_where_equation_specam_has_sines():
    """sin a sin b = (cos(a - b) - cos(a + b)) / 2.

    eq:specAM multiplies a sine by a sine and writes the sidebands as
    sines, which a cosine modulator would give: where they stand and how
    tall they are is right, and their phases are not. It also has sample i
    at i / (f_s - 1) seconds, as eq:fmEsp has. See DISCREPANCIES.md.
    """
    carrier, modulator, depth = 4000.0, 300.0, 0.4
    tone = music.note(freq=carrier, duration=0.5,
                      waveform_table=music.WAVEFORM_SINE,
                      sample_rate=SAMPLE_RATE)
    produced = music.am(fm=modulator, max_amplitude=depth,
                        waveform_table=music.WAVEFORM_SINE,
                        sonic_vector=tone, sample_rate=SAMPLE_RATE)

    def distance(wave, sign, rate):
        time = 2 * np.pi * np.arange(len(tone)) / rate
        sidebands = (wave((carrier - modulator) * time)
                     + sign * wave((carrier + modulator) * time))
        expansion = np.sin(carrier * time) + depth / 2 * sidebands
        return np.max(np.abs(produced - expansion))

    assert distance(np.cos, -1, SAMPLE_RATE) < 1e-3   # a step of the table
    assert distance(np.sin, 1, SAMPLE_RATE) > depth
    assert distance(np.cos, -1, SAMPLE_RATE - 1) > 0.1


# --------------------------------------------------------------------------
# Where a reader finds each equation
# --------------------------------------------------------------------------

#: Steps of the supplement's derivation of eq:reconsCompleta. They hold for
#: any real signal and no routine computes one, so no docstring names them.
DERIVATION = {"moduloEfase", "coefsPareados", "equivalenciasFreqs",
              "equivalenciasModulos", "equivalenciasFases"}


def test_every_equation_checked_is_named_by_the_routine_that_computes_it():
    """The documentation says so: from a docstring to its equation and back.

    And a docstring names no equation that nothing here checks.
    """
    docstrings = [inspect.getdoc(getattr(music, name)) or ""
                  for name in dir(music) if not name.startswith("_")]
    named = {label for docstring in docstrings
             for label in re.findall(r"eq:([\w-]+)", docstring)}
    assert article_coverage.cited() - named == DERIVATION
    assert named <= article_coverage.cited()
