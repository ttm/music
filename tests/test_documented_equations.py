"""Each routine's samples, computed again from the equation it documents.

The package's claim is that a routine's samples are the equation in its
docstring. Here every such equation is computed apart from the package,
with each option the routine takes: tables of random entries, so that one
read out of place shows, more than one sample rate, and lengths counted in
exact fractions. Two tests hold the file to that: one fails on a routine
that displays no equation, and one on an option that no call here gives.

A test that compares an option with the call the routine makes passes when
both are wrong. One did: a linear :func:`music.adsr` decayed to an amplitude
of -5 rather than to -5 dB, and its test compared it with the same mistake.
So nothing here calls the package to know what to expect, but where one
routine is documented in the terms of another.
"""
import ast
from fractions import Fraction
import inspect
import math
from pathlib import Path

import numpy as np
import pytest

import music
from music.utils import waveform_table

RATES = (44100, 48000, 8000)
#: How `read` reads a table between its entries; `either_reading` sets it.
READING = "floor"
_RANDOM = np.random.default_rng(20261223)
TABLE, PATTERN, SECOND = (_RANDOM.uniform(-1, 1, n) for n in (1000, 777, 64))


def count(duration, rate):
    """The whole samples in a duration, without binary rounding."""
    return math.floor(Fraction(str(duration)) * rate)


@pytest.fixture(params=["floor", "linear"])
def either_reading(request, monkeypatch):
    """A test, once for each way the package reads a table."""
    monkeypatch.setitem(globals(), "READING", request.param)
    with music.set_table_reading(request.param):
        yield


def read(table, position):
    """A table round and round: the entry before a position, or the
    straight line to the entry after it."""
    table = np.asarray(table)
    if READING == "floor":
        return table[np.floor(position).astype(np.int64) % len(table)]
    return np.interp(np.asarray(position) % len(table),
                     np.arange(len(table) + 1), np.append(table, table[0]))


def tone(table, freq, samples, rate):
    """A table read at a steady frequency."""
    index = np.arange(samples, dtype=np.int64)
    return read(table, index * freq * len(table) / rate)


def along(table, freqs, rate):
    """A table read where the frequency at each sample accumulates."""
    return read(table, np.cumsum(freqs * len(table) / rate))


def bent(values, alpha):
    return np.sign(values) * np.abs(values) ** alpha


def progress(samples):
    """From 0 at the first sample to 1 at the last."""
    return np.arange(samples) / max(samples - 1, 1)


def same(produced, expected, tolerance=1e-12):
    __tracebackhide__ = True
    if READING == "linear":
        # A position is a running sum, and a line follows its rounding,
        # which a floor drops and which is each machine's own: a few parts
        # in 10**14 of a hundred thousand entries, as much as 2 apart here.
        tolerance = max(tolerance, 1e-7)
    produced, expected = np.asarray(produced), np.asarray(expected)
    assert produced.shape == expected.shape
    np.testing.assert_allclose(produced, expected, rtol=0, atol=tolerance)


# --- The claim itself ------------------------------------------------------

#: What takes a sound or a rate and displays no equation of its own: the
#: routines it arranges, whose equations apply, or why it has none.
WITHOUT = {
    "Sequencer": "adds notes where they start",
    "adsr_stereo": "adsr, on each channel",
    "convert_to_stereo": "two of the channels there are",
    "fraction_of": "a division",
    "localize_hrtf": "fir, once for each ear",
    "louds": "loud, one after another",
    "mix_many": "mix, of many sounds",
    "mix_stereo": "mix, on each channel",
    "mix_with_offset": "mix, after a silence",
    "note_with_vibrato_seq_localization":
        "note_with_vibratos_glissandos and note_with_doppler",
    "pan_transitions": "written as code, a line for each law",
    "play_audio": "plays",
    "profile": "describes",
    "render_oversampled": "any routine, at a higher rate",
    "silence": "zeros",
    "tremolos": "tremolo, in lines",
    "write_audio": "writes",
    "write_wav_mono": "writes",
    "write_wav_stereo": "writes",
}


def _sounding():
    """The public routines that take a sound or a sample rate."""
    for name in dir(music):
        value = getattr(music, name)
        docstring = inspect.getdoc(value) or ""
        if (name.startswith("_") or not callable(value)
                or docstring.startswith("Deprecated")):
            continue
        parameters = list(inspect.signature(value).parameters)
        if ("sample_rate" in parameters or parameters[:1] in (["samples"],
                                                              ["x"])
                or any("sonic_vector" in given for given in parameters)):
            yield name, docstring


def test_every_routine_that_computes_a_sound_displays_its_equation():
    without = {name for name, docstring in _sounding()
               if ".. math::" not in docstring}
    assert without == set(WITHOUT)


def _options(name):
    options = set(inspect.signature(getattr(music, name)).parameters)
    # A parameter's old name.
    return options - {"renamed"}


def _given():
    """The options that the calls in this file give each routine, but for
    one that only writes its default out."""
    given = {}
    for call in ast.walk(ast.parse(Path(__file__).read_text())):
        if (not isinstance(call, ast.Call)
                or not isinstance(call.func, ast.Attribute)
                or ast.unparse(call.func.value) != "music"):
            continue
        name = call.func.attr
        parameters = inspect.signature(getattr(music, name)).parameters
        for option, value in [
                *zip(parameters, call.args),
                *((word.arg, word.value) for word in call.keywords)]:
            try:
                default = (ast.literal_eval(value)
                           == parameters[option].default)
            except (KeyError, ValueError):       # no literal, or **options
                default = False
            if not default:
                given.setdefault(name, set()).add(option)
    return given


def test_every_option_of_those_routines_is_compared():
    """An option is where a routine can be wrong behind a default that is
    right."""
    given = _given()
    left = {}
    for name, _ in _sounding():
        options = _options(name) - given.get(name, set())
        if "duration" in _options(name):
            options.discard("number_of_samples")      # the next test's
        # Read from a set of measurements, in tests/test_hrtf_dataset.py.
        if options and name not in WITHOUT and name != "hrir":
            left[name] = options
    assert left == {}


@pytest.mark.parametrize("name", [
    name for name, _ in _sounding() if name not in WITHOUT
    and {"duration", "number_of_samples"} <= _options(name)])
def test_a_count_of_samples_is_taken_instead_of_a_duration(name):
    routine = getattr(music, name)
    seed = {"seed": 5} if "seed" in _options(name) else {}
    same(routine(duration=9, number_of_samples=2000, sample_rate=8000,
                 **seed), routine(duration=0.25, sample_rate=8000, **seed))


# --- Notes -----------------------------------------------------------------

@pytest.mark.usefixtures("either_reading")
@pytest.mark.parametrize("rate", RATES)
@pytest.mark.parametrize("phase", [0, 1.0, 9.0, -2.5, -0.001])
def test_a_note_reads_its_table_from_its_phase(rate, phase):
    """The floor of a position below zero is the entry before, which a
    cast to an integer is not: a negative phase read an entry late until
    the position reached zero."""
    n = count(0.31, rate)
    position = (phase * len(TABLE) / (2 * np.pi)
                + np.arange(n) * 331.7 * len(TABLE) / rate)
    same(music.note_with_phase(331.7, 0.31, phase, TABLE, sample_rate=rate),
         read(TABLE, position))
    if not phase:
        same(music.note(331.7, 0.31, TABLE, sample_rate=rate),
             read(TABLE, position))


def _left_of(sound, freq, rate):
    """What a constant and the harmonics of a frequency leave of a sound at
    the least, and the levels of their cosines and sines."""
    t = (np.arange(len(sound)) - (len(sound) - 1) / 2) / rate
    turns = 2 * np.pi * freq * np.outer(
        t, np.arange(1, math.floor((rate - freq) / (2 * freq)) + 1))
    columns = np.hstack([np.ones((len(t), 1)), np.cos(turns), np.sin(turns)])
    levels = np.linalg.lstsq(columns, sound, rcond=None)[0]
    return (np.sum((sound - columns @ levels) ** 2),
            *np.split(levels[1:], 2))


@pytest.mark.parametrize("stiff, fall, asked", [
    (0, 1, 340),
    # The partials of a stiff string run sharp of its harmonics, so the
    # pitch that leaves the least of them all is not that of the first few.
    # Others run flat.
    (1e-4, 0.3, 340), (4e-4, 0.3, 340), (1e-3, 0.3, 340), (-4e-4, 0.3, 340),
    # Close to a semitone below the frequency asked for, and above it.
    (1e-4, 0.3, 352.4), (-1e-4, 0.3, 313.1)])
@pytest.mark.parametrize("rate, periods, size, most", [
    (8000, 5, 500, 4), (8000, 3, 16, 100), (11025, 12, 777, 9)])
def test_a_waveform_is_the_harmonics_that_leave_the_least_of_a_recording(
        rate, periods, size, most, stiff, fall, asked):
    t = np.arange(count(0.1, rate)) / rate
    noise = np.random.default_rng(periods).normal(0.2, 0.05, len(t))
    recording = noise + sum(
        np.sin(2 * np.pi * 331.7 * k * (1 + stiff * k ** 2) ** 0.5 * t
               + k ** 2) / k ** fall for k in range(1, 12))
    samples = round(periods * rate / asked)
    first = round(0.06 * rate - samples / 2)
    stretch = recording[first:first + samples]

    # The best of many frequencies in the semitones around the one asked
    # for, and then closer and closer to it.
    freqs = asked * 2 ** (np.linspace(-1, 1, 401) / 12)
    for _ in range(6):
        best = np.argmin([_left_of(stretch, freq, rate)[0]
                          for freq in freqs])
        freqs = freqs[best] + (freqs[1] - freqs[0]) * np.linspace(-1, 1, 21)
    _, cosines, sines = _left_of(stretch, freqs[10], rate)

    kept = min(len(cosines), most, (size - 1) // 2)
    angle = (2 * np.pi * np.arange(size) / size
             - np.arctan2(cosines[0], sines[0]))
    expected = sum(cosines[k - 1] * np.cos(k * angle)
                   + sines[k - 1] * np.sin(k * angle)
                   for k in range(1, kept + 1))
    same(music.waveform_from_recording(
        recording, asked, 0.06, periods, size, most, sample_rate=rate),
        expected / np.abs(expected).max(), 1e-5)


@pytest.mark.usefixtures("either_reading")
@pytest.mark.parametrize("rate", RATES)
@pytest.mark.parametrize("alpha", [1, 0.5, 2.3])
def test_vibratos_and_glissandi_bend_the_frequency(rate, alpha):
    n = count(0.31, rate)
    first = tone(PATTERN, 5.3, n, rate) * 1.7 / 12
    second = tone(SECOND, 11.0, n, rate) * 0.6 / 12
    glide = 500 * (210 / 500) ** (progress(n) ** alpha)

    same(music.note_with_vibrato(
        331.7, 0.31, 5.3, 1.7, TABLE, PATTERN, alpha, sample_rate=rate),
        along(TABLE, 331.7 * 2 ** bent(first, alpha), rate))
    same(music.note_with_two_vibratos(
        331.7, 0.31, 5.3, 11.0, 1.7, 0.6, alpha, 1.4, TABLE, PATTERN,
        SECOND, sample_rate=rate),
        along(TABLE, 331.7 * 2 ** (bent(first, alpha) + bent(second, 1.4)),
              rate))
    same(music.note_with_glissando(
        500, 210, 0.31, alpha, TABLE, sample_rate=rate),
        along(TABLE, glide, rate))
    same(music.note_with_glissando(
        500, 210, 0.31, alpha, TABLE, "linear", sample_rate=rate),
        along(TABLE, 500 - 290 * progress(n), rate))
    same(music.note_with_glissando_vibrato(
        500, 210, 0.31, 5.3, 1.7, alpha, 0.7, TABLE, PATTERN,
        sample_rate=rate),
        along(TABLE, glide * 2 ** bent(first, 0.7), rate))
    same(music.note_with_two_vibratos_glissando(
        start_freq=500, end_freq=210, duration=0.31, vibrato_freq=5.3,
        secondary_vibrato_freq=11.0, max_pitch_dev=1.7,
        secondary_max_pitch_dev=0.6, alpha=alpha, alphav1=0.7, alphav2=1.4,
        waveform_table=TABLE, vibrato_waveform_table=PATTERN,
        secondary_vibrato_waveform_table=SECOND, sample_rate=rate),
        along(TABLE, glide * 2 ** (bent(first, 0.7) + bent(second, 1.4)),
              rate))


@pytest.mark.usefixtures("either_reading")
@pytest.mark.parametrize("rate", RATES)
def test_lines_of_glissandi_and_vibratos_follow_one_another(rate):
    """Each segment starts its own pattern, and a line that ends first
    holds the frequency, or stops bending it."""
    durations = ((0.1, 0.2), (0.05, 0.12, 0.08), (0.35,))
    freqs = ((3.0, 9.0, 5.0), (7.0,))
    depths = ((1.0, 0.5, 2.0), (0.8,))
    alphas = ((1.5, 0.6), (1, 0.8, 1.7), (1.2,))
    tables = ((TABLE, SECOND), (PATTERN, SECOND, PATTERN), (SECOND,))
    counts = [[count(d, rate) for d in line] for line in durations]
    longest = max(map(sum, counts))

    frequency = np.full(longest, 250.0)
    frequency[:counts[0][0]] = (
        300 * (500 / 300) ** (progress(counts[0][0]) ** 1.5))
    frequency[counts[0][0]:sum(counts[0])] = (
        500 * 0.5 ** (progress(counts[0][1]) ** 0.6))
    for line in (0, 1):
        start = 0
        for j, n in enumerate(counts[line + 1]):
            pattern = tone(tables[line + 1][j], freqs[line][j], n, rate)
            frequency[start:start + n] *= 2 ** bent(
                pattern * depths[line][j] / 12, alphas[line + 1][j])
            start += n
    # The phase runs on where the table changes, to one of another length.
    turns = np.split(np.cumsum(frequency / rate), counts[0][:1])
    expected = np.hstack([read(table, part * len(table))
                          for table, part in zip(tables[0], turns)])
    same(music.note_with_vibratos_glissandos(
        (300, 500, 250), durations, freqs, depths, alphas, tables,
        sample_rate=rate), expected)
    # A count cuts the render, or follows it with silence.
    for n in (longest - 90, longest + 90):
        same(music.note_with_vibratos_glissandos(
            (300, 500, 250), durations, freqs, depths, alphas, tables,
            number_of_samples=n, sample_rate=rate),
            np.hstack([expected, np.zeros(90)])[:n])


@pytest.mark.usefixtures("either_reading")
@pytest.mark.parametrize("rate", RATES)
@pytest.mark.parametrize("freq, deviation", [(331.7, 55.0), (50.0, 400.0)])
def test_fm_moves_the_frequency_in_hertz_through_zero_too(rate, freq,
                                                          deviation):
    modulator = tone(PATTERN, 90.0, count(0.31, rate), rate)
    expected = along(TABLE, freq + deviation * modulator, rate)
    same(music.note_with_fm(freq, 0.31, 90.0, deviation, TABLE, PATTERN,
                            sample_rate=rate), expected)
    same(music.frequency_modulation(freq, 90.0, deviation, 0.31, TABLE,
                                    PATTERN, sample_rate=rate), expected)


@pytest.mark.usefixtures("either_reading")
@pytest.mark.parametrize("rate", RATES)
@pytest.mark.parametrize("x, y, zeta, air_temp", [
    ((-7, 4), (2, 0.5), 0.215, 20), ((3, 3.5), (-1, 5), 0.3, -5)])
def test_a_moving_source_shifts_the_note_and_fades_with_distance(
        rate, x, y, zeta, air_temp):
    n, speed = count(0.31, rate), 331.3 + 0.606 * air_temp

    def heard(ear):
        distance = np.hypot(np.linspace(*x, n + 1) - ear,
                            np.linspace(*y, n + 1))
        away = rate * np.diff(distance)
        return (along(TABLE, 500 * speed / (speed + away), rate)
                / distance[:-1], distance[0])

    same(music.note_with_doppler(
        500, 0.31, TABLE, x, y, False, zeta, air_temp, sample_rate=rate),
        heard(0)[0], 1e-9)
    (left, to_left), (right, to_right) = heard(-zeta / 2), heard(zeta / 2)
    late = np.zeros(int(abs(to_left - to_right) / speed * rate))
    if to_left > to_right:
        expected = np.hstack([late, left]), np.hstack([right, late])
    else:
        expected = np.hstack([left, late]), np.hstack([late, right])
    same(music.note_with_doppler(
        500, 0.31, TABLE, x, y, True, zeta, air_temp, sample_rate=rate),
        expected, 1e-9)


# --- A trill ---------------------------------------------------------------

@pytest.mark.parametrize("rate, per_second, duration, notes", [
    (44100, 17, 0.5, 8),
    # Three notes last exactly 0.75 s, which is no whole number of samples
    # at this rate: the third was left out, and a third of the trill.
    (22050, 4, 0.75, 3),
    # And 19 add up to 7,999.999999999999 samples, one short of the second.
    (8000, 19, 1, 19),
    (48000, 8.4, 2.5, 21),
])
@pytest.mark.usefixtures("either_reading")
def test_a_trill_is_as_many_whole_notes_as_fit(rate, per_second, duration,
                                               notes):
    starts = [math.floor(k * rate / Fraction(str(per_second)))
              for k in range(notes + 1)]
    freqs, table = (400, 600, 500), music.WAVEFORM_TRIANGULAR
    expected = []
    for k, (start, end) in enumerate(zip(starts, starts[1:])):
        plain = tone(table, freqs[k % 3], end - start, rate)
        expected.append(plain * music.adsr(
            number_of_samples=end - start, release_ms=10, sample_rate=rate))
    same(music.trill(freqs, per_second, duration, sample_rate=rate),
         np.hstack(expected))


# --- Levels ----------------------------------------------------------------

def _loud(n, deviation, alpha=1, to=True, linear=False):
    x = progress(n) if to else 1 - progress(n)
    if linear:
        return 1 + (deviation - 1) * x
    return 10 ** (deviation / 20 * x ** alpha)


def _fade(n, out=True, linear=False, db=-80, alpha=1, percent=1):
    if linear:
        return 1 - progress(n) if out else progress(n)
    last = math.floor(Fraction(percent) * n / 100)
    exponential = _loud(n - last, db, alpha)
    level = exponential[-1] if n > last else 1
    fade = np.hstack([exponential, level * (1 - progress(last))])
    return fade if out else fade[::-1]


@pytest.mark.parametrize("rate", RATES)
@pytest.mark.parametrize("up", [True, False])
def test_a_transition_or_a_fade_is_the_curve_it_names(rate, up):
    n = count(0.31, rate)
    stereo = _RANDOM.uniform(-1, 1, (2, n))
    for alpha in (1, 0.5, 3):
        same(music.loud(0.31, -13, alpha, up, sample_rate=rate),
             _loud(n, -13, alpha, up))
        for percent in ("0", "0.7", "1", "33", "100"):
            same(music.fade(0.31, up, "exp", -60, alpha, float(percent),
                            sample_rate=rate),
                 _fade(n, up, db=-60, alpha=alpha, percent=percent))
    same(music.loud(0.31, 0.3, 1, up, "linear", sample_rate=rate),
         _loud(n, 0.3, 1, up, linear=True))
    same(music.fade(0.31, up, "lin", sample_rate=rate),
         _fade(n, up, linear=True))
    same(music.loud(trans_dev=-13, to=up, sonic_vector=stereo),
         stereo * _loud(n, -13, 1, up))
    same(music.fade(fade_out=up, db=-60, alpha=3, sonic_vector=stereo),
         stereo * _fade(n, up, db=-60, alpha=3))


@pytest.mark.parametrize("rate", RATES)
def test_transitions_run_on_from_one_to_the_next(rate):
    durations, deviations = (0.1, 0.35, 0.07), (5, -10, 0.4)
    alphas, methods = (1, 0.5, 2), ("exp", "exp", "linear")
    level, expected = 1, []
    for duration, deviation, alpha, method in zip(durations, deviations,
                                                  alphas, methods):
        expected.append(level * _loud(count(duration, rate), deviation,
                                      alpha, linear=method == "linear"))
        level = expected[-1][-1]
    same(music.louds(durations, deviations, alphas, methods,
                     sample_rate=rate), np.hstack(expected))


@pytest.mark.parametrize("rate", RATES)
@pytest.mark.parametrize("linear", [True, False])
@pytest.mark.parametrize("attack", ["1", "7", "33.3"])
@pytest.mark.parametrize("to_zero", ["0", "0.5", "5"])
def test_an_adsr_is_its_four_stages(rate, linear, attack, to_zero):
    n = count(0.5, rate)
    a, d, r = (math.floor(Fraction(ms) * rate / 1000)
               for ms in (attack, "13", "40"))
    sustain = 10 ** (-9 / 20)
    shares = [min(Fraction(100), 100 * Fraction(to_zero) / Fraction(ms))
              for ms in (attack, "40")]
    expected = np.hstack([
        _fade(a, False, linear, -80, 1.5, shares[0]),
        _loud(d, sustain if linear else -9, 0.5, linear=linear),
        np.full(n - a - d - r, sustain),
        sustain * _fade(r, True, linear, -40, 2, shares[1])])
    sound, method = _RANDOM.uniform(-1, 1, n), "lin" if linear else "exp"
    same(music.adsr(
        0.5, float(attack), 13, -9, 40, alpha=(1.5, 0.5, 2),
        db_dev=(-80, -40), to_zero_ms=float(to_zero), transition=method,
        sample_rate=rate), expected)
    same(music.adsr(
        9, float(attack), 13, -9, 40, alpha=(1.5, 0.5, 2),
        db_dev=(-80, -40), to_zero_ms=float(to_zero), transition=method,
        sonic_vector=sound, sample_rate=rate), sound * expected)


@pytest.mark.parametrize("rate", RATES)
@pytest.mark.parametrize("method", ["lin", "exp"])
@pytest.mark.parametrize("ms", ["500", "333", "5", "0.5"])
def test_a_cross_fade_overlaps_what_it_fades(rate, method, ms):
    """220.5 samples of fade were overlapped by 221, each fade having 220."""
    n = math.floor(Fraction(ms) * rate / 1000)
    first, second = (_RANDOM.uniform(-1, 1, rate) for _ in range(2))
    linear = method == "lin"
    expected = np.hstack([
        first[:-n],
        first[-n:] * _fade(n, True, linear)
        + second[:n] * _fade(n, False, linear),
        second[n:]])
    same(music.cross_fade(first, second, float(ms), method,
                          sample_rate=rate), expected)
    if linear and n > 1:
        same(music.cross_fade(np.ones(rate), np.ones(rate), float(ms),
                              sample_rate=rate), np.ones(2 * rate - n))


def test_an_exponential_cross_fade_dips_by_34_db_halfway():
    """As its docstring warns, where a linear one holds the level."""
    joined = music.cross_fade(np.ones(44100), np.ones(44100), 500, "exp")
    assert 20 * np.log10(joined.min()) == pytest.approx(-34, abs=0.5)


@pytest.mark.usefixtures("either_reading")
@pytest.mark.parametrize("rate", RATES)
@pytest.mark.parametrize("alpha", [1, 0.5, 2.0])
def test_tremolo_moves_decibels_and_am_the_amplitude(rate, alpha):
    n = count(0.31, rate)
    stereo = _RANDOM.uniform(-1, 1, (2, n))
    in_decibels = 10 ** bent(tone(PATTERN, 7.0, n, rate) * 9 / 20, alpha)
    same(music.tremolo(0.31, 7.0, 9, alpha, PATTERN, sample_rate=rate),
         in_decibels)
    same(music.tremolo(tremolo_freq=7.0, max_db_dev=9, alpha=alpha,
                       waveform_table=PATTERN, sonic_vector=stereo,
                       sample_rate=rate), stereo * in_decibels)
    linear = 1 + 0.7 * tone(SECOND, 60.0, n, rate)
    same(music.am(0.31, 60.0, 0.7, SECOND, sample_rate=rate), linear)
    same(music.am(fm=60.0, max_amplitude=0.7, waveform_table=SECOND,
                  sonic_vector=stereo, sample_rate=rate), stereo * linear)


@pytest.mark.usefixtures("either_reading")
@pytest.mark.parametrize("rate", RATES)
def test_lines_of_tremolos_multiply_and_hold_their_last_level(rate):
    durations = ((0.1, 0.2), (0.12, 0.05, 0.4))
    freqs, depths = ((3.0, 8.0), (5.0, 2.0, 9.0)), ((6, 3), (4, 8, 2))
    alphas = ((1, 2), (0.5, 1, 1.5))
    tables = ((PATTERN, SECOND), (SECOND, PATTERN, PATTERN))
    longest = max(sum(count(d, rate) for d in line) for line in durations)
    expected = np.ones(longest)
    for k, line in enumerate(durations):
        levels = np.hstack([
            10 ** bent(tone(tables[k][j], freqs[k][j], count(d, rate), rate)
                       * depths[k][j] / 20, alphas[k][j])
            for j, d in enumerate(line)])
        expected *= np.pad(levels, (0, longest - len(levels)), "edge")
    same(music.tremolos(durations, freqs, depths, alphas, tables,
                        sample_rate=rate), expected)


@pytest.mark.parametrize("remove_bias", [True, False])
def test_normalizing_is_the_equation_for_either_choice(remove_bias):
    sound = _RANDOM.uniform(-0.2, 0.7, (2, 500)) * [[1], [0.4]] + [[0.1], [2]]

    def mapped(values, low, high):
        return 2 * (values - low) / (high - low) - 1

    if remove_bias:
        centred = sound - sound.mean(axis=1, keepdims=True)
        peaks = np.abs(centred).max(axis=1, keepdims=True)
        together, apart = centred / peaks.max(), centred / peaks
    else:
        together = mapped(sound, sound.min(), sound.max())
        apart = mapped(sound, sound.min(axis=1, keepdims=True),
                       sound.max(axis=1, keepdims=True))
    same(music.normalize_mono(sound[0], remove_bias), apart[0])
    same(music.normalize_stereo(sound, remove_bias), together)
    same(music.normalize_stereo(sound, remove_bias, True), apart)


# --- Space -----------------------------------------------------------------

def _between(sound, positions):
    """A sound read between its samples, by the cubic of Catmull and Rom
    through the four around each position, and silent outside."""
    at = np.floor(positions).astype(int)
    u = positions - at
    padded = np.pad(sound, 4)
    p0, p1, p2, p3 = (
        padded[np.clip(at + k + 4, 0, len(padded) - 1)] for k in range(-1, 3))
    return ((-u ** 3 + 2 * u ** 2 - u) * p0
            + (3 * u ** 3 - 5 * u ** 2 + 2) * p1
            + (-3 * u ** 3 + 4 * u ** 2 + u) * p2
            + (u ** 3 - u ** 2) * p3) / 2


def _heard(sound, x, y, zeta, air_temp, rate):
    speed = 331.3 + 0.606 * air_temp
    distances = np.hypot(x + zeta / 2, y), np.hypot(x - zeta / 2, y)
    nearer = np.minimum(*distances)
    i = np.arange(len(sound))
    return [_between(sound, i - (d - nearer) * rate / speed) * nearer / d
            for d in distances]


@pytest.mark.usefixtures("either_reading")
@pytest.mark.parametrize("rate", RATES)
@pytest.mark.parametrize("theta1, theta2, dist, zeta, air_temp", [
    (90, 0, 0.1, 0.215, 20), (180, 0, 2.5, 0.3, -10),
    (30, -60, 0.5, 0.18, 35)])
def test_a_source_moves_straight_or_along_an_arc(rate, theta1, theta2, dist,
                                                 zeta, air_temp):
    sound = _RANDOM.uniform(-1, 1, 6000)
    first, last = np.radians(theta1), np.radians(theta2)
    x = np.cos(first) + (np.cos(last) - np.cos(first)) * progress(6000)
    y = np.sin(first) + (np.sin(last) - np.sin(first)) * progress(6000)
    same(music.localize_linear(sound, theta1, theta2, dist, zeta, air_temp,
                               sample_rate=rate),
         _heard(sound, dist * x, dist * y, zeta, air_temp, rate), 1e-9)

    trips = np.arange(6000) * 3.7 / rate
    there_and_back = 1 - np.abs(1 - 2 * (trips % 1))
    theta = np.radians(theta1 + (theta2 - theta1) * there_and_back)
    same(music.spatial_motion(
        motion_rate=3.7, theta1=theta1, theta2=theta2, dist=dist,
        sonic_vector=sound, zeta=zeta, air_temp=air_temp, sample_rate=rate),
        _heard(sound, dist * np.cos(theta), dist * np.sin(theta), zeta,
               air_temp, rate), 1e-9)
    n = count(0.11, rate)
    theta = np.resize(theta, n)
    same(music.spatial_motion(
        331.7, 3.7, 0.11, theta1, theta2, dist, waveform_table=TABLE,
        zeta=zeta, air_temp=air_temp, sample_rate=rate),
        _heard(tone(TABLE, 331.7, n, rate), dist * np.cos(theta),
               dist * np.sin(theta), zeta, air_temp, rate), 1e-9)


@pytest.mark.parametrize("rate", RATES)
@pytest.mark.parametrize("x, y, zeta, air_temp", [
    (0.5, 0.2, 0.215, 20), (-1.0, 3.0, 0.4, 0)])
def test_a_still_source_is_late_and_quieter_in_the_farther_ear(
        rate, x, y, zeta, air_temp):
    sound = _RANDOM.uniform(-1, 1, 400)
    right, left = np.hypot(x - zeta / 2, y), np.hypot(x + zeta / 2, y)
    late = np.zeros(math.floor(
        abs(left - right) / (331.3 + 0.606 * air_temp) * rate))
    near = np.hstack([sound, late])
    far = np.hstack([late, sound]) * min(left, right) / max(left, right)
    expected = [far, near] if left > right else [near, far]
    same(music.localize(sound, x=x, y=y, zeta=zeta, air_temp=air_temp,
                        sample_rate=rate), expected)
    same(music.localize(
        sound, theta=np.degrees(np.arctan2(y, x)), distance=np.hypot(x, y),
        zeta=zeta, air_temp=air_temp, sample_rate=rate), expected, 1e-9)


def _around(freqs, theta, x, y, zeta, air_temp):
    """How much later the far ear hears each frequency, how many times
    stronger the near one does, and whether the near one is the left."""
    aside = (-x / math.hypot(x, y) if theta is None
             else math.sin(math.radians(theta)))
    delay = (np.where(freqs <= 4000, 0.3, 0.2) * zeta * abs(aside)
             / (331.3 + 0.606 * air_temp))
    return delay, 1 + (freqs / 1000) ** 0.8 * abs(aside), aside > 0


#: An angle, positive to the left, which wins over a position; and
#: positions, x to the right.
AROUND = [(-70, 0.1, 0.01, 0.215, 20), (40, 5, 1, 0.3, -10),
          (0, 5, 1, 0.215, 20), (130, 0.1, 0.01, 0.18, 35),
          (None, 0.3, 0.4, 0.18, 35), (None, -2, 0.1, 0.215, 0)]


@pytest.mark.parametrize("rate", RATES)
@pytest.mark.parametrize("theta, x, y, zeta, air_temp", AROUND)
@pytest.mark.parametrize("samples", [1024, 1025, 3, 2, 1])
def test_localize2_moves_every_component_below_the_nyquist_frequency(
        rate, theta, x, y, zeta, air_temp, samples):
    """The highest of an odd length was left as it was."""
    sound = _RANDOM.uniform(-1, 1, samples)
    spectrum = np.fft.rfft(sound)
    freqs = np.arange(len(spectrum)) * rate / samples
    delay, gain, left = _around(freqs, theta, x, y, zeta, air_temp)
    moved = (freqs > 0) & (freqs < rate / 2)
    near = np.where(moved, spectrum * gain, spectrum)
    far = np.where(moved, spectrum * np.exp(-2j * np.pi * freqs * delay),
                   spectrum)
    near, far = (np.fft.irfft(ear, samples) for ear in (near, far))
    same(music.localize2(sound, theta, x, y, zeta, air_temp,
                         sample_rate=rate),
         [near, far] if left else [far, near], 1e-9)


@pytest.mark.usefixtures("either_reading")
@pytest.mark.filterwarnings("ignore:This can take a long time")
@pytest.mark.parametrize("rate", RATES)
@pytest.mark.parametrize("theta, x, y, zeta, air_temp", AROUND)
@pytest.mark.parametrize("samples", [400, 401])
def test_localize2_can_build_the_sound_a_sinusoid_at_a_time(
        rate, theta, x, y, zeta, air_temp, samples):
    """Each read from a sine table and late by whole samples, up to the
    one that brings the energy to 99 % of the whole; without the constant,
    which is no sinusoid."""
    sound = _RANDOM.uniform(-1, 1, samples) + 0.1
    spectrum = np.fft.rfft(sound)[:(samples + 1) // 2]
    energy = np.cumsum(np.abs(spectrum) ** 2)
    kept = np.arange(1, np.searchsorted(energy, 0.99 * energy[-1]) + 1)
    delay, gain, left = _around(kept * rate / samples, theta, x, y, zeta,
                                air_temp)
    late = (delay * rate).astype(int)
    near, far = np.zeros((2, samples + int(
        _around(0, theta, x, y, zeta, air_temp)[0] * rate)))
    sine, i = music.WAVEFORM_SINE, np.arange(samples)
    for k, stronger, after in zip(kept, gain, late):
        turns = np.angle(spectrum[k]) / (2 * np.pi) + 0.25 + i * k / samples
        partial = (2 * abs(spectrum[k]) / samples
                   * read(sine, turns * len(sine)))
        near[:samples] += stronger * partial
        far[after:after + samples] += partial
    same(music.localize2(sound, theta, x, y, zeta, air_temp, "brute",
                         sample_rate=rate),
         [near, far] if left else [far, near], 1e-3)


# --- Noise and rooms -------------------------------------------------------

@pytest.mark.parametrize("samples", [4410, 4411])
@pytest.mark.parametrize("colour, slope", [
    ("brown", -6), ("pink", -3), ("white", 0), ("blue", 3), ("violet", 6),
    ("black", -12), (2.5, 2.5)])
def test_a_noise_slopes_by_its_decibels_an_octave(samples, colour, slope):
    noise = music.noise(colour, min_freq=200, max_freq=5000,
                        number_of_samples=samples, sample_rate=44100, seed=11)
    freqs = np.arange(samples // 2 + 1) * 44100 / samples
    inside = (freqs >= 200) & (freqs <= 5000)
    expected = np.zeros(len(freqs))
    expected[inside] = 10 ** (slope / 20 * np.log2(freqs[inside] / 200))
    spectrum = np.abs(np.fft.rfft(noise))
    scale = spectrum[inside][0] / expected[inside][0]
    same(spectrum / scale, expected, 1e-8)
    assert np.abs(noise).max() == pytest.approx(1)


@pytest.mark.parametrize("mean, std, samples", [
    (1, 0.5, 4410), (2.2, 1.3, 4801), (1, 3, 4410)])
def test_a_gaussian_noise_is_flat_in_its_band(mean, std, samples):
    noise = music.gaussian_noise(mean, std, samples / 44100,
                                 sample_rate=44100, seed=4)
    freqs = np.arange(samples // 2 + 1) * 44100 / samples
    inside = ((freqs >= 3000 * (mean - std / 2))
              & (freqs <= 3000 * (mean + std / 2)) & (freqs > 0))
    spectrum = np.abs(np.fft.rfft(noise))
    same(spectrum / spectrum[inside][0], inside.astype(float), 1e-8)


def test_a_reverberation_is_its_decay_over_incidences_and_then_noise():
    room = music.reverb(0.5, 0.1, -37, "white", sample_rate=44100, seed=3)
    assert len(room) == count(0.5, 44100)
    decay = 10 ** (-37 / 20 * progress(len(room)))
    first = (room / decay)[:count(0.1, 44100)]
    assert room[0] == 1
    same(first * (first - 1), np.zeros(len(first)), 1e-9)   # each 0 or 1
    # The chance of one grows with the square of the time gone by: a third
    # of the first period holds 1/27 of them, and the last 19/27.
    thirds = np.add.reduceat(first, [0, len(first) // 3, 2 * len(first) // 3])
    same(thirds / first.sum(), [1 / 27, 7 / 27, 19 / 27], 0.05)
    rest = (room / decay)[len(first):]
    assert np.abs(rest).max() == pytest.approx(1)
    sound = _RANDOM.uniform(-1, 1, 300)
    same(music.reverb(0.5, 0.1, -37, "white", sound, sample_rate=44100,
                      seed=3), np.convolve(sound, room), 1e-9)


@pytest.mark.usefixtures("either_reading")
@pytest.mark.parametrize("rate, voices, fading", [
    (44100, 1, 0.02), (48000, 2, 0.1), (8000, 5, 0.2)])
def test_an_ambience_is_its_voices_with_a_noise_under_them(rate, voices,
                                                           fading):
    """The last one's fades overlap: they are longer than half of it."""
    tuning, n = (331.7, 197.3), count(0.31, rate)
    sine = np.sin(2 * np.pi * np.arange(2 ** 14) / 2 ** 14)

    def from_a_phase(table, freq, phase):
        return read(table, phase * len(table) / (2 * np.pi)
                    + np.arange(n) * freq * len(table) / rate)

    draw = np.random.default_rng(9)
    together = np.zeros(n)
    for freq in tuning:
        for voice in range(voices):
            cents = 17 * (2 * voice / (voices - 1) - 1) if voices > 1 else 0
            phase, swell = draw.uniform(0, 2 * np.pi, 2)
            together += (10 ** (4.5 / 20 * from_a_phase(sine, 3.1, swell))
                         * from_a_phase(TABLE, freq * 2 ** (cents / 1200),
                                        phase))
    bed = music.noise("violet", number_of_samples=n, sample_rate=rate,
                      seed=int(draw.integers(2 ** 63)))
    below = 10 ** (-12 / 20) * np.sqrt(np.sum(together ** 2)
                                       / np.sum(bed ** 2))
    enters = np.minimum(1, np.arange(n) / (count(fading, rate) - 1))
    expected = enters * enters[::-1] * (together + below * bed)
    same(music.tuning_ambience(tuning, 0.31, voices, 17, 3.1, 4.5, "violet",
                               -12, fading, TABLE, sample_rate=rate, seed=9),
         expected / np.abs(expected).max(), 1e-9)


# --- Stimuli ---------------------------------------------------------------

@pytest.mark.usefixtures("either_reading")
@pytest.mark.parametrize("rate", RATES)
@pytest.mark.parametrize("beat", [10.0, 0.0, -7.0])
def test_a_beat_is_two_tones_apart_or_their_mean(rate, beat):
    n = count(0.43, rate)
    lower = tone(TABLE, 331.7 - beat / 2, n, rate)
    upper = tone(TABLE, 331.7 + beat / 2, n, rate)
    same(music.binaural_beats(331.7, beat, 0.43, TABLE, sample_rate=rate),
         [lower, upper])
    same(music.monaural_beats(331.7, beat, 0.43, TABLE, sample_rate=rate),
         (lower + upper) / 2)


@pytest.mark.usefixtures("either_reading")
def test_two_sines_beat_under_a_cosine():
    t = np.arange(44100) / 44100
    # A step of the table, or how far a line across one is from the sine.
    step = 2 * np.pi / 16384
    off = np.abs(music.monaural_beats(200, 10, 1, sample_rate=44100)
                 - np.cos(np.pi * 10 * t) * np.sin(2 * np.pi * 200 * t))
    assert off.max() < (step if READING == "floor"
                        else 1.01 * step ** 2 / 8)


@pytest.mark.usefixtures("either_reading")
@pytest.mark.parametrize("rate", RATES)
@pytest.mark.parametrize("depth", [1.0, 0.4, 0.0])
@pytest.mark.parametrize("modulation", [10.0, 0.0])
def test_a_modulation_takes_the_level_down_from_the_carriers(rate, depth,
                                                             modulation):
    n = count(0.43, rate)
    envelope = np.ones(n)
    if modulation:
        envelope -= depth / 2 * (1 - tone(PATTERN, modulation, n, rate))
    same(music.amplitude_modulation(
        331.7, modulation, depth, 0.43, TABLE, PATTERN, sample_rate=rate),
        tone(TABLE, 331.7, n, rate) * envelope)
    unmodulated = music.noise("blue", 0.43, 100, 3000, sample_rate=rate,
                              seed=3)
    same(music.modulated_noise(
        "blue", modulation, depth, 0.43, 100, 3000, PATTERN,
        sample_rate=rate, seed=3), unmodulated * envelope)


def _pulses(rate, pulse_rate, duty_cycle, samples):
    """Where a gate is open, and the part of its period gone by.

    Compared in whole numbers, over the two fractions' denominators.
    """
    step, open_ = Fraction(str(pulse_rate)) / rate, Fraction(duty_cycle)
    gone_by = np.arange(samples) * step.numerator % step.denominator
    return (gone_by * open_.denominator < open_.numerator * step.denominator,
            gone_by / step.denominator)


@pytest.mark.parametrize("rate", RATES)
@pytest.mark.parametrize("pulse_rate", [0.5, 6, 7.83, 10, 12.5, 40])
def test_every_pulse_is_as_long_as_the_others(rate, pulse_rate):
    """Edges to the sample. 2.3 periods leave 0.2999999999999998 in binary,
    which is below a duty cycle of 0.3: that pulse lasted a sample more."""
    for duty_cycle in ("0.1", "0.2", "0.3", "0.4", "0.5", "0.7", "1"):
        gate, _ = _pulses(rate, pulse_rate, duty_cycle, 5 * rate)
        same(music.isochronic_tones(
            1, pulse_rate, float(duty_cycle), 5, 0, np.ones(4),
            sample_rate=rate), gate.astype(float))


@pytest.mark.usefixtures("either_reading")
@pytest.mark.parametrize("rate", RATES)
@pytest.mark.parametrize("duty_cycle, ramp", [
    ("0.3", "0.004"), ("1", "0.004"), ("0.2", "0.05"), ("0.5", "0.00001")])
def test_a_ramped_pulse_is_as_loud_as_it_is_far_from_its_edge(
        rate, duty_cycle, ramp):
    n, last = count(0.43, rate), count(ramp, rate)
    gate, gone_by = _pulses(rate, 9.3, duty_cycle, n)
    into = gone_by * rate / 9.3
    left = float(duty_cycle) * rate / 9.3 - into
    if last:
        gate = gate * np.clip(np.minimum(into, left) / last, 0, 1)
    same(music.isochronic_tones(
        331.7, 9.3, float(duty_cycle), 0.43, float(ramp), TABLE,
        sample_rate=rate), tone(TABLE, 331.7, n, rate) * gate, 1e-9)


@pytest.mark.parametrize("shape", ["equal_power", "linear"])
def test_a_session_crossfades_by_the_curves_it_names(shape):
    session = music.StimulationSession(sample_rate=8000, ramp_shape=shape)
    session.add(np.full(8000, 3.0))
    session.add(np.full(8000, 5.0), ramp=0.1)
    i = np.arange(800) / 800
    into, out = ((i, 1 - i) if shape == "linear" else
                 (np.sin(np.pi / 2 * i), np.cos(np.pi / 2 * i)))
    # Centred where the two meet, of which each gives half.
    produced = session.render()
    middle = len(produced) // 2
    same(produced[middle - 400:middle + 400], 3 * out + 5 * into)
    # The first ramp and the last are to silence, and inside the session.
    phases = [music.StimulusPhase(np.full(8000, 3.0), ramp=0.1),
              music.StimulusPhase(np.full(8000, 5.0))]
    same(music.StimulationSession(8000, 0.1, shape, phases).render(),
         np.hstack([3 * into, np.full(7200, 3.0), np.full(7200, 5.0),
                    5 * out]))


@pytest.mark.usefixtures("either_reading")
def test_a_session_reads_its_tables_as_it_was_told():
    session = music.StimulationSession(sample_rate=8000,
                                       table_reading=READING)
    session.add(music.monaural_beats, 0.4, carrier_freq=331.7, beat_freq=0,
                waveform_table=TABLE)
    # Whatever is in effect when it renders.
    with music.set_table_reading("floor"):
        same(session.render(), tone(TABLE, 331.7, 3200, 8000))


# --- Filters and mixing ----------------------------------------------------

@pytest.mark.parametrize("nyquist", [True, False])
def test_a_response_is_convolved_with(nyquist):
    """Of the magnitudes of a filter's frequencies, the response is a sum
    of cosines about its middle."""
    sound, given = _RANDOM.uniform(-1, 1, 300), _RANDOM.uniform(0, 2, 12)
    mirrored = given[1:-1] if nyquist else given[1:]
    bins = np.hstack([given, mirrored[::-1]])
    n = np.arange(len(bins))
    assert len(n) == (22 if nyquist else 23)
    response = [(bins * np.cos(2 * np.pi * n * (j - len(n) // 2)
                               / len(n))).sum() / len(n) for j in n]

    def convolved(h):
        return [sum(h[j] * sound[i - j] for j in range(len(h))
                    if 0 <= i - j < 300) for i in range(300 + len(h) - 1)]

    same(music.fir(given, sound, max_freq=nyquist), convolved(response))
    same(music.fir(given, sound, False, nyquist), convolved(given))


@pytest.mark.parametrize("a, b", [
    ((0.3, -0.2, 0.1), (2.0, 0.5, -0.3)), ((0.7,), (0.5,)),
    # More coefficients than the filters designed here have, which are
    # summed another way.
    (np.linspace(1, -1, 11), (1.5, *np.linspace(0.2, -0.1, 8)))])
def test_a_filter_with_feedback_is_its_recurrence(a, b):
    sound, expected = _RANDOM.uniform(-1, 1, 200), []
    for n in range(200):
        fed = sum(a[k] * sound[n - k] for k in range(min(len(a), n + 1)))
        back = sum(b[j] * expected[n - j]
                   for j in range(1, min(len(b), n + 1)))
        expected.append((fed + back) / b[0])
    same(music.iir(sound, a, b), expected, 1e-9)


def test_a_mix_is_a_sum_with_the_shorter_sound_followed_by_silence():
    longer, shorter = _RANDOM.uniform(-1, 1, 50), _RANDOM.uniform(-1, 1, 20)
    expected = longer + np.hstack([shorter, np.zeros(30)])
    same(music.mix(longer, shorter), expected)
    same(music.mix(shorter, longer), expected)


@pytest.mark.parametrize("rate", RATES)
@pytest.mark.parametrize("samples", [500, 40000])
def test_an_offset_is_counted_at_the_rate_given(rate, samples):
    """From the start of the first sound, or, negative, back from its end.
    Only `cross_fade` tested this at another rate, until it passed a count
    of samples instead."""
    first, second = (_RANDOM.uniform(-1, 1, n) for n in (rate, samples))
    offset = count(0.31, rate)
    for seconds, start in ((0.31, offset), (-0.31, rate - offset)):
        expected = np.zeros(max(rate, start + samples))
        expected[:rate] = first
        expected[start:start + samples] += second
        same(music.mix_with_offset(first, second, seconds,
                                   sample_rate=rate), expected)


# --- The rest --------------------------------------------------------------

def test_a_pan_moves_each_channel_by_its_law():
    positions, durations = ((1, .2), (.3, 1), (.5, .5), (.25, 1)), (.1, .05,
                                                                    .07)
    legs = [np.arange(count(d, 44100)) / count(d, 44100) for d in durations]
    expected = []
    for channel in (0, 1):
        a, b, c, d = (position[channel] for position in positions)
        quarter = np.pi / 2 * legs[1]
        expected.append(np.hstack([
            a * (1 - legs[0]) + b * legs[0],
            np.sqrt((b * np.cos(quarter)) ** 2 + (c * np.sin(quarter)) ** 2),
            c * (d / c) ** legs[2]]))
    same(music.pan_transitions(positions, durations, ["lin", "circ", "exp"],
                               sample_rate=44100), expected)


@pytest.mark.parametrize("wave", ["sine", "sawtooth", "square", "triangle"])
@pytest.mark.parametrize("freq", [220.0, 1234.5, 7000.0])
@pytest.mark.parametrize("rolloff", [0, 3000.0])
def test_a_bandlimited_note_is_the_series_stopped_at_the_nyquist_frequency(
        wave, freq, rolloff):
    coefficients = np.fft.rfft(waveform_table(wave, 16384)) * 2 / 16384
    k = np.arange(1, math.ceil(22050 / freq))[:, np.newaxis]
    gain = np.minimum(1, (22050 - k * freq) / rolloff) if rolloff else 1
    angle = 2 * np.pi * k * freq * np.arange(2000) / 44100
    a, b = coefficients[k].real, -coefficients[k].imag
    same(music.bandlimited_note(
        freq, waveform=wave, number_of_samples=2000, sample_rate=44100,
        rolloff_hz=rolloff),
        (gain * (a * np.cos(angle) + b * np.sin(angle))).sum(axis=0), 1e-4)


@pytest.mark.parametrize("size", [64, 1000])
def test_a_bandlimited_note_reads_its_table_in_straight_lines(size):
    """One period of the sum in `size` entries, of as many coefficients."""
    period = np.arange(size) / size
    coefficients = np.fft.rfft(waveform_table("sawtooth", size)) * 2 / size
    k = np.arange(1, min(math.ceil(4000 / 331.7), size // 2))[:, np.newaxis]
    angle = 2 * np.pi * k * period
    table = (coefficients[k].real * np.cos(angle)
             - coefficients[k].imag * np.sin(angle)).sum(axis=0)
    n = count(0.21, 8000)
    same(music.bandlimited_note(
        331.7, 0.21, "sawtooth", sample_rate=8000, table_size=size),
        np.interp(np.arange(n) * 331.7 / 8000 % 1, np.append(period, 1),
                  np.append(table, table[0])), 1e-9)


def test_a_stretch_takes_the_nearest_sample():
    sound = _RANDOM.uniform(-1, 1, 1000)
    expected = []
    for duration in (0.01, 0.05, 0.0227):
        n = count(duration, 44100)
        # No position here is halfway between two samples.
        nearest = np.floor(np.arange(n) * 1000 / n + 0.5).astype(int)
        expected.append(sound[np.minimum(nearest, 999)])
    same(music.stretches(sound, (0.01, 0.05, 0.0227), sample_rate=44100),
         np.hstack(expected))


@pytest.mark.parametrize("base, options", [
    (0.3, {"duration": 0.3}), (60 / 90, {"bpm": 90, "duration": 7}),
    (None, {"total_duration": 4, "bpm": 90, "duration": 7})])
def test_a_rhythm_is_the_same_written_either_way(base, options):
    """The parts of a tuplet divide it in proportion to them in one
    notation, and in inverse proportion in the other, which the docstring
    wrote as the first."""
    entries, parts = (4, 2, 0.5), (1, 1, 3)
    lasting = [4, 2, 0.5, 2]           # the last is a cell's span
    per_part = [y / 5 for y in parts]
    base_ = base or 4 / sum(lasting)
    same(music.rhythm_to_durations([*entries, (2, *parts)], **options),
         [x * base_ for x in entries] + [2 * base_ * y for y in per_part])

    lasting = [1 / x for x in (*entries, 2)]
    inverse = [1 / y / (1 + 1 + 1 / 3) for y in parts]
    base_ = base or 4 / sum(lasting)
    same(music.rhythm_to_durations(freqs=[*entries, (2, *parts)], **options),
         [base_ / x for x in entries] + [base_ / 2 * y for y in inverse])
