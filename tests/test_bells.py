"""Bells, held to the tuning Lehr gives and to their own decay times.

``examples/bells.py`` rings the Twenty All Over on struck bells
rather than on sine or triangle notes. What makes it a bell is the
table it is built from: the hum, prime, tierce, quint and nominal
at the ideal ratios to the strike note, each falling by 60 dB in
its own time. The ratios are Lehr's ideal tuning, 5:10:12:15:20 from
the hum to the nominal (Lehr 1986, "Partial groups in the bell
sound", J. Acoust. Soc. Am. 79(6), 2000-2011), transcribed here and
not read back off the example, so a wrong ratio there fails here.
The decay times are the example's own choice, so they are read from
it, and what is held is that each partial falls at its own.

The example is run once, as a reader runs it, and one strike is
then measured: the spectrum of the strike is searched around each
partial, and the level at each partial is measured again 1.5 s
later, where its T60 says how far it should have fallen.
"""

import contextlib
import io
import math
import pathlib
import runpy
import types

import numpy as np
import pytest

import music

EXAMPLE = (pathlib.Path(__file__).parent.parent / "examples"
           / "bells.py")

#: The rate the example runs at: the package's default, which a
#: script that sets none gets.
RATE = 44100

#: The names of the example this file reads.
NAMES = ("PARTIALS", "strike", "BELLS", "rows", "sound", "BLOW",
         "TAIL")

#: Lehr's ideal tuning, 5:10:12:15:20 from the hum to the nominal, as
#: ratios to the strike note, the prime.
LEHR = tuple(zip(("hum", "prime", "tierce", "quint", "nominal"),
                 (n / 10 for n in (5, 10, 12, 15, 20))))


@pytest.fixture(scope="module")
def bells(tmp_path_factory):
    """The example, run once: its names and the file it writes."""
    folder = tmp_path_factory.mktemp("bells")
    printed = io.StringIO()
    with pytest.MonkeyPatch.context() as patch, \
            music.set_sample_rate(RATE):
        patch.chdir(folder)
        with contextlib.redirect_stdout(printed):
            names = runpy.run_path(str(EXAMPLE))
        written = folder / "bells.wav"
        assert written.exists(), "the example wrote no bells.wav"
        sound, rate = music.read_audio(str(written), True)
    lacking = [name for name in NAMES if name not in names]
    assert not lacking, (
        f"the example no longer binds {lacking}; this file reads "
        f"those names to check what the example renders")
    return types.SimpleNamespace(
        printed=printed.getvalue(), written=sound, rate=rate,
        **{name: names[name] for name in NAMES})


def _peak(samples, expected, rate=RATE):
    """The strongest spectral bin within 3% of `expected`.

    The spectrum is padded to 2**18 points, so a bin is a sixth of
    a hertz however short the segment measured is.
    """
    size = 1 << 18
    spectrum = np.abs(np.fft.rfft(samples * np.hanning(len(samples)),
                                   size))
    freqs = np.fft.rfftfreq(size, 1 / rate)
    nearby = (freqs >= expected * 0.97) & (freqs <= expected * 1.03)
    index = np.where(nearby)[0][np.argmax(spectrum[nearby])]
    return freqs[index], spectrum[index], spectrum.max()


def test_the_example_tunes_its_partials_as_lehr_does(bells):
    """The example's ratios are Lehr's, name for name."""
    assert [(name, ratio) for name, ratio, _t60 in bells.PARTIALS] \
        == list(LEHR)


def test_one_strike_puts_each_partial_where_lehr_puts_it(bells):
    """The spectrum of one strike, searched at each published ratio.

    A strike note of 440 Hz puts the hum at 220, the prime at 440,
    the tierce at 528, the quint at 660 and the nominal at 880.
    The first two seconds are measured, while every partial is
    still sounding; a padded bin is a sixth of a hertz, so each
    peak is held to within a hertz of where the tuning puts it,
    and to a real share of the strongest peak, not a sidelobe.
    """
    samples = bells.strike(440.0, duration=4.0, sample_rate=RATE)
    segment = samples[:2 * RATE]
    for name, ratio in LEHR:
        expected = 440.0 * ratio
        measured, magnitude, strongest = _peak(segment, expected)
        assert abs(measured - expected) <= 1.0, name
        assert magnitude > 0.05 * strongest, name


def test_each_partial_falls_at_its_own_rate(bells):
    """Each partial's level 1.5 s on is down by 60 * 1.5 / T60 dB.

    The same half-second at the strike and from 1.5 s to 2 s in:
    an exponential partial crosses both windows with the same
    shape, scaled by ``exp(-ln(1000) * 1.5 / T60)``, so the fall
    in decibels at its own frequency is the example's decay time
    restated. Held to 2 dB, against the hum's 1.7 dB fall and
    the nominal's 30 dB over the same span.
    """
    samples = bells.strike(440.0, duration=4.0, sample_rate=RATE)
    early = samples[:RATE // 2]
    late = samples[3 * RATE // 2:2 * RATE]
    for name, ratio, t60 in bells.PARTIALS:
        expected = 440.0 * ratio
        _f, before, _s = _peak(early, expected)
        _f, after, _s = _peak(late, expected)
        fallen = 20 * math.log10(before / after)
        assert abs(fallen - 60 * 1.5 / t60) <= 2.0, name


def test_the_example_rings_the_twenty_all_over(bells):
    """Twenty changes on five bells, back into rounds, bells.wav.

    The rows are the bells in rounds at both ends, each row a
    permutation of the five primes, and the file is one strike
    per blow at the example's spacing with its tail ringing on:
    105 blows, the last tail still to run. Its first blow, before
    the second bell speaks, already carries the treble's five
    partials at Lehr's ratios.
    """
    assert len(bells.rows) == 21
    assert bells.rows[0] == list(bells.BELLS)
    assert bells.rows[-1] == bells.rows[0]
    for row in bells.rows:
        assert sorted(row) == sorted(bells.BELLS)

    blows = len(bells.rows) * len(bells.BELLS)
    expected = (blows - 1) * bells.BLOW + bells.TAIL
    assert abs(len(bells.written) / bells.rate - expected) <= 0.01
    assert bells.rate == RATE
    assert 0 < np.max(np.abs(bells.written)) <= 1.0

    first = bells.written[:int(0.4 * RATE)]
    for name, ratio in LEHR:
        expected_freq = bells.BELLS[0] * ratio
        measured, _magnitude, _strongest = _peak(first, expected_freq)
        assert abs(measured - expected_freq) <= 1.0, name
