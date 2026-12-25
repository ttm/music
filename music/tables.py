"""Provides tables for waveform lookup.

This module contains the `PrimaryTables` class, which allows the creation of
sine, triangle, square, and saw wave periods with a given number of samples.
It also provides a method to visualize these waveform tables. And
`waveform_from_recording` takes a period out of a recorded sound, for a
table no equation gives.

Examples
--------
To create and visualize waveform tables:

>>> from music import PrimaryTables
>>> PrimaryTables.__module__  # confirm correct package name
'music.tables'
>>> primary_tables = PrimaryTables()
>>> primary_tables.draw_tables()  # doctest: +SKIP

In this module:

* ``PrimaryTables`` -- provides primary tables for waveform lookup.
* ``waveform_from_recording`` -- one period of a recorded sound.
"""
import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._rate import resolve_rate, whole
from ._warn import warn
from .utils import LAMBDA_TILDE, waveform_table

_SEMITONE = 2 ** (1 / 12)


class PrimaryTables:
    """Provides primary tables for waveform lookup.

    This class creates sine, triangle, square, and saw wave periods
    with a given number of samples.

    Parameters
    ----------
    size : int, optional
        The number of samples for each waveform table, by default 2048.

    Attributes
    ----------
    sine : ndarray
        The sine wave table.
    triangle : ndarray
        The triangle wave table.
    square : ndarray
        The square wave table.
    saw : ndarray
        The sawtooth wave table.
    size : int
        The number of samples for each waveform table.

    See Also
    --------
    waveform_table : one of these waveforms, as an array, and the equation
                     of each.

    Examples
    --------
    >>> primary_tables = PrimaryTables()
    >>> primary_tables.size
    2048
    >>> primary_tables.draw_tables()  # doctest: +SKIP
    """
    def __init__(self, size: int = 2048) -> None:
        """Initialize the PrimaryTables class.

        Parameters
        ----------
        size : int, optional
            The number of samples for each waveform table, by default 2048.
        """
        self.make_tables(size)

    def make_tables(self, size: int) -> None:
        """Create waveform tables.

        Parameters
        ----------
        size : int
            The number of samples for each waveform table. It becomes the
            object's ``size``, which :meth:`draw_tables` fits its axes to.
        """
        self.size = size
        self.sine = waveform_table("sine", size)
        self.saw = waveform_table("sawtooth", size)
        self.square = waveform_table("square", size)
        self.triangle = waveform_table("triangle", size)

    def draw_tables(self) -> None:
        """Draw the four waveform tables on one pair of axes, each named.

        Raises
        ------
        ImportError
            If matplotlib is not installed. Install it with
            ``pip install 'music[plot]'``.

        Notes
        -----
        matplotlib is imported when this is called, not with the package:
        nothing else here needs it.

        The examples are marked ``+SKIP``: ``show()`` blocks on a window,
        so a doctest run would hang rather than fail.

        Examples
        --------
        >>> PrimaryTables(size=64).draw_tables()  # doctest: +SKIP

        """
        try:
            from matplotlib import pyplot
        except ImportError:
            raise ImportError(
                "draw_tables needs matplotlib, which is not installed. "
                "Install it with: pip install 'music[plot]'") from None

        # pyplot rather than pylab, which matplotlib discourages; and a
        # legend, without which four lines of one style were four
        # unnamed lines.
        pyplot.plot(self.sine, "-o", label="sine")
        pyplot.plot(self.saw, "-o", label="sawtooth")
        pyplot.plot(self.square, "-o", label="square")
        pyplot.plot(self.triangle, "-o", label="triangle")
        pyplot.xlim(-self.size * 0.1, self.size * 1.1)
        pyplot.ylim(-1.1, 1.1)
        pyplot.legend()
        pyplot.show()


def _harmonics(sound: NDArray[np.float64], turn: float, count: int
               ) -> tuple[NDArray[np.complex128], float]:
    """The constant and `count` harmonics that come closest to a sound.

    `turn` is how much of a period the first harmonic goes through from one
    sample to the next, and the sound is counted from its middle. Returns
    each harmonic's level, a complex number whose angle is the phase of its
    cosine there, and the energy they and the constant account for.
    """
    i = np.arange(len(sound)) - (len(sound) - 1) / 2
    step = np.exp(2j * np.pi * turn * i)
    harmonic = np.ones(len(sound), complex)
    held = np.empty(count + 1, complex)
    for k in range(count + 1):
        held[k] = harmonic @ sound
        harmonic *= step
    # Counted from the middle a cosine is even and a sine is odd, so the two
    # kinds share nothing, and each is solved for alone. What two harmonics
    # of a kind share is a sum of cosines, which this gives without summing.
    half = np.pi * turn * np.arange(1, 2 * count + 1)
    shared = np.append(len(sound),
                       np.sin(len(sound) * half) / np.sin(half))
    order = np.arange(count + 1)
    apart = shared[np.abs(order[:, None] - order)]
    together = shared[order[:, None] + order]
    cosines = np.linalg.solve(apart + together, 2 * held.real)
    sines = np.linalg.solve((apart - together)[1:, 1:], 2 * held.imag[1:])
    return (cosines[1:] - 1j * sines,
            cosines @ held.real + sines @ held.imag[1:])


def _room(turn: float) -> int:
    """How many harmonics leave half their frequency below the Nyquist one.

    Nearer than that, one and its image above come too close to tell apart
    in a few periods.
    """
    return int((1 / turn - 1) / 2)


def _nearest_pitch(sound: NDArray[np.float64], turn: float, periods: float
                   ) -> float:
    """The `turn`, within a semitone, whose harmonics come closest to a sound.

    The more harmonics are asked, the more finely they tell one pitch from
    the next, and the more pitches look right to them that are not. So the
    first eight choose among pitches a semitone either way, too few to
    mistake one harmonic for another, or as many of them as a pitch has room
    for. Then twice as many each time, up to all there are, climb from there
    to where they hold the most, by ever smaller steps, and the top of the
    parabola through three pitches is between them.
    """
    step = turn / (64 * periods)
    reach = math.ceil((_SEMITONE - 1) * turn / step)
    pitches = turn * _SEMITONE ** (np.arange(-reach, reach + 1) / reach)
    lowest, highest = pitches[0] - step, pitches[-1] + step
    turn = max(pitches, key=lambda one: _harmonics(sound, one,
                                                   min(8, _room(one)))[1])
    # Counted a few steps lower, where there may be room for one more: the
    # first eight may miss the pitch by as much.
    doublings = math.ceil(math.log2(max(_room(turn - 3 * step) / 8, 1)))
    for stage in range(doublings + 4):
        count = min(8 * 2 ** stage, _room(turn - 3 * step))

        def held(one: float) -> float:
            return _harmonics(sound, one, count)[1]

        below, here, above = held(turn - step), held(turn), held(turn + step)
        # The harmonics that have just joined may hold the most some steps
        # away, as the upper ones of a stiff string do, which run sharp.
        while here < max(below, above):
            if not lowest <= turn <= highest:
                return turn
            if below < above:
                turn += step
                below, here, above = here, above, held(turn + step)
            else:
                turn -= step
                below, here, above = held(turn - step), below, here
        turn += step * (above - below) / (2 * (2 * here - below - above))
        step /= 2 if stage < doublings else 8
    return turn


def waveform_from_recording(
        sonic_vector: ArrayLike, freq: float, at: float | None = None,
        periods: int = 8, size: int = LAMBDA_TILDE,
        max_harmonics: int | None = None,
        sample_rate: int | None = None) -> NDArray[np.float64]:
    r"""One period of a recorded sound, as a table every routine can read.

    The period is made of the harmonics of the sound's pitch, as they come
    closest to a stretch of it. So it takes every period of the stretch into
    account, closes on itself without a jump, and leaves out what does not
    repeat with the pitch: a bow's noise, a hum, a bell's partials.

    Parameters
    ----------
    sonic_vector : array_like
        The recording, of one channel, as :func:`read_audio` returns it.
    freq : float
        The frequency of the recorded note in Hertz, to within a semitone,
        for which the note's name is enough. The frequency used is the one
        within a semitone of it whose harmonics come closest to the sound.
    at : float or None
        Where the stretch is in the recording: its middle, in seconds.
        None, the default, is the middle of the recording.
    periods : integer
        How many periods the stretch lasts, at least 2. More of them average
        more of the noise away. Fewer follow a sound that is changing, and
        keep more of a stiff string's upper partials, which run sharp of its
        harmonics.
    size : integer
        The number of samples in the period: 16,384 by default, the size of
        the package's own tables.
    max_harmonics : integer or None
        How many harmonics the table keeps, from the first. Those of a note
        that pass the Nyquist frequency fold back into the band, and
        ``int(sample_rate / 2 / f)`` do not, for a note at ``f`` hertz.
        None, the default, keeps all that the recording and the table hold.
    sample_rate : integer or None
        The recording's sample rate.
        None, the default, is the rate :func:`music.get_sample_rate` returns.

    Returns
    -------
    ndarray
        `size` samples spanning one period, with no constant and a greatest
        magnitude of 1. Its first harmonic is a sine, which starts at zero
        and rises, so tables taken from other moments or other notes line up
        with it, and can be faded one into another.

    Raises
    ------
    ValueError
        If the recording is not of one channel; `freq` is not positive, or
        is above 0.3 of the sample rate; the stretch runs past the
        recording, is silent, or holds a sample that is no finite number; or
        `periods`, `size` or `max_harmonics` is not a whole number, of at
        least 2, 4 and 1.

    Warns
    -----
    UserWarning
        If less than half of the sound there is harmonics, as with a wrong
        `freq` or a sound that has no pitch, or its pitch is further than a
        semitone from `freq`.

    See Also
    --------
    read_audio : the recording, and its sample rate.
    waveform_table : a period of a sine, a sawtooth, a square or a triangle.
    note : a table read at a frequency, as every oscillator reads one.
    render_oversampled : keeps a table's harmonics from folding where the
                         pitch moves.

    Notes
    -----
    Of the recording's samples, let :math:`r_i` be the :math:`M` that make
    the stretch, and :math:`t_i` the seconds from its middle. A constant
    :math:`c`, a frequency :math:`f` within a semitone of `freq`, and the
    levels :math:`a_k` and :math:`b_k` of its harmonics are those that leave
    the least of it,

    .. math::

        \min_{f, c, a, b} \sum_{i=0}^{M-1} \left( r_i - c
        - \sum_{k=1}^{K} \left[ a_k \cos(2 \pi k f t_i)
        + b_k \sin(2 \pi k f t_i) \right] \right)^2, \qquad
        K = \left\lfloor \frac{f_s - f}{2 f} \right\rfloor,

    where the last harmonic is at least half of :math:`f` below the Nyquist
    frequency. The least is looked for around the pitch whose first eight
    harmonics leave the least, and in a very noisy recording a pitch apart
    from it may leave a little less. Sample :math:`j` of the table's
    :math:`\tilde{\Lambda}`, `size`, is

    .. math::

        \tilde{l}_j = \frac{1}{m} \sum_{k=1}^{K'} \left[
        a_k \cos(k \theta_j) + b_k \sin(k \theta_j) \right], \qquad
        \theta_j = 2 \pi \frac{j}{\tilde{\Lambda}} + \theta,

    with :math:`\theta` the phase where the first harmonic is zero and
    rising, :math:`m` the sum's greatest magnitude, and :math:`K'` the least
    of :math:`K`, `max_harmonics` and the :math:`(\tilde{\Lambda} - 1) / 2`
    that so many samples hold.

    The article's ``eq:sampleandoFormaDeOnda`` repeats a period of a
    recording as it was cut. One seldom lasts a whole number of samples, and
    no two are alike, so repeating it adds a jump at the end of each, and
    the noise of one to them all.

    Only the timbre is taken. How the note began, faded and moved is left to
    :func:`adsr`, :func:`note_with_vibrato` and the rest.

    Examples
    --------
    A recording that has two harmonics, a little sharp of A3:

    >>> t = np.arange(44100) / 44100
    >>> recording = (np.sin(2 * np.pi * 221.3 * t)
    ...              + 0.5 * np.sin(2 * np.pi * 442.6 * t + 1))
    >>> table = waveform_from_recording(recording, 220)
    >>> levels = np.abs(np.fft.rfft(table))
    >>> [round(float(level / levels[1]), 6) for level in levels[1:4]]
    [1.0, 0.5, 0.0]

    Any note can have its timbre:

    >>> s = note_with_vibrato(330, 2, waveform_table=table)
    """
    sample_rate = resolve_rate(sample_rate)
    sound = np.asarray(sonic_vector, dtype=np.float64)
    if sound.ndim != 1:
        raise ValueError(
            f"the recording must have one channel; got shape {sound.shape}: "
            f"give one of them, or their mean")
    if not 0 < freq <= 0.3 * sample_rate:
        raise ValueError(
            f"freq must be positive and at most 0.3 of the sample rate, "
            f"{0.3 * sample_rate:g} Hz; got {freq}")
    if max_harmonics is None:
        max_harmonics = size              # more than such a table can hold
    for name, value, least in (("periods", periods, 2), ("size", size, 4),
                               ("max_harmonics", max_harmonics, 1)):
        if (whole(value) or 0) < least:
            raise ValueError(
                f"{name} is a whole number of at least {least}; got "
                f"{value!r}")

    length = round(periods * sample_rate / freq)
    middle = len(sound) / 2 if at is None else at * sample_rate
    latest = len(sound) - length
    if not -0.5 <= middle - length / 2 <= latest + 0.5:
        raise ValueError(
            f"{periods} periods of {freq:g} Hz last "
            f"{length / sample_rate:.3g} s, and around "
            f"{middle / sample_rate:.3g} s they run past the recording, "
            f"which lasts {len(sound) / sample_rate:.3g} s")
    first = min(max(round(middle - length / 2), 0), latest)
    stretch = sound[first:first + length]
    if not np.isfinite(stretch).all():
        raise ValueError("the recording holds a sample there that is not a "
                         "finite number")
    if np.ptp(stretch) == 0:
        raise ValueError(
            f"the recording is silent at {middle / sample_rate:.3g} s")

    # The harmonics are fitted beside a constant, which a recording may have
    # far more of than of them: it is taken off first, or the pitches would
    # be told apart by the last digits of its energy.
    stretch = stretch - stretch.mean()
    stretch /= np.abs(stretch).max()
    turn = _nearest_pitch(stretch, freq / sample_rate, periods)
    levels, energy = _harmonics(stretch, turn, _room(turn))
    # Of a noise, 2 K harmonics take their share of its M samples, half of
    # it for two periods. So what is left is weighed by the samples left.
    left = ((stretch @ stretch - energy) / (length - 2 * _room(turn) - 1)
            / np.var(stretch, ddof=1))
    if left > 0.5:
        warn(f"the harmonics of {turn * sample_rate:.5g} Hz make up "
             f"{max(1 - left, 0):.0%} of the recording at "
             f"{middle / sample_rate:.3g} s, and the rest is not in the "
             f"table: is that its pitch?")
    elif not 1 / _SEMITONE <= turn * sample_rate / freq <= _SEMITONE:
        warn(f"the recording's pitch at {middle / sample_rate:.3g} s is more "
             f"than a semitone from {freq:g} Hz: give a freq nearer to it")

    levels = levels[:min((size - 1) // 2, max_harmonics)]
    k = np.arange(1, len(levels) + 1)
    # A sine is a cosine a quarter of a turn late: the first harmonic is
    # brought there, and each other one by as many times as much.
    late = np.angle(levels[0]) + np.pi / 2
    spectrum = np.zeros(size // 2 + 1, complex)
    spectrum[k] = levels * np.exp(-1j * k * late)
    table = np.fft.irfft(spectrum, size)
    return table / np.abs(table).max()
