"""Opt-in band-limited wavetable oscillator.

The MASS-compatible :func:`music.note` intentionally reads an unfiltered
table. This module leaves its samples unchanged: filtering a table according
to the *fundamental* would alter that reference behavior. The static-pitch
oscillator here removes harmonics above Nyquist before wavetable lookup,
then linearly interpolates rather than truncating lookup positions.

It is not a cure for aliasing caused by later nonlinear processing,
modulation, clipping, or abrupt pulse gates. Dynamic pitch sweeps need
frequency-dependent filtering, not this constant-frequency oscillator.
"""

from functools import lru_cache

import numpy as np
from numpy.typing import NDArray

from ...utils import WAVEFORMS, waveform_table
from ..._rate import render_length, resolve_rate, sample_numbers, whole_count


@lru_cache(maxsize=128)
def _filtered_table(kind: str, freq: float, sample_rate: int,
                    table_size: int, rolloff_hz: float) -> NDArray[np.float64]:
    """FFT-low-pass one periodic primary waveform, cached by pitch."""
    spectrum = np.fft.rfft(waveform_table(kind, table_size))
    harmonic_hz = sample_numbers(len(spectrum)) * freq
    nyquist = sample_rate / 2
    if rolloff_hz:
        gain = np.clip((nyquist - harmonic_hz) / rolloff_hz, 0, 1)
    else:
        gain = (harmonic_hz < nyquist).astype(float)
    spectrum *= gain
    spectrum[0] = 0  # remove the sampled sawtooth's tiny DC offset
    table = np.fft.irfft(spectrum, n=table_size)
    table.flags.writeable = False
    return table


def bandlimited_note(
        freq: float = 220.0, duration: float = 2.0,
        waveform: str = "sine", number_of_samples: int | None = None,
        sample_rate: int | None = None, table_size: int = 16384,
        rolloff_hz: float = 0.0) -> NDArray[np.float64]:
    r"""Render a static-pitch periodic note with prefiltered harmonics.

    Parameters
    ----------
    freq : float
        Positive fundamental in Hz, strictly below Nyquist.
    duration : float
        Seconds, ignored when `number_of_samples` is given.
    waveform : {'sine', 'sawtooth', 'square', 'triangle'}
        A primary waveform. Arbitrary arrays are not accepted because
        their spectrum and source-pitch semantics are unknown.
    number_of_samples : int or None
        Overrides `duration` when given, matching `music.note`; zero is
        no samples.
    sample_rate : int or None
        Samples per second.
        None, the default, is the rate :func:`music.get_sample_rate` returns.
    table_size : int
        Resolution of the periodic prefiltered table: a whole number, at
        least 4.
    rolloff_hz : float
        Optional nonnegative linear transition width below Nyquist.
        The default zero keeps all allowed harmonics. A smooth rolloff
        avoids sudden harmonic changes between adjacent static pitches.

    Returns
    -------
    ndarray
        One-dimensional float64 samples. The method preserves the
        periodic waveform's fundamental, not its original peak level;
        truncated discontinuous waves may exhibit Gibbs overshoot.

    Raises
    ------
    ValueError
        For invalid sampling parameters, frequency, duration, table size,
        or waveform name.

    See Also
    --------
    note : the table read as MASS reads it, its high partials folding.
    render_oversampled : any generator without most of its folding: FM, a
                         glissando or a hard gate.

    Notes
    -----
    The note is the waveform's Fourier series, with the coefficients
    :math:`a_k` and :math:`b_k`, stopped below the Nyquist frequency:

    .. math::

        t_i = \sum_{0 < k f < f_s / 2} g_k \left[
        a_k \cos\left(2 \pi k f \frac{i}{f_s}\right)
        + b_k \sin\left(2 \pi k f \frac{i}{f_s}\right)\right], \qquad
        g_k = \min\left(1, \frac{f_s / 2 - k f}{R}\right),

    with :math:`R` for `rolloff_hz`; without one, every :math:`g_k` is 1.
    One period of that sum is made as a table of `table_size` entries,
    and read between them in a straight line.

    This is **opt-in**: `music.note` remains sample-identical to MASS.
    Band-limiting is frequency-dependent. Do not reuse one filtered
    table for glissandi or FM. Hard-gated isochronic envelopes, clipping,
    nonlinear effects and subsequent resampling can still introduce
    aliasing. Inspect downstream output separately.

    Examples
    --------
    >>> x = bandlimited_note(10000, duration=0.01, waveform="sawtooth")
    >>> x.shape
    (441,)
    """
    sample_rate = resolve_rate(sample_rate)
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    # Checked with the rest, rather than only where the table is built,
    # which a render of no samples never reaches: it accepted any name.
    if waveform not in WAVEFORMS:
        raise ValueError(
            f"unknown waveform {waveform!r}; expected one of "
            f"{list(WAVEFORMS)}")
    if not (0 < freq < sample_rate / 2):
        raise ValueError("freq must be positive and below Nyquist")
    if number_of_samples is not None and whole_count(number_of_samples) < 0:
        raise ValueError("number_of_samples cannot be negative")
    if number_of_samples is None and (not np.isfinite(duration)
                                      or duration < 0):
        raise ValueError("duration must be finite and nonnegative")
    if rolloff_hz < 0 or not np.isfinite(rolloff_hz):
        raise ValueError("rolloff_hz must be finite and nonnegative")
    # A fraction reached numpy's FFT, which refused it as a TypeError.
    if table_size < 4 or table_size != int(table_size):
        raise ValueError(
            f"table_size must be a whole number of at least 4; got "
            f"{table_size}")
    table_size = int(table_size)
    count = render_length(duration, sample_rate, number_of_samples)
    if not count:
        return np.empty(0, dtype=np.float64)

    table = _filtered_table(waveform, float(freq), sample_rate,
                            table_size, float(rolloff_hz))
    position = (np.remainder(sample_numbers(count) * freq / sample_rate, 1)
                * table_size)
    index = np.floor(position).astype(np.intp)
    fraction = position - index
    return (table[index] * (1 - fraction)
            + table[(index + 1) % table_size] * fraction)
