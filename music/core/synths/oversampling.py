"""Oversample existing synthesis routines, then filter before decimation.

This is opt-in: none of the MASS-compatible synthesis functions change.
Oversampling reduces spectral folding caused by fast modulations, hard gates
and nonlinear *renderers*, but does not undo aliasing in an input waveform
that was already sampled at the target rate.

See `music.bandlimited_note` for static periodic waveforms, which avoids
the oversampling cost. For time-varying FM and isochronic gates, use
`render_oversampled` on the *whole generator* instead of oversampling a
WAV that has already aliased.
"""

from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from ..._rate import render_length, resolve_rate, whole, whole_count


def render_oversampled(
        renderer: Callable[..., ArrayLike], *,
        duration: float = 2.0,
        sample_rate: int | None = None,
        number_of_samples: int | None = None,
        factor: int = 4,
        **parameters: Any) -> NDArray[np.float64]:
    """Render at a higher sampling rate, low-pass, then downsample.

    The renderer must accept `number_of_samples` and `sample_rate`, as
    `music.note_with_fm`, `music.note_with_glissando`, and
    `music.isochronic_tones` do. It must return samples with time on
    the last axis, either mono `(N,)` or channels-first `(C, N)`.

    Parameters
    ----------
    renderer : callable
        A sound generator. It is called once at the oversampled rate.
        Supply nonlinear operations *inside* it, before decimation.
    duration : float
        Output duration in seconds, used when `number_of_samples` is not
        given.
    sample_rate : int or None
        Requested output sampling rate in Hz.
        None, the default, is the rate :func:`music.get_sample_rate` returns.
    number_of_samples : int or None
        Exact output sample count, overriding duration when given; zero
        is no samples.
    factor : int
        Oversampling multiplier, an integer from 2 to 16.
    **parameters
        Passed to renderer unchanged, except the sample count and rate.

    Returns
    -------
    ndarray
        Mono or channels-first float64 samples, at exactly the requested
        count. No peak normalization is applied: preserve output levels.

    Raises
    ------
    ValueError
        On invalid sizes, non-finite samples, or wrong renderer shape.
    ImportError
        If SciPy is missing. Install with `pip install 'music[antialias]'`.

    See Also
    --------
    bandlimited_note : a waveform at one fixed pitch, without this cost.

    Notes
    -----
    Decimates with `scipy.signal.resample_poly` through a Kaiser-window
    low-pass that is flat to within 0.0001 dB up to 90 % of the output's
    Nyquist frequency and about 100 dB down from that frequency up. What
    the render makes above the output's band is removed rather than
    folded into it, except what folds at the higher rate already; the
    top tenth of the band is the price. The first and last 64 or so
    samples are filtered against the silence beyond the render.
    Filtering smooths intentional hard edges; alias suppression and an
    infinitely sharp pulse are incompatible at finite sample rate.
    Always benchmark audio quality and CPU/memory costs for your use case.

    Examples
    --------
    >>> from music import isochronic_tones
    >>> signal = render_oversampled(
    ...     isochronic_tones, sample_rate=48000, duration=.02,
    ...     carrier_freq=12000, pulse_rate=100)
    >>> signal.shape
    (960,)
    """
    # Whole numbers, NumPy's included: `isinstance(..., int)` refused a
    # rate, a count or a factor that came out of an array, each in words
    # that were true of it.
    rate = whole(resolve_rate(sample_rate))
    if rate is None or rate <= 0:
        raise ValueError("sample_rate must be a positive integer")
    times = whole(factor)
    if times is None or not 2 <= times <= 16:
        raise ValueError("factor must be an integer between 2 and 16")
    # A count that is whole is whole as a float too, as it is to every
    # routine this renders; whole() refused 5.0, which note() takes.
    if number_of_samples is not None and whole_count(number_of_samples) < 0:
        raise ValueError("number_of_samples must be nonnegative integer")
    if not np.isfinite(duration) or duration < 0:
        raise ValueError("duration must be finite and nonnegative")
    count = render_length(duration, rate, number_of_samples)
    if count == 0:
        return np.empty(0, dtype=np.float64)
    if count * times > 50_000_000:
        raise ValueError("oversampled render exceeds 50 million frames")

    try:
        from scipy.signal import resample_poly
    except ImportError as exc:
        raise ImportError(
            "render_oversampled needs SciPy; "
            "pip install 'music[antialias]'") from exc

    raw = np.asarray(
        renderer(number_of_samples=count * times,
                 sample_rate=rate * times, **parameters),
        dtype=np.float64)
    if raw.ndim not in (1, 2) or raw.shape[-1] != count * times:
        raise ValueError(
            "renderer must return (N,) or (channels, N), with "
            "exactly number_of_samples on the last axis")
    if not np.isfinite(raw).all():
        raise ValueError("renderer returned non-finite audio samples")
    result = resample_poly(raw, up=1, down=times, axis=-1,
                           window=_decimation_filter(times))
    return np.asarray(result[..., :count], dtype=np.float64)


def _decimation_filter(factor: int) -> NDArray[np.float64]:
    """The low-pass a render at ``factor`` times the rate is decimated by.

    Flat to within 0.0001 dB up to 90 % of the output's Nyquist frequency
    and about 100 dB down from that frequency up, so that what lies above
    the output's band is removed, not folded into it. ``resample_poly``'s
    own filter centres its transition on the Nyquist frequency instead:
    it passes a line 5 % above it at -10.5 dB, to fold, and takes 1.3 dB
    from one at 90 %.
    """
    from scipy.signal import firwin, kaiserord

    taps, beta = kaiserord(100, 0.1 / factor)
    return firwin(taps | 1, 0.95 / factor, window=("kaiser", beta))
