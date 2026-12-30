"""Time-stretching utilities for manipulating audio segments."""
from collections.abc import Iterable

import numpy as np
from numpy.typing import ArrayLike, NDArray
from music.utils import horizontal_stack
from ..._deprecation import under_old_names
from ..._rate import resolve_rate, sample_count, sample_numbers


def stretches(sonic_vector: ArrayLike,
              durations: Iterable[float] = (1, 4, 8, 12),
              sample_rate: int | None = None) -> NDArray[np.float64]:
    r"""
    Makes a sequence of squeezes of a fragment of sound.

    Parameters
    ----------
    sonic_vector : array_like
        The mono samples to repeat, or two-channel stereo samples in the
        form ``(2, samples)``. It was called ``x``, which still works, and
        warns.
    durations : iterable of numbers
        Durations in seconds for each repeat of the fragment.
    sample_rate : integer or None
        The sample rate in Hertz, used to read the fragment's length as a
        duration and so to work out how much each repeat is squeezed.
        None, the default, is the rate :func:`music.get_sample_rate` returns.

    Returns
    -------
    ndarray
        The repeats concatenated, mono or ``(2, nsamples)`` stereo
        according to the fragment, each as many samples as its duration
        lasts at ``sample_rate``. An empty fragment gives an empty result.

    Raises
    ------
    ValueError
        If any entry of ``durations`` is zero or negative. A duration of
        zero squeezes the fragment into no samples and a negative one
        reverses the step, so neither produces the repeat the caller
        asked for. Also if ``sample_rate`` is not positive, or the fragment
        is not mono or two-channel stereo.

    See Also
    --------
    horizontal_stack : repeats a sound as it is.
    rhythm_to_durations : durations from a rhythm, which this takes.

    Notes
    -----
    Each repeat is the whole fragment read faster or slower, as a tape
    played at another speed, so its pitch rises as it is squeezed and
    falls as it is stretched. Each sample is taken from the nearest
    position of the fragment, with neither interpolation nor filtering:
    a squeeze can fold partials past the Nyquist frequency back into the
    band, and a stretch holds each sample for several. It makes a rhythm,
    or a melody of speeds, out of any material. Of a fragment :math:`x` of
    :math:`\Lambda_x` samples, a repeat of :math:`\Lambda` is

    .. math::

        t_i = x_j, \qquad j = \min\left(\left\lfloor
        i \, \frac{\Lambda_x}{\Lambda} \right\rceil,
        \Lambda_x - 1\right),

    with :math:`\lfloor \cdot \rceil` the nearest whole number.

    Examples
    --------
    >>> asound = horizontal_stack(*[note_with_vibrato(freq=i, vibrato_freq=j)
    ...                           for i, j in zip([220,440,330,440,330],
    ...                                           [.5,15,6,5,30])])
    >>> s = stretches(asound)
    >>> s = stretches(asound,
    ...               durations=[.2, .3] * 10 + [.1, .2, .3, .4] * 8 +
    ...               [.5, 1.5, .5, 1., 5., .5, .25, .25, .5, 1., .5] * 2)
    >>> write_wav_mono(s, 'stretches.wav')

    """
    sample_rate = resolve_rate(sample_rate)
    fragment = np.array(sonic_vector)
    if fragment.ndim not in (1, 2) or (fragment.ndim == 2
                                       and fragment.shape[0] != 2):
        raise ValueError(
            "stretches accepts mono or stereo audio; expected a one-"
            f"dimensional array or shape (2, samples), got {fragment.shape}")
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive; got {sample_rate}")
    durations = tuple(durations)
    if any(duration <= 0 for duration in durations):
        raise ValueError("every duration in durations must be positive")

    length = fragment.shape[-1]
    if not durations:
        return fragment[..., :0]
    if length == 0:
        # Nothing to repeat; the step through it divided by its length.
        return fragment
    sound = []
    for ss in durations:
        # Whole samples, as every duration here is counted, each read from
        # the nearest sample of the fragment. Positions that rounded to
        # one past its end were dropped rather than held, so a repeat fell
        # short by half a fragment sample's worth of output: a ten-sample
        # fragment stretched to twelve seconds lost more than half of one.
        count = sample_count(ss, sample_rate)
        indexes = np.minimum(np.round(sample_numbers(count) * length / count),
                             length - 1).astype(np.int64)
        sound.append(fragment[..., indexes])
    return horizontal_stack(*sound)


stretches = under_old_names(stretches, x='sonic_vector')
