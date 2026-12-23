"""Core audio processing utilities reused across the package."""
import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..utils import _two_channels


def _scaled(values, factor):
    """Divide by `factor`, or return silence when there is nothing to scale.

    A constant signal has no dynamic range: once its offset is removed it
    is silence, and the scale factor is zero. Dividing anyway filled the
    result with NaN.
    """
    if factor == 0:
        return np.zeros_like(values, dtype=np.float64)
    return values / factor


def normalize_mono(sonic_vector: ArrayLike,
                   remove_bias: bool = True) -> NDArray[np.float64]:
    r"""
    Normalize a mono sonic vector.

    The final array will have values only between -1 and 1.

    Parameters
    ----------
    sonic_vector : array_like
        A (nsamples,) shaped array.
    remove_bias : boolean
        If True (default), subtract the mean and divide by the larger of the
        two peaks, which preserves the waveform's shape. If False, map
        [min, max] onto [-1, 1] affinely, which fills the range but stretches
        an asymmetric waveform. Either way the result is normalized; this
        chooses how.

    Returns
    -------
    s : ndarray
        A numpy array with values between -1 and 1.

    Raises
    ------
    ValueError
        If the sonic vector is empty. A zero duration renders zero
        samples throughout this package and the sequence operations
        carry one through as the identity it is, so an empty array
        arriving here means a duration computed as zero upstream. This
        is where an empty sound stops being something anyone can act on,
        so this is where it is said; numpy used to report it as a
        zero-size reduction, which names the line rather than the
        mistake.

    See Also
    --------
    normalize_stereo : the same for two channels.
    write_wav_mono : which normalizes what it writes unless told not to.

    Notes
    -----
    With :math:`\bar{t}` the mean of the samples :math:`t_i`, the result
    is

    .. math::

        t'_i = \frac{t_i - \bar{t}}{\max_j |t_j - \bar{t}|}
        \quad \text{or} \quad
        t'_i = 2 \, \frac{t_i - \min_j t_j}
        {\max_j t_j - \min_j t_j} - 1,

    the second with `remove_bias` false. A sound whose samples are all
    the same is silence either way.

    Examples
    --------
    >>> normalize_mono([-1., -.5, 0., .5, 1.])  # already normalized
    array([-1. , -0.5,  0. ,  0.5,  1. ])
    >>> normalize_mono([0., 1., 2.])  # centred, then scaled
    array([-1.,  0.,  1.])

    """
    t = np.array(sonic_vector, dtype=np.float64)
    if t.size == 0:
        raise ValueError(
            "there is nothing here to normalize: the sonic vector is "
            "empty. A zero duration renders zero samples throughout this "
            "package, and the sequence operations carry one through as "
            "the identity it is -- so an empty array reaching here means "
            "a duration computed as zero somewhere upstream. numpy used "
            "to report this as a zero-size reduction, which named the "
            "line rather than the mistake.")
    if t.max() == t.min():
        # Constant, including all-zero: silence once the offset is gone.
        return np.zeros_like(t)
    if remove_bias:
        s = t - t.mean()
        return _scaled(s, max(s.max(), -s.min()))
    return ((t - t.min()) / (t.max() - t.min())) * 2. - 1.


def normalize_stereo(sonic_vector: ArrayLike, remove_bias: bool = True,
                     normalize_sep: bool = False) -> NDArray[np.float64]:
    r"""
    Normalize a stereo sonic vector.

    The final array will have values only between -1 and 1.

    Parameters
    ----------
    sonic_vector : array_like
        A (2, nsamples) shaped array. A one-dimensional array, or a single
        row, is taken as mono and given two identical channels.
    remove_bias : boolean
        If True (default), subtract each channel's mean before scaling.
        If False, map the sample range affinely onto [-1, 1], using each
        channel's range when ``normalize_sep`` is True and the combined
        range otherwise.
    normalize_sep : boolean
        Set to True if each channel should be normalized separately.
        If False (default), the arrays will be rescaled in the same proportion
        (preserves loudness proportion). A channel that does not move is
        silence either way.

    Returns
    -------
    sv_normalized : ndarray
        A numpy array with values between -1 and 1.

    Raises
    ------
    ValueError
        If the sonic vector is empty; see :func:`normalize_mono` for what
        an empty render means. Or if it has more than two channels: this
        normalized the first two and returned the rest as they were.
        :func:`music.convert_to_stereo` folds them into two.

    See Also
    --------
    normalize_mono : the same for one channel.
    write_wav_stereo : which normalizes what it writes unless told not to.

    Notes
    -----
    Each channel :math:`c` loses its own mean :math:`\bar{t}_c`, and both
    are divided by the one peak that is left, so one stays as loud beside
    the other as it was:

    .. math::

        t'_{c,i} = \frac{t_{c,i} - \bar{t}_c}
        {\max_{k,j} |t_{k,j} - \bar{t}_k|}.

    With `remove_bias` false, the smallest and the largest sample of the
    two channels go to -1 and 1 as :func:`normalize_mono` writes it. With
    `normalize_sep` each channel is normalized by itself, as
    :func:`normalize_mono` would.

    Examples
    --------
    >>> quiet = np.vstack([note(220, 0.1) * 0.1, note(330, 0.1) * 0.4])
    >>> loudest = float(abs(normalize_stereo(quiet)).max())
    >>> round(loudest, 6)
    1.0
    >>> apart = normalize_stereo(quiet, normalize_sep=True)
    >>> [round(float(abs(channel).max()), 6) for channel in apart]
    [1.0, 1.0]
    """
    if np.size(sonic_vector) == 0:
        raise ValueError(
            "there is nothing here to normalize: the sonic vector is "
            "empty. See normalize_mono for what an empty render means.")
    # A copy, in float64, with a mono vector given two identical channels.
    # Indexing one as though it were a channel pair read its first two
    # *samples* as the channels, and since the mean of a scalar is itself,
    # silently zeroed them.
    sv_copy = _two_channels(sonic_vector, "normalize_stereo")
    if sv_copy.max() == sv_copy.min():
        # Constant, including all-zero: silence once the offset is gone.
        return np.zeros_like(sv_copy)

    if remove_bias:
        sv_normalized = sv_copy
        sv_normalized[0] = sv_normalized[0] - sv_normalized[0].mean()
        sv_normalized[1] = sv_normalized[1] - sv_normalized[1].mean()
        if normalize_sep:
            for channel in (0, 1):
                values = sv_normalized[channel]
                sv_normalized[channel] = _scaled(
                    values, max(values.max(), -values.min())
                )
        else:
            sv_normalized = _scaled(
                sv_normalized,
                max(sv_normalized.max(), -sv_normalized.min())
            )
    else:
        if normalize_sep:
            for channel in (0, 1):
                values = sv_copy[channel]
                spread = values.max() - values.min()
                # A channel that does not move is silence, as a sound that
                # does not move is to normalize_mono. Mapped onto [-1, 1]
                # it sat at -1: a silent channel became a full-scale
                # offset.
                sv_copy[channel] = ((values - values.min()) / spread * 2 - 1
                                    if spread else 0)
            sv_normalized = sv_copy
        else:
            # A shared affine map needs the combined range: individually
            # narrow channels can still have widely separated offsets.
            amplitude = sv_copy.max() - sv_copy.min()
            sv_copy = _scaled(sv_copy - sv_copy.min(), amplitude)
            sv_normalized = sv_copy * 2 - 1
    return sv_normalized
