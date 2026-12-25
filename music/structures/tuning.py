"""The tuning of a ring of bells, as *Tintinnalogia* gives it.

References
----------
.. [1] Duckworth, Richard, and Fabian Stedman. *Tintinnalogia, or, The
       Art of Ringing*, 1668.
       https://www.gutenberg.org/files/18567/18567-h/18567-h.htm
"""

import math

from .._rate import whole
from ..theory.scales import DIATONIC_STEPS
from ..utils import pitch_to_freq

__all__ = ['bell_tuning']


def bell_tuning(n: int, tenor: float = 220.0) -> list[float]:
    r"""The frequencies of ``n`` bells, from the treble to the tenor.

    *Tintinnalogia* [1]_ tunes a ring from the tenor, the biggest bell,
    upwards: "begin at the Tenor, or biggest Bell, and count 3 whole
    Notes, then a half Note, or Sharp, 3 whole Notes, then a half Note,
    or Sharp; and so on, until you come to the least Bell or Treble".
    That is a major scale with the tenor as its tonic, continued past
    one octave when the ring is big enough, and bells are numbered
    from the treble down, so the frequencies come back in that order.

    Parameters
    ----------
    n : integer
        How many bells are in the ring, the tenor included.
    tenor : float, optional
        The frequency in Hertz of the tenor, the lowest and biggest
        bell. By default 220. A tenor of 1 gives each bell's ratio to
        the tenor.

    Returns
    -------
    list of floats
        The frequencies in Hertz, from the treble, the highest and
        least bell, down to the tenor, which is last and is ``tenor``
        itself.

    Raises
    ------
    ValueError
        If ``n`` is not a positive whole number of bells, or ``tenor``
        is not a positive and finite frequency.

    See Also
    --------
    pitch_to_freq : turns semitone counts into frequencies.
    scale : the major scale these bells are spaced by.
    PlainChanges : permutes a tuning like this one into a peal.
    tuning_ambience : holds a tuning like this one as a drone.

    Notes
    -----
    The spacing is equal temperament, which is what
    :func:`~music.pitch_to_freq` computes. Counted up from the tenor, at
    :math:`f_0`, the bells are at

    .. math::

        f_k = f_0 \, 2^{s_k / 12}, \qquad
        s = 0, 2, 4, 5, 7, 9, 11, 12, 14, \ldots

    A real bell is neither tempered nor just: its partials are inharmonic
    and its strike note is a virtual pitch, so this is the rule the book
    states, without a claim about any one bell's partials.

    References
    ----------
    .. [1] Duckworth, Richard, and Fabian Stedman. *Tintinnalogia, or,
           The Art of Ringing*, 1668.
           https://www.gutenberg.org/files/18567/18567-h/18567-h.htm

    Examples
    --------
    >>> [round(f, 1) for f in bell_tuning(6, tenor=220)]
    [370.0, 329.6, 293.7, 277.2, 246.9, 220.0]
    >>> bell_tuning(1)
    [220.0]
    >>> len(bell_tuning(12))  # twelve bells span more than an octave
    12
    """
    count = whole(n)
    if count is None or count < 1:
        raise ValueError(
            f"n must be a positive whole number of bells; got {n!r}")
    # Written as bounds so that NaN, which fails every comparison, is
    # refused here rather than returned as a frequency. A value no
    # comparison takes, such as a string, is refused the same way.
    try:
        positive = 0 < tenor < math.inf
    except TypeError:
        positive = False
    if not positive:
        raise ValueError(
            f"tenor must be a positive and finite frequency in Hertz; "
            f"got {tenor!r}")
    # Count up from the tenor by the steps of a major scale, repeating
    # them every octave, then turn the ring round: the treble is first.
    semitones = [0]
    for step in range(count - 1):
        semitones.append(
            semitones[-1] + DIATONIC_STEPS[step % len(DIATONIC_STEPS)])
    return pitch_to_freq(tenor, tuple(semitones))[::-1]
