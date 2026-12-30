"""Loudness envelope filters and helpers."""
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..._rate import (render_length, resolve_rate, sample_count,
                      sample_numbers, whole_count)
from ...utils import _bent, _transition_is_linear, as_sonic_vector


def loud(duration: float = 2, trans_dev: float = 10, alpha: float = 1,
         to: bool = True, method: str = "exp",
         number_of_samples: int | None = None,
         sonic_vector: ArrayLike | None = 0,
         sample_rate: int | None = None) -> NDArray[np.float64]:
    r"""
    An envelope for a linear or exponential transition of amplitude.

    An exponential transition of amplitude is a linear transition of its
    level in decibels, which is heard as a steady change of loudness.

    Parameters
    ----------
    duration : scalar
        The duration of the envelope in seconds.
    trans_dev : scalar
        The deviation of the transition. If method="exp", the deviation is in
        decibels. If method="linear", the deviation is an amplitude proportion.
    alpha : scalar
        An index to make the transition slower or faster [1].
        Ignored if method="linear".
    to : boolean
        If True, the transition ends at the deviation.
        If False, the transition starts at the deviation.
    method : string
        "lin" or "linear" for a linear transition of amplitude; "exp" or
        "exponential" for an exponential transition of amplitude (linear
        loudness).
    number_of_samples : integer or None
        The number of samples of the envelope.
        If given, duration is ignored, and zero is an envelope of no
        samples.
    sonic_vector : array_like
        Samples for the envelope to be applied to.
        If supplied, duration and
        number_of_samples are ignored.
        Mono, or of shape ``(nchannels, nsamples)``, every channel
        shaped alike.
    sample_rate : integer or None
        The sample rate.
        Only used if number_of_samples and sonic_vector are not
        supplied. None, the default, is the rate
        :func:`music.get_sample_rate` returns.

    Returns
    -------
    e : ndarray
        A numpy array where each value is a value of the envelope for the PCM
        samples. If sonic_vector is supplied, e is the sonic vector with the
        envelope applied to it.

    Raises
    ------
    ValueError
        If `method` is not ``'lin'``, ``'linear'``, ``'exp'`` or
        ``'exponential'``.

        If `alpha` is negative and the transition exponential: it bends
        a transition from zero, where a negative power has no finite
        value.

    See Also
    --------
    louds : An envelope with an arbitrary number of transitions.
    fade : Fade in and out.
    adsr : An ADSR envelope.
    tremolo : An oscillation of loudness.

    Notes
    -----
    The exponential transition is the article's, in decibels [1], its
    ``eq:seqAmpDB``: from 0 dB to :math:`V_{dB}`, `trans_dev`, bent by
    `alpha`,

    .. math::

        a_i = 10^{\frac{V_{dB}}{20}
        \left(\frac{i}{\Lambda - 1}\right)^{\alpha}},
        \qquad i = 0, 1, \ldots, \Lambda - 1,

    or from :math:`V_{dB}` back to 0 dB with `to` false, :math:`i` then
    counted from the end. ``eq:seqAmp`` writes the same envelope with the
    amplitude it reaches in place of the decibels, and a `sonic_vector` is
    multiplied by it (``eq:transAmp``). The linear one moves the amplitude
    itself, from :math:`a_0 = 1` to :math:`a_{\Lambda-1}`, `trans_dev`, or
    back (``eq:seqAmpLin``):

    .. math::

        a_i = a_0 + (a_{\Lambda-1} - a_0) \frac{i}{\Lambda - 1}.

    Cite the following article whenever you use this function.

    References
    ----------
    .. [1] Fabbri, Renato, et al. "Musical elements in the discrete-time
           representation of sound." arXiv preprint arXiv:abs/1412.6853 (2017)

    Examples
    --------
    >>> write_wav_mono(note_with_vibrato() * loud())
    >>> s = horizontal_stack(*[note_with_vibrato() *
    ...                       loud(trans_dev=i, method=j)
    ...                       for i, j in zip([6, -50, 2.3],
    ...                                       ["exp", "exp", "linear"])])
    >>> s = horizontal_stack(*[
    ...     loud(trans_dev=i, method=j, sonic_vector=note_with_vibrato())
    ...     for i, j in zip([6, -50, 2.3], ["exp", "exp", "linear"])])
    >>> envelope = loud(duration=10, trans_dev=-80, to=False, alpha=2)

    """
    sample_rate = resolve_rate(sample_rate)
    sonic_vector = as_sonic_vector(sonic_vector)
    if sonic_vector is not None:
        n = sonic_vector.shape[-1]
    else:
        n = render_length(duration, sample_rate, number_of_samples)
    linear = _transition_is_linear(method)
    samples = sample_numbers(n)
    # A single-sample transition has no span to interpolate across; keeping
    # the divisor at 1 yields its start value instead of 0/0 -> NaN.
    n_ = max(n - 1, 1)
    if linear:
        a0, al = (1, trans_dev) if to else (trans_dev, 1)
        e = a0 + (al - a0) * samples / n_
    else:
        if to:
            if alpha != 1:
                samples_ = _bent(samples / n_, alpha)
            else:
                samples_ = (samples / n_)
        else:
            if alpha != 1:
                samples_ = _bent((n_ - samples) / n_, alpha)
            else:
                samples_ = ((n_ - samples) / n_)
        e = 10 ** (samples_ * trans_dev / 20)
    if sonic_vector is not None:
        return e * sonic_vector
    return e


def _per_transition(given: Any, name: str, transitions: int) -> Sequence[Any]:
    """`given` as an entry for each of `transitions`.

    One value serves them all, as :func:`adsr` takes one `alpha` for its
    stages and :func:`music.pan_transitions` one method for its moves. A
    string was indexed like the tuple it stood in for, a letter for each
    transition, and a number was not subscriptable.
    """
    if np.ndim(given) == 0:
        return (given,) * transitions
    if len(given) < transitions:
        raise ValueError(
            f"louds takes one of its {name} for each of its {transitions} "
            f"transitions, or one for all of them; got {len(given)}")
    return given


def louds(durations: Sequence[float] = (2, 4, 2),
          trans_devs: float | Sequence[float] = (5, -10, 20),
          alpha: float | Sequence[float] = (1, .5, 20),
          method: str | Sequence[str] = ("exp", "exp", "exp"),
          number_of_samples: Sequence[int] | None = None,
          sonic_vector: ArrayLike | None = 0,
          sample_rate: int | None = None) -> NDArray[np.float64]:
    """
    An envelope with linear or exponential transitions of amplitude.

    See :func:`loud` for more details.

    Parameters
    ----------
    durations : iterable
        The durations of the transitions in seconds.
    trans_devs : scalar or iterable
        The deviations of the transitions, one for each, or one for all
        of them. If method="exp" the deviations are in decibels.
        If method="linear" the deviations are amplitude proportions.
    alpha : scalar or iterable
        Indexes to make the transitions slower or faster [1], one for each
        transition or one for all of them. Ignored if method="linear".
    method : string or iterable of strings
        The method of each transition, or one method for all of them:
        "exp" for exponential transitions of amplitude (linear loudness),
        "linear" for linear transitions of amplitude.
    number_of_samples : iterable or None
        The number of samples of each transition.
        If given, durations is ignored.
    sonic_vector : array_like
        Samples for the envelope to be applied to.
        If supplied, durations or number_of_samples is given, the final sound
        has the greatest duration of sonic_vector and durations
        (or number_of_samples) and missing samples are replaced with silence
        (if sonic_vector is shorter) or with a constant value (if durations or
        number_of_samples yield shorter sequences).
        Mono, or of shape ``(nchannels, nsamples)``, every channel
        shaped alike.
    sample_rate : integer or None
        The sample rate.
        Only used if number_of_samples is not supplied. None, the
        default, is the rate :func:`music.get_sample_rate` returns.

    Returns
    -------
    e : ndarray
        A numpy array where each value is a value of the envelope for the PCM
        samples. If sonic_vector is supplied, e is the sonic vector with the
        envelope applied to it.

    Raises
    ------
    ValueError
        If there are no transitions, or one spans fewer than one sample.

        If `trans_devs`, `alpha` or `method` has fewer entries than there
        are transitions. Each default has one for each of the three
        default transitions, so a fourth transition needs each of the
        three given, as one value or as four.

        If `durations`, or `number_of_samples`, is one number rather
        than a sequence of them.

    See Also
    --------
    loud : An envelope for a loudness transition.
    fade : Fade in and out.
    adsr : An ADSR envelope.
    tremolo : An oscillation of loudness.

    Notes
    -----
    Each transition is :func:`loud`'s (``eq:seqAmpDB``, or
    ``eq:seqAmpLin`` for a linear one) times the value the one before it
    ended on, so the level runs on from one to the next without a step.

    Cite the following article whenever you use this function.

    References
    ----------
    .. [1] Fabbri, Renato, et al. "Musical elements in the discrete-time
           representation of sound." arXiv preprint arXiv:abs/1412.6853 (2017)

    Examples
    --------
    >>> write_wav_mono(note_with_vibrato(duration=8) * louds())

    """
    sonic_vector = as_sonic_vector(sonic_vector)
    # One count per transition, as `loud` itself would take a duration.
    # The counts branch passed its arguments by position one place over:
    # each alpha became the deviation and each deviation a duration that
    # the count then overrode, so `trans_devs` was never read there.
    sample_rate = resolve_rate(sample_rate)
    name, given = (("durations", durations) if number_of_samples is None
                   else ("number_of_samples", number_of_samples))
    if np.ndim(given) != 1:
        # One number was read as a sequence, and refused in Python's words:
        # an int "has no len()", or "is not iterable".
        raise ValueError(
            f"louds takes {name} as a sequence, one for each transition; "
            f"got {given!r}")
    counts = ([whole_count(count) for count in number_of_samples]
              if number_of_samples is not None else
              [sample_count(dur, sample_rate) for dur in durations])
    if not len(counts):
        raise ValueError("an envelope of transitions needs at least one")
    devs, alphas, methods = (
        _per_transition(given, name, len(counts))
        for name, given in (("trans_devs", trans_devs), ("alpha", alpha),
                            ("method", method)))
    s = []
    fact = 1.
    for i, count in enumerate(counts):
        if count < 1:
            # An empty transition has no last value to carry into the
            # next one.
            raise ValueError(
                f"each transition must span at least one sample; "
                f"transition {i} has {count}")
        s_ = loud(trans_dev=devs[i], alpha=alphas[i],
                  method=methods[i], number_of_samples=count) * fact
        s.append(s_)
        fact = s_[-1]
    e = np.hstack(s)

    if sonic_vector is not None:
        length = sonic_vector.shape[-1]
        if len(e) < length:
            e = np.hstack((e, np.ones(length - len(e)) * e[-1]))
        if len(e) > length:
            sonic_vector = np.concatenate(
                (sonic_vector,
                 np.zeros(sonic_vector.shape[:-1] + (len(e) - length,))),
                axis=-1)
        return sonic_vector * e
    return e
