"""Synthesis envelopes such as AM and tremolo."""

from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from music.utils import (WAVEFORM_SINE, WAVEFORM_TRIANGULAR,
                         as_sonic_vector, _Lines, _read, _signed_power)
from ..._rate import render_length, resolve_rate, sample_numbers


def am(duration: float = 2, fm: float = 50, max_amplitude: float = .4,
       waveform_table: ArrayLike = WAVEFORM_SINE,
       number_of_samples: int | None = None,
       sonic_vector: ArrayLike | None = 0,
       sample_rate: int | None = None) -> NDArray[np.float64]:
    r"""
    Synthesize an AM envelope or apply it to a sound.

    Set fm=0 or max_amplitude=0 for a constant envelope with value 1. An AM is
    a linear oscillatory pattern of amplitude [1].

    Parameters
    ----------
    duration : scalar
        The duration of the envelope in seconds.
    fm : scalar
        The frequency of the modulation in Hertz.
    max_amplitude : scalar
        The maximum deviation of amplitude of the AM.
    waveform_table : array_like
        The table with the waveform for the AM oscillatory pattern.
    number_of_samples : integer or None
        The number of samples of the envelope. If given, duration is
        ignored, and zero is an envelope of no samples.
    sonic_vector : array_like
        Samples for the modulation to be applied to. If supplied, duration
        and number_of_samples are ignored.
        Mono, or of shape ``(nchannels, nsamples)``, every channel
        shaped alike.
    sample_rate : integer or None
        The sample rate.
        None, the default, is the rate :func:`music.get_sample_rate` returns.

    Returns
    -------
    t : ndarray
        A numpy array where each value is a PCM sample of the envelope. If
        sonic_vector is given, t is the sonic vector with the AM applied to
        it.

    See Also
    --------
    note_with_vibrato : A musical note with an oscillation of pitch.
    note_with_fm : A linear oscillation of fundamental frequency.
    tremolo : A tremolo, an oscillation of loudness.

    Notes
    -----
    The modulator is read from its table as a vibrato's pattern is, and
    it scales the amplitude linearly, as the article writes AM [1], in
    ``eq:amA``:

    .. math::

        a_i = 1 + \alpha \, t'_i, \qquad
        t'_i = \tilde{m}_{\gamma'_i \bmod \tilde{\Lambda}_M}, \qquad
        \gamma'_i = \left\lfloor i f' \frac{\tilde{\Lambda}_M}{f_s}
        \right\rfloor,

    where :math:`\tilde{m}` is `waveform_table`, :math:`f'` is `fm` and
    :math:`\alpha` is `max_amplitude`. Given a `sonic_vector`
    :math:`t`, it returns :math:`t_i a_i` (``eq:amT``), and a sinusoidal
    carrier at :math:`f` comes out with one sideband each side of it, at
    :math:`f \pm f'` and :math:`\alpha / 2` as tall (``eq:specAM``).
    :func:`tremolo` oscillates the level in decibels instead.

    Cite the following article whenever you use this function.

    References
    ----------
    .. [1] Fabbri, Renato, et al. "Musical elements in the discrete-time
           representation of sound." arXiv preprint arXiv:abs/1412.6853 (2017)

    Examples
    --------
    >>> write_wav_mono(note_with_vibrato() * am())  # a note with AM
    >>> s = horizontal_stack(
    ...     *[note_with_vibrato() * am(fm=i, max_amplitude=j)
    ...      for i, j in zip([60, 150, 100],
    ... [2, 1, 20])])
    >>> s = horizontal_stack(
    ...     *[am(fm=i, max_amplitude=j, sonic_vector=note_with_vibrato())
    ...      for i, j in zip([60, 150, 100],
    ... [2, 1, 20])])
    >>> envelope2 = am(440, 150, 60)  # a lengthy envelope

    """
    sample_rate = resolve_rate(sample_rate)

    waveform_table = np.asarray(waveform_table, dtype=np.float64)
    sonic_vector = as_sonic_vector(sonic_vector)
    if sonic_vector is not None:
        # A channel's length: len() counted a stereo sound's channels.
        lambda_am = sonic_vector.shape[-1]
    else:
        lambda_am = render_length(duration, sample_rate, number_of_samples)
    samples = sample_numbers(lambda_am)

    length = len(waveform_table)
    # amplitude variation at each sample
    t_am = _read(waveform_table, samples * fm * length / sample_rate)
    t = 1 + t_am * max_amplitude
    if sonic_vector is not None:
        return t * sonic_vector
    return t


def tremolo(duration: float = 2, tremolo_freq: float = 2,
            max_db_dev: float = 10, alpha: float = 1,
            waveform_table: ArrayLike = WAVEFORM_SINE,
            number_of_samples: int | None = None,
            sonic_vector: ArrayLike | None = 0,
            sample_rate: int | None = None) -> NDArray[np.float64]:
    r"""
    Synthesize a tremolo envelope or apply it to a sound.

    Set tremolo_freq=0 or max_db_dev=0 for a constant envelope with value
    1. A tremolo is an oscillatory pattern of loudness [1].

    Parameters
    ----------
    duration : scalar
        The duration of the envelope in seconds.
    tremolo_freq : scalar
        The frequency of the tremolo oscillations in Hertz.
    max_db_dev : scalar
        The maximum deviation of loudness in the tremolo in decibels.
    alpha : scalar
        An index to distort the tremolo pattern [1].
    waveform_table : array_like
        The table with the waveform for the tremolo oscillatory pattern.
    number_of_samples : integer or None
        The number of samples of the envelope. If given, duration is
        ignored, and zero is an envelope of no samples.
    sonic_vector : array_like
        Samples for the tremolo to be applied to. If supplied, duration and
        number_of_samples are ignored.
        Mono, or of shape ``(nchannels, nsamples)``, every channel
        shaped alike.
    sample_rate : integer or None
        The sample rate.
        None, the default, is the rate :func:`music.get_sample_rate` returns.

    Returns
    -------
    t : ndarray
        A numpy array where each value is a PCM sample of the envelope.
        If sonic_vector is input, t is the sonic vector with the tremolo
        applied to it.

    Raises
    ------
    ValueError
        If `alpha` is negative: it bends a tremolo through zero,
        where a negative power has no finite value.

    See Also
    --------
    note_with_vibrato : A musical note with an oscillation of pitch.
    note_with_fm : A linear oscillation of fundamental frequency.
    am : A linear oscillation of amplitude.

    Notes
    -----
    The tremolo's pattern is read from its table as a vibrato's is, and
    it takes the level up to :math:`V_{dB}` decibels either way, as the
    article writes a tremolo [1], in ``eq:trA``:

    .. math::

        a_i = 10^{t'_i V_{dB} / 20}, \qquad
        t'_i = \tilde{m}_{\gamma'_i \bmod \tilde{\Lambda}_M}, \qquad
        \gamma'_i = \left\lfloor i f' \frac{\tilde{\Lambda}_M}{f_s}
        \right\rfloor,

    where :math:`\tilde{m}` is `waveform_table`, :math:`f'` is
    `tremolo_freq` and :math:`V_{dB}` is `max_db_dev`. Given a
    `sonic_vector` :math:`t`, it returns :math:`t_i a_i` (``eq:trT``). In
    decibels the swing is the same either way -- 10 dB up and down is a
    factor of 3.16 one way and of 0.316 the other -- which is why a tremolo
    is written in them, where :func:`am` moves the amplitude itself. With
    `alpha` other than 1 the exponent is bent as :func:`note_with_vibrato`
    bends its own.

    Cite the following article whenever you use this function.

    References
    ----------
    .. [1] Fabbri, Renato, et al. "Musical elements in the discrete-time
           representation of sound." arXiv preprint arXiv:abs/1412.6853 (2017)

    Examples
    --------
    >>> write_wav_mono(note_with_vibrato() * tremolo())  # a note with tremolo
    >>> s = horizontal_stack(
    ...     *[note_with_vibrato() * tremolo(tremolo_freq=i, max_db_dev=j)
    ...      for i, j in zip([6, 15, 100], [2, 1, 20])])
    >>> s = horizontal_stack(
    ...     *[tremolo(tremolo_freq=i, max_db_dev=j,
    ...              sonic_vector=note_with_vibrato())
    ...      for i, j in zip([6, 15, 100], [2, 1, 20])])
    >>> envelope2 = tremolo(440, 1.5, 60)  # a lengthy envelope

    """
    sample_rate = resolve_rate(sample_rate)

    waveform_table = np.asarray(waveform_table, dtype=np.float64)
    sonic_vector = as_sonic_vector(sonic_vector)
    if sonic_vector is not None:
        lambda_tremolo = sonic_vector.shape[-1]
    else:
        lambda_tremolo = render_length(duration, sample_rate,
                                       number_of_samples)
    samples = sample_numbers(lambda_tremolo)

    length = len(waveform_table)
    # amplitude variation at each sample
    table_amp = _read(waveform_table,
                      samples * tremolo_freq * length / sample_rate)
    # The distortion index bends the oscillation without changing its
    # sign. Raising the signed deviation directly to `alpha`, as the
    # reference does, has no real value where the waveform is negative:
    # `tremolo(alpha=0.5)` returned NaN for half of every envelope, and an
    # even `alpha` rectified the tremolo into something that only ever
    # boosted. `_signed_power` hands back an index of 1 untouched, so the
    # undistorted tremolo is bit for bit what it was. The article gives no
    # `alpha` for the tremolo at all; see DISCREPANCIES.md.
    t = 10. ** _signed_power(table_amp * max_db_dev / 20, alpha, 'alpha')
    if sonic_vector is not None:
        return t * sonic_vector
    return t


def _lines(name: str, given: Any) -> list[list[Any]]:
    """`given` as tremolos' lines of segments, refused by `name` if not.

    One number, or one line of them, was read as lines and failed in
    Python's words, that an int "is not iterable", naming nothing.
    """
    try:
        return [list(line) for line in given]
    except TypeError:
        raise ValueError(
            f"tremolos takes {name} as lines of segments, a sequence of "
            f"sequences such as ((3, 4, 5), (2, 3, 7, 4)); got {given!r}"
        ) from None


def _segment(values: Any, name: str, line: int, segment: int) -> Any:
    """`values[line][segment]`, or a refusal that says which is missing.

    Each argument of :func:`tremolos` is laid out as its durations are,
    and the defaults for two lines of three and four segments: a layout
    with more failed on the first default it outgrew, as an
    ``IndexError`` that named no argument, and a flat list as a
    ``TypeError``.
    """
    try:
        return values[line][segment]
    except (IndexError, TypeError):
        raise ValueError(
            f"tremolos takes {name} laid out as its durations are, a value "
            f"for each segment of each line; it has none for segment "
            f"{segment} of line {line}") from None


def tremolos(durations: _Lines[float] = ((3, 4, 5), (2, 3, 7, 4)),
             tremolo_freqs: _Lines[float] = ((2, 6, 20), (5, 6.2, 21, 5)),
             max_db_devs: _Lines[float] = ((10, 20, 1), (5, 7, 9, 2)),
             alpha: _Lines[float] = ((1, 1, 1), (1, 1, 1, 9)),
             waveform_tables: _Lines[ArrayLike] = (
                 (WAVEFORM_SINE, WAVEFORM_SINE, WAVEFORM_SINE),
                 (WAVEFORM_TRIANGULAR, WAVEFORM_TRIANGULAR,
                  WAVEFORM_TRIANGULAR, WAVEFORM_SINE)),
             number_of_samples: _Lines[int] | None = None,
             sonic_vector: ArrayLike | None = 0,
             sample_rate: int | None = None) -> NDArray[np.float64]:
    """
    An envelope with multiple tremolos.

    Parameters
    ----------
    durations : iterable of iterable of scalars
        The durations of each tremolo, in seconds, in lines: the
        tremolos of a line follow one another, and the lines are
        multiplied together.
    tremolo_freqs : iterable of iterable of scalars
        The frequencies of each tremolo, laid out as `durations` is.
    max_db_devs : iterable of iterable of scalars
        The maximum loudness variation of each tremolo, in decibels,
        laid out as `durations` is.
    alpha : iterable of iterable of scalars
        Indexes for distortion of each tremolo [1], laid out as
        `durations` is.
    waveform_tables : iterable of iterable of array_likes
        Tables for lookup for each tremolo, laid out as `durations` is.
    number_of_samples : iterable of iterable of scalars, or None
        The number of samples of each tremolo. If given, durations is
        ignored.
    sonic_vector : array_like
        The sound to apply the tremolos to. A line shorter than the
        longest, or than the sound, holds its last value to the end, and
        a sound shorter than the longest line is padded with silence.
        Mono, or of shape ``(nchannels, nsamples)``, every channel
        shaped alike.
    sample_rate : integer or None
        The sample rate.
        None, the default, is the rate :func:`music.get_sample_rate` returns.

    Returns
    -------
    s : ndarray
        A numpy array where each value is a value of the envelope for the PCM
        samples. If sonic_vector is supplied, s is the sonic vector with the
        envelope applied to it.

    Raises
    ------
    ValueError
        If `tremolo_freqs`, `max_db_devs`, `alpha` or `waveform_tables`
        has no entry for a segment that `durations`, or
        `number_of_samples`, has. Each default is laid out for two lines
        of three and four segments, so a layout with more needs them all
        given.

        If `durations`, or `number_of_samples`, is not laid out in lines
        of segments, but is one number or one line of them.

    See Also
    --------
    loud : An envelope for a loudness transition.
    louds : An envelope with an arbitrary number of transitions.
    fade : Fade in and out.
    adsr : An ADSR envelope.
    tremolo : An oscillation of loudness.

    Notes
    -----
    A line is one tremolo after another, each as :func:`tremolo` writes it
    (``eq:trA``) and each starting its pattern anew. The lines multiply, so
    in decibels they add.

    Cite the following article whenever you use this function.

    References
    ----------
    .. [1] Fabbri, Renato, et al. "Musical elements in the discrete-time
           representation of sound." arXiv preprint arXiv:abs/1412.6853 (2017)

    Examples
    --------
    >>> envelope = tremolos()     # lines of 12 and 16 seconds, multiplied
    >>> len(envelope) / 44100
    16.0
    >>> write_wav_mono(tremolos(sonic_vector=note_with_vibrato(duration=16)))

    """
    sample_rate = resolve_rate(sample_rate)
    t_: list = []
    lines = _lines(*(("durations", durations) if number_of_samples is None
                     else ("number_of_samples", number_of_samples)))
    for i, line in enumerate(lines):
        t_.append([])
        for j, length in enumerate(line):
            settings = dict(
                tremolo_freq=_segment(tremolo_freqs, 'tremolo_freqs', i, j),
                max_db_dev=_segment(max_db_devs, 'max_db_devs', i, j),
                alpha=_segment(alpha, 'alpha', i, j),
                waveform_table=_segment(waveform_tables, 'waveform_tables',
                                        i, j),
                sample_rate=sample_rate)
            if number_of_samples is None:
                s = tremolo(duration=length, **settings)
            else:
                s = tremolo(number_of_samples=length, **settings)
            t_[-1].append(s)
    sonic_vector = as_sonic_vector(sonic_vector)
    amax = 0
    if sonic_vector is not None:
        amax = sonic_vector.shape[-1]
    for i in range(len(t_)):
        t_[i] = np.hstack(t_[i])
        amax = max(amax, len(t_[i]))
    for i in range(len(t_)):
        if len(t_[i]) < amax:
            t_[i] = np.hstack((t_[i], np.ones(amax - len(t_[i])) * t_[i][-1]))
    s = np.prod(t_, axis=0)
    if sonic_vector is not None:
        # Padded along its last axis and multiplied by the lines' product,
        # so that every channel of a stereo sound is shaped by one envelope:
        # stacking the sound among the lines needed it one-dimensional.
        missing = amax - sonic_vector.shape[-1]
        if missing:
            sonic_vector = np.concatenate(
                (sonic_vector, np.zeros(sonic_vector.shape[:-1] + (missing,))),
                axis=-1)
        s = s * sonic_vector
    return s
