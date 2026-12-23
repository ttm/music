"""Utilities for synthesizing notes and note effects."""
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from ...utils import (WAVEFORM_SINE, WAVEFORM_TRIANGULAR,
                      _bent, _entries, _integrate_phase, _require_ears,
                      _signed_power, _transition_is_linear)
from ..filters.adsr import adsr
from ..._deprecation import renamed_arguments
from ..._rate import (render_length, resolve_rate, sample_count,
                      whole_count)


def _require_a_ratio(start_freq, end_freq, linear_option=False):
    """Refuse a glissando that has no ratio to sweep by.

    An exponential glissando is ``start * (end / start) ** t``. A start of
    zero divides by zero, and a negative frequency raised to a fractional
    power is NaN -- which was then cast to an integer table index and read
    out of the waveform table, so the render came back finite, plausible
    and meaningless rather than failing. Three routines sweep this way and
    all three refused differently, which is to say two of them did not
    refuse at all.
    """
    if start_freq > 0 and end_freq > 0:
        return
    hint = ('. Use method="lin" to sweep through or from zero'
            if linear_option else "")
    raise ValueError(
        "an exponential glissando sweeps by a constant ratio, so both "
        f"frequencies must be positive; got start_freq={start_freq}, "
        f"end_freq={end_freq}{hint}")


def note(freq: float = 220, duration: float = 2,
         waveform_table: ArrayLike = WAVEFORM_TRIANGULAR,
         number_of_samples: int | None = None,
         sample_rate: int | None = None) -> NDArray[np.float64]:
    r"""
    Synthesize a basic musical note.

    Parameters
    ----------
    freq : scalar
        The frequency of the note in Hertz.
    duration : scalar
        The duration of the note in seconds.
    waveform_table : array_like
        The table with the waveform to synthesize the sound.
    number_of_samples : integer or None
        The number of samples in the sound.
        If given, duration is ignored, and zero is no samples.
    sample_rate : integer or None
        The sample rate.
        None, the default, is the rate :func:`music.get_sample_rate` returns.

    Returns
    -------
    result : ndarray
        A numpy array where each value is a PCM sample of the note.

    See Also
    --------
    note_with_vibrato : A note with vibrato.
    tremolo : A tremolo envelope.

    Notes
    -----
    The note is the waveform table read at the rate its frequency sets,
    as the article's ``eq:lut`` writes it [1]:

    .. math::

        t_i = \tilde{l}_{\gamma_i \bmod \tilde{\Lambda}}, \qquad
        \gamma_i = \left\lfloor i f \frac{\tilde{\Lambda}}{f_s}
        \right\rfloor, \qquad i = 0, 1, \ldots, \Lambda - 1,

    where :math:`\tilde{l}` is `waveform_table`, :math:`\tilde{\Lambda}`
    its length, :math:`f` is `freq`, :math:`f_s` the sample rate and
    :math:`\Lambda = \lfloor f_s \Delta \rfloor` the samples `duration`
    lasts (``eq:dur``). The index is truncated rather than interpolated,
    as MASS reads the table, so a waveform whose partials reach past the
    Nyquist frequency folds them back into the band;
    :func:`bandlimited_note` renders one without them.

    So a note is one period of its waveform (``eq:periodoUnico``) over and
    over, whatever the waveform (``eq:notaBasica``,
    ``eq:notaBasicaTimbre``), and where `freq` divides the sample rate the
    samples repeat, every :math:`f_s / f` of them
    (``eq:periodicidade``). A table of exactly that many samples, a period
    cut from a recording for one, comes out as it is, repeated
    (``eq:sampleandoFormaDeOnda``).

    A vibrato or an FM changes the frequency at each sample, so it is
    folded into this lookup, by :func:`note_with_vibrato` and
    :func:`note_with_fm`. A tremolo or an AM changes the amplitude, and
    is an envelope to multiply the note by: :func:`tremolo` and
    :func:`am`.

    Cite the following article whenever you use this function.

    References
    ----------
    .. [1] Fabbri, Renato, et al. "Musical elements in the discrete-time
           representation of sound." arXiv preprint arXiv:abs/1412.6853 (2017)

    Examples
    --------
    >>> write_wav_mono(note())  # writes a WAV file of a note
    >>> s = horizontal_stack(*[note(i, j) for i, j in
    ...                       zip([200, 500, 100], [2, 1, 2])])
    >>> s2 = note(440, 1.5, waveform_table=WAVEFORM_SAWTOOTH)

    """
    sample_rate = resolve_rate(sample_rate)
    # Read as float64, which every oscillator here returns: one handed a
    # table of float32, or of integers, returned a note of that type. The
    # tables of a vibrato or a modulation are left as they come: they set
    # the note's frequency, not what it is made of, and a float32 one moved
    # no sample of a two-second vibrato.
    waveform_table = np.asarray(waveform_table, dtype=np.float64)
    number_of_samples = render_length(duration, sample_rate,
                                      number_of_samples)
    samples = np.arange(number_of_samples)
    waveform_table_length = len(waveform_table)

    gamma = _entries(samples * freq * waveform_table_length / sample_rate)
    result = waveform_table[gamma % waveform_table_length]
    return result


def note_with_doppler(freq=220, duration=2, waveform_table=WAVEFORM_TRIANGULAR,
                      x=(-10, 10), y=(1, 1), stereo=True, zeta=0.215,
                      air_temp=20, number_of_samples=None, sample_rate=None):
    r"""
    A simple note with a transition of localization and resulting Doppler
    effect.

    Parameters
    ----------
    freq : scalar
        The frequency of the note in Hertz.
    duration : scalar
        The duration of the note in seconds. Stereo output is longer by
        the initial interaural delay, as under `number_of_samples`.
    waveform_table : array_like
        The table with the waveform to synthesize the sound.
    x : iterable of scalars
        The starting and ending x positions.
    y : iterable of scalars
        The starting and ending y positions.
    stereo : boolean
        If True, return two channels with the initial interaural delay
        represented by zero padding. Otherwise return a mono array.
    zeta : float
        The distance between the listener's ears in meters. It is used to
        compute interaural differences when generating stereo output.
    air_temp : scalar
        The air temperature in Celsius.
        (Used to calculate the acoustic velocity.)
    number_of_samples : integer or None
        The number of source samples; if given, duration is ignored, and
        zero is no samples. Stereo output additionally includes the
        initial delay padding.
    sample_rate : integer or None
        The sample rate.
        None, the default, is the rate :func:`music.get_sample_rate` returns.

    Returns
    -------
    s : ndarray
        The PCM samples of the resulting sound: two channels, of shape
        ``(2, n)``, when `stereo` is true, its first the left ear's, and
        one, of shape ``(n,)``, when it is false.

    Raises
    ------
    ValueError
        If `zeta` is negative: it is the distance between the ears, and
        below zero the interaural delay reached numpy as an array of
        negative length.

    See Also
    --------
    note_with_vibrato_seq_localization : a note with arbitrary vibratos,
                                         transitions of pitch and transitions
                                         of localization.
    note_with_vibratos_glissandos : a note with an arbitrary sequence of pitch
                                    transition and a meta-vibrato.

    Notes
    -----
    The source moves in a straight line from :math:`(x_0, y_0)` to
    :math:`(x_1, y_1)` over the note. At each sample its distance
    :math:`d_i` from an ear, and the speed
    :math:`s_i = f_s (d_{i+1} - d_i)` at which that distance grows, set
    the frequency heard there, by the article's ``eq:fDoppler`` with the
    listener still, and the amplitude, by the inverse distance [1]:

    .. math::

        f_i = \frac{c}{c + s_i} \, f, \qquad a_i = \frac{1}{d_i},

    with :math:`c = 331.3 + 0.606\,T` m/s the speed of sound at
    `air_temp` :math:`T`. The note's table is read where the
    :math:`f_i` accumulate, as :func:`note_with_glissando` reads it. In
    stereo each ear is computed apart, `zeta` meters from the other, and
    the farther one starts later by the delay between them at the start;
    in mono the distance is from the centre of the head.

    Cite the following article whenever you use this function.

    References
    ----------
    .. [1] Fabbri, Renato, et al. "Musical elements in the discrete-time
           representation of sound." arXiv preprint arXiv:abs/1412.6853 (2017)

    Examples
    --------
    >>> write_wav_stereo(note_with_doppler())
    >>> write_wav_mono(tremolo()*note_with_doppler(stereo=False))

    """
    _require_ears(zeta)
    sample_rate = resolve_rate(sample_rate)
    waveform_table = np.array(waveform_table)
    number_of_samples = render_length(duration, sample_rate,
                                      number_of_samples)
    if number_of_samples < 1:
        # Zero samples is zero samples, with this routine's own shape
        # kept: adsr_stereo and spatial_motion already answer a zero
        # duration with a (2, 0), and the mono generators with a (0,).
        # See the note in music/core/synths/noises.py for why empty
        # rather than a refusal.
        return np.zeros((2, 0)) if stereo else np.array([])
    length = len(waveform_table)
    speed = 331.3 + .606 * air_temp

    x = x[0] + (x[1] - x[0]) * np.arange(number_of_samples + 1) / \
        number_of_samples
    y = y[0] + (y[1] - y[0]) * np.arange(number_of_samples + 1) / \
        number_of_samples
    if stereo:
        dl = np.sqrt((x + zeta / 2) ** 2 + y ** 2)
        dr = np.sqrt((x - zeta / 2) ** 2 + y ** 2)
        iid_al = 1 / dl
        iid_ar = 1 / dr

        vsl = sample_rate * (dl[1:] - dl[:-1])
        vsr = sample_rate * (dr[1:] - dr[:-1])
        fl = freq * speed / (speed + vsl)
        fr = freq * speed / (speed + vsr)

        gamma = _entries(_integrate_phase(fl * length / sample_rate, length))
        sl = waveform_table[gamma % length] * iid_al[:-1]

        gamma = _entries(_integrate_phase(fr * length / sample_rate, length))
        sr = waveform_table[gamma % length] * iid_ar[:-1]

        itd0 = (dl[0] - dr[0]) / speed
        lambda_itd = itd0 * sample_rate

        if x[0] > 0:
            tl = np.hstack((np.zeros(int(lambda_itd)), sl))
            tr = np.hstack((sr, np.zeros(int(lambda_itd))))
        else:
            tl = np.hstack((sl, np.zeros(-int(lambda_itd))))
            tr = np.hstack((np.zeros(-int(lambda_itd)), sr))
        result = np.vstack((tl, tr))
    else:
        # The distance from the centre of the head at each sample, which
        # was held in `duration`.
        distance = np.sqrt(x ** 2 + y ** 2)
        iid = 1 / distance

        # velocities at each point
        vs = sample_rate * (distance[1:] - distance[:-1])
        f_ = freq * speed / (speed + vs)

        gamma = _entries(_integrate_phase(f_ * length / sample_rate, length))
        result = waveform_table[gamma % length] * iid[:-1]
    return result


def note_with_fm(freq: float = 220, duration: float = 2, fm: float = 100,
                 max_fm_deviation: float = 2,
                 waveform_table: ArrayLike = WAVEFORM_TRIANGULAR,
                 fm_waveform_table: ArrayLike = WAVEFORM_SINE,
                 number_of_samples: int | None = None,
                 sample_rate: int | None = None) -> NDArray[np.float64]:
    r"""
    Synthesize a musical note with FM synthesis.

    Set fm=0 or max_fm_deviation=0 (or use note()) for a note without FM.
    A FM is a linear oscillatory pattern of frequency [1].

    Parameters
    ----------
    freq : scalar
        The frequency of the note in Hertz.
    duration : scalar
        The duration of the note in seconds.
    fm : scalar
        The frequency of the modulator in Hertz.
    max_fm_deviation : scalar
        The maximum deviation of frequency in the modulator in Hertz.
    waveform_table : array_like
        The table with the waveform for the carrier.
    fm_waveform_table : array_like
        The table with the waveform for the modulator.
    number_of_samples : integer or None
        The number of samples in the sound.
        If given, duration is ignored, and zero is no samples.
    sample_rate : integer or None
        The sample rate.
        None, the default, is the rate :func:`music.get_sample_rate` returns.

    Returns
    -------
    result : ndarray
        A numpy array where each value is a PCM sample of the note.

    See Also
    --------
    note : A basic musical note without vibrato.
    note_with_vibrato : A musical note with an oscillation of pitch.
    tremolo : A tremolo, an oscillation of loudness.
    am : A linear oscillation of amplitude (not linear loudness).

    Notes
    -----
    The modulator is read from its table as a vibrato's pattern is, and
    it moves the carrier's frequency by up to :math:`\mu` Hertz either
    way, as the article writes FM [1], in ``eq:fmGammaAux``,
    ``eq:fmAux``, ``eq:fmF``, ``eq:fmGamma`` and ``eq:fmT``:

    .. math::

        t'_i = \tilde{m}_{\gamma'_i \bmod \tilde{\Lambda}_M}, \qquad
        \gamma'_i = \left\lfloor i f' \frac{\tilde{\Lambda}_M}{f_s}
        \right\rfloor,

        f_i = f + \mu \, t'_i, \qquad
        t_i = \tilde{l}_{\gamma_i \bmod \tilde{\Lambda}}, \qquad
        \gamma_i = \left\lfloor \sum_{j=0}^{i} f_j
        \frac{\tilde{\Lambda}}{f_s} \right\rfloor,

    where :math:`\tilde{m}` is `fm_waveform_table`, :math:`f'` is `fm`,
    :math:`\mu` is `max_fm_deviation` and :math:`f` is `freq`. The
    deviation is in Hertz, where a vibrato's is in semitones: this is the
    linear modulation whose spectrum the article expands into sidebands at
    :math:`f \pm k f'`, weighted by Bessel functions of the index
    :math:`\mu / f'` (``eq:fmEsp``, ``eq:Bessel``).

    Cite the following article whenever you use this function.

    References
    ----------
    .. [1] Fabbri, Renato, et al. "Musical elements in the discrete-time
           representation of sound." arXiv preprint arXiv:abs/1412.6853 (2017)

    Examples
    --------
    >>> write_wav_mono(note_with_fm())  # writes a WAV file of a note
    >>> sonic_vector = horizontal_stack(
    ...     *[note_with_fm(i, j) for i, j in zip([200, 500, 100],
    ... [2, 1, 2])])
    >>> s2 = note_with_fm(440, 1.5, 600, 10)

    """
    sample_rate = resolve_rate(sample_rate)
    waveform_table = np.asarray(waveform_table, dtype=np.float64)
    fm_waveform_table = np.array(fm_waveform_table)
    lambda_fm = render_length(duration, sample_rate, number_of_samples)
    samples = np.arange(lambda_fm)

    fm_waveform_table_length = len(fm_waveform_table)
    gamma_m = _entries(samples * fm * fm_waveform_table_length /
                       sample_rate)  # LUT indexes
    # values of the oscillatory pattern at each sample
    t_m = fm_waveform_table[gamma_m % fm_waveform_table_length]

    # frequency in Hz at each sample
    f = freq + t_m * max_fm_deviation
    waveform_table_length = len(waveform_table)
    # shift in table between each sample
    d_gamma = f * (waveform_table_length / sample_rate)
    # total shift at each sample
    gamma = _entries(_integrate_phase(d_gamma, waveform_table_length))
    # final sample lookup
    result = waveform_table[gamma % waveform_table_length]
    return result


def note_with_phase(freq: float = 220, duration: float = 2,
                    phase: float = 0,
                    waveform_table: ArrayLike = WAVEFORM_TRIANGULAR,
                    number_of_samples: int | None = None,
                    sample_rate: int | None = None) -> NDArray[np.float64]:
    r"""
    Synthesize a basic musical note with a phase.

    It's useful in more complex synthesis routines. For synthesizing a musical
    note directly, you probably want to use note() and ignore the phase.

    Parameters
    ----------
    freq : scalar
        The frequency of the note in Hertz.
    duration : scalar
        The duration of the note in seconds.
    phase : scalar
        The phase of the wave in radians.
    waveform_table : array_like
        The table with the waveform to synthesize the sound.
    number_of_samples : integer or None
        The number of samples in the sound.
        If given, duration is ignored, and zero is no samples.
    sample_rate : integer or None
        The sample rate.
        None, the default, is the rate :func:`music.get_sample_rate` returns.

    Returns
    -------
    result : ndarray
        A numpy array where each value is a PCM sample of the note.

    See Also
    --------
    note : A basic note.
    note_with_vibrato : A note with vibrato.
    tremolo : A tremolo envelope.

    Notes
    -----
    :func:`note`, with the table read from a point the `phase`
    :math:`\phi`, in radians, puts a fraction :math:`\phi / 2\pi` of the
    way through it [1]:

    .. math::

        t_i = \tilde{l}_{\gamma_i \bmod \tilde{\Lambda}}, \qquad
        \gamma_i = \left\lfloor \frac{\phi \tilde{\Lambda}}{2 \pi}
        + i f \frac{\tilde{\Lambda}}{f_s} \right\rfloor .

    Cite the following article whenever you use this function.

    References
    ----------
    .. [1] Fabbri, Renato, et al. "Musical elements in the discrete-time
           representation of sound." arXiv preprint arXiv:abs/1412.6853 (2017)

    Examples
    --------
    >>> write_wav_mono(note_with_phase())  # writes a WAV file of a note
    >>> s = horizontal_stack(
    ...     *[note_with_phase(i, j) for i, j in zip([200, 500, 100],
    ... [2, 1, 2])])
    >>> s2 = note_with_phase(440, 1.5, waveform_table=WAVEFORM_SAWTOOTH)

    """
    sample_rate = resolve_rate(sample_rate)
    waveform_table = np.asarray(waveform_table, dtype=np.float64)
    number_of_samples = render_length(duration, sample_rate,
                                      number_of_samples)
    samples = np.arange(number_of_samples)
    waveform_table_length = len(waveform_table)
    i0 = phase * waveform_table_length / (2 * np.pi)
    gamma = _entries(i0 + samples * freq * waveform_table_length / sample_rate)
    result = waveform_table[gamma % waveform_table_length]
    return result


def note_with_glissando(start_freq: float = 220, end_freq: float = 440,
                        duration: float = 2, alpha: float = 1,
                        waveform_table: ArrayLike = WAVEFORM_SINE,
                        method: str = "exp",
                        number_of_samples: int | None = None,
                        sample_rate: int | None = None) -> NDArray[np.float64]:
    r"""
    A note with a pitch transition: a glissando.

    Parameters
    ----------
    start_freq : scalar
        The starting frequency.
    end_freq : scalar
        The final frequency.
    duration : scalar
        The duration of the sound in seconds.
    alpha : scalar
        An index to begin the transition faster or slower.
        If alpha != 1, the transition is not of linear pitch.
    waveform_table : array_like
        The table with the waveform to synthesize the sound.
    method : string
        "exp" or "exponential" for an exponential transition of frequency
        (linear pitch); "lin" or "linear" for a linear transition of
        frequency.
    number_of_samples : integer or None
        The number of samples of the sound.
        If given, duration is not used, and zero is no samples.
    sample_rate : integer or None
        The sample rate.
        None, the default, is the rate :func:`music.get_sample_rate` returns.

    Returns
    -------
    s : ndarray
        A numpy array where each value is a PCM sample of the sound.

    Raises
    ------
    ValueError
        If an exponential glissando is asked to start or end at a
        frequency that is not positive. It sweeps by a constant ratio,
        and there is no ratio from zero: a start of zero divided, and a
        negative frequency raised to a fractional power gave NaN, which
        was then cast to an integer table index and read as a sound. A
        linear glissando has no such restriction.

        Also if `method` is not one of the four names above. Anything but
        ``"exp"`` used to sweep linearly, ``"exponential"`` included.

        If `alpha` is negative: it bends a transition through zero,
        where a negative power has no finite value, and the render
        came back holding infinity behind a warning.

    See Also
    --------
    note : A basic musical note without vibrato or pitch transition.
    note_with_vibrato : A musical note with an oscillation of pitch.
    tremolo : A tremolo, an oscillation of loudness.
    loud : A transition of loudness.
    fade : Fade in or out.

    Notes
    -----
    The frequency moves from :math:`f_0`, `start_freq`, to
    :math:`f_{\Lambda-1}`, `end_freq`, by a constant ratio -- linearly in
    pitch -- or by a constant step, as the article writes them [1], in
    ``eq:freqExponencial`` and ``eq:freqLinear``:

    .. math::

        f_i = f_0 \left(\frac{f_{\Lambda-1}}{f_0}\right)^{\left(
        \frac{i}{\Lambda-1}\right)^{\alpha}}
        \quad \text{or} \quad
        f_i = f_0 + (f_{\Lambda-1} - f_0) \frac{i}{\Lambda - 1},

    the first bent by `alpha`, which the second does not read. The table
    is read where those frequencies accumulate, so the phase follows the
    frequency rather than jumping with it (``eq:indiceExponencial`` and
    ``eq:serieAmostralLog``, ``eq:indiceLinear`` and
    ``eq:serieAmostralLin``):

    .. math::

        t_i = \tilde{l}_{\gamma_i \bmod \tilde{\Lambda}}, \qquad
        \gamma_i = \left\lfloor \sum_{j=0}^{i} f_j
        \frac{\tilde{\Lambda}}{f_s} \right\rfloor,

    with the table and its length as in :func:`note`.

    Cite the following article whenever you use this function.

    References
    ----------
    .. [1] Fabbri, Renato, et al. "Musical elements in the discrete-time
           representation of sound." arXiv preprint arXiv:abs/1412.6853 (2017)

    Examples
    --------
    >>> write_wav_mono(note_with_glissando())  # writes file with a glissando
    >>> s = horizontal_stack(
    ...     *[note_with_glissando(i, j) for i, j in zip([220, 440, 4000],
    ... [440, 220, 220])])
    >>> write_wav_mono(s)  # writes a file with glissandi

    """
    sample_rate = resolve_rate(sample_rate)
    waveform_table = np.asarray(waveform_table, dtype=np.float64)
    lambda_p = render_length(duration, sample_rate, number_of_samples)
    samples = np.arange(lambda_p)
    # A single sample sits at the start; it has no interval to divide by.
    intervals = max(lambda_p - 1, 1)
    if not _transition_is_linear(method):
        _require_a_ratio(start_freq, end_freq, linear_option=True)
        if alpha != 1:
            f = start_freq * (end_freq / start_freq) ** \
                _bent(samples / intervals, alpha)
        else:
            f = start_freq * (end_freq / start_freq) ** \
                (samples / intervals)
    else:
        f = start_freq + (end_freq - start_freq) * samples / intervals
    waveform_table_length = len(waveform_table)
    gamma = _entries(_integrate_phase(f * waveform_table_length / sample_rate,
                                      waveform_table_length))
    s = waveform_table[gamma % waveform_table_length]
    return s


def note_with_glissando_vibrato(
        start_freq: float = 220, end_freq: float = 440, duration: float = 2,
        vibrato_freq: float = 4, max_pitch_dev: float = 2, alpha: float = 1,
        alpha_vibrato: float = 1,
        waveform_table: ArrayLike = WAVEFORM_SINE,
        vibrato_waveform_table: ArrayLike = WAVEFORM_SINE,
        number_of_samples: int | None = None,
        sample_rate: int | None = None) -> NDArray[np.float64]:
    r"""
    A note with a pitch transition (a glissando) and a vibrato.

    Parameters
    ----------
    start_freq : scalar
        The starting frequency.
    end_freq : scalar
        The final frequency.
    duration : scalar
        The duration of the sound in seconds.
    vibrato_freq : scalar
        The frequency of the vibrato oscillations in Hertz.
    max_pitch_dev : scalar
        The maximum deviation of pitch of the vibrato in semitones.
    alpha : scalar
        An index to begin the transitions faster or slower.
        If alpha != 1, the transition is not of linear pitch.
    alpha_vibrato : scalar
        An index to distort the pitch deviation of the vibrato.
    waveform_table : array_like
        The table with the waveform to synthesize the sound.
    vibrato_waveform_table : array_like
        The table with the waveform for the vibrato oscillatory pattern.
    number_of_samples : integer or None
        The number of samples of the sound.
        If given, duration is not used, and zero is no samples.
    sample_rate : integer or None
        The sample rate.
        None, the default, is the rate :func:`music.get_sample_rate` returns.

    Returns
    -------
    s : ndarray
        A numpy array where each value is a PCM sample of the sound.

    Raises
    ------
    ValueError
        If `alpha` is negative: it bends a transition through zero,
        where a negative power has no finite value, and the render
        came back holding infinity behind a warning.

        If `alpha_vibrato` is negative: it bends a vibrato through zero,
        where a negative power has no finite value, and the render
        came back holding infinity behind a warning.

    See Also
    --------
    note_with_glissando : A glissando.
    note_with_vibrato : A musical note with an oscillation of pitch.
    note : A basic musical note without vibrato.
    tremolo : A tremolo, an oscillation of loudness.
    fade : Fade in and out.
    loud : A transition of loudness.

    Notes
    -----
    The glissando gives the frequency at each sample, as
    :func:`note_with_glissando` writes it (``eq:freqExponencial``), and the
    vibrato multiplies it, as :func:`note_with_vibrato` writes one
    (``eq:vbrF``):

    .. math::

        f_i = f_0 \left(\frac{f_{\Lambda-1}}{f_0}\right)^{\left(
        \frac{i}{\Lambda-1}\right)^{\alpha}} \, 2^{t'_i \nu / 12},

    with :math:`t'_i` the vibrato's pattern and :math:`\nu`
    `max_pitch_dev`. The note's table is read where those frequencies
    accumulate. `alpha` bends the glissando and `alpha_vibrato` the
    vibrato.

    Examples
    --------
    >>> write_wav_mono(note_with_glissando_vibrato())  # glissando + vibrato
    >>> s = horizontal_stack(
    ...     *[adsr(sonic_vector=note_with_glissando_vibrato(i, j))
    ...      for i, j in zip([220, 440, 4000], [440, 220, 220])])
    >>> write_wav_mono(s)  # writes a file with glissandi and vibratos

    """
    sample_rate = resolve_rate(sample_rate)
    _require_a_ratio(start_freq, end_freq)
    waveform_table = np.asarray(waveform_table, dtype=np.float64)
    vibrato_waveform_table = np.array(vibrato_waveform_table)
    lambda_pv = render_length(duration, sample_rate, number_of_samples)
    samples = np.arange(lambda_pv)

    lv = len(vibrato_waveform_table)
    # LUT indexes
    gammav = _entries(samples * vibrato_freq * lv / sample_rate)
    # values of the oscillatory pattern at each sample
    tv = vibrato_waveform_table[gammav % lv]

    # A single sample sits at the start; it has no interval to divide by.
    intervals = max(lambda_pv - 1, 1)
    if alpha != 1 or alpha_vibrato != 1:
        f = start_freq * (end_freq / start_freq) ** \
            _bent(samples / intervals, alpha) * 2. ** \
            _signed_power(tv * max_pitch_dev / 12, alpha_vibrato,
                          'alpha_vibrato')
    else:
        # Both indices are 1 here, so neither bends anything. This raised
        # the vibrato to the glissando's index, which, being 1, returned it
        # as it was.
        f = start_freq * (end_freq / start_freq) ** \
            (samples / intervals) * 2. ** (tv * max_pitch_dev / 12)
    length = len(waveform_table)
    gamma = _entries(_integrate_phase(f * length / sample_rate, length))
    s = waveform_table[gamma % length]
    return s


def _exponential_positions(start, end, curve):
    """Interpolate exponentially from `start` to `end` along `curve`.

    A coordinate that does not change is held, zero included: a source
    straight ahead moving away keeps ``x = 0`` the whole way, and holding
    it needs no ratio.

    Raises
    ------
    ValueError
        If the two ends differ and either is zero or they differ in sign.
        The expression is ``start * (end / start) ** curve``, and a
        negative base raised to a fractional power is not a real number --
        it silently produced NaN, which then propagated into the audio.
    """
    if start == end:
        return np.full(np.shape(curve), float(start))
    if start == 0 or end == 0 or (start < 0) != (end < 0):
        raise ValueError(
            f"an exponential transition cannot run from {start} to {end}: "
            "the positions must share a sign and be non-zero. Use 'lin' "
            "for a path that reaches or crosses an axis through the "
            "listener."
        )
    return start * (end / start) ** curve


def _fit_to_samples(sonic_vector, number_of_samples):
    """Truncate or zero-pad ``sonic_vector`` to ``number_of_samples``.

    The single-note routines read ``number_of_samples`` as the length to
    synthesise in place of ``duration * sample_rate``. The sequence
    routines have no single duration to override -- their length is the
    sum of their segments -- so they honour the parameter by fitting the
    rendered result to it, which is what their docstrings promise: "the
    number of samples of the sound". Both had declared the parameter and
    ignored it, so callers passing it got a sound of another length.

    A stereo result is fitted per channel, the fit running along the last
    axis in either case. None leaves the render as it is; zero is a render
    of no samples, in its own shape, and so is a negative count, as it is
    in every routine here. It was a slice's end, which counts back from
    the end: five fewer than five samples came back as all but the last
    five of a fourteen-second render.
    """
    if number_of_samples is None:
        return sonic_vector
    count = max(0, number_of_samples)
    length = sonic_vector.shape[-1]
    if count <= length:
        return sonic_vector[..., :count]
    pad_shape = sonic_vector.shape[:-1] + (count - length,)
    return np.concatenate((sonic_vector, np.zeros(pad_shape)), axis=-1)


def _whole_or_none(number_of_samples):
    """A sequence routine's count, read before it renders anything.

    The routine fits its render to the count at the end, and a count
    that is no count was refused there, by the slice that fits it, after
    the whole render had been made.
    """
    if number_of_samples is None:
        return None
    return whole_count(number_of_samples)


def note_with_vibrato_seq_localization(freqs=(220, 440, 330),
                                       durations=((2, 3), (2, 5, 3),
                                                  (2, 5, 6, 1, .4),
                                                  (4, 6, 1)),
                                       vibratos_freqs=((2, 6, 1),
                                                       (.5, 15, 2, 6, 3)),
                                       vibratos_max_pitch_devs=(
                                           (2, 1, 5), (4, 3, 7, 10, 3)),
                                       alpha=((1, 1), (1, 1, 1),
                                              (1, 1, 1, 1, 1), (1, 1, 1)),
                                       x=(-10, 10, 5, 3), y=(1, 1, .1, .1),
                                       method=('lin', 'exp', 'lin'),
                                       waveform_tables=(
                                           (WAVEFORM_TRIANGULAR,
                                            WAVEFORM_TRIANGULAR),
                                           (WAVEFORM_SINE,
                                            WAVEFORM_TRIANGULAR,
                                            WAVEFORM_SINE),
                                           (WAVEFORM_SINE, WAVEFORM_SINE,
                                            WAVEFORM_SINE, WAVEFORM_SINE,
                                            WAVEFORM_SINE)),
                                       stereo=True, zeta=0.215, air_temp=20,
                                       number_of_samples=None,
                                       sample_rate=None, **renamed):
    """
    A sound with arbitrary meta-vibratos, transitions of frequency and
    localization.

    Parameters
    ----------
    freqs : sequence of scalars
        Positive frequencies at each end of the pitch transitions.
    durations : list of lists of scalars
        The durations of the pitch transitions and then of the
        vibratos and then of the position transitions, in seconds. Each
        segment is as many whole samples as its duration lasts. A position
        transition must span at least one sample to define its velocity.
    vibratos_freqs : list of lists of scalars
        The frequencies of each vibrato.
    vibratos_max_pitch_devs : list of lists of scalars
        The maximum deviation of pitch in the vibratos in semitones.
    alpha : list of lists of scalars
        Indexes to distort the pitch deviations of the transitions
        and the vibratos.
        A zero vibrato index selects the undistorted oscillation.
    x : sequence of scalars
        The x positions at each end of the transitions.
    y : sequence of scalars
        The y positions at each end of the transitions.
    method : list of strings
        An entry for each transition of location: 'exp' or 'exponential'
        for exponential and 'lin' or 'linear' for linear. An
        exponential transition moves each coordinate by a constant ratio,
        so a coordinate that changes may not start or end at zero or
        change sign; one that stays the same, zero included, is held.
    waveform_tables : list of lists of array_likes
        The tables with the waveforms to synthesize the sound
        and then for the oscillatory patterns of the vibratos.
        All the tables for f should have the same size.
    stereo : boolean
        If True, returns a (2, nsamples) array representing
        a stereo sound. Else it returns a simple array
        for a mono sound.
    zeta : scalar
        The distance between the ears in meters.
    air_temp : scalar
        The air temperature in Celsius.
        (Used to calculate the acoustic velocity.)
    number_of_samples : scalar or None
        If given, truncate or zero-pad the complete render to this
        length, including the initial interaural delay.
    sample_rate : scalar or None
        The sample rate.
        None, the default, is the rate :func:`music.get_sample_rate` returns.
    **renamed
        ``max_pitch_devs``, what ``vibratos_max_pitch_devs`` was called
        before it took the name :func:`note_with_vibratos_glissandos`
        gives it. Still accepted, with a :class:`DeprecationWarning`.

    Returns
    -------
    s : ndarray
        The PCM samples of the sound: two channels, of shape ``(2, n)``,
        when `stereo` is true, and one, of shape ``(n,)``, when it is
        false.

    Raises
    ------
    ValueError
        If a pitch endpoint is not positive, a position transition
        spans fewer than one sample, an exponential position transition
        has no ratio to move a coordinate by, or an entry of `method` is
        none of the four names above. Anything but 'exp' used to move
        linearly, 'exponential' included.

        If `alpha` is negative: it bends a transition or vibrato through zero,
        where a negative power has no finite value, and the render
        came back holding infinity behind a warning.

        If `zeta` is negative: it is the distance between the ears, and
        below zero the interaural delay reached numpy as an array of
        negative length.

    See Also
    --------
    note_with_glissando_vibrato : A note with a glissando and a vibrato.
    note_with_doppler : A note with a simple linear transition of location.
    note_with_two_vibratos_glissando : A note with a glissando and two
                                       vibratos.
    note_with_two_vibratos : A note with a vibrato with two oscillatory
                             patterns.
    note : a basic musical note without vibrato.
    note_with_vibrato : a musical note with an oscillation of pitch.
    tremolo : a tremolo, an oscillation of loudness.
    fade : fade in and out.
    loud : a transition of loudness.

    Notes
    -----
    The frequency at each sample is what
    :func:`note_with_vibratos_glissandos` makes it (``eq:freqExponencial``,
    ``eq:vbrF``) times the Doppler factor of the source's movement, and the
    amplitude is the inverse of its distance, both as
    :func:`note_with_doppler` writes them (``eq:fDoppler``). In stereo that
    is each ear's own, and the farther ear starts later by the delay
    between the two at the start.

    A one-sample pitch transition uses its starting frequency for a
    positive curve index; an index of zero jumps directly to the endpoint.
    After the pitch sequence ends its final frequency is held; completed
    vibratos contribute no further modulation. After movement ends the
    source stays at its final coordinates, with zero radial velocity.

    Cite the following article whenever you use this function.

    References
    ----------
    .. [1] Fabbri, Renato, et al. "Musical elements in the discrete-time
           representation of sound." arXiv preprint arXiv:abs/1412.6853 (2017)

    Examples
    --------
    >>> write_wav_stereo(note_with_vibrato_seq_localization())

    """
    _require_ears(zeta)
    sample_rate = resolve_rate(sample_rate)
    number_of_samples = _whole_or_none(number_of_samples)
    vibratos_max_pitch_devs = renamed_arguments(
        'note_with_vibrato_seq_localization', renamed,
        max_pitch_devs='vibratos_max_pitch_devs').get(
            'vibratos_max_pitch_devs', vibratos_max_pitch_devs)
    waveform_tables = tuple(tuple(np.asarray(table, dtype=float)
                                  for table in row)
                            for row in waveform_tables)
    if any(sample_count(dur, sample_rate) < 1 for dur in durations[-1]):
        raise ValueError(
            "each location duration must span at least one sample")
    linear = [_transition_is_linear(m) for m in method]

    # pitch transition contributions
    pitch_parts = []
    for i, dur in enumerate(durations[0]):
        lambda_ = sample_count(dur, sample_rate)
        samples = np.arange(lambda_)
        f1, f2 = freqs[i:i + 2]
        _require_a_ratio(f1, f2)
        # A single sample sits at the start; it has no interval to divide by.
        intervals = max(lambda_ - 1, 1)
        if alpha[0][i] != 1:
            f = f1 * (f2 / f1) ** _bent(samples / intervals, alpha[0][i])
        else:
            f = f1 * (f2 / f1) ** (samples / intervals)
        pitch_parts.append(f)
    ft = np.hstack(pitch_parts)

    # vibrato contributions: one line per vibrato, each the concatenation of
    # that vibrato's own segments
    v_: list = []
    for i, vib in enumerate(durations[1:-1]):
        segments = []
        for j, dur in enumerate(vib):
            samples = np.arange(sample_count(dur, sample_rate))
            lv = len(waveform_tables[i + 1][j])
            gammav = _entries(samples * vibratos_freqs[i][j] * lv /
                              sample_rate)  # LUT indexes
            # values of the oscillatory pattern at each sample
            tv = waveform_tables[i + 1][j][gammav % lv]
            if alpha[i + 1][j] != 0:
                f = 2. ** _signed_power(
                    tv * vibratos_max_pitch_devs[i][j] / 12,
                    alpha[i + 1][j], 'alpha')
            else:
                f = 2. ** (tv * vibratos_max_pitch_devs[i][j] / 12)
            segments.append(f)

        v_.append(np.hstack(segments))

    v_ = [ft] + v_

    # Doppler/location localization contributions
    speed = 331.3 + .606 * air_temp
    f_parts: list = []
    iid_parts: list = []
    if stereo:
        for i in range(len(method)):
            a = alpha[-1][i]
            lambda_d = sample_count(durations[-1][i], sample_rate)
            if not linear[i]:
                if a == 1:
                    foo = np.arange(lambda_d + 1) / lambda_d
                else:
                    foo = (np.arange(lambda_d + 1) / lambda_d) ** a
                xi = _exponential_positions(x[i], x[i + 1], foo)
                yi = _exponential_positions(y[i], y[i + 1], foo)
            else:
                xi = x[i] + (x[i + 1] - x[i]) * np.arange(lambda_d + 1) / \
                    lambda_d
                yi = y[i] + (y[i + 1] - y[i]) * np.arange(lambda_d + 1) / \
                    lambda_d
            dl = np.sqrt((xi + zeta / 2) ** 2 + yi ** 2)
            dr = np.sqrt((xi - zeta / 2) ** 2 + yi ** 2)
            if len(f_parts) == 0:
                itd0 = (dl[0] - dr[0]) / speed
                lambda_itd = itd0 * sample_rate
            iid_al = 1 / dl
            iid_ar = 1 / dr

            vsl = sample_rate * (dl[1:] - dl[:-1])
            vsr = sample_rate * (dr[1:] - dr[:-1])
            fl = speed / (speed + vsl)
            fr = speed / (speed + vsr)

            f_parts.append(np.vstack((fl, fr)))
            iid_parts.append(np.vstack((iid_al[:-1], iid_ar[:-1])))
    else:
        for i in range(len(method)):
            a = alpha[-1][i]
            lambda_d = sample_count(durations[-1][i], sample_rate)
            if not linear[i]:
                if a == 1:
                    foo = np.arange(lambda_d + 1) / lambda_d
                else:
                    foo = (np.arange(lambda_d + 1) / lambda_d) ** a
                xi = _exponential_positions(x[i], x[i + 1], foo)
                yi = _exponential_positions(y[i], y[i + 1], foo)
            else:
                xi = x[i] + (x[i + 1] - x[i]) * np.arange(lambda_d + 1) / \
                    lambda_d
                yi = y[i] + (y[i + 1] - y[i]) * np.arange(lambda_d + 1) / \
                    lambda_d
            # The distance to the listener, as dl and dr are in the stereo
            # branch above. Naming it `durations` clobbered the parameter
            # that the next iteration reads lambda_d from.
            dm = np.sqrt(xi ** 2 + yi ** 2)
            iid = 1 / dm

            # velocities at each point
            vs = sample_rate * (dm[1:] - dm[:-1])
            # A per-segment value, as fl and fr are above; assigning it
            # to the accumulator overwrote what the next line appends to.
            fm = speed / (speed + vs)

            f_parts.append(fm)
            iid_parts.append(iid[:-1])
    f_ = np.hstack(f_parts)
    iid_a = np.hstack(iid_parts)

    # find maximum size, fill others with ones
    amax = max([len(i) if len(i.shape) == 1 else len(i[0]) for i in v_ + [f_]])
    for i, contrib in enumerate(v_[1:]):
        v_[i + 1] = np.hstack((contrib, np.ones(amax - len(contrib))))
    v_[0] = np.hstack((v_[0], np.ones(amax - len(v_[0])) * freqs[-1]))
    if stereo:
        f_ = np.hstack((f_, np.ones((2, amax - len(f_[0])))))
    else:
        f_ = np.hstack((f_, np.ones(amax - len(f_))))

    length = len(waveform_tables[0][0])
    if not stereo:
        # One more contribution, as `v_ + [f_[0]]` does per channel in the
        # stereo branch below; extend() spread f_ into its 600k scalars and
        # left v_ inhomogeneous for np.prod.
        f = np.prod(v_ + [f_], axis=0)
        gamma = _entries(_integrate_phase(f * length / sample_rate, length))
        s_ = []
        pointer = 0
        for i, t in enumerate(waveform_tables[0]):
            lambda_d = sample_count(durations[0][i], sample_rate)
            s = t[gamma[pointer:pointer + lambda_d] % length]
            pointer += lambda_d
            s_.append(s)
        s = t[gamma[pointer:] % length]
        s_.append(s)
        s = np.hstack(s_)
        s[:len(iid_a)] *= iid_a
        s[len(iid_a):] *= iid[-1]
    else:
        # left channel
        Vl = v_ + [f_[0]]
        f = np.prod(Vl, axis=0)
        gamma = _entries(_integrate_phase(f * length / sample_rate, length))
        s_ = []
        pointer = 0
        for i, t in enumerate(waveform_tables[0]):
            lambda_d = sample_count(durations[0][i], sample_rate)
            s = t[gamma[pointer:pointer + lambda_d] % length]
            pointer += lambda_d
            s_.append(s)
        s = t[gamma[pointer:] % length]
        s_.append(s)
        tl = np.hstack(s_)
        tl[:len(iid_a[0])] *= iid_a[0]
        tl[len(iid_a[0]):] *= iid_al[-1]

        # right channel
        vr = v_ + [f_[1]]
        f = np.prod(vr, axis=0)
        gamma = _entries(_integrate_phase(f * length / sample_rate, length))
        s_ = []
        pointer = 0
        for i, t in enumerate(waveform_tables[0]):
            lambda_d = sample_count(durations[0][i], sample_rate)
            s = t[gamma[pointer:pointer + lambda_d] % length]
            pointer += lambda_d
            s_.append(s)
        s = t[gamma[pointer:] % length]
        s_.append(s)
        tr = np.hstack(s_)
        tr[:len(iid_a[1])] *= iid_a[1]
        tr[len(iid_a[1]):] *= iid_ar[-1]

        if x[0] > 0:
            tl = np.hstack((np.zeros(int(lambda_itd)), tl))
            tr = np.hstack((tr, np.zeros(int(lambda_itd))))
        else:
            tl = np.hstack((tl, np.zeros(-int(lambda_itd))))
            tr = np.hstack((np.zeros(-int(lambda_itd)), tr))
        s = np.vstack((tl, tr))
    return _fit_to_samples(s, number_of_samples)


def note_with_two_vibratos_glissando(
        start_freq: float = 220, end_freq: float = 440, duration: float = 2,
        vibrato_freq: float = 2, secondary_vibrato_freq: float = 6,
        max_pitch_dev: float = 2, secondary_max_pitch_dev: float = .5,
        alpha: float = 1, alphav1: float = 1, alphav2: float = 1,
        waveform_table: ArrayLike = WAVEFORM_TRIANGULAR,
        vibrato_waveform_table: ArrayLike = WAVEFORM_SINE,
        secondary_vibrato_waveform_table: ArrayLike = WAVEFORM_SINE,
        number_of_samples: int | None = None,
        sample_rate: int | None = None,
        **renamed: Any) -> NDArray[np.float64]:
    r"""
    A note with a glissando and a vibrato that also has a secondary
    oscillatory pattern.

    Parameters
    ----------
    start_freq : scalar
        The starting frequency.
    end_freq : scalar
        The final frequency.
    duration : scalar
        The duration of the sound in seconds.
    vibrato_freq : scalar
        The frequency of the vibrato.
    secondary_vibrato_freq : scalar
        The frequency of the secondary pattern of the vibrato.
    max_pitch_dev : scalar
        The maximum deviation of pitch in the vibrato in semitones.
    secondary_max_pitch_dev : scalar
        The maximum deviation in semitones of pitch in the
        secondary pattern of the vibrato.
    alpha : scalar
        An index to begin the transitions faster or slower.
        If alpha != 1, the transition is not of linear pitch.
    alphav1 : scalar
        An index to distort the pitch deviation of the vibrato.
    alphav2 : scalar
        An index to distort the pitch deviation of the
        secondary pattern of the vibrato.
    waveform_table : array_like
        The table with the waveform to synthesize the sound.
    vibrato_waveform_table : array_like
        The table with the waveform for the vibrato oscillatory pattern.
    secondary_vibrato_waveform_table : array_like
        The table with the waveform for the
        secondary pattern of the vibrato.
    number_of_samples : scalar or None
        The number of samples of the sound.
        If given, duration is not used, and zero is no samples.
    sample_rate : scalar or None
        The sample rate.
        None, the default, is the rate :func:`music.get_sample_rate` returns.
    **renamed
        ``tabv1`` and ``tabv2``, what ``vibrato_waveform_table`` and
        ``secondary_vibrato_waveform_table`` were called before they took
        the names :func:`note_with_two_vibratos` gives them. Still
        accepted, with a :class:`DeprecationWarning`.

    Returns
    -------
    s : ndarray
        A numpy array where each value is a PCM sample of the sound.

    Raises
    ------
    ValueError
        If `alpha` is negative: it bends a transition through zero,
        where a negative power has no finite value, and the render
        came back holding infinity behind a warning.

        If `alphav1` is negative: it bends a vibrato through zero,
        where a negative power has no finite value, and the render
        came back holding infinity behind a warning.

        If `alphav2` is negative: it bends a vibrato through zero,
        where a negative power has no finite value, and the render
        came back holding infinity behind a warning.

    See Also
    --------
    note_with_glissando_vibrato : A note with a glissando and a vibrato.
    note_with_two_vibratos : A note with a vibrato with two oscillatory
                             patterns.
    note_with_vibratos_glissandos : A note with arbitrary pitch transitions and
                                    vibratos.
    note_with_vibrato : a musical note with an oscillation of pitch.
    note : a basic musical note without vibrato.
    tremolo : a tremolo, an oscillation of loudness.
    fade : fade in or out.
    loud : a transition of loudness.

    Notes
    -----
    The frequency at each sample is :func:`note_with_glissando`'s
    (``eq:freqExponencial``) times what each vibrato bends it by, as
    :func:`note_with_vibrato` writes one (``eq:vbrF``):

    .. math::

        f_i = f_0 \left(\frac{f_{\Lambda-1}}{f_0}\right)^{\left(
        \frac{i}{\Lambda-1}\right)^{\alpha}}
        \, 2^{t'_i \nu_1 / 12} \, 2^{t''_i \nu_2 / 12},

    where :math:`t'_i` and :math:`t''_i` are the patterns the two vibratos
    read from their tables, and :math:`\nu_1` and :math:`\nu_2` are
    `max_pitch_dev` and `secondary_max_pitch_dev`. The note's table is read
    where those frequencies accumulate.

    Examples
    --------
    >>> write_wav_mono(note_with_two_vibratos_glissando())
    >>> s = horizontal_stack(
    ...     *[adsr(sonic_vector=note_with_two_vibratos_glissando(
    ...         secondary_vibrato_freq=i, max_pitch_dev=j))
    ...       for i, j in zip([330, 440, 100], [8, 2, 15])])
    >>> write_wav_mono(s)

    """
    sample_rate = resolve_rate(sample_rate)
    given = renamed_arguments(
        'note_with_two_vibratos_glissando', renamed,
        tabv1='vibrato_waveform_table',
        tabv2='secondary_vibrato_waveform_table')
    vibrato_waveform_table = np.array(
        given.get('vibrato_waveform_table', vibrato_waveform_table))
    secondary_vibrato_waveform_table = np.array(given.get(
        'secondary_vibrato_waveform_table', secondary_vibrato_waveform_table))
    _require_a_ratio(start_freq, end_freq)
    waveform_table = np.asarray(waveform_table, dtype=np.float64)
    lambda_pvv = render_length(duration, sample_rate, number_of_samples)
    samples = np.arange(lambda_pvv)

    lv1 = len(vibrato_waveform_table)
    # LUT indexes
    gammav1 = _entries(samples * vibrato_freq * lv1 / sample_rate)
    # values of the oscillatory pattern at each sample
    tv1 = vibrato_waveform_table[gammav1 % lv1]

    lv2 = len(secondary_vibrato_waveform_table)
    # LUT indexes
    gammav2 = _entries(samples * secondary_vibrato_freq * lv2 / sample_rate)
    # values of the oscillatory pattern at each sample. This read the
    # first table, as the MASS reference still does, so the second
    # vibrato's waveform was the first one's: the second table was
    # accepted, documented and used only for its length. Two tables of
    # different lengths then indexed the shorter one with the longer
    # one's modulus and raised IndexError.
    tv2 = secondary_vibrato_waveform_table[gammav2 % lv2]

    # A single sample sits at the start; it has no interval to divide by.
    intervals = max(lambda_pvv - 1, 1)
    if alpha != 1 or alphav1 != 1 or alphav2 != 1:
        f = start_freq * (end_freq / start_freq) ** \
            _bent(samples / intervals, alpha) * 2. ** \
            _signed_power(tv1 * max_pitch_dev / 12, alphav1, 'alphav1') \
            * 2. ** _signed_power(tv2 * secondary_max_pitch_dev / 12,
                                  alphav2, 'alphav2')
    else:
        f = start_freq * (end_freq / start_freq) ** \
            (samples / intervals) * 2. ** \
            ((tv1 * max_pitch_dev / 12)) * 2. ** \
            (tv2 * secondary_max_pitch_dev / 12)
    length = len(waveform_table)
    gamma = _entries(_integrate_phase(f * length / sample_rate, length))
    s = waveform_table[gamma % length]
    return s


def note_with_vibratos_glissandos(freqs=(220, 440, 330),
                                  durations=((2, 3), (2, 5, 3),
                                             (2, 5, 6, 1, .4)),
                                  vibratos_freqs=((2, 6, 1),
                                                  (.5, 15, 2, 6, 3)),
                                  vibratos_max_pitch_devs=((2, 1, 5),
                                                           (4, 3, 7, 10, 3)),
                                  alpha=((1, 1), (1, 1, 1), (1, 1, 1, 1, 1)),
                                  waveform_tables=((WAVEFORM_TRIANGULAR,
                                                    WAVEFORM_TRIANGULAR),
                                                   (WAVEFORM_SINE,
                                                    WAVEFORM_TRIANGULAR,
                                                    WAVEFORM_SINE),
                                                   (WAVEFORM_SINE,
                                                    WAVEFORM_SINE,
                                                    WAVEFORM_SINE,
                                                    WAVEFORM_SINE,
                                                    WAVEFORM_SINE)),
                                  number_of_samples=None, sample_rate=None):
    r"""
    A note with an arbitrary sequence of pitch transition and a meta-vibrato.

    A meta-vibrato consists in multiple vibratos.
    The sequence of pitch transitions is a glissandi.

    A one-sample pitch transition uses its starting frequency for a
    positive curve index; an index of zero jumps directly to the endpoint.
    After the pitch sequence ends, its last frequency is held. Completed
    vibratos contribute no further modulation.

    Parameters
    ----------
    freqs : sequence of scalars
        Positive frequencies at each end of the pitch transitions.
    durations : list of lists of scalars
        Durations of the pitch transitions and then of the vibratos, in
        seconds. Every segment is as many whole samples as its duration
        lasts.
    vibratos_freqs : list of lists of scalars
        The frequencies of each vibrato.
    vibratos_max_pitch_devs : list of lists of scalars
        The maximum deviation of pitch in the vibratos in semitones.
    alpha : list of lists of scalars
        Indexes to distort the pitch deviations of the transitions
        and the vibratos.
        A zero vibrato index selects the undistorted oscillation.
    waveform_tables : list of lists of array_likes
        The tables with the waveforms to synthesize the sound
        and for the oscillatory patterns of the vibratos.
        All the tables for f should have the same size.
    number_of_samples : scalar or None
        If given, truncate or zero-pad the complete render to this length.
    sample_rate : scalar or None
        The sample rate.
        None, the default, is the rate :func:`music.get_sample_rate` returns.

    Returns
    -------
    s : ndarray
        A numpy array where each value is a PCM sample of the sound.

    Raises
    ------
    ValueError
        If a pitch endpoint is not positive.

        If `alpha` is negative: it bends a transition or vibrato through zero,
        where a negative power has no finite value, and the render
        came back holding infinity behind a warning.

    See Also
    --------
    note_with_glissando_vibrato : A note with a glissando and a vibrato.
    note_with_two_vibratos_glissando : A note with a glissando and two
                                       vibratos.
    note_with_two_vibratos : A note with a vibrato with two oscillatory
                             patterns.
    note : a basic musical note without vibrato.
    note_with_vibrato : a musical note with an oscillation of pitch.
    tremolo : a tremolo, an oscillation of loudness.
    fade : fade in and out.
    loud : a transition of loudness.

    Notes
    -----
    The frequency at each sample is that of the glissando then playing, as
    :func:`note_with_glissando` writes it (``eq:freqExponencial``), times
    what each line of vibratos bends it by, as :func:`note_with_vibrato`
    writes one (``eq:vbrF``):

    .. math::

        f_i = g_i \prod_k 2^{t'_{k,i} \nu_{k,i} / 12},

    where :math:`g_i` is the glissando's frequency, and :math:`t'_{k,i}`
    and :math:`\nu_{k,i}` the pattern and the depth of the vibrato then
    playing in line :math:`k`. Each starts its pattern anew. The tables are
    read where the frequencies accumulate, so the phase runs on from one
    glissando to the next.

    Examples
    --------
    >>> write_wav_mono(note_with_vibratos_glissandos())

    """
    sample_rate = resolve_rate(sample_rate)
    number_of_samples = _whole_or_none(number_of_samples)
    waveform_tables = tuple(tuple(np.asarray(table, dtype=np.float64)
                                  for table in row)
                            for row in waveform_tables)
    # pitch transition contributions
    f_ = []
    for i, dur in enumerate(durations[0]):
        lambda_ = sample_count(dur, sample_rate)
        samples = np.arange(lambda_)
        f1, f2 = freqs[i:i + 2]
        _require_a_ratio(f1, f2)
        intervals = max(lambda_ - 1, 1)
        if alpha[0][i] != 1:
            f = f1 * (f2 / f1) ** _bent(samples / intervals, alpha[0][i])
        else:
            f = f1 * (f2 / f1) ** (samples / intervals)
        f_.append(f)
    ft = np.hstack(f_)

    # vibrato contributions: one line per vibrato, each the concatenation of
    # that vibrato's own segments
    v_: list = []
    for i, vib in enumerate(durations[1:]):
        segments = []
        for j, dur in enumerate(vib):
            samples = np.arange(sample_count(dur, sample_rate))
            lv = len(waveform_tables[i + 1][j])
            gammav = _entries(samples * vibratos_freqs[i][j] * lv /
                              sample_rate)  # LUT indexes
            # values of the oscillatory pattern at each sample
            tv = waveform_tables[i + 1][j][gammav % lv]
            if alpha[i + 1][j] != 0:
                f = 2. ** _signed_power(
                    tv * vibratos_max_pitch_devs[i][j] / 12,
                    alpha[i + 1][j], 'alpha')
            else:
                f = 2. ** (tv * vibratos_max_pitch_devs[i][j] / 12)
            segments.append(f)

        v_.append(np.hstack(segments))

    # find maximum size, fill others with ones
    v_ = [ft] + v_
    amax = max([len(i) for i in v_])
    for i, contrib in enumerate(v_[1:]):
        v_[i + 1] = np.hstack((contrib, np.ones(amax - len(contrib))))
    v_[0] = np.hstack((v_[0], np.ones(amax - len(v_[0])) * freqs[-1]))

    f = np.prod(v_, axis=0)
    length = len(waveform_tables[0][0])
    gamma = _entries(_integrate_phase(f * length / sample_rate, length))
    s_ = []
    pointer = 0
    for i, t in enumerate(waveform_tables[0]):
        lambda_2 = sample_count(durations[0][i], sample_rate)
        s = t[gamma[pointer:pointer + lambda_2] % length]
        pointer += lambda_2
        s_.append(s)
    s = t[gamma[pointer:] % length]
    s_.append(s)
    s = np.hstack(s_)
    return _fit_to_samples(s, number_of_samples)


def note_with_vibrato(
        freq: float = 220, duration: float = 2, vibrato_freq: float = 4,
        max_pitch_dev: float = 2,
        waveform_table: ArrayLike = WAVEFORM_TRIANGULAR,
        vibrato_waveform_table: ArrayLike = WAVEFORM_SINE,
        alpha: float = 1, number_of_samples: int | None = None,
        sample_rate: int | None = None) -> NDArray[np.float64]:
    r"""
    Synthesize a musical note with a vibrato.

    A vibrato is an oscillatory pattern of pitch [1]. A `max_pitch_dev`
    of zero is a note without one.

    Parameters
    ----------
    freq : scalar
        The frequency of the note in Hertz.
    duration : scalar
        The duration of the note in seconds.
    vibrato_freq : scalar
        The frequency of the vibrato oscillations in Hertz.
    max_pitch_dev : scalar
        The maximum deviation of pitch in the vibrato in semitones.
    waveform_table : array_like
        The table with the waveform to synthesize the sound.
    vibrato_waveform_table : array_like
        The table with the waveform for the vibrato oscillatory pattern.
    alpha : scalar
        An index to distort the vibrato [1].
        If alpha != 1, the vibrato is not of linear pitch.
    number_of_samples : integer or None
        The number of samples in the sound.
        If given, duration is ignored, and zero is no samples.
    sample_rate : integer or None
        The sample rate.
        None, the default, is the rate :func:`music.get_sample_rate` returns.

    Returns
    -------
    result : ndarray
        A numpy array where each value is a PCM sample of the note.

    Raises
    ------
    ValueError
        If `alpha` is negative: it bends a vibrato through zero,
        where a negative power has no finite value, and the render
        came back holding infinity behind a warning.

    See Also
    --------
    note : A basic musical note without vibrato.
    tremolo : A tremolo, an oscillation of loudness.
    note_with_fm : A linear oscillation of the frequency (not linear pitch).
    am : A linear oscillation of amplitude (not linear loudness).

    Notes
    -----
    The vibrato's pattern is read from its own table at its own
    frequency, as :func:`note` reads a table; it sets the note's
    frequency at each sample, and the note's table is read where those
    frequencies accumulate. In the article's terms [1], those of
    ``eq:vbrGamma``, ``eq:vbrAux``, ``eq:vbrF``, ``eq:vbrGamma2`` and
    ``eq:vbrT``:

    .. math::

        t'_i = \tilde{m}_{\gamma'_i \bmod \tilde{\Lambda}_M}, \qquad
        \gamma'_i = \left\lfloor i f' \frac{\tilde{\Lambda}_M}{f_s}
        \right\rfloor,

        f_i = f \, 2^{t'_i \nu / 12}, \qquad
        t_i = \tilde{l}_{\gamma_i \bmod \tilde{\Lambda}}, \qquad
        \gamma_i = \left\lfloor \sum_{j=0}^{i} f_j
        \frac{\tilde{\Lambda}}{f_s} \right\rfloor,

    where :math:`\tilde{m}` is `vibrato_waveform_table`, of length
    :math:`\tilde{\Lambda}_M`, :math:`f'` is `vibrato_freq`, :math:`\nu`
    is `max_pitch_dev` and the rest is as in :func:`note`. A pattern
    between -1 and 1 takes the pitch :math:`\nu` semitones either way.
    With `alpha` other than 1 the exponent :math:`x = t'_i \nu / 12` is
    bent to :math:`\operatorname{sgn}(x) |x|^{\alpha}`, an index the
    article gives transitions but not vibratos; see DISCREPANCIES.md.

    Cite the following article whenever you use this function.

    References
    ----------
    .. [1] Fabbri, Renato, et al. "Musical elements in the discrete-time
           representation of sound." arXiv preprint arXiv:abs/1412.6853 (2017)

    Examples
    --------
    >>> write_wav_mono(note_with_vibrato())  # writes a WAV file of a note
    >>> s = horizontal_stack(
    ...     *[note_with_vibrato(i, j) for i, j in zip([200, 500, 100],
    ... [2, 1, 2])])
    >>> s2 = note_with_vibrato(440, 1.5, 6, 1)

    """
    sample_rate = resolve_rate(sample_rate)
    waveform_table = np.asarray(waveform_table, dtype=np.float64)
    vibrato_waveform_table = np.array(vibrato_waveform_table)
    lambda_v = render_length(duration, sample_rate, number_of_samples)
    samples = np.arange(lambda_v)

    vibrato_waveform_table_length = len(vibrato_waveform_table)
    gamma_v = _entries(samples * vibrato_freq * vibrato_waveform_table_length /
                       sample_rate)  # LUT indexes
    # values of the oscillatory pattern at each sample
    t_v = vibrato_waveform_table[gamma_v % vibrato_waveform_table_length]

    # frequency in Hz at each sample
    if alpha == 1:
        f = freq * 2. ** (t_v * max_pitch_dev / 12)
    else:
        f = freq * 2. ** _signed_power(t_v * max_pitch_dev / 12, alpha,
                                       'alpha')
    waveform_table_length = len(waveform_table)
    # shift in table between each sample
    d_gamma = f * (waveform_table_length / sample_rate)
    # total shift at each sample
    gamma = _entries(_integrate_phase(d_gamma, waveform_table_length))
    # final sample lookup
    result = waveform_table[gamma % waveform_table_length]
    return result


def note_with_two_vibratos(
        freq: float = 220, duration: float = 2, vibrato_freq: float = 2,
        secondary_vibrato_freq: float = 6, max_pitch_dev: float = 2,
        secondary_max_pitch_dev: float = 4,
        alphav1: float = 1, alphav2: float = 1,
        waveform_table: ArrayLike = WAVEFORM_TRIANGULAR,
        vibrato_waveform_table: ArrayLike = WAVEFORM_SINE,
        secondary_vibrato_waveform_table: ArrayLike = WAVEFORM_SINE,
        number_of_samples: int | None = None,
        sample_rate: int | None = None,
        **renamed: Any) -> NDArray[np.float64]:
    r"""
    A note with a vibrato that also has a secondary oscillatory pattern.

    Parameters
    ----------
    freq : scalar
        The frequency of the note.
    duration : scalar
        The duration of the sound in seconds.
    vibrato_freq : scalar
        The frequency of the vibrato.
    secondary_vibrato_freq : scalar
        The frequency of the secondary pattern of the vibrato.
    max_pitch_dev : scalar
        The maximum deviation of pitch in the vibrato in semitones.
    secondary_max_pitch_dev : scalar
        The maximum deviation in semitones of pitch in the
        secondary pattern of the vibrato.
    alphav1 : scalar
        An index to distort the pitch deviation of the vibrato.
    alphav2 : scalar
        An index to distort the pitch deviation of the
        secondary pattern of the vibrato.
    waveform_table : array_like
        The table with the waveform to synthesize the sound.
    vibrato_waveform_table : array_like
        The table with the waveform for the vibrato oscillatory pattern.
    secondary_vibrato_waveform_table : array_like
        The table with the waveform for the
        secondary pattern of the vibrato.
    number_of_samples : scalar or None
        The number of samples of the sound.
        If given, duration is not used, and zero is no samples.
    sample_rate : scalar or None
        The sample rate.
        None, the default, is the rate :func:`music.get_sample_rate` returns.
    **renamed
        ``nu1``, ``nu2`` and ``sec_vibrato_waveform_table``, what
        ``max_pitch_dev``, ``secondary_max_pitch_dev`` and
        ``secondary_vibrato_waveform_table`` were called before they took
        the names :func:`note_with_two_vibratos_glissando` gives them.
        Still accepted, with a :class:`DeprecationWarning`.

    Returns
    -------
    s : ndarray
        A numpy array where each value is a PCM sample of the sound.

    Raises
    ------
    ValueError
        If `alphav1` is negative: it bends a vibrato through zero,
        where a negative power has no finite value, and the render
        came back holding infinity behind a warning.

        If `alphav2` is negative: it bends a vibrato through zero,
        where a negative power has no finite value, and the render
        came back holding infinity behind a warning.

    See Also
    --------
    note_with_glissando_vibrato : A note with a glissando and a vibrato.
    note_with_two_vibratos_glissando : A note with a glissando and a vibrato
                                       with two oscillatory patterns.
    note : A basic musical note without vibrato.
    note_with_vibrato : A musical note with an oscillation of pitch.
    tremolo : A tremolo, an oscillation of loudness.
    fade : Fade in and out.
    loud : A transition of loudness.

    Notes
    -----
    Each vibrato bends the note's frequency as :func:`note_with_vibrato`
    writes it (``eq:vbrF``), one on top of the other:

    .. math::

        f_i = f \, 2^{t'_i \nu_1 / 12} \, 2^{t''_i \nu_2 / 12},

    where :math:`t'_i` and :math:`t''_i` are the patterns the two read from
    their tables, and :math:`\nu_1` and :math:`\nu_2` are `max_pitch_dev`
    and `secondary_max_pitch_dev`. In semitones they add, so the pitch
    strays by up to the sum of the two depths. The note's table is read
    where those frequencies accumulate.

    Examples
    --------
    >>> write_wav_mono(note_with_two_vibratos())  # two simultaneous vibratos
    >>> s = horizontal_stack(
    ...     *[adsr(sonic_vector=note_with_two_vibratos(
    ...         vibrato_freq=i, secondary_vibrato_freq=j))
    ...       for i, j in zip([2, 6, 4], [8, 10, 15])])
    >>> write_wav_mono(s)  # writes a file with two vibratos

    """
    sample_rate = resolve_rate(sample_rate)
    given = renamed_arguments(
        'note_with_two_vibratos', renamed, nu1='max_pitch_dev',
        nu2='secondary_max_pitch_dev',
        sec_vibrato_waveform_table='secondary_vibrato_waveform_table')
    max_pitch_dev = given.get('max_pitch_dev', max_pitch_dev)
    secondary_max_pitch_dev = given.get('secondary_max_pitch_dev',
                                        secondary_max_pitch_dev)
    secondary_vibrato_waveform_table = given.get(
        'secondary_vibrato_waveform_table', secondary_vibrato_waveform_table)
    waveform_table = np.asarray(waveform_table, dtype=np.float64)
    vibrato_waveform_table = np.array(vibrato_waveform_table)
    secondary_vibrato_waveform_table = np.array(
        secondary_vibrato_waveform_table)
    lambda_vv = render_length(duration, sample_rate, number_of_samples)
    samples = np.arange(lambda_vv)

    lv1 = len(vibrato_waveform_table)
    # LUT indexes
    gammav1 = _entries(samples * vibrato_freq * lv1 / sample_rate)
    # values of the oscillatory pattern at each sample
    tv1 = vibrato_waveform_table[gammav1 % lv1]

    lv2 = len(secondary_vibrato_waveform_table)
    gammav2 = _entries(samples * secondary_vibrato_freq * lv2 /
                       sample_rate)  # LUT indexes
    # values of the oscillatory pattern at each sample. The same defect
    # the glissando form carried: this read `vibrato_waveform_table`, so
    # the secondary table was used only for its length.
    tv2 = secondary_vibrato_waveform_table[gammav2 % lv2]

    if alphav1 != 1 or alphav2 != 1:
        f = freq * 2. ** _signed_power(tv1 * max_pitch_dev / 12, alphav1,
                                       'alphav1') \
            * 2. ** _signed_power(tv2 * secondary_max_pitch_dev / 12,
                                  alphav2, 'alphav2')
    else:
        f = freq * 2. ** (tv1 * max_pitch_dev / 12) \
            * 2. ** (tv2 * secondary_max_pitch_dev / 12)
    length = len(waveform_table)
    gamma = _entries(_integrate_phase(f * length / sample_rate, length))
    s = waveform_table[gamma % length]
    return s


def trill(freqs=(440, 440 * 2 ** (2 / 12)), notes_per_second=17, duration=5,
          sample_rate=None, number_of_samples=None):
    r"""
    A trill: notes alternating fast, one after another.

    The notes cycle through `freqs`, `notes_per_second` of them a second,
    each a triangle wave under :func:`adsr`'s envelope with a 10 ms
    release, so that the joins do not click. It is a small example of a
    figure built from the routines here; one with other envelopes, a
    vibrato or a tremolo is written the same way.

    Parameters
    ----------
    freqs : iterable of scalars
        The frequencies to cycle through, in Hertz.
    notes_per_second : scalar
        The number of notes per second. It may be one or fewer, for notes
        of a second or longer.
    duration : scalar
        The maximum duration of the trill in seconds.
    sample_rate : integer or None
        The sample rate. Each note is shaped by :func:`adsr` with its
        default attack, decay and sustain and a 10 ms release, all timed
        at this rate.
        None, the default, is the rate :func:`music.get_sample_rate` returns.
    number_of_samples : integer or None
        The maximum number of samples, taken instead of `duration` when
        given.

    Returns
    -------
    s : ndarray
        The PCM samples of the resulting sound: as many whole notes as
        fit in `duration`, or in `number_of_samples`, so that none is
        cut short, and no samples where not even one fits.

    Raises
    ------
    ValueError
        If ``notes_per_second`` is not positive, or is above
        ``sample_rate``. Each note of the trill lasts
        ``sample_rate / notes_per_second`` samples, so a rate of zero
        divided, and one above the sample rate left notes shorter than a
        sample.

    See Also
    --------
    note_with_vibrato : A note with vibrato.
    note_with_vibratos_glissandos : a note with an arbitrary sequence of pitch
                                    transition and a meta-vibrato.
    tremolo : A tremolo envelope.

    Notes
    -----
    Note :math:`k` lasts from sample :math:`b_k` to the one before
    :math:`b_{k+1}`, and sounds the frequency at its turn among the
    :math:`K` in `freqs`, :math:`F_0` to :math:`F_{K-1}`:

    .. math::

        b_k = \left\lfloor \frac{k f_s}{r} \right\rfloor, \qquad
        t_i = a_{i - b_k} \, T_{i - b_k}\left(F_{k \bmod K}\right),
        \qquad b_k \le i < b_{k+1},

    with :math:`r` for `notes_per_second`, :math:`T_i(f)` for sample
    :math:`i` of :func:`note` at :math:`f` Hz and :math:`a` for
    :func:`adsr`'s envelope over the note.

    Cite the following article whenever you use this function.

    References
    ----------
    .. [1] Fabbri, Renato, et al. "Musical elements in the discrete-time
           representation of sound." arXiv preprint arXiv:abs/1412.6853 (2017)

    Examples
    --------
    >>> write_wav_mono(trill())

    """
    sample_rate = resolve_rate(sample_rate)
    # These were 44100 rather than sample_rate, which is declared,
    # documented, and passed to note() below: a trill asked for at 22050
    # rendered two seconds of audio for every one it was asked for, at
    # half the note rate. The same defect number_of_samples had until
    # 1.3.0 -- an argument honoured in one place and ignored in another.
    if notes_per_second <= 0:
        raise ValueError(
            "notes_per_second sets how long each note of the trill lasts "
            f"and must be positive; got {notes_per_second}")
    if notes_per_second > sample_rate:
        # A note shorter than a sample rounds to no samples, so there is
        # no trill to render. While `note` read zero samples as "not
        # given", a millisecond at 50,000 notes a second came back as
        # twelve seconds of two-second notes.
        raise ValueError(
            f"each note of the trill must span at least one sample; "
            f"{notes_per_second} notes a second at {sample_rate} Hz do not")
    limit = render_length(duration, sample_rate, number_of_samples)
    pointer = 0
    i = 0
    s = []
    # Each note ends where that many of them last, counted as every
    # duration here is. `<=`, not `<`: a trill of half a second at 8
    # notes a second is four notes, the last ending on the boundary, and
    # a strict comparison rendered three. And counted once from the
    # start, not by adding note lengths up: 19 notes a second for a
    # second at 8,000 Hz added up to 7,999.999999999999 samples, and
    # came out one short.
    while (end := sample_count((i + 1) / notes_per_second,
                               sample_rate)) <= limit:
        ns = end - pointer
        note_ = note(freqs[i % len(freqs)], number_of_samples=ns,
                     waveform_table=WAVEFORM_TRIANGULAR,
                     sample_rate=sample_rate)
        # The envelope's durations are milliseconds, so it needs the rate
        # too. It was the one call left at the 44,100 default: at 8,000 Hz
        # every attack, decay and release lasted 5.5 times as long.
        s.append(adsr(sonic_vector=note_, release_ms=10,
                      sample_rate=sample_rate))
        pointer = end
        i += 1
    if not s:
        # A duration too short to hold one note of the trill leaves
        # nothing to concatenate, and np.hstack of an empty list asks for
        # at least one array. Zero notes is an empty trill, the same
        # answer a zero duration gets everywhere else here.
        return np.array([])
    return np.hstack(s)
