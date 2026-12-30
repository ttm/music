"""Stereo localization filters and related helpers."""

import numpy as np
from numpy.typing import ArrayLike, NDArray
from music.core.synths.notes import note, note_with_phase
from music.utils import WAVEFORM_SINE, _require_ears
from ..._rate import resolve_rate, sample_numbers
from ..._warn import warn


def localize(sonic_vector: ArrayLike | None = None,
             theta: float | None = None, distance: float = 0,
             x: float = .1, y: float = .01, zeta: float = 0.215,
             air_temp: float = 20,
             sample_rate: int | None = None) -> NDArray[np.float64]:
    r"""
    Make a mono sound stereo and localize it by a very naive method.

    See below for implementation notes.

    Parameters
    ----------
    sonic_vector : array_like
        A one-dimensional array with the PCM samples of the sound.
    theta : scalar or None
        The azimuthal angle of the position in degrees, measured from the
        ear axis as in :func:`localize_linear`: 0 is the right ear's side,
        90 straight ahead and 180 the left. If it is given, x and y are
        ignored and ``distance`` must also be given for the localization to
        have effect. None, the default, places the source at x and y.
    distance : scalar
        The distance of the source from the listener in meters.
    x : scalar
        The lateral component of the position in meters.
    y : scalar
        The frontal component of the position in meters.
    zeta : scalar
        The distance between the ears in meters.
    air_temp : scalar
        The temperature in Celsius used for calculating the speed of sound.
    sample_rate : integer or None
        The sample rate.
        None, the default, is the rate :func:`music.get_sample_rate` returns.

    Returns
    -------
    s : ndarray
        A (2, nsamples) shaped array with the PCM samples of the stereo sound.

    Raises
    ------
    ValueError
        If `sonic_vector` is not one-dimensional. The routine places one
        source, so mix the channels of a stereo sound down first.

        If `zeta` is negative: it is the distance between the ears.

    See Also
    --------
    reverb : A reverberator.
    localize2 : a less naive implementation of localization by ITD and IID.

    Notes
    -----
    The ears are `zeta` meters apart on the x axis, either side of the
    origin, and the source is at :math:`(x, y)`, or `distance` meters
    towards `theta`, the arctangent of :math:`y` over :math:`x`
    (``eq:angulo``). Its distance from each ear is a straight line, the
    article's ``eq:distOuvidos`` [1], and the farther ear hears it later
    by the difference over the speed of sound (``eq:dti``) and quieter by
    the ratio (``eq:dii``):

    .. math::

        d_r = \sqrt{(x - \zeta/2)^2 + y^2}, \qquad
        d_l = \sqrt{(x + \zeta/2)^2 + y^2},

        \Lambda_{ITD} = \left\lfloor \frac{|d_l - d_r|}{c} f_s
        \right\rfloor, \qquad
        \frac{\min(d_l, d_r)}{\max(d_l, d_r)},

    the delay in whole samples and the gain on the farther ear, with
    :math:`c = 331.3 + 0.606\,T` m/s, the speed of sound at `air_temp`
    :math:`T` (``eq:locImpl``). :func:`localize_linear` delays by
    fractions of a sample.

    These are the most naive interaural cues [1]. Near the head -- a
    `distance` under about 0.3 m -- they place a source at `theta`
    convincingly, and they are fast, simple and true to how sound
    travels, though they know nothing of the body but where the ears are.
    :func:`localize2` is less naive, and a head-related transfer function
    more convincing than either: :func:`localize_hrtf` applies a measured
    one, which :func:`hrir` reads.

    Every direction on a cone around the ear axis -- the 'cone of
    confusion' -- gives the same delay and the same ratio, so these cues
    cannot tell front from back, nor say how high a source is; those come
    from the head and the outer ears, which an HRTF measures [1]. Nor is
    the diffraction modelled that brings a lateral source's low
    frequencies round the head to the far ear, about 0.7 ms later [1].

    The value of zeta is about 0.215 m for an adult [1].

    Cite the following article whenever you use this function.

    References
    ----------
    .. [1] Fabbri, Renato, et al. "Musical elements in the discrete-time
           representation of sound." arXiv preprint arXiv:abs/1412.6853 (2017)

    Examples
    --------
    >>> write_wav_stereo(localize())
    >>> # from the left to the right, 10 cm in front
    >>> write_wav_stereo(horizontal_stack(*[
    ...     localize(note_with_vibrato(duration=1), x=i, y=.1)
    ...     for i in (-.7, -.1, .1, .7)]))

    """
    _require_ears(zeta)
    sample_rate = resolve_rate(sample_rate)
    if sonic_vector is None:
        # At the rate being localized to, or the default note is the wrong
        # length and pitch there.
        sonic_vector = note(sample_rate=sample_rate)
    # A list could not be scaled by the intensity ratio below.
    sonic_vector = np.asarray(sonic_vector, dtype=np.float64)
    if sonic_vector.ndim != 1:
        raise ValueError(
            f"localize places a mono sound; got an array of shape "
            f"{sonic_vector.shape}. Mix the channels down first")
    # None, not zero, is what leaves the angle out: zero is the right
    # ear's side, and reading it as "not given" put the source at x and y.
    if theta is not None:
        theta = 2 * np.pi * theta / 360
        x = np.cos(theta) * distance
        y = np.sin(theta) * distance
    speed = 331.3 + .606 * air_temp

    dr = np.sqrt((x - zeta / 2) ** 2 + y ** 2)  # distance from right ear
    dl = np.sqrt((x + zeta / 2) ** 2 + y ** 2)  # distance from left ear

    itd = (dl - dr) / speed  # seconds
    lambda_itd = int(itd * sample_rate)

    # The far ear is scaled by the nearer distance over its own, each ratio
    # on its own side: computed once as dr / dl and inverted for the left,
    # it divided by zero for a source on the left ear.
    if x > 0:
        tl = np.hstack((np.zeros(lambda_itd), dr / dl * sonic_vector))
        tr = np.hstack((sonic_vector, np.zeros(lambda_itd)))
    else:
        tl = np.hstack((sonic_vector, np.zeros(-lambda_itd)))
        tr = np.hstack((np.zeros(-lambda_itd), sonic_vector * (dl / dr)))
    s = np.vstack((tl, tr))
    return s


def _delayed(signal: NDArray[np.float64], delay: NDArray[np.float64],
             start: int = 0, held: int = 0, count: int | None = None
             ) -> NDArray[np.float64]:
    """Read `signal` `delay` samples ago, for a delay that need not be whole.

    Cubic Hermite (Catmull-Rom) interpolation between the four samples
    around each read position. Linear interpolation would do, but it is a
    lowpass: at a half-sample delay it costs about 1.5 dB at 8 kHz, where
    this keeps all but 0.3 dB. Rounding to whole samples instead would
    quantize a smoothly moving source into audible steps.

    Parameters
    ----------
    signal : ndarray
        The samples to read from.
    delay : ndarray
        How far back to read at each output sample, in samples. Before
        its first sample and after its last the signal is silent.
    start : int
        Which output sample the first of `delay` is.
    held : int
        Which sample of the whole signal the first of `signal` is, when
        only what a run of the output reads is given.
    count : int or None
        How many samples the whole signal has: as many as `signal`, unless
        given.

    Returns
    -------
    ndarray
        The delayed signal, the same length as `delay`.
    """
    count = len(signal) if count is None else count
    position = sample_numbers(start + len(delay), start) - delay
    index = np.floor(position).astype(np.int64)
    fraction = position - index

    def tap(offset: int) -> NDArray[np.float64]:
        # Silence outside the signal: the far ear hears nothing until the
        # sound reaches it. Reading the nearest sample there held the
        # first one for the whole delay, so a click at the start reached
        # the far ear as a plateau some 27 samples long.
        at = index + offset
        inside = (at >= 0) & (at < count)
        return np.where(
            inside, signal[np.clip(at - held, 0, len(signal) - 1)], 0.)

    before, at, after, beyond = tap(-1), tap(0), tap(1), tap(2)
    return at + .5 * fraction * (
        after - before + fraction * (
            2 * before - 5 * at + 4 * after - beyond + fraction * (
                3 * (at - after) + beyond - before)))


def _heard(start: int, stop: int, count: int, zeta: float, air_temp: float,
           sample_rate: int) -> tuple[int, int]:
    """The samples of a sound that `start` to `stop` of it, placed, read.

    The far ear hears the sound late by the distance between the ears at
    most, and :func:`_delayed` reads a sample before that one and two
    after it; the rest of the margin is for rounding. An air temperature
    that gives no speed of sound gives no such bound, and then the whole
    sound is read: NaN is never the smaller nor the larger of two numbers
    to ``min`` and ``max``, which keep the one they had.
    """
    late = (np.float64(zeta) * sample_rate
            / abs(331.3 + .606 * air_temp))
    return (int(max(0, start - late - 4)), int(min(count, stop + late + 4)))


def _localize_positions(sonic_vector: NDArray[np.float64],
                        xpos: NDArray[np.float64],
                        ypos: NDArray[np.float64], zeta: float,
                        air_temp: float, sample_rate: int, start: int = 0,
                        held: int = 0, count: int | None = None
                        ) -> NDArray[np.float64]:
    """Apply the binaural cues of an arbitrary per-sample trajectory.

    :func:`localize_linear` walks a straight line and
    :func:`music.spatial_motion` walks a periodic one, but from the
    positions onwards the two do the same thing, so they do it here
    rather than each in its own copy.

    Parameters
    ----------
    sonic_vector : ndarray
        A one-dimensional array with the PCM samples of the sound.
    xpos, ypos : ndarray
        The source's coordinates at each sample, in meters, the same
        length as `sonic_vector`, or as the run of it to place.
    zeta : scalar
        The distance between the ears in meters.
    air_temp : scalar
        The temperature in Celsius used for calculating the speed of
        sound.
    sample_rate : integer
        The sample rate.
    start, held, count : int
        As :func:`_delayed` takes them, to place a run of the sound given
        the samples :func:`_heard` says that it reads.

    Returns
    -------
    ndarray
        A (2, nsamples) array with the PCM samples of the stereo sound.

    Notes
    -----
    Both cues are measured against the nearer ear at each sample, so the
    nearer ear is heard undelayed and unattenuated and only the
    *difference* between the ears is applied. The propagation delay
    common to both is not, so the result stays aligned with its input
    and keeps its length.
    """
    speed = 331.3 + .606 * air_temp

    # The distance from each ear at each sample.
    dist_l = np.sqrt((xpos + zeta / 2) ** 2 + ypos ** 2)
    dist_r = np.sqrt((xpos - zeta / 2) ** 2 + ypos ** 2)
    nearest = np.minimum(dist_l, dist_r)

    # IID: the nearer ear is heard in full, the farther one attenuated by
    # how much farther it is. A source on an ear is at distance zero from
    # it, where the ratio is 0 / 0 and came out NaN; its limit is one, the
    # nearer ear in full, and `localize` renders that position the same.
    iid_l = np.divide(nearest, dist_l, out=np.ones_like(dist_l),
                      where=dist_l > 0)
    iid_r = np.divide(nearest, dist_r, out=np.ones_like(dist_r),
                      where=dist_r > 0)

    # ITD: likewise, only the extra distance to the farther ear becomes a
    # delay, so the nearer ear is undelayed and the sound stays in step
    # with its input.
    delay_l = (dist_l - nearest) * sample_rate / speed
    delay_r = (dist_r - nearest) * sample_rate / speed

    return np.vstack(tuple(
        _delayed(sonic_vector, delay, start, held, count) * iid
        for delay, iid in ((delay_l, iid_l), (delay_r, iid_r))))


def localize_linear(sonic_vector: ArrayLike | None = None,
                    theta1: float = 90, theta2: float = 0, dist: float = .1,
                    zeta: float = 0.215, air_temp: float = 20,
                    sample_rate: int | None = None) -> NDArray[np.float64]:
    r"""
    Localize a sound along a straight path between two angles.

    The source moves at a constant rate from `theta1` to `theta2`, both at
    `dist` from the listener, over the duration of `sonic_vector`. Its
    position is computed for every sample, and from each position the
    interaural intensity and time differences for that sample.

    Parameters
    ----------
    sonic_vector : array_like
        A one-dimensional array with the PCM samples of the sound.
    theta1 : scalar
        The azimuthal angle of the starting position in degrees.
    theta2 : scalar
        The azimuthal angle of the ending position in degrees.
    dist : scalar
        The distance of the source from the listener in meters, held for
        both endpoints.
    zeta : scalar
        The distance between the ears in meters.
    air_temp : scalar
        The temperature in Celsius used for calculating the speed of sound.
    sample_rate : integer or None
        The sample rate.
        None, the default, is the rate :func:`music.get_sample_rate` returns.

    Returns
    -------
    s : ndarray
        A (2, nsamples) array with the PCM samples of the stereo sound, the
        same length as `sonic_vector`.

    Raises
    ------
    ValueError
        If `sonic_vector` is not one-dimensional. The routine moves one
        source, so mix the channels of a stereo sound down first.

        If `zeta` is negative: it is the distance between the ears.

    See Also
    --------
    localize : the same cues for a fixed position.
    music.note_with_doppler : a moving source, synthesized rather than
        filtered, so it also shifts pitch.

    Notes
    -----
    The path is a straight line between the two positions, not an arc, which
    is what makes it linear. At sample :math:`i` of :math:`\Lambda`, with
    :math:`D` for `dist`, the source is at

    .. math::

        x_i = D \left[\cos\theta_1 + (\cos\theta_2 - \cos\theta_1)
        \frac{i}{\Lambda - 1}\right], \qquad
        y_i = D \left[\sin\theta_1 + (\sin\theta_2 - \sin\theta_1)
        \frac{i}{\Lambda - 1}\right].

    **The angle is measured from the ear axis, not from straight ahead.**
    Zero degrees is the right ear's side, 180 the left, and 90 and -90 are
    both on the median plane -- ahead and behind. Two positions that differ
    only in whether they are in front or behind therefore render
    identically, because the cue that separates them is one an HRTF carries
    and this does not; see :func:`localize2` for the same gap stated there.
    A pass across the head is ``theta1=180, theta2=0``.

    Both cues are measured against the nearer ear at each sample, as
    :func:`localize` measures them against the nearer ear of its one fixed
    position (``eq:distOuvidos``). The nearer ear is therefore heard
    undelayed and unattenuated, and the farther ear is delayed by the extra
    distance the sound travels to reach it (``eq:dti``), and attenuated by
    the ratio of the two distances (``eq:dii``). Only the *difference*
    between the ears is applied: the propagation delay common to both is
    not, so the result stays aligned with its input and keeps its length.
    For each ear :math:`e`, with :math:`m_i` the smaller of the two
    distances and :math:`c = 331.3 + 0.606\,T` m/s the speed of sound at
    `air_temp` :math:`T`:

    .. math::

        d^{(e)}_i = \sqrt{(x_i \pm \zeta/2)^2 + y_i^2}, \qquad
        t^{(e)}_i = \frac{m_i}{d^{(e)}_i} \; t\left(i -
        \frac{d^{(e)}_i - m_i}{c} f_s\right),

    with the plus sign for the left ear and the minus for the right.

    The delay varies by a fraction of a sample from one sample to the next,
    so it is applied by reading the input at positions interpolated
    between its samples. Rounding to whole samples instead would quantize
    a smoothly moving source into audible steps.

    This filters an existing sound and so does not model the Doppler shift
    that a physically moving source would produce; use
    :func:`music.note_with_doppler` for that.

    Cite the following article whenever you use this function.

    References
    ----------
    .. [1] Fabbri, Renato, et al. "Musical elements in the discrete-time
           representation of sound." arXiv preprint arXiv:abs/1412.6853 (2017)

    Examples
    --------
    >>> write_wav_stereo(localize_linear(note(duration=3)))
    >>> # a pass from the left to the right and back
    >>> there_and_back = horizontal_stack(
    ...     localize_linear(note(), theta1=180, theta2=0),
    ...     localize_linear(note(), theta1=0, theta2=180))
    >>> there_and_back.shape[0]  # a stereo pair
    2

    """
    _require_ears(zeta)
    sample_rate = resolve_rate(sample_rate)
    if sonic_vector is None:
        sonic_vector = note(sample_rate=sample_rate)
    sonic_vector = np.asarray(sonic_vector, dtype=np.float64)
    if sonic_vector.ndim != 1:
        raise ValueError(
            f"localize_linear moves a mono sound; got an array of shape "
            f"{sonic_vector.shape}. Mix the channels down first")
    lambda_l = len(sonic_vector)
    if lambda_l == 0:
        return np.zeros((2, 0))

    theta1 = 2 * np.pi * theta1 / 360
    theta2 = 2 * np.pi * theta2 / 360
    x1, y1 = np.cos(theta1) * dist, np.sin(theta1) * dist
    x2, y2 = np.cos(theta2) * dist, np.sin(theta2) * dist

    # The position at each sample, moving in a straight line. The divisor
    # is guarded so a single-sample input stays at its starting point.
    span = max(lambda_l - 1, 1)
    progress = sample_numbers(lambda_l) / span
    xpos = x1 + (x2 - x1) * progress
    ypos = y1 + (y2 - y1) * progress

    return _localize_positions(sonic_vector, xpos, ypos, zeta, air_temp,
                               sample_rate)


def localize2(sonic_vector: ArrayLike | None = None,
              theta: float | None = -70, x: float = .1, y: float = .01,
              zeta: float = 0.215, air_temp: float = 20,
              method: str = "ifft",
              sample_rate: int | None = None) -> NDArray[np.float64]:
    r"""
    Make a mono sound stereo and localize it by experimental methods.

    See below for implementation notes. These implementations are not
    standard and are only to illustrate the method of using ITD and IID that
    are frequency dependent.

    Parameters
    ----------
    sonic_vector : array_like
        A one-dimensional array with the PCM samples of the sound.
    theta : scalar or None
        The azimuthal angle of the position in degrees, measured from
        straight ahead and positive to the left -- not from the ear axis,
        as :func:`localize` and :func:`localize_linear` measure it. Only
        the side and how far round matter: the model has no distance, and
        cannot tell ahead from behind. If it is given, x and y are ignored.
        None places the source at x and y instead.
    x : scalar
        The lateral component of the position in meters.
    y : scalar
        The frontal component of the position in meters.
    zeta : scalar
        The distance between the ears in meters.
    air_temp : scalar
        The temperature in Celsius used for calculating
        the speed of sound.
    method : string
        Set to "ifft" for a working method that changes the fourier spectral
        coefficients. Set to "brute" for using an implementation that
        synthesizes each sinusoid in the fourier spectrum separately, from
        the bins holding all but the last 1% of the energy, counted from
        the lowest frequency up. A constant offset is no sinusoid, and is
        left out. It is slow, and its output is longer than the input by
        the largest interaural delay.
    sample_rate : integer or None
        The sample rate.
        None, the default, is the rate :func:`music.get_sample_rate` returns.

    Returns
    -------
    s : ndarray
        A (2, nsamples) shaped array with the PCM samples of the stereo sound.

    Raises
    ------
    ValueError
        If ``method`` is neither "ifft" nor "brute". Those are the only
        two implemented, and a misspelling would otherwise fall through
        to whichever branch happened to be last.

        If `sonic_vector` is not one-dimensional. The routine places one
        source, so mix the channels of a stereo sound down first.

        If `zeta` is negative: it is the distance between the ears.

    See Also
    --------
    reverb : A reverberator.
    localize : a more naive and fast implementation of localization by ITD and
               IID.

    Notes
    -----
    Works per frequency rather than on the sound as a whole: the delay
    between the ears is longer below 4 kHz than above it, and the shadow
    the head casts grows with frequency. Of a source at :math:`\theta`
    from straight ahead, the component of the sound at :math:`f` Hz
    reaches the far ear :math:`\tau(f)` seconds later than the near one,
    where it is :math:`g(f)` times stronger:

    .. math::

        \tau(f) = k(f) \, \frac{\zeta \, |\sin\theta|}{c}, \qquad
        k(f) = \begin{cases}
            0.3, & f \le 4000, \\
            0.2, & f > 4000,
        \end{cases} \qquad
        g(f) = 1 + \left(\frac{f}{1000}\right)^{0.8} |\sin\theta|,

    with :math:`c = 331.3 + 0.606\,T` m/s the speed of sound at `air_temp`
    :math:`T`. The far ear hears the sound's own level, and the near one
    is raised. ``"brute"`` delays by whole samples, and ``"ifft"`` by a
    phase of :math:`-2 \pi f \tau(f)`, which wraps the end of the sound
    round to its start.

    **The article does not specify this model.** It gives the geometric ITD
    and IID that :func:`localize` implements (its ``eq:dti`` and
    ``eq:dii``), and then says in one sentence that low frequencies
    diffract and reach the far ear with a greater ITD; the crossover
    frequency, the two delay coefficients and the shadow exponent appear in
    none of its sources. What [1] does fix is the frequency a coefficient
    stands for, ``f_i = i * f_s / Lambda`` in ``eq:branco``.

    Treat the refinement as a rule of thumb, not as a result the article
    supports. A full treatment needs an HRTF: :func:`localize_hrtf`
    applies a measured one, which :func:`hrir` reads.

    See localize() for further notes.

    Cite the following article whenever you use this function.

    References
    ----------
    .. [1] Fabbri, Renato, et al. "Musical elements in the discrete-time
           representation of sound." arXiv preprint arXiv:abs/1412.6853 (2017)

    Examples
    --------
    >>> write_wav_stereo(localize2())
    >>> # theta=None, or the default angle overrides every position
    >>> write_wav_stereo(horizontal_stack(*[
    ...     localize2(note_with_vibrato(duration=1), theta=None, x=i, y=.1)
    ...     for i in (-.7, -.1, .1, .7)]))

    """
    _require_ears(zeta)
    sample_rate = resolve_rate(sample_rate)
    if method not in ("ifft", "brute"):
        raise ValueError("The only methods implemented are ifft and brute")
    if sonic_vector is None:
        sonic_vector = note(sample_rate=sample_rate)
    sonic_vector = np.asarray(sonic_vector, dtype=np.float64)
    if sonic_vector.ndim != 1:
        raise ValueError(
            f"localize2 places a mono sound; got an array of shape "
            f"{sonic_vector.shape}. Mix the channels down first")
    if len(sonic_vector) == 0:
        # Nothing to place, as the other localizers answer it; the FFT
        # below refused zero points.
        return np.zeros((2, 0))
    # None, not zero, selects the position: zero is straight ahead, and
    # reading it as "not given" put the source at x and y.
    theta_: float
    if theta is None:
        theta_ = np.arctan2(-x, y)
    else:
        theta_ = 2 * np.pi * theta / 360
        theta_ = np.arcsin(np.sin(theta_))  # sign of theta is used
    speed = 331.3 + .606 * air_temp

    c = np.fft.fft(sonic_vector)
    norms = np.abs(c)
    angles = np.angle(c)

    lambda_l = len(sonic_vector)
    # The constant and every component with a conjugate partner, which is
    # all of them below the Nyquist frequency: (N - 1) // 2 pairs, whatever
    # the parity. Half the length, which this was, is one short for an odd
    # one, and its highest component was left where it was.
    paired = (lambda_l - 1) // 2
    max_coef = paired + 1
    # The spacing between FFT bins is sample_rate / lambda_l. This read
    # 2 * sample_rate / lambda_l, so every frequency the routine worked
    # with was twice the true frequency of its bin: the interaural delay
    # came out at exactly twice the ITD computed just below it, the IID
    # was the shadow of a tone an octave up, and the 4000 Hz crossover
    # between the two delay coefficients fired at a true 2000 Hz.
    df = sample_rate / lambda_l
    freqs = sample_numbers(max_coef) * df
    if method == "ifft":
        normsl = np.copy(norms)
        anglesl = np.copy(angles)
        normsr = np.copy(norms)
        anglesr = np.copy(angles)
    else:
        # Limit the number of coefficients considered to those holding
        # all but the last p of the energy.
        #
        # The + 1 is the bin that carries the energy over the cutoff,
        # and it is the loudest one. Without it `ncoeffs` counted the
        # bins strictly below the threshold and the loop below, running
        # to ncoeffs - 1, stopped just short of the dominant partial: a
        # 400 Hz tone was resynthesized from everything under 400 Hz and
        # came back peaking at 298 Hz. Clamped to max_coef so that a
        # signal whose energy is all in the last bin cannot index past
        # the half-spectrum.
        energy = np.cumsum(norms[:max_coef] ** 2)
        p = 0.01
        cutoff = energy.max() * (1 - p)
        ncoeffs = min(int((energy < cutoff).sum()) + 1, max_coef)
        # The input and the longest delay any bin receives, which is the
        # 0.3 coefficient every bin up to 4 kHz takes. This chose 0.3 or
        # 0.2 by the highest bin kept, and left out `zeta`: the buffer ran
        # some thirty samples past any delay, and only the missing factor
        # kept the 0.2 case from being shorter than the delays it held.
        maxsize = len(sonic_vector) + abs(int(
            sample_rate * .3 * zeta * np.sin(abs(theta_)) / speed))
        # Annotated without a shape: it is rebuilt by np.vstack further
        # down, and numpy's stubs narrow np.zeros((2, n)) to a 2-tuple shape
        # that the vstack result does not match.
        s: np.ndarray = np.zeros((2, maxsize))

    if method == "ifft":
        # ITD implies a phase change
        # IID implies a change in the norm
        for i in range(max_coef):
            if i == 0:
                continue
            f = freqs[i]
            if f <= 4000:
                itd = .3 * zeta * np.sin(abs(theta_)) / speed
            else:
                itd = .2 * zeta * np.sin(abs(theta_)) / speed
            iid = 1 + ((f / 1000) ** .8) * np.sin(abs(theta_))
            # One bin of each conjugate pair is changed here, and the
            # mirror below copies it into the other half of the spectrum,
            # so nothing is doubled as the brute method doubles.
            #
            # A delay of tau is a phase change of -2*pi*f*tau, and it is
            # the *far* ear that is delayed and attenuated relative to
            # the near one. Both branches used to add +2*pi*f*itd, which
            # advances the far ear instead: the louder ear arrived after
            # the quieter one, in both of them.
            #
            # theta_ > 0 is the left side -- that is what the x/y
            # fallback above computes with arctan2(-x, y), and the IID
            # below agrees, amplifying the left ear there. Only the
            # difference between the ears is applied, so the near ear
            # stays in step with the input, as in localize().
            #
            # The delay used to be wrapped into one period of f before
            # being turned into a phase. A phase is periodic in 2*pi
            # already, so the wrap changed nothing and the two branches
            # wrapped a positive and a negative value differently, which
            # is how they ended up inconsistent with each other.
            delay = -2 * np.pi * f * itd
            if theta_ > 0:
                anglesr[i] += delay
                normsl[i] *= iid
            else:
                anglesl[i] += delay
                normsr[i] *= iid

    # No false exit: the method is validated on the way in, so by here it
    # is "ifft" or "brute", and "ifft" was taken by the branch above.
    elif method == "brute":  # pragma: no branch
        warn("This can take a long time...")
        for i in range(ncoeffs):
            if i == 0:
                continue
            f = freqs[i]
            if f <= 4000:
                itd = .3 * zeta * np.sin(abs(theta_)) / speed
            else:
                itd = .2 * zeta * np.sin(abs(theta_)) / speed
            iid = 1 + ((f / 1000) ** .8) * np.sin(abs(theta_))
            # The far ear is the delayed and attenuated one, and which
            # ear that is comes from theta_ -- the same variable the
            # amplification below uses.
            itd_l = abs(int(sample_rate * itd))
            # Doubled for the conjugate partner, which every component
            # below the Nyquist frequency has; the one on it is not here.
            amplitude = 2 * norms[i] / lambda_l
            # The FFT's angles are a cosine's, and this reads a sine
            # table, so a quarter cycle turns one into the other. Without
            # it every partial came back a quarter cycle early: a sine
            # resynthesized as minus a cosine, and a sound of several
            # partials as a different waveform.
            sine = note_with_phase(freq=f, number_of_samples=lambda_l,
                                   waveform_table=WAVEFORM_SINE,
                                   sample_rate=sample_rate,
                                   phase=angles[i] + np.pi / 2) * amplitude

            # Account for phase and energy
            if theta_ > 0:
                tl = sine * iid
                tr = np.copy(sine)
            else:
                tl = np.copy(sine)
                tr = sine * iid

            # This branched on `theta` where the amplification above
            # branches on `theta_`. They disagree whenever a caller
            # gives a position instead of an angle: `theta` is then 0,
            # so the delay always took this second branch while the
            # amplification followed the position, and a source on the
            # left was rendered louder in the left ear and earlier in
            # the right one.
            if theta_ > 0:
                tl = np.hstack((tl, np.zeros(itd_l)))
                tr = np.hstack((np.zeros(itd_l), tr))
            else:
                tl = np.hstack((np.zeros(itd_l), tl))
                tr = np.hstack((tr, np.zeros(itd_l)))

            tl = np.hstack((tl, np.zeros(maxsize - len(tl))))
            tr = np.hstack((tr, np.zeros(maxsize - len(tr))))
            s_ = np.vstack((tl, tr))
            s += s_
    if method == "ifft":
        coefsl = normsl * np.e ** (anglesl * 1j)
        coefsl[lambda_l - paired:] = np.conj(coefsl[1:paired + 1][::-1])
        sl = np.fft.ifft(coefsl).real

        coefsr = normsr * np.e ** (anglesr * 1j)
        coefsr[lambda_l - paired:] = np.conj(coefsr[1:paired + 1][::-1])
        sr = np.fft.ifft(coefsr).real
        s = np.vstack((sl, sr))
    return s


def localize_hrtf(sonic_vector: ArrayLike,
                  left_hrir: ArrayLike,
                  right_hrir: ArrayLike,
                  sample_rate: int | None = None) -> NDArray[np.float64]:
    """Place a mono sound with a measured pair of impulse responses.

    A head-related transfer function is the filtering a particular head,
    pinnae and torso apply to a sound arriving from a particular direction,
    and it is the thing that carries the cues :func:`localize` and
    :func:`localize2` do not: the height of a source, and whether it is in
    front of the listener or behind. Applying one is a convolution
    (``eq:conv``), which is what the article says of it and what this does
    -- once per ear, with the impulse response measured for that ear from
    that direction.

    **This routine is not an HRTF; it is the step that applies one.** The
    pair can be Gardner and Martin's KEMAR measurements, which
    :func:`~music.setup_hrtf` fetches once and :func:`~music.hrir` reads,
    at the rate in use, for the measured direction nearest the one asked
    for. Or it can come from anywhere else: a database such as CIPIC, a set
    interpolated for a direction between measured ones, or one synthesised
    for a generic head. Choosing or making a response is research rather
    than signal processing, and none of it happens here.

    Parameters
    ----------
    sonic_vector : array_like
        The mono sound to place.
    left_hrir, right_hrir : array_like
        The head-related impulse responses for the two ears, from the
        direction the source is to come from. They need not be the same
        length as each other; the difference between them across the two
        ears is what carries the direction.
    sample_rate : integer or None
        The sample rate, which the sound and both responses have to share.
        :func:`~music.hrir` gives its responses at the rate in use; one
        from elsewhere has to be brought to the sound's, as the notes say.
        Nothing here can tell what rate a response is at, so it is taken on
        trust, and accepted for symmetry with the other routines: a
        convolution needs no rate.
        None, the default, is the rate :func:`music.get_sample_rate` returns.

    Returns
    -------
    ndarray
        A stereo array of shape ``(2, len(sonic_vector) + len(hrir) - 1)``,
        longer than the input by the tail of the response, as a
        convolution is. Trim it if a fixed length matters.

    Raises
    ------
    ValueError
        If the sound is not one-dimensional, or either response is empty.

    See Also
    --------
    hrir : the KEMAR responses measured nearest to a direction.
    setup_hrtf : fetches the KEMAR measurements, once.
    localize : the geometric model, from interaural time and intensity
               difference alone.
    localize2 : the same cues per frequency band.
    fir : convolution with an impulse response, for one channel.

    Notes
    -----
    An HRTF is measured per listener, and one measured on another head is
    an approximation whose error is itself a research subject.

    A response measured at one sample rate and applied at another places
    the source somewhere else, because the interaural delay it encodes is a
    number of samples. To bring a response from ``old`` to ``new`` samples a
    second, resample both ears' alike and multiply them by ``old / new``,
    which keeps their gain: ``scipy.signal.resample_poly(left, new, old) *
    old / new``.

    Cite the following article whenever you use this function.

    References
    ----------
    .. [1] Fabbri, Renato, et al. "Musical elements in the discrete-time
           representation of sound." arXiv preprint arXiv:abs/1412.6853 (2017)

    Examples
    --------
    >>> import numpy as np
    >>> left, right = np.array([1.0, 0.3]), np.array([0.0, 0.6, 0.2])
    >>> placed = localize_hrtf(note(duration=0.1), left, right)
    >>> placed.shape[0]
    2

    With measured ears, from above and behind:

    >>> setup_hrtf()  # doctest: +SKIP
    >>> _, _, left, right = hrir(elevation=30, azimuth=270)  # doctest: +SKIP
    >>> placed = localize_hrtf(note(duration=2), left, right)  # doctest: +SKIP
    """
    samples = np.asarray(sonic_vector, dtype=np.float64)
    if samples.ndim != 1:
        raise ValueError(
            f'localize_hrtf places a mono sound; got an array of shape '
            f'{samples.shape}. Convolve each channel separately, or mix '
            f'them down first')

    responses = []
    for ear, response in (('left', left_hrir), ('right', right_hrir)):
        impulse = np.asarray(response, dtype=np.float64)
        if impulse.ndim != 1 or impulse.size == 0:
            raise ValueError(
                f'the {ear} impulse response must be a non-empty '
                f'one-dimensional array; got shape {impulse.shape}')
        responses.append(impulse)

    left, right = responses
    length = samples.size + max(left.size, right.size) - 1
    placed = np.zeros((2, length), dtype=np.float64)
    for channel, impulse in enumerate(responses):
        convolved = np.convolve(samples, impulse)
        placed[channel, :convolved.size] = convolved
    return placed
