"""The stimulus generators of :mod:`music.stimulation`.

Each is written once, as a function of the index of a sample: a private
routine named after it checks what it was given and returns a `Run`, which
renders any run of its samples, and the public one renders them all. A
session renders long phases a part at a time from the same `Run`, so a
stimulus in parts is the stimulus whole, sample for sample, wherever the
parts are cut.
"""

import inspect
from typing import Any, Callable, NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..core.filters.localization import _heard, _localize_positions
from ..core.synths.noises import noise
from ..utils import WAVEFORM_SINE, _phase_of, _read, _require_ears
from .._rate import render_length, resolve_rate, sample_count, sample_numbers

__all__ = [
    'amplitude_modulation',
    'binaural_beats',
    'frequency_modulation',
    'isochronic_tones',
    'modulated_noise',
    'monaural_beats',
    'spatial_motion',
]


def _sample_count(duration: float, number_of_samples: int | None,
                  sample_rate: int) -> int:
    """The length to render, in samples.

    ``number_of_samples`` wins over ``duration`` when given, which is the
    convention every synthesis routine in this package follows. Given is
    anything but None: zero is a count of zero. A count is a whole
    number, as :func:`music._rate.whole_count` reads one: a fraction was
    cut down to the whole below it here, where `note` rounded it up.
    """
    return render_length(duration, sample_rate, number_of_samples)


def _below_nyquist(sample_rate: int, **tones: float) -> None:
    """Refuse a tone the rate cannot hold, by the name that set it.

    A table is read at a tone's frequency however high it is, and a tone
    at or above the Nyquist frequency folds back below it: a carrier of
    5,000 Hz at 8,000 Hz sounded at 3,000, and nothing said so. SSTIM's
    descriptions were held to this already, and the routines that render
    them were not. NaN is left to the refusal that names it.
    """
    nyquist = sample_rate / 2
    for name, freq in tones.items():
        if freq >= nyquist:
            raise ValueError(
                f"{name} is {freq:g} Hz, at or above the Nyquist frequency, "
                f"{nyquist:g} Hz at {sample_rate} Hz: no tone is held there, "
                f"and it would sound folded back, at another frequency")


def _beat_tones(carrier_freq: float, beat_freq: float, sample_rate: int
                ) -> tuple[float, float]:
    """The two tones of a beat, refused unless both lie in the band.

    One above the Nyquist frequency folds back, as any tone does, and
    one below zero folds to its positive twin, so the two beat at
    another rate: a carrier of 3 Hz and a beat of 10 gave tones of -2
    and 8 Hz, which beat at 6.
    """
    lower = carrier_freq - beat_freq / 2
    upper = carrier_freq + beat_freq / 2
    if min(lower, upper) <= 0 or max(lower, upper) >= sample_rate / 2:
        raise ValueError(
            f"the beat's tones, carrier_freq - beat_freq / 2 and "
            f"carrier_freq + beat_freq / 2, are {lower:g} and {upper:g} "
            f"Hz; both must lie between 0 and the Nyquist frequency, "
            f"{sample_rate / 2:g} Hz at {sample_rate} Hz, or one folds back "
            f"and the two beat at another rate")
    return lower, upper


class Run(NamedTuple):
    """A sound of `length` samples, rendered a run of them at a time.

    ``between(start, stop)`` returns the samples from `start` up to `stop`,
    the same ones wherever the sound is cut.
    """

    length: int
    channels: int
    between: Callable[[int, int], NDArray[np.float64]]


def _whole(run: Run) -> NDArray[np.float64]:
    """Every sample of `run`."""
    if run.length < 1:
        return _nothing(run.channels)
    return run.between(0, run.length)


def _nothing(channels: int) -> NDArray[np.float64]:
    """Zero samples, in the shape the routine would otherwise return.

    A zero or negative count answers with nothing, which is what every
    synthesis routine here does with a zero duration and what the
    sequence operations treat as the identity it is.

    It was first needed for a worse reason. Every routine here sizes
    itself with :func:`_sample_count` and then renders with
    ``note(number_of_samples=count)``, where a count of zero meant "not
    supplied" and gave back the two-second default. So a zero-length
    request came out of ``binaural_beats`` and ``monaural_beats`` as two
    seconds of audio, and out of the three that multiply a rendered sound
    -- a tone, or a bed of noise -- by an envelope built from the same
    count, as a numpy message about broadcasting. The count was honest;
    passing it on is what laundered it. Zero means zero everywhere now.
    """
    return np.zeros((channels, 0)) if channels > 1 else np.array([])


def _oscillator(waveform_table: ArrayLike, freq: float, stop: int,
                sample_rate: int, start: int = 0) -> NDArray[np.float64]:
    """One period-indexed lookup of ``waveform_table`` at ``freq``.

    The modulators below are read from a table rather than from
    ``np.sin`` so that a caller can drive a modulation with any waveform
    the package can build, as :func:`music.note_with_fm` already allows
    for its own modulator. The carriers are read the same way, which is
    :func:`music.note`'s: the entry at each sample is computed from the
    sample's own index, so the samples from `start` up to `stop` are those
    of the whole tone.
    """
    table = np.asarray(waveform_table, dtype=np.float64)
    samples = sample_numbers(stop, start)
    return _read(table, samples * freq * len(table) / sample_rate)


def binaural_beats(carrier_freq: float = 200.0, beat_freq: float = 10.0,
                   duration: float = 2.0,
                   waveform_table: ArrayLike = WAVEFORM_SINE,
                   number_of_samples: int | None = None,
                   sample_rate: int | None = None) -> NDArray[np.float64]:
    r"""Synthesize a binaural beat: ``sstim-v:techBinauralBeats``.

    Two sine tones at slightly different frequencies presented
    dichotically, one per ear, producing a perceived beat at their
    difference frequency that arises centrally rather than in the air
    [2]_. The two carriers are placed symmetrically about
    ``carrier_freq``, at ``carrier_freq -/+ beat_freq / 2``, so the
    perceived pitch stays where the caller put it.

    Parameters
    ----------
    carrier_freq : scalar
        The centre frequency of the two carriers, in Hertz.
    beat_freq : scalar
        The difference between the two carriers, in Hertz, which is the
        rate of the perceived beat.
    duration : scalar
        The duration in seconds.
    waveform_table : array_like
        The table the carriers are looked up in.
    number_of_samples : integer or None
        The number of samples of the sound, taken instead of
        ``duration`` when it is given; zero is no samples.
    sample_rate : integer or None
        The sampling frequency in Hertz.
        None, the default, is the rate :func:`music.get_sample_rate` returns.

    Returns
    -------
    ndarray
        A ``(2, n)`` stereo array: the lower carrier in the left
        channel, the higher in the right.

    Raises
    ------
    ValueError
        If either tone, ``carrier_freq - beat_freq / 2`` or
        ``carrier_freq + beat_freq / 2``, is not between 0 and the
        Nyquist frequency. One above it folds back below, and one below
        zero folds to its positive twin, and the two beat at another
        rate.

    See Also
    --------
    monaural_beats : the same two tones in one channel, where the beat
                     is physically present.

    Notes
    -----
    Each ear hears the tone :func:`music.note` reads from
    `waveform_table`: half the beat below the carrier in the left, half
    above it in the right. With :math:`T_i(f)` for sample :math:`i` of
    that tone at :math:`f` Hz, :math:`f_c` for `carrier_freq` and
    :math:`f_b` for `beat_freq`:

    .. math::

        t^{(L)}_i = T_i\left(f_c - \frac{f_b}{2}\right), \qquad
        t^{(R)}_i = T_i\left(f_c + \frac{f_b}{2}\right).

    **The beat is not in the signal.** SSTIM records this technique as
    producing a perceptually constructed rather than a physically
    present modulation. Each channel here is a steady tone, and a
    spectrum of either one alone does not contain the beat: it is a
    neural construct from dichotic presentation.

    Channel separation is therefore the mechanism, not a packaging
    detail, and the stimulus only works over headphones. Mixing the two
    channels does not preserve it: their mean has a real envelope at the
    difference frequency, and is sample for sample
    :func:`monaural_beats`, which is a different technique with a
    different mechanism and a different evidence base. Anything that
    downmixes this output has silently substituted one for the other.

    References
    ----------
    .. [1] Fabbri, Renato, et al. "Musical elements in the discrete-time
           representation of sound." arXiv preprint arXiv:abs/1412.6853
           (2017)
    .. [2] SSTIM, ``techBinauralBeats``.
           https://w3id.org/sstim/vocab#techBinauralBeats

    Examples
    --------
    >>> stimulus = binaural_beats(carrier_freq=200, beat_freq=10)
    >>> stimulus.shape[0]
    2

    """
    return _whole(_binaural_beats(
        carrier_freq, beat_freq, duration, waveform_table,
        number_of_samples, sample_rate))


def _binaural_beats(carrier_freq: float, beat_freq: float, duration: float,
                    waveform_table: ArrayLike,
                    number_of_samples: int | None,
                    sample_rate: int | None) -> Run:
    """:func:`binaural_beats`, as a `Run`."""
    sample_rate = resolve_rate(sample_rate)
    lower, upper = _beat_tones(carrier_freq, beat_freq, sample_rate)
    count = _sample_count(duration, number_of_samples, sample_rate)

    def between(start: int, stop: int) -> NDArray[np.float64]:
        return np.vstack([
            _oscillator(waveform_table, freq, stop, sample_rate, start)
            for freq in (lower, upper)])
    return Run(count, 2, between)


def monaural_beats(carrier_freq: float = 200.0, beat_freq: float = 10.0,
                   duration: float = 2.0,
                   waveform_table: ArrayLike = WAVEFORM_SINE,
                   number_of_samples: int | None = None,
                   sample_rate: int | None = None) -> NDArray[np.float64]:
    r"""Synthesize a monaural beat: ``sstim-v:techMonauralBeats``.

    Two close-frequency tones summed in a single channel, producing a
    physically present amplitude beat at their difference frequency
    [2]_. Distinct from a binaural beat, where the beat is a neural
    construct from dichotic presentation.

    Parameters
    ----------
    carrier_freq : scalar
        The centre frequency of the two tones, in Hertz.
    beat_freq : scalar
        The difference between them, in Hertz, which is the rate of the
        resulting amplitude beat.
    duration : scalar
        The duration in seconds.
    waveform_table : array_like
        The table the two tones are looked up in.
    number_of_samples : integer or None
        The number of samples of the sound, taken instead of
        ``duration`` when it is given; zero is no samples.
    sample_rate : integer or None
        The sampling frequency in Hertz.
        None, the default, is the rate :func:`music.get_sample_rate` returns.

    Returns
    -------
    ndarray
        A mono sequence of PCM samples, the mean of the two tones.

    Raises
    ------
    ValueError
        If either tone, ``carrier_freq - beat_freq / 2`` or
        ``carrier_freq + beat_freq / 2``, is not between 0 and the
        Nyquist frequency. One above it folds back below, and one below
        zero folds to its positive twin, and the two beat at another
        rate.

    See Also
    --------
    binaural_beats : the same two tones one per ear, where the beat is
                     perceptual only.
    amplitude_modulation : an envelope imposed on one carrier rather
                           than arising from two.

    Notes
    -----
    The sound is the mean of the two tones :func:`binaural_beats` gives
    one to each ear. With :math:`T_i(f)` for sample :math:`i` of
    :func:`music.note` at :math:`f` Hz, :math:`f_c` for `carrier_freq`
    and :math:`f_b` for `beat_freq`:

    .. math::

        t_i = \frac{1}{2} \left[ T_i\left(f_c - \frac{f_b}{2}\right)
        + T_i\left(f_c + \frac{f_b}{2}\right) \right].

    For two sines that is the carrier under the envelope of the beat,
    which falls to zero `beat_freq` times a second:

    .. math::

        t_i = \cos\left(\pi f_b \frac{i}{f_s}\right)
        \sin\left(2 \pi f_c \frac{i}{f_s}\right).

    **The beat is in the signal.** Unlike :func:`binaural_beats`, the
    modulation is physically present: the sum of two tones a few Hertz
    apart rises and falls at their difference frequency, which a
    recording of the output carries and which survives being played
    through one loudspeaker. The spectrum of the sound itself shows the
    two tones and nothing at that frequency; the spectrum of its
    loudness shows the beat.

    References
    ----------
    .. [1] Fabbri, Renato, et al. "Musical elements in the discrete-time
           representation of sound." arXiv preprint arXiv:abs/1412.6853
           (2017)
    .. [2] SSTIM, ``techMonauralBeats``.
           https://w3id.org/sstim/vocab#techMonauralBeats

    Examples
    --------
    >>> stimulus = monaural_beats(carrier_freq=200, beat_freq=10)
    >>> stimulus.ndim
    1

    """
    return _whole(_monaural_beats(
        carrier_freq, beat_freq, duration, waveform_table,
        number_of_samples, sample_rate))


def _monaural_beats(carrier_freq: float, beat_freq: float, duration: float,
                    waveform_table: ArrayLike,
                    number_of_samples: int | None,
                    sample_rate: int | None) -> Run:
    """:func:`monaural_beats`, as a `Run`."""
    sample_rate = resolve_rate(sample_rate)
    low, high = _beat_tones(carrier_freq, beat_freq, sample_rate)
    count = _sample_count(duration, number_of_samples, sample_rate)

    def between(start: int, stop: int) -> NDArray[np.float64]:
        lower = _oscillator(waveform_table, low, stop, sample_rate, start)
        upper = _oscillator(waveform_table, high, stop, sample_rate, start)
        return (lower + upper) / 2
    return Run(count, 1, between)


def isochronic_tones(carrier_freq: float = 200.0, pulse_rate: float = 10.0,
                     duty_cycle: float = 0.5, duration: float = 2.0,
                     ramp_duration: float = 0.0,
                     waveform_table: ArrayLike = WAVEFORM_SINE,
                     number_of_samples: int | None = None,
                     sample_rate: int | None = None) -> NDArray[np.float64]:
    r"""Synthesize an isochronic tone train: ``sstim-v:techIsochronicTones``.

    A single tone switched on and off at evenly spaced intervals -- a
    gated pulse train -- at a target rate, in one channel [2]_.

    Parameters
    ----------
    carrier_freq : scalar
        The frequency of the gated tone, in Hertz.
    pulse_rate : scalar
        How many times per second the tone is switched on, in Hertz.
        Must be positive.
    duty_cycle : scalar
        The fraction of each pulse period the tone is on, in ``(0, 1]``.
    duration : scalar
        The duration in seconds.
    ramp_duration : scalar
        A linear fade in and out applied at each pulse edge, in seconds,
        of as many whole samples as fit in it.
        Zero, the default, gates abruptly, which is the literal
        technique; see the note below on what that costs. A ramp longer
        than half the sounding part of a pulse leaves the two ramps
        overlapping, and the pulse becomes a triangle that never reaches
        full amplitude rather than an error. At a duty cycle of one the
        pulses touch, and the ramps still meet at each boundary.
    waveform_table : array_like
        The table the tone is looked up in.
    number_of_samples : integer or None
        The number of samples of the sound, taken instead of
        ``duration`` when it is given; zero is no samples.
    sample_rate : integer or None
        The sampling frequency in Hertz.
        None, the default, is the rate :func:`music.get_sample_rate` returns.

    Returns
    -------
    ndarray
        A mono sequence of PCM samples.

    Raises
    ------
    ValueError
        If ``pulse_rate`` is not positive. At zero there is no pulse to
        gate, and a negative rate would run the gate backwards, starting
        each period silent.
    ValueError
        If ``duty_cycle`` is outside ``(0, 1]``. A duty cycle of zero is
        silence and one above one is not a gate, and both are more
        likely to be a mistake than an intention.
    ValueError
        If ``ramp_duration`` is negative, which would otherwise scale
        every pulse by a clipped negative and return silence.
    ValueError
        If ``carrier_freq`` is at or above the Nyquist frequency, where
        it would fold back and sound at another frequency.

    See Also
    --------
    amplitude_modulation : a smooth envelope at a rate, rather than a gate.
    monaural_beats : a beat made by two tones.
    music.render_oversampled : takes away most of what the gate's edges fold
                            back.

    Notes
    -----
    The tone is multiplied by a gate. With :math:`T_i(f_c)` for sample
    :math:`i` of :func:`music.note` at `carrier_freq`, :math:`r` for
    `pulse_rate` and :math:`d` for `duty_cycle`, the gate is open while
    the part :math:`p_i` of its period gone by is less than :math:`d`:

    .. math::

        t_i = g_i \, T_i(f_c), \qquad
        p_i = \frac{i r}{f_s} \bmod 1, \qquad
        g_i = \begin{cases}
            1, & p_i < d, \\
            0, & p_i \ge d.
        \end{cases}

    With a ramp of :math:`\Lambda_r` samples, a sample of the pulse is as
    loud as it is far from the nearer edge, up to 1:

    .. math::

        g_i = \min\left(1, \; \frac{p_i}{\Lambda_r} \frac{f_s}{r}, \;
        \frac{d - p_i}{\Lambda_r} \frac{f_s}{r}\right),
        \qquad p_i < d.

    **The modulation is physically present**, and at ``pulse_rate``
    rather than at ``carrier_freq``.

    An abrupt gate is what the technique names, but it is also a step
    discontinuity twice per pulse, and each step spreads energy across
    the spectrum -- audible as a click, and visible in a recording as
    broadband splatter that is not part of the intended stimulus. Set
    ``ramp_duration`` to a few milliseconds to taper the edges when the
    stimulus is going to be measured or listened to for any length of
    time.

    References
    ----------
    .. [1] Fabbri, Renato, et al. "Musical elements in the discrete-time
           representation of sound." arXiv preprint arXiv:abs/1412.6853
           (2017)
    .. [2] SSTIM, ``techIsochronicTones``.
           https://w3id.org/sstim/vocab#techIsochronicTones

    Examples
    --------
    >>> stimulus = isochronic_tones(pulse_rate=10, duty_cycle=0.5)
    >>> stimulus.ndim
    1

    """
    return _whole(_isochronic_tones(
        carrier_freq, pulse_rate, duty_cycle, duration, ramp_duration,
        waveform_table, number_of_samples, sample_rate))


def _isochronic_tones(carrier_freq: float, pulse_rate: float,
                      duty_cycle: float, duration: float,
                      ramp_duration: float, waveform_table: ArrayLike,
                      number_of_samples: int | None,
                      sample_rate: int | None) -> Run:
    """:func:`isochronic_tones`, as a `Run`."""
    sample_rate = resolve_rate(sample_rate)
    if pulse_rate <= 0:
        raise ValueError(
            f"pulse_rate must be positive, got {pulse_rate}")
    if not 0 < duty_cycle <= 1:
        raise ValueError(
            f"duty_cycle must be in (0, 1], got {duty_cycle}")
    if ramp_duration < 0:
        raise ValueError(
            f"ramp_duration cannot be negative, got {ramp_duration}")
    _below_nyquist(sample_rate, carrier_freq=carrier_freq)
    count = _sample_count(duration, number_of_samples, sample_rate)
    ramp = sample_count(ramp_duration, sample_rate)

    def between(start: int, stop: int) -> NDArray[np.float64]:
        tone = _oscillator(waveform_table, carrier_freq, stop, sample_rate,
                           start)
        # Periods gone by, and the fraction gone by of the one running. Both
        # are compared to a billionth of a period, as `sample_count` rounds
        # a duration: 2.3 periods leave 0.2999999999999998, which is below a
        # duty cycle of 0.3, so some pulses lasted a sample more than others.
        periods = sample_numbers(stop, start) * pulse_rate / sample_rate
        phase = periods - np.floor(np.round(periods, 9))
        gate = (np.round(duty_cycle - phase, 9) > 0).astype(np.float64)
        if ramp:
            # Distance in samples to the nearest edge of the pulse, so
            # one expression tapers both the rise and the fall.
            period = sample_rate / pulse_rate
            into = phase * period
            out_of = (duty_cycle - phase) * period
            edge = np.minimum(into, out_of)
            gate *= np.clip(edge / ramp, 0.0, 1.0)
        return tone * gate
    return Run(count, 1, between)


def amplitude_modulation(
        carrier_freq: float = 200.0, modulation_freq: float = 10.0,
        modulation_depth: float = 1.0, duration: float = 2.0,
        waveform_table: ArrayLike = WAVEFORM_SINE,
        modulation_waveform_table: ArrayLike = WAVEFORM_SINE,
        number_of_samples: int | None = None,
        sample_rate: int | None = None) -> NDArray[np.float64]:
    r"""Sinusoidally modulate a carrier: ``sstim-v:techAmplitudeModulation``.

    A carrier tone whose amplitude is sinusoidally modulated at a target
    rate, which SSTIM names as the canonical stimulus for auditory
    steady-state responses [2]_.

    Parameters
    ----------
    carrier_freq : scalar
        The frequency of the carrier, in Hertz.
    modulation_freq : scalar
        The rate at which its amplitude is modulated, in Hertz. Zero
        leaves the carrier unmodulated, as in :func:`modulated_noise`.
    modulation_depth : scalar
        How deep the modulation goes, in ``[0, 1]``. At 1 the envelope
        reaches zero once per modulation period; at 0 the carrier is
        left alone.
    duration : scalar
        The duration in seconds.
    waveform_table : array_like
        The table the carrier is looked up in.
    modulation_waveform_table : array_like
        The table the modulator is looked up in, so the modulation need
        not be sinusoidal.
    number_of_samples : integer or None
        The number of samples of the sound, taken instead of
        ``duration`` when it is given; zero is no samples.
    sample_rate : integer or None
        The sampling frequency in Hertz.
        None, the default, is the rate :func:`music.get_sample_rate` returns.

    Returns
    -------
    ndarray
        A mono sequence of PCM samples.

    Raises
    ------
    ValueError
        If ``modulation_depth`` is outside ``[0, 1]``, where the
        envelope would go negative and invert the carrier's phase
        rather than deepening the modulation.
    ValueError
        If ``modulation_freq`` is negative, for the reason
        :func:`modulated_noise` gives.
    ValueError
        If ``carrier_freq`` is at or above the Nyquist frequency, where
        it would fold back and sound at another frequency.

    See Also
    --------
    monaural_beats : an equivalent envelope arising from two tones
                     rather than imposed on one.

    Notes
    -----
    The tone is multiplied by an envelope that runs from 1 down to
    :math:`1 - d`. With :math:`T_i(f_c)` for sample :math:`i` of
    :func:`music.note` at `carrier_freq`, :math:`d` for
    `modulation_depth`, and :math:`m_i` for the modulator,
    `modulation_waveform_table` read at `modulation_freq` as
    :func:`music.am` reads its own:

    .. math::

        t_i = T_i(f_c) \left[1 - \frac{d}{2} (1 - m_i)\right].

    :func:`music.am` swings the amplitude above 1 as well as below it;
    here the carrier is never louder than it is unmodulated.

    **The modulation is physically present**: a spectrum of the output
    shows the carrier with a sideband ``modulation_freq`` to each side of
    it. With a sinusoidal modulator at a depth of :math:`d` the carrier
    keeps :math:`1 - d/2` of its amplitude and each sideband has
    :math:`d/4`, so at full depth a sideband is half the carrier.

    References
    ----------
    .. [1] Fabbri, Renato, et al. "Musical elements in the discrete-time
           representation of sound." arXiv preprint arXiv:abs/1412.6853
           (2017)
    .. [2] SSTIM, ``techAmplitudeModulation``.
           https://w3id.org/sstim/vocab#techAmplitudeModulation

    Examples
    --------
    >>> stimulus = amplitude_modulation(carrier_freq=200,
    ...                                 modulation_freq=40)
    >>> stimulus.ndim
    1

    """
    return _whole(_amplitude_modulation(
        carrier_freq, modulation_freq, modulation_depth, duration,
        waveform_table, modulation_waveform_table, number_of_samples,
        sample_rate))


def _amplitude_modulation(carrier_freq: float, modulation_freq: float,
                          modulation_depth: float, duration: float,
                          waveform_table: ArrayLike,
                          modulation_waveform_table: ArrayLike,
                          number_of_samples: int | None,
                          sample_rate: int | None) -> Run:
    """:func:`amplitude_modulation`, as a `Run`."""
    sample_rate = resolve_rate(sample_rate)
    if not 0 <= modulation_depth <= 1:
        raise ValueError(
            f"modulation_depth must be in [0, 1], got {modulation_depth}")
    if modulation_freq < 0:
        raise ValueError(
            f"modulation_freq cannot be negative, got {modulation_freq}")
    _below_nyquist(sample_rate, carrier_freq=carrier_freq)
    count = _sample_count(duration, number_of_samples, sample_rate)

    def between(start: int, stop: int) -> NDArray[np.float64]:
        tone = _oscillator(waveform_table, carrier_freq, stop, sample_rate,
                           start)
        if not modulation_freq:
            # No rate is no modulation. The table's first entry, held still,
            # scaled the carrier instead: by half, for the default sine.
            return tone
        modulator = _oscillator(modulation_waveform_table, modulation_freq,
                                stop, sample_rate, start)
        return tone * (1 - modulation_depth * (1 - modulator) / 2)
    return Run(count, 1, between)


def frequency_modulation(
        carrier_freq: float = 200.0, modulation_freq: float = 10.0,
        frequency_deviation: float = 20.0, duration: float = 2.0,
        waveform_table: ArrayLike = WAVEFORM_SINE,
        modulation_waveform_table: ArrayLike = WAVEFORM_SINE,
        number_of_samples: int | None = None,
        sample_rate: int | None = None) -> NDArray[np.float64]:
    r"""Sweep a carrier's pitch: ``sstim-v:techFrequencyModulation``.

    A tone whose pitch sweeps over time. SSTIM types this as the generic
    technique, rather than as entrainment-based or not, because it holds
    that to depend on the rate, from fast modulation to sweeps as slow as
    breathing [2]_.

    Parameters
    ----------
    carrier_freq : scalar
        The centre frequency of the carrier, in Hertz.
    modulation_freq : scalar
        The rate at which the pitch sweeps, in Hertz. Zero leaves the
        pitch at ``carrier_freq``.
    frequency_deviation : scalar
        The peak departure from ``carrier_freq``, in Hertz. Stated in
        Hertz rather than in semitones, which is the convention this
        literature uses; :func:`music.note_with_vibrato` takes the
        musical form of the same idea in semitones.
    duration : scalar
        The duration in seconds.
    waveform_table : array_like
        The table the carrier is looked up in.
    modulation_waveform_table : array_like
        The table the modulator is looked up in.
    number_of_samples : integer or None
        The number of samples of the sound, taken instead of
        ``duration`` when it is given; zero is no samples.
    sample_rate : integer or None
        The sampling frequency in Hertz.
        None, the default, is the rate :func:`music.get_sample_rate` returns.

    Returns
    -------
    ndarray
        A mono sequence of PCM samples.

    Raises
    ------
    ValueError
        If ``modulation_freq`` is negative, for the reason
        :func:`modulated_noise` gives.
    ValueError
        If ``carrier_freq`` is at or above the Nyquist frequency, where
        it would fold back and sound at another frequency.

    See Also
    --------
    music.note_with_vibrato : the same modulation expressed musically,
                              in semitones.
    music.note_with_fm : FM synthesis, where the modulator is at audio
                         rate and the point is timbre.

    Notes
    -----
    The modulator moves the frequency at each sample, and the table is
    read where those frequencies accumulate:

    .. math::

        f_i = f_c + \Delta f \, m_i, \qquad
        t_i = \tilde{l}_{\gamma_i \bmod \tilde{\Lambda}}, \qquad
        \gamma_i = \left\lfloor \sum_{j=0}^{i} f_j
        \frac{\tilde{\Lambda}}{f_s} \right\rfloor,

    with :math:`f_c` for `carrier_freq`, :math:`\Delta f` for
    `frequency_deviation`, :math:`m_i` for `modulation_waveform_table`
    read at `modulation_freq`, and :math:`\tilde{l}` for
    `waveform_table`, of :math:`\tilde{\Lambda}` entries. Given the same
    tables, :func:`music.note_with_fm` renders the same samples.

    **The modulation is physically present.** It is in the frequencies
    the table is read at, not applied to a tone already rendered.

    References
    ----------
    .. [1] Fabbri, Renato, et al. "Musical elements in the discrete-time
           representation of sound." arXiv preprint arXiv:abs/1412.6853
           (2017)
    .. [2] SSTIM, ``techFrequencyModulation``.
           https://w3id.org/sstim/vocab#techFrequencyModulation

    Examples
    --------
    >>> stimulus = frequency_modulation(carrier_freq=200,
    ...                                 modulation_freq=0.1)
    >>> stimulus.ndim
    1

    """
    return _whole(_frequency_modulation(
        carrier_freq, modulation_freq, frequency_deviation, duration,
        waveform_table, modulation_waveform_table, number_of_samples,
        sample_rate))


def _frequency_modulation(carrier_freq: float, modulation_freq: float,
                          frequency_deviation: float, duration: float,
                          waveform_table: ArrayLike,
                          modulation_waveform_table: ArrayLike,
                          number_of_samples: int | None,
                          sample_rate: int | None) -> Run:
    """:func:`frequency_modulation`, as a `Run`."""
    sample_rate = resolve_rate(sample_rate)
    if modulation_freq < 0:
        raise ValueError(
            f"modulation_freq cannot be negative, got {modulation_freq}")
    _below_nyquist(sample_rate, carrier_freq=carrier_freq)
    count = _sample_count(duration, number_of_samples, sample_rate)
    table = np.asarray(waveform_table, dtype=np.float64)
    length = len(table)

    def shifts(start: int, stop: int) -> NDArray[np.float64]:
        instantaneous = np.full(stop - start, float(carrier_freq))
        if modulation_freq:
            # As in amplitude_modulation: a table held still at a nonzero
            # first entry shifted the pitch rather than leaving it alone.
            instantaneous += frequency_deviation * _oscillator(
                modulation_waveform_table, modulation_freq, stop,
                sample_rate, start)
        return instantaneous * length / sample_rate

    phase = _phase_of(shifts, length)

    def between(start: int, stop: int) -> NDArray[np.float64]:
        return _read(table, phase(start, stop))
    return Run(count, 1, between)


def modulated_noise(noise_type: str | float = 'pink',
                    modulation_freq: float = 10.0,
                    modulation_depth: float = 1.0, duration: float = 2.0,
                    min_freq: float = 15.0, max_freq: float = 15000.0,
                    modulation_waveform_table: ArrayLike = WAVEFORM_SINE,
                    number_of_samples: int | None = None,
                    sample_rate: int | None = None,
                    seed: int | None = None) -> NDArray[np.float64]:
    r"""Modulate a band of noise: ``sstim-v:techBroadbandNoise``.

    Broadband noise of a chosen colour, optionally amplitude-modulated at
    a target rate. Unmodulated it is the continuous broadband stimulus
    SSTIM catalogues as ``techBroadbandNoise`` [2]_, the vehicle for
    stochastic resonance and for masking. Modulated it is also
    ``sstim-v:techAmplitudeModulation`` [3]_, whose definition names a
    carrier tone *or noise*; the noise carries no pitch of its own, so
    the rate is the only thing periodic in the sound.

    Parameters
    ----------
    noise_type : string or scalar
        The colour of the noise, as :func:`music.noise` takes it: one of
        ``"white"``, ``"pink"``, ``"brown"``, ``"blue"``, ``"violet"``,
        ``"black"``, or a number of decibels of gain per octave. The
        default is pink, which has equal energy per octave and is the
        usual choice where a spectrum is meant to be even to the ear
        rather than even in Hertz.
    modulation_freq : scalar
        The rate at which the amplitude is modulated, in Hertz. Zero
        leaves the noise unmodulated, which is the plain broadband
        stimulus.
    modulation_depth : scalar
        How deep the modulation goes, in ``[0, 1]``, as in
        :func:`amplitude_modulation`.
    duration : scalar
        The duration in seconds.
    min_freq : scalar
        The lowest frequency present, in Hertz.
    max_freq : scalar
        The highest frequency present, in Hertz.
    modulation_waveform_table : array_like
        The table the modulator is looked up in, so the modulation need
        not be sinusoidal.
    number_of_samples : integer or None
        The number of samples of the sound, taken instead of
        ``duration`` when it is given; zero is no samples.
    sample_rate : integer or None
        The sampling frequency in Hertz.
        None, the default, is the rate :func:`music.get_sample_rate` returns.
    seed : integer or None
        A seed for the noise, as :func:`music.noise` takes it: the same
        seed draws the same noise again, and leaves NumPy's global random
        state alone. None, the default, draws from that state.

    Returns
    -------
    ndarray
        A mono sequence of PCM samples.

    Raises
    ------
    ValueError
        If ``modulation_depth`` is outside ``[0, 1]``, where the
        envelope would go negative and invert the noise rather than
        deepening the modulation.
    ValueError
        If ``modulation_freq`` is negative. A negative rate is the same
        modulation as its absolute value for a symmetric table and a
        different one otherwise, which makes it a mistake rather than a
        choice.
    ValueError
        If :func:`noise` refuses the band: ``min_freq`` above
        ``max_freq``, or above the Nyquist frequency, as the default 15 Hz
        is at a sample rate of 30 Hz or less.

    See Also
    --------
    amplitude_modulation : the same envelope on a pitched carrier.
    music.noise : the underlying colored noise, unshaped.

    Notes
    -----
    The noise is multiplied by :func:`amplitude_modulation`'s envelope:

    .. math::

        t_i = n_i \left[1 - \frac{d}{2} (1 - m_i)\right],

    with :math:`n_i` for the noise :func:`music.noise` makes of the same
    colour and band, :math:`d` for `modulation_depth` and :math:`m_i` for
    `modulation_waveform_table` read at `modulation_freq`.

    **The modulation is physically present** when there is one. With
    ``modulation_freq`` at zero there is no modulation to be present or
    absent, and the stimulus is a spectral one rather than a temporal
    one; SSTIM types ``techBroadbandNoise`` as a non-entrainment
    technique.

    The noise is synthesized once at full length and then shaped, rather
    than being built per modulation period, so its spectrum is the one
    :func:`music.noise` describes and the modulation does not repeat a
    single block of samples.

    References
    ----------
    .. [1] Fabbri, Renato, et al. "Musical elements in the discrete-time
           representation of sound." arXiv preprint arXiv:abs/1412.6853
           (2017)
    .. [2] SSTIM, ``techBroadbandNoise``.
           https://w3id.org/sstim/vocab#techBroadbandNoise
    .. [3] SSTIM, ``techAmplitudeModulation``.
           https://w3id.org/sstim/vocab#techAmplitudeModulation

    Examples
    --------
    >>> stimulus = modulated_noise(noise_type='pink', modulation_freq=10)
    >>> stimulus.ndim
    1

    """
    return _whole(_modulated_noise(
        noise_type, modulation_freq, modulation_depth, duration, min_freq,
        max_freq, modulation_waveform_table, number_of_samples, sample_rate,
        seed))


def _modulated_noise(noise_type: str | float, modulation_freq: float,
                     modulation_depth: float, duration: float,
                     min_freq: float, max_freq: float,
                     modulation_waveform_table: ArrayLike,
                     number_of_samples: int | None,
                     sample_rate: int | None, seed: int | None) -> Run:
    """:func:`modulated_noise`, as a `Run` that holds the whole noise."""
    sample_rate = resolve_rate(sample_rate)
    if not 0 <= modulation_depth <= 1:
        raise ValueError(
            f"modulation_depth must be in [0, 1], got {modulation_depth}")
    if modulation_freq < 0:
        raise ValueError(
            f"modulation_freq cannot be negative, got {modulation_freq}")
    count = _sample_count(duration, number_of_samples, sample_rate)
    # Drawn here, once and whole: each sample of a noise is a sum over every
    # component of its spectrum, whose resolution is the noise's length, so
    # no run of it can be had without the rest. Only its envelope is
    # rendered in parts.
    bed = noise(noise_type=noise_type, min_freq=min_freq, max_freq=max_freq,
                number_of_samples=count, sample_rate=sample_rate, seed=seed)

    def between(start: int, stop: int) -> NDArray[np.float64]:
        if not modulation_freq:
            return bed[start:stop]
        modulator = _oscillator(modulation_waveform_table, modulation_freq,
                                stop, sample_rate, start)
        return bed[start:stop] * (1 - modulation_depth * (1 - modulator) / 2)
    return Run(count, 1, between)


def spatial_motion(carrier_freq: float = 200.0, motion_rate: float = 0.2,
                   duration: float = 2.0, theta1: float = 180.0,
                   theta2: float = 0.0, dist: float = 0.1,
                   sonic_vector: ArrayLike | None = None,
                   waveform_table: ArrayLike = WAVEFORM_SINE,
                   zeta: float = 0.215, air_temp: float = 20.0,
                   number_of_samples: int | None = None,
                   sample_rate: int | None = None) -> NDArray[np.float64]:
    r"""Sweep a source between two directions: ``sstim-v:techSpatialAuditory``.

    A sound whose apparent position sweeps back and forth between two
    azimuths at a chosen rate. SSTIM catalogues structured spatial
    trajectories -- orbiting sources, lateral sweeps, spatial
    alternation -- as ``techSpatialAuditory``, and distinguishes them
    from simple left/right crossfades [2]_. This is on the right side of
    that line: the two ears receive the interaural time and intensity
    differences the geometry implies, computed per sample, not a pan
    between two gains.

    Parameters
    ----------
    carrier_freq : scalar
        The frequency of the moving tone, in Hertz. Ignored when
        ``sonic_vector`` is given.
    motion_rate : scalar
        How many round trips the source makes per second, in Hertz. One
        cycle is a full there-and-back, so the source passes each
        endpoint once per cycle.
    duration : scalar
        The duration in seconds.
    theta1 : scalar
        The azimuth the motion starts from, in degrees, measured from
        the ear axis as in :func:`music.localize_linear`: 0 is the right
        ear's side, 180 the left. The default is a full crossing of the
        head.
    theta2 : scalar
        The azimuth it travels to before returning, in degrees.
    dist : scalar
        The distance of the source from the listener, in meters, the
        same all along the way.
    sonic_vector : array_like or None
        A mono sound to move instead of a synthesized tone, so a noise
        bed or a rendered stimulus can be given a trajectory. When it is
        given it sets the length, and ``duration``,
        ``number_of_samples``, ``carrier_freq`` and ``waveform_table``
        are not used.
    waveform_table : array_like
        The table the tone is looked up in.
    zeta : scalar
        The distance between the ears in meters.
    air_temp : scalar
        The temperature in Celsius used for calculating the speed of
        sound.
    number_of_samples : integer or None
        The number of samples of the sound, taken instead of
        ``duration`` when it is given; zero is no samples.
    sample_rate : integer or None
        The sampling frequency in Hertz.
        None, the default, is the rate :func:`music.get_sample_rate` returns.

    Returns
    -------
    ndarray
        A ``(2, nsamples)`` array of stereo PCM samples.

    Raises
    ------
    ValueError
        If ``motion_rate`` is negative, which would reverse the
        trajectory rather than slow it.
    ValueError
        If ``carrier_freq`` is at or above the Nyquist frequency, when
        no ``sonic_vector`` is given and the carrier is rendered: it
        would fold back and sound at another frequency.
    ValueError
        If ``sonic_vector`` is not one-dimensional. A stereo sound has
        its position already.

        If `zeta` is negative: it is the distance between the ears.

    See Also
    --------
    music.localize_linear : one straight pass, the primitive underneath.
    music.note_with_doppler : a moving source synthesized rather than
                              filtered, so it also shifts pitch.

    Notes
    -----
    **The motion is physically present**: the cues are in the signal,
    and a recording of the output carries them.

    The source travels along the arc at constant radius, there and back,
    where :func:`music.localize_linear` travels the straight line
    between its two endpoints, which is what makes that one linear. The
    azimuth moves at a constant rate, so the trajectory is triangular in
    angle and the source neither pauses nor lurches at the turns. With
    :math:`r` for `motion_rate` and :math:`D` for `dist`, it is at

    .. math::

        \theta_i = \theta_1 + (\theta_2 - \theta_1) \left(1 - \left|
        1 - 2 \left(\frac{i r}{f_s} \bmod 1\right)\right|\right),
        \qquad
        x_i = D \cos \theta_i, \quad y_i = D \sin \theta_i,

    and each ear hears it from there as :func:`music.localize_linear`
    writes.

    **There is no head-related transfer function here.** Interaural time
    and intensity differences place a source on the left-right axis and
    nothing else: elevation, and whether the source is in front of or
    behind the listener, are cues an HRTF carries and this does not. So
    the movement rendered here is a sweep from side to side rather than a
    circle around the head, and one between 90 and -90 degrees -- ahead
    and behind -- is no movement whatsoever, because those two positions
    differ only in the cue that is missing.
    :func:`music.localize_hrtf` applies a measured one, for a source that
    holds still in one direction, which :func:`music.hrir` reads.

    References
    ----------
    .. [1] Fabbri, Renato, et al. "Musical elements in the discrete-time
           representation of sound." arXiv preprint arXiv:abs/1412.6853
           (2017)
    .. [2] SSTIM, ``techSpatialAuditory``.
           https://w3id.org/sstim/vocab#techSpatialAuditory

    Examples
    --------
    >>> stimulus = spatial_motion(carrier_freq=200, motion_rate=0.5)
    >>> stimulus.shape[0]
    2

    """
    return _whole(_spatial_motion(
        carrier_freq, motion_rate, duration, theta1, theta2, dist,
        sonic_vector, waveform_table, zeta, air_temp, number_of_samples,
        sample_rate))


def _spatial_motion(carrier_freq: float, motion_rate: float, duration: float,
                    theta1: float, theta2: float, dist: float,
                    sonic_vector: ArrayLike | None,
                    waveform_table: ArrayLike, zeta: float, air_temp: float,
                    number_of_samples: int | None,
                    sample_rate: int | None) -> Run:
    """:func:`spatial_motion`, as a `Run`."""
    _require_ears(zeta)
    sample_rate = resolve_rate(sample_rate)
    if motion_rate < 0:
        raise ValueError(
            f"motion_rate cannot be negative, got {motion_rate}")
    if sonic_vector is None:
        _below_nyquist(sample_rate, carrier_freq=carrier_freq)
        count = _sample_count(duration, number_of_samples, sample_rate)

        def source(start: int, stop: int) -> NDArray[np.float64]:
            return _oscillator(waveform_table, carrier_freq, stop,
                               sample_rate, start)
    else:
        moved = np.asarray(sonic_vector, dtype=np.float64)
        if moved.ndim != 1:
            raise ValueError(
                "spatial_motion moves a mono sound; got an array of "
                f"shape {moved.shape}")
        count = len(moved)

        def source(start: int, stop: int) -> NDArray[np.float64]:
            return moved[start:stop]

    def between(start: int, stop: int) -> NDArray[np.float64]:
        # The azimuth is triangular in time: one cycle runs theta1 to theta2
        # and back, so `progress` rises from 0 to 1 and falls again.
        phase = (sample_numbers(stop, start) * motion_rate / sample_rate) % 1.0
        progress = 1 - np.abs(1 - 2 * phase)
        theta = np.radians(theta1 + (theta2 - theta1) * progress)
        first, last = _heard(start, stop, count, zeta, air_temp, sample_rate)
        return _localize_positions(
            source(first, last), np.cos(theta) * dist, np.sin(theta) * dist,
            zeta, air_temp, sample_rate, start, first, count)
    return Run(count, 2, between)


def _defaults(stimulus: Callable[..., Any]) -> dict[str, Any]:
    """What each parameter of `stimulus` is when it is not given."""
    return {name: parameter.default for name, parameter
            in inspect.signature(stimulus).parameters.items()}


#: Each stimulus, the routine that gives it as a `Run`, and its defaults.
#: They are read here and not when a session renders, because a signature
#: can be rewritten by then: Sphinx puts the source text of each default in
#: its place, and a session rendered for the documentation failed on them.
_RUNS: tuple[tuple[Callable[..., Any], Callable[..., Run],
                   dict[str, Any]], ...] = tuple(
    (stimulus, run, _defaults(stimulus)) for stimulus, run in (
        (binaural_beats, _binaural_beats),
        (monaural_beats, _monaural_beats),
        (isochronic_tones, _isochronic_tones),
        (amplitude_modulation, _amplitude_modulation),
        (frequency_modulation, _frequency_modulation),
        (modulated_noise, _modulated_noise),
        (spatial_motion, _spatial_motion),
    ))

#: The parameters that are arrays: tables to read, and a sound to move.
_ARRAYS = {'waveform_table', 'modulation_waveform_table', 'sonic_vector'}


def _run_of(stimulus: Any, parameters: dict[str, Any], count: int,
            sample_rate: int) -> Run | None:
    """`count` samples of `stimulus` as a `Run`, or None if it has none.

    A callable from elsewhere has none, and is rendered whole. So is one of
    the seven with a parameter it does not have, so that the call itself
    says so, or with an array where it documents a number: a deviation or
    a distance given for each sample is taken, by numpy's broadcasting,
    by the whole sound alone.
    """
    given = {'number_of_samples': count, 'sample_rate': sample_rate}
    for known, run, defaults in _RUNS:
        if known is stimulus:
            if (not parameters.keys() <= defaults.keys() - given.keys()
                    or any(np.ndim(value) for name, value
                           in parameters.items() if name not in _ARRAYS)):
                return None
            return run(**{**defaults, **parameters, **given})
    return None
