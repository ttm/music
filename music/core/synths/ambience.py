"""A tuning held as a drone, for a section to begin or rest on."""
from collections.abc import Iterable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..._rate import render_length, resolve_rate, whole
from ...utils import WAVEFORM_SINE, WAVEFORM_TRIANGULAR
from ..filters.fade import fade
from ..functions import _scaled
from .noises import _random, noise
from .notes import note_with_phase


def tuning_ambience(tuning: Iterable[float] = (660, 440, 440 * 2 / 3,
                                               440 * 4 / 9),
                    duration: float = 8, voices: int = 3, detune: float = 5,
                    tremolo_freq: float = 0.25, max_db_dev: float = 3,
                    noise_type: str | float = "pink", noise_db: float = -30,
                    fade_duration: float = 1,
                    waveform_table: ArrayLike = WAVEFORM_TRIANGULAR,
                    number_of_samples: int | None = None,
                    sample_rate: int | None = None,
                    seed: int | None = None) -> NDArray[np.float64]:
    r"""
    Sound a tuning as an ambience: all of its frequencies, held at once.

    Several voices hold each frequency, a little apart in pitch, and each
    swells slowly on its own, over a bed of noise: the drone of an
    orchestra tuning up, or a bed that gives a section its centre before
    it begins.

    Parameters
    ----------
    tuning : iterable of scalars
        The frequencies in Hertz, in any order, such as
        :func:`bell_tuning` or :func:`pitch_to_freq` returns. By default,
        a violin's open strings, in just fifths from an A of 440 Hz.
    duration : scalar
        The duration of the ambience in seconds, its fades included.
    voices : integer
        How many voices hold each frequency.
    detune : scalar
        How far from the frequency its outermost voices are, in cents,
        hundredths of a semitone. The others are spread evenly between
        them, and a single voice is on the frequency itself.
    tremolo_freq : scalar
        The frequency in Hertz at which each voice swells.
    max_db_dev : scalar
        How far each voice swells, in decibels to either side.
    noise_type : string or scalar
        The noise under the voices, as :func:`noise` takes it: a colour,
        or decibels per octave.
    noise_db : scalar
        The level of the noise against that of the voices together, in
        decibels, comparing their root mean squares. ``float("-inf")`` is
        no noise.
    fade_duration : scalar
        How long the ambience takes to enter, and to leave, in seconds.
        Zero cuts it at both ends, which clicks.
    waveform_table : array_like
        The table with the waveform of the voices.
    number_of_samples : integer or None
        The number of samples of the ambience. If given, duration is
        ignored, and zero is no samples.
    sample_rate : integer or None
        The sample rate.
        None, the default, is the rate :func:`music.get_sample_rate` returns.
    seed : integer or None
        A seed for what is drawn at random, the phases of the voices, of
        their tremolos and of the noise: the same seed draws the same
        ambience again, and leaves NumPy's global random state alone.
        None, the default, draws from that state.

    Returns
    -------
    ndarray
        A mono sequence of PCM samples, normalized to a peak of 1.

    Raises
    ------
    ValueError
        If ``tuning`` is not one or more positive and finite frequencies,
        or ``voices`` is not a positive whole number; or as :func:`noise`
        raises it, for its colour or its seed.

    See Also
    --------
    bell_tuning : the tuning of a ring of bells.
    note_with_phase : what each voice is.
    tremolo : how each voice swells.
    noise : what lies under them.
    mix_with_offset : begins another sound before this one has left.

    Notes
    -----
    Voice :math:`m` of the :math:`M` that hold the frequency :math:`f_k`
    is :func:`note_with_phase` at

    .. math::

        f_{k,m} = f_k \, 2^{d_m / 1200}, \qquad
        d_m = D \left(\frac{2 m}{M - 1} - 1\right), \qquad
        m = 0, \ldots, M - 1,

    where :math:`M` is `voices`, :math:`D` is `detune`, and :math:`d_0`
    is 0 where there is only one. Its amplitude is a :func:`tremolo`, of
    :math:`V_{dB}` decibels, `max_db_dev`, at :math:`f'` Hz,
    `tremolo_freq`, and both start from phases drawn at random,
    :math:`\phi_{k,m}` and :math:`\psi_{k,m}`. The voices together are

    .. math::

        s_i = \sum_{k, m} 10^{V_{dB} \, p_i / 20}
        \; \tilde{l}_{\gamma_i \bmod \tilde{\Lambda}}, \qquad
        \gamma_i = \left\lfloor \frac{\phi_{k,m} \tilde{\Lambda}}{2 \pi}
        + i f_{k,m} \frac{\tilde{\Lambda}}{f_s} \right\rfloor,

    where :math:`\tilde{l}` is `waveform_table` and :math:`p_i` is a sine
    read in the same way, at :math:`f'` and from :math:`\psi_{k,m}`. With
    :math:`n_i` the :func:`noise`, :math:`N_{dB}` its level, `noise_db`,
    and :math:`\sigma` a root mean square, the ambience is

    .. math::

        t_i = e_i \left(s_i + 10^{N_{dB} / 20}
        \frac{\sigma_s}{\sigma_n} n_i\right), \qquad
        e_i = \min\left(1, \frac{i}{\Lambda_F - 1}\right)
        \min\left(1, \frac{\Lambda - 1 - i}{\Lambda_F - 1}\right),

    divided by its largest magnitude. Its fades last :math:`\Lambda_F`
    samples each, `fade_duration`, and overlap in an ambience shorter
    than the two of them.

    Two voices :math:`c` cents apart beat at :math:`f_k (2^{c / 1200} -
    1)` Hz, to a close approximation: at 220 Hz, voices five cents apart
    beat at 0.64 Hz, and an octave above twice as fast.

    Examples
    --------
    >>> bells = bell_tuning(6, tenor=220)
    >>> ambience = tuning_ambience(bells, duration=8)
    >>> len(ambience) / 44100
    8.0

    One for each ear, in the same tuning and from other phases:

    >>> wide = np.vstack([tuning_ambience(bells, duration=3, seed=side)
    ...                   for side in (1, 2)])
    >>> wide.shape
    (2, 132300)
    """
    given = list(tuning)
    frequencies = np.array(given, dtype=np.float64)
    # Written as bounds so that NaN, which fails every comparison, is
    # refused with the rest.
    if (frequencies.ndim != 1 or not frequencies.size
            or not ((0 < frequencies) & (frequencies < np.inf)).all()):
        raise ValueError(
            "tuning must be one or more positive and finite frequencies "
            f"in Hertz; got {given!r}")
    held = whole(voices)
    if held is None or held < 1:
        raise ValueError(
            f"voices must be a positive whole number; got {voices!r}")
    sample_rate = resolve_rate(sample_rate)
    count = render_length(duration, sample_rate, number_of_samples)
    random = _random(seed)
    if count < 1:
        return np.array([])

    def read(freq: float, phase: float, table: ArrayLike
             ) -> NDArray[np.float64]:
        return note_with_phase(freq, phase=phase, waveform_table=table,
                               number_of_samples=count,
                               sample_rate=sample_rate)

    # A single voice is halfway between the outermost, where they meet.
    cents = np.linspace(-detune, detune, held) if held > 1 else np.zeros(1)
    sound = np.zeros(count)
    for freq in np.outer(frequencies, 2 ** (cents / 1200)).flat:
        phase, swell = random.uniform(0, 2 * np.pi, 2)
        level = max_db_dev * read(tremolo_freq, swell, WAVEFORM_SINE)
        sound += 10 ** (level / 20) * read(freq, phase, waveform_table)
    # The noise has a seed of its own, drawn after the voices' phases, so
    # that it does not start from the numbers they were given.
    bed = noise(noise_type, number_of_samples=count, sample_rate=sample_rate,
                seed=None if seed is None else int(random.integers(2 ** 63)))
    # A noise too short for any frequency in its band is silence.
    if bed.any():
        sound += bed * 10 ** (noise_db / 20) * np.sqrt(
            np.mean(sound ** 2) / np.mean(bed ** 2))
    rise = fade(fade_duration, fade_out=False, method="linear",
                sample_rate=sample_rate)[:count]
    sound[:len(rise)] *= rise
    sound[count - len(rise):] *= rise[::-1]
    return _scaled(sound, np.abs(sound).max())
