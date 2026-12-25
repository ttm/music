"""Amplitude envelope filters including ADSR-related helpers."""
from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from .fade import fade
from .loud import loud
from ..._deprecation import renamed_arguments
from ..._rate import render_length, resolve_rate, sample_count
from ...utils import _transition_is_linear, _two_channels, as_sonic_vector

#: The parameters :func:`adsr` and :func:`adsr_stereo` renamed so their
#: names say they are milliseconds, among parameters that are seconds.
_RENAMED = {'attack_duration': 'attack_ms', 'decay_duration': 'decay_ms',
            'release_duration': 'release_ms', 'to_zero': 'to_zero_ms'}


def _per_stage(value: Any, stages: int, name: str) -> tuple[Any, ...]:
    """`value` for each of `stages` stages: one value for all, or one each.

    The docstring has offered both forms since MASS, whose reference
    passed whatever it was given straight through, so a sequence reached
    numpy as a broadcast error there and here alike. A scalar is handed
    back as it was given, which keeps every scalar envelope -- every row
    of RECONCILIATION.md -- bit for bit what it was.
    """
    if np.ndim(value) == 0:
        return (value,) * stages
    values = np.asarray(value, dtype=np.float64).ravel()
    if values.size == 1:
        return (float(values[0]),) * stages
    if values.size != stages:
        raise ValueError(
            f"{name} takes one value for every stage, or {stages}, one for "
            f"each; got {values.size}")
    return tuple(float(v) for v in values)


def adsr(duration: float = 2, attack_ms: float = 20, decay_ms: float = 20,
         sustain_level: float = -5, release_ms: float = 50,
         transition: str = "exp", alpha: ArrayLike = 1,
         db_dev: ArrayLike = -80, to_zero_ms: ArrayLike = 1,
         number_of_samples: int | None = None,
         sonic_vector: ArrayLike | None = 0,
         sample_rate: int | None = None,
         **renamed: Any) -> NDArray[np.float64]:
    r"""
    Synthesize an ADSR envelope.

    ADSR (Attack, Decay, Sustain, Release) is a very traditional loudness
    envelope in sound synthesis [1].

    Parameters
    ----------
    duration : scalar
        The duration of the envelope in seconds.
    attack_ms : scalar
        The duration of the Attack in milliseconds.
    decay_ms : scalar
        The duration of the Decay in milliseconds.
    sustain_level : scalar
        The Sustain level after the Decay in decibels.
        Usually negative.
    release_ms : scalar
        The duration of the Release in milliseconds.
    transition : string
        "exp" or "exponential" for exponential transitions of amplitude
        (linear loudness); "lin" or "linear" for linear transitions of
        amplitude.
    alpha : scalar or array_like
        An index to make the exponential fade slower or faster [1]. Ignored if
        transition="linear" or alpha=1. One value for every stage, or three:
        for the Attack, the Decay and the Release.
    db_dev : scalar or array_like
        The decibels deviation to reach before using a linear fade to reach
        zero amplitude. One value for both, or two: for the Attack and the
        Release. Ignored if transition="linear".
    to_zero_ms : scalar or array_like
        The duration in milliseconds for linearly departing from zero in the
        Attack and reaching the value of zero at the end of the Release. One
        value for both, or two: for the Attack and the Release. Longer than
        its stage, it is the whole stage. Ignored if transition="linear".
    number_of_samples : integer or None
        The number of samples of the envelope. If given, duration is
        ignored, and zero is an envelope of no samples, as a negative
        count or duration is.
    sonic_vector : array_like
        Samples for the ADSR envelope to be applied to: mono, or of shape
        ``(nchannels, nsamples)``, every channel shaped alike. If
        supplied, duration and number_of_samples are ignored.
    sample_rate : integer or None
        The sample rate. None, the default, is the rate
        :func:`music.get_sample_rate` returns.
    **renamed
        ``attack_duration``, ``decay_duration``, ``release_duration`` and
        ``to_zero``, the names these milliseconds had before they said
        their unit among parameters in seconds, and ``envelope_duration``,
        what ``duration`` was called before it took the name every other
        envelope gives it. Still accepted, with a
        :class:`DeprecationWarning`.

    Returns
    -------
    ndarray
        The envelope, a value for each sample; or, when `sonic_vector` is
        given, the sound with the envelope applied to it.

    Raises
    ------
    ValueError
        If `transition` is not one of the four names above. It is checked
        here because a stage of zero length never reaches :func:`fade` or
        :func:`loud`, so an envelope of no stages accepted any name.

        If `alpha` holds other than one or three values, or `db_dev` or
        `to_zero_ms` other than one or two.

        If `alpha` is negative and the transition exponential: it bends
        a transition from zero, where a negative power has no finite
        value.

        If a duration in milliseconds is negative.
    TypeError
        If a keyword is neither a parameter nor one of the old names.

    See Also
    --------
    tremolo : An oscillation of loudness.
    loud : A loudness transition.
    fade : A fade in or fade out.

    Notes
    -----
    The envelope is the article's ``eq:adsr`` [1] in its exponential
    form. With :math:`\xi = 10^{d/20}`, the level `db_dev` names, and
    :math:`a_S = 10^{S/20}`, `sustain_level`'s, over the attack's
    :math:`\Lambda_A` samples, the decay's :math:`\Lambda_D` and the
    release's :math:`\Lambda_R`, each bent by its `alpha`:

    .. math::

        a_i = \xi^{\left(1 - \frac{i}{\Lambda_A - 1}\right)^{\alpha_A}},
        \qquad
        a_{\Lambda_A + k} = a_S^{\left(\frac{k}{\Lambda_D - 1}
        \right)^{\alpha_D}},

        a_S \text{ while it sustains}, \qquad
        a_{\Lambda - \Lambda_R + k} = a_S \, \xi^{\left(
        \frac{k}{\Lambda_R - 1}\right)^{\alpha_R}}.

    At :math:`\alpha = 1` the attack is the article's
    :math:`\xi (1/\xi)^{i / (\Lambda_A - 1)}`. The sustain lasts what the
    other three stages leave, and they are shortened in proportion when
    they would outlast the envelope. Two things the article does not
    have: the release falls by :math:`\xi` from the sustain level, as the
    MASS reference has it, where the article's ends at :math:`\xi` itself
    (DISCREPANCIES.md); and over the attack's first `to_zero_ms` and the
    release's last, a straight line meets zero, which an exponential
    never reaches. ``transition="lin"`` gives the article's other form, a
    straight line for each stage: from 0 to 1, from there to :math:`a_S`,
    and at the end from :math:`a_S` to 0. Given a `sonic_vector`
    :math:`t`, it returns :math:`t_i a_i` (``eq:adsrApl``).

    Cite the following article whenever you use this function.

    References
    ----------
    .. [1] Fabbri, Renato, et al. "Musical elements in the discrete-time
           representation of sound." arXiv preprint arXiv:abs/1412.6853 (2017)

    Examples
    --------
    >>> write_wav_mono(note_with_vibrato() * adsr())
    >>> s = horizontal_stack(*[note_with_vibrato() *
    ...                       adsr(attack_ms=i, release_ms=j)
    ...                       for i, j in zip([6, 50, 300], [100, 10, 200])])
    >>> s = horizontal_stack(*[adsr(attack_ms=i, release_ms=j,
    ...                            sonic_vector=note_with_vibrato())
    ...                       for i, j in zip([6, 15, 100], [2, 2, 20])])
    >>> envelope = adsr(duration=10, attack_ms=3e3,
    ...                 decay_ms=0, release_ms=5e3)
    >>> stereo = localize(note(duration=1))
    >>> adsr(sonic_vector=stereo).shape == stereo.shape   # each channel
    True
    >>> soft_attack = adsr(alpha=(3, 1, 1), to_zero_ms=(5, 1))  # per stage

    """
    sample_rate = resolve_rate(sample_rate)
    given = renamed_arguments('adsr', renamed, envelope_duration='duration',
                              **_RENAMED)
    duration = given.get('duration', duration)
    attack_ms = given.get('attack_ms', attack_ms)
    decay_ms = given.get('decay_ms', decay_ms)
    release_ms = given.get('release_ms', release_ms)
    to_zero_ms = given.get('to_zero_ms', to_zero_ms)
    linear = _transition_is_linear(transition, 'transition')
    alpha_a, alpha_d, alpha_r = _per_stage(alpha, 3, 'alpha')
    db_a, db_r = _per_stage(db_dev, 2, 'db_dev')
    to_zero_a, to_zero_r = _per_stage(to_zero_ms, 2, 'to_zero_ms')
    # A negative stage reached `fade` as a negative percentage, refused in
    # words about `perc`, which the caller never gave; a negative decay
    # shrank the stages' sum, and the sustain filled the envelope past the
    # length asked for.
    for name, value in (('attack_ms', attack_ms), ('decay_ms', decay_ms),
                        ('release_ms', release_ms),
                        ('to_zero_ms', to_zero_a), ('to_zero_ms', to_zero_r)):
        if value < 0:
            raise ValueError(
                f"{name} is a duration and cannot be negative; got {value}")
    sonic_vector = as_sonic_vector(sonic_vector)
    if sonic_vector is not None:
        # The length of a channel. len() counted a stereo sound's two
        # channels as its length, built a two-sample envelope and left
        # numpy to say it could not broadcast it.
        lambda_adsr = sonic_vector.shape[-1]
    else:
        # A negative duration or count is no samples, as it is to every
        # other envelope; here it reached numpy, as the sustain's length,
        # and numpy said "negative dimensions are not allowed".
        lambda_adsr = max(0, render_length(duration, sample_rate,
                                           number_of_samples))
    lambda_a = sample_count(attack_ms / 1000, sample_rate)
    lambda_d = sample_count(decay_ms / 1000, sample_rate)
    lambda_r = sample_count(release_ms / 1000, sample_rate)

    # The attack, decay and release stages cannot outlast the envelope they
    # belong to: compress them proportionally when the sound is too short,
    # rather than leaving the sustain stage with a negative length.
    stages = lambda_a + lambda_d + lambda_r
    if stages > lambda_adsr:
        ratio = lambda_adsr / stages
        lambda_a = int(lambda_a * ratio)
        lambda_d = int(lambda_d * ratio)
        lambda_r = int(lambda_r * ratio)

    # An attack or release of no samples is built explicitly, because its
    # share of `to_zero_ms` is divided by its duration: an attack of 0 ms
    # divides by zero. A share past 100 % -- a `to_zero_ms` longer than
    # its stage -- is the whole stage: `fade` refused it, in words about
    # `perc`, even for a linear transition, which reads no `to_zero_ms`.
    #
    # `to_zero_ms` and the stage durations are both in milliseconds, so
    # their ratio is a fraction; `fade` reads `perc` as a percentage.
    # Passing the fraction, as the reference does, made `to_zero` a hundred
    # times smaller than it says it is, so it rounded to no samples at all
    # below about 2.3 ms at 44.1 kHz: `adsr(to_zero=1)` was byte-identical
    # to `adsr(to_zero=0)` and the envelope never reached zero at either
    # end. This is why `AD` and `ADS` are no longer sample-exact rows in
    # RECONCILIATION.md.
    if lambda_a:
        attack = fade(fade_out=False, method=transition, alpha=alpha_a,
                      db=db_a, perc=min(100, 100 * to_zero_a / attack_ms),
                      number_of_samples=lambda_a)
    else:
        attack = np.array([])

    # `loud` reads `trans_dev` in decibels when the transition is
    # exponential, and as the amplitude to end on when it is linear. It was
    # given the decibels for both, as the reference gives them, so a linear
    # decay to -5 dB fell to -5: five times full scale, upside down.
    a_s = 10 ** (sustain_level / 20.)
    decay = loud(trans_dev=a_s if linear else sustain_level,
                 method=transition, alpha=alpha_d, number_of_samples=lambda_d)

    sustain = np.ones(lambda_adsr - (lambda_a + lambda_r + lambda_d)) * a_s

    if lambda_r:
        release = fade(method=transition, alpha=alpha_r, db=db_r,
                       perc=min(100, 100 * to_zero_r / release_ms),
                       number_of_samples=lambda_r) * a_s
    else:
        release = np.array([])

    ad = np.hstack((attack, decay, sustain, release))
    if sonic_vector is not None:
        return sonic_vector * ad
    return ad


def adsr_vibrato(note_dict: Mapping[str, Any] = {},
                 adsr_dict: Mapping[str, Any] = {}) -> NDArray[np.float64]:
    """
    Creates a note with a vibrato and an ADSR envelope.

    A shorthand for calling :func:`music.note_with_vibrato` and passing
    the result to :func:`adsr`, so that the two sets of arguments do not
    have to be interleaved at the call site.

    Parameters
    ----------
    note_dict : dict
        Keyword arguments for :func:`music.note_with_vibrato`, which
        renders the note the envelope is applied to.
    adsr_dict : dict
        Keyword arguments for :func:`adsr`, which shapes it.
        ``sonic_vector`` is supplied by this function and should not be
        given here.

    Returns
    -------
    ndarray
        A mono sequence of PCM samples: the vibrato note under the
        envelope.

    See Also
    --------
    adsr : the envelope, and the meaning of every key of ``adsr_dict``.
    music.note_with_vibrato : the note, and the keys of ``note_dict``.

    Examples
    --------
    >>> sound = adsr_vibrato(note_dict={'freq': 220, 'duration': 1},
    ...                      adsr_dict={'sustain_level': -10})
    >>> sound.ndim
    1

    """
    # imported here rather than at module scope: music.core.synths.notes
    # imports this module back, and a top-level import would make the
    # filters <-> synths cycle bind names during partial initialisation.
    from ..synths.notes import note_with_vibrato
    return adsr(sonic_vector=note_with_vibrato(**note_dict), **adsr_dict)


def adsr_stereo(duration: float = 2, attack_ms: float = 20,
                decay_ms: float = 20, sustain_level: float = -5,
                release_ms: float = 50, transition: str = "exp",
                alpha: ArrayLike = 1, db_dev: ArrayLike = -80,
                to_zero_ms: ArrayLike = 1,
                number_of_samples: int | None = None,
                sonic_vector: ArrayLike | None = 0,
                sample_rate: int | None = None,
                **renamed: Any) -> NDArray[np.float64]:
    """
    A shorthand to make an ADSR envelope for a stereo sound.

    :func:`adsr` is applied to each channel with the same arguments, so
    the two channels keep their relative level through the envelope
    rather than being shaped independently.

    Parameters
    ----------
    duration : scalar
        The duration of the envelope in seconds.
    attack_ms : scalar
        The duration of the Attack in milliseconds.
    decay_ms : scalar
        The duration of the Decay in milliseconds.
    sustain_level : scalar
        The Sustain level after the Decay in decibels. Usually negative.
    release_ms : scalar
        The duration of the Release in milliseconds.
    transition : string
        "exp" or "exponential" for exponential transitions of amplitude
        (linear loudness), "lin" or "linear" for linear transitions of
        amplitude.
    alpha : scalar or array_like
        An index to make the exponential fade slower or faster. Ignored
        if ``transition="linear"`` or ``alpha=1``. One value for every
        stage, or three: for the Attack, the Decay and the Release.
    db_dev : scalar or array_like
        The decibels deviation to reach before using a linear fade to
        reach zero amplitude. One value for both, or two: for the Attack
        and the Release. Ignored if ``transition="linear"``.
    to_zero_ms : scalar or array_like
        The duration in milliseconds for linearly departing from zero in
        the Attack and reaching zero at the end of the Release. One value
        for both, or two: for the Attack and the Release. Longer than its
        stage, it is the whole stage. Ignored if ``transition="linear"``.
    number_of_samples : integer or None
        The number of samples of the envelope. If given, ``duration``
        is ignored, and zero is an envelope of no samples.
    sonic_vector : array_like
        A ``(2, nsamples)`` stereo sound for the envelope to be applied
        to; a mono sound, or a single row, is put in both channels first.
        If supplied, ``duration`` and ``number_of_samples`` are ignored.
    sample_rate : integer or None
        The sample rate. None, the default, is the rate
        :func:`music.get_sample_rate` returns.
    **renamed
        ``attack_duration``, ``decay_duration``, ``release_duration`` and
        ``to_zero``, as :func:`adsr` takes them. Still accepted, with a
        :class:`DeprecationWarning`.

    Returns
    -------
    ndarray
        A ``(2, nsamples)`` array: the envelope itself if
        ``sonic_vector`` is 0, or the sound with the envelope applied.

    Raises
    ------
    ValueError
        As :func:`adsr` raises it: a `transition` it does not know, a
        per-stage value with the wrong number of stages, a negative
        `alpha` for an exponential transition, or a negative duration.
        Or if `sonic_vector` has more than two channels.
    TypeError
        If a keyword is neither a parameter nor one of the old names.

    See Also
    --------
    adsr : the mono envelope, and the meaning of every argument here.
           Given a stereo sound, it shapes both channels alike too.

    Examples
    --------
    >>> envelope = adsr_stereo(duration=1)
    >>> envelope.shape[0]
    2

    """
    sample_rate = resolve_rate(sample_rate)
    given = renamed_arguments('adsr_stereo', renamed, **_RENAMED)
    attack_ms = given.get('attack_ms', attack_ms)
    decay_ms = given.get('decay_ms', decay_ms)
    release_ms = given.get('release_ms', release_ms)
    to_zero_ms = given.get('to_zero_ms', to_zero_ms)
    sonic_vector = as_sonic_vector(sonic_vector)
    if sonic_vector is not None:
        sonic_vector1, sonic_vector2 = _two_channels(sonic_vector,
                                                     "adsr_stereo")
    else:
        sonic_vector1 = 0
        sonic_vector2 = 0
    s1 = adsr(duration=duration, attack_ms=attack_ms,
              decay_ms=decay_ms, sustain_level=sustain_level,
              release_ms=release_ms, transition=transition,
              alpha=alpha, db_dev=db_dev, to_zero_ms=to_zero_ms,
              number_of_samples=number_of_samples, sonic_vector=sonic_vector1,
              sample_rate=sample_rate)
    s2 = adsr(duration=duration, attack_ms=attack_ms,
              decay_ms=decay_ms, sustain_level=sustain_level,
              release_ms=release_ms, transition=transition,
              alpha=alpha, db_dev=db_dev, to_zero_ms=to_zero_ms,
              number_of_samples=number_of_samples, sonic_vector=sonic_vector2,
              sample_rate=sample_rate)
    s = np.vstack((s1, s2))
    return s
