"""Protocols: sequences of stimuli, joined by ramps rather than by cuts.

A stimulation protocol is rarely one stimulus. It is a few of them in
order -- settle at 10 Hz, descend to 6, rest -- and the interesting part
is the joins, because a cut between two stimuli is a step discontinuity
and a step is a click. :class:`StimulationSession` holds that sequence
and renders it as one sound.

SSTIM calls the reproducible description of an intended run a
``sstim:SessionSpecification``: "the unit of scientific reproducibility:
given a specification and a conforming engine, the acoustic output is
fully determined." That is the object this class is the rendering half
of. The phases correspond to what SSTIM models as the audible layers of
a configuration, ``sstim:AudioTrack`` -- "an isochronic tone, a binaural
carrier pair, a plain carrier, noise" -- taken in sequence rather than
in parallel.

:mod:`music.stimulation.sstim` writes a session as an SSTIM description
and reads it back: as a program of its phases in the package's terms,
since SSTIM has none for phases in order, and, given a plan, as SSTIM's
own ``SessionSpecification`` around that program.

References
----------
.. [1] SSTIM, ``SessionSpecification``.
       https://w3id.org/sstim/session
"""

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Union

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..core.io import write_audio
from ..utils import convert_to_stereo
from .._rate import get_sample_rate

__all__ = ['StimulationSession', 'StimulusPhase']

Stimulus = Union[Callable[..., ArrayLike], ArrayLike]


@dataclass
class StimulusPhase:
    """One phase of a session: a stimulus, for a while, ramped into.

    Attributes
    ----------
    stimulus : callable or array_like
        What to render. A callable is called with ``number_of_samples``
        and ``sample_rate`` alongside ``parameters``, which is what
        every generator in :mod:`music.stimulation` accepts, so the
        session can render it at exactly the length the arrangement
        needs. An array is taken as it stands.
    duration : scalar
        How long the phase lasts, in seconds, not counting its share of
        the ramps at either end. Ignored when ``stimulus`` is an array,
        which brings its own length.
    ramp : scalar
        The length in seconds of the transition *into* this phase: a
        crossfade with the phase before it, or a fade in from silence
        for the first phase.
    gain : scalar
        A factor applied to the phase before it is mixed, for balancing
        stimuli of different loudness against each other.
    label : string
        A name for the phase, carried for the reader's sake and shown
        in the session's ``repr``.
    parameters : dict
        Keyword arguments passed to ``stimulus`` when it is a callable.

    Raises
    ------
    ValueError
        If ``ramp`` or ``duration`` is negative, or if a callable
        stimulus is given no duration -- it would render nothing, and
        silently dropping a phase from a protocol is worse than refusing
        it. Only :meth:`StimulationSession.add` checked, so a phase made
        by hand was refused nowhere.

        If ``duration``, ``ramp`` or ``gain`` is NaN or infinite. They
        passed the check for a negative value, as NaN compares false to
        everything, and the session failed only when rendered, in
        Python's words, "cannot convert float NaN to integer", or, for a
        gain, rendered a sound of NaN.

    See Also
    --------
    StimulationSession : holds the phases and renders them.

    Examples
    --------
    >>> phase = StimulusPhase(stimulus=binaural_beats, duration=0.2,
    ...                       ramp=0.05, gain=0.5)
    >>> phase.duration, phase.ramp, phase.gain
    (0.2, 0.05, 0.5)

    A session builds these for you, so one is rarely written by hand:

    >>> session = StimulationSession()
    >>> session.add(binaural_beats, duration=0.2, ramp=0.05, beat_freq=10)
    >>> session.phases[0].duration
    0.2
    """

    stimulus: Stimulus
    duration: float = 0.0
    ramp: float = 0.0
    gain: float = 1.0
    label: str = ''
    parameters: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("duration", "ramp", "gain"):
            value = getattr(self, name)
            if not math.isfinite(value):
                raise ValueError(f"{name} is a finite number; got {value}")
        if self.duration < 0:
            raise ValueError(
                f"duration cannot be negative, got {self.duration}")
        if self.ramp < 0:
            raise ValueError(f"ramp cannot be negative, got {self.ramp}")
        if callable(self.stimulus) and not self.duration:
            raise ValueError(
                "a callable stimulus needs a duration; pass an already "
                "rendered array to use its own length instead")


def _ramp_shape(count, shape, rising):
    """A gain curve `count` samples long, rising or falling.

    Two stimuli of a protocol are different sounds rather than the same
    sound twice, so their crossfade is between uncorrelated signals,
    where amplitudes add in quadrature. A linear pair of ramps then dips
    about 3 dB in the middle -- audible as a hole at every transition --
    and the sine/cosine pair does not, which is why it is the default.
    ``'linear'`` is offered for the correlated case, where it is the
    pair that holds amplitude constant instead.
    """
    if count <= 0:
        return np.ones(0)
    progress = np.arange(count) / count
    if not rising:
        progress = 1 - progress
    if shape == 'linear':
        return progress
    return np.sin(progress * np.pi / 2)


@dataclass
class StimulationSession:
    r"""A sequence of stimuli rendered as one sound.

    Phases are added in order and rendered end to end. Each transition
    is a crossfade centred on the boundary between the phases it joins,
    so **the session lasts exactly the sum of its phase durations**: a
    ramp is taken half from the phase before it and half from the phase
    after, rather than being inserted between them and stretching the
    protocol past the length its author wrote down. A protocol that says
    ten minutes lasts ten minutes.

    Ramps that cannot fit are shortened before rendering. Phases are
    considered from first to last; each divides its available samples
    between its requested incoming and outgoing ramps in proportion to
    the space they need. Both neighbors use the same shortened transition.
    This prevents overlapping crossfades around a short middle phase and
    preserves both outer fades. Arrays keep their original samples and
    give up only their share of the effective overlaps.

    A callable phase whose duration rounds to zero samples contributes
    nothing and is not called. At sample resolution, a one-sample closing
    fade is silence; a one- or two-sample phase with both outer fades
    therefore renders silence.

    Attributes
    ----------
    sample_rate : integer
        The sampling frequency in Hertz, passed to every callable
        stimulus so the whole session is rendered at one rate. It
        defaults to :func:`music.get_sample_rate`'s rate when the session
        is made.
    end_ramp : scalar
        The fade to silence at the end of the session, in seconds. Like
        the fade in at the start -- the first phase's ``ramp`` -- it is
        taken from within the session rather than added to it, because
        there is no neighbouring phase for it to overlap.
    ramp_shape : string
        ``'equal_power'``, the default, or ``'linear'``. Two stimuli are
        different sounds, whose amplitudes add in quadrature, so a linear
        crossfade between them dips about 3 dB in the middle and an
        equal-power one does not; ``'linear'`` is for a sound crossfaded
        with itself, where it is the pair that holds the level.
    phases : list of StimulusPhase
        The phases, in order. Normally built with :meth:`add`.

    Raises
    ------
    ValueError
        If ``sample_rate`` is not positive, ``end_ramp`` is negative, NaN
        or infinite, or ``ramp_shape`` is neither name. A zero rate
        rendered nothing and a negative one divided by zero; a negative
        end ramp was taken as none, one that is no number failed only
        when the session rendered, and any other shape was taken as
        ``'equal_power'``.

    See Also
    --------
    music.Sequencer : notes scheduled at arbitrary offsets, which is the
                      musical version of the same idea.

    Notes
    -----
    Over the :math:`\Lambda` samples of a transition the phase coming in
    is multiplied by :math:`u_i` and the one going out by :math:`v_i`:

    .. math::

        u_i = \sin\left(\frac{\pi}{2} \frac{i}{\Lambda}\right), \qquad
        v_i = \cos\left(\frac{\pi}{2} \frac{i}{\Lambda}\right),

    so that :math:`u_i^2 + v_i^2 = 1`, or, with `ramp_shape` at
    ``'linear'``, by :math:`u_i = i / \Lambda` and
    :math:`v_i = 1 - i / \Lambda`, which add up to 1.

    Examples
    --------
    >>> import music
    >>> session = music.StimulationSession(end_ramp=0.05)
    >>> session.add(music.binaural_beats, duration=0.2, beat_freq=10)
    >>> session.add(music.isochronic_tones, duration=0.2, ramp=0.05,
    ...             pulse_rate=6)
    >>> session.duration
    0.4
    >>> session.render().shape
    (2, 17640)
    """

    sample_rate: int = field(default_factory=get_sample_rate)
    end_ramp: float = 0.0
    ramp_shape: str = 'equal_power'
    phases: List[StimulusPhase] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.sample_rate <= 0:
            raise ValueError(
                f"sample_rate must be positive; got {self.sample_rate}")
        if not math.isfinite(self.end_ramp):
            raise ValueError(
                f"end_ramp is a finite number; got {self.end_ramp}")
        if self.end_ramp < 0:
            raise ValueError(
                f"end_ramp cannot be negative, got {self.end_ramp}")
        if self.ramp_shape not in ('equal_power', 'linear'):
            raise ValueError(
                f"ramp_shape is 'equal_power' or 'linear'; got "
                f"{self.ramp_shape!r}")

    def add(self, stimulus: Stimulus, duration: float = 0.0,
            ramp: float = 0.0, gain: float = 1.0, label: str = '',
            **parameters: Any) -> None:
        """Append a phase.

        Parameters
        ----------
        stimulus : callable or array_like
            The generator to render, or an already rendered sound.
        duration : scalar
            How long the phase lasts, in seconds. Required for a
            callable; ignored for an array, which brings its own length.
        ramp : scalar
            The transition into this phase, in seconds.
        gain : scalar
            A factor applied to the phase before mixing.
        label : string
            A name for the phase.
        **parameters
            Passed to ``stimulus`` when it is a callable, so a phase is
            written as the generator plus the arguments it would have
            been called with.

        Raises
        ------
        ValueError
            As :class:`StimulusPhase` raises it: if ``ramp`` or
            ``duration`` is negative, or if a callable stimulus is given
            no duration.
        """
        self.phases.append(
            StimulusPhase(stimulus=stimulus, duration=duration, ramp=ramp,
                          gain=gain, label=label, parameters=parameters))

    def _layout(self):
        """Where each phase starts and how long it is rendered, in samples.

        Returns one ``(start, length, rise, fall)`` tuple per phase.
        ``rise`` and ``fall`` are the crossfade lengths at its two
        edges; consecutive phases overlap by exactly the shared ramp, so
        one phase's fall lines up sample for sample with the next one's
        rise.
        """
        count = len(self.phases)
        ramps = [int(round(phase.ramp * self.sample_rate))
                 for phase in self.phases]
        ramps.append(int(round(self.end_ramp * self.sample_rate)))

        # Each boundary is rounded from the elapsed time rather than
        # summed from per-phase roundings, which would drift by a sample
        # every few phases and leave a long protocol the wrong length --
        # the same error, in the same package, that phase integration
        # made until 1.3.0. Phases given as arrays contribute exact
        # sample counts, so they are carried separately.
        elapsed = 0.0
        capacities = []
        for phase in self.phases:
            if callable(phase.stimulus):
                boundary = int(round(elapsed * self.sample_rate))
                elapsed += phase.duration
                capacities.append(
                    int(round(elapsed * self.sample_rate)) - boundary)
            else:
                capacities.append(np.atleast_2d(phase.stimulus).shape[1])

        # A callable can extend beyond its nominal span into its
        # neighbors, so only the inward portions spend its budget.
        # An array cannot grow: both complete ramps must fit inside it.
        # Resolve shared lengths first; clipping envelopes independently
        # after placement gives the two sides different transitions.
        for index, (phase, capacity) in enumerate(zip(self.phases,
                                                     capacities)):
            if capacity == 0:
                ramps[index] = ramps[index + 1] = 0
                continue
            shared_in = callable(phase.stimulus) and index > 0
            shared_out = callable(phase.stimulus) and index < count - 1
            rise = (ramps[index] + 1) // 2 if shared_in else ramps[index]
            fall = ramps[index + 1] // 2 if shared_out else ramps[index + 1]
            needed = rise + fall
            if needed > capacity:
                rise_budget = capacity * rise // needed
                if rise and fall and capacity > 1:
                    # Even a very short requested fade must survive an
                    # unequal pair when there is room for both ends.
                    rise_budget = max(1, min(rise_budget, capacity - 1))
                fall_budget = capacity - rise_budget
                ramps[index] = min(
                    ramps[index], rise_budget * (2 if shared_in else 1))
                ramps[index + 1] = min(
                    ramps[index + 1], fall_budget * (2 if shared_out else 1))

        layout = []
        boundary = 0
        for index, phase in enumerate(self.phases):
            # The opening and closing ramps overlap nothing, so they are
            # carved out of the session rather than added to it, and the
            # phases at the two ends are not extended.
            half_in = 0 if index == 0 else ramps[index] // 2
            half_out = (0 if index == count - 1
                        else ramps[index + 1] - ramps[index + 1] // 2)
            span = capacities[index]
            if not callable(phase.stimulus):
                span -= half_in + half_out
            layout.append((boundary - half_in, span + half_in + half_out,
                           ramps[index], ramps[index + 1]))
            boundary += span
        return layout

    def _render_phase(self, phase, length):
        """One phase as an array of exactly `length` samples.

        A callable is asked for that length directly. An array is
        already the right length by construction -- :meth:`_layout`
        derived the phase's span from it -- so it is only converted.
        """
        if callable(phase.stimulus):
            if length == 0:
                # The package's routines render no samples for a count of
                # zero, but a callable from elsewhere may still read zero
                # as "use the default duration", as they once did, so a
                # phase of no samples is not asked for at all.
                return np.zeros(0)
            rendered = phase.stimulus(number_of_samples=length,
                                      sample_rate=self.sample_rate,
                                      **phase.parameters)
        else:
            rendered = phase.stimulus
        return np.asarray(rendered, dtype=np.float64) * phase.gain

    @property
    def duration(self) -> float:
        """How long the session lasts, in seconds.

        Measured from the layout rather than from the durations that
        were asked for, so it reports what will actually be rendered.
        """
        layout = self._layout()
        if not layout:
            return 0.0
        start, length, _, _ = layout[-1]
        return (start + length) / self.sample_rate

    def render(self) -> NDArray[np.float64]:
        """Render every phase and mix them into one sound.

        Returns
        -------
        ndarray
            A one-dimensional array, or a ``(2, nsamples)`` one if any
            phase is stereo -- a session that mixes binaural beats with
            isochronic tones is stereo throughout, because the two
            cannot share a channel layout and the binaural phase is the
            one that would be destroyed by flattening.

        Raises
        ------
        ValueError
            If a callable stimulus returns a length other than the one
            it was asked for. Every generator in this package honours
            ``number_of_samples``; one that does not would silently
            shift every phase after it.
        """
        layout = self._layout()
        if not layout:
            return np.zeros(0)

        rendered = [self._render_phase(phase, length)
                    for phase, (_, length, _, _) in zip(self.phases, layout)]
        for sound, (_, length, _, _) in zip(rendered, layout):
            if np.atleast_2d(sound).shape[1] != length:
                raise ValueError(
                    f"a stimulus rendered "
                    f"{np.atleast_2d(sound).shape[1]} samples where "
                    f"{length} were asked for")

        stereo = any(sound.ndim == 2 for sound in rendered)
        start, length, _, _ = layout[-1]
        total = start + length
        mix = np.zeros((2, total)) if stereo else np.zeros(total)

        for sound, (start, length, rise, fall) in zip(rendered, layout):
            envelope = np.ones(length)
            envelope[:rise] = _ramp_shape(rise, self.ramp_shape, True)
            if fall:
                envelope[length - fall:] = _ramp_shape(
                    fall, self.ramp_shape, False)
            if stereo and sound.ndim == 1:
                sound = convert_to_stereo(sound)
            mix[..., start:start + length] += sound * envelope
        if (total and round(self.phases[0].ramp * self.sample_rate) > 0
                and layout[0][2] == 0):
            # A one-sample span cannot budget both requested edges. Keep
            # its outer boundary quiet even when its ramp rounds away.
            mix[..., 0] = 0
        if (total and round(self.end_ramp * self.sample_rate) > 0
                and layout[-1][3] <= 1):
            # Half-open falling ramps of length one contain only their
            # full-level start. At the outer endpoint there is no next
            # phase, so that final sample must be silence instead.
            mix[..., -1] = 0
        return mix

    def write(self, filename: str, bit_depth: int = 16,
              normalize: bool = True) -> None:
        """Render the session and write it, as :func:`write_audio` does.

        Parameters
        ----------
        filename : string
            The path to write: ``.wav`` or ``.flac``.
        bit_depth : integer
            The bit depth of the samples written.
        normalize : boolean
            Normalize to full scale, as by default, or write the samples
            as they are, refusing a sound that reaches past [-1, 1], which
            keeps the levels each phase's ``gain`` set.

        Raises
        ------
        ValueError
            As :func:`write_audio` raises it.
        """
        write_audio(self.render(), filename=filename,
                    sample_rate=self.sample_rate, bit_depth=bit_depth,
                    normalize=normalize)

    def __repr__(self) -> str:
        if not self.phases:
            return 'StimulationSession(empty)'
        names = ', '.join(
            phase.label or getattr(phase.stimulus, '__name__', 'array')
            for phase in self.phases)
        return (f'StimulationSession({len(self.phases)} phases, '
                f'{self.duration:g} s: {names})')
