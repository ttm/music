"""A Model Context Protocol server: the package's synthesis, as tools.

``music-mcp``, or ``python -m music.mcp``, serves the tools of
:class:`Tools` over standard input and output to any client of the Model
Context Protocol -- Claude, Claude Code, Codex, Cursor, VS Code and the
rest -- so that an AI agent can make a sound exactly as specified rather
than write its own synthesis. It needs ``pip install 'music[mcp]'``.

Each tool renders to a 16-bit WAV file in one folder, and answers with
the file's path and what was measured in it. An agent cannot listen, so
it is told the sound's length and level, each channel's strongest
frequency, and how fast and how deeply each channel's loudness moves:
enough to check that a 10 Hz binaural beat has channels 10 Hz apart, or
that an isochronic tone pulses at its rate.

Every file is brought to one level, the Listen page's: an RMS of 20 dB
below full scale, or less where that would take a sample past 1 dB below
it. A request is written to a file named for it, so asking again finds
the same file.

What the tools render is described, not prescribed: the package makes no
claim about what any sound does to a listener, and neither do they.
SSTIM's own server, ``@sstim/mcp``, looks up its terms and validates
descriptions; this one renders them.
"""

import argparse
import functools
import hashlib
import inspect
import json
import os
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

#: The longest sound a tool renders, in seconds. Longer sessions are
#: rendered from Python, with :class:`music.StimulationSession`.
MAX_SECONDS = 600.0

#: The most notes :meth:`Tools.render_notes` takes, and values
#: :meth:`Tools.sonify` takes.
MAX_EVENTS = 10000

#: Every file's level, in decibels below full scale: its RMS, unless that
#: would take a sample past the peak, whichever is quieter.
RMS_DB, PEAK_DB = -20.0, -1.0

#: Where renders go when neither ``--out`` nor ``MUSIC_MCP_OUT`` says.
DEFAULT_FOLDER = "music-renders"

#: The seven auditory stimuli, by the names of the SSTIM techniques they
#: implement, in SSTIM's order. ``music.stimulation.sstim`` lists the
#: same, but reading it needs RDFLib, and rendering a stimulus does not.
STIMULI = ("binaural_beats", "monaural_beats", "isochronic_tones",
           "amplitude_modulation", "frequency_modulation", "modulated_noise",
           "spatial_motion")

#: The parameters of a stimulus that a tool does not take: what the tool
#: itself sets, and the tables, which are arrays rather than numbers.
_SET_BY_TOOL = {"duration", "sample_rate", "number_of_samples",
                "waveform_table", "modulation_waveform_table",
                "sonic_vector"}

#: What the server tells a client about itself and its tools.
INSTRUCTIONS = """\
music renders sound exactly as specified, sample by sample, and writes \
each sound to a WAV file. Every tool answers with the file's path and \
measurements of the sound, since you cannot listen to it: its length and \
level, each channel's strongest frequency, and how fast and how deeply \
each channel's loudness moves. Check a render against what was asked \
before you report it.

Units: frequencies in hertz, durations in seconds, levels in decibels, \
pitch deviations in semitones. A melody or chord is render_notes; a \
scale or chord's frequencies come from music_theory. The seven \
sensory-stimulation techniques, named as in SSTIM, are render_stimulus, \
and a protocol of them is render_session; either can also write the \
stimulus as an SSTIM description. render_sstim renders a description \
another tool wrote. SSTIM's own MCP server looks up its terms and \
validates descriptions.

A stimulus is described, not prescribed: make no claim about what any \
sound does to a listener. Binaural beats need headphones to be heard \
as beats."""


def level(sound: ArrayLike) -> NDArray[np.float64]:
    """Scale a sound to the common level: an RMS of :data:`RMS_DB`, or a
    peak of :data:`PEAK_DB` if that is quieter.

    Parameters
    ----------
    sound : array_like
        One channel, or two as an array of shape ``(2, n)``.

    Returns
    -------
    ndarray
        The sound, scaled by one factor for both channels, so that the
        difference between them is kept.

    Raises
    ------
    ValueError
        If the sound is silent or holds a value that is not finite.

    Examples
    --------
    >>> levelled = level(note(440, duration=0.5))
    >>> round(float(20 * np.log10(np.sqrt(np.mean(levelled ** 2)))), 6)
    -20.0
    """
    sound = np.asarray(sound, dtype=np.float64)
    if not np.isfinite(sound).all():
        raise ValueError("the sound holds a value that is not finite")
    rms = float(np.sqrt(np.mean(sound ** 2)))
    if rms == 0:
        raise ValueError("the sound is silent")
    peak = float(np.max(np.abs(sound)))
    return sound * min(10 ** (RMS_DB / 20) / rms, 10 ** (PEAK_DB / 20) / peak)


def _db(value: float) -> float | None:
    """`value` in decibels relative to full scale, to a hundredth; None
    for silence, which has none."""
    if value == 0:
        return None
    return round(20 * float(np.log10(value)), 2)


def _strongest(channel: NDArray[np.float64], rate: int) -> float | None:
    """The frequency of a channel's strongest spectral peak, in hertz;
    None for silence.

    Under a Hann window, and placed between bins by the parabola through
    the log magnitudes of the peak and its neighbours; a peak in the first
    bin or the last is named at it. An offset is taken away first: under
    the window it would spill into the bin beside 0 Hz, where it could
    outweigh the tone, and a tone with one was named as a hertz.
    """
    spectrum = np.abs(np.fft.rfft(
        (channel - np.mean(channel)) * np.hanning(len(channel))))
    spectrum[0] = 0
    if not spectrum.any():
        return None
    k = int(np.argmax(spectrum))
    offset = 0.0
    # The first bin's neighbour below is the one zeroed at 0 Hz, which
    # would pull the parabola towards it, so a peak there keeps its bin.
    if 1 < k < len(spectrum) - 1:
        a, b, c = np.log(spectrum[k - 1:k + 2] + 1e-300)
        offset = 0.5 * (a - c) / (a - 2 * b + c)
    return round(float((k + offset) * rate / len(channel)), 3)


def _envelope(channel: NDArray[np.float64], rate: int
              ) -> tuple[float | None, float]:
    """The rate at which a channel's loudness moves most, and how far it
    falls.

    The loudness is the magnitude of the channel's analytic signal, with
    its offset taken away: left in, an offset would add to the tone on
    one half of each cycle and take from it on the other, and a steady
    tone with one was named as moving at its own frequency. Its
    strongest component between 0.5 and 200 Hz, with at least two cycles
    in the sound, gives the rate; where that component is less than a
    twentieth of the mean loudness, nothing moves enough to name, and the
    rate is None. How far the loudness falls is its 5th percentile below
    its 95th, as a fraction of the 95th: 0 for a steady tone, 1 for one
    that falls to silence, and an amplitude modulation's depth for one.
    The percentiles leave out the few samples where a sound fades in or
    out.
    """
    n = len(channel)
    # The gain at 0 Hz stays zero, which is what takes the offset away.
    gain = np.zeros(n)
    gain[1:(n + 1) // 2] = 2
    if n % 2 == 0:
        gain[n // 2] = 1
    loudness = np.abs(np.fft.ifft(np.fft.fft(channel) * gain))
    low, high = np.percentile(loudness, [5, 95])
    depth = round(float((high - low) / high), 3) if high > 0 else 0.0
    mean = float(np.mean(loudness))
    window = np.hanning(n)
    spectrum = np.abs(np.fft.rfft((loudness - mean) * window))
    freqs = np.fft.rfftfreq(n, 1 / rate)
    band = (freqs >= max(0.5, 2 * rate / n)) & (freqs <= 200)
    if not band.any() or mean == 0:
        return None, depth
    k = int(np.flatnonzero(band)[np.argmax(spectrum[band])])
    if 2 * float(spectrum[k]) / float(np.sum(window)) < 0.05 * mean:
        return None, depth
    return round(float(freqs[k]), 3), depth


def measure(sound: ArrayLike, rate: int) -> dict[str, Any]:
    """What an agent needs to know of a sound it cannot hear.

    Parameters
    ----------
    sound : array_like
        One channel, or two as an array of shape ``(2, n)``.
    rate : int
        Its sample rate, in hertz.

    Returns
    -------
    dict
        ``seconds``, ``sample_rate``, ``peak_dbfs`` and ``rms_dbfs``, and
        ``channels``: for each channel, its strongest frequency
        (``strongest_hz``), the rate at which its loudness moves most
        (``loudness_moves_hz``, None if it barely moves) and how far it
        falls (``loudness_depth``: 0 for a steady tone, 1 for one that
        falls to silence, and a modulation's depth for an amplitude
        modulation).

    Examples
    --------
    >>> found = measure(binaural_beats(200, 10, duration=2), 44100)
    >>> [channel["strongest_hz"] for channel in found["channels"]]
    [195.0, 205.0]
    >>> measure(monaural_beats(200, 10, duration=2), 44100)[
    ...     "channels"][0]["loudness_moves_hz"]
    10.0
    """
    sound = np.atleast_2d(np.asarray(sound, dtype=np.float64))
    channels = []
    for channel in sound:
        moves, depth = _envelope(channel, rate)
        channels.append({"strongest_hz": _strongest(channel, rate),
                         "loudness_moves_hz": moves,
                         "loudness_depth": depth})
    return {
        "seconds": round(sound.shape[1] / rate, 6),
        "sample_rate": int(rate),
        "peak_dbfs": _db(np.max(np.abs(sound))),
        "rms_dbfs": _db(np.sqrt(np.mean(sound ** 2))),
        "channels": channels,
    }


def _number(value: Any, name: str, low: float | None = None,
            high: float | None = None, positive: bool = False) -> float:
    """`value` as a float, refused unless it is a finite number in range."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, not {value!r}")
    value = float(value)
    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite, not {value}")
    if positive and value <= 0:
        raise ValueError(f"{name} must be more than 0, not {value}")
    if low is not None and value < low:
        raise ValueError(f"{name} must be at least {low}, not {value}")
    if high is not None and value > high:
        raise ValueError(f"{name} must be at most {high}, not {value}")
    return value


def _band(band: Any, rate: int) -> tuple[float, float]:
    """A noise's band as its two edges in hertz, an open edge filled in."""
    if not isinstance(band, (list, tuple)) or len(band) != 2:
        raise ValueError(f"band is two edges in hertz, the low one first, "
                         f"not {band!r}")
    nyquist = rate / 2
    low = 0.0 if band[0] is None else _number(band[0], "band's low edge",
                                              low=0)
    high = nyquist if band[1] is None else _number(
        band[1], "band's high edge", positive=True)
    # Said in these words, not as a bare bound: an agent that asked for
    # 20 kHz at 32 kHz should learn why, not only that it may not.
    for edge in (low, high):
        if edge > nyquist:
            raise ValueError(
                f"the band's edge at {edge:g} Hz is above the Nyquist "
                f"frequency, {nyquist:g} Hz at {rate} Hz, so nothing there "
                f"can be rendered")
    if low >= high:
        raise ValueError(f"the band's low edge, {low:g} Hz, must be below "
                         f"its high edge, {high:g} Hz")
    return low, high


def _stimulus(technique: str) -> Callable[..., NDArray[np.float64]]:
    """The package's routine for an SSTIM technique's name."""
    if technique not in STIMULI:
        raise ValueError(f"no stimulus named {technique!r}; the seven are "
                         f"{', '.join(STIMULI)}")
    import music

    return getattr(music, technique)


def _arguments(technique: str, parameters: Any) -> dict[str, Any]:
    """A stimulus's parameters, checked against what its routine takes."""
    accepted = [name for name in inspect.signature(
        _stimulus(technique)).parameters if name not in _SET_BY_TOOL]
    if parameters is not None and not isinstance(parameters, dict):
        raise ValueError(f"the parameters of {technique} are an object of "
                         f"names and values, not {parameters!r}")
    checked: dict[str, Any] = {}
    for name, value in (parameters or {}).items():
        if name not in accepted:
            raise ValueError(f"{technique} has no parameter {name!r}; it "
                             f"takes {', '.join(accepted)}")
        if isinstance(value, str) and name == "noise_type":
            checked[name] = value
        else:
            # An integer stays one: a seed must be.
            number = _number(value, name)
            checked[name] = value if isinstance(value, int) else number
    return checked


class Tools:
    """The server's tools, each writing into one folder.

    Each tool is a method, so that the folder is the server's to choose
    rather than the agent's: a tool writes nowhere else.

    Parameters
    ----------
    out : str or Path, optional
        The folder to write into. Without it, ``MUSIC_MCP_OUT`` names
        it, or else :data:`DEFAULT_FOLDER` in the working directory. It
        is made when a tool first writes.

    Examples
    --------
    >>> tools = Tools("renders")
    >>> found = tools.render_notes([{"freq": 440, "duration": 0.5}])
    >>> found["file"].endswith(".wav"), found["channels"][0]["strongest_hz"]
    (True, 440.0)
    """

    def __init__(self, out: str | Path | None = None) -> None:
        self.out = Path(out or os.environ.get("MUSIC_MCP_OUT")
                        or DEFAULT_FOLDER).resolve()

    def _rate(self, sample_rate: Any) -> int:
        """The rate asked for, or the package's default."""
        import music

        if sample_rate is None:
            return music.get_sample_rate()
        rate = _number(sample_rate, "sample_rate", low=8000, high=384000)
        if rate != int(rate):
            raise ValueError(f"sample_rate must be a whole number of "
                             f"hertz, not {rate}")
        return int(rate)

    def _written(self, kind: str, request: Sequence[Any],
                 sound: NDArray[np.float64], rate: int,
                 extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Level `sound`, write it as `kind` named for `request`, and say
        where and what it is."""
        if sound.shape[-1] > MAX_SECONDS * rate:
            raise ValueError(f"the sound would last "
                             f"{sound.shape[-1] / rate:g} s; a tool "
                             f"renders at most {MAX_SECONDS:g} s")
        import soundfile

        sound = level(sound)
        # A request is what an agent sent, so JSON can always carry it.
        digest = hashlib.sha256(json.dumps(
            request, sort_keys=True).encode()).hexdigest()
        self.out.mkdir(parents=True, exist_ok=True)
        path = self.out / f"{kind}-{digest[:12]}.wav"
        soundfile.write(str(path), sound.T, rate, subtype="PCM_16")
        return {"file": str(path), **measure(sound, rate), **(extra or {})}

    def _describe(self, path: str | Path, source: Any, base: str | None,
                  **options: Any) -> str:
        """Write `source` as an SSTIM description beside `path`."""
        try:
            from music.stimulation.sstim import to_sstim_graph
        except ImportError as error:
            raise ValueError("describing a stimulus in SSTIM needs "
                             "pip install 'music[sstim]'") from error
        turtle = Path(path).with_suffix(".ttl")
        to_sstim_graph(source, base=base, **options).serialize(str(turtle))
        return str(turtle)

    def render_notes(self, notes: list[dict[str, float]],
                     waveform: str = "sine",
                     sample_rate: int | None = None) -> dict[str, Any]:
        """Render notes, a melody or chords, to a WAV file.

        Each note is an object with ``freq`` (hertz) and ``duration``
        (seconds), and optionally ``start`` (seconds from the beginning;
        by default right after the note before), ``vibrato_freq``
        (hertz) with ``vibrato_semitones`` (each way), and ``gain_db``
        (at most 0: the file is levelled as a whole, so a gain sets a
        note against the others). Notes that overlap sound together, so
        a chord is notes with one start. Each is shaped by an envelope --
        20 ms in, 50 ms out -- so that notes join without clicks.

        Parameters
        ----------
        notes : list of dict
            The notes, as above.
        waveform : str
            ``"sine"``, ``"triangle"``, ``"square"`` or ``"sawtooth"``.
            A note at one pitch has none of its partials above the
            Nyquist frequency; a note with a vibrato is read from the
            waveform's table, as MASS reads it, so a rich waveform high
            up folds some back.
        sample_rate : int, optional
            In hertz; 44,100 unless given.

        Returns
        -------
        dict
            The file's path and what was measured in it.

        Raises
        ------
        ValueError
            If there are no notes, or more than :data:`MAX_EVENTS`, or a
            note is missing its frequency or duration, has a key no note
            has, or a value out of range.
        """
        import music

        if waveform not in music.WAVEFORMS:
            raise ValueError(f"no waveform {waveform!r}; there are "
                             f"{', '.join(music.WAVEFORMS)}")
        if not notes or len(notes) > MAX_EVENTS:
            raise ValueError(f"give between 1 and {MAX_EVENTS} notes")
        rate = self._rate(sample_rate)
        keys = {"freq", "duration", "start", "vibrato_freq",
                "vibrato_semitones", "gain_db"}
        placed, end = [], 0.0
        for index, given in enumerate(notes):
            if not isinstance(given, dict):
                raise ValueError(f"note {index} is {given!r}; a note is an "
                                 f"object with a freq and a duration")
            unknown = set(given) - keys
            if unknown:
                raise ValueError(f"note {index} has {sorted(unknown)}; a "
                                 f"note has {', '.join(sorted(keys))}")
            if "freq" not in given or "duration" not in given:
                raise ValueError(f"note {index} needs a freq and a duration")
            freq = _number(given["freq"], "freq", positive=True,
                           high=rate / 2)
            duration = _number(given["duration"], "duration", positive=True,
                               high=MAX_SECONDS)
            start = _number(given.get("start", end), "start", low=0)
            vibrato = _number(given.get("vibrato_freq", 0), "vibrato_freq",
                              low=0)
            depth = _number(given.get("vibrato_semitones", 0),
                            "vibrato_semitones", low=0, high=12)
            gain = _number(given.get("gain_db", 0), "gain_db", high=0)
            if vibrato and depth:
                sound = music.note_with_vibrato(
                    freq, duration, vibrato_freq=vibrato,
                    max_pitch_dev=depth, sample_rate=rate,
                    waveform_table=music.waveform_table(waveform))
            else:
                sound = music.bandlimited_note(freq, duration,
                                               waveform=waveform,
                                               sample_rate=rate)
            sound = music.adsr(sonic_vector=sound, attack_ms=20, decay_ms=0,
                               sustain_level=0, release_ms=50,
                               sample_rate=rate)
            placed.append((round(start * rate), sound * 10 ** (gain / 20)))
            end = start + duration
        length = max(at + len(sound) for at, sound in placed)
        if length > MAX_SECONDS * rate:
            raise ValueError(f"the notes last {length / rate:g} s; a tool "
                             f"renders at most {MAX_SECONDS:g} s")
        mix = np.zeros(length)
        for at, sound in placed:
            mix[at:at + len(sound)] += sound
        return self._written("notes", [notes, waveform, rate], mix, rate)

    def render_noise(self, colour: str | float = "pink",
                     duration: float = 2.0, seed: int | None = None,
                     sample_rate: int | None = None,
                     band: tuple[float | None, float | None] | None = None
                     ) -> dict[str, Any]:
        """Render noise of a colour to a WAV file.

        Parameters
        ----------
        colour : str or float
            ``"brown"``, ``"pink"``, ``"white"``, ``"blue"``, ``"violet"``
            or ``"black"``, each a slope in decibels per octave (-6, -3,
            0, +3, +6 and -12), or a slope given as a number.
        duration : float
            In seconds.
        seed : int, optional
            The same seed draws the same noise again.
        sample_rate : int, optional
            In hertz; 44,100 unless given.
        band : pair of float or None, optional
            The lowest and the highest frequency the noise holds, in hertz,
            each kept if a component falls exactly on it; nothing outside
            them. None for an edge leaves it open, from 0 Hz or up to the
            Nyquist frequency. Without a band the noise spans 15 Hz to
            15 kHz, as :func:`music.noise` does.

        Returns
        -------
        dict
            The file's path and what was measured in it.

        Raises
        ------
        ValueError
            If the colour is not one of those, the duration is out of
            range, or the band is not two edges in order, at most the
            Nyquist frequency.
        """
        import music

        rate = self._rate(sample_rate)
        duration = _number(duration, "duration", positive=True,
                           high=MAX_SECONDS)
        if not isinstance(colour, str):
            colour = _number(colour, "colour")
        request: list[Any] = [colour, duration, seed, rate]
        edges: dict[str, Any] = {}
        if band is not None:
            low, high = _band(band, rate)
            edges = {"min_freq": low, "max_freq": high}
            # Named only when asked for, so that noise without a band keeps
            # the file name it had before there were bands.
            request.append([low, high])
        sound = music.noise(colour, duration=duration, seed=seed,
                            sample_rate=rate, **edges)
        sound = music.adsr(sonic_vector=sound, attack_ms=20, decay_ms=0,
                           sustain_level=0, release_ms=20, sample_rate=rate)
        return self._written("noise", request, sound, rate)

    def render_stimulus(self, technique: str, duration: float,
                        parameters: dict[str, float | str] | None = None,
                        sample_rate: int | None = None,
                        describe: bool = False,
                        base: str | None = None) -> dict[str, Any]:
        """Render one of the seven auditory stimuli to a WAV file.

        The techniques are named as SSTIM names them, and take these
        parameters, in hertz unless said:

        - ``binaural_beats``, stereo: ``carrier_freq`` and ``beat_freq``,
          one tone to each ear, ``beat_freq`` apart around
          ``carrier_freq``; heard as beats only through headphones.
        - ``monaural_beats``: the same two tones, in one channel.
        - ``isochronic_tones``: ``carrier_freq``, ``pulse_rate``,
          ``duty_cycle`` (the fraction of each pulse the tone is on) and
          ``ramp_duration`` (a fade at each edge, in seconds).
        - ``amplitude_modulation``: ``carrier_freq``, ``modulation_freq``
          and ``modulation_depth`` (0 to 1).
        - ``frequency_modulation``: ``carrier_freq``, ``modulation_freq``
          and ``frequency_deviation`` (the peak departure from the
          carrier).
        - ``modulated_noise``: ``noise_type`` (a colour, as
          :meth:`render_noise` takes it), ``min_freq`` and ``max_freq``
          (its band), ``modulation_freq``, ``modulation_depth`` and
          ``seed``.
        - ``spatial_motion``, stereo: ``carrier_freq``, ``motion_rate``
          (round trips a second), ``theta1`` and ``theta2`` (the
          azimuths it moves between, in degrees: 0 the right ear's side,
          180 the left), ``dist`` (the arc's radius), ``zeta`` (the
          distance between the ears) and ``air_temp`` (in Celsius); the
          lengths are in metres.

        Describing a stimulus is not a claim about what it does to a
        listener.

        Parameters
        ----------
        technique : str
            One of the seven names above.
        duration : float
            In seconds.
        parameters : dict, optional
            The technique's parameters, by name; what is left out takes
            the package's default.
        sample_rate : int, optional
            In hertz; 44,100 unless given.
        describe : bool
            Also write the stimulus as an SSTIM description, in Turtle,
            beside the WAV file. Needs the ``sstim`` extra.
        base : str, optional
            The IRI the description's names are made under; an
            ``example.org`` one, for trying things, unless given.

        Returns
        -------
        dict
            The file's path and what was measured in it, and the
            description's path as ``sstim`` when one was written.

        Raises
        ------
        ValueError
            If there is no such technique or parameter, or a value is
            out of range.
        """
        rate = self._rate(sample_rate)
        duration = _number(duration, "duration", positive=True,
                           high=MAX_SECONDS)
        arguments = _arguments(technique, parameters)
        sound = _stimulus(technique)(duration=duration, sample_rate=rate,
                                     **arguments)
        request = [technique, duration, arguments, rate]
        found = self._written("stimulus", request, sound, rate)
        if describe:
            found["sstim"] = self._describe(
                found["file"], technique, base, duration=duration,
                sample_rate=rate, **arguments)
        return found

    def render_session(self, phases: list[dict[str, Any]],
                       end_ramp: float = 0.0,
                       ramp_shape: str = "equal_power",
                       sample_rate: int | None = None,
                       describe: bool = False,
                       base: str | None = None) -> dict[str, Any]:
        """Render a protocol of stimuli, in order, crossfaded, to a WAV
        file.

        Each phase is an object with ``technique`` (one of the seven
        :meth:`render_stimulus` takes) and ``duration`` (seconds), and
        optionally ``ramp`` (the crossfade into it, in seconds), ``gain``
        (a factor), ``label`` and ``parameters`` (the technique's, by
        name). The session lasts exactly the sum of its durations.

        Parameters
        ----------
        phases : list of dict
            The phases, as above.
        end_ramp : float
            A fade out at the end, in seconds.
        ramp_shape : str
            ``"equal_power"`` or ``"linear"``.
        sample_rate : int, optional
            In hertz; 44,100 unless given.
        describe : bool
            Also write the session as SSTIM descriptions of its stimuli,
            in the order it plays them, in Turtle beside the WAV file.
            Needs the ``sstim`` extra.
        base : str, optional
            The IRI the description's names are made under; an
            ``example.org`` one, for trying things, unless given.

        Returns
        -------
        dict
            The file's path and what was measured in it, the session's
            ``phases`` as rendered, and the description's path as
            ``sstim`` when one was written.

        Raises
        ------
        ValueError
            If there are no phases, a phase lacks its technique or
            duration or has a key no phase has, or a value is out of
            range.
        """
        import music

        if not phases:
            raise ValueError("a session needs at least one phase")
        rate = self._rate(sample_rate)
        session = music.StimulationSession(
            sample_rate=rate, end_ramp=_number(end_ramp, "end_ramp", low=0),
            ramp_shape=ramp_shape)
        keys = {"technique", "duration", "ramp", "gain", "label",
                "parameters"}
        listed = []
        for index, phase in enumerate(phases):
            if not isinstance(phase, dict):
                raise ValueError(f"phase {index} is {phase!r}; a phase is an "
                                 f"object with a technique and a duration")
            unknown = set(phase) - keys
            if unknown:
                raise ValueError(f"phase {index} has {sorted(unknown)}; a "
                                 f"phase has {', '.join(sorted(keys))}")
            if "technique" not in phase or "duration" not in phase:
                raise ValueError(f"phase {index} needs a technique and a "
                                 f"duration")
            arguments = _arguments(phase["technique"],
                                   phase.get("parameters"))
            duration = _number(phase["duration"], "duration", positive=True,
                               high=MAX_SECONDS)
            session.add(_stimulus(phase["technique"]), duration=duration,
                        ramp=_number(phase.get("ramp", 0), "ramp", low=0),
                        gain=_number(phase.get("gain", 1), "gain", low=0),
                        label=str(phase.get("label", "")), **arguments)
            listed.append({"technique": phase["technique"],
                           "duration": duration, **arguments})
        if session.duration > MAX_SECONDS:
            raise ValueError(f"the session lasts {session.duration:g} s; "
                             f"a tool renders at most {MAX_SECONDS:g} s")
        request = [phases, end_ramp, ramp_shape, rate]
        found = self._written("session", request, session.render(), rate,
                              {"phases": listed})
        if describe:
            found["sstim"] = self._describe(found["file"], session, base)
        return found

    def render_sstim(self, description: str,
                     controls: dict[str, float | str] | None = None,
                     duration: float | None = None,
                     sample_rate: int | None = None) -> dict[str, Any]:
        """Render an SSTIM description, in Turtle, to a WAV file.

        A description another tool wrote is read from SSTIM's own terms;
        what they cannot say -- a sample rate, a modulation's depth, a
        frequency deviation, a seed, a geometry -- is given in
        ``controls``. When something is missing, the error says what.
        Needs the ``sstim`` extra.

        Parameters
        ----------
        description : str
            The description's Turtle, or the path of a local Turtle file.
            Never a URL.
        controls : dict, optional
            What the description cannot say, by the package's names.
        duration : float, optional
            In seconds, for a description that states none.
        sample_rate : int, optional
            In hertz; 44,100 unless given.

        Returns
        -------
        dict
            The file's path and what was measured in it.

        Raises
        ------
        ValueError
            If the description cannot be read or rendered, with what it
            still needs.
        """
        try:
            from music.stimulation.sstim import inspect_sstim, render_sstim
        except ImportError as error:
            raise ValueError("rendering SSTIM needs pip install "
                             "'music[sstim]'") from error
        rate = self._rate(sample_rate)
        if duration is not None:
            duration = _number(duration, "duration", positive=True,
                               high=MAX_SECONDS)
        try:
            sound = render_sstim(description, controls=controls,
                                 sample_rate=rate, duration=duration,
                                 max_samples=int(MAX_SECONDS * rate))
        except (ValueError, TypeError) as error:
            try:
                found = inspect_sstim(description)
            except (ValueError, TypeError):
                raise ValueError(str(error)) from error
            needs = ", ".join(found.needs) or "nothing more"
            raise ValueError(f"{error} (a {found.kind}, rendered as "
                             f"{found.generator or 'nothing known'}; it "
                             f"needs {needs})") from error
        request = [description, controls, duration, rate]
        return self._written("sstim", request, sound, rate)

    def sing(self, text: str, notes: list[int], durations: list[float],
             meter: str = "4/4", unit: str = "1/4", tempo: float = 120,
             language: str = "en",
             effect: str | None = None) -> dict[str, Any]:
        """Sing a lyric to a melody, and write it to a WAV file.

        Syllables are joined by hyphens and words parted by spaces; an
        underscore after a syllable holds it over one note more. Each
        note is a pitch in semitones above middle C, and each duration
        is in units of ``unit`` at ``tempo`` units a minute, as ABC
        notation writes them. Needs espeak-ng and the ``singing`` extra.

        Parameters
        ----------
        text : str
            The lyric, a syllable a note, as above.
        notes : list of int
            Whole semitones above middle C, a note a syllable.
        durations : list of float
            Each note's length in units.
        meter : str
            Such as ``"3/4"``; its strong beats are sung louder.
        unit : str
            The unit of the durations, such as ``"1/8"``.
        tempo : float
            Units a minute.
        language : str
            Any language espeak speaks, by its code: ``"en"``, ``"fr"``,
            ``"de"``, ``"it"``...
        effect : str, optional
            ``"tremolo"``, ``"melt"`` or ``"flite"``.

        Returns
        -------
        dict
            The file's path and what was measured in it.

        Raises
        ------
        ValueError
            If espeak-ng or Praat is missing, or the score is not one
            the singer can sing.
        """
        import music
        from music.singing import psola

        lacking = psola.missing_requirements(effect)
        if lacking:
            raise ValueError(f"singing needs {' and '.join(lacking)}: "
                             f"espeak-ng from the system's packages, and "
                             f"pip install 'music[singing]'")
        sound = music.sing(text=text, notes=tuple(notes),
                           durs=tuple(durations), M=meter, L=unit,
                           Q=_number(tempo, "tempo", positive=True),
                           lang=language, effect=effect)
        request = [text, notes, durations, meter, unit, tempo, language,
                   effect]
        return self._written("sing", request, sound, music.get_sample_rate())

    def sonify(self, values: list[float], seconds_per_value: float = 0.1,
               reference_value: float | None = None,
               reference_hz: float = 440.0,
               semitones_per_unit: float | None = None,
               scale: str | None = None,
               sample_rate: int | None = None) -> dict[str, Any]:
        """Turn a series of numbers into a melody, a note a value, and
        write it to a WAV file.

        A value becomes a pitch: ``reference_value`` sounds at
        ``reference_hz``, and every unit away from it moves the pitch by
        ``semitones_per_unit``, so equal differences are heard as equal
        intervals. The answer states the mapping used, so the sound can
        be read back. Moving each note to a ``scale`` sounds more like
        music and is less like the data, by an amount the answer gives.

        Parameters
        ----------
        values : list of float
            The series, in order.
        seconds_per_value : float
            Each note's length, at least 0.05.
        reference_value : float, optional
            The value heard at ``reference_hz``; the series' mean unless
            given.
        reference_hz : float
            In hertz.
        semitones_per_unit : float, optional
            Unless given, the value furthest from the reference lies an
            octave from it.
        scale : str, optional
            A scale's name, as :func:`music.scale` takes it.
        sample_rate : int, optional
            In hertz; 44,100 unless given.

        Returns
        -------
        dict
            The file's path and what was measured in it, the ``mapping``
            used, and with a scale the largest move it made, in
            semitones.

        Raises
        ------
        ValueError
            If there are no values or too many, one is not a finite
            number, or the mapping puts a note out of hearing.
        """
        import music

        if not values or len(values) > MAX_EVENTS:
            raise ValueError(f"give between 1 and {MAX_EVENTS} values")
        series = np.array([_number(value, "a value") for value in values])
        rate = self._rate(sample_rate)
        step = _number(seconds_per_value, "seconds_per_value", low=0.05,
                       high=MAX_SECONDS)
        if len(series) * step > MAX_SECONDS:
            raise ValueError(f"the melody would last {len(series) * step:g}"
                             f" s; a tool renders at most {MAX_SECONDS:g} s")
        reference = (float(np.mean(series)) if reference_value is None else
                     _number(reference_value, "reference_value"))
        tonic = _number(reference_hz, "reference_hz", positive=True)
        if semitones_per_unit is None:
            furthest = float(np.max(np.abs(series - reference)))
            semitones_per_unit = 12 / furthest if furthest else 0.0
        per_unit = _number(semitones_per_unit, "semitones_per_unit")
        semitones = per_unit * (series - reference)
        mapping: dict[str, Any] = {
            "reference_value": reference, "reference_hz": tonic,
            "semitones_per_unit": per_unit, "seconds_per_value": step}
        extra: dict[str, Any] = {"mapping": mapping}
        if scale is not None:
            degrees = np.array(music.scale(scale))
            octave = np.floor(semitones / 12)
            within = semitones - 12 * octave
            candidates = np.concatenate([degrees, [12]])
            nearest = candidates[np.argmin(
                np.abs(within[:, None] - candidates[None, :]), axis=1)]
            moved = 12 * octave + nearest
            extra["largest_move_semitones"] = round(
                float(np.max(np.abs(moved - semitones))), 3)
            mapping["scale"] = scale
            semitones = moved
        freqs = tonic * 2 ** (semitones / 12)
        # A note at the Nyquist frequency is silent, so it is refused too.
        if freqs.min() < 20 or freqs.max() >= rate / 2:
            raise ValueError(f"the mapping puts notes from "
                             f"{freqs.min():g} to {freqs.max():g} Hz; "
                             f"keep them from 20 Hz to below {rate / 2:g} Hz")
        mapping["lowest_hz"] = round(float(freqs.min()), 3)
        mapping["highest_hz"] = round(float(freqs.max()), 3)
        # The triangle the sonification example plays, without the
        # partials a table read would fold back above a few kilohertz.
        sound = music.horizontal_stack(*[music.adsr(
            sonic_vector=music.bandlimited_note(
                freq, duration=step, waveform="triangle", sample_rate=rate),
            attack_ms=10, decay_ms=0, sustain_level=0, release_ms=20,
            sample_rate=rate) for freq in freqs])
        request = [values, step, reference, tonic, per_unit, scale, rate]
        return self._written("sonify", request, sound, rate, extra)

    def music_theory(self, kind: str = "scale", name: str | None = None,
                     tonic_hz: float = 440.0) -> dict[str, Any]:
        """The semitones and frequencies of a scale or a chord.

        Writes nothing. Without a name, it lists the names there are.

        Parameters
        ----------
        kind : str
            ``"scale"`` or ``"chord"``.
        name : str, optional
            Such as ``"dorian"`` or ``"minor seventh"``.
        tonic_hz : float
            The frequency of the scale's tonic or the chord's root.

        Returns
        -------
        dict
            The ``names`` there are, or the ``semitones`` from the tonic
            and their ``frequencies`` in hertz.

        Raises
        ------
        ValueError
            If the kind or the name is not one there is.
        """
        import music

        tables = {"scale": (music.SCALES, music.scale),
                  "chord": (music.CHORDS, music.chord)}
        if kind not in tables:
            raise ValueError(f"kind is 'scale' or 'chord', not {kind!r}")
        names, build = tables[kind]
        if name is None:
            return {"kind": kind, "names": sorted(names)}
        if name not in names:
            raise ValueError(f"no {kind} named {name!r}; there are "
                             f"{', '.join(sorted(names))}")
        semitones = build(name)
        tonic = _number(tonic_hz, "tonic_hz", positive=True)
        return {"kind": kind, "name": name, "semitones": list(semitones),
                "frequencies": [round(freq, 4) for freq in
                                music.pitch_to_freq(tonic, semitones)]}

    def measure_audio(self, path: str,
                      asked: dict[str, float | str] | None = None
                      ) -> dict[str, Any]:
        """Measure a sound file: its length, level, each channel's
        strongest frequency, and how its loudness moves. Given what was
        asked for, say whether the file is that, whatever wrote it.

        Reads the file; writes nothing.

        Parameters
        ----------
        path : str
            A local sound file, of a format libsndfile reads.
        asked : dict, optional
            What the sound should be, by any of these names: seconds,
            rms_dbfs, peak_dbfs, tone_hz, tone_left_hz, tone_right_hz,
            swells_hz and swells_percent (an amplitude modulation's rate
            and depth), left_louder_db, right_later_us (the right ear's
            delay), silence_before_ms, silence_after_ms, sample_rate,
            channels, parts, and ears (identical, different, one silent or
            opposite in sign).

        Returns
        -------
        dict
            What was measured, as every other tool answers, and ``asked``
            if anything was: ``as asked``, or what differs, after the usual
            mistake it looks like, such as swapped ears.

        Raises
        ------
        ValueError
            If the file cannot be read, has more than two channels, or
            lasts longer than :data:`MAX_SECONDS`; and, where something was
            asked, if a name is none of those, or the file is silent or
            longer than two minutes.
        """
        import soundfile

        try:
            info = soundfile.info(path)
        except RuntimeError as error:   # libsndfile's, whatever the cause
            raise ValueError(f"cannot read {path}: {error}") from error
        if info.channels > 2:
            raise ValueError(f"{path} has {info.channels} channels; this "
                             f"measures one or two")
        if info.frames > MAX_SECONDS * info.samplerate:
            raise ValueError(f"{path} lasts {info.duration:g} s; this "
                             f"measures at most {MAX_SECONDS:g} s")
        sound, rate = soundfile.read(path)
        answer = {"file": str(Path(path).resolve()),
                  **measure(sound.T, rate)}
        if asked:
            from . import check
            answer["asked"] = check.compare(
                check.check(Path(path)), check.asked_for(asked))
        return answer

    #: The tools a server offers, and whether each only reads.
    OFFERED = {"render_notes": False, "render_noise": False,
               "render_stimulus": False, "render_session": False,
               "render_sstim": False, "sing": False, "sonify": False,
               "music_theory": True, "measure_audio": True}


def _anticipated(method: Callable[..., Any], error_type: type[Exception]
                 ) -> Callable[..., Any]:
    """`method`, with what it refuses raised as `error_type`.

    The SDK shows an agent the message of a ``ToolError`` and hides any
    other exception's, as a crash; a refusal is not one, and its message
    is what the agent needs to ask again.
    """
    @functools.wraps(method)
    def call(*args: Any, **kwargs: Any) -> Any:
        try:
            return method(*args, **kwargs)
        except (ValueError, TypeError, RuntimeError) as error:
            raise error_type(str(error)) from error

    return call


def server(out: str | Path | None = None) -> Any:
    """The MCP server, with every tool of :class:`Tools`.

    Parameters
    ----------
    out : str or Path, optional
        The folder the tools write into, as :class:`Tools` takes it.

    Returns
    -------
    mcp.server.mcpserver.MCPServer
        Ready to run; :func:`main` runs it over standard input and
        output.

    Raises
    ------
    ImportError
        If the ``mcp`` extra is not installed.
    """
    try:
        from mcp.server.mcpserver import MCPServer
        from mcp.server.mcpserver.exceptions import ToolError
        from mcp.types import ToolAnnotations
    except ImportError as error:
        raise ImportError("the MCP server needs pip install "
                          "'music[mcp]'") from error
    import music

    tools = Tools(out)
    app = MCPServer(name="music", title="music: sound synthesis",
                    instructions=INSTRUCTIONS, version=music.__version__,
                    website_url="https://ttm.github.io/music/agents.html")
    for name, reads_only in Tools.OFFERED.items():
        method = getattr(tools, name)
        # Named as the method is, which the wrapper keeps.
        app.add_tool(
            _anticipated(method, ToolError),
            description=inspect.getdoc(method),
            annotations=ToolAnnotations(
                read_only_hint=reads_only, destructive_hint=False,
                idempotent_hint=True, open_world_hint=False))
    return app


def main(argv: Sequence[str] | None = None) -> None:
    """Run the server over standard input and output.

    Parameters
    ----------
    argv : list of str, optional
        The command line's arguments, as ``sys.argv[1:]`` holds them.
    """
    import music

    parser = argparse.ArgumentParser(
        prog="music-mcp", description=__doc__.split("\n")[0])
    parser.add_argument("--out", help="the folder renders are written to "
                        f"(default: $MUSIC_MCP_OUT, or ./{DEFAULT_FOLDER})")
    parser.add_argument("--version", action="version",
                        version=f"music-mcp {music.__version__}")
    # Without arguments, argparse reads the command line's.
    options = parser.parse_args(argv)
    server(options.out).run()


if __name__ == "__main__":
    main()
