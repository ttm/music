"""Utilities for reading and writing WAV files."""

import pathlib
from typing import Any, Callable, Iterator, Literal, Sequence, overload

import numpy as np
import soundfile as sf
from numpy.typing import ArrayLike, NDArray
from .._deprecation import alias, renamed_arguments
from .._warn import warn
from .._rate import get_sample_rate, resolve_rate
from ..utils import _two_channels
from .functions import _scaled, normalize_mono, normalize_stereo
from .filters.adsr import adsr, adsr_stereo

#: The encoding written for each container and bit depth. The two do not
#: offer the same depths, and they disagree about 8-bit: WAV stores it
#: unsigned with a midpoint offset, as the RIFF spec requires, while FLAC
#: stores it signed. libsndfile applies whichever the subtype names, so
#: nothing here has to. FLAC has no 32-bit form at all.
FORMAT_SUBTYPES: dict[str, dict[int, str]] = {
    "WAV": {8: "PCM_U8", 16: "PCM_16", 24: "PCM_24", 32: "PCM_32"},
    "FLAC": {8: "PCM_S8", 16: "PCM_16", 24: "PCM_24"},
}

#: The file extensions understood, mapped to their container.
FORMATS: dict[str, str] = {".wav": "WAV", ".flac": "FLAC"}

#: WAV encodings by bit depth. The name predates FLAC support and is kept
#: bound so existing callers work; :data:`FORMAT_SUBTYPES` is the general
#: form.
BIT_DEPTHS: dict[int, str] = FORMAT_SUBTYPES["WAV"]

#: Encodings :func:`read_audio` understands: every depth either container
#: can hold, plus float files, which declare no full scale of their own.
READABLE_SUBTYPES = frozenset(
    subtype
    for depths in FORMAT_SUBTYPES.values()
    for subtype in depths.values()
) | {"FLOAT", "DOUBLE"}


#: The most samples a sound rendered in parts has in one of them: 24
#: seconds at 44.1 kHz, and 16 MB in stereo.
_PART_SAMPLES = 2 ** 20


def _audio_format(filename: str) -> str:
    """The container to write `filename` in, from its extension."""
    suffix = pathlib.Path(str(filename)).suffix.lower()
    try:
        return FORMATS[suffix]
    except KeyError:
        allowed = ", ".join(sorted(FORMATS))
        raise ValueError(
            f"unsupported audio file extension {suffix!r}; "
            f"this package writes {allowed}"
        ) from None


def _subtype(bit_depth: int, audio_format: str = "WAV") -> str:
    """The encoding for `bit_depth` in `audio_format`, or raise ValueError."""
    depths = FORMAT_SUBTYPES[audio_format]
    try:
        return depths[bit_depth]
    except KeyError:
        allowed = ", ".join(str(b) for b in depths)
        raise ValueError(
            f"bit_depth values allowed for {audio_format} are only "
            f"{allowed}; got {bit_depth}"
        ) from None


def _wav_subtype(bit_depth: int) -> str:
    """The WAV encoding for ``bit_depth``. The name predates FLAC."""
    return _subtype(bit_depth, "WAV")


def _fade_pair(fades: Sequence[int] | int) -> tuple[int, int]:
    """Resolve ``fades_ms`` to (fade in, fade out) durations in milliseconds.

    A scalar applies the same duration to both ends.  np.ndim is used rather
    than isinstance because numpy integer scalars do not subclass int.

    One value in a sequence failed as an ``IndexError``, a third was
    ignored, and a negative one was refused by :func:`adsr` in words about
    an ``attack_ms`` the caller never gave, so they are refused here.
    """
    pair: tuple[Any, ...] = ((fades, fades) if np.ndim(fades) == 0
                             else tuple(fades))  # type: ignore[arg-type]
    if len(pair) != 2 or min(pair) < 0:
        raise ValueError(
            f"fades_ms is milliseconds of fade, one value for both ends or "
            f"two, the fade in and the fade out, and none negative; got "
            f"{fades!r}")
    return int(pair[0]), int(pair[1])


def _refuse_no_number(samples: ArrayLike) -> None:
    """Refuse NaN and infinity, which no integer encoding holds."""
    if not np.isfinite(samples).all():
        raise ValueError(
            "sonic_vector contains NaN or infinity, which cannot be written "
            "as PCM samples"
        )


def _quantize(samples: NDArray[np.float64], bit_depth: int) -> NDArray[Any]:
    """Quantize samples in [-1, 1] to the integer encoding of a WAV file."""
    _wav_subtype(bit_depth)
    samples = np.asarray(samples, dtype=np.float64)
    _refuse_no_number(samples)
    # Scale by 2 ** (bit_depth - 1), matching the divisor read_audio uses,
    # so that writing and reading back is unity gain. Only a sample at
    # exactly +1.0 needs the clip, the positive range being one value
    # shorter.
    #
    # This previously scaled by 2 ** (bit_depth - 1) - 1 while the reader
    # divided by 2 ** (bit_depth - 1), costing a round trip ~1.5 quantisation
    # steps instead of the half step quantising costs. Fixing the mismatch
    # means files written since 1.1.0 differ from older ones by one LSB of
    # gain; its entry in CHANGELOG.md says so. The unity-gain property is
    # pinned by tests/test_fidelity.py.
    full_scale = 2 ** (bit_depth - 1)
    scaled = np.clip(np.round(samples * full_scale), -full_scale,
                     full_scale - 1)
    # libsndfile takes samples in the next integer width up and keeps the
    # high bits, so a sample narrower than its container is shifted into
    # place -- 8-bit into an int16, 24-bit into an int32. It adds the
    # unsigned midpoint 8-bit WAV needs on the way out. Exact both ways.
    if bit_depth in (8, 24):
        scaled = scaled * 256
    return scaled.astype(np.int16 if bit_depth <= 16 else np.int32)


def _as_given(samples: ArrayLike) -> NDArray[np.float64]:
    """The samples a writer told not to normalize puts in the file.

    Refused rather than clipped when they reach past full scale: a file
    clipped quietly is the level problem ``normalize=False`` exists to
    avoid, moved somewhere harder to hear.
    """
    result = np.array(samples, dtype=np.float64)
    if result.size == 0:
        raise ValueError(
            "there is nothing here to write: the sonic vector is empty. A "
            "zero duration renders zero samples throughout this package, "
            "so an empty array reaching a file means a duration computed "
            "as zero somewhere upstream.")
    _refuse_past_full_scale(float(np.max(np.abs(result))))
    return result


def _refuse_past_full_scale(peak: float) -> None:
    """Refuse a sound to be written as it is whose peak no file holds."""
    # An infinite peak is no level to scale down; it is refused with NaN,
    # as no sample at all, when the samples are quantized. It was told to
    # scale itself into [-1, 1].
    if 1 < peak < np.inf:
        raise ValueError(
            f"the sound reaches {peak:g}, past the full scale of 1 a file "
            f"can hold, and normalize=False writes it as it is: scale it "
            f"into [-1, 1] first, or let the writer normalize it")


def _middle(start: int, stop: int) -> int:
    """Where a sound too long for one part is cut in two.

    It is where numpy cuts one to sum it, in halves, at a multiple of
    eight samples from the start. So the sums of the parts, added up as
    they were cut, are the sum of the whole to the last bit, and with it
    the mean that normalizing takes out of every sample. NumPy before 2.3
    sets the first sample apart and halves the rest, and there the two
    means can differ in their last digit.
    """
    half = (stop - start) // 2
    return start + half - half % 8


def _parts(start: int, stop: int) -> Iterator[tuple[int, int]]:
    """The parts from `start` up to `stop`, in order."""
    if stop - start <= _PART_SAMPLES:
        yield start, stop
    else:
        middle = _middle(start, stop)
        yield from _parts(start, middle)
        yield from _parts(middle, stop)


def _measured(render: Callable[[int, int], NDArray[np.float64]],
              start: int, stop: int) -> tuple[NDArray[np.float64], ...]:
    """The sum, the lowest and the highest sample of each channel."""
    if stop - start <= _PART_SAMPLES:
        part = np.atleast_2d(render(start, stop))
        return part.sum(axis=1), part.min(axis=1), part.max(axis=1)
    middle = _middle(start, stop)
    before = _measured(render, start, middle)
    after = _measured(render, middle, stop)
    return (before[0] + after[0], np.minimum(before[1], after[1]),
            np.maximum(before[2], after[2]))


def _write_in_parts(render: Callable[[int, int], NDArray[np.float64]],
                    count: int, filename: str, sample_rate: int,
                    bit_depth: int, normalize: bool) -> None:
    """Write `count` samples as :func:`write_audio` does, never held whole.

    ``render(start, stop)`` gives any run of them, ``(nsamples,)`` or
    ``(2, nsamples)``, and gives the same again when asked again: the sound
    is rendered once to measure it and once to write it, since what
    normalizes a sample, or refuses the sound, is the whole of it. Nothing
    is written until it has been measured, so a sound that is refused
    leaves alone whatever the file held.
    """
    audio_format = _audio_format(filename)
    subtype = _subtype(bit_depth, audio_format)
    total, low, high = _measured(render, 0, count)
    offset, peak = np.zeros_like(total), 1.0
    if not normalize:
        _refuse_past_full_scale(float(max(high.max(), -low.min())))
    else:
        # As normalize_mono and normalize_stereo do it: each channel's own
        # mean, one scale for both, and silence for a constant.
        offset = total / count
        peak = (0.0 if high.max() == low.min() else
                float(max((high - offset).max(), -(low - offset).min())))
    _refuse_no_number([low, high, offset])
    with sf.SoundFile(str(filename), "w", samplerate=sample_rate,
                      channels=len(total), format=audio_format,
                      subtype=subtype) as file:
        for start, stop in _parts(0, count):
            part = np.atleast_2d(render(start, stop))
            if normalize:
                part = _scaled(part - offset[:, np.newaxis], peak)
            file.write(_quantize(part, bit_depth).T)


def _one_channel(sonic_vector: ArrayLike) -> NDArray[Any]:
    """The channel the mono writer writes: a mono sound, or the one row
    of a sound written ``(1, nsamples)``.

    soundfile reads an array's second axis as its channels, so a stereo
    sound given to the mono writer was written as a file two frames
    long, a channel for each sample, and nothing said so; one longer
    than the 1,024 channels libsndfile allows failed as a "Format not
    recognised". The samples are left in their own type: what
    normalizes them, or writes them as they are, makes its own copy in
    float64.
    """
    samples = np.asarray(sonic_vector)
    if samples.ndim == 2 and samples.shape[0] == 1:
        return samples[0]
    if samples.ndim != 1:
        raise ValueError(
            f"write_wav_mono writes one channel; got an array of shape "
            f"{samples.shape}. write_wav_stereo writes two, and "
            f"write_audio chooses by the array")
    return samples


@overload
def read_audio(filename: str,
               return_sample_rate: Literal[False] = False
               ) -> NDArray[np.float64]: ...
@overload
def read_audio(filename: str, return_sample_rate: Literal[True]
               ) -> tuple[NDArray[np.float64], int]: ...
def read_audio(filename, return_sample_rate=False):
    """Read an audio file and return an array of its values.

    Parameters
    ----------
    filename : string
        The path to read. WAV and FLAC are understood; the container is
        whatever the file says it is, not what the extension claims.
    return_sample_rate : boolean
        Return the file's sample rate as well, as ``(samples, rate)``.

    Returns
    -------
    NDArray
        The samples in [-1, 1], mono as ``(nsamples,)`` and stereo as
        ``(2, nsamples)``. Integer PCM is divided by its own full scale;
        a float WAV declares none, so it is scaled by its own peak.
    int
        The file's sample rate, only with ``return_sample_rate=True``.

    Raises
    ------
    ValueError
        If the file's encoding is one this package cannot normalize --
        anything outside ``READABLE_SUBTYPES``. libsndfile will decode
        ADPCM and companded formats happily, but they have no full scale
        the normalization is defined against, so being decodable is not
        the same as being supported.

    Warns
    -----
    UserWarning
        If the file's rate is not :func:`music.get_sample_rate`'s and was
        not asked for. Every routine that is not told otherwise works at
        that rate, so a 48 kHz file read without its rate and written back
        came out at 44.1 kHz, a semitone and a half flat and 9 % long, and
        nothing said so. Ask for the rate, or set it, and the warning goes.

    See Also
    --------
    write_audio : writes a file in the format its name's ending gives.
    set_sample_rate : the rate every routine works at by default.
    play_audio : plays a sound rather than reading one.

    Examples
    --------
    >>> write_audio(note(freq=440, duration=0.5), "tone.flac")
    >>> read_audio("tone.flac").shape      # any format libsndfile reads
    (22050,)
    >>> samples, rate = read_audio("tone.flac", return_sample_rate=True)
    >>> rate
    44100
    """
    with sf.SoundFile(str(filename)) as handle:
        subtype = handle.subtype
        if subtype not in READABLE_SUBTYPES:
            # Whatever the container: this said WAV of a FLAC or an Ogg.
            raise ValueError(
                f"unsupported {handle.format} encoding: {filename} is "
                f"{subtype}, which has no full scale to read it against; "
                f"this reads {', '.join(sorted(READABLE_SUBTYPES))}")
        # libsndfile divides an integer sample by its own full scale on the
        # way to float, which is the normalization this function used to do
        # by hand, and it does it for 24-bit too.
        data = handle.read(dtype="float64")
        sample_rate = int(handle.samplerate)

    if subtype in ("FLOAT", "DOUBLE"):
        # A float WAV declares no full scale, so it is scaled by its own
        # peak instead. An all-zero file has no peak to scale by.
        peak = float(np.max(np.abs(data))) if data.size else 0.0
        data = data / peak if peak else data

    samples = np.ascontiguousarray(data.T) if data.ndim == 2 else data
    if return_sample_rate:
        return samples, sample_rate
    if sample_rate != get_sample_rate():
        warn(
            f"{filename} is at {sample_rate} Hz, and routines not told "
            f"otherwise work at {get_sample_rate()} Hz, so this sound would "
            f"come back at the wrong pitch and length: read it with "
            f"return_sample_rate=True, or set_sample_rate({sample_rate})")
    return samples


def write_wav_mono(
    sonic_vector: ArrayLike | None = None,
    filename: str = "asound.wav",
    sample_rate: int | None = None,
    fades_ms: Sequence[int] | int = 0,
    bit_depth: int = 16,
    remove_bias: bool = True,
    normalize: bool = True,
    **renamed: Any,
) -> None:
    """Write a mono sound to a WAV or FLAC file.

    To hear a sound without writing it, :func:`play_audio` plays it.

    Parameters
    ----------
    sonic_vector : array_like, optional
        The PCM samples to be written: ``(nsamples,)``, or a single row,
        ``(1, nsamples)``. Unless ``normalize`` is False they are
        normalized by normalize_mono(sonic_vector) to have samples between
        -1 and 1. Defaults to about two seconds of uniform noise.
    filename : string
        The path to write. ``.wav`` and ``.flac`` are understood.
    sample_rate : scalar or None
        The sample frequency. None, the default, is the rate
        :func:`music.get_sample_rate` returns.
    fades_ms : iterable or scalar
        Milliseconds of fade in and fade out (to avoid clicks), either as a
        pair or as a single value applied to both ends.
    bit_depth : integer
        The number of bits in each sample of the final file: 8, 16, 24 or
        32 for WAV, and 8, 16 or 24 for FLAC, which has no 32-bit form.
        Any other value raises ValueError.
    remove_bias : boolean
        Whether to remove or not the bias (or offset). Part of
        normalizing, so it has no effect when ``normalize`` is False.
    normalize : boolean
        Normalize to full scale, as by default, or write the samples as
        they are. Normalizing makes every file peak at full scale, so a
        piece written a phrase to a file loses its dynamics; False keeps
        them, and refuses a sound reaching past [-1, 1].
    **renamed
        ``fades``, the name ``fades_ms`` had before it said its unit.
        Still accepted, with a :class:`DeprecationWarning`.

    Raises
    ------
    ValueError
        If the extension or bit depth is not one this package writes, the
        sound is empty or has more than one channel, or, with
        ``normalize=False``, it reaches past [-1, 1]; or if ``fades_ms``
        is neither one value nor two, or is negative.

    See Also
    --------
    normalize_mono : Normalizes an array to [-1,1]
    write_wav_stereo : Write a stereo file.
    write_audio : Write mono or stereo, WAV or FLAC, as the array and the
                  extension say.
    play_audio : Play a sound rather than write it.


    Examples
    --------
    >>> write_wav_mono(note(freq=440, duration=0.5), "tone.wav")
    >>> read_audio("tone.wav").shape
    (22050,)
    >>> write_wav_mono(note(), "faded.wav", fades_ms=(50, 200))  # in, out
    >>> write_wav_mono(0.1 * note(), "quiet.wav", normalize=False)
    """
    sample_rate = resolve_rate(sample_rate)
    fades_ms = renamed_arguments('write_wav_mono', renamed,
                                 fades='fades_ms').get('fades_ms', fades_ms)
    # Reject a bad depth, and a container that cannot hold it, before
    # doing the work of rendering anything.
    audio_format = _audio_format(filename)
    subtype = _subtype(bit_depth, audio_format)
    if sonic_vector is None:
        sonic_vector = np.random.uniform(-1, 1, size=100000)
    sonic_vector = _one_channel(sonic_vector)
    result = (normalize_mono(sonic_vector, remove_bias) if normalize
              else _as_given(sonic_vector))
    if np.any(fades_ms):
        f0, f1 = _fade_pair(fades_ms)
        result = adsr(attack_ms=f0, sustain_level=0, release_ms=f1,
                      sonic_vector=result, sample_rate=sample_rate)
    sf.write(str(filename), _quantize(result, bit_depth), sample_rate,
             format=audio_format, subtype=subtype)


def write_wav_stereo(
    sonic_vector: ArrayLike | None = None,
    filename: str = "asound.wav",
    sample_rate: int | None = None,
    fades_ms: Sequence[int] | int = 0,
    bit_depth: int = 16,
    remove_bias: bool = True,
    normalize_separately: bool = False,
    normalize: bool = True,
    **renamed: Any,
) -> None:
    """Write a stereo sound to a WAV or FLAC file.

    Parameters
    ----------
    sonic_vector : array_like, optional
        The PCM samples to be written, of shape ``(2, nsamples)``. A mono
        sound, or a single row, is written in both channels. Unless
        ``normalize`` is False they are normalized by
        normalize_stereo(sonic_vector) to have samples between -1 and 1
        and remove the offset. Defaults to about two seconds of uniform
        noise.
    filename : string
        The path to write. ``.wav`` and ``.flac`` are understood.
    sample_rate : scalar or None
        The sample frequency. None, the default, is the rate
        :func:`music.get_sample_rate` returns.
    fades_ms : iterable or scalar
        Milliseconds of fade in and fade out (to avoid clicks), either as a
        pair or as a single value applied to both ends.
    bit_depth : integer
        The number of bits in each sample of the final file: 8, 16, 24 or
        32 for WAV, and 8, 16 or 24 for FLAC, which has no 32-bit form.
        Any other value raises ValueError.
    remove_bias : boolean
        Whether to remove or not the bias (or offset). Part of
        normalizing, so it has no effect when ``normalize`` is False.
    normalize_separately : boolean
        Set to True if each channel should be normalized separately.
        If False (default), the arrays will be rescaled in the same proportion.
        Part of normalizing, so it has no effect when ``normalize`` is False.
    normalize : boolean
        Normalize to full scale, as by default, or write the samples as
        they are. Normalizing makes every file peak at full scale, so a
        piece written a phrase to a file loses its dynamics; False keeps
        them, and refuses a sound reaching past [-1, 1].
    **renamed
        ``fades``, the name ``fades_ms`` had before it said its unit.
        Still accepted, with a :class:`DeprecationWarning`.

    Raises
    ------
    ValueError
        If the extension or bit depth is not one this package writes, the
        sound is empty or has more than two channels, or, with
        ``normalize=False``, it reaches past [-1, 1]; or if ``fades_ms``
        is neither one value nor two, or is negative. A mono sound was
        written in two channels when it was normalized and in one when it
        was not, and more channels were all written.

    See Also
    --------
    normalize_stereo : Normalizes a stereo array to [-1,1]
    write_wav_mono : Write a mono file.
    convert_to_stereo : Fold more channels into two.


    Examples
    --------
    >>> placed = localize(note(freq=440, duration=0.5), theta=30,
    ...                   distance=1)
    >>> write_wav_stereo(placed, "placed.wav")
    >>> read_audio("placed.wav").shape[0]
    2
    """
    sample_rate = resolve_rate(sample_rate)
    fades_ms = renamed_arguments('write_wav_stereo', renamed,
                                 fades='fades_ms').get('fades_ms', fades_ms)
    audio_format = _audio_format(filename)
    subtype = _subtype(bit_depth, audio_format)
    if sonic_vector is None:
        sonic_vector = np.random.uniform(-1, 1, size=(2, 100000))
    sonic_vector = _two_channels(sonic_vector, "write_wav_stereo")
    result = (normalize_stereo(sonic_vector, remove_bias,
                               normalize_separately) if normalize
              else _as_given(sonic_vector))
    if np.any(fades_ms):
        f0, f1 = _fade_pair(fades_ms)
        result = adsr_stereo(attack_ms=f0, sustain_level=0, release_ms=f1,
                             sonic_vector=result, sample_rate=sample_rate)
    sf.write(str(filename), _quantize(result, bit_depth).T, sample_rate,
             format=audio_format, subtype=subtype)


#: The name :func:`read_audio` had before it read anything but WAV. It
#: still works, and warns.
read_wav = alias(read_audio, 'read_wav')


def write_audio(
    sonic_vector: ArrayLike | None = None,
    filename: str = "asound.wav",
    sample_rate: int | None = None,
    fades_ms: Sequence[int] | int = 0,
    bit_depth: int = 16,
    remove_bias: bool = True,
    normalize: bool = True,
    **renamed: Any,
) -> None:
    """Write a sound to a file, mono or stereo, WAV or FLAC.

    The container comes from the extension and the channel count from
    the array, so a caller who has a sound and a path does not have to
    dispatch on either.

    Parameters
    ----------
    sonic_vector : array_like, optional
        The PCM samples to write: ``(nsamples,)``, or a single row
        ``(1, nsamples)``, for mono, and ``(2, nsamples)`` for stereo.
        Defaults to about two seconds of uniform noise, as the two
        writers below do.
    filename : string
        The path to write. ``.wav`` and ``.flac`` are understood.
    sample_rate : scalar or None
        The sample frequency. None, the default, is the rate
        :func:`music.get_sample_rate` returns.
    fades_ms : iterable or scalar
        Milliseconds of fade in and fade out, either as a pair or as a
        single value applied to both ends.
    bit_depth : integer
        Bits per sample: 8, 16, 24 or 32 for WAV, and 8, 16 or 24 for
        FLAC, which has no 32-bit form.
    remove_bias : boolean
        Whether to remove the bias, or offset. Part of normalizing, so it
        has no effect when ``normalize`` is False.
    normalize : boolean
        Normalize to full scale, as by default, or write the samples as
        they are, refusing a sound that reaches past [-1, 1].
    **renamed
        ``fades``, the name ``fades_ms`` had before it said its unit.
        Still accepted, with a :class:`DeprecationWarning`.

    Returns
    -------
    None
        The sound is written to ``filename``.

    Raises
    ------
    ValueError
        If the extension is not one this package writes, the bit depth
        is not one the chosen container can hold, the sound is empty or
        has more than two channels, or, with ``normalize=False``, it
        reaches past [-1, 1]; or if ``fades_ms`` is neither one value nor
        two, or is negative.

    See Also
    --------
    write_wav_mono : the mono writer, with the same arguments.
    write_wav_stereo : the stereo writer, which can also normalize the
                       channels separately.
    read_audio : reads back what these write.

    Notes
    -----
    FLAC is lossless, so it is a smaller file and not a different sound:
    a rendered stimulus read back from FLAC is sample for sample the one
    that was written, which the round-trip tests check at every depth.
    That matters here more than it does in most libraries, because the
    claim this package makes is about the samples.

    Lossy containers are deliberately not offered. Discarding what a
    listener is unlikely to notice is the one thing a package whose
    subject is fidelity to a mathematical model should not do quietly.

    Examples
    --------
    >>> write_audio(note(duration=1), "note.flac")
    >>> write_audio(localize_linear(note()), "moving.wav")

    """
    fades_ms = renamed_arguments('write_audio', renamed,
                                 fades='fades_ms').get('fades_ms', fades_ms)
    # Called by keyword alone, so the two writers' differing positions
    # past remove_bias do not matter here. A single row is one channel,
    # and goes to the mono writer, which takes it.
    write: Callable[..., None]
    shape = () if sonic_vector is None else np.shape(sonic_vector)
    write = (write_wav_stereo if len(shape) == 2 and shape[0] != 1
             else write_wav_mono)
    write(sonic_vector=sonic_vector, filename=filename,
          sample_rate=sample_rate, fades_ms=fades_ms, bit_depth=bit_depth,
          remove_bias=remove_bias, normalize=normalize)


def play_audio(
    sonic_vector: ArrayLike,
    sample_rate: int | None = None,
    normalize: bool = True,
) -> None:
    """Play a sonic vector using the :mod:`sounddevice` library.

    Parameters
    ----------
    sonic_vector : array_like
        Samples to be played.  Mono arrays should have shape ``(n,)`` and
        stereo arrays ``(2, n)``.
    sample_rate : int or None, optional
        Playback sample rate. None, the default, is the rate
        :func:`music.get_sample_rate` returns.
    normalize : bool, optional
        If ``True`` (default), normalize ``sonic_vector`` before playback using
        :func:`normalize_mono` or :func:`normalize_stereo`.

    Raises
    ------
    ImportError
        If sounddevice is not installed: ``pip install 'music[play]'``.
    RuntimeError
        If it is, but cannot find the PortAudio library it plays through,
        which Linux distributions package separately.

    See Also
    --------
    write_audio : writes the sound to a file instead.

    Notes
    -----
    This used to log a warning and return when sounddevice was missing,
    which no extra declared and no install instruction named, so on a
    fresh install the routine the README offers for listening played
    nothing and went on. It now says what to install, as
    :func:`render_oversampled` does for SciPy.

    Examples
    --------
    >>> play_audio(note(freq=440, duration=0.5))   # doctest: +SKIP
    """
    sample_rate = resolve_rate(sample_rate)
    try:
        import sounddevice as sd  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "play_audio needs sounddevice; pip install 'music[play]'"
        ) from exc
    except OSError as exc:
        # sounddevice loads PortAudio as it is imported, and says so with
        # an OSError when the library is not there.
        raise RuntimeError(
            f"play_audio needs the PortAudio library, which sounddevice "
            f"could not load ({exc}); on Debian and Ubuntu, "
            f"sudo apt install libportaudio2") from exc

    data = np.array(sonic_vector, dtype=np.float64)

    if normalize:
        if data.ndim == 1:
            data = normalize_mono(data)
        else:
            data = normalize_stereo(data)

    if data.ndim == 2:
        data = data.T

    sd.play(data, samplerate=sample_rate)
    sd.wait()
