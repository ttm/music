"""Singing by speech synthesis and PSOLA: the default backend of ``sing``.

espeak-ng says each syllable of the lyric, and Praat's pitch-synchronous
overlap-add, through praat-parselmouth, holds it at its note's pitch and
makes it the note's length; a syllable held over several notes, as an
underscore in the lyric holds it, glides from each to the next. A
syllable said in less time than its note is said again slower, as
eCantorix has espeak say it, and then only the strong middle of its
vowel is lengthened, so that its consonants keep the length they were
said with, and a long note is sung with a vibrato. The
notes are then joined end to end, each as loud as eCantorix sings it,
which is louder on the beats abc2midi accents. That is eCantorix's idea --
a speech synthesizer made to sing one syllable at a time -- without its
toolchain: no Perl and its modules, no round trip through ABC and MIDI, no
sox.

It sings with the effects eCantorix's extra voices give, made with the
package's own tremolo, reverberation and resampling, and flite: see
:data:`EFFECTS`.

It sings the score :func:`~music.singing.perform.sing` would hand
eCantorix, at the same pitches, MIDI ``reference + note + transpose``, and
for the same lengths, so the two can be compared; ``tools/compare_singing.py``
does. It needs espeak-ng, or the older espeak, and
``pip install 'music[singing]'`` for praat-parselmouth.

References
----------
.. [1] Moulines, E., and Charpentier, F. "Pitch-synchronous waveform
       processing techniques for text-to-speech synthesis using diphones."
       Speech Communication 9 (1990): 453-467.
.. [2] Jadoul, Y., Thompson, B., and de Boer, B. "Introducing Parselmouth:
       A Python interface to Praat." Journal of Phonetics 71 (2018): 1-15.
"""
from __future__ import annotations

import importlib.util
import shutil
import subprocess
import tempfile
import unicodedata
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike, NDArray

if TYPE_CHECKING:
    import parselmouth

    #: Semitones off a note, at each of the times it is asked for.
    Contour = Callable[[NDArray[np.float64]], NDArray[np.float64]]

#: The programs that can say a syllable, in the order they are preferred.
SPEAKERS = ("espeak-ng", "espeak")

#: The rate a sung line is rendered at, as eCantorix renders it.
RATE = 44100

#: The rate a sung syllable's pulses are laid down at. Praat's overlap-add
#: starts each on a whole sample, and espeak speaks at 22,050 Hz, where a
#: period of 196 Hz lasts 112.5: a G sung there has periods of 112 and 113
#: samples by turns, which is a tone an octave below it, 20 dB under the
#: voice. Eight times finer, what such rounding adds to a held note is
#: some 36 dB under it, and less than the voice itself changes.
FINE = 4 * RATE

#: The range, in Hertz, a spoken syllable's pitch is looked for in.
PITCH_FLOOR, PITCH_CEILING = 60, 600

#: The longest a syllable can be said in, in seconds, and still be too
#: short to have a pitch: Praat looks for one over three periods of
#: :data:`PITCH_FLOOR`. espeak says French "ques" as a /k/ 41 ms long.
#: A syllable this short has no vowel to hold, and is sung as it was said.
SHORTEST = 3 / PITCH_FLOOR

#: The vibrato each syllable is sung with: VIBRATO_DEV semitones each way
#: at VIBRATO_FREQ Hz, setting in VIBRATO_DELAY seconds into the note and
#: growing to full over VIBRATO_ONSET, so that a short note has none, as a
#: singer's does. Whisper heard the words no less clearly with it, and a
#: listener kept it (2026-10-06; see ``tools/compare_singing_timing.py``).
VIBRATO_FREQ, VIBRATO_DEV, VIBRATO_DELAY, VIBRATO_ONSET = 5.5, 0.35, 0.25, 0.3

#: espeak's speaking speed, in words a minute, and the slowest it is asked
#: for. A syllable said in less time than its note is said again slower,
#: as eCantorix has espeak say each syllable at the speed that fits its
#: note, down to the same 80. Never faster: on a note shorter than its
#: syllable, espeak hurried was heard less clearly than PSOLA compressing
#: its usual speech, by Whisper and by ear (2026-10-05 and 06; see
#: ``tools/score_singing_asr.py``).
SPEED, SLOWEST = 175, 80

#: How long each note fades in and out, in seconds, so notes meet
#: without a click. A note shorter than four of these fades over a
#: quarter of itself.
FADE = 0.005

#: What holds a syllable over one more note, as ABC's ``w:`` line writes
#: a melisma: ``"A-ma-zing_ grace"`` sings "zing" over two notes.
HOLD = "_"

#: How long the voice takes to move from one note of a held syllable to
#: the next, in seconds, centred on the moment the next note begins: a
#: tenth of a second, or half the shorter of the two notes where that is
#: less, so that every note is held at its own pitch for at least half
#: its length.
GLIDE = 0.1

#: The effects this backend sings with, after eCantorix's extra voices of
#: the same names: a tremolo and reverberation, in stereo; the same with
#: the voice melted, its formants moving with the pitch; and flite's voice
#: in place of espeak's.
EFFECTS = ("tremolo", "melt", "flite")

#: The tremolo, as eCantorix's sox ``tremolo 9 50`` makes it: nine times a
#: second, the level falling to half and back. The package's
#: :func:`~music.core.synths.envelopes.tremolo` makes that ratio of two
#: as 3.01 dB either way of the middle.
TREMOLO_FREQ, TREMOLO_DB = 9, 10 * np.log10(2)

#: The reverberation, as sox's reverb at its defaults, which eCantorix
#: runs after the tremolo, was measured: its tail 10 dB below the direct
#: sound, with an RT60 of 0.87 s, and a second of silence after the line
#: to ring into. The package's :func:`~music.core.filters.reverb.reverb`,
#: decaying 40 dB over that second, rings for 0.86 s.
TAIL, WET_DB, DECAY = 1.0, -10.0, -40.0

#: The random seed the room is drawn from, so that a line has the same
#: reverberation every time it is sung.
ROOM = 0

#: The melted voice. eCantorix's melt voice is espeak's female ``f1``
#: with its formants raised by a quarter, at a pitch espeak can move down
#: to 216 Hz and no further: below that, eCantorix resamples it to each
#: note, and its formants sink with the pitch, as tape played slower. This
#: sings with ``f1``, unless ``lang`` names a variant, and moves its
#: formants the same way.
MELT_VARIANT, MELT_FORMANTS, MELT_FLOOR = "f1", 1.25, 216.0

#: How to install what this backend needs.
_INSTALL = {
    "espeak-ng": "espeak-ng: sudo apt install espeak-ng, or brew install "
                 "espeak-ng",
    "flite": "flite: sudo apt install flite, or brew install flite",
    "praat-parselmouth": "praat-parselmouth: pip install 'music[singing]'",
}


def speaker() -> str | None:
    """The first of :data:`SPEAKERS` on PATH, or None."""
    for name in SPEAKERS:
        found = shutil.which(name)
        if found:
            return found
    return None


def missing_requirements(effect: str | None = None) -> list[str]:
    """What this backend needs and cannot find: a speaker, and Parselmouth.

    Parameters
    ----------
    effect : str or None
        The effect to be sung with: ``"flite"`` speaks with flite rather
        than espeak-ng.

    Returns
    -------
    list of str
        ``"espeak-ng"`` when neither of :data:`SPEAKERS` is on PATH, or
        ``"flite"`` when the flite effect is asked for and flite is not;
        and ``"praat-parselmouth"`` when it cannot be imported.
    """
    missing = []
    if effect == "flite":
        if shutil.which("flite") is None:
            missing.append("flite")
    elif speaker() is None:
        missing.append("espeak-ng")
    if importlib.util.find_spec("parselmouth") is None:
        missing.append("praat-parselmouth")
    return missing


def require(effect: str | None = None) -> None:
    """Raise RuntimeError naming what this backend needs for `effect` and
    lacks."""
    missing = missing_requirements(effect)
    if missing:
        raise RuntimeError(
            "the psola singing backend needs "
            f"{' and '.join(missing)}, which "
            f"{'is' if len(missing) == 1 else 'are'} not installed. "
            + "; ".join(_INSTALL[name] for name in missing) + ".")


def _flite_voices() -> list[str]:
    """The voices flite has, as ``flite -lv`` lists them."""
    listed = subprocess.run(["flite", "-lv"], capture_output=True,
                            text=True).stdout
    return listed.partition(":")[2].split()


def _require_flite_voice(lang: str) -> None:
    """Raise ValueError unless `lang` names one of flite's voices.

    flite says a syllable in a voice it lacks in its default one, and says
    nothing of it, so the flite effect asks first.
    """
    voices = _flite_voices()
    if lang not in voices:
        raise ValueError(
            f"with the flite effect, lang names one of flite's voices, "
            f"{voices}; got {lang!r}")


def syllables(text: str) -> list[str]:
    """The syllables of a lyric, as ABC's ``w:`` line reads it.

    Words are split at spaces, and at hyphens within a word. An underscore
    holds the syllable before it over another note and is not a syllable
    itself: :func:`held_syllables` gives each syllable with the number of
    notes it is sung over.

    Raises
    ------
    ValueError
        If an underscore comes before any syllable: see
        :func:`held_syllables`.

    Examples
    --------
    >>> syllables("Mar-ry had a litt-le lamb")
    ['Mar', 'ry', 'had', 'a', 'litt', 'le', 'lamb']
    >>> syllables("A-ma-zing_ grace")
    ['A', 'ma', 'zing', 'grace']
    """
    return [syllable for syllable, _ in held_syllables(text)]


def held_syllables(text: str) -> list[tuple[str, int]]:
    """Each syllable of a lyric, and the number of notes it is sung over.

    Words are split at spaces, and at hyphens within a word, as ABC's
    ``w:`` line reads them, and each underscore holds the syllable before
    it over one more note, as ABC writes a melisma: in
    ``"A-ma-zing_ grace"``, "zing" is sung over two notes and "grace" on
    the next. In the middle of a word the underscore may come before the
    hyphen or after it, ``"Si_-lent"`` or ``"Si-_lent"``, and on its own
    between spaces it holds the syllable before it. A syllable of
    punctuation alone is a rest, and a held one a longer rest.

    Parameters
    ----------
    text : str
        The lyric, as :func:`~music.singing.perform.sing` takes it.

    Returns
    -------
    list of (str, int)
        Each syllable as it is written, punctuation and all, and how many
        notes it is sung over: one, and one more for each underscore
        after it.

    Raises
    ------
    ValueError
        If an underscore comes before any syllable, with nothing before it
        to hold.

    Examples
    --------
    >>> held_syllables("A-ma-zing_ grace")
    [('A', 1), ('ma', 1), ('zing', 2), ('grace', 1)]
    >>> held_syllables("Si-_lent night")
    [('Si', 2), ('lent', 1), ('night', 1)]
    """
    held: list[tuple[str, int]] = []
    for word in text.split():
        for part in word.split("-"):
            first, *after = part.split(HOLD)
            if first:
                held.append((first, 1))
            for piece in after:
                if not held:
                    raise ValueError(
                        f"an underscore holds the syllable before it over "
                        f"another note, and {text!r} has one before any "
                        f"syllable; a rest is a syllable of punctuation, "
                        f"such as ','")
                syllable, count = held[-1]
                held[-1] = (syllable, count + 1)
                if piece:
                    held.append((piece, 1))
    return held


def sing(text: str, notes: Sequence[int], durs: Sequence[float | str],
         M: str = "4/4", L: str = "1/4", Q: str | float = 120,
         reference: int = 60, lang: str = "en", transpose: float = -12,
         effect: str | None = None) -> NDArray[np.float64]:
    """Sing a line of text to a melody, a syllable a note or held over more.

    The parameters are those of :func:`~music.singing.perform.sing`, which
    checks them and calls this for ``backend="psola"``, with ``effect`` one
    of :data:`EFFECTS` or None. The meter accents the notes as eCantorix
    does, by :func:`~music.singing.perform.accents`; the key changes none.

    A syllable held over several notes, as :func:`held_syllables` reads
    the lyric, is said once, at the speaker's own speed, and sung as one:
    its vowel held from note to note, gliding between them as
    :func:`_glided` does, with one vibrato through it, and its last
    consonants at the end of its last. It is as loud as its first note,
    which starts it, and the melted voice has its formants where its
    first note puts them.

    Returns
    -------
    ndarray
        The sung line at :data:`RATE`, scaled to a peak of 1: every note
        exactly as long as its duration says. It is mono, or
        ``(2, nsamples)`` with the tremolo and melt effects, which ring
        :data:`TAIL` seconds past the line in stereo, as eCantorix's do.
        It is scaled rather than normalized, so a rest stays silent:
        taking out the mean would lift it off zero.

    Raises
    ------
    RuntimeError
        If espeak-ng, or flite for its effect, or praat-parselmouth is
        missing, or the speaker cannot say a syllable in ``lang``.
    ValueError
        If ``effect`` is not one of :data:`EFFECTS`, ``lang`` is not one
        of flite's voices for its effect, ``M`` is not a meter, an
        underscore in ``text`` has no syllable before it to hold, or there
        is not one syllable of ``text``, or underscore, and one duration
        for each note.
    """
    from .perform import _note_length, accents, sung_phonemes, unit_seconds

    if effect is not None and effect not in EFFECTS:
        raise ValueError(
            f"effect must be one of {EFFECTS}, or None; got {effect!r}")
    require(effect)
    if effect == "flite":
        _require_flite_voice(lang)
    words = held_syllables(text)
    sung_notes = sum(count for _, count in words)
    if not sung_notes == len(notes) == len(durs):
        holds = sung_notes != len(words)
        over = f" held over {sung_notes} notes" if holds else ""
        underscore = (", or an underscore holding the syllable before it"
                      if holds else "")
        raise ValueError(
            f"got {len(words)} syllables{over}, {len(notes)} notes and "
            f"{len(durs)} durations; there must be one syllable and one "
            f"duration for each note{underscore}")
    unit = unit_seconds(L, Q)
    levels = accents(durs, M, L)
    lengths = [float(_note_length(duration) * unit) for duration in durs]
    edges = np.round(np.cumsum([0.0] + lengths) * RATE).astype(np.int64)
    line: NDArray[np.float64] = np.zeros(int(edges[-1]))
    reverberant = effect in ("tremolo", "melt")
    program = shutil.which("flite") if effect == "flite" else speaker()
    assert program is not None  # require() found it
    voice = _melted(lang) if effect == "melt" else lang
    # A syllable said without a vowel is sung with a schwa; but flite reads
    # no espeak phonemes, and lang names its voice.
    sung = {} if effect == "flite" else sung_phonemes(program, voice, [
        said for said in (_clean(word) for word, _ in words) if said])
    with tempfile.TemporaryDirectory() as scratch:
        following = 0
        for word, count in words:
            # The syllable's first note, and the one after its last.
            index, following = following, following + count
            start, end = int(edges[index]), int(edges[following])
            said = _clean(word)
            if not said or end == start:
                continue  # a syllable of punctuation alone is a rest
            frequency = 440 * 2 ** (
                (reference + notes[index] + transpose - 69) / 12)
            # The melted voice is held at the pitch that resampling by
            # `shift` takes to the note, and for the length it takes to
            # the note's.
            shift = (MELT_FORMANTS * min(1.0, frequency / MELT_FLOOR)
                     if effect == "melt" else 1.0)
            seconds = (end - start) / RATE * shift
            spoken, held = _said_for(program, sung.get(said, said), voice,
                                     Path(scratch) / f"{index}.wav", seconds,
                                     slowed=count == 1)
            samples = _sung(spoken, frequency / shift, seconds, region=held,
                            vibrato=_contour(notes[index:following],
                                             (edges[index:following + 1]
                                              - start) / RATE, shift))
            if effect == "melt":
                samples = _resampled(samples, shift)
            part = _fit(samples, end - start) * levels[index]
            line[start:end] = _trembling(part) if reverberant else part
    if reverberant:
        line = _reverberated(line)
    peak = np.abs(line).max() if line.size else 0.0
    return line / peak if peak else line


def _melted(lang: str) -> str:
    """The voice the melt effect sings with: `lang`, in the variant
    :data:`MELT_VARIANT` unless it names one."""
    return lang if "+" in lang else f"{lang}+{MELT_VARIANT}"


def _clean(word: str) -> str:
    """A syllable with its punctuation taken off, as it is said.

    A curly apostrophe is an apostrophe, without which "I’ll" is "ill". An
    accent typed after its letter is written with it, as espeak reads one,
    and the marks that write the vowels of Hindi or Tamil are kept, without
    which "ते" is "त". A tilde is the space between two words sung on one
    note, as ABC writes it.
    """
    word = unicodedata.normalize("NFC", word)
    word = word.replace("’", "'").replace("~", " ")
    return "".join(
        character for character in word
        if character.isalnum() or character in "' "
        or unicodedata.category(character).startswith("M")).strip()


def _speak(program: str, syllable: str, voice: str, path: Path,
           speed: int | None = None) -> parselmouth.Sound:
    """`syllable` said by `program` in `voice`, trimmed of its silence:
    at `speed` words a minute if one is given, and the program is espeak.
    """
    import parselmouth

    result = subprocess.run(_command(program, syllable, voice, path, speed),
                            capture_output=True, text=True)
    if result.returncode or not path.is_file():
        raise RuntimeError(
            f"{Path(program).name} could not say {syllable!r} in voice "
            f"{voice!r}: {result.stderr.strip() or 'it wrote nothing'}")
    sound = parselmouth.Sound(str(path))
    samples = sound.values[0]
    heard = np.nonzero(np.abs(samples) > 0.01 * np.abs(samples).max())[0]
    if not len(heard):
        raise RuntimeError(
            f"{Path(program).name} said {syllable!r} in voice {voice!r} as "
            f"silence")
    rate = sound.sampling_frequency
    return sound.extract_part(heard[0] / rate, (heard[-1] + 1) / rate,
                              preserve_times=False)


def _command(program: str, syllable: str, voice: str, path: Path,
             speed: int | None = None) -> list[str]:
    """What has `program` say `syllable` in `voice`, into `path`: flite
    names its voice, its text and its output otherwise than espeak, and
    has no `speed` to be asked for."""
    if _is_flite(program):
        return [program, "-voice", voice, "-t", syllable, "-o", str(path)]
    command = [program, "-v", voice, "-w", str(path)]
    if speed is not None:
        command += ["-s", str(speed)]
    return command + [syllable]


def _is_flite(program: str) -> bool:
    """Whether `program` is flite, which is asked otherwise than espeak."""
    return Path(program).stem == "flite"


def _said_for(program: str, syllable: str, voice: str, path: Path,
              seconds: float, *, slowed: bool
              ) -> tuple[parselmouth.Sound, tuple[float, float] | None]:
    """`syllable` said for notes `seconds` long, and the stretch to hold.

    A syllable said in less time than its note is said again slower, down
    to :data:`SLOWEST` words a minute, unless flite says it, which cannot
    be asked to, or `slowed` is false; if it is still shorter than the
    note, the strong middle of its vowel, as :func:`_nucleus` finds it,
    is held for the rest, so that its consonants keep the length they
    were said with. A syllable said in the note's time or more is left as
    it was said, for :func:`_sung` to fit.

    A syllable held over several notes is said at the speaker's own
    speed, ``slowed=False``, and its vowel held through all of them, as a
    singer holds it. Said slower, its consonants grew with it, and the
    last of them fall in its last note: asked to last all of its notes,
    the "ng" of "zing", held from B down to G, filled two thirds of the
    G; asked to last its first, the "ns" of "once", from D down to B,
    filled most of the B, and the B was sung 51 cents sharp.

    Returns
    -------
    sound, tuple of float or None
        The syllable as said, and the stretch of it to hold, in seconds,
        or None to let :func:`_sung` choose.
    """
    spoken = _speak(program, syllable, voice, path)
    if (slowed and spoken.get_total_duration() < seconds
            and not _is_flite(program)):
        spoken = _slowed(program, syllable, voice, path, seconds, spoken)
    if spoken.get_total_duration() < seconds:
        return spoken, _nucleus(spoken)
    return spoken, None


def _slowed(program: str, syllable: str, voice: str, path: Path,
            seconds: float, spoken: parselmouth.Sound) -> parselmouth.Sound:
    """`syllable` said slower, as near `seconds` long as espeak will.

    `spoken` is the syllable said at :data:`SPEED`. As eCantorix does,
    the speed is scaled by the length said over the length wanted, down
    to :data:`SLOWEST`, for up to three more tries. espeak's speed is
    approximate, and a syllable's length not inverse in it, so the try
    nearest `seconds` is kept; one within 5 percent of it ends the
    search, and so does a speed tried before.
    """
    best, speed, tried = spoken, SPEED, {SPEED}
    said = spoken.get_total_duration()
    for _ in range(3):
        if abs(said - seconds) <= 0.05 * seconds:
            break
        speed = min(SPEED, max(SLOWEST, round(speed * said / seconds)))
        if speed in tried:
            break
        tried.add(speed)
        sound = _speak(program, syllable, voice, path, speed)
        said = sound.get_total_duration()
        if abs(said - seconds) < abs(best.get_total_duration() - seconds):
            best = sound
    return best


def _nucleus(sound: parselmouth.Sound) -> tuple[float, float] | None:
    """The strong middle of the vowel of `sound`, as (start, end) seconds.

    Its pitch every 10 ms, as :func:`_sung` finds it, and its level over
    40 ms around each; see :func:`_nucleus_from_frames`. None where the
    syllable is too short for Praat to find a pitch in.
    """
    if sound.get_total_duration() <= SHORTEST:
        return None
    pitch = sound.to_pitch(time_step=0.01, pitch_floor=PITCH_FLOOR,
                           pitch_ceiling=PITCH_CEILING)
    times = pitch.xs()
    samples, rate = sound.values[0], sound.sampling_frequency
    centres = np.round(times * rate).astype(int)
    half = max(1, round(0.02 * rate))
    left = np.maximum(0, centres - half)
    right = np.minimum(len(samples), centres + half)
    energy = np.concatenate(([0.0], np.cumsum(samples ** 2)))
    levels = np.sqrt((energy[right] - energy[left]) / (right - left))
    return _nucleus_from_frames(times, pitch.selected_array["frequency"],
                                levels)


def _nucleus_from_frames(times: ArrayLike, frequencies: ArrayLike,
                         levels: ArrayLike) -> tuple[float, float] | None:
    """The loudest voiced stretch of frames, less its edges, or None.

    The voiced frame with the most energy, and the voiced frames either
    side of it at least 70 percent as strong, never across an unvoiced
    one; less 10 ms at each end, and None where that leaves less than
    30 ms. It reads energy, not phonemes: it keeps the onset and coda
    out of the hold, but a loud voiced consonant, or a diphthong's glide,
    can be held too.
    """
    at, pitch, level = (np.asarray(values, dtype=float)
                        for values in (times, frequencies, levels))
    voiced = pitch > 0
    if not voiced.any():
        return None
    peak = int(np.argmax(np.where(voiced, level, -1)))
    if level[peak] <= 0:
        return None
    usable = voiced & (level >= 0.7 * level[peak])
    left = right = peak
    while left > 0 and usable[left - 1]:
        left -= 1
    while right + 1 < len(at) and usable[right + 1]:
        right += 1
    start, end = float(at[left] + 0.01), float(at[right] - 0.01)
    return (start, end) if end - start >= 0.03 - 1e-12 else None


def _sung(sound: parselmouth.Sound, frequency: float, seconds: float, *,
          region: tuple[float, float] | None = None,
          vibrato: Contour | None = None) -> NDArray[np.float64]:
    """`sound` held at `frequency` and made `seconds` long, at RATE.

    Only the voiced stretch is lengthened, so a consonant keeps the length
    it was said with; a syllable too short for that, or with no voiced
    stretch, is scaled as a whole, to at most three times its length. One
    said in no more than :data:`SHORTEST` is only resampled: Praat cannot
    analyse it. ``region=(start, end)``, such as the nucleus
    :func:`_nucleus` finds, is the stretch lengthened instead, its short
    ramps counted in its length; one that cannot be made to fit scales
    the syllable whole. `vibrato`, given the times of the sung syllable,
    says how many semitones off `frequency` to sing at each, as
    :func:`_vibrato` does; without it, the pitch is held still.
    """
    from parselmouth.praat import call

    total = sound.get_total_duration()
    if total <= SHORTEST:
        return call(sound, "Resample", RATE, 50).values[0]
    if region is None:
        pitch = sound.to_pitch(time_step=0.01, pitch_floor=PITCH_FLOOR,
                               pitch_ceiling=PITCH_CEILING)
        voiced = pitch.xs()[pitch.selected_array["frequency"] > 0]
        start, end = (voiced[0], voiced[-1]) if len(voiced) else (0.0, 0.0)
        unvoiced = total - (end - start)
        held = end - start > 0.01 and seconds > unvoiced
    else:
        start, end = region
        held = 0 <= start < end <= total and end - start > 0.01
        if held:
            left, right = min(0.001, start), min(0.001, total - end)
            factor = 1 + (seconds - total) / (
                end - start + (left + right) / 2)
            held = factor > 0
    if held:
        if region is None:
            factor = (seconds - unvoiced) / (end - start)
            points = [(max(start - 0.001, 0), 1), (start, factor),
                      (end, factor), (min(end + 0.001, total), 1)]
        else:
            points = []
            if left:
                points.append((start - left, 1))
            points.extend(((start, factor), (end, factor)))
            if right:
                points.append((end + right, 1))
            elif seconds > 3 * total:
                # A region reaching the end has no outgoing ramp. Return
                # to unit rate in the padding, without duplicate times.
                points.append((end + 0.001, 1))
    else:
        points = [(0, seconds / total)]
    if held and seconds > 3 * total:
        # Praat's overlap-add writes into a sound three times as long as
        # the one it is given, and stops at its end: a 0.3 s "laa" held
        # for four seconds was sung for one, and _fit made the rest
        # silence. Silence after the syllable gives it the room, and
        # _fit cuts the silence off again.
        sound = _padded(sound, seconds)
    manipulation = call(sound, "To Manipulation", 0.01, PITCH_FLOOR,
                        PITCH_CEILING)
    fine = call(sound, "Resample", FINE, 50)
    call([fine, manipulation], "Replace original sound")

    tier = call(manipulation, "Extract pitch tier")
    call(tier, "Remove points between", 0, total)
    if vibrato is None:
        pitches = [(0, frequency), (total, frequency)]
    else:
        pitches = _vibrated(frequency, seconds, total, points, vibrato)
    for time, hertz in pitches:
        call(tier, "Add point", time, hertz)
    call([tier, manipulation], "Replace pitch tier")

    durations = call(manipulation, "Extract duration tier")
    for time, value in points:
        call(durations, "Add point", time, value)
    call([durations, manipulation], "Replace duration tier")

    sung = call(manipulation, "Get resynthesis (overlap-add)")
    return call(sung, "Resample", RATE, 50).values[0]


def _vibrato(times: ArrayLike, freq: float = VIBRATO_FREQ,
             dev: float = VIBRATO_DEV, delay: float = VIBRATO_DELAY,
             onset: float = VIBRATO_ONSET) -> NDArray[np.float64]:
    """How many semitones off its note a sung syllable is at `times`.

    A sine of `freq` Hz, `dev` semitones at its peak, as the package's
    :func:`~music.core.synths.notes.note_with_vibrato` sings one; it sets
    in `delay` seconds into the note and grows to full over `onset`.
    """
    times = np.asarray(times, dtype=float)
    grown = np.clip((times - delay) / onset, 0, 1)
    return dev * grown * np.sin(2 * np.pi * freq * (times - delay))


def _contour(notes: Sequence[float], edges: NDArray[np.float64],
             shift: float = 1.0) -> Contour:
    """How many semitones off its first note a syllable is sung, by time.

    `notes` are the notes the syllable is sung over, and `edges` when each
    starts and the last ends, in seconds from the syllable's start. On one
    note, the syllable is sung with :func:`_vibrato` alone; over several,
    it glides from each to the next, as :func:`_glided` does, under one
    vibrato that runs through them all. The times it is given are those of
    the syllable as sung before it is resampled by `shift`, as the melted
    voice is: drawn `shift` times slower, the vibrato and the notes come
    out at their rate and on their beats.
    """
    if len(notes) == 1:
        return lambda times: _vibrato(times / shift)
    return lambda times: (_vibrato(times / shift)
                          + _glided(times / shift, notes, edges))


def _glided(times: ArrayLike, notes: Sequence[float],
            edges: NDArray[np.float64],
            glide: float = GLIDE) -> NDArray[np.float64]:
    """How many semitones off its first note a held syllable is at `times`.

    `notes` are its notes, in semitones, and `edges` the times each starts
    and the last ends. Each note is held at its pitch, and the voice moves
    to the next along half a cosine, as a singer slurs one note into the
    next: over `glide` seconds centred on the moment the next begins, or
    over half the shorter of the two notes where that is less. Two notes
    that meet with no time between them step.
    """
    times = np.asarray(times, dtype=float)
    pitch = np.zeros(times.shape)
    for k in range(1, len(notes)):
        rise = notes[k] - notes[k - 1]
        width = min(glide, (edges[k] - edges[k - 1]) / 2,
                    (edges[k + 1] - edges[k]) / 2)
        if width > 0:
            moved = np.clip((times - edges[k]) / width + 0.5, 0, 1)
            pitch += rise * (1 - np.cos(np.pi * moved)) / 2
        else:
            pitch += rise * (times >= edges[k])
    return pitch


def _vibrated(frequency: float, seconds: float, total: float,
              points: list, vibrato: Contour
              ) -> list[tuple[float, float]]:
    """The pitch tier that sings `vibrato` in the syllable as it is sung.

    Praat reads a pitch tier at the times of the syllable as it was said,
    and the duration tier, `points`, stretches them: a vibrato drawn
    there would slow with the stretch, to a fraction of a hertz on a
    held vowel. So each point is drawn every 5 ms of the sung syllable,
    `seconds` long, and placed at the time it was said, `total` long.
    """
    said, sung = _warp(points, total)
    times = np.append(np.arange(0, seconds, 0.005), seconds)
    places = np.interp(times, sung, said)
    hertz = frequency * 2 ** (vibrato(times) / 12)
    return [(float(place), float(f)) for place, f in zip(places, hertz)]


def _warp(points: list, total: float
          ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Times in a syllable `total` long, and when each is sung.

    `points` is a duration tier, (time, rate), which Praat reads as
    linear between its points and level beyond them; the time each moment
    is sung at is the rate's integral, exact over a grid that holds every
    point.
    """
    times, rates = np.asarray(points, dtype=float).T
    said = np.unique(np.concatenate([
        np.linspace(0, total, 2001), times[(times > 0) & (times < total)]]))
    rate = np.interp(said, times, rates)
    sung = np.concatenate(
        [[0.0], np.cumsum(np.diff(said) * (rate[:-1] + rate[1:]) / 2)])
    return said, sung


def _padded(sound: parselmouth.Sound, seconds: float) -> parselmouth.Sound:
    """`sound` followed by `seconds` of silence."""
    import parselmouth

    rate = sound.sampling_frequency
    silence = np.zeros(int(np.ceil(seconds * rate)))
    return parselmouth.Sound(np.concatenate([sound.values[0], silence]),
                             rate)


def _fit(samples: NDArray[np.float64], count: int) -> NDArray[np.float64]:
    """`samples` made exactly `count` long, faded in and out."""
    fitted = np.zeros(count)
    fitted[:min(count, len(samples))] = samples[:count]
    fade = min(int(FADE * RATE), count // 4)
    if fade:
        ramp = np.linspace(0, 1, fade, endpoint=False)
        fitted[:fade] *= ramp
        fitted[count - fade:] *= ramp[::-1]
    return fitted


def _trembling(samples: NDArray[np.float64]) -> NDArray[np.float64]:
    """`samples` with eCantorix's tremolo, from their own start, as sox
    gave each syllable its own."""
    from ..core.synths.envelopes import tremolo

    return tremolo(sonic_vector=samples, tremolo_freq=TREMOLO_FREQ,
                   max_db_dev=TREMOLO_DB, sample_rate=RATE)


def _resampled(samples: NDArray[np.float64], ratio: float
               ) -> NDArray[np.float64]:
    """`samples` played `ratio` times as fast, as tape would be, back at
    :data:`RATE`: pitch and formants up by `ratio`, the length down."""
    import parselmouth
    from parselmouth.praat import call

    return call(parselmouth.Sound(samples, RATE * ratio), "Resample", RATE,
                50).values[0]


def _reverberated(line: NDArray[np.float64]) -> NDArray[np.float64]:
    """`line` in a room, in stereo, ringing :data:`TAIL` seconds past it.

    Both channels have the direct sound and a reverberation of their own,
    as sox's reverb gives a line made stereo. The room is drawn from
    :data:`ROOM`, so it is the same every time, and the caller's random
    state is left as it was.
    """
    from ..core.filters.reverb import reverb

    state = np.random.get_state()
    try:
        np.random.seed(ROOM)
        responses = [reverb(duration=TAIL, decay=DECAY, sample_rate=RATE)
                     for _ in range(2)]
    finally:
        np.random.set_state(state)
    length = len(line) + int(TAIL * RATE)
    channels = []
    for response in responses:
        wet = response[1:]
        response[1:] = wet * 10 ** (WET_DB / 20) / np.sqrt(np.sum(wet ** 2))
        channels.append(_convolved(line, response, length))
    return np.array(channels)


def _convolved(signal: NDArray[np.float64], response: NDArray[np.float64],
               length: int) -> NDArray[np.float64]:
    """The first `length` samples of `signal` convolved with `response`,
    by FFT: numpy's convolve takes seconds over a sung line."""
    needed = max(len(signal) + len(response) - 1, length)
    size = 1 << (needed - 1).bit_length()
    spectrum = np.fft.rfft(signal, size) * np.fft.rfft(response, size)
    return np.fft.irfft(spectrum, size)[:length]
