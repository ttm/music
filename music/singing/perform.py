# -*- coding: utf-8 -*-
"""Singing a lyric to a melody: :func:`sing`, and the score and
configuration it writes for the eCantorix backend."""

import re
import math
import os
import shutil
import string
import subprocess
import unicodedata
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path
from numbers import Real
import numpy as np
import soundfile as sf
from numpy.typing import NDArray
from music.core import normalize_mono, normalize_stereo
from .._rate import get_sample_rate
from .._warn import warn
from .psola import _clean, held_syllables, syllables
from .paths import (ENGINE_MARKER, cache_dir, engine_dir, is_engine,
                    require_system_dependencies)


#: What an espeak voice name is made of: a language such as ``en`` or
#: ``pt-br``, and a variant after ``+``. ``lang`` is written into the
#: configuration the engine runs as Perl, so nothing else may reach it.
_VOICE = re.compile(r'[A-Za-z0-9_-]+(\+[A-Za-z0-9_-]+)?')

#: The singers :func:`sing` can use, the default first.
BACKENDS = ('psola', 'ecantorix')

#: The rate both singers render at. :func:`sing` hands its line back at
#: :func:`music.get_sample_rate`'s rate, resampling when that is another.
RATE = 44100

#: The voices from the engine's extras that ``effect`` may name, and the
#: file each loads. ``flint`` is an earlier spelling of ``flite``.
EFFECTS = {'flite': 'flite', 'flint': 'flite', 'tremolo': 'tremolo',
           'melt': 'melt'}


def sing(text: str = "Joy-ful, joy-ful, we a-dore thee, "
                     "God of glo-ry, Lord of love;",
         notes: Sequence[int] = (11, 11, 12, 14, 14, 12, 11, 9,
                                 7, 7, 9, 11, 11, 9, 9),
         durs: Sequence[float | str] = (1, 1, 1, 1, 1, 1, 1, 1,
                                        1, 1, 1, 1, 1.5, 0.5, 2),
         M: str = '4/4', L: str = '1/4', Q: str | float = 120,
         K: str = 'C', reference: int = 60, lang: str = 'en',
         transpose: float = -12, effect: str | None = None,
         backend: str = 'psola') -> NDArray[np.float64]:
    """Sing a line of text to a melody.

    Called with nothing, it sings the first line of Beethoven's Ode to
    Joy, to Henry van Dyke's English words of 1907, "Joyful, joyful, we
    adore thee", in 4/4 at 120 quarters a minute, the meter and tempo
    every call is sung at unless it says otherwise.

    By default espeak-ng says each syllable, and Praat's PSOLA holds it at
    its note's pitch and length: see :mod:`music.singing.psola`. It needs
    espeak-ng and ``pip install 'music[singing]'``. With
    ``backend="ecantorix"``, the melody is written as ABC notation, the
    eCantorix engine renders it through espeak, and the result is read
    back as samples; that needs the engine, which
    :func:`~music.setup_engine` clones, and Perl, abc2midi and sox.
    Both sing MIDI ``reference + note + transpose`` for the same lengths,
    so the two can be compared.

    Parameters
    ----------
    text : str
        The lyric, one syllable per note: syllables within a word joined
        by hyphens, words separated by spaces. An underscore holds the
        syllable before it over one more note, as ABC writes a melisma:
        ``"A-ma-zing_ grace"`` sings "zing" over two notes, gliding from
        the first to the second, and ``"Si-_lent"`` (or ``"Si_-lent"``)
        holds "Si". A tilde joins two words on one note, ``"in~the"``. A
        syllable of punctuation alone, such as ``","`` or ``"*"``, is a
        rest. A syllable espeak says without a vowel is sung with a
        schwa after it, as a singer sings the e that spoken French leaves
        silent: alone, the "ques" of "Jac-ques" is a bare /k/, which gives
        its note nothing to sing. A vowel that espeak names when it stands
        alone, as it says "e accent aigu" for the "é" of ``"é-toi-le"``, is
        sung as it sounds.
    notes : sequence of int
        Each note's pitch, in semitones above ``reference``.
    durs : sequence
        Each note's duration, in units of ``L``: a number such as 2 or
        0.5, a string of ABC such as ``"3/2"``, or a negative number
        ``-n`` for ``1/n``.
    M, L, Q, K : str or int
        The ABC meter, unit note length, tempo and key. A number for ``Q``
        is units of ``L`` a minute, as ABC reads a bare ``Q:``, and
        ``"1/4=120"`` is 120 quarters a minute whatever ``L`` is.
        abc2midi reads a bare ``Q:`` as quarters a minute whatever ``L``
        is, so the score eCantorix sings gives the tempo with its beat,
        ``Q:1/8=160``. Every note is written with its accidental, so the
        key changes none of them. abc2midi accents the beats, and eCantorix
        sings the accented notes louder, by up to 2.3 dB; the psola backend
        accents the same notes as much, by abc2midi's rule, and reads ``M``
        for nothing else. It has no use for the key.
    reference : int
        The MIDI note that pitch zero refers to, which is the note the
        score is written at.
    lang : str
        The espeak voice, which sets the language the text is sung in.
    transpose : int
        Semitones added to every note as it is sung: the engine sings
        MIDI ``reference + note + transpose``. The default, -12, sings an
        octave below the score.
    effect : str or None
        One of the eCantorix engine's extra voices, which both backends
        sing: ``"tremolo"``, a tremolo of 9 Hz and a reverberation, in
        stereo; ``"melt"``, the same with espeak's female voice, its
        formants raised a quarter, and sinking with the pitch below
        216 Hz, as tape played slower; and ``"flite"`` (also accepted as
        ``"flint"``, its earlier
        spelling here), which says each syllable with the flite
        synthesizer instead of espeak, so it needs ``flite`` installed,
        and ``bc`` too for eCantorix, and ``lang`` names one of flite's
        voices, such as ``"slt"`` or ``"kal"``. None sings with the plain
        voice. The psola backend makes them with the package's own
        tremolo, reverberation and resampling, set to what eCantorix's
        sox gives, and sings the melody in flite's ``"rms"`` voice too,
        which eCantorix cannot.
    backend : {'psola', 'ecantorix'}
        Which singer. ``"psola"``, the default, needs espeak-ng and
        ``pip install 'music[singing]'``. ``"ecantorix"`` is the engine
        :func:`music.setup_engine` fetches, kept as the reference the
        default is compared with. It renders into fixed files in one
        folder, the engine's cache, which one render holds at a time: a
        second process singing with it waits for the first.

    Returns
    -------
    ndarray
        The sung line, normalized, at :func:`music.get_sample_rate`'s rate:
        mono, or ``(2, nsamples)`` for the ``tremolo`` and ``melt``
        effects, which render in stereo and ring a second past the line.

        Both singers render at 44,100 Hz. At any other rate the line is
        resampled, by FFT.

    Raises
    ------
    RuntimeError
        If espeak-ng or praat-parselmouth is missing, or flite for its
        effect; or, with ``backend="ecantorix"``, if the engine is not
        installed (run :func:`music.setup_engine`), cannot be
        built in the cache, or renders at a rate other than 44,100 Hz, or
        the flite effect is asked for without ``bc``.
    ValueError
        If ``backend`` or ``effect`` is not one of those above, ``lang`` is
        not a voice name, or not one of flite's voices for its effect,
        ``transpose`` is not a finite number, ``L`` or ``Q`` is not a
        length or tempo ABC can read, there is not exactly one duration
        per note, a duration is zero, a note falls outside MIDI 12 to
        96, or an underscore in ``text`` comes before any syllable it
        could hold. These are checked first, so a wrong one is reported
        whether or not the engine is installed. The voice and the
        transposition are written into a configuration the engine runs as
        Perl, so anything else there would be run as code.

    Warns
    -----
    UserWarning
        If eCantorix is asked for flite's ``"rms"`` voice, which says every
        syllable near one pitch, whatever pitch it is asked for.

    See Also
    --------
    setup_engine : clones the engine the second backend runs.
    note_with_vibrato : a sung note without the words.

    Notes
    -----
    Measured, a note of 0 at the defaults sings at 130.8 Hz, MIDI 48, and
    at ``transpose=0`` at 261.6 Hz, middle C; eCantorix sings them at
    130.3 Hz and 262.5 Hz.

    Examples
    --------
    Skipped when the examples run, since singing needs espeak-ng and
    praat-parselmouth:

    >>> grace = sing(text="A-ma-zing_ grace! How sweet the sound",
    ...              notes=(2, 7, 11, 7, 11, 9, 7, 4, 2),
    ...              durs=(1, 2, 0.5, 0.5, 2, 1, 2, 1, 3),
    ...              M="3/4", Q=80)  # doctest: +SKIP
    >>> write_wav_mono(grace, "grace.wav")  # doctest: +SKIP
    >>> cerises = sing(text="Quand nous chan-te-rons le temps des ce-ri-ses,",
    ...                notes=(0, 5, 5, 5, 5, 5, 7, 7, 7, 7, 7),
    ...                durs=(1, 1, 1, 1, 2, 1, 1, 1, 1, 1, 2), M="6/8",
    ...                L="1/8", Q=160, lang="fr",
    ...                effect="tremolo")  # doctest: +SKIP
    >>> cerises.shape[0]  # doctest: +SKIP
    2
    """
    if backend not in BACKENDS:
        raise ValueError(
            f"backend must be one of {BACKENDS}; got {backend!r}")
    if effect and effect not in EFFECTS:
        raise ValueError(
            f"effect not understood: {effect!r}; expected one of "
            f"{sorted(EFFECTS)}, or None for the plain voice")
    if not (isinstance(lang, str) and _VOICE.fullmatch(lang)):
        raise ValueError(
            f"lang must be an espeak voice name, such as 'en' or 'pt-br'; "
            f"got {lang!r}")
    if (isinstance(transpose, bool) or not isinstance(transpose, Real)
            or not math.isfinite(transpose)):
        raise ValueError(
            f"transpose must be a finite number of semitones; got "
            f"{transpose!r}")
    # The tempo is read here for both backends: eCantorix handed a Q of
    # 0 to abc2midi, which called it malformed and stopped the build.
    unit_seconds(L, Q)
    # The notes the score is written with, so that the two backends refuse
    # the same melodies, and before either needs anything installed. The
    # eCantorix branch wrote the score only after it had found the engine,
    # so a wrong melody without one was reported as the engine missing.
    translate_to_abc(notes, durs, reference)
    held_syllables(text)
    if backend == 'psola':
        from . import psola
        return _at_the_default_rate(psola.sing(
            text, notes, durs, M=M, L=L, Q=Q, reference=reference,
            lang=lang, transpose=transpose,
            effect=EFFECTS[effect] if effect else None))
    engine = engine_dir()
    cache = cache_dir()
    if not is_engine(engine):
        detail = (f"the directory exists but has no {ENGINE_MARKER}"
                  if engine.is_dir() else "nothing is there")
        raise RuntimeError(
            f"no usable eCantorix engine at {engine}: {detail}. "
            "Run music.singing.setup_engine() to install it."
        )
    require_system_dependencies()
    if effect and EFFECTS[effect] == 'flite':
        _require_flite(lang)
        if lang == 'rms':
            warn("flite's rms voice says every syllable near one pitch, "
                 "whatever pitch eCantorix asks of it, so the melody is "
                 "lost: sing it with backend='psola', or in another voice, "
                 "such as 'slt'")
    # Inside the engine, which is there: is_engine said so.
    cache.mkdir(exist_ok=True)

    # One render at a time: the files below are the same for everyone.
    with _one_render_at_a_time(cache):
        write_abc(text, notes, durs, M=M, L=L, Q=Q, K=K, reference=reference)
        conf_text = '$ESPEAK_VOICE = "{}";\n'.format(lang)
        conf_text += '$ESPEAK_TRANSPOSE = {};'.format(transpose)
        if effect:
            conf_text += f"\ndo 'extravoices/{EFFECTS[effect]}.inc';"
        if not (effect and EFFECTS[effect] == 'flite'):
            # flite reads no espeak phonemes, and lang names a flite voice.
            sung = sung_phonemes('espeak', lang, [
                syllable.replace('~', ' ').strip()
                for syllable in syllables(abc_lyric(text))])
            if sung:
                conf_text += '\n' + _edit_syllables(sung)
        with open(cache / 'achant.conf', 'w', encoding='utf-8') as f:
            f.write(conf_text)
        try:
            _prepare_cache(engine, cache)
        except OSError as exc:
            raise RuntimeError(
                f'Failed to prepare singing cache: {exc}') from exc
        # A render left from an earlier call would otherwise be read back as
        # this one's when the engine writes nothing; and the MIDI made from
        # the earlier score sung again when this one is written in the same
        # second, since make reads a file's time no finer than that on macOS,
        # where it is GNU Make 3.81.
        rendered = cache / 'achant.wav'
        for earlier in (rendered, cache / 'achant.mid'):
            earlier.unlink(missing_ok=True)
        # The script is run with the perl the requirements were checked
        # against, rather than by its #!/usr/bin/perl, which is another Perl
        # on macOS and one without the modules; and with the cache on @INC,
        # where its `do "achant.conf"` looks since Perl 5.26 took the current
        # directory off it.
        try:
            result = subprocess.run(
                ['make', '-C', str(cache),
                 'ECANTORIX=perl -I. ../ecantorix.pl'],
                check=True, capture_output=True, text=True)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(
                f'Failed to build singing cache: {exc}\n'
                f'{_tail(exc.stdout, exc.stderr)}') from exc
        if not rendered.is_file():
            # The Makefile pipes the script through tee, so make succeeds
            # when the script fails.
            raise RuntimeError(
                'the singing engine ran but wrote no achant.wav; what it '
                f'said:\n{_tail(result.stdout, result.stderr)}')

        samples, sample_rate = sf.read(str(rendered), dtype='float64')
    if sample_rate != RATE:
        raise RuntimeError(
            f'expected the engine to render at {RATE} Hz, got {sample_rate}'
        )
    if samples.ndim == 2:
        return _at_the_default_rate(normalize_stereo(samples.T))
    return _at_the_default_rate(normalize_mono(samples))


def _at_the_default_rate(line: NDArray[np.float64]) -> NDArray[np.float64]:
    """`line`, sung at :data:`RATE`, at :func:`music.get_sample_rate`'s.

    Resampled by FFT, which is band-limited interpolation: the spectrum
    below both Nyquist frequencies is kept as it was and nothing above
    the lower one is made. The line is padded with silence first, to a
    length the two rates divide exactly, so its two ends do not wrap into
    each other and the resampled length is the original's in seconds.
    Scaled back to a peak of 1 afterwards, as both singers return it:
    interpolating between samples can reach past the peak they held.
    """
    rate = get_sample_rate()
    if rate == RATE or line.shape[-1] == 0:
        return line
    common = math.gcd(RATE, rate)
    step, scaled_step = RATE // common, rate // common
    count = round(line.shape[-1] * rate / RATE)
    blocks = -(-(line.shape[-1] + 4096) // step)
    length, scaled_length = blocks * step, blocks * scaled_step
    spectrum = np.fft.rfft(line, length, axis=-1)
    resized: NDArray[np.complex128] = np.zeros(
        line.shape[:-1] + (scaled_length // 2 + 1,), dtype=complex)
    kept = min(spectrum.shape[-1], resized.shape[-1])
    resized[..., :kept] = spectrum[..., :kept]
    # The last bin of a spectrum of even length is its Nyquist frequency,
    # which stands for itself and its negative at once. Lengthened, that
    # frequency is two bins, each half of it; shortened, the new last bin
    # stands for the two that were there, its frequency and its negative,
    # and a component there came out at half its amplitude.
    if rate > RATE and length % 2 == 0:
        resized[..., kept - 1] *= 0.5
    elif rate < RATE and scaled_length % 2 == 0:
        resized[..., -1] *= 2
    resampled = np.fft.irfft(resized, scaled_length, axis=-1)[..., :count]
    peak = np.abs(resampled).max()
    return resampled / peak if peak else resampled


def _require_flite(lang: str) -> None:
    """flite and bc, which the flite effect runs, and a voice flite has.

    The effect has the engine say each syllable with flite rather than
    espeak, in the voice ``lang`` names, so ``lang`` is one of flite's
    voices -- ``rms``, ``slt`` -- not a language.
    """
    missing = [name for name in ('flite', 'bc') if shutil.which(name) is None]
    if missing:
        raise RuntimeError(
            f"the flite effect runs {' and '.join(missing)}, which "
            f"{'is' if len(missing) == 1 else 'are'} not installed. On "
            f"Debian or Ubuntu: sudo apt install {' '.join(missing)}. On "
            "macOS with Homebrew: brew install flite.")
    from .psola import _require_flite_voice

    _require_flite_voice(lang)


@contextmanager
def _one_render_at_a_time(cache: Path) -> Iterator[None]:
    """Hold the cache while one render reads and writes its fixed files.

    The engine renders into ``achant.abc``, ``achant.mid`` and
    ``achant.wav``, one set in one folder for every caller, so two
    processes singing at once overwrote each other's files: one failed,
    or sang the other's melody. The lock is on the folder itself, so it
    adds nothing to it, and closing the folder releases it. Where Python
    has no ``fcntl``, as on Windows, it holds nothing.
    """
    try:
        import fcntl
    except ImportError:  # pragma: no cover - Windows has no fcntl
        yield
        return
    handle = os.open(cache, os.O_RDONLY)
    try:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield
    finally:
        os.close(handle)


def _prepare_cache(engine: Path, cache: Path) -> None:
    """Put in the cache what the engine reads from it when it sings.

    Its Makefile; the effects' files, which the configuration loads by a
    path relative to the cache; and, for the effects that give espeak a
    voice of their own, a copy of espeak's data with those voices in it.
    The copy keeps the name of the original, since espeak looks there for
    ``espeak-data`` and espeak-ng for ``espeak-ng-data``. The engine's
    Makefile makes one too, and in an engine cloned before the package
    pinned a revision, from a Linux path and only once.
    """
    shutil.copy(engine / 'Makefile', cache / 'Makefile')
    voices = engine / 'examples' / 'extravoices'
    if voices.is_dir():
        shutil.copytree(voices, cache / 'extravoices', dirs_exist_ok=True)
    source = _espeak_data()
    if source is not None:
        data = cache / source.name
        if not (data / 'phontab').is_file():
            shutil.copytree(source, data, dirs_exist_ok=True)
        if voices.is_dir():
            shutil.copytree(voices, data / 'voices' / '!v',
                            dirs_exist_ok=True)


def _espeak_data() -> Path | None:
    """Where espeak keeps its data, as its version line says, or None."""
    result = subprocess.run(['espeak', '--version'], capture_output=True,
                            text=True)
    found = re.search(r'Data at: (.+)', result.stdout)
    return Path(found.group(1).strip()) if found else None


def _tail(*outputs: str | None, lines: int = 20) -> str:
    """The last lines of what a command printed, to put in an error."""
    text = '\n'.join(output for output in outputs if output)
    return '\n'.join(text.strip().splitlines()[-lines:])


def write_abc(text: str, notes: Sequence[int], durs: Sequence[float | str],
              M: str = '4/4', L: str = '1/4', Q: str | float = 120,
              K: str = 'C', reference: int = 60) -> None:
    """Write the melody and its lyric as ABC notation in the cache.

    The engine reads ``achant.abc`` from the singing cache; the
    parameters are those of :func:`sing`. The lyric is written as
    :func:`abc_lyric` writes it, for abc2midi to put each syllable on the
    note the psola backend sings it on, and a tempo given as a number
    with its beat, ``L``, which abc2midi would otherwise take for a
    quarter note.
    """
    text_ = 'X:1\n'
    text_ += 'T:Some chanting for music python package\n'
    text_ += 'M:{}\n'.format(M)
    text_ += 'L:{}\n'.format(L)
    text_ += 'Q:{}\n'.format(_abc_tempo(L, Q))
    text_ += 'V:1\n'
    text_ += 'K:{}\n'.format(K)
    melody = translate_to_abc(notes, durs, reference)
    text_ += melody + "\nw: " + abc_lyric(text)
    fname = cache_dir() / "achant.abc"
    with open(fname, 'w', encoding='utf-8') as f:
        f.write(text_)


def _abc_tempo(L: str, Q: str | float) -> str:
    """``Q`` as the score's ``Q:`` field: a number with its beat, ``L``.

    ABC reads a bare ``Q:120`` as 120 units of ``L`` a minute, and so does
    :func:`unit_seconds`; abc2midi reads it as 120 quarters, whatever
    ``L`` is. ``Q:1/8=120`` means the same to both. A tempo written with
    its beat already is written as it is.
    """
    if isinstance(Q, Real) and not isinstance(Q, bool):
        tempo = float(Q)
        return f'{L}={int(tempo) if tempo.is_integer() else tempo}'
    return str(Q)


def abc_lyric(text: str) -> str:
    """`text` as ABC's ``w:`` line, for abc2midi to align as it is sung.

    abc2midi drops what a syllable begins with up to its first letter
    after a hyphen, and after a held syllable unless a space came before
    that one, so a rest after a held syllable, such as the comma in
    ``"A-ma-zing_ , grace"``, would be dropped whole, and every syllable
    after it sung a note early. A tilde, which ABC reads as a space within
    a syllable, goes before each syllable that begins with no letter.

    Every rest is written with a comma, for which eCantorix says nothing,
    where it says "and" for an ``&`` and holds the syllable before over the
    note of a ``*``, which ABC reads as a blank. The marks ABC reads are
    taken out of a syllable: a ``*`` is a note more to it, and a backslash
    before a hyphen a note less; after a ``|`` every syllable waits for a
    bar line, and the score has none; and after a ``%`` all is a comment.

    And ABC reads a hyphen right after an underscore as a syllable of its
    own, with nothing in it, which eCantorix would hold the syllable before
    over too: the "Si" of ``"Si_-lent"`` over two notes more, not one. The
    hyphen is moved before the underscores, ``"Si-_lent"``, which ABC reads
    as the psola backend reads either.

    Parameters
    ----------
    text : str
        The lyric, as :func:`sing` takes it.

    Returns
    -------
    str
        The lyric, with each syllable on the note the psola backend sings
        it on.

    Examples
    --------
    >>> abc_lyric("A-ma-zing_ , grace, Si_-lent night")
    'A-ma-zing_ ~, grace, Si-_lent night'
    >>> abc_lyric("* la la")
    '~, la la'
    """
    text = unicodedata.normalize('NFC', text)
    text = re.sub(r'(_+)-', r'-\1', text)
    return re.sub(r'[^\s_-]+', _abc_syllable, text)


def _abc_syllable(written: re.Match[str]) -> str:
    """A syllable of the lyric as :func:`abc_lyric` writes it.

    abc2midi takes a byte from 0xA1 up for half of a Chinese character, and
    the next byte, whatever it is, for the other half. Where the last of a
    syllable would take the space or the hyphen that ends it, as in "la… la"
    or in Hindi, it is given a space to take.
    """
    syllable = re.sub(r'[*|\\%]', '', written.group())
    if not _clean(syllable):
        return '~,'
    if not syllable[0].isalpha():
        syllable = '~' + syllable
    half = False
    for byte in syllable.encode():
        half = byte >= 0xA1 and not half
    return syllable + ' ' if half else syllable


def translate_to_abc(notes: Sequence[int], durs: Sequence[float | str],
                     reference: int) -> str:
    """Render pitches and durations as an ABC notation fragment.

    Parameters
    ----------
    notes : sequence of int
        Semitone offsets from ``reference``.
    durs : sequence
        One duration per note, as :func:`sing` takes them.
    reference : int
        The MIDI note that offset zero refers to.

    Returns
    -------
    str
        The notes with their durations, ready to append to an ABC header.

    Raises
    ------
    ValueError
        If there is not exactly one duration per note, a duration is zero
        or a string ABC cannot read as a length, or a note falls outside
        MIDI 12 to 96.

    Examples
    --------
    >>> translate_to_abc([0, 2, 4], [1, 0.5, 1.5], reference=60)
    '=C=D/2=E3/2'

    """
    if len(notes) != len(durs):
        raise ValueError(
            f"got {len(notes)} notes and {len(durs)} durations; "
            f"there must be exactly one duration per note")
    lengths = [_abc_length(i) for i in durs]
    names = converter.convert(notes, reference)
    return ''.join([i + j for i, j in zip(names, lengths)])


#: The vowels of the IPA, as espeak writes them, and the mark of a consonant
#: that makes a syllable of itself.
_VOWELS = 'aeiouyæøœɐɑɒɔəɘɛɜɞɤɪɨɯɵɶʉʊʌʏᵻɚɝ\u0329'

#: What a syllable is sung on: a vowel, or several in a row, long or nasal.
_NUCLEUS = re.compile(f'[{_VOWELS}][{_VOWELS}ː\u0303]*')


def sung_phonemes(program: str, voice: str, syllables: Iterable[str]
                  ) -> dict[str, str]:
    """The phonemes to sing each syllable espeak says as no singer would.

    espeak says a syllable as it is spoken, and spoken French leaves the e
    of "Jacques" silent: "ques" alone is a bare /k/, 41 ms long, with
    nothing to hold a note on. A singer gives that e its note, as a
    schwa, and so do both backends of :func:`sing`: the phonemes espeak
    says, then a schwa.

    And espeak names some letters that stand alone: the "é" of "é-toi-le"
    is "e accent aigu" in French, and the word "é" is "é agudo" in
    Portuguese. A singer sings the vowel, and so do both backends: what
    espeak says for it after a P, without the P. A capital without an
    accent keeps its name, as in the song of the alphabet.

    Parameters
    ----------
    program : str
        The espeak that will sing them.
    voice : str
        The espeak voice, as :func:`sing`'s ``lang``.
    syllables : iterable of str
        The syllables, each as the singer will be handed it.

    Returns
    -------
    dict
        Each syllable espeak says without a vowel, mapped to espeak's
        phoneme input for it with a schwa after, such as ``"[[k@]]"``, and
        each letter it names, mapped to its sound, such as ``"[['e]]"``. A
        syllable said as it is sung, or said as nothing, is left out; so is
        every one if `program` cannot be run or speak in `voice`.
    """
    sung = {}
    for syllable in dict.fromkeys(syllables):
        ipa = _transcribe(program, voice, syllable, '--ipa')
        if not ipa:
            continue
        vowels = len(_NUCLEUS.findall(ipa))
        letter = _clean(syllable)
        if not vowels:
            phonemes = _transcribe(program, voice, syllable, '-x')
            if phonemes:
                sung[syllable] = f'[[{phonemes}@]]'
        elif (vowels > 1 and len(letter) == 1
              and letter not in string.ascii_uppercase):
            sound = _letter_sound(program, voice, letter)
            if sound:
                sung[syllable] = f'[[{sound}]]'
    return sung


def _letter_sound(program: str, voice: str, letter: str) -> str | None:
    """The phonemes of a vowel that `program` names when it stands alone.

    They are what it says after a P, of the Latin alphabet, the Greek or
    the Cyrillic, for espeak says a letter of another alphabet in another
    voice; None if it names the letter after each, or says no vowel.
    """
    for consonant in 'pπп':
        word = consonant + letter.lower()
        ipa = _transcribe(program, voice, word, '--ipa')
        if ipa and len(_NUCLEUS.findall(ipa)) == 1:
            phonemes = _transcribe(program, voice, word, '-x')
            if phonemes:
                return phonemes.partition('p')[2]
    return None


def _transcribe(program: str, voice: str, text: str, notation: str
                ) -> str | None:
    """`text` as `program` says it in `voice`, written in `notation`.

    ``"--ipa"`` for the IPA, ``"-x"`` for espeak's phoneme mnemonics;
    None where `program` fails, as for a voice it does not have, or
    cannot be run. The lyric is then sung as written, and the singer
    says what is missing.
    """
    try:
        result = subprocess.run([program, '-q', notation, '-v', voice,
                                 text], capture_output=True, text=True)
    except OSError:
        return None
    if result.returncode:
        return None
    return ''.join(result.stdout.split())


def _edit_syllables(sung: Mapping[str, str]) -> str:
    """Perl that has eCantorix sing each syllable of `sung` as mapped.

    The engine hands ``$EDIT_SYLLABLES`` each syllable as abc2midi wrote
    it, after a space or a line break, with its punctuation; and it sings
    the part of a syllable in ``[[ ]]``, showing the rest. Each syllable
    is written as a Perl string and only ever read as one.
    """
    pairs = ', '.join(f'{_perl_string(said)} => {_perl_string(phonemes)}'
                      for said, phonemes in sung.items())
    return ('my %sung = (' + pairs + ');\n'
            '$EDIT_SYLLABLES = sub { (my $said = $_) =~ s/^\\s+|\\s+$//g; '
            '$_ .= $sung{$said} if exists $sung{$said}; };')


def _perl_string(text: str) -> str:
    """`text` as a single-quoted Perl string, in which only ``\\\\`` and
    ``\\'`` are read as anything but themselves."""
    return "'" + text.replace('\\', '\\\\').replace("'", "\\'") + "'"


def _note_length(duration: float | str) -> Fraction:
    """A note's duration in units of ``L``, as a fraction.

    A number is that many units, and a negative one ``-n`` is ``1/n``, the
    convention the ``-`` to ``/`` replacement gave it. A string is ABC's
    length notation, with ``-`` read as ``/``: ``"3/2"``, ``"/2"`` for a
    half, ``"3/"`` for three halves and ``"//"`` for a quarter.

    Raises
    ------
    ValueError
        If the duration is zero, or a string ABC cannot read as a length.
    """
    if isinstance(duration, Real):
        if duration == 0:
            raise ValueError(
                'a note cannot last no time; got a duration of 0')
        length = Fraction(float(duration)).limit_denominator(1000)
        return 1 / -length if length < 0 else length
    text = str(duration).replace('-', '/')
    written = _ABC_LENGTH.fullmatch(text)
    # The pattern also matches nothing at all, and a denominator of zero
    # is no length either: they failed reading an int, and dividing by
    # zero.
    if (not text or not written
            or (written.group(3) and not int(written.group(3)))):
        raise ValueError(
            f'{duration!r} is not a length ABC can read, such as "3/2" or '
            f'"/2"')
    numerator, slashes, denominator = written.groups()
    if not slashes:
        length = Fraction(int(numerator))
    else:
        halves = 2 ** len(slashes) if not denominator else int(denominator)
        length = Fraction(int(numerator or 1), halves)
    if length == 0:
        raise ValueError(
            f'a note cannot last no time; got a duration of {duration!r}')
    return length


#: ABC's lengths: a whole number, a fraction, or slashes that halve.
_ABC_LENGTH = re.compile(r'(\d*)(/*)(\d*)')


def unit_seconds(L: str = '1/4', Q: str | float = 120) -> Fraction:
    """How long one unit of ``L`` lasts, in seconds, at the tempo ``Q``.

    Parameters
    ----------
    L : str
        The unit note length, as ABC writes it: ``"1/4"`` for a quarter.
    Q : int or str
        The tempo. A number is that many units of ``L`` a minute, which is
        how ABC reads a bare ``Q:``; ``"1/4=120"`` is 120 quarters a minute
        whatever ``L`` is.

    Returns
    -------
    Fraction
        Seconds per unit.

    Raises
    ------
    ValueError
        If either is not what ABC writes there, or the tempo is not
        positive.

    Examples
    --------
    >>> float(unit_seconds('1/4', 120)), float(unit_seconds('1/8', '1/4=120'))
    (0.5, 0.25)
    """
    unit = _abc_fraction(L, 'L')
    if isinstance(Q, Real) and not isinstance(Q, bool):
        beat, per_minute = unit, Fraction(float(Q)).limit_denominator(1000)
    else:
        beat_text, equals, rate = str(Q).partition('=')
        if not equals:
            raise ValueError(
                f'Q must be a number or "beat=count", such as "1/4=120"; '
                f'got {Q!r}')
        beat = _abc_fraction(beat_text, 'the beat in Q')
        per_minute = _abc_fraction(rate, 'the count in Q')
    if per_minute <= 0:
        raise ValueError(f'the tempo must be positive; got Q={Q!r}')
    return Fraction(60) / per_minute * unit / beat


#: The meters ABC names rather than writes as a fraction.
_NAMED_METERS = {'C': (4, 4), 'C|': (2, 2)}

#: How loud eCantorix sings a score's first note, a note on a strong beat,
#: and any other. abc2midi gives them velocities of 105, 95 and 80, and
#: eCantorix has espeak say each syllable at amplitude velocity / 127 *
#: 200, rounded, which espeak's level follows to a twentieth of a decibel:
#: 2.34 dB from the loudest to the softest.
ACCENTS = tuple(int(velocity / 127 * 200 + 0.5)
                for velocity in (105, 95, 80))


def accents(durs: Sequence[float | str], M: str = '4/4',
            L: str = '1/4') -> list[float]:
    """How loud each note is sung, as eCantorix sings it, from 1 down.

    abc2midi accents the notes of the score :func:`sing` writes, which has
    no bar lines: the first note most, then each that starts on a strong
    beat. A strong beat comes every three of the meter's beats when they
    divide by three, every two when they divide by two, and once a bar
    otherwise: every half note in 4/4, every dotted quarter in 6/8, once
    a bar in 3/4, 5/4 and 2/2, as abc2midi 5.03 accents them.

    Parameters
    ----------
    durs : sequence
        Each note's duration, in units of ``L``, as :func:`sing` takes it.
    M, L : str
        The meter, ``"x/y"``, ``"C"`` or ``"C|"``, and the unit note length.

    Returns
    -------
    list of float
        Each note's level, relative to the first's, one of
        :data:`ACCENTS` over its first.

    Raises
    ------
    ValueError
        If ``M`` is not a meter written that way, or a duration or ``L``
        is not a length.

    Examples
    --------
    >>> [round(level, 3) for level in accents([1, 1, 1, 1], M='4/4')]
    [1.0, 0.764, 0.909, 0.764]
    """
    beats, unit = _meter(M)
    group = 3 if beats % 3 == 0 else 2 if beats % 2 == 0 else beats
    every, length = Fraction(group, unit), _abc_fraction(L, 'L')
    levels, at = [], Fraction(0)
    for index, duration in enumerate(durs):
        level = ACCENTS[0 if index == 0 else 1 if at % every == 0 else 2]
        levels.append(level / ACCENTS[0])
        at += _note_length(duration) * length
    return levels


def _meter(M: str) -> tuple[int, int]:
    """The beats in a bar of `M`, and the note each is, as integers."""
    if M in _NAMED_METERS:
        return _NAMED_METERS[M]
    beats, slash, unit = str(M).partition('/')
    if not (slash and beats.isdigit() and unit.isdigit()
            and int(beats) and int(unit)):
        raise ValueError(
            f'M must be a meter such as "4/4", "C" or "C|"; got {M!r}')
    return int(beats), int(unit)


def _abc_fraction(text: object, name: str) -> Fraction:
    """A positive fraction such as ``1/4``, for `name`, or an error."""
    try:
        value = Fraction(str(text).strip())
    except (ValueError, ZeroDivisionError):
        raise ValueError(
            f'{name} must be a fraction such as "1/4"; got {text!r}') from None
    if value <= 0:
        raise ValueError(f'{name} must be positive; got {text!r}')
    return value


def _abc_length(duration: float | str) -> str:
    """A duration in units of ``L``, as ABC writes a note's length.

    A number is written as its fraction, which is what ABC takes: 2 as
    ``2``, 0.5 as ``/2`` and 1.5 as ``3/2``, and 1, the unit, as nothing.
    It used to be written as Python prints it, so 0.5 went into the score
    as ``0.5``, which is not ABC. A negative number ``-n`` is ``1/n``, the
    convention the ``-`` to ``/`` replacement gave it. A string is ABC
    already, with ``-`` read as ``/``.
    """
    if not isinstance(duration, Real):
        # Read, so that what ABC cannot read, and zero, are refused here
        # rather than written into the score.
        _note_length(duration)
        text = str(duration).replace('-', '/')
        return '' if text == '1' else text
    length = _note_length(duration)
    if length.denominator == 1:
        return '' if length == 1 else str(length.numerator)
    numerator = '' if length.numerator == 1 else str(length.numerator)
    return f'{numerator}/{length.denominator}'


class Notes:
    """The ABC name of each MIDI note from 12 to 96.

    ABC writes middle C, MIDI 60, as ``C``, the octave above in lower
    case and further octaves with apostrophes above and commas below.
    """

    #: Filled by make_dict, which __init__ calls.
    notes_dict: dict[int, str] | None

    def __init__(self) -> None:
        self.make_dict()

    def make_dict(self) -> None:
        """Build the table from MIDI note number to ABC note name."""
        # Every name has its accidental, the natural sign included: an
        # unmarked E or B took the key's flat, so K="F" sang B as B flat.
        notes = re.findall(r'[\^=]?[a-g]', '=c^c=d^d=e=f^f=g^g=a^a=b')
        notes_ = [note.upper() for note in notes]
        notes__ = [note + "," for note in notes_]
        notes___ = [note + "," for note in notes__]
        notes____ = [note + "," for note in notes___]
        notes_u = [note + "'" for note in notes]
        notes__u = [note + "'" for note in notes_u]
        notes___u = [note + "'" for note in notes__u]
        notes_____ = [note + "," for note in notes____]
        # Four commas at MIDI 12, up to three apostrophes: MIDI 60, middle
        # C, is the fifth octave, the upper-case one with no marks.
        notes_all = notes_____ + notes____ + notes___ + notes__ + \
            notes_ + notes + notes_u + notes__u + notes___u
        # notes_all spans nine octaves, 108 names. The dictionary covers
        # MIDI 12 to 96, which is 85 of them; the remaining 23 are
        # deliberately unused. Sliced explicitly so that is a decision
        # rather than something zip does quietly.
        self.notes_dict = dict(zip(range(12, 97), notes_all[:85],
                                   strict=True))

    def convert(self, notes: Sequence[int], reference: int) -> list[str]:
        """Name each note, given in semitones above ``reference``.

        Raises
        ------
        ValueError
            If a note falls outside MIDI 12 to 96, which the table
            covers.
        """
        if self.notes_dict is None:
            self.make_dict()
        assert self.notes_dict is not None  # make_dict always assigns it
        notes_ = [reference + note for note in notes]
        outside = [note for note in notes_ if note not in self.notes_dict]
        if outside:
            raise ValueError(
                f"MIDI notes {outside} are outside the 12 to 96 that ABC "
                f"names here; move them, or change reference={reference}")
        return [self.notes_dict[note] for note in notes_]


converter = Notes()

if __name__ == '__main__':  # pragma: no cover - a manual smoke run
    print(f"sang {sing().shape[-1]} samples")
