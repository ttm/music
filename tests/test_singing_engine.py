"""The singing backends themselves, where they are installed.

These sing, and measure what was sung, with the measurement
``tools/compare_singing.py`` reports. Each backend's tests skip unless it
is set up with everything it needs, as the KEMAR tests skip without the
measurements; the rest of the singing tests check what is handed to the
engines without running them.
"""

import subprocess

import numpy as np
import pytest

from music.singing import bootstrap, paths, psola
import music.singing.perform as perform
from tools.compare_singing import (SCORES, cents, expected_pitches,
                                   expected_seconds, fundamental,
                                   note_pitches)


def _ecantorix_ready():
    try:
        return (paths.is_engine(paths.engine_dir())
                and not paths.missing_requirements()
                and not paths.missing_perl_modules())
    except OSError:
        return False


ECANTORIX = pytest.param("ecantorix", marks=pytest.mark.skipif(
    not _ecantorix_ready(), reason="the eCantorix engine is not installed "
    "with all it needs; run music.singing.setup_engine()"))
PSOLA = pytest.param("psola", marks=pytest.mark.skipif(
    bool(psola.missing_requirements()), reason="the psola backend needs "
    "espeak-ng and pip install 'music[singing]'"))
BACKENDS = [ECANTORIX, PSOLA]


def _at_the_pin():
    """Whether the engine is the revision the package pins, or a later one
    somebody is working on."""
    return _ecantorix_ready() and not subprocess.run(
        ["git", "-C", str(paths.engine_dir()), "merge-base",
         "--is-ancestor", bootstrap.ENGINE_REVISION, "HEAD"],
        capture_output=True).returncode


#: The engine the package pins, for what earlier ones sing wrong.
PINNED = pytest.param("ecantorix", marks=pytest.mark.skipif(
    not _at_the_pin(), reason="the eCantorix engine is not at "
    f"{bootstrap.ENGINE_REVISION}; music.singing.setup_engine() brings it "
    "there"))


def _midi(hertz):
    return 69 + 12 * np.log2(hertz / 440)


@pytest.fixture(scope="module")
def sung():
    """Each score each backend has sung, rendered once."""
    cache = {}

    def render(backend, name):
        if (backend, name) not in cache:
            cache[backend, name] = perform.sing(backend=backend,
                                                **SCORES[name])
        return cache[backend, name]
    return render


@pytest.mark.parametrize("backend", BACKENDS)
def test_the_engine_sings_reference_plus_note_plus_transpose(backend, sung):
    """Middle C up an octave at transpose=0. eCantorix never read the
    transposition, and the score was an octave high, so these came out at
    130 and 261 Hz whatever was asked."""
    score = SCORES["octave"]
    pitches = note_pitches(sung(backend, "octave"), expected_seconds(score))
    assert [round(float(_midi(p))) for p in pitches] == [60, 64, 67, 72, 60]
    assert all(abs(cents(p, e)) < 35 for p, e
               in zip(pitches, expected_pitches(score)))


@pytest.mark.parametrize("backend", BACKENDS)
def test_the_default_sings_an_octave_below_the_score(backend):
    """Where every note used to be sung: reference + note - 12."""
    sound = perform.sing(text="laa", notes=(0,), durs=(8,), backend=backend)
    pitch, = note_pitches(sound, [4.0])
    assert _midi(pitch) == pytest.approx(48, abs=0.35)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("name", ["mary", "quick", "test song"])
def test_every_note_is_in_tune_and_the_line_as_long_as_its_score(
        backend, name, sung):
    score = SCORES[name]
    sound = sung(backend, name)
    seconds = expected_seconds(score)
    assert abs(len(sound) / 44100 - sum(seconds)) < 0.01
    pitches = note_pitches(sound, seconds)
    measured = [(p, e) for p, e in zip(pitches, expected_pitches(score))
                if p is not None]
    assert len(measured) >= len(pitches) - 1
    assert all(abs(cents(p, e)) < 35 for p, e in measured)


@pytest.mark.parametrize("backend", BACKENDS)
def test_each_syllable_lands_on_its_note_after_held_ones_and_a_rest(
        backend, sung):
    """A rest after a held syllable, which abc2midi dropped: eCantorix sang
    "how" on the rest's note, and every syllable after it a note early.
    These are the notes each syllable starts on; the next tests ask for
    those it is held over."""
    score = SCORES["held"]
    pitches = note_pitches(sung(backend, "held"), expected_seconds(score))
    expected = expected_pitches(score)
    for index in (0, 1, 2, 4, 7, 8, 9, 10):
        assert abs(cents(pitches[index], expected[index])) < 35, index


@pytest.mark.parametrize("backend", [PINNED, PSOLA])
def test_the_notes_held_in_a_song_are_in_tune_and_its_rest_silent(backend,
                                                                  sung):
    score = SCORES["held"]
    sound, seconds = sung(backend, "held"), expected_seconds(score)
    pitches, expected = note_pitches(sound, seconds), expected_pitches(score)
    # PSOLA holds the vowel of "grace", and eCantorix says the word once and
    # stretches it, so its second note is the "ce", which has no pitch.
    for index in (3, 5) if backend == "psola" else (3,):
        assert abs(cents(pitches[index], expected[index])) < 35, index
    # By its level, for a file sox writes holds the noise it rounds with.
    edges = np.round(np.cumsum([0] + seconds) * 44100).astype(int)
    levels = [np.sqrt(np.mean(note ** 2))
              for note in np.split(sound, edges[1:-1])]
    assert levels[6] < max(levels) / 100


@pytest.mark.parametrize("backend", [PINNED, PSOLA])
@pytest.mark.parametrize("notes, durs", [
    ((0, 7, 5, 12, 4, 0), (1, 2, 1, 1, 1, 2)),
    ((12, 5, 5, 9, 0, 7), (2, 1, 1, 1, 2, 1))])
def test_a_syllable_is_in_tune_on_every_note_it_is_held_over(backend, notes,
                                                             durs):
    """Up, down and level, by as much as an octave. eCantorix bent each note
    from the average of them all, where sox bends it from the one before,
    so all but the first missed, by as much as nine semitones."""
    score = dict(text="la____ la", notes=notes, durs=durs, Q=90)
    pitches = note_pitches(perform.sing(backend=backend, **score),
                           expected_seconds(score))
    assert None not in pitches
    assert all(abs(cents(p, e)) < 35
               for p, e in zip(pitches, expected_pitches(score)))


@pytest.mark.parametrize("backend", [PINNED, PSOLA])
@pytest.mark.parametrize("text, notes, lang", [
    ("la", (0,), "en"), ("la__", (0, 7, 5), "en"),
    ("la_ la", (4, 0, 2), "en"), ("é", (0,), "fr"), ("É,", (0,), "pt-br"),
    ("έ-λα", (0, 4), "el")])
def test_a_syllable_with_a_voice_throughout_is_sung_with_one(backend, text,
                                                             notes, lang):
    """abc2midi writes "note track" in the score's MIDI, as it writes the
    lyric, and eCantorix sang it for the first syllable of a line with fewer
    syllables than labels: a stop, a hiss and a click where "la" has a voice
    from end to end. And espeak names an accented letter that stands alone,
    so both backends sang "e accent aigu" for "é"."""
    sound = perform.sing(text=text, notes=notes, durs=(2,) * len(notes),
                         lang=lang, backend=backend)
    second = 44100
    windows = [sound[at:at + second // 10]
               for note in range(len(notes))
               for at in range(note * second + second // 10,
                               note * second + 4 * second // 5,
                               second // 20)]
    assert None not in [fundamental(window) for window in windows]


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_blank_note_is_silent_first_and_between_syllables(backend):
    """ABC writes one as "*", and eCantorix held the syllable before over
    it, or said "X:1", the number of the tune, where there was none."""
    sound = perform.sing(text="* la * la", notes=(0, 2, 4, 5),
                         durs=(1, 1, 1, 1), backend=backend)
    first, la, between, last = [
        np.sqrt(np.mean(note ** 2)) for note in np.array_split(sound, 4)]
    assert max(first, between) < min(la, last) / 100


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_score_in_eighths_is_sung_at_its_tempo(backend, sung):
    """abc2midi read a bare Q:240 as quarters a minute, not the eighths
    the score is written in, and eCantorix sang it in half its time."""
    score = SCORES["eighths"]
    sound = sung(backend, "eighths")
    seconds = expected_seconds(score)
    assert abs(len(sound) / 44100 - sum(seconds)) < 0.01
    pitches = note_pitches(sound, seconds)
    assert all(p is not None and abs(cents(p, e)) < 35
               for p, e in zip(pitches, expected_pitches(score)))


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_long_note_is_sung_to_its_end(backend):
    """Praat's overlap-add stops at three times the length of the sound it
    is given, so the psola backend sang a four-second "laa" for one
    second and left the rest silent."""
    sound = perform.sing(text="laa", notes=(9,), durs=(8,), backend=backend)

    def level(start, end):
        part = sound[int(start * 44100):int(end * 44100)]
        return float(np.sqrt(np.mean(part ** 2)))

    assert level(3.0, 3.5) > 0.1 * level(0.25, 0.75)


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_syllable_said_as_a_consonant_alone_is_sung(backend):
    """espeak says French "ques" as a bare /k/, 41 ms long: the psola
    backend stopped there, too short for Praat to find a pitch in, and
    neither backend had a vowel to sing the note on. A singer sings the
    silent e, and so do both."""
    sound = perform.sing(text="Jac-ques", notes=(4, 0), durs=(1, 1),
                         lang="fr", backend=backend)
    assert abs(len(sound) / 44100 - 1) < 0.01
    jac, ques = note_pitches(sound, [0.5, 0.5])
    assert ques is not None and abs(cents(ques, 130.81)) < 35


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("key", ["F", "Bb"])
def test_the_key_changes_no_note(backend, key):
    """E and B were written without their natural sign, so eCantorix sang
    them flat in a key with flats: B flat for B in F, and E flat too in
    B flat."""
    sound = perform.sing(text="la la la", notes=(4, 11, 5), durs=(2, 2, 2),
                         K=key, backend=backend)
    pitches = note_pitches(sound, [1.0, 1.0, 1.0])
    expected = [164.81, 246.94, 174.61]
    assert all(abs(cents(p, e)) < 35 for p, e in zip(pitches, expected))


@pytest.mark.parametrize("backend", BACKENDS)
def test_the_language_reaches_the_voice(backend, sung):
    english = perform.sing(backend=backend, **dict(SCORES["german"],
                                                   lang="en"))
    german = sung(backend, "german")
    assert english.shape != german.shape or not np.allclose(english, german)


_FLITE = pytest.mark.skipif(
    not (psola.shutil.which("flite") and psola.shutil.which("bc")),
    reason="the flite effect runs flite, and eCantorix bc too")


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("effect, lang", [
    pytest.param("flite", "slt", marks=_FLITE), ("tremolo", "en"),
    ("melt", "en")])
def test_every_effect_renders_in_tune(backend, effect, lang):
    """eCantorix's effects' files are in the engine's examples, which were
    not where the configuration loaded them from, and melt also needs a
    copy of espeak's data, which the engine's Makefile made from a Linux
    path. The psola backend makes them itself. Tremolo and melt ring a
    second past the line, in stereo."""
    sound = perform.sing(text="laa", notes=(0,), durs=(4,), effect=effect,
                         lang=lang, backend=backend)
    if effect == "flite":
        assert sound.ndim == 1 and abs(len(sound) / 44100 - 2) < 0.01
    else:
        assert sound.shape[0] == 2
        assert abs(sound.shape[1] / 44100 - 3) < 0.01
    assert np.abs(sound).max() == pytest.approx(1)
    mono = sound.mean(axis=0) if sound.ndim == 2 else sound
    pitch, = note_pitches(mono[:2 * 44100], [2.0])
    assert abs(cents(pitch, 130.81)) < 35


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("effect", ["tremolo", "melt"])
def test_the_tremolo_is_nine_hertz(backend, effect):
    """sox's ``tremolo 9 50``, which eCantorix runs, and the package's
    tremolo the psola backend runs at its rate and depth."""
    sound = perform.sing(text="laa", notes=(0,), durs=(8,), effect=effect,
                         backend=backend).mean(axis=0)
    held = sound[int(0.6 * 44100):int(3.4 * 44100)]
    level = np.sqrt(np.convolve(held ** 2, np.ones(441) / 441, "same"))
    level = level[::100] - level[::100].mean()
    rates = np.fft.rfftfreq(len(level), 100 / 44100)
    strength = np.abs(np.fft.rfft(level * np.hanning(len(level))))
    band = (rates > 2) & (rates < 30)
    assert rates[band][np.argmax(strength[band])] == pytest.approx(9, abs=0.6)


@pytest.mark.skipif(bool(psola.missing_requirements("flite")),
                    reason="the psola backend's flite effect runs flite")
def test_psola_s_flite_sings_in_tune_in_every_voice():
    """eCantorix's flite effect, in flite's rms voice, which its own
    example sings with, sings every note near 90 Hz, whatever the score
    asks: 6.5 semitones flat at C3, 18.5 at C4. PSOLA holds each to its
    note whatever the voice."""
    for voice in ("rms", "slt", "kal"):
        sound = perform.sing(text="la la", notes=(0, 12), durs=(2, 2),
                             effect="flite", lang=voice)
        for pitch, expected in zip(note_pitches(sound, [1.0, 1.0]),
                                   [130.81, 261.63]):
            assert abs(cents(pitch, expected)) < 35


@pytest.mark.skipif("praat-parselmouth" in psola.missing_requirements(),
                    reason="Praat finds the pitch the nucleus reads")
def test_psola_holds_the_loud_voiced_middle_of_a_real_sound():
    """A long note holds the strong middle of a syllable's vowel: not a
    loud noise before it, nor the weak voicing around it."""
    import parselmouth

    rate = 22050
    times = np.arange(rate) / rate
    tone = np.sin(2 * np.pi * 120 * times)
    signal = tone * np.where((times > 0.3) & (times < 0.7), 1.0, 0.1)
    signal[:2205] = np.random.default_rng(17).normal(0, 2, 2205)
    start, end = psola._nucleus(parselmouth.Sound(signal, rate))
    assert 0.3 < start < 0.4
    assert 0.6 < end < 0.7


def _texts_and_notes(midi):
    """The texts of a standard MIDI file, and the velocity of each note it
    starts, in order."""
    data, found = midi.read_bytes(), []
    at = 8 + int.from_bytes(data[4:8], "big")
    while at < len(data):
        size = int.from_bytes(data[at + 4:at + 8], "big")
        body, at, i, status = data[at + 8:at + 8 + size], at + 8 + size, 0, 0
        while i < len(body):
            while body[i] & 0x80:   # the delta time, a variable length
                i += 1
            i += 1
            if body[i] & 0x80:
                status, i = body[i], i + 1
            if status in (0xFF, 0xF0, 0xF7):
                is_text = status == 0xFF and body[i] == 1
                i += status == 0xFF
                length = 0
                while body[i] & 0x80:
                    length, i = (length << 7) | (body[i] & 0x7F), i + 1
                length, i = (length << 7) | body[i], i + 1
                if is_text:
                    found.append(body[i:i + length].decode())
                i += length
            else:
                if status & 0xF0 == 0x90 and body[i + 1]:
                    found.append(body[i + 1])
                i += 1 if status & 0xF0 in (0xC0, 0xD0) else 2
    return found


@pytest.mark.skipif(not psola.shutil.which("abc2midi"),
                    reason="the accents are abc2midi's")
@pytest.mark.parametrize("M, L, durs", [
    (M, "1/8", [1, 2, 1, 1, "3/2", 0.5, 1, 3, 1, 1, 2, 1, 1, 1, 4])
    for M in ("4/4", "3/4", "2/4", "2/2", "6/8", "9/8", "12/8", "3/8",
              "5/4", "7/8", "C", "C|", "6/4", "3/2", "4/2", "10/8")])
def test_psola_accents_the_notes_abc2midi_does(tmp_path, M, L, durs):
    """The velocities abc2midi gives the score sing() writes for
    eCantorix, read from its MIDI, are the accents psola sings."""
    import subprocess

    score = tmp_path / "achant.abc"
    score.write_text(f"X:1\nT:t\nM:{M}\nL:{L}\nQ:120\nV:1\nK:C\n"
                     + perform.translate_to_abc([0] * len(durs), durs, 60)
                     + "\nw: " + " ".join(["la"] * len(durs)))
    subprocess.run(["abc2midi", str(score), "0", "-o",
                    str(tmp_path / "achant.mid")], capture_output=True,
                   check=True)
    velocity = {105: perform.ACCENTS[0], 95: perform.ACCENTS[1],
                80: perform.ACCENTS[2]}
    levels = [velocity[v] / perform.ACCENTS[0]
              for v in _texts_and_notes(tmp_path / "achant.mid")
              if not isinstance(v, str)]
    assert perform.accents(durs, M, L) == pytest.approx(levels)


@pytest.mark.skipif(not psola.shutil.which("abc2midi"),
                    reason="abc2midi puts the syllables on the notes")
@pytest.mark.parametrize("text", [
    "A-ma-zing_ grace,_ , how sweet the sound", "Si_-lent_ night,_ — ,_ all",
    "* la * la_ *", "la | la| & la", "la% 2 la_ 3-'n la-4 % la",
    "la… la… , la…", "न-मस्-ते, खंड ते", "é-toi-le, ça_ e\u0301-té",
    "in~the_ la ~ la", "\\la la\\-la* * “Oh”-“oh”", "J’ai I’ll-’tis"])
def test_abc2midi_puts_a_syllable_on_the_notes_psola_sings_it_on(
        tmp_path, monkeypatch, text):
    """Read from the MIDI it makes of the score sing() writes for
    eCantorix: the syllables, a rest an empty one, and the notes of each."""
    monkeypatch.setattr(perform, "cache_dir", lambda: tmp_path)
    held = psola.held_syllables(text)
    count = sum(notes for _, notes in held)
    perform.write_abc(text, [0] * count, [1] * count)
    subprocess.run(["abc2midi", "achant.abc", "-o", "achant.mid"],
                   cwd=tmp_path, capture_output=True, check=True)
    sung = []
    for found in _texts_and_notes(tmp_path / "achant.mid"):
        if isinstance(found, str):
            sung.append([psola._clean(found), 0])
        else:
            sung[-1][1] += 1
    # The labels ahead of the words have no notes.
    assert [syllable for syllable in sung if syllable[1]] == [
        [psola._clean(syllable), notes] for syllable, notes in held]


@pytest.mark.skipif(not (_ecantorix_ready()
                         and not psola.missing_requirements()),
                    reason="comparing needs both backends")
def test_the_two_backends_sing_the_same_notes(sung):
    """The comparison the psola backend exists for: the same score, the
    same pitches, the same length."""
    score = SCORES["mary"]
    seconds = expected_seconds(score)
    ecantorix = sung("ecantorix", "mary")
    ours = sung("psola", "mary")
    assert abs(len(ecantorix) - len(ours)) < 0.01 * 44100
    for one, other in zip(note_pitches(ecantorix, seconds),
                          note_pitches(ours, seconds)):
        assert abs(cents(one, other)) < 50
