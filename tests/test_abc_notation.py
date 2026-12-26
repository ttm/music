"""Turning notes and durations into ABC notation.

The singing engine is a Perl program that cannot run in CI, but everything
this package does *before* handing over to it is pure string generation.
"""

import numpy as np
import pytest

import music.singing.paths as paths
import music.singing.perform as perform
from _singing_stub import fake_run


@pytest.fixture
def cache(tmp_path, monkeypatch):
    """Point the engine at a writable scratch directory."""
    engine = tmp_path / "engine"
    (engine / "cache").mkdir(parents=True)
    monkeypatch.setenv(paths.ENV_VAR, str(engine))
    return engine / "cache"


# --------------------------------------------------------------------------
# Pitch names
# --------------------------------------------------------------------------

def test_semitones_become_abc_pitch_names():
    """Relative to a reference of 60, zero is middle C, which ABC writes
    in upper case. These said lower case, which is the octave above: the
    table was an octave high and so was every score."""
    assert perform.converter.convert((0, 4, 7, 12), 60) == \
        ["=C", "=E", "=G", "=c"]


def test_octaves_change_case_and_add_marks():
    """ABC writes the octave above middle C in lower case, and marks the
    ones below with commas."""
    assert perform.converter.convert((-12, 0, 12), 60) == ["=C,", "=C", "=c"]


def test_the_dictionary_is_rebuilt_if_it_goes_missing():
    notes = perform.Notes()
    notes.notes_dict = None
    assert notes.convert((0,), 60) == ["=C"]


# --------------------------------------------------------------------------
# Durations
# --------------------------------------------------------------------------

def test_a_duration_of_one_is_left_implicit():
    """ABC takes the unit length as the default, so 1 is written as
    nothing."""
    assert perform.translate_to_abc((0,), (1,), 60) == "=C"


def test_other_durations_follow_their_note():
    assert perform.translate_to_abc((0, 4), (1, 2), 60) == "=C=E2"


def test_a_negative_duration_becomes_a_division():
    """`-2` is written `/2`, ABC's notation for a half-length note."""
    assert perform.translate_to_abc((0,), (-2,), 60) == "=C/2"


# --------------------------------------------------------------------------
# The .abc file
# --------------------------------------------------------------------------

def test_write_abc_emits_a_well_formed_header(cache):
    perform.write_abc("la la", (0, 4), (1, 1), M="3/4", L="1/8", Q=90, K="G")

    written = (cache / "achant.abc").read_text()
    assert written.startswith("X:1\n")
    for field in ("M:3/4", "L:1/8", "Q:1/8=90", "V:1", "K:G"):
        assert field in written


def test_write_abc_carries_the_lyric_line(cache):
    perform.write_abc("hey ma bro", (0, 4, 7), (1, 1, 1))
    written = (cache / "achant.abc").read_text()
    assert written.rstrip().endswith("w: hey ma bro")
    assert "=C=E=G" in written


def test_write_abc_writes_the_lyric_for_abc2midi_to_align(cache):
    perform.write_abc("A-ma-zing_ , grace", (2, 7, 11, 7, 0, 11),
                      (1, 1, 1, 1, 1, 1))
    written = (cache / "achant.abc").read_text()
    assert written.endswith("\nw: A-ma-zing_ ~, grace")


@pytest.mark.parametrize("text, written", [
    # abc2midi dropped a rest after a held syllable: "grace" was sung on
    # the rest's note, and every syllable after it a note early.
    ("A-ma-zing_ , grace", "A-ma-zing_ ~, grace"),
    ("peace,_ , Sleep", "peace,_ ~, Sleep"),
    ("la-, la", "la-~, la"),
    ("la — la, !? la", "la ~, la, ~, la"),
    ("la ,_ la", "la ~,_ la"),
    # A hyphen after an underscore is an empty syllable to abc2midi, a
    # note more; before it, the same hold as the psola backend reads.
    ("Si_-lent night", "Si-_lent night"),
    ("zing__-a", "zing-__a"),
    # eCantorix held the syllable before over the note of a "*", which ABC
    # reads as a blank, and said a sign aloud; and abc2midi put no syllable
    # after a "|" on its note, waiting for a bar the score does not have.
    ("* la * la", "~, la ~, la"), ("la | la", "la ~, la"),
    ("la & la + la", "la ~, la ~, la"), ("la_* la", "la_~, la"),
    ("la ~ la \\- la", "la ~, la ~,- la"),
    ("la* la| la\\ well\\-known 50% la", "la la la well-known ~50 la"),
    # abc2midi drops a syllable's beginning up to its first letter, the
    # whole of a number, after a hyphen or a held syllable.
    ("la_ 2 'tis-'t", "la_ ~2 ~'tis-~'t"), ("“Oh” la", "~“Oh” la"),
    # It pairs a byte from 0xA1 up with the next, so the last of "la…", or
    # of "न", would take the space or the hyphen after it: it has one to take.
    # The last of "ड" is 0xA1 itself.
    ("la… la…", "la…  la… "), ("न-मस्-ते", "न -मस्-ते"),
    ("खंड ते", "खंड  ते"),
    # Other syllables are left as they are, but for an accent typed after
    # its letter, and so are two words a tilde has sung on one note.
    ("Jac-ques, dor-mez vous?", "Jac-ques, dor-mez vous?"),
    ("cop-pa jam-me jà", "cop-pa jam-me jà"), ("e\u0301-te\u0301", "é-té"),
    ("in~the la", "in~the la"),
    ("", ""),
])
def test_the_lyric_is_written_as_abc2midi_aligns_what_psola_sings(text,
                                                                  written):
    assert perform.abc_lyric(text) == written


@pytest.mark.parametrize("L, Q, written", [
    ("1/4", 120, "1/4=120"), ("1/8", 160, "1/8=160"),
    ("1/8", 160.0, "1/8=160"), ("1/4", 112.5, "1/4=112.5"),
    ("1/8", "3/8=54", "3/8=54"), ("1/4", "1/4=120", "1/4=120"),
])
def test_a_tempo_is_written_with_its_beat(L, Q, written):
    """abc2midi reads a bare Q:160 as 160 quarters a minute whatever L is,
    where ABC and the psola backend read 160 units of L: eCantorix sang a
    score in eighths twice as fast."""
    assert perform._abc_tempo(L, Q) == written


def test_write_abc_writes_the_tempo_with_its_beat(cache):
    perform.write_abc("la", (0,), (1,), L="1/8", Q=160)
    assert "\nL:1/8\nQ:1/8=160\n" in (cache / "achant.abc").read_text()


# --------------------------------------------------------------------------
# sing()'s own branches
# --------------------------------------------------------------------------

@pytest.mark.parametrize("effect, expected", [
    ("flite", "flite.inc"),
    ("flint", "flite.inc"),
    ("tremolo", "tremolo.inc"),
    ("melt", "melt.inc"),
])
def test_each_effect_selects_its_include(cache, effect, expected,
                                         monkeypatch):
    """The effect names an extra voice for the engine to `do`. What the
    flite effect needs installed is checked in test_singing_audit.py."""
    monkeypatch.setattr(perform, "_require_flite", lambda lang: None)
    engine = cache.parent
    (engine / "Makefile").write_text("all:\n\ttrue\n")
    monkeypatch.setattr(paths, "missing_requirements", lambda: [])
    monkeypatch.setattr(paths, "missing_perl_modules", lambda: [])
    monkeypatch.setattr(perform.subprocess, "run", fake_run(cache))
    monkeypatch.setattr(perform.sf, "read",
                        lambda path, dtype=None: (np.zeros(4), 44100))

    perform.sing(effect=effect, backend="ecantorix")

    assert expected in (cache / "achant.conf").read_text()


def test_the_language_and_transposition_reach_the_conf(cache, monkeypatch):
    engine = cache.parent
    (engine / "Makefile").write_text("all:\n\ttrue\n")
    monkeypatch.setattr(paths, "missing_requirements", lambda: [])
    monkeypatch.setattr(paths, "missing_perl_modules", lambda: [])
    monkeypatch.setattr(perform.subprocess, "run", fake_run(cache))
    monkeypatch.setattr(perform.sf, "read",
                        lambda path, dtype=None: (np.zeros(4), 44100))

    perform.sing(lang="pt", transpose=-24, backend="ecantorix")

    conf = (cache / "achant.conf").read_text()
    assert '$ESPEAK_VOICE = "pt";' in conf
    assert "$ESPEAK_TRANSPOSE = -24;" in conf


def test_sing_returns_normalized_samples(cache, monkeypatch):
    engine = cache.parent
    (engine / "Makefile").write_text("all:\n\ttrue\n")
    monkeypatch.setattr(paths, "missing_requirements", lambda: [])
    monkeypatch.setattr(paths, "missing_perl_modules", lambda: [])
    monkeypatch.setattr(perform.subprocess, "run", fake_run(cache))
    monkeypatch.setattr(perform.sf, "read",
                        lambda path, dtype=None: (np.array([0.0, 1.0, 2.0]),
                                                  44100))

    out = perform.sing(backend="ecantorix")

    assert np.allclose(out, [-1.0, 0.0, 1.0])


def test_sing_rejects_a_render_at_the_wrong_sample_rate(cache, monkeypatch):
    """The engine is expected to produce 44100 Hz; anything else would be
    silently the wrong pitch."""
    engine = cache.parent
    (engine / "Makefile").write_text("all:\n\ttrue\n")
    monkeypatch.setattr(paths, "missing_requirements", lambda: [])
    monkeypatch.setattr(paths, "missing_perl_modules", lambda: [])
    monkeypatch.setattr(perform.subprocess, "run", fake_run(cache))
    monkeypatch.setattr(perform.sf, "read",
                        lambda path, dtype=None: (np.zeros(4), 22050))

    with pytest.raises(RuntimeError, match="44100"):
        perform.sing(backend="ecantorix")


def test_translate_to_abc_rejects_a_length_mismatch():
    """Regression: notes and durations were zipped, so the tail of
    whichever was longer vanished. Five notes with three durations
    produced a three-note score, and since write_abc appends the lyric
    line separately, the words then pointed at notes that were gone."""
    from music.singing.perform import translate_to_abc

    assert translate_to_abc([0, 2, 4], [1, 1, 1], reference=60) == "=C=D=E"

    with pytest.raises(ValueError, match="5 notes and 3 durations"):
        translate_to_abc([0, 2, 4, 5, 7], [1, 1, 1], reference=60)

    with pytest.raises(ValueError, match="2 notes and 5 durations"):
        translate_to_abc([0, 2], [1, 1, 1, 1, 1], reference=60)


def test_the_note_dictionary_covers_the_midi_range_it_claims():
    """The nine octaves of names are longer than the MIDI range the
    dictionary maps, and the surplus is sliced off deliberately."""
    from music.singing.perform import Notes

    notes = Notes()
    assert len(notes.notes_dict) == 85
    assert min(notes.notes_dict) == 12
    assert max(notes.notes_dict) == 96


@pytest.mark.parametrize("notes, reference", [((40,), 60), ((0,), 5)])
def test_a_note_outside_the_table_is_refused_by_name(notes, reference):
    """It raised KeyError with the bare MIDI number."""
    with pytest.raises(ValueError, match="outside the 12 to 96"):
        perform.translate_to_abc(notes, [1], reference)
