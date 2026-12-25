"""How waveform tables are read between their entries.

`set_table_reading` is one setting for every routine that reads a table,
so what can go wrong is a routine that does not follow it, an object that
forgets which one it was made with, or a description that does not say.
What each reading computes is in `test_documented_equations.py`, routine
by routine; here it is measured against the waveforms the tables sample.
"""

import inspect
import threading

import numpy as np
import pytest

import music

RATE = 44100
STEP = 2 * np.pi / 16384
#: As many entries as no rate or frequency here divides, so that a position
#: seldom falls on one.
RANDOM = np.random.default_rng(20261225).uniform(-1, 1, 211)


def error_db(produced, exact):
    """The energy of the difference, relative to the exact sound's."""
    return 10 * np.log10(np.mean((produced - exact) ** 2)
                         / np.mean(exact ** 2))


# --- The setting -------------------------------------------------------------

def test_tables_are_read_as_mass_reads_them_unless_told_otherwise():
    assert music.get_table_reading() == "floor"


def test_set_on_its_own_line_it_lasts():
    music.set_table_reading("linear")
    assert music.get_table_reading() == "linear"


def test_blocks_nest_and_give_the_reading_back_however_they_end():
    with music.set_table_reading("linear") as reading:
        assert reading == music.get_table_reading() == "linear"
        with pytest.raises(KeyError):
            with music.set_table_reading("floor"):
                assert music.get_table_reading() == "floor"
                raise KeyError
        assert music.get_table_reading() == "linear"
    assert music.get_table_reading() == "floor"


@pytest.mark.parametrize("reading", ["cubic", "Linear", "", None, 1, True])
def test_a_reading_is_one_of_the_two(reading):
    with pytest.raises(ValueError, match=(
            "^a table is read by 'floor' or 'linear'; got "
            + repr(reading) + "$")):
        music.set_table_reading(reading)
    assert music.get_table_reading() == "floor"


def test_a_setting_never_reaches_a_thread_already_running():
    started, changed, seen = threading.Event(), threading.Event(), []

    def worker():
        started.set()
        changed.wait()
        seen.append(music.get_table_reading())

    thread = threading.Thread(target=worker)
    thread.start()
    started.wait()
    music.set_table_reading("linear")
    changed.set()
    thread.join()
    assert seen == ["floor"]


# --- What each is worth ------------------------------------------------------

@pytest.mark.parametrize("freq", [440, 443.7, 3000.7])
def test_a_line_takes_a_sine_from_79_db_of_error_to_165(freq):
    """Which is more than a 24-bit file holds, where the floor is less than
    a 16-bit one does. The floor is late by half an entry on average, which
    is a phase and no error of the waveform, so it is taken out."""
    n = np.arange(2 * RATE)
    turns = 2 * np.pi * freq * n / RATE
    late = np.sin(turns - STEP / 2)
    floor = music.note(freq, 2, music.WAVEFORM_SINE)
    assert error_db(floor, late) == pytest.approx(-79.1, abs=0.1)
    with music.set_table_reading("linear"):
        line = music.note(freq, 2, music.WAVEFORM_SINE)
    # A chord is inside its arc, so the line is a little quieter, evenly.
    quieter = 1 - STEP ** 2 / 12
    assert error_db(line, quieter * np.sin(turns)) == pytest.approx(
        -165.2, abs=0.1)


def test_a_line_makes_the_default_triangle_exact():
    n = np.arange(RATE)
    turn = n * 443.7 / RATE % 1
    triangle = 1 - np.abs(4 * turn - 2)
    with music.set_table_reading("linear"):
        assert np.abs(music.note(443.7, 1) - triangle).max() < 1e-9
    assert np.abs(music.note(443.7, 1) - triangle).max() > 1e-4


def test_a_vibrato_follows_its_own_equation_to_154_db():
    """Both of its tables read between their entries: the pattern that
    bends the pitch as much as the note's own."""
    n = np.arange(2 * RATE)
    freq = 443 * 2 ** (0.5 * np.sin(2 * np.pi * 6 * n / RATE) / 12)
    exact = np.sin(2 * np.pi * np.cumsum(freq) / RATE)
    with music.set_table_reading("linear"):
        produced = music.note_with_vibrato(443, 2, 6, 0.5,
                                           music.WAVEFORM_SINE)
    assert error_db(produced, exact) < -145


def test_a_deep_modulation_keeps_the_steps_of_neither_table():
    """The modulator's steps modulate the carrier, the more the deeper it
    swings: 7.2 kHz is as deep as the band-limited page goes."""
    turns = np.cumsum(1000 + 7200 * np.sin(
        2 * np.pi * 150 * np.arange(48000) / 48000)) / 48000
    exact = np.sin(2 * np.pi * turns)
    asked = dict(carrier_freq=1000, modulation_freq=150,
                 frequency_deviation=7200, duration=1, sample_rate=48000)
    assert error_db(music.frequency_modulation(**asked), exact) > -50
    with music.set_table_reading("linear"):
        assert error_db(music.frequency_modulation(**asked), exact) < -120


def test_a_jump_is_crossed_in_one_entry_and_the_rest_is_as_it_was():
    square = music.WAVEFORM_SQUARE
    floor = music.note(443.7, 2, square)
    with music.set_table_reading("linear"):
        line = music.note(443.7, 2, square)
    crossing = np.abs(line) < 1
    assert 0 < crossing.sum() < 30          # of 88,200, by two in 16,384
    np.testing.assert_allclose(line[~crossing], floor[~crossing], atol=0)


def test_a_position_on_an_entry_is_that_entry_either_way():
    table = RANDOM[:100]
    floor = music.note(441, 0.2, table)
    with music.set_table_reading("linear"):
        np.testing.assert_allclose(music.note(441, 0.2, table), floor,
                                   atol=1e-9)
    np.testing.assert_array_equal(floor[:100], table)


# --- Every routine follows it ------------------------------------------------

def _reads_a_table():
    for name in music.__all__:
        routine = getattr(music, name)
        if inspect.isroutine(routine) and not (
                inspect.getdoc(routine) or "").startswith("Deprecated"):
            tables = [p for p in inspect.signature(routine).parameters
                      if p.endswith("waveform_table")]
            if tables:
                yield name, tables


def test_the_sweep_finds_the_routines_that_read_tables():
    found = dict(_reads_a_table())
    assert len(found) >= 16
    assert {"note", "tremolo", "binaural_beats", "note_with_doppler"
            } <= set(found)


@pytest.mark.parametrize("name, table", [
    (name, table) for name, tables in _reads_a_table() for table in tables])
def test_every_table_of_every_routine_is_read_as_set(name, table):
    """A table of random entries is different at each fraction of one, so a
    routine that reads one its own way renders the same both ways. The
    others are flat, which no reading changes."""
    routine = getattr(music, name)
    parameters = inspect.signature(routine).parameters
    given = {p: np.ones(4) for p in parameters if p.endswith("waveform_table")}
    # A flat carrier hides how deep its frequency is bent.
    if "waveform_table" in given and table != "waveform_table":
        given["waveform_table"] = music.WAVEFORM_TRIANGULAR
    given[table] = RANDOM
    seed = {"seed": 3} if "seed" in parameters else {}
    floor = routine(duration=0.2, sample_rate=8000, **given, **seed)
    with music.set_table_reading("linear"):
        line = routine(duration=0.2, sample_rate=8000, **given, **seed)
    assert floor.shape == line.shape
    assert np.abs(line - floor).max() > 1e-6


@pytest.mark.parametrize("name", [
    "note_with_vibrato_seq_localization", "note_with_vibratos_glissandos",
    "tremolos", "trill"])
def test_a_sequence_of_notes_is_read_as_set(name):
    routine = getattr(music, name)
    floor = routine(sample_rate=8000)
    with music.set_table_reading("linear"):
        assert np.abs(routine(sample_rate=8000) - floor).max() > 1e-6


@pytest.mark.parametrize("reading", ["floor", "linear"])
def test_a_phase_that_is_no_number_is_refused_either_way(reading):
    with music.set_table_reading(reading), pytest.raises(
            ValueError, match="phase that is not a finite number"):
        music.note(np.nan, 0.1)


def test_the_band_limited_routines_read_as_they_did():
    kept = music.bandlimited_note(443.7, 0.1, "sawtooth")
    with music.set_table_reading("linear"):
        np.testing.assert_array_equal(
            music.bandlimited_note(443.7, 0.1, "sawtooth"), kept)


# --- What renders later keeps it ---------------------------------------------

def _sequence(**options):
    sequence = music.Sequencer(8000, **options)
    sequence.add_note(441.7, 0, 0.2)
    sequence.add_note(331.7, 0.2, 0.2, vibrato_freq=6, max_pitch_dev=1)
    return sequence


def _session(**options):
    session = music.StimulationSession(8000, **options)
    session.add(music.monaural_beats, 0.2, carrier_freq=331.7, beat_freq=7)
    session.add(music.frequency_modulation, 0.2, ramp=0.05)
    return session


@pytest.mark.parametrize("make", [_sequence, _session])
def test_a_piece_keeps_the_reading_it_was_made_with(make, tmp_path):
    with music.set_table_reading("linear"):
        made = make()
        line = made.render()
    assert made.table_reading == "linear"
    np.testing.assert_array_equal(made.render(), line)
    np.testing.assert_array_equal(make(table_reading="linear").render(),
                                  line)
    floor = make()
    assert floor.table_reading == "floor"
    with music.set_table_reading("linear"):
        assert np.abs(floor.render() - line).max() > 1e-6
        # What is in effect outside is what it was.
        assert music.get_table_reading() == "linear"
    made.write(str(tmp_path / "piece.wav"), bit_depth=24, normalize=False)
    np.testing.assert_allclose(
        music.read_audio(str(tmp_path / "piece.wav"), return_sample_rate=True
                         )[0], line, atol=2.0 ** -23)


@pytest.mark.parametrize("make", [_sequence, _session])
def test_a_piece_refuses_a_reading_there_is_not(make):
    with pytest.raises(ValueError, match="'floor' or 'linear'; got 'cubic'"):
        make(table_reading="cubic")


def test_a_callable_from_elsewhere_is_called_under_the_sessions_reading():
    seen = []

    def stimulus(number_of_samples, sample_rate):
        seen.append(music.get_table_reading())
        return np.zeros(number_of_samples)

    session = music.StimulationSession(8000, table_reading="linear")
    session.add(stimulus, 0.1)
    session.render()
    assert seen == ["linear"]
