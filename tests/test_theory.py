"""Scales, chords and the harmonic series, against the article that gives them.

`notesInMusic.tex` is the MASS companion paper. Its equations ``eq:escSim``,
``eq:escalas``, ``eq:relacaoDia``, ``eq:escalasMenores``,
``eq:serieHarmonica`` and ``eq:triades`` are what `music.theory` implements,
and these are the checks.

References
----------
.. [1] Fabbri, Renato, et al. "Musical elements in the discrete-time
       representation of sound." arXiv preprint arXiv:abs/1412.6853 (2017)
"""

import math

import numpy as np
import pytest

import music
from music.theory import scales


# --------------------------------------------------------------------------
# eq:escalas and eq:escalasMenores -- the scales, as written
# --------------------------------------------------------------------------

@pytest.mark.parametrize("name, degrees", [
    ("aeolian", (0, 2, 3, 5, 7, 8, 10)),
    ("locrian", (0, 1, 3, 5, 6, 8, 10)),
    ("ionian", (0, 2, 4, 5, 7, 9, 11)),
    ("dorian", (0, 2, 3, 5, 7, 9, 10)),
    ("phrygian", (0, 1, 3, 5, 7, 8, 10)),
    ("lydian", (0, 2, 4, 6, 7, 9, 11)),
    ("mixolydian", (0, 2, 4, 5, 7, 9, 10)),
])
def test_the_modes_are_the_degrees_equation_escalas_lists(name, degrees):
    assert music.scale(name) == degrees


@pytest.mark.parametrize("name, degrees", [
    ("natural minor", (0, 2, 3, 5, 7, 8, 10)),
    ("harmonic minor", (0, 2, 3, 5, 7, 8, 11)),
    ("melodic minor", (0, 2, 3, 5, 7, 9, 11, 12, 10, 8, 7, 5, 3, 2, 0)),
])
def test_the_minor_scales_are_equation_escalasmenores(name, degrees):
    assert music.scale(name) == degrees


def test_the_two_scales_the_article_names_twice_are_one_scale_each():
    """"aeolian = natural minor scale" and "ionian = major scale"."""
    assert music.scale("major") == music.scale("ionian")
    assert music.scale("minor") == music.scale("aeolian")
    assert music.scale("minor") == music.scale("natural minor")


def test_the_melodic_minor_rises_one_way_and_falls_another():
    """Fifteen degrees, not seven: the article writes both directions."""
    melodic = music.scale("melodic minor")
    assert len(melodic) == 15
    rising, falling = melodic[:8], melodic[7:]
    assert list(rising) == sorted(rising)
    assert list(falling) == sorted(falling, reverse=True)
    # It rises through the major sixth and seventh and falls through the
    # minor ones, which is the whole point of it.
    assert 9 in rising and 11 in rising
    assert 8 in falling and 10 in falling


# --------------------------------------------------------------------------
# eq:escSim -- the five symmetric divisions of the octave
# --------------------------------------------------------------------------

@pytest.mark.parametrize("name, step, degrees", [
    ("chromatic", 1, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)),
    ("whole tones", 2, (0, 2, 4, 6, 8, 10)),
    ("minor thirds", 3, (0, 3, 6, 9)),
    ("major thirds", 4, (0, 4, 8)),
    ("tritones", 6, (0, 6)),
])
def test_the_symmetric_scales_are_equation_escsim_s(name, step, degrees):
    """E = {step * i}, up to the octave: the last column of the equation
    against the one before it, which lists the degrees."""
    assert music.scale(name) == degrees
    assert degrees == tuple(step * i for i in range(12 // step))
    # What makes it symmetric: moved by its own step, it is itself again.
    assert {(degree + step) % 12 for degree in degrees} == set(degrees)
    # And what sets it apart: by a smaller one, it is not.
    for smaller in range(1, step):
        assert {(degree + smaller) % 12
                for degree in degrees} != set(degrees)


def test_the_symmetric_scales_are_the_article_s_five_and_no_other():
    """"There are 5 perfectly symmetric divisions of the octave": one for
    each divisor of twelve but twelve itself, the octave undivided."""
    assert {len(degrees) for degrees in scales.SYMMETRIC_SCALES.values()} \
        == {12 // step for step in range(1, 12) if 12 % step == 0}
    assert len(scales.SYMMETRIC_SCALES) == 5


def test_the_article_s_own_note_of_the_whole_tone_scale():
    """"The third note of the whole tone scale with f_0 = 200 Hz" is at
    2 ** (4 / 12) * 200, which it gives as 251.98 Hz."""
    third = music.pitch_to_freq(200, music.scale("whole tones"))[2]
    assert third == pytest.approx(251.98, abs=0.005)


# --------------------------------------------------------------------------
# eq:relacaoDia -- one step pattern, rotated
# --------------------------------------------------------------------------

def test_the_steps_are_the_pattern_equation_relacaodia_gives():
    assert scales.DIATONIC_STEPS == (2, 2, 1, 2, 2, 2, 1)
    assert sum(scales.DIATONIC_STEPS) == 12       # they close an octave


@pytest.mark.parametrize("kappa, name", [
    (0, "dorian"), (1, "phrygian"), (2, "lydian"), (3, "mixolydian"),
    (4, "aeolian"), (5, "locrian"), (6, "ionian"),
])
def test_every_mode_is_one_rotation_of_that_pattern(kappa, name):
    """e_0 = 0, e_i = d[(i + kappa) % 7] + e_(i-1), for each of the seven.

    This is the content of the equation: the seven modes are not seven
    facts but one pattern read from seven places.
    """
    assert music.mode_by_rotation(kappa) == music.scale(name)


def test_the_rotations_are_exactly_the_seven_modes_and_nothing_else():
    generated = {music.mode_by_rotation(k) for k in range(7)}
    assert generated == set(scales.MODES.values())
    assert len(generated) == 7


def test_the_rotation_wraps_so_any_integer_names_a_mode():
    for kappa in (-8, -1, 7, 15):
        assert music.mode_by_rotation(kappa) == music.mode_by_rotation(
            kappa % 7)


# --------------------------------------------------------------------------
# eq:serieHarmonica -- the harmonic series
# --------------------------------------------------------------------------

@pytest.mark.parametrize("partial", range(1, 21))
def test_the_harmonic_series_is_twelve_log_two_of_the_partial(partial):
    """The n-th partial is 12 log2(n) semitones above the fundamental."""
    assert music.harmonic_series(partial)[-1] == pytest.approx(
        12 * math.log2(partial))


def test_the_octaves_of_the_series_are_exact_and_nothing_else_is():
    series = music.harmonic_series(20)
    for partial in (1, 2, 4, 8, 16):
        assert series[partial - 1] == pytest.approx(
            12 * math.log2(partial), abs=1e-12)
        assert series[partial - 1] == round(series[partial - 1])
    for partial in (3, 5, 6, 7, 9, 11, 13):
        assert series[partial - 1] != round(series[partial - 1])


def test_the_series_disagrees_with_equal_temperament_where_it_is_known_to():
    """Two cents sharp at the fifth, thirty-one flat at the seventh."""
    series = music.harmonic_series(8)
    assert series[2] - 19 == pytest.approx(0.02, abs=0.005)   # the fifth
    assert series[6] - 34 == pytest.approx(-0.31, abs=0.005)  # the seventh


def test_the_printed_table_is_the_computed_series_but_for_one_digit():
    """Nineteen of twenty agree; the sixth is a typo. See DISCREPANCIES.md.

    ``eq:serieHarmonica`` prints the sixth partial as ``31 + 0.2``. The
    exact value is 31.02, which ``31 + 0.02`` gives, and the same ``+0.02``
    appears at the third partial, an octave below it.
    """
    printed = scales.HARMONIC_SERIES_AS_PRINTED
    computed = music.harmonic_series(len(printed))
    assert len(printed) == 20

    off = [n for n, (a, b) in enumerate(zip(printed, computed), start=1)
           if abs(a - b) > 0.006]
    assert off == [6]
    assert printed[5] == pytest.approx(31.2)
    assert computed[5] == pytest.approx(31.02, abs=0.005)
    assert 31 + 0.02 == pytest.approx(computed[5], abs=0.005)


def test_the_series_is_not_capped_at_the_twenty_the_article_tabulates():
    assert len(music.harmonic_series(64)) == 64
    assert music.harmonic_series(64)[-1] == pytest.approx(12 * math.log2(64))


def test_a_partial_below_the_first_is_refused():
    with pytest.raises(ValueError, match="at least 1"):
        music.harmonic_series(0)


# --------------------------------------------------------------------------
# eq:triades -- the chords
# --------------------------------------------------------------------------

@pytest.mark.parametrize("name, notes", [
    ("major", (0, 4, 7)),
    ("minor", (0, 3, 7)),
    ("diminished", (0, 3, 6)),
    ("augmented", (0, 4, 8)),
])
def test_the_triads_are_the_sets_the_article_writes(name, notes):
    assert music.chord(name) == notes


def test_a_seventh_is_one_more_third_on_top():
    """"include 10 ... for a minor seventh, or 11 ... for a major one"."""
    assert music.add_seventh(music.chord("major")) == (0, 4, 7, 10)
    assert music.add_seventh(music.chord("major"), major=True) == (0, 4, 7, 11)
    assert music.add_seventh(music.chord("major")) == music.chord(
        "dominant seventh")
    assert music.add_seventh(music.chord("minor")) == music.chord(
        "minor seventh")


def test_every_triad_has_a_third_and_a_fifth_of_some_kind():
    for _name, notes in music.TRIADS.items():
        assert len(notes) == 3
        assert notes[0] == 0
        assert notes[1] in (3, 4)          # minor or major third
        assert notes[2] in (6, 7, 8)       # diminished, perfect, augmented


def test_an_inversion_moves_one_note_by_an_octave():
    """"+/- 12 to the selected note", and the chord read from the bottom."""
    major = music.chord("major")
    assert music.invert(major, degree=0) == (4, 7, 12)
    assert music.invert(major, degree=1) == (0, 7, 16)
    assert music.invert(major, degree=2, octaves=-1) == (-5, 0, 4)

    # The pitch classes are unchanged, which is what makes it an inversion.
    for degree in range(3):
        inverted = music.invert(major, degree=degree)
        assert sorted(n % 12 for n in inverted) == sorted(
            n % 12 for n in major)


def test_an_open_position_is_the_same_move_upward():
    assert music.invert(music.chord("major"), degree=2, octaves=1) == \
        (0, 4, 19)


def test_a_chord_that_is_not_one_of_these_is_refused():
    with pytest.raises(ValueError, match="not a chord here"):
        music.chord("neapolitan sixth")


def test_a_scale_that_is_not_one_of_these_is_refused():
    with pytest.raises(ValueError, match="not a scale here"):
        music.scale("bebop dominant")


# --------------------------------------------------------------------------
# The point of any of it: they make sounds
# --------------------------------------------------------------------------

def test_a_scale_becomes_frequencies_by_the_tuning_equation():
    """eq:micro applied to eq:escalas: f_i = f 2 ** (s_i / 12)."""
    freqs = music.pitch_to_freq(start_freq=220.0,
                                semitones=music.scale("major"))
    expected = [220.0 * 2 ** (s / 12) for s in music.scale("major")]
    assert freqs == pytest.approx(expected)
    assert freqs[0] == pytest.approx(220.0)
    assert freqs[4] == pytest.approx(220.0 * 2 ** (7 / 12))   # the fifth


def test_a_chord_renders_as_the_sum_of_its_notes():
    freqs = music.pitch_to_freq(start_freq=220.0,
                                semitones=music.chord("major"))
    notes = [music.note(freq=f, duration=0.1) for f in freqs]
    sounded = music.mix_many(notes)
    assert len(sounded) == len(notes[0])
    assert np.allclose(sounded, sum(notes))


# --------------------------------------------------------------------------
# eq:rhythmicUnit -- addressing a unit by its grouping level
# --------------------------------------------------------------------------

def test_a_nested_rhythm_is_the_addressing_equation_rhythmicunit_writes():
    """P^{j_k}_{i_k}: a unit is a level j and an index i within it.

    The article's example is ``P^{-1,0,1}_{3,2,2}``, "the third subdivision
    of the second pulse and of the second pulse group". `rhythm_to_durations`
    takes that hierarchy as nesting: a list is a unit at one level, its
    first element that unit's own duration and the rest the subdivision of
    it. So an address is a path through the nesting, and what the equation
    asserts of it is that the subdivisions of a unit fill exactly that
    unit -- P^{j-1} partitions P^{j}, rather than adding to it.
    """
    unit = 0.25

    # One level: four units, the pulse P^0_i.
    level_zero = music.rhythm_to_durations([4, 2, 2, 4], duration=unit)
    assert level_zero == pytest.approx([1.0, 0.5, 0.5, 1.0])

    # A level down: the third pulse becomes a group of three subdivisions,
    # P^-1_1 through P^-1_3, which share its duration exactly.
    level_minus_one = music.rhythm_to_durations(
        [4, 2, [2, 1, 1, 1], 4], duration=unit)
    parent = level_zero[2]
    children = level_minus_one[2:5]
    assert sum(children) == pytest.approx(parent)
    assert children == pytest.approx([parent / 3] * 3)

    # So the whole sequence is the same length however deeply it is
    # grouped, which is what makes the nesting a subdivision.
    assert sum(level_minus_one) == pytest.approx(sum(level_zero))


def test_a_group_of_three_is_ternary_and_of_two_is_binary():
    """"When i has three different values ... there is a perfect relation".

    The article distinguishes compound from simple grouping by how many
    units a level holds, and that is readable off the durations: three
    equal parts of a pulse against two.
    """
    unit = 0.25
    ternary = music.rhythm_to_durations([4, [4, 1, 1, 1]], duration=unit)
    binary = music.rhythm_to_durations([4, [4, 1, 1]], duration=unit)

    assert len(ternary) - 1 == 3
    assert len(binary) - 1 == 2
    # The same span, divided three ways against two.
    assert sum(ternary[1:]) == pytest.approx(sum(binary[1:]))
    assert ternary[1] == pytest.approx(binary[1] * 2 / 3)


def test_the_subdivisions_of_a_unit_are_unequal_when_the_figures_are():
    """The units of a level need not be equal; the article's own example
    has ``[4, 1, 1, .5, .5]``, two halves of one of them."""
    durations = music.rhythm_to_durations([4, [4, 1, 1, .5, .5]],
                                          duration=0.25)
    group = durations[1:]
    assert len(group) == 4
    assert group[0] == pytest.approx(group[1])
    assert group[2] == pytest.approx(group[3])
    assert group[0] == pytest.approx(2 * group[2])
    assert sum(group) == pytest.approx(durations[0])


# --------------------------------------------------------------------------
# eq:intervalos -- the intervals, by their traditional names
# --------------------------------------------------------------------------

@pytest.mark.parametrize("name, semitones", [
    ("P1", 0), ("m2", 1), ("M2", 2), ("m3", 3), ("M3", 4), ("P4", 5),
    ("aug4", 6), ("dim5", 6), ("TT", 6), ("P5", 7), ("m6", 8), ("M6", 9),
    ("m7", 10), ("M7", 11), ("P8", 12),
])
def test_the_simple_intervals_are_the_table_of_equation_intervalos(
        name, semitones):
    assert music.interval(name) == semitones


@pytest.mark.parametrize("name, semitones", [
    ("P11", 17),   # "P11 is an octave plus a forth (7 + P4 = P11)"
    ("M9", 14),    # "M9 is an octave plus a major second"
    ("m16", 25),   # "m16 is two octaves and a minor second"
])
def test_a_compound_interval_adds_multiples_of_seven_degrees(name, semitones):
    """The article's own three worked examples, verbatim."""
    assert music.interval(name) == semitones


def test_a_degree_is_one_more_than_the_steps_it_spans():
    """"a third is an interval with two steps"."""
    major = music.scale("major")
    for degree in range(1, 8):
        assert music.interval_between(
            220.0, 220.0 * 2 ** (major[degree - 1] / 12)) == major[degree - 1]
    # The third is the scale's index two, which is two steps up.
    assert major[2] == music.interval("M3")


def test_augmenting_adds_a_semitone_and_diminishing_takes_one_away():
    """"aug3 has five semitones", and dim5 is the tritone."""
    assert music.interval("aug3") == music.interval("M3") + 1 == 5
    assert music.interval("dim5") == music.interval("P5") - 1 == 6
    assert music.interval("aug4") == music.interval("P4") + 1
    assert music.interval("dim3") == music.interval("m3") - 1
    assert music.interval("A5") == music.interval("aug5")
    assert music.interval("d4") == music.interval("dim4")


def test_a_major_interval_lowered_by_a_semitone_is_the_minor_one():
    for degree in (2, 3, 6, 7):
        assert music.interval(f"M{degree}") - 1 == music.interval(
            f"m{degree}")


def test_the_perfect_degrees_take_no_major_or_minor():
    """"unison, fourth, fifth and octave -- are 'perfect'"."""
    for degree in (1, 4, 5, 8):
        with pytest.raises(ValueError, match="perfect, not major or minor"):
            music.interval(f"M{degree}")
    for degree in (2, 3, 6, 7):
        with pytest.raises(ValueError, match="not perfect"):
            music.interval(f"P{degree}")


def test_the_tritone_has_the_three_names_the_article_gives_it():
    """"(A4 or aug4, d5 or dim5, tri or TT)"."""
    assert music.interval_names(6) == ("aug4", "dim5", "TT")
    for name in ("aug4", "dim5", "TT", "tri", "A4", "d5"):
        assert music.interval(name) == 6


@pytest.mark.parametrize("semitones, names", [
    (0, ("P1",)), (4, ("M3",)), (7, ("P5",)), (12, ("P8",)),
    (14, ("M9",)), (17, ("P11",)), (24, ("P15",)),
])
def test_naming_an_interval_is_the_inverse_of_measuring_one(
        semitones, names):
    assert music.interval_names(semitones) == names
    for name in names:
        assert music.interval(name) == semitones


def test_an_interval_is_measured_upward():
    with pytest.raises(ValueError, match="measured upward"):
        music.interval_names(-1)
    with pytest.raises(ValueError, match="measured upward"):
        music.interval_between(440.0, 220.0)
    with pytest.raises(ValueError, match="must be positive"):
        music.interval_between(0.0, 220.0)


def test_something_that_is_not_an_interval_is_refused():
    with pytest.raises(ValueError, match="is not an interval"):
        music.interval("a fifth")
    with pytest.raises(ValueError, match="no degree"):
        music.interval("P0")


# --- The classification the table makes ------------------------------------

@pytest.mark.parametrize("names, kind", [
    (("P1", "P5", "P8"), "perfect consonance"),
    (("m3", "M3", "m6", "M6"), "imperfect consonance"),
    (("m2", "M7"), "strong dissonance"),
    (("M2", "m7"), "weak dissonance"),
])
def test_the_consonances_and_dissonances_are_the_table_s(names, kind):
    """The four rows of eq:intervalos, each with its semitone counts."""
    for name in names:
        assert music.consonance(name) == kind
        assert music.consonance(music.interval(name)) == kind


def test_the_two_special_cases_are_recorded_as_unsettled():
    """The fourth and the tritone, which the article declines to settle.

    "Perfect fourth is a special case", a consonance as an inversion of the
    fifth and otherwise not; the tritone is a dissonance in Western music
    and "consonant in some cultures". Forcing either into one of the four
    rows would be a claim the article does not make.
    """
    assert music.consonance("P4") == "context dependent"
    assert music.consonance("TT") == "context dependent"
    assert music.consonance(5) == music.consonance(6) == "context dependent"


def test_a_compound_interval_is_classified_as_its_simple_one():
    """"classified in terms of the simple interval between the same notes"."""
    assert music.consonance("M9") == music.consonance("M2")
    assert music.consonance("P12") == music.consonance("P5")
    assert music.consonance("P15") == music.consonance("P8")


def test_the_interval_between_two_frequencies_names_itself():
    octave = music.interval_between(220.0, 440.0)
    assert octave == 12
    assert music.interval_names(octave) == ("P8",)

    fifth = music.interval_between(220.0, 220.0 * 2 ** (7 / 12))
    assert music.interval_names(fifth) == ("P5",)
    # A just fifth is 2 cents from the tempered one and still a fifth.
    assert music.interval_between(220.0, 220.0 * 3 / 2) == 7


def test_a_compound_tritone_keeps_only_the_names_that_carry_a_degree():
    """TT names an interval, not a degree, so it cannot be raised.

    An octave above the tritone is an augmented eleventh or a diminished
    twelfth. There is no "TT11": the abbreviation stands for the interval
    itself rather than for a degree with a quality on it, so raising it by
    seven degrees would produce a name nobody writes.
    """
    assert music.interval_names(18) == ("aug11", "dim12")
    assert music.interval("aug11") == music.interval("dim12") == 18
    assert music.consonance(18) == music.consonance("TT")


def test_a_negative_interval_is_refused_by_the_classification_too():
    with pytest.raises(ValueError, match="not negative"):
        music.consonance(-1)


def test_an_interval_becomes_a_sound():
    """The point of naming them: a chord written as intervals, rendered."""
    triad = [music.interval(name) for name in ("P1", "M3", "P5")]
    assert triad == list(music.chord("major"))
    freqs = music.pitch_to_freq(start_freq=220.0, semitones=triad)
    assert freqs[0] == pytest.approx(220.0)
    assert len(music.mix_many(
        [music.note(freq=f, duration=0.05) for f in freqs])) == int(
            0.05 * 44100)
