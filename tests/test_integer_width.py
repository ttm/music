"""Sounds do not depend on how many bits the platform's integers have.

``np.arange`` counts in the platform's own integer: 64 bits here, 32 in a
browser and on Windows under NumPy 1. A sample's number times a whole-number
frequency times the length of a table passes 2 ** 31 within milliseconds,
and an array of integers wraps round without a word, so `note(880)` in a
browser was another sound from its 150th sample on. No job of the tests' has
such integers with a NumPy that tests them, so `np.arange` is made to count
in 32 bits here, and every routine is asked for the same sound again.
"""
import inspect

import numpy as np
import pytest

import music
from music._rate import sample_numbers
from music.legacy import CanonicalSynth

_arange = np.arange


def _arange_of_32_bits(*args, **options):
    """`np.arange` where the platform's integer has 32 bits."""
    counted = _arange(*args, **options)
    if counted.dtype == np.int64 and "dtype" not in options:
        return counted.astype(np.int32)
    return counted


def _whole_numbers(routine):
    """Arguments that a reader would type: whole frequencies, and a length
    that outlasts 32 bits many times over."""
    found = {"duration": 3}
    for name, parameter in inspect.signature(routine).parameters.items():
        default = parameter.default
        if (isinstance(default, (int, float)) and not isinstance(default, bool)
                and name != "sample_rate"
                and any(part in name for part in ("freq", "rate"))):
            found[name] = max(1, round(default * 4))
    return found


def _renders_for_a_duration(routine):
    if not inspect.isfunction(routine):
        return False
    parameters = inspect.signature(routine).parameters
    return "duration" in parameters and not any(
        parameter.default is inspect.Parameter.empty
        and parameter.kind is not inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values())


ROUTINES = [name for name in sorted(vars(music))
            if not name.startswith("_")
            and _renders_for_a_duration(getattr(music, name))]


def _render(routine, arguments):
    np.random.seed(0)
    return np.asarray(routine(**arguments))


def test_the_routines_are_the_ones_that_render_for_a_duration():
    assert {"note", "note_with_vibrato", "tremolo", "noise", "fade",
            "binaural_beats", "amplitude_modulation"} < set(ROUTINES)
    assert len(ROUTINES) >= 25


@pytest.mark.parametrize("name", ROUTINES)
def test_32_bits_make_the_same_sound(name, monkeypatch):
    routine = getattr(music, name)
    arguments = _whole_numbers(routine)
    expected = _render(routine, arguments)
    monkeypatch.setattr(np, "arange", _arange_of_32_bits)
    np.testing.assert_array_equal(_render(routine, arguments), expected)


@pytest.mark.parametrize("name", [
    "note_with_vibratos_glissandos", "note_with_vibrato_seq_localization",
    "tremolos"])
def test_32_bits_make_the_same_sound_in_a_sequence(name, monkeypatch):
    routine = getattr(music, name)
    expected = _render(routine, {})
    monkeypatch.setattr(np, "arange", _arange_of_32_bits)
    np.testing.assert_array_equal(_render(routine, {}), expected)


def test_32_bits_make_the_same_sound_in_the_legacy_synthesizer(monkeypatch):
    def played():
        return np.asarray(CanonicalSynth().render(
            fundamental_frequency=880, vibrato_frequency=40,
            tremolo_frequency=50, duration=3))
    expected = played()
    monkeypatch.setattr(np, "arange", _arange_of_32_bits)
    np.testing.assert_array_equal(played(), expected)


def test_a_whole_frequency_is_the_same_note_as_its_float():
    np.testing.assert_array_equal(music.note(880, 3), music.note(880.0, 3))


def test_samples_are_numbered_in_64_bits():
    numbers = sample_numbers(5, 2)
    assert numbers.dtype == np.int64 and numbers.tolist() == [2, 3, 4]
    assert sample_numbers(0).size == 0
    with np.errstate(all="ignore"):
        assert _arange_of_32_bits(200)[199] * np.int32(880 * 16384) < 0
