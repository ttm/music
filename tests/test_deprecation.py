"""Names on their way out: they still work, and they say so.

The package had no way to retire a name. `mix2`, `mix_with_offset_` and
`read_wav` were second names kept bound with nothing telling their
callers to move, and the parameters in milliseconds -- among parameters
in seconds -- said nothing of their unit, so `cross_fade(a, b,
duration=0.5)` crossfaded over half a millisecond. A few more took the
names the routines beside them already gave the same thing: `adsr`'s
`envelope_duration` is the `duration` of every other envelope, and two
vibratos' depths and tables are named alike with a glissando or without.
Each old spelling now works as it did and warns, naming what replaced it;
CONTRIBUTING.md says when one may go.
"""

import inspect
import warnings

import numpy as np
import pytest

import music
from music._deprecation import (alias, renamed_arguments,
                                under_old_names)
from test_public_api import ZERO_ARG_EXPORTS, _callable_with_defaults

#: Each routine whose parameters were renamed, with the arguments it is
#: called with besides them, and each old name with the value to give.
RENAMED = {
    "adsr": ({}, {"attack_duration": 30, "decay_duration": 40,
                  "release_duration": 60, "to_zero": 3,
                  "envelope_duration": 0.5}),
    "adsr_stereo": ({}, {"attack_duration": 30, "decay_duration": 40,
                         "release_duration": 60, "to_zero": 3}),
    "cross_fade": ({"sonic_vector_1": np.ones(4410),
                    "sonic_vector_2": np.ones(4410) * 2},
                   {"duration": 50}),
    "note_with_two_vibratos": (
        {"duration": 0.2},
        {"nu1": 3, "nu2": 1,
         "sec_vibrato_waveform_table": music.WAVEFORM_SQUARE}),
    "note_with_two_vibratos_glissando": (
        {"duration": 0.2},
        {"tabv1": music.WAVEFORM_SQUARE, "tabv2": music.WAVEFORM_SQUARE}),
    "note_with_vibrato_seq_localization": (
        {}, {"max_pitch_devs": ((1, 2, 3), (2, 1, 0, 3, 2))}),
    # Their first parameters, which have no default.
    "convert_to_stereo": ({}, {"sound_vector": np.arange(9.)}),
    "stretches": ({"durations": (0.1, 0.02)}, {"x": np.arange(900.)}),
}

NEW_NAMES = {"attack_duration": "attack_ms", "decay_duration": "decay_ms",
             "release_duration": "release_ms", "to_zero": "to_zero_ms",
             "duration": "duration_ms", "fades": "fades_ms",
             "envelope_duration": "duration", "nu1": "max_pitch_dev",
             "nu2": "secondary_max_pitch_dev",
             "sec_vibrato_waveform_table": "secondary_vibrato_waveform_table",
             "tabv1": "vibrato_waveform_table",
             "tabv2": "secondary_vibrato_waveform_table",
             "max_pitch_devs": "vibratos_max_pitch_devs",
             "sound_vector": "sonic_vector", "x": "sonic_vector"}


def _own(arguments):
    """The arguments with their arrays copied, so that two calls compared
    cannot see what the other did to them."""
    return {name: np.array(value) for name, value in arguments.items()}


@pytest.mark.parametrize("routine,old", [
    (routine, old) for routine, (_, olds) in RENAMED.items() for old in olds])
def test_an_old_parameter_name_still_works_and_warns(routine, old):
    function = getattr(music, routine)
    fixed, olds = RENAMED[routine]
    new = NEW_NAMES[old]
    with pytest.warns(DeprecationWarning,
                      match=rf"{routine}\(\)'s '{old}' is now '{new}'"):
        given_old = function(**_own(fixed), **{old: olds[old]})
    np.testing.assert_array_equal(given_old,
                                  function(**_own(fixed), **{new: olds[old]}))


@pytest.mark.parametrize("writer", ["write_wav_mono", "write_wav_stereo",
                                    "write_audio"])
def test_the_writers_still_take_fades(tmp_path, writer):
    sound = music.note(duration=0.2)
    if writer == "write_wav_stereo":
        sound = np.vstack((sound, sound))
    old, new = tmp_path / "old.wav", tmp_path / "new.wav"
    with pytest.warns(DeprecationWarning, match="'fades' is now 'fades_ms'"):
        getattr(music, writer)(sound, str(old), fades=(30, 60))
    getattr(music, writer)(sound, str(new), fades_ms=(30, 60))
    np.testing.assert_array_equal(music.read_audio(str(old)),
                                  music.read_audio(str(new)))


def test_a_millisecond_name_is_what_the_old_one_meant():
    """Half a second, asked for in the unit the name now states."""
    first, second = music.note(220, 1), music.note(330, 1)
    joined = music.cross_fade(first, second, duration_ms=500)
    assert len(joined) == 2 * 44100 - 22050


@pytest.mark.parametrize("routine", ["adsr", "adsr_stereo", "cross_fade",
                                     "write_wav_mono", "write_wav_stereo",
                                     "write_audio", "note_with_two_vibratos",
                                     "note_with_two_vibratos_glissando",
                                     "note_with_vibrato_seq_localization",
                                     "convert_to_stereo", "stretches"])
def test_a_keyword_that_is_neither_name_is_still_a_type_error(routine):
    """Accepting the old names must not mean accepting any name."""
    required = RENAMED.get(routine, ({},))[0]
    # A mutation audit calls it by a name of its own, around the routine's.
    with pytest.raises(TypeError, match=(
            rf"^(x_)?{routine}(__mutmut_\w+)?\(\) got an unexpected keyword "
            r"argument 'atack_ms'")):
        getattr(music, routine)(**required, atack_ms=5)


def test_a_parameter_without_a_default_keeps_its_old_name_to_itself():
    """The signature has the new one only, and both at once are refused as
    Python refuses any argument given twice."""
    for routine in (music.convert_to_stereo, music.stretches):
        first = next(iter(inspect.signature(routine).parameters.values()))
        assert first.name == "sonic_vector"
        assert first.default is inspect.Parameter.empty
        assert "renamed" not in inspect.signature(routine).parameters
        with pytest.raises(TypeError, match="missing 1 required positional "
                                            "argument: 'sonic_vector'"):
            routine()
    with pytest.warns(DeprecationWarning), pytest.raises(
            TypeError, match="multiple values for argument 'sonic_vector'"):
        music.stretches(np.ones(9), (0.1,), x=np.ones(9))


def test_a_routine_under_old_names_is_otherwise_itself():
    def routine(sound, times=1):
        """What it does."""
        return sound * times

    taking = under_old_names(routine, noise="sound", count="times")
    assert (taking.__name__, taking.__doc__) == ("routine", "What it does.")
    assert inspect.signature(taking) == inspect.signature(routine)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert taking(3) == 3 and taking(3, times=4) == 12
        assert taking(sound=2, times=5) == 10
    with pytest.warns(DeprecationWarning) as said:
        assert taking(noise=3, count=2) == 6
    assert [str(warning.message) for warning in said] == [
        "routine()'s 'noise' is now 'sound'; 'noise' still works but is "
        "deprecated",
        "routine()'s 'count' is now 'times'; 'count' still works but is "
        "deprecated"]


def test_renamed_arguments_maps_only_what_was_given():
    with pytest.warns(DeprecationWarning):
        assert renamed_arguments("f", {"a": 1}, a="b", c="d") == {"b": 1}
    assert renamed_arguments("f", {}, a="b") == {}
    with pytest.raises(TypeError,
                       match=r"f\(\) got an unexpected keyword argument 'x'"):
        renamed_arguments("f", {"x": 1}, a="b")


def test_alias_names_documents_and_warns():
    """The package makes its aliases as it loads, which is before the
    mutation audit switches a mutant in, so this one is made here."""
    def documented(value):
        """Its own documentation."""
        return value

    old = alias(documented, "old")
    assert old.__name__ == old.__qualname__ == "old"
    assert old.__doc__ == (
        "Deprecated: another name for :func:`music.documented`, which to "
        "call instead.\n\nIt warns when called and will be removed in a "
        "major release. What follows is :func:`music.documented`'s own "
        "documentation.\n\nIts own documentation.")
    with pytest.warns(DeprecationWarning,
                      match=r"^music\.old is deprecated; call "
                            r"music\.documented, which it is another name "
                            r"for$"):
        assert old(2) == 2
    assert alias(lambda: None, "bare").__doc__.endswith(
        "own documentation.\n\n")


@pytest.mark.parametrize("old,new", [("mix2", "mix_many"),
                                     ("mix_with_offset_",
                                      "mix_many_with_offsets"),
                                     ("read_wav", "read_audio")])
def test_an_alias_takes_what_its_replacement_takes(old, new):
    alias, replacement = getattr(music, old), getattr(music, new)
    assert inspect.signature(alias) == inspect.signature(replacement)
    assert alias.__name__ == old
    assert inspect.getdoc(alias).startswith(
        f"Deprecated: another name for :func:`music.{new}`")


@pytest.mark.parametrize("name", ZERO_ARG_EXPORTS)
def test_no_routine_uses_a_retired_name_itself(name):
    """A routine warning on its own defaults is the package calling one
    of its old names, which would make every caller see the warning."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        _callable_with_defaults(name)()
