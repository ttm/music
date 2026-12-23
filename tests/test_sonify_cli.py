"""The ``music-sonify`` command: a CSV column as a melody.

It runs the command on a small fixture and measures what it wrote, so the
notes' pitches give back the column's values through the mapping the
command prints. A command that only ran without error would not show a
mistyped value or a wrong mapping, so the sound itself is the assertion.
"""

import contextlib
import csv
import io
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile

import music
from music.mcp import measure
from music import sonify as sonify_cli

FIXTURES = Path(__file__).parent / "fixtures"

VALUES = [10, 20, 30, 40]


def _run(args):
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        code = sonify_cli.main(args)
    assert code == 0
    return json.loads(printed.getvalue())


def _column_values(path):
    with open(path, newline="") as handle:
        return [float(row["temperature"]) for row in csv.DictReader(handle)]


def _heard(wav, rate, count, step):
    """Each note's strongest frequency, measured in its quiet middle."""
    sound, read_rate = soundfile.read(str(wav), always_2d=True)
    assert read_rate == rate
    sound = sound.T
    heard = []
    for index in range(count):
        start = int((index + 0.25) * step * rate)
        end = int((index + 0.75) * step * rate)
        heard.append(
            measure(sound[:, start:end], rate)["channels"][0]["strongest_hz"])
    return np.array(heard)


def test_the_column_s_pitches_give_back_the_values(tmp_path):
    """The fixture's four temperatures become four notes whose measured
    pitches invert, through the printed mapping, to the same values."""
    wav = tmp_path / "temperature.wav"
    mapping = _run([str(FIXTURES / "sonify.csv"), "--column", "temperature",
                    "--out", str(wav)])
    # Defaults: the mean is the reference, and the furthest value lies an
    # octave from it, so the mapping is fixed by the four values.
    assert mapping["reference_value"] == pytest.approx(25.0)
    assert mapping["semitones_per_unit"] == pytest.approx(0.8)
    assert mapping["reference_hz"] == 440.0
    assert mapping["seconds_per_value"] == 0.1
    rate = music.get_sample_rate()
    heard = _heard(wav, rate, len(VALUES), mapping["seconds_per_value"])
    expected = (mapping["reference_hz"] *
                2 ** (mapping["semitones_per_unit"] *
                      (np.array(VALUES) - mapping["reference_value"]) / 12))
    np.testing.assert_allclose(heard, expected, atol=3)
    # And read back the other way: a pitch is a value again.
    recovered = (mapping["reference_value"] +
                 12 * np.log2(heard / mapping["reference_hz"]) /
                 mapping["semitones_per_unit"])
    np.testing.assert_allclose(recovered, VALUES, atol=0.5)


def test_a_column_named_on_the_command_line_is_sonified(tmp_path):
    wav = tmp_path / "out.wav"
    mapping = _run([str(FIXTURES / "sonify.csv"), "--column", "temperature",
                    "--out", str(wav), "--reference-value", "20",
                    "--reference-hz", "220", "--semitones-per-unit", "2",
                    "--seconds-per-value", "0.2"])
    assert mapping["reference_value"] == 20.0
    assert mapping["reference_hz"] == 220.0
    assert mapping["semitones_per_unit"] == 2.0
    assert mapping["seconds_per_value"] == 0.2
    sound, rate = soundfile.read(str(wav), always_2d=True)
    assert sound.shape[0] == pytest.approx(4 * 0.2 * rate, abs=rate * 0.02)


def test_a_blank_cell_is_skipped_and_the_values_after_it_are_read(tmp_path):
    """A gap in the data is no note, and does not end the melody: the
    values on both sides of it are heard, in order."""
    path = tmp_path / "gaps.csv"
    path.write_text("year,temperature\n2020,10\n2021,\n2022,30\n2023,40\n")
    wav = tmp_path / "gaps.wav"
    mapping = _run([str(path), "--column", "temperature", "--out", str(wav),
                    "--reference-value", "20", "--semitones-per-unit", "0.5"])
    sound, rate = soundfile.read(str(wav))
    assert len(sound) == round(3 * mapping["seconds_per_value"] * rate)
    np.testing.assert_allclose(
        _heard(wav, rate, 3, mapping["seconds_per_value"]),
        440 * 2 ** (0.5 * (np.array([10, 30, 40]) - 20) / 12), atol=3)


def test_a_column_name_holding_a_line_break_is_found_as_written(tmp_path):
    """A spreadsheet writes a heading of two lines in quotes, and the name
    is what it wrote, its line break included."""
    path = tmp_path / "wrapped.csv"
    path.write_bytes(b'year,"temperature\r\n(C)"\r\n2020,10\r\n2021,20\r\n')
    mapping = _run([str(path), "--column", "temperature\r\n(C)",
                    "--out", str(tmp_path / "x.wav")])
    assert mapping["reference_value"] == 15.0


def test_without_a_name_for_it_the_melody_is_data_wav_here(tmp_path,
                                                           monkeypatch):
    """`--out` defaults to data.wav in the folder the command runs in,
    and the file the tool rendered it to is not left beside it."""
    monkeypatch.chdir(tmp_path)
    _run([str(FIXTURES / "sonify.csv"), "--column", "temperature"])
    assert [path.name for path in tmp_path.iterdir()] == ["data.wav"]
    named = tmp_path / "named.wav"
    _run([str(FIXTURES / "sonify.csv"), "--column", "temperature",
          "--out", str(named)])
    assert (tmp_path / "data.wav").read_bytes() == named.read_bytes()


def test_the_mapping_is_printed_as_json_a_line_a_key(tmp_path, capsys):
    """Readable as it is, and by a program."""
    sonify_cli.main([str(FIXTURES / "sonify.csv"), "--column", "temperature",
                     "--out", str(tmp_path / "x.wav")])
    printed = capsys.readouterr().out
    mapping = json.loads(printed)
    assert printed == json.dumps(mapping, indent=2) + "\n"
    assert len(printed.splitlines()) == len(mapping) + 2


def test_a_scale_moves_each_note_and_says_so(tmp_path):
    wav = tmp_path / "out.wav"
    mapping = _run([str(FIXTURES / "sonify.csv"), "--column", "temperature",
                    "--out", str(wav), "--scale", "major"])
    assert "scale" in mapping
    assert mapping["scale"] == "major"
    sound, rate = soundfile.read(str(wav), always_2d=True)
    assert sound.shape[1] == 1
    # Each note lands on a degree of the major scale, not its raw pitch.
    degrees = np.array(music.scale("major"))
    step = mapping["seconds_per_value"]
    heard = _heard(wav, rate, len(VALUES), step)
    semitones = 12 * np.log2(heard / mapping["reference_hz"])
    # The notes span more than one octave, so the scale's degrees in every
    # octave they reach, as `examples/sonification.py` builds its ruler.
    octaves = range(int(semitones.min() // 12) - 1,
                    int(semitones.max() // 12) + 2)
    whole = np.concatenate([degrees + 12 * octave for octave in octaves])
    on_degree = np.min(np.abs(semitones[:, None] - whole[None, :]), axis=1)
    assert (on_degree < 1).all()


def _refused(args, capsys):
    """What the command printed when it refused `args`: argparse's way,
    one line on standard error and status 2, with no traceback."""
    with pytest.raises(SystemExit) as stopped:
        sonify_cli.main(args)
    assert stopped.value.code == 2
    printed = capsys.readouterr().err.strip().splitlines()
    assert printed[-1].startswith("music-sonify: error: ")
    return printed[-1]


def test_a_column_has_to_be_named(capsys):
    said = _refused([str(FIXTURES / "sonify.csv")], capsys)
    assert said.endswith("the following arguments are required: --column")


def test_an_unknown_column_is_refused(tmp_path, capsys):
    said = _refused([str(FIXTURES / "sonify.csv"), "--column", "nosuch",
                     "--out", str(tmp_path / "x.wav")], capsys)
    assert "no column 'nosuch'; there are 'year', 'temperature'" in said


def test_a_non_numeric_cell_is_refused(tmp_path, capsys):
    path = tmp_path / "bad.csv"
    path.write_text("year,temperature\n2020,warm\n2021,20\n")
    said = _refused([str(path), "--column", "temperature",
                     "--out", str(tmp_path / "x.wav")], capsys)
    assert "column 'temperature' holds 'warm', not a number" in said


def test_an_empty_column_is_refused(tmp_path, capsys):
    path = tmp_path / "empty.csv"
    path.write_text("year,temperature\n2020,\n2021,\n")
    said = _refused([str(path), "--column", "temperature",
                     "--out", str(tmp_path / "x.wav")], capsys)
    assert "holds no numbers" in said


def test_a_missing_file_is_refused(tmp_path, capsys):
    said = _refused([str(tmp_path / "nowhere.csv"), "--column", "t",
                     "--out", str(tmp_path / "x.wav")], capsys)
    assert "nowhere.csv" in said


def test_a_mapping_the_tool_refuses_is_refused(tmp_path, capsys):
    """The sonify tool's own checks reach the command line the same way,
    and nothing is written."""
    out = tmp_path / "x.wav"
    said = _refused([str(FIXTURES / "sonify.csv"), "--column",
                     "temperature", "--out", str(out), "--scale", "nosuch"],
                    capsys)
    assert "'nosuch' is not a scale here" in said
    assert not out.exists()


def test_help_says_what_each_option_is_and_what_it_defaults_to(capsys):
    with pytest.raises(SystemExit) as stopped:
        sonify_cli.main(["--help"])
    assert stopped.value.code == 0
    shown = " ".join(capsys.readouterr().out.split())
    assert shown.startswith("usage: music-sonify [-h] --column COLUMN ")
    for said in (
            "one CSV column as a melody: a note a value, at the pitch its "
            "mapping gives",
            " csv the spreadsheet ",
            "--column COLUMN the column to sonify, by name ",
            "--out OUT the WAV file to write (default: data.wav) ",
            "--seconds-per-value SECONDS_PER_VALUE each note's length, at "
            "least 0.05 ",
            "--reference-value REFERENCE_VALUE the value heard at "
            "--reference-hz; the column's mean unless given ",
            "--reference-hz REFERENCE_HZ in hertz ",
            "--semitones-per-unit SEMITONES_PER_UNIT each unit moves the "
            "pitch this far; without it, the furthest value lies an octave "
            "away ",
            "--scale SCALE move each note to the nearest degree of a scale, "
            "such as 'major' "):
        assert said in shown, said
    assert shown.endswith("--sample-rate SAMPLE_RATE in hertz; 44,100 "
                          "unless given")


def test_the_output_is_a_16_bit_wav_at_the_requested_rate(tmp_path):
    wav = tmp_path / "out.wav"
    _run([str(FIXTURES / "sonify.csv"), "--column", "temperature",
          "--out", str(wav), "--sample-rate", "48000"])
    info = soundfile.info(str(wav))
    assert (info.format, info.subtype, info.samplerate) == \
        ("WAV", "PCM_16", 48000)
