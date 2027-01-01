"""`music check`, and an agent asking whether a file is what it asked for.

What is measured and compared is tested in `test_sound_checker.py`, on the
page's code and on the package's. Here are the command around it, its exit
status, and the MCP server's `measure_audio` with a request.
"""
import csv
import io
import sys

import numpy as np
import pytest
import soundfile

from music import check
from music.__main__ import main as music_main
from music.mcp import Tools

RATE = 48000
T = np.arange(RATE) / RATE


@pytest.fixture
def folder(tmp_path):
    """A beat, and the same with its ears exchanged."""
    fade = np.minimum(1, np.minimum(T, T[::-1]) / 0.01)
    left, right = (0.05 * fade * np.sin(2 * np.pi * f * T)
                   for f in (200, 210))
    for name, sound in (("b_swapped.wav", [right, left]),
                        ("a_right.WAV", [left, right])):
        soundfile.write(tmp_path / name, np.transpose(sound), RATE,
                        subtype="PCM_24")
    (tmp_path / "notes.txt").write_text("not a sound")
    return tmp_path


BEAT = ["--ask", "tone_left_hz=200", "--ask", "tone_right_hz=210,0"]
SWAPPED = ("NOT AS ASKED: the ears are swapped; left tone: 210 Hz, not 200 "
           "Hz; right tone: 200 Hz, not 210 Hz")


def test_a_folder_s_sounds_are_compared_with_what_was_asked(folder, capsys):
    assert check.main([str(folder), *BEAT]) == 1
    assert capsys.readouterr().out.splitlines() == [
        "a_right.WAV: as asked", f"b_swapped.wav: {SWAPPED}"]
    assert check.main([str(folder / "a_right.WAV"), *BEAT]) == 0
    assert capsys.readouterr().out == "a_right.WAV: as asked\n"


def test_a_folder_s_own_table_is_read_unless_another_is_named(
        folder, capsys):
    (folder / "asked.csv").write_text("tone_left_hz\n200\n", "utf-8-sig")
    assert check.main([str(folder)]) == 1
    assert "a_right.WAV: as asked" in capsys.readouterr().out
    other = folder / "other.csv"
    other.write_text("file,tone_left_hz\n*_right.WAV,200\n*_swapped.wav,210")
    assert check.main([str(folder), "--asked", str(other)]) == 0
    assert capsys.readouterr().out.count(": as asked\n") == 2
    # What is asked by name is asked of every file, after the table.
    assert check.main([str(folder), "--asked", str(other), "--ask",
                       "seconds=2"]) == 1
    assert capsys.readouterr().out.count(
        ": NOT AS ASKED: length: 1 s, not 2 s\n") == 2


@pytest.mark.parametrize("stored, written", [
    ("Beat.WAV", "beat.wav"), ("Beat.WAV", "*.wav"), ("beat.wav", "B*.WAV"),
    # An accent in one character with its letter, and apart from it, as
    # macOS's own applications name files.
    ("esti\u0301mulo.wav", "est\u00edmulo.wav"),
    ("est\u00edmulo.wav", "EST\u00cd*"),
])
def test_a_request_names_the_same_files_on_every_system(
        folder, stored, written):
    # The name is put in the row: a disk may store another form of it.
    row = {**check.check(folder / "a_right.WAV"), "file": stored}
    table = check.read_asked(f"file,tone_left_hz\n{written},200\n")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(check, "check", lambda path: dict(row))
        rows, problems = check.examine([folder / "a_right.WAV"], table)
        assert (rows[0]["asked"], problems) == ("as asked", [])
        # A name that is another is still one that is not here.
        table = check.read_asked("file,tone_left_hz\nestimulo.wav,200\n")
        rows, problems = check.examine([folder / "a_right.WAV"], table)
    assert "asked" not in rows[0]
    assert problems == ["estimulo.wav was asked for, and is not here"]


def test_with_nothing_asked_the_values_are_said(folder, capsys):
    report = folder / "report.csv"
    path = folder / "a_right.WAV"
    assert check.main([str(path), "--report", str(report)]) == 0
    assert capsys.readouterr().out == (
        "a_right.WAV: length 1 s, RMS level -29.09 dB, peak -26.02 dB, left "
        "tone 200 Hz, right tone 210 Hz, ears differ from 200 Hz, ears "
        "differ up to 210 Hz\n")
    with open(report, encoding="utf-8", newline="") as file:
        (row,) = csv.DictReader(file)
    assert (row["tone_left_hz"], row["ears"]) == ("200.0", "different")


def test_a_full_scale_peak_and_a_beat_s_values_are_said(folder, capsys):
    fade = np.minimum(1, np.minimum(T, T[::-1]) / 0.01)
    swell = (1 + np.sin(2 * np.pi * 40 * T)) / 2
    sound = fade * swell * np.sin(2 * np.pi * 1200 * T)
    soundfile.write(folder / "c.wav", sound / sound.max(), RATE,
                    subtype="PCM_24")
    check.main([str(folder / "c.wav")])
    assert capsys.readouterr().out == (
        "c.wav: length 1 s, RMS level -7.32 dB, peak 0 dB, left tone 1200 "
        "Hz, left loudness rate 40 Hz, left loudness depth 100 %\n")


def test_every_kind_of_sound_file_in_a_folder_is_read(folder, capsys):
    sets = folder / "set"
    sets.mkdir()
    fade = np.minimum(1, np.minimum(T, T[::-1]) / 0.01)
    kinds = [kind for kind in ("wav", "flac", "aif", "aiff", "ogg", "mp3")
             if kind[:4].upper() in {*soundfile.available_formats(), "AIF"}]
    for kind in kinds:
        soundfile.write(sets / f"a.{kind}", 0.1 * fade * np.sin(
            2 * np.pi * 1000 * T), RATE, format=kind.upper().replace(
                "AIFF", "AIF").replace("AIF", "AIFF"))
    # A file named before a folder is not lost.
    check.main([str(folder / "a_right.WAV"), str(sets)])
    shown = [line.partition(": ")[0] for line
             in capsys.readouterr().out.splitlines() if ": length" in line]
    assert shown == ["a_right.WAV", *(f"a.{kind}" for kind in sorted(kinds))]


def test_a_name_the_console_cannot_write_stops_nothing(folder, monkeypatch):
    """A pipe on Windows has the system's old encoding, before Python 3.15."""
    path = (folder / "a_right.WAV").rename(folder / "\u97f3_\u00e9.wav")
    raw = io.BytesIO()
    with monkeypatch.context() as patch:
        patch.setattr(sys, "stdout", io.TextIOWrapper(raw, "cp1252",
                                                      newline="\n"))
        assert check.main([str(path), *BEAT, "--report",
                           str(folder / "report.csv")]) == 0
        sys.stdout.flush()
        said = raw.getvalue()
    assert said == b"\\u97f3_\xe9.wav: as asked\n"
    report = (folder / "report.csv").read_text(encoding="utf-8")
    assert "\n\u97f3_\u00e9.wav," in report


def test_what_is_worth_a_look_is_said_and_is_no_failure(folder, capsys):
    for name, level in (("c.wav", 1), ("d.wav", 0.5)):
        soundfile.write(folder / name,
                        level * np.sin(2 * np.pi * 1000 * T) / 4, RATE)
    paths = [str(folder / name) for name in ("c.wav", "d.wav")]
    assert check.main([*paths, "--ask", "tone_hz=1000", "--methods"]) == 0
    shown = capsys.readouterr().out
    look = "  to look at: no fade in; no fade out\n"
    # In plain hyphens: a console may have no sign for a minus.
    assert shown.startswith(
        f"c.wav: as asked\n{look}d.wav: as asked\n{look}"
        "The RMS levels go from -21.1 to -15.1 dB.\n\n"
        "The stimuli were 2 sound files (1 channel, WAV, ")
    assert shown.isascii()


def test_what_cannot_be_measured_or_is_not_there_fails(folder, capsys):
    (folder / "asked.csv").write_text("file,seconds\nc.wav,1\n")
    assert check.main([str(folder), str(folder / "notes.txt")]) == 1
    shown = capsys.readouterr().out.splitlines()
    assert shown[2].startswith("notes.txt was not measured: ")
    assert shown[3:] == ["c.wav was asked for, and is not here"]
    empty = folder / "empty"
    empty.mkdir()
    assert check.main([str(empty), "--methods"]) == 1
    assert capsys.readouterr().out == "there are no sound files here\n"


@pytest.mark.parametrize("options, said", [
    (["--ask", "tone=5"], "the report has no 'tone' to ask for"),
    (["--ask", "tone_hz=high"], "could not convert string to float: 'high'"),
    (["--ask", "tone_hz=nan"], "tone_hz cannot be nan"),
    (["--asked", "nowhere.csv"], "No such file or directory: 'nowhere.csv'"),
])
def test_a_request_that_makes_no_sense_is_refused(
        folder, capsys, options, said):
    with pytest.raises(SystemExit) as raised:
        check.main([str(folder), *options])
    assert raised.value.code == 2
    error = capsys.readouterr().err
    assert error.startswith("usage: music check [-h] [--asked TABLE] ")
    assert "\nmusic check: error: " in error and error.endswith(f"{said}\n")


def test_music_check_is_the_package_s_command(folder, capsys, monkeypatch):
    with pytest.raises(SystemExit) as raised:
        music_main(["check", str(folder), *BEAT])
    assert raised.value.code == 1
    monkeypatch.setattr(sys, "argv", [
        "music", "check", str(folder / "a_right.WAV"), *BEAT])
    with pytest.raises(SystemExit) as raised:
        music_main()
    assert raised.value.code == 0
    assert capsys.readouterr().out.count("as asked") == 2
    with pytest.raises(SystemExit):
        check.main(["--help"])
    shown = " ".join(capsys.readouterr().out.split())
    assert shown.startswith(
        "usage: music check [-h] [--asked TABLE] [--ask NAME=VALUE] "
        "[--report CSV] [--methods] path [path ...] Measure sound files, and "
        "say whether they are what was asked for. positional arguments: path "
        "a sound file, or a folder of them; its asked.csv is read options: ")
    assert shown.endswith(
        " --asked TABLE a CSV table of what was asked for, a line for each "
        "file or pattern of names, in place of a folder's asked.csv --ask "
        "NAME=VALUE ask this of every file, such as tone_hz=1000; can be "
        "repeated --report CSV write every value measured to this file "
        "--methods add a paragraph for a methods section The names and how "
        "close is close enough: "
        "https://ttm.github.io/music/sound_checker.html")


def test_an_agent_is_told_whether_a_file_is_what_it_asked_for(folder):
    tools = Tools(out=folder / "renders")
    request = {"tone_left_hz": 200, "tone_right_hz": 210, "seconds": 1.0,
               "ears": "different", "sample_rate": RATE}
    right, swapped = (str(folder / name)
                      for name in ("a_right.WAV", "b_swapped.wav"))
    assert tools.measure_audio(right, request)["asked"] == "as asked"
    found = tools.measure_audio(swapped, request)
    assert f"NOT AS ASKED: {found['asked']}" == SWAPPED
    assert found["channels"][0]["strongest_hz"] == 210
    assert "asked" not in tools.measure_audio(right)
    with pytest.raises(ValueError, match="no 'tone' to ask for"):
        tools.measure_audio(right, {"tone": 200})
