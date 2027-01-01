"""The test file `docs/recipes/testing_audio_code.rst` gives readers to copy.

It is run as they would run it, and then with each mistake of the page's table
put into its tracker, where it has to fail and to measure what the table says.
"""
import re
import subprocess
import sys
import textwrap

import numpy as np
import pytest

from tools import listen

ROOT = listen.ROOT
TEXT = (listen.RECIPES / "testing_audio_code.rst").read_text()


def _blocks(language):
    return [textwrap.dedent(body).strip("\n") + "\n" for body in re.findall(
        rf"^\.\. code-block:: {language}\n\n((?: {{3}}[^\n]*\n|\n)+)",
        TEXT, re.M)]


FILE, OTHERS = _blocks("python")
WORKFLOW, = _blocks("yaml")

#: The table's rows, in its order: what each changes in the tracker, the
#: largest error on a steady pitch in cents, the share of a vibrato's depth
#: that is kept, and how late it is in milliseconds.
ROWS = {
    "as above": ([], 3.0, (96, 99), 0),
    "counts whole samples only": (
        [("lag += (a - c) / (a - 2 * b + c) / 2", "pass")],
        19.3, (88, 98), 0),
    "gives the time a frame starts": (
        [("(start + size / 2) / rate", "start / rate")],
        3.0, (96, 99), -20),
    "spreads the times": (
        [("return np.array(times), ",
          "return np.linspace(0, len(sound) / rate, len(times)), ")],
        3.0, (85, 93), 0),
    "has frames of 100 ms": (
        [("round(0.04 * rate)", "round(0.1 * rate)")],
        3.0, (82, 94), 0),
}


def _names(changes):
    """What the file defines, with these changes made to it."""
    code = FILE
    for old, new in changes:
        assert code.count(old) == 1, old
        code = code.replace(old, new)
    names: dict = {"__name__": "test_known_sounds"}
    exec(compile(code, "test_known_sounds.py", "exec"), names)
    return names


#: Keeps what the file's vibrato test fits, before it compares it.
_SHOW = ("    assert abs(middle) < 5",
         "    fitted.append((100 * depth / 50, 1000 * late))\n"
         "    assert abs(middle) < 5")


def _run(changes, track=None):
    """Which of the file's tests fail, and the depth and the time it fits."""
    names = _names([*changes, _SHOW])
    names["track"] = track or names["track"]
    fitted = names["fitted"] = []
    failed = set()
    for pitch in (82.41, 220.0, 659.26):
        try:
            names["test_a_steady_pitch"](pitch)
        except AssertionError:
            failed.add("steady")
    for speed in (5.0, 7.0):
        for pitch in (110.0, 220.0, 440.0):
            try:
                names["test_a_vibrato_keeps_its_depth_and_its_time"](
                    speed, pitch)
            except AssertionError:
                failed.add("vibrato")
    return failed, *np.transpose(fitted)


def _measure(names):
    """The table's three figures, worked out apart from the file."""
    rate = names["RATE"]
    worst, kept, late = 0.0, [], []
    for pitch in (82.41, 220.0, 659.26):
        _, found = names["track"](
            names["sawtooth"](np.full(2 * rate, pitch)), rate)
        worst = max(worst, np.abs(1200 * np.log2(found / pitch)).max())
    for speed in (5.0, 7.0):
        for pitch in (110.0, 220.0, 440.0):
            t = np.arange(3 * rate) / rate
            path = pitch * 2 ** (50 / 1200 * np.sin(2 * np.pi * speed * t))
            times, found = names["track"](names["sawtooth"](path), rate)
            cents = 1200 * np.log2(found / pitch)
            # The middle 2 s hold whole cycles at either speed, so a mean
            # against the cycle gives its size and its place without a fit.
            whole = slice(len(times) // 2 - 100, len(times) // 2 + 100)
            step = (times[-1] - times[0]) / (len(times) - 1)
            assert step == pytest.approx(0.01, rel=0.02)
            turn = np.exp(-2j * np.pi * speed * times[whole])
            wave = 2j * np.mean((cents[whole] - cents[whole].mean()) * turn)
            kept.append(100 * abs(wave) / 50)
            late.append(-np.angle(wave) / (2 * np.pi * speed) * 1000)
    return worst, kept, late


def test_the_file_passes_as_a_reader_runs_it(tmp_path):
    (tmp_path / "test_known_sounds.py").write_text(FILE)
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-W", "error",
         "-p", "no:cacheprovider", "--rootdir", ".", "."],
        cwd=tmp_path, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "9 passed" in done.stdout


def test_the_table_has_these_rows():
    cells = re.findall(r"^   \* - ((?:.|\n {5}(?! *-))+)\n((?: {5}- .+\n)+)",
                       TEXT, re.M)[1:]
    assert len(cells) == len(ROWS)
    for (name, figures), (start, row) in zip(cells, ROWS.items()):
        _, worst, (least, most), late = row
        assert name.startswith(start)
        assert re.findall(r"- (.+)", figures) == [
            f"{worst} cents", f"{least} to {most}%",
            f"{-late}.0 ms early" if late else "right"]


@pytest.mark.parametrize("name", ROWS)
def test_each_row_measures_what_the_table_says(name):
    changes, worst, (least, most), late = ROWS[name]
    failed, depths, times = _run(changes)
    assert bool(failed) is bool(changes)
    assert ("steady" in failed) is (worst > 5)
    assert (round(min(depths)), round(max(depths))) == (least, most)
    np.testing.assert_allclose(times, late, atol=0.2)

    measured, kept, apart = _measure(_names(changes))
    assert measured == pytest.approx(worst, abs=0.05)
    np.testing.assert_allclose(apart, late, atol=0.3)
    if name != "spreads the times":      # its ends are wrong, not its middle
        np.testing.assert_allclose(kept, depths, atol=1)


def test_praat_passes_as_the_page_says():
    parselmouth = pytest.importorskip("parselmouth")

    def track(sound, rate):
        pitch = parselmouth.Sound(sound, rate).to_pitch(
            time_step=0.01, pitch_floor=70, pitch_ceiling=1000)
        found = pitch.selected_array["frequency"]
        assert (found > 0).all()
        return pitch.xs(), found

    failed, depths, _ = _run([], track)
    assert not failed
    assert "keeps 97 to 98% of the vibrato's depth" in TEXT
    # Praat's versions may differ in the last digits.
    assert min(depths) == pytest.approx(97, abs=0.6)
    assert max(depths) == pytest.approx(98, abs=0.6)


def test_stretched_times_are_right_in_the_middle_and_20_ms_off_at_the_ends():
    """What the page says of the mistake that is hardest to see."""
    names = [_names(ROWS[row][0]) for row in ("as above", "spreads the times")]
    sound = names[0]["sawtooth"](np.full(3 * 16000, 220.0))
    true, stretched = (each["track"](sound, 16000)[0] for each in names)
    off = stretched - true
    assert off[0] == pytest.approx(-0.02) and off[-1] == pytest.approx(0.02)
    assert abs(off[len(off) // 2]) < 0.001


def test_the_notes_begin_at_the_samples_the_page_gives():
    names = _names([])
    exec(compile(OTHERS, "others", "exec"), names)
    notes, rate = names["notes"], names["RATE"]
    assert (names["starts"] * rate % 1 == 0).all()
    for start in names["starts"]:
        first = round(start * rate)
        assert not notes[first - round(0.02 * rate):first].any()
        # The envelope rises from nothing, so its first sample is silent.
        assert np.flatnonzero(notes[first:])[0] <= 1
        assert np.abs(notes[first:first + round(0.003 * rate)]).max() > 0.2


def test_the_workflow_installs_a_version_that_was_released():
    versions = re.findall(r'"music==([\d.]+)"', WORKFLOW)
    assert len(versions) == 1
    assert f"\n## [{versions[0]}]" in (ROOT / "CHANGELOG.md").read_text()
    # Every step of a job needs the same indentation, and spaces only.
    assert "\t" not in WORKFLOW
    steps = [line for line in WORKFLOW.splitlines()
             if line.lstrip().startswith("- ")]
    assert len(steps) == 4 and len({len(s) - len(s.lstrip())
                                    for s in steps}) == 1


def test_the_package_brings_only_numpy_and_soundfile():
    project = (ROOT / "pyproject.toml").read_text()
    needs = re.search(r"^dependencies = \[\n(.*?)^\]", project,
                      re.M | re.S).group(1)
    assert re.findall(r"'([\w-]+)", needs) == ["numpy", "soundfile"]
