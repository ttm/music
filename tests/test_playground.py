"""The playground's controls, its code, and what its worker measures.

`docs/playground.rst` shows one block of Python. Its script writes the
controls' values into that block and runs the text in the browser, so what
is tested here is that text: `test_docs_pages.py` runs it as it stands, and
these run it at the controls' ends and compare it with the page's equation.
"""

import pathlib
import re

import numpy as np
import pytest

import music

DOCS = pathlib.Path(__file__).parent.parent / "docs"
PAGE = (DOCS / "playground.rst").read_text()
CODE = re.search(r"\.\. code-block:: python\n\n((?: {3}[^\n]*\n|\n)+)",
                 PAGE).group(1).replace("\n   ", "\n").strip()
SLIDERS = {
    name: dict(re.findall(r'(min|max|value)="([^"]*)"', rest))
    for name, rest in re.findall(r'<input type="range" name="(\w+)"([^>]*)>',
                                 PAGE)}
WAVEFORMS = re.findall(r"<option(?: selected)?>(\w+)</option>", PAGE)


def _script(name):
    path = DOCS / "_static" / name
    if not path.exists():
        pytest.skip("the source distribution does not carry the scripts")
    return path.read_text()


def _run(folder, monkeypatch, **values):
    """The page's code with these values, as the script writes them in."""
    monkeypatch.chdir(folder)
    code = CODE
    for name, value in values.items():
        code, found = re.subn(rf"^{name} = .*$", f"{name} = {value}", code,
                              count=1, flags=re.M)
        assert found
    names: dict = {}
    exec(compile(code, "playground.rst", "exec"), names)
    return names


def test_each_control_starts_at_the_value_the_code_has():
    assert set(SLIDERS) == {"start", "end", "seconds", "vibrato_rate",
                            "vibrato_depth"}
    for name, slider in SLIDERS.items():
        assert f"\n{name} = {slider['value']}\n" in CODE
    assert f'\nwaveform = "{WAVEFORMS[0]}"\n' in CODE
    assert '<option selected>sawtooth' in PAGE


@pytest.mark.parametrize("end", ["min", "max"])
@pytest.mark.parametrize("waveform", WAVEFORMS)
def test_the_code_runs_at_the_ends_of_the_controls(
        end, waveform, tmp_path, monkeypatch):
    names = _run(tmp_path, monkeypatch, waveform=f'"{waveform}"',
                 **{name: slider[end] for name, slider in SLIDERS.items()})
    assert len(names["sound"]) == int(
        float(SLIDERS["seconds"][end]) * names["rate"])
    # Halved, it is written as it is, and nothing is clipped.
    assert np.abs(names["sound"]).max() / 2 < 1


def test_the_longest_and_lowest_sound_is_within_the_synthesizer_s_limit(
        tmp_path, monkeypatch):
    names = _run(tmp_path, monkeypatch, start=SLIDERS["start"]["min"],
                 end=SLIDERS["end"]["min"], seconds=SLIDERS["seconds"]["max"],
                 vibrato_depth=SLIDERS["vibrato_depth"]["max"])
    assert np.isfinite(names["sound"]).all()


def test_the_sound_and_its_files_are_the_page_s_equations(
        tmp_path, monkeypatch):
    names = _run(tmp_path, monkeypatch, start=300, end=200, seconds=1,
                 vibrato_rate=7, vibrato_depth=1.5)
    rate = music.get_sample_rate()
    t = np.arange(rate) / rate
    pitch = 300 * (200 / 300) ** t * 2 ** (
        1.5 * np.sin(2 * np.pi * 7 * t) / 12)
    phase = 2 * np.pi / rate * np.concatenate(
        [[0], np.cumsum((pitch[1:] + pitch[:-1]) / 2)])
    expected = np.zeros(rate)
    for k in range(1, 257):
        # Full until 85 % of the Nyquist frequency, then down to nothing.
        weight = np.clip((1 - k * pitch / (rate / 2)) / 0.15, 0, 1)
        expected -= (2 / np.pi) * (-1) ** k / k * weight * np.sin(k * phase)
    np.testing.assert_allclose(names["sound"], expected, atol=1e-9)

    wav, read_rate = music.read_audio("test_signal.wav",
                                      return_sample_rate=True)
    assert read_rate == rate
    np.testing.assert_allclose(wav, expected / 2, atol=2 ** -15)
    truth = np.loadtxt("test_signal_f0.csv", delimiter=",", skiprows=1)
    np.testing.assert_allclose(truth, np.column_stack([t, pitch]), atol=1e-9)


def test_the_worker_measures_what_the_code_leaves(tmp_path, monkeypatch):
    worker = _script("playground-worker.js")
    measure = re.search(r"const MEASURE = `\n(.*?)`;", worker, re.S).group(1)
    *steps, answer = re.split(r"\n(?=\{)", measure)
    names = _run(tmp_path, monkeypatch, start=440, end=440, seconds=2,
                 vibrato_depth=0, waveform='"sine"')
    exec("\n".join(steps), names)
    # The integers of the browser's Python have 32 bits.
    names["_edges"] = names["_edges"].astype(np.int32)
    plots = eval(answer, names)
    assert plots["version"] == music.__version__
    assert len(plots["time"]) == len(plots["pitch"])
    assert np.all(plots["pitch"] == 440)
    assert np.all(np.diff(plots["hertz"]) > 0)
    band = names["rate"] / 2 / 600
    assert plots["hertz"][-1] == pytest.approx(names["rate"] / 2, abs=2 * band)
    assert plots["hertz"][np.argmax(plots["decibels"])] == pytest.approx(
        440, abs=band)


def test_the_script_finds_the_controls_where_the_page_puts_them():
    script = _script("playground.js")
    assert 'querySelector("form.playground")' in script
    assert '<form class="playground"' in PAGE
    # The section of the page's title has the id "playground" already.
    assert 'id="playground"' not in PAGE
    assert 'querySelector("#the-code pre")' in script
    assert "\nThe code\n--------\n" in PAGE
