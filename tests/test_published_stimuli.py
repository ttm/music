"""Hold the pages on published stimuli to the papers and to the files.

Three recipes compute the sounds of published experiments. `test_recipes.py`
runs their blocks; these ask whether what the blocks compute is what the
papers describe, computed here apart from the package, and, where the
authors published their files under a licence that lets this repository hold
two of them, whether it is what the files hold.
"""
import pathlib

import numpy as np
import pytest
import soundfile

from tests.test_recipes import _blocks
from tools import listen

FIXTURES = pathlib.Path(__file__).parent / "fixtures" / "roeber_oshea_2026"
RATE = 44100


def _names(stem, folder, monkeypatch, until=None):
    """What a page's blocks define, run in order in a scratch folder: all
    of them, or the first `until`."""
    monkeypatch.chdir(folder)
    names: dict = {}
    for _, code, *_ in _blocks(listen.RECIPES / f"{stem}.rst")[:until]:
        exec(compile(code, stem, "exec"), names)
    return names


@pytest.fixture
def shepard(tmp_path, monkeypatch):
    return _names("shepard_oddball", tmp_path, monkeypatch)


@pytest.fixture
def headphones(tmp_path, monkeypatch):
    return _names("headphone_check", tmp_path, monkeypatch)


@pytest.fixture
def beats(tmp_path, monkeypatch):
    return _names("beats_and_control", tmp_path, monkeypatch, until=2)


@pytest.mark.parametrize("number", [1, 21])
def test_the_shepard_tones_are_the_published_ones(shepard, number):
    apart = shepard["steps_apart"](number - 1, folder=FIXTURES)
    assert len(apart) == RATE // 5
    assert apart.max() <= 1
    assert np.mean(apart == 0) > 0.99


def test_the_comparison_would_notice_another_curve_or_phase(shepard):
    """A Gaussian of the levels, as the paper's text has it, or sines for
    the cosines, are hundreds of steps from the files."""
    octaves = np.arange(10)
    t = np.arange(RATE // 5) / RATE
    theirs = soundfile.read(str(FIXTURES / "01of36.wav"))[0] * 32768
    middle = slice(500, -500)
    phases = 2 * np.pi * np.outer(9.73 * 2.0 ** octaves, t)
    cosine = 22 + 34 * (1 - np.cos(2 * np.pi * octaves / 10)) / 2
    for wave, levels in [
            (np.sin, cosine),
            *((np.cos, 22 + 34 * np.exp(-(octaves - 5) ** 2 / 2 / width ** 2))
              for width in np.arange(1.0, 4.0, 0.1))]:
        weights = 10 ** (levels / 20)
        other = weights @ wave(phases) / weights.sum() * 32767
        assert np.abs(other - theirs)[middle].max() > 500


def test_the_shepard_tones_are_the_paper_s_equation(shepard):
    t = np.arange(RATE // 5) / RATE
    for i in range(36):
        octaves = np.arange(10) + i / 36
        weights = 10 ** ((22 + 34 * np.sin(np.pi * octaves / 10) ** 2) / 20)
        expected = weights @ np.cos(
            2 * np.pi * np.outer(9.73 * 2 ** octaves, t)) / weights.sum()
        middle = slice(441, -441)
        np.testing.assert_allclose(shepard["shepard"](i)[middle],
                                   expected[middle], atol=1e-7)
    assert 9.73 * 2 ** (9 + 35 / 36) == pytest.approx(9774, abs=0.5)


def test_the_oddball_block_has_the_paper_s_counts(shepard):
    tones, strays = shepard["tones"], shepard["strays"]
    assert np.count_nonzero(strays == 0) == 586
    assert [np.count_nonzero(strays == d) for d in (-2, -1, 1, 2)] == [20] * 4
    deviants = np.flatnonzero(strays)
    assert np.diff(deviants, prepend=-1).min() >= 4     # three standards
    # The scale goes on as if it had not strayed.
    assert np.all((tones - strays) % 36 == 3 * np.arange(len(tones)) % 36)
    assert len(shepard["block"]) / RATE == pytest.approx(299.7)
    assert shepard["onsets"][-1] == pytest.approx(299.7 - 0.45)
    written, rate = soundfile.read("block.wav")
    assert rate == RATE and len(written) == len(shepard["block"])


def test_a_falling_scale_strays_short_of_the_note_expected(shepard):
    tones, _ = shepard["sequence"]([-2], [3], start=30, direction=-1)
    # 30, 27, 24, and then 23, a third of a semitone below, and not 21.
    assert tones.tolist() == [30, 27, 24, 23]


def test_the_huggins_trials_are_noise_with_one_band_turned(headphones):
    trial = headphones["huggins_trial"]
    for target, (center, width), edges in [
            (1, (600, 0.06), (564, 636)), (3, (599, 36 / 599), (563, 635))]:
        sound = trial(target, 5, center, width)
        assert sound.shape == (2, 5 * RATE)
        for interval in (1, 2, 3):
            start = 2 * (interval - 1) * RATE
            left, right = sound[:, start:start + RATE]
            if interval != target:
                np.testing.assert_array_equal(left, right)
                continue
            before, after = np.fft.rfft(left), np.fft.rfft(right)
            hertz = np.arange(len(before))
            sign = np.where((hertz >= edges[0]) & (hertz <= edges[1]), -1, 1)
            np.testing.assert_allclose(after, sign * before, atol=1e-8)
        assert headphones["inverted_band"](sound, target) == edges
        assert not sound[:, RATE:2 * RATE].any()
        assert np.abs(sound).max() == pytest.approx(0.99)


def test_the_antiphase_trial_is_the_paper_s(headphones):
    sound = headphones["antiphase_trial"]("SFT") / 0.99
    t = np.arange(RATE) / RATE
    tone = np.sin(2 * np.pi * 200 * t)
    middle = slice(RATE // 10, -RATE // 10)
    for start, left, right in [(0, 1, 1), (1.5, 1, -1),
                               (3, 10 ** -0.3, 10 ** -0.3)]:
        first = round(start * RATE)
        heard = sound[:, first:first + RATE][:, middle]
        np.testing.assert_allclose(
            heard, np.outer([left, right], tone[middle]), atol=1e-7)
    # Half of a raised-cosine ramp is half way up.
    peaks = np.abs(sound[0, :RATE // 10]).reshape(-1, 441).max(axis=1)
    np.testing.assert_allclose(
        peaks, np.sin(np.pi / 2 * (np.arange(10) + 0.5) / 10) ** 2, atol=0.06)


def test_the_pool_has_each_place_as_often(headphones):
    written = sorted(path.stem for path in pathlib.Path().glob("huggins*"))
    assert len(written) == 12
    assert sorted(name[-1] for name in written) == list("111122223333")
    sound, rate = soundfile.read(f"{written[4]}.wav")
    assert headphones["inverted_band"](sound.T, int(written[4][-1])) == (
        564, 636)


@pytest.mark.parametrize("beat, low, high", [(7, 396.5, 403.5),
                                             (40, 380, 420)])
def test_the_beats_are_the_paper_s_table(beats, beat, low, high):
    t = np.arange(2 * RATE) / RATE
    tones = np.sin(2 * np.pi * np.outer([low, high], t))
    for kind, expected in [("binaural", tones),
                           ("monaural", np.stack([tones.sum(0) / 2] * 2))]:
        expected = expected * 0.1 / np.sqrt(np.mean(expected ** 2))
        np.testing.assert_allclose(
            beats["condition"](kind, beat, seconds=2), expected, atol=1e-7)


def test_the_beats_page_s_measurements_are_what_it_says(beats):
    binaural, monaural = beats["binaural"], beats["monaural"]
    assert [ear["strongest_hz"] for ear in binaural["channels"]] == [
        396.5, 403.5]
    assert binaural["channels"][0]["loudness_moves_hz"] is None
    assert monaural["channels"][0]["loudness_moves_hz"] == 7.0
    assert binaural["rms_dbfs"] == monaural["rms_dbfs"] == -20.0
    assert monaural["peak_dbfs"] - binaural["peak_dbfs"] == pytest.approx(
        3, abs=0.02)
