"""The headphone check for jsPsych, against the Python functions of its page.

`docs/_extra/headphone-check/headphone-check.js` computes its sounds in the
participant's browser. Node runs it here: its samples are compared with those
of the functions that `docs/recipes/headphone_check.rst` shows, and the check
is taken with a stand-in for jsPsych, which calls a trial's functions in the
order jsPsych does. The page around it was tried in Chrome.
"""
import json
import pathlib
import re
import shutil
import subprocess

import numpy as np
import pytest

from tools import listen

DOCS = pathlib.Path(__file__).parent.parent / "docs"
FOLDER = DOCS / "_extra" / "headphone-check"
PAGE = (DOCS / "recipes" / "headphone_check.rst").read_text(encoding="utf-8")
LEVEL = 0.2
NODE = shutil.which("node")
needs_node = pytest.mark.skipif(not NODE, reason="the script needs Node")

# What runs a timeline as jsPsych does. `take(options, answer)` takes the
# check, `answer(part, row)` being the button pressed, and gives the rows.
STAND_IN = """
require(process.argv[1]);
const [Button, Sound, Call] = ["button", "sound", "call"];
Object.assign(globalThis, { jsPsychHtmlButtonResponse: Button,
  jsPsychAudioButtonResponse: Sound, jsPsychCallFunction: Call });
function stand_in(rate = 48000) {
  const rows = [], pages = [];
  const about = found => ({ values: () => found, filter: wanted => about(
    found.filter(row => Object.entries(wanted).every(
      ([name, value]) => row[name] === value))) });
  return { rows, pages,
    data: { get: () => about(rows) },
    pluginAPI: { audioContext: () => rate && { sampleRate: rate } },
    randomization: {
      shuffle: list => list.map(x => [Math.random(), x]).sort(
        (a, b) => a[0] - b[0]).map(pair => pair[1]),
      randomInt: (low, high) => low
        + Math.floor(Math.random() * (high - low + 1)) } };
}
function run(jsPsych, trial, answer) {
  if (trial.conditional_function && !trial.conditional_function()) return [];
  trial.on_timeline_start?.();
  if (trial.timeline) {
    let rows;
    do rows = trial.timeline.flatMap(t => run(jsPsych, t, answer));
    while (trial.loop_function?.({ values: () => rows }));
    return rows;
  }
  const stimulus = typeof trial.stimulus === "function" ? trial.stimulus()
    : trial.stimulus;
  jsPsych.pages.push([trial.data.part, stimulus, trial.prompt, trial.choices]);
  const row = { ...trial.data, stimulus, response: null };
  // jsPsych writes the row before on_finish, which can still change it.
  if (trial.type !== Call) row.response = answer(row.part, jsPsych.rows);
  jsPsych.rows.push(row);
  trial.on_finish?.(row);
  return [row];
}
function take(options, answer, rate) {
  const jsPsych = stand_in(rate);
  run(jsPsych, headphoneCheck.createTimeline(jsPsych, options), answer);
  return { rows: jsPsych.rows, pages: jsPsych.pages,
           passed: headphoneCheck.passed(jsPsych) };
}
"""


def node(code):
    """What some JavaScript gives, run after the script and the stand-in."""
    done = subprocess.run(
        [NODE, "-e", f"{STAND_IN}\nconsole.log(JSON.stringify((() => "
                     f"{{ {code} }})()))",
         str(FOLDER / "headphone-check.js")],
        capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def samples(call):
    """The two channels of a sound the script computes."""
    return np.array(node(f"return headphoneCheck.{call}"
                         ".channels.map(c => [...c])"))


@pytest.fixture(scope="module")
def page():
    """The functions the page shows, at 44.1 kHz."""
    names: dict = {}
    for block in listen.blocks(PAGE):
        exec(block.code, names)
    exec(re.search(r"   def inverted_band.*?(?=\n\n   inverted_band)", PAGE,
                   re.DOTALL).group(0).replace("\n   ", "\n").strip(), names)
    return names


@needs_node
@pytest.mark.parametrize("target, rate", [(1, 44100), (2, 48000), (3, 8000)])
def test_a_huggins_trial_turns_the_band_the_page_turns(page, target, rate):
    sound = samples(f"hugginsTrial({{target: {target}, seed: {7 + target}, "
                    f"sampleRate: {rate}}})")
    assert sound.shape == (2, 5 * rate)
    for interval in (1, 2, 3):
        start = 2 * (interval - 1) * rate
        left, right = sound[:, start:start + rate]
        if interval == target:
            spectrum = np.fft.rfft(left)
            spectrum[564:637] *= -1
            np.testing.assert_allclose(right, np.fft.irfft(spectrum, rate),
                                       atol=2e-7)
        else:
            np.testing.assert_array_equal(left, right)
        # White and Gaussian: each half of the spectrum has half the power,
        # and the fourth moment is three times the second's square.
        power = np.abs(np.fft.rfft(left)) ** 2
        assert power[:rate // 4].sum() / power.sum() == pytest.approx(
            0.5, abs=0.03)
        assert np.mean(left ** 4) / np.mean(left ** 2) ** 2 == pytest.approx(
            3, abs=0.2)
        assert not sound[:, start + rate:start + 2 * rate].any()
    if rate == page["rate"]:
        assert page["inverted_band"](sound, target) == (564, 636)


@needs_node
def test_the_noises_have_one_level_and_never_clip():
    peaks = node("""
        const found = [];
        for (let seed = 0; seed < 40; seed++) {
          const { channels: [left] } = headphoneCheck.hugginsTrial(
            { target: 1, seed, sampleRate: 16000 });
          found.push([left.reduce((top, x) => Math.max(top, Math.abs(x)), 0),
            Math.sqrt(left.subarray(0, 16000).reduce((s, x) => s + x * x, 0)
                      / 16000)]);
        }
        return found;""")
    peak, rms = np.array(peaks).T
    assert peak.max() <= 0.99 + 1e-7
    # Only where a peak would have clipped is the trial any quieter.
    np.testing.assert_allclose(rms[peak < 0.98], LEVEL, rtol=1e-6)
    assert (peak < 0.98).sum() > 20 and rms.min() > 0.85 * LEVEL


@needs_node
def test_the_example_has_a_tone_in_both_ears():
    rate = 16000
    sound = samples("hugginsTrial({target: 2, seed: 3, sampleRate: 16000, "
                    "example: true})")
    np.testing.assert_array_equal(*sound)
    second = np.abs(np.fft.rfft(sound[0, 2 * rate:3 * rate])) * 2 / rate
    # 15 dB below the noise, less what its ramps take away.
    tone = LEVEL * 10 ** (-15 / 20) * np.sqrt(2) * 0.9
    assert second.argmax() == 600
    assert second[600] == pytest.approx(tone, rel=0.15)


@needs_node
@pytest.mark.parametrize("order", ["SFT", "TSF", "FTS"])
def test_an_antiphase_trial_is_the_page_s(page, order):
    sound = samples(f"antiphaseTrial({{order: '{order}'}})")
    expected = page["antiphase_trial"](order) / 0.99 * LEVEL * np.sqrt(2)
    np.testing.assert_allclose(sound, expected, atol=1e-7)


@needs_node
def test_the_volume_is_set_with_the_check_s_own_sound():
    noise = samples("volumeSound({screen: 'huggins', sampleRate: 16000})")
    np.testing.assert_array_equal(*noise)
    assert noise.shape == (2, 64000)
    assert np.sqrt(np.mean(noise[0] ** 2)) == pytest.approx(LEVEL, rel=0.05)
    tone = samples("volumeSound({screen: 'antiphase', sampleRate: 16000})")
    np.testing.assert_array_equal(*tone)
    t = np.arange(64000) / 16000
    whole = LEVEL * np.sqrt(2) * np.sin(2 * np.pi * 200 * t)
    np.testing.assert_allclose(tone[0, 1600:-1600], whole[1600:-1600],
                               atol=1e-7)


@needs_node
def test_the_wav_file_has_the_samples(tmp_path):
    written = node("""
        const sound = headphoneCheck.antiphaseTrial(
          { order: "SFT", sampleRate: 8000 });
        return [[...new Uint8Array(headphoneCheck.wav(sound))],
                sound.channels.map(c => [...c])];""")
    (tmp_path / "trial.wav").write_bytes(bytes(written[0]))
    soundfile = pytest.importorskip("soundfile")
    read, rate = soundfile.read(tmp_path / "trial.wav", dtype="int16")
    assert rate == 8000
    np.testing.assert_array_equal(read.T,
                                  np.round(np.array(written[1]) * 32767))


# Hears the volume's sound twice, presses a button at the example, and then
# 1, 2, 3, 1, 2, 3.
ANSWER = """
  return take(%s, (part, rows) => {
    const number = rows.filter(row => row.part === "response").length;
    if (part === "volume") return rows.some(r => r.part === "volume") ? 1 : 0;
    if (part === "example") return %s;
    return part === "response" ? number %% 3 : 0;
  }, %s);
"""


@needs_node
@pytest.mark.parametrize("screen", ["huggins", "antiphase"])
def test_the_check_is_taken_and_scored(screen):
    taken = node(ANSWER % (json.dumps({"screen": screen}), 1, 48000))
    rows = taken["rows"]
    parts = [row["part"] for row in rows]
    assert parts == ["instruction", "volume", "volume", "instruction",
                     "example", "instruction", *["response"] * 6, "result"]
    assert {row["task"] for row in rows} == {"headphone-check"}
    trials = rows[6:12]
    assert sorted(row["target"] for row in trials) == [1, 1, 2, 2, 3, 3]
    assert [row["answer"] for row in trials] == [1, 2, 3, 1, 2, 3]
    assert [row["trial"] for row in trials] == [1, 2, 3, 4, 5, 6]
    assert all(row["correct"] == (row["answer"] == row["target"])
               and row["sample_rate"] == 48000 and row["stimulus"] == screen
               for row in trials)
    if screen == "antiphase":
        assert sorted(row["order"] for row in trials) == [
            "FST", "FTS", "SFT", "STF", "TFS", "TSF"]
        assert all(row["order"][row["target"] - 1] == "T" for row in trials)
    else:
        assert len({row["seed"] for row in trials}) == 6
    right = sum(row["correct"] for row in trials)
    mark = {"huggins": 6, "antiphase": 5}[screen]
    result = rows[-1]
    assert (result["correct_trials"], result["pass_mark"]) == (right, mark)
    assert result["heard"] and result["passed"] == (right >= mark)
    assert taken["passed"] == result["passed"]


@needs_node
@pytest.mark.parametrize("screen, wrong, passed", [
    ("huggins", 0, True), ("huggins", 1, False),
    ("antiphase", 0, True), ("antiphase", 1, True), ("antiphase", 2, False)])
def test_the_mark_is_the_paper_s(screen, wrong, passed):
    # The shuffle is made to leave the order alone, so the answers are known.
    taken = node(f"""
        const jsPsych = stand_in();
        jsPsych.randomization.shuffle = list => list;
        const targets = {{ huggins: [1, 2, 3, 1, 2, 3],
                          antiphase: [2, 3, 1, 1, 3, 2] }}["{screen}"];
        run(jsPsych, headphoneCheck.createTimeline(
          jsPsych, {{ screen: "{screen}" }}), (part, rows) => {{
            if (part !== "response") return 1;
            const n = rows.filter(row => row.part === "response").length;
            return n < {wrong} ? targets[n] % 3 : targets[n] - 1;
          }});
        return [headphoneCheck.passed(jsPsych), jsPsych.rows.at(-1)];""")
    assert taken[0] is passed
    assert taken[1]["correct_trials"] == 6 - wrong


@needs_node
def test_who_does_not_hear_the_example_is_not_asked_more():
    # Whatever the mark: even at 0, not hearing it is not passing.
    taken = node(ANSWER % ('{"pass_mark": 0}', 2, 44100))
    parts = [row["part"] for row in taken["rows"]]
    assert parts[-2:] == ["example", "result"] and "response" not in parts
    assert taken["rows"][-1]["heard"] is False and taken["passed"] is False


@needs_node
def test_the_sound_heard_is_computed_again_from_the_data():
    same = node("""
        const jsPsych = stand_in(8000), kept = [];
        const create = URL.createObjectURL;
        URL.createObjectURL = blob => { kept.push(blob); return "blob:x"; };
        run(jsPsych, headphoneCheck.createTimeline(jsPsych),
            part => part === "response" ? 0 : 1);
        URL.createObjectURL = create;
        const last = jsPsych.rows.at(-2);
        const again = headphoneCheck.wav(headphoneCheck.hugginsTrial(
          { ...last, sampleRate: last.sample_rate }));
        return [kept.at(-1).size, again.byteLength, last.sample_rate];""")
    assert same == [44 + 4 * 5 * 8000, 44 + 4 * 5 * 8000, 8000]


@needs_node
def test_options_and_words_are_taken():
    taken = node(ANSWER % (json.dumps(
        {"trials": 4, "pass_mark": 0, "text": {"question": "Quale rumore?"}}),
        1, "null"))
    trials = [page for page in taken["pages"] if page[0] == "response"]
    assert len(trials) == 4 and taken["passed"] is True
    assert "Quale rumore?" in trials[0][2] and "1 of 4" in trials[0][2]
    # Without Web Audio there is no rate to ask for: CD's.
    assert taken["rows"][-2]["sample_rate"] == 44100
    refused = node("""try { headphoneCheck.createTimeline(stand_in(),
        { screen: "beat" }); } catch (error) { return error.message; }""")
    assert refused == ('headphoneCheck: screen is "huggins" or "antiphase", '
                       'not "beat"')


def test_the_page_loads_what_the_documentation_says_to_load():
    shown = re.search(r"\.\. code-block:: html\n\n((?:   .*\n|\n)+)",
                      PAGE).group(1)
    demo = (FOLDER / "index.html").read_text(encoding="utf-8")
    named = re.compile(r"https://unpkg\.com/((?:@jspsych/)?[\w-]+)@")
    assert set(named.findall(shown)) == set(named.findall(demo))
    # The page pins what it loads, each file with its hash.
    for tag in re.findall(r"<(?:script|link)[^>]*unpkg[^>]*>", demo):
        assert re.search(r'@\d+\.\d+\.\d+/.*integrity="sha384-', tag), tag
