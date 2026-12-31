// A headphone check for online experiments made with jsPsych 8. Every sound
// is computed in the participant's browser, so there are no files to host.
//
//   const check = headphoneCheck.createTimeline(jsPsych);
//   const task = {
//     timeline: [...],
//     conditional_function: () => headphoneCheck.passed(jsPsych),
//   };
//   jsPsych.run([check, task]);
//
// Two published checks: "huggins", Milne et al. (2021), Behavior Research
// Methods, https://doi.org/10.3758/s13428-020-01514-0, and "antiphase",
// Woods et al. (2017), Attention, Perception, & Psychophysics,
// https://doi.org/10.3758/s13414-017-1361-2. Cite the one you use.
//
// How it is made and tested, and every option:
// https://ttm.github.io/music/recipes/headphone_check.html
// MIT License, Copyright (c) 2026 Renato Fabbri
globalThis.headphoneCheck = (() => {
  // The RMS of the noises and of the full-strength tones, 14 dB below full
  // scale: a noise's peaks are some 13 dB above its RMS.
  const LEVEL = 0.2;

  // Numbers between 0 and 1 that a seed gives again, so that the noise each
  // participant heard can be made again from the data (mulberry32).
  function seeded(seed) {
    return () => {
      seed = (seed + 0x6d2b79f5) | 0;
      let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function whiteNoise(length, random) {
    const noise = new Float64Array(length);
    let power = 0;
    for (let i = 0; i < length; i++) {
      noise[i] = Math.sqrt(-2 * Math.log(1 - random()))
        * Math.cos(2 * Math.PI * random());
      power += noise[i] ** 2;
    }
    const scale = LEVEL / Math.sqrt(power / length);
    return noise.map(value => value * scale);
  }

  // The noise with its phase turned by 180 degrees from `low` to `high` Hz.
  // To turn a band over is to subtract it twice, so only the band's own
  // frequencies are computed, and no Fourier transform of the whole.
  function turnBand(noise, low, high, sampleRate) {
    const n = noise.length, turned = Float64Array.from(noise);
    const cosine = noise.map((_, i) => Math.cos(2 * Math.PI * i / n));
    const sine = noise.map((_, i) => Math.sin(2 * Math.PI * i / n));
    const first = Math.ceil(low * n / sampleRate - 1e-9);
    const last = Math.floor(high * n / sampleRate + 1e-9);
    for (let k = first; k <= last; k++) {
      let a = 0, b = 0;
      for (let i = 0, at = 0; i < n; i++, at = (at + k) % n) {
        a += noise[i] * cosine[at];
        b += noise[i] * sine[at];
      }
      a *= 4 / n;
      b *= 4 / n;
      for (let i = 0, at = 0; i < n; i++, at = (at + k) % n) {
        turned[i] -= a * cosine[at] + b * sine[at];
      }
    }
    return turned;
  }

  // A tone of a second with ramps of 100 ms, as Woods et al. have it.
  function tone(freq, rms, sampleRate) {
    const n = sampleRate, last = Math.floor(n / 10) - 1;
    return Float64Array.from({ length: n }, (_, i) => {
      const edge = Math.min(i, n - 1 - i, last) / last;
      return rms * Math.SQRT2 * Math.sin(Math.PI / 2 * edge) ** 2
        * Math.sin(2 * Math.PI * freq * i / sampleRate);
    });
  }

  // Sounds one after another, with `pause` seconds of silence between.
  function join(sounds, pause, sampleRate) {
    const gap = Math.round(pause * sampleRate);
    const length = sounds.reduce(
      (sum, [left]) => sum + left.length + gap, -gap);
    const channels = [new Float32Array(length), new Float32Array(length)];
    let at = 0;
    for (const sound of sounds) {
      channels.forEach((channel, ear) => channel.set(sound[ear], at));
      at += sound[0].length + gap;
    }
    // Now and then a noise has a peak past full scale. The whole trial then
    // goes down a little, both ears alike, rather than clip.
    const peak = Math.max(...channels.map(
      c => c.reduce((top, x) => Math.max(top, Math.abs(x)), 0)));
    if (peak > 0.99) {
      channels.forEach(c => c.forEach((x, i) => { c[i] = x * 0.99 / peak; }));
    }
    return { channels, sampleRate };
  }

  // Three noises of a second with a second between. In the target, 1, 2 or
  // 3, the right ear's phase is turned over within 6 % of 600 Hz. In an
  // `example` the target has a real tone in both ears instead, which is there
  // over loudspeakers too. Its level is ours, as the paper gives none.
  function hugginsTrial({ target, seed, sampleRate = 44100, example = false,
                          center = 600, width = 0.06 }) {
    const random = seeded(seed);
    return join([1, 2, 3].map(interval => {
      const noise = whiteNoise(sampleRate, random);
      if (interval !== target) return [noise, noise];
      if (example) {
        const faint = tone(center, LEVEL * 10 ** (-15 / 20), sampleRate);
        const both = noise.map((value, i) => value + faint[i]);
        return [both, both];
      }
      return [noise, turnBand(noise, center * (1 - width),
                              center * (1 + width), sampleRate)];
    }), 1, sampleRate);
  }

  // Three 200 Hz tones with half a second between, in the `order` given: S is
  // the standard, T the target, 6 dB quieter, and F the foil, as strong as
  // the standard and of opposite sign in the two ears.
  function antiphaseTrial({ order, sampleRate = 44100 }) {
    const standard = tone(200, LEVEL, sampleRate);
    const ears = { S: [1, 1], T: Array(2).fill(10 ** (-6 / 20)), F: [1, -1] };
    return join([...order].map(
      name => ears[name].map(gain => standard.map(x => x * gain))),
      0.5, sampleRate);
  }

  // What the volume is set with: the noise, or the tone, for four seconds.
  function volumeSound({ screen, seed = 1, sampleRate = 44100 }) {
    const length = 4 * sampleRate, ramp = sampleRate / 10;
    const sound = screen === "huggins"
      ? whiteNoise(length, seeded(seed))
      : Float64Array.from({ length }, (_, i) => LEVEL * Math.SQRT2
          * Math.sin(2 * Math.PI * 200 * i / sampleRate)
          * Math.min(1, i / ramp, (length - i) / ramp));
    return join([[sound, sound]], 0, sampleRate);
  }

  // A WAV file of 16 bits, which has no codec to mix the two ears.
  function wav({ channels, sampleRate }) {
    const length = channels[0].length, view = new DataView(
      new ArrayBuffer(44 + 4 * length));
    const text = (at, word) => [...word].forEach(
      (letter, i) => view.setUint8(at + i, letter.charCodeAt(0)));
    text(0, "RIFF"); view.setUint32(4, 36 + 4 * length, true);
    text(8, "WAVEfmt "); view.setUint32(16, 16, true);
    view.setUint16(20, 1, true); view.setUint16(22, 2, true);
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, 4 * sampleRate, true);
    view.setUint16(32, 4, true); view.setUint16(34, 16, true);
    text(36, "data"); view.setUint32(40, 4 * length, true);
    for (let i = 0; i < length; i++) {
      channels.forEach((channel, ear) => view.setInt16(
        44 + 4 * i + 2 * ear, Math.round(channel[i] * 32767), true));
    }
    return view.buffer;
  }

  const TEXT = {
    huggins: {
      volume: "Next you will hear a noise.",
      example: "You will hear three noises with silent gaps between them. "
        + "One of the noises has a faint tone in it.<br>In this example the "
        + "tone is in the second noise.",
      heard: "I heard the tone",
      not_heard: "I did not hear it",
      question: "Which noise had the faint tone in it?",
    },
    antiphase: {
      volume: "Next you will hear a tone.",
      example: "You will hear three tones, one after another. One of them is "
        + "quieter than the others.<br>In this example the quietest is the "
        + "second.",
      heard: "I heard it",
      not_heard: "I did not hear it",
      question: "Which tone was the quietest?",
    },
    headphones: "Please put on your headphones, in a quiet place.",
    set_volume: "Turn your volume down, then press Play. Turn it up until the "
      + "sound is as loud as it can be without being uncomfortable.",
    play: "Play",
    play_again: "Play again",
    next: "Continue",
    start: "Now {trials} like that one. Each plays once. After the third "
      + "sound, choose the one you were asked about.",
    begin: "Start",
    progress: "{trial} of {trials}",
  };

  // `trials` of a list, each of its items as often as can be, in any order.
  function deal(jsPsych, items, trials) {
    const dealt = [];
    while (dealt.length < trials) {
      dealt.push(...jsPsych.randomization.shuffle(items));
    }
    return dealt.slice(0, trials);
  }

  function createTimeline(jsPsych, options = {}) {
    const { screen = "huggins", trials = 6 } = options;
    if (screen !== "huggins" && screen !== "antiphase") {
      throw new Error(`headphoneCheck: screen is "huggins" or "antiphase", `
        + `not ${JSON.stringify(screen)}`);
    }
    // Each paper's own mark for its six trials: all six, and five.
    const { pass_mark = screen === "huggins" ? trials : trials - 1 } = options;
    const words = { ...TEXT, ...TEXT[screen], ...options.text };
    const Button = jsPsychHtmlButtonResponse;
    const Audio = jsPsychAudioButtonResponse;
    const tag = part => ({ task: "headphone-check", screen, part });
    const page = (part, ...lines) => ({
      type: Button, data: tag(part), choices: [lines.pop()],
      stimulus: lines.map(line => `<p>${line}</p>`).join(""),
    });
    const newSeed = () => jsPsych.randomization.randomInt(0, 2 ** 31 - 1);

    // An audio trial whose sound is computed as it starts, at the rate the
    // sound card runs at, so that nothing is converted on the way.
    function listen(part, make, trial) {
      let url, played;
      return {
        type: Audio, data: tag(part), ...trial,
        stimulus() {
          const context = jsPsych.pluginAPI.audioContext();
          const sampleRate = context ? context.sampleRate : 44100;
          const { sound, ...facts } = make(sampleRate);
          played = { ...facts, sample_rate: sampleRate };
          url = URL.createObjectURL(new Blob([wav(sound)],
                                             { type: "audio/wav" }));
          return url;
        },
        on_finish(data) {
          URL.revokeObjectURL(url);
          Object.assign(data, played, { stimulus: screen });
          trial.on_finish?.(data);
        },
      };
    }

    // Its sound can be played again until another button is chosen.
    const again = trial => ({
      timeline: [trial],
      loop_function: data => data.values()[0].response === 0,
    });

    let heard = false, correct = 0;
    const answers = screen === "huggins"
      ? deal(jsPsych, [1, 2, 3], trials).map(target => ({ target }))
      : deal(jsPsych, ["STF", "SFT", "TSF", "TFS", "FST", "FTS"], trials)
        .map(order => ({ order, target: order.indexOf("T") + 1 }));

    const volume = [
      page("instruction", words.headphones, words.volume, words.set_volume,
           words.play),
      again(listen("volume", sampleRate => {
        const facts = screen === "huggins" ? { seed: newSeed() } : {};
        return { ...facts, sound: volumeSound(
          { screen, ...facts, sampleRate }) };
      }, {
        prompt: `<p>${words.set_volume}</p>`,
        choices: [words.play_again, words.next],
      })),
    ];
    const example = [
      page("instruction", words.example, words.play),
      again(listen("example", sampleRate => {
        const seed = newSeed();
        return screen === "huggins"
          ? { seed, target: 2, sound: hugginsTrial(
              { target: 2, seed, sampleRate, example: true }) }
          : { order: "STS", target: 2,
              sound: antiphaseTrial({ order: "STS", sampleRate }) };
      }, {
        prompt: `<p>${words.example}</p>`,
        choices: [words.play_again, words.heard, words.not_heard],
        response_allowed_while_playing: false,
        on_finish(data) {
          heard = data.response === 1;
          data.heard = heard;
        },
      })),
    ];
    const test = {
      timeline: [
        page("instruction", words.start.replace("{trials}", trials),
             words.question, words.begin),
        ...answers.map((answer, index) => listen("response", sampleRate => {
          if (screen === "antiphase") {
            return { ...answer, sound: antiphaseTrial(
              { ...answer, sampleRate }) };
          }
          const seed = newSeed();
          return { ...answer, seed, sound: hugginsTrial(
            { ...answer, seed, sampleRate }) };
        }, {
          prompt: `<p>${words.question}</p><p>${words.progress
            .replace("{trial}", index + 1).replace("{trials}", trials)}</p>`,
          choices: ["1", "2", "3"],
          response_allowed_while_playing: false,
          post_trial_gap: 500,
          on_finish(data) {
            data.trial = index + 1;
            data.answer = data.response === null ? null : data.response + 1;
            data.correct = data.answer === data.target;
            correct += data.correct;
          },
        })),
      ],
      // Who does not hear the example's target, which is there on any
      // device, was left out of Milne et al.'s experiment.
      conditional_function: () => heard,
    };
    const result = {
      type: jsPsychCallFunction, func() {}, data: tag("result"),
      on_finish(data) {
        Object.assign(data, { heard, correct_trials: correct, trials,
          pass_mark, passed: heard && correct >= pass_mark });
      },
    };
    return {
      timeline: [...volume, ...example, test, result],
      on_timeline_start() { heard = false; correct = 0; },
    };
  }

  // Whether the last check that was taken was passed.
  function passed(jsPsych) {
    const results = jsPsych.data.get().filter(
      { task: "headphone-check", part: "result" }).values();
    return results.length > 0 && results[results.length - 1].passed;
  }

  return { createTimeline, passed, hugginsTrial, antiphaseTrial, volumeSound,
           turnBand, wav, TEXT };
})();
