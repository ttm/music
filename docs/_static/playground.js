// The playground's controls. They write their values into the code the page
// shows, and what runs, and what is copied, is the text of that code.
(() => {
  const form = document.querySelector("form.playground");
  const shown = document.querySelector("#the-code pre");
  if (!form || !shown) return;
  const status = form.querySelector("[role=status]");
  const result = form.querySelector(".playground-result");
  const player = form.querySelector("audio");
  const button = form.querySelector("[type=submit]");
  const inputs = [...form.querySelectorAll("[name]:not(button)")];
  let worker, plots;
  let run = 0, asked = 0;

  // `start = 220` is highlighted as three spans: the name, the sign and the
  // value, which is the one to change.
  const values = {};
  for (const name of shown.querySelectorAll("span.n")) {
    const sign = name.nextElementSibling;
    if (sign?.textContent !== "=" || name.textContent in values) continue;
    values[name.textContent] = sign.nextElementSibling;
  }

  function write() {
    for (const input of inputs) {
      const number = input.type === "range";
      values[input.name].textContent =
        number ? input.value : `"${input.value}"`;
      if (number) {
        input.parentElement.querySelector("output").textContent =
          `${input.dataset.sign ?? ""}${input.value} ${input.dataset.unit}`;
      }
    }
  }

  function compute() {
    if (!worker) {
      worker = new Worker(form.dataset.worker, { type: "module" });
      worker.onmessage = receive;
      worker.onerror = () => fail("this browser could not start Python");
      status.textContent = "Fetching Python and music…";
    }
    button.disabled = true;
    asked = performance.now();
    worker.postMessage({
      run: ++run, code: shown.textContent, draw: true,
      files: ["test_signal.wav", "test_signal_f0.csv"] });
  }

  function fail(message) {
    button.disabled = false;
    status.textContent = `No sound: ${message.trim().split("\n").pop()}`;
    worker?.terminate();
    worker = undefined;
  }

  function receive({ data }) {
    if (data.run !== run) return;              // a newer one is on its way
    if (data.error) return fail(data.error);
    if (data.computing) {
      asked = performance.now();
      status.textContent = "Computing…";
      return;
    }
    const took = ((performance.now() - asked) / 1000).toFixed(1);
    for (const [name, bytes] of Object.entries(data.files)) {
      const link = form.querySelector(`[data-file="${name}"]`);
      if (link.href) URL.revokeObjectURL(link.href);
      const type = name.endsWith(".wav") ? "audio/wav" : "text/csv";
      link.href = URL.createObjectURL(new Blob([bytes], { type }));
      if (type === "audio/wav") player.src = link.href;
    }
    plots = data.plots;
    result.hidden = false;
    draw();
    button.disabled = false;
    status.textContent =
      `Computed by music ${data.version} in ${took} s.`;
  }

  // The steps an axis is marked at: 1, 2 or 5 times a power of ten.
  function ticks(low, high, about) {
    const rough = (high - low) / about;
    const power = 10 ** Math.floor(Math.log10(rough));
    const step = power * [1, 2, 5, 10].find(m => m * power >= rough);
    const marks = [];
    for (let k = Math.ceil(low / step); k * step <= high; k++) {
      marks.push(Number((k * step).toPrecision(12)));
    }
    return marks;
  }

  function plot(canvas, xs, ys, [bottom, top], line) {
    const wide = canvas.clientWidth, high = canvas.clientHeight;
    const scale = window.devicePixelRatio || 1;
    canvas.width = wide * scale;
    canvas.height = high * scale;
    const pen = canvas.getContext("2d");
    pen.scale(scale, scale);
    const style = getComputedStyle(form);
    const ink = style.getPropertyValue("--color-foreground-secondary");
    const left = 48, right = wide - 24, over = 8, under = high - 24;
    const last = xs[xs.length - 1];
    const x = v => left + (right - left) * v / last;
    const y = v => under - (under - over) * (v - bottom) / (top - bottom);
    pen.font = `12px ${style.fontFamily}`;
    pen.fillStyle = ink;
    pen.strokeStyle = style.getPropertyValue(
      "--color-background-border");
    pen.lineWidth = 1;
    pen.textAlign = "right";
    pen.textBaseline = "middle";
    for (const mark of ticks(bottom, top, 4)) {
      pen.beginPath();
      pen.moveTo(left, y(mark));
      pen.lineTo(right, y(mark));
      pen.stroke();
      pen.fillText(mark, left - 6, y(mark));
    }
    pen.textBaseline = "top";
    pen.textAlign = "center";
    for (const mark of ticks(0, last, wide < 480 ? 4 : 8)) {
      pen.fillText(mark, x(mark), under + 6);
    }
    pen.strokeStyle = style.getPropertyValue("--playground-line");
    pen.lineWidth = line;
    pen.lineJoin = "round";
    pen.beginPath();
    xs.forEach((v, i) => pen.lineTo(x(v), y(Math.max(bottom, ys[i]))));
    pen.stroke();
  }

  function draw() {
    if (!plots) return;
    const [pitch, spectrum] = form.querySelectorAll("canvas");
    const low = Math.min(...plots.pitch), high = Math.max(...plots.pitch);
    const room = Math.max(1, (high - low) * 0.08);
    plot(pitch, plots.time, plots.pitch, [low - room, high + room], 2);
    pitch.setAttribute("aria-label",
      `The pitch over time, between ${low.toFixed(1)} and `
      + `${high.toFixed(1)} hertz`);
    plot(spectrum, plots.hertz, plots.decibels, [-100, 0], 1.5);
    spectrum.setAttribute("aria-label",
      `The spectrum up to ${Math.round(plots.hertz.at(-1))} hertz`);
  }

  form.addEventListener("submit", event => {
    event.preventDefault();
    compute();
  });
  form.addEventListener("input", write);
  // Once Python is there, letting go of a control is enough.
  form.addEventListener("change", () => { if (plots) compute(); });
  form.elements.copy.addEventListener("click", async () => {
    await navigator.clipboard.writeText(shown.textContent);
    status.textContent = "Copied.";
  });
  window.addEventListener("resize", draw);
  new MutationObserver(draw).observe(
    document.body, { attributeFilter: ["data-theme"] });
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", draw);
  write();
})();
