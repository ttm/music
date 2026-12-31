// The sound maker's controls, made from the code the page shows. A line such
// as `freq = 1000  # Hz, 20 to 20000` is a control: its name, its value, its
// unit and its range. One that ends in `# sine, square or sawtooth` is a
// choice. What runs, and what is copied, is the text of that code.
(() => {
  const script = document.currentScript;
  const CONTROL = /^(\w+) = (\S+) +# (.+)$/;
  const RANGE = /^(?:(.+), )?([\d.]+) to ([\d.]+)(, whole)?$/;
  let worker, started = false, run = 0, waiting;

  // Python that never started, for want of a network say, is asked again.
  function restart() {
    worker?.terminate();
    worker = waiting = undefined;
  }

  function ask(message, maker) {
    if (!worker) {
      worker = new Worker(script.dataset.worker, { type: "module" });
      worker.onmessage = ({ data }) => {
        if (data.run !== run || !waiting) return;   // another was asked for
        const maker = waiting;
        if (data.computing) started = true;
        else waiting = undefined;
        maker.receive(data);
        if (data.error && !started) restart();
      };
      worker.onerror = () => {
        waiting?.fail("this browser could not start Python");
        restart();
      };
    }
    waiting = maker;
    worker.postMessage({ ...message, run: ++run });
  }

  function element(name, properties = {}, ...children) {
    const made = Object.assign(document.createElement(name), properties);
    made.append(...children);
    return made;
  }

  // The highlighter splits a line into spans: the value's follows the sign.
  function valueSpan(pre, name) {
    for (const found of pre.querySelectorAll("span.n")) {
      const sign = found.nextElementSibling;
      if (found.textContent === name && sign?.textContent === "=") {
        return sign.nextElementSibling;
      }
    }
  }

  function control(pre, [, name, value, comment]) {
    const span = valueSpan(pre, name);
    const range = comment.match(RANGE);
    const words = name[0].toUpperCase() + name.slice(1);
    if (range) {
      const [, unit, min, max, whole] = range;
      const input = element("input", {
        type: "number", name, value: +value, min, max, required: true,
        step: whole ? "1" : "any" });
      // A number the code writes with a point keeps it, so that Python
      // reads 440 as 440.0. Up to 2.5.0 the package's phases, counted in
      // the browser's 32 bits, wrapped round for whole numbers.
      input.addEventListener("input", () => {
        if (!input.checkValidity()) return;
        const typed = String(+input.value);
        span.textContent = value.includes(".") && !typed.includes(".")
          ? `${typed}.0` : typed;
      });
      return element("label", {}, `${words} `,
        element("output", { textContent: unit ?? "" }), input);
    }
    const quote = value.startsWith('"') ? '"' : "";
    const select = element("select", { name });
    for (const choice of comment.split(/, | or /)) {
      select.append(element("option", {
        textContent: choice, selected: quote + choice + quote === value }));
    }
    select.addEventListener("change", () => {
      span.textContent = quote + select.value + quote;
    });
    return element("label", {}, `${words} `, select);
  }

  for (const box of document.querySelectorAll(".maker")) {
    const pre = box.querySelector("pre");
    // The sound, and the table some blocks write beside it.
    const files = Array.from(
      pre.textContent.matchAll(/"(\w+\.(?:wav|csv))"/g), ([, file]) => file);
    const title = box.closest("section").querySelector("h2");
    const lines = pre.textContent.split("\n");
    const controls = lines.map(line => line.match(CONTROL)).filter(Boolean);
    const button = element("button", {
      type: "submit", textContent: "Make the sound" });
    const copy = element("button", {
      type: "button", textContent: "Copy the code" });
    const status = element("span", { className: "playground-status" });
    status.setAttribute("role", "status");
    const player = element("audio", { className: "sound", controls: true });
    const links = files.map(file =>
      element("a", { download: file, textContent: file }));
    const result = element("div", { hidden: true }, player,
      element("p", {}, "Download ",
        ...links.flatMap((link, i) => i ? [" and ", link] : [link])));
    const form = element("form", { className: "playground" },
      element("div", { className: "playground-controls" },
        ...controls.map(found => control(pre, found))),
      element("p", { className: "playground-actions" }, button, copy, status),
      result);
    const name = title.firstChild.textContent.trim();
    form.setAttribute("aria-label", name);
    player.setAttribute("aria-label", `${name}, as computed`);

    const maker = {
      fail(message) {
        button.disabled = false;
        status.textContent = `No sound: ${message.trim().split("\n").pop()}`;
      },
      receive(data) {
        if (data.error) return maker.fail(data.error);
        if (data.computing) {
          status.textContent = "Computing…";
          return;
        }
        for (const link of links) {
          if (link.href) URL.revokeObjectURL(link.href);
          const type = link.download.endsWith("wav") ? "audio/wav" : "text/csv";
          link.href = URL.createObjectURL(
            new Blob([data.files[link.download]], { type }));
        }
        player.src = links[0].href;
        result.hidden = false;
        button.disabled = false;
        status.textContent = `Computed by music ${data.version}.`;
      },
    };
    form.addEventListener("submit", event => {
      event.preventDefault();
      // One worker answers all the forms, the last one asked.
      waiting?.stop();
      button.disabled = true;
      status.textContent = started ? "Computing…"
        : "Fetching Python and music, about 10 MB, the first time…";
      ask({ code: pre.textContent, files }, maker);
    });
    maker.stop = () => {
      button.disabled = false;
      status.textContent = "";
    };
    copy.addEventListener("click", async () => {
      // The code keeps the last value that was in range.
      if (!form.reportValidity()) return;
      try {
        await navigator.clipboard.writeText(pre.textContent);
        status.textContent = "Copied.";
      } catch {
        status.textContent = "Not copied: select the code below instead.";
      }
    });
    box.prepend(form);
  }
})();
