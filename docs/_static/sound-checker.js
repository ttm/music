// The sound checker's form. It hands the chosen files to the page's own code,
// which runs in a worker, and shows what that code finds. Nothing is uploaded.
(() => {
  const form = document.querySelector("form.checker");
  const shown = document.querySelector("#the-code pre");
  if (!form || !shown) return;
  const status = form.querySelector("[role=status]");
  const result = form.querySelector(".checker-result");
  const input = form.querySelector("input[type=file]");
  const fields = [...form.querySelectorAll(".checker-asked input")];
  const button = form.querySelector("button");
  const MOST = 300e6;                          // bytes, for the browser's sake
  let worker, address, run = 0;

  function element(name, properties = {}, ...children) {
    const made = Object.assign(document.createElement(name), properties);
    made.append(...children);
    return made;
  }

  // Python leaves None where a file has no such value, or no name at all.
  const has = value => value !== undefined && value !== null;
  // A true minus sign, and never one before a zero.
  const say = (value, digits) =>
    (Number(value.toFixed(digits)) || 0).toFixed(digits).replace("-", "−");

  function pair(row, name, digits, unit) {
    const [left, right] = ["left", "right"].map(side => {
      const value = row[name.replace("*", side)];
      return has(value) ? `${say(value, digits)} ${unit}` : undefined;
    });
    if (row.channels < 2 || left === right) return left ?? "–";
    return `L ${left ?? "–"}, R ${right ?? "–"}`;
  }

  function length(row) {
    const parts = [`${say(row.seconds, 3)} s`];
    if (row.parts > 1) parts.push(`${row.parts} parts`);
    for (const end of ["before", "after"]) {
      const silence = row[`silence_${end}_ms`];
      if (silence) parts.push(`${say(silence, 1)} ms of silence ${end}`);
    }
    return parts.join(", ");
  }

  function loudness(row) {
    const rate = pair(row, "swells_*_hz", 1, "Hz");
    return rate === "–" ? rate
      : `${rate}; ${pair(row, "swells_*_percent", 0, "%")}`;
  }

  function ears(row) {
    if (row.ears !== "different") return row.ears ?? "–";
    const parts = [];
    const louder = row.left_louder_db, later = row.right_later_us;
    if (Math.abs(louder) >= 0.05) {
      parts.push(`${louder > 0 ? "left" : "right"} `
        + `${say(Math.abs(louder), 1)} dB louder`);
    }
    if (has(later) && Math.abs(later) >= 0.5) {
      parts.push(`${later > 0 ? "right" : "left"} `
        + `${say(Math.abs(later), 1)} µs later`);
    }
    parts.push(`differ from ${say(row.differ_from_hz, 0)} to `
      + `${say(row.differ_to_hz, 0)} Hz`);
    return parts.join(", ");
  }

  const COLUMNS = {
    "File": row => row.file,
    "As asked": row => row.asked === "as asked" ? "yes"
      : row.asked ? `No: ${row.asked}` : "–",
    "To look at": row => row.look_at || "–",
    "RMS": row => `${say(row.rms_dbfs, 1)} dB`,
    "Peak": row => `${say(row.peak_dbfs, 1)} dB`,
    "Length": length,
    "Tone": row => pair(row, "tone_*_hz", 1, "Hz"),
    "Loudness": loudness,
    "Ears": ears,
    "Format": row => `${row.format}, ${row.samples}, ${row.sample_rate} Hz`,
  };

  function table(rows) {
    const columns = Object.entries(COLUMNS).filter(
      ([name]) => name !== "As asked" || rows.some(row => row.asked));
    const head = element("tr", {}, ...columns.map(
      ([name]) => element("th", { scope: "col", textContent: name })));
    const body = rows.map(row => element("tr", {}, ...columns.map(
      ([, cell]) => element("td", { textContent: cell(row) }))));
    const box = element("div", { className: "table-wrapper checker-table" },
      element("table", { className: "docutils" },
        element("thead", {}, head), element("tbody", {}, ...body)));
    box.tabIndex = 0;                          // so that a keyboard scrolls it
    box.setAttribute("role", "region");
    box.setAttribute("aria-label", "What was measured in each file");
    return box;
  }

  function show({ rows, problems, differ, summary }, report) {
    result.replaceChildren();
    const flagged = rows.filter(row => row.look_at).length;
    const compared = rows.filter(row => row.asked);
    const met = compared.filter(row => row.asked === "as asked").length;
    const found = [...problems, ...differ];
    if (compared.length) {
      found.unshift(met === compared.length
        ? `As asked: ${met} of ${met}.`
        : `Not as asked: ${compared.length - met} of ${compared.length}. `
          + "The table says what differs.");
    }
    if (flagged) {
      found.push(`${flagged} of ${rows.length} measured `
        + `${rows.length > 1 ? "files have" : "file has"} something to look `
        + "at, in the table.");
    }
    result.append(found.length
      ? element("ul", {}, ...found.map(
        text => element("li", { textContent: text })))
      : element("p", { textContent: "Nothing to look at was found." }));
    if (rows.length) {
      if (address) URL.revokeObjectURL(address);
      address = URL.createObjectURL(new Blob([report], { type: "text/csv" }));
      const copy = element("button", {
        type: "button", textContent: "Copy the paragraph" });
      copy.addEventListener("click", async () => {
        try {
          await navigator.clipboard.writeText(summary);
          copy.textContent = "Copied";
        } catch {
          copy.textContent = "Not copied: select it instead";
        }
      });
      result.append(table(rows),
        element("p", {}, "Every value: ", element("a", {
          href: address, download: "report.csv",
          textContent: "report.csv" })),
        element("p", { textContent: "For the methods section, to complete "
          + "with what no file can say:" }),
        element("blockquote", {},
          element("p", { textContent: summary })),
        copy);
    }
    result.hidden = false;
  }

  function fail(message) {
    button.disabled = false;
    status.textContent = `Not checked: ${message.trim().split("\n").pop()}`;
    worker?.terminate();
    worker = undefined;
  }

  function receive({ data }) {
    if (data.run !== run) return;
    if (data.error) return fail(data.error);
    if (data.computing) {
      status.textContent = "Measuring…";
      return;
    }
    show(data.taken, data.files["report.csv"]);
    button.disabled = false;
    status.textContent = `Measured by music ${data.version}.`;
  }

  // What the fields ask of every file, as the table the code reads.
  function asked() {
    const filled = fields.filter(field => field.value !== "");
    if (!filled.length) return undefined;
    const lines = [filled.map(field => field.name),
      filled.map(field => field.value)];
    return new TextEncoder().encode(lines.join("\n")).buffer;
  }

  form.addEventListener("submit", async event => {
    event.preventDefault();
    const chosen = [...input.files];
    const request = asked();
    if (request && chosen.some(file => file.name === "asked.csv")) {
      status.textContent = "Empty the fields, or leave asked.csv out: "
        + "only one of them can say what was asked for.";
      return;
    }
    if (chosen.reduce((sum, file) => sum + file.size, 0) > MOST) {
      status.textContent = "More than 300 MB: check fewer files at a time.";
      return;
    }
    button.disabled = true;
    result.hidden = true;
    status.textContent = worker ? "Measuring…"
      : "Fetching Python and music, about 10 MB, the first time…";
    try {
      const inputs = {};
      for (const file of chosen) inputs[file.name] = await file.arrayBuffer();
      if (request) inputs["asked.csv"] = request;
      if (!worker) {
        worker = new Worker(form.dataset.worker, { type: "module" });
        worker.onmessage = receive;
        worker.onerror = () => fail("this browser could not start Python");
      }
      worker.postMessage({
        run: ++run, code: shown.textContent, folder: "stimuli", inputs,
        files: ["report.csv"],
        take: ["rows", "problems", "differ", "summary"],
      }, Object.values(inputs));
    } catch (error) {
      fail(String(error.message || error));
    }
  });
})();
