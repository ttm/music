// Runs the code of the playground, of the sound maker and of the sound checker
// in Python, off the page's own thread, so the page still scrolls meanwhile.
import { loadPyodide } from
  "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/pyodide.mjs";

// Not pinned: between a release's commit and its upload, the version these
// pages describe is not on PyPI yet, and an install of it would fail.
const ready = (async () => {
  const python = await loadPyodide();
  await python.loadPackage(["micropip", "numpy", "soundfile"]);
  await python.runPythonAsync(
    "import micropip\nawait micropip.install('music')\nimport music");
  return python;
})();
// Reported by the run that awaits it, not as an unhandled rejection.
ready.catch(() => {});

// What the playground draws, from the names its code leaves: the pitch at some
// 600 samples, and each of 600 bands' strongest bin. An integer has 32 bits
// here, which a bin times the rate would pass, so the ratio is taken first.
const MEASURE = `
import numpy as np
_n = len(sound)
_every = max(1, _n // 600)
_level = np.abs(np.fft.rfft(sound * np.hanning(_n)))
_edges = np.linspace(0, len(_level), 601).astype(int)[:-1]
_band = np.maximum.reduceat(_level, _edges)
{"time": t[::_every], "pitch": path[::_every],
 "hertz": _edges * (rate / _n),
 "decibels": 20 * np.log10(np.maximum(_band / _band.max(), 1e-6))}
`;

// The files a page gives its code, in place of those of the run before.
function put(FS, folder, inputs) {
  if (!FS.analyzePath(folder).exists) FS.mkdir(folder);
  for (const name of FS.readdir(folder)) {
    if (name !== "." && name !== "..") FS.unlink(`${folder}/${name}`);
  }
  for (const [name, bytes] of Object.entries(inputs)) {
    FS.writeFile(`${folder}/${name}`, new Uint8Array(bytes));
  }
}

self.onmessage = async ({ data }) => {
  const { run, code, files, draw, folder, inputs, take = [] } = data;
  try {
    const python = await ready;
    self.postMessage({ run, computing: true });
    if (folder) put(python.FS, folder, inputs);
    const names = python.globals.get("dict")();
    await python.runPythonAsync(code, { globals: names });
    let plots;
    if (draw) {
      const measured = python.runPython(MEASURE, { globals: names });
      plots = measured.toJs({ dict_converter: Object.fromEntries });
      measured.destroy();
    }
    const taken = {};
    for (const name of take) {
      const value = names.get(name);
      taken[name] = value?.toJs
        ? value.toJs({ dict_converter: Object.fromEntries }) : value;
      value?.destroy?.();
    }
    names.destroy();
    const written = {};
    for (const name of files) written[name] = python.FS.readFile(name);
    const version = python.runPython("music.__version__");
    self.postMessage({ run, plots, version, files: written, taken });
  } catch (error) {
    self.postMessage({ run, error: String(error.message || error) });
  }
};
