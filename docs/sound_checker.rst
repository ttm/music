:og:description: Check the sound files of an experiment in the browser: levels, clipping, fades, silence, tones, modulation, what differs between the ears, and whether each file is what you asked for. With a paragraph for the methods section. Nothing is uploaded.
:og:title: Check audio stimuli online: levels, clipping, ramps, interaural differences

Sound checker
=============

What is in the sound files of your experiment? Choose them, all at once if
you like. Each is measured, what may not be meant to be there is pointed out,
and the numbers are put into a paragraph for the methods section. If you say
what you asked a colleague, a program or an AI assistant for, each file is
compared with it. **The files stay on your computer:** the package runs in
your browser, and nothing is uploaded.

.. raw:: html

   <form class="playground checker" aria-label="Sound checker" data-worker="_static/playground-worker.js">
     <p><label>Sound files: WAV, FLAC, AIFF, OGG or MP3, up to two minutes each
       <input type="file" multiple required accept=".wav,.flac,.aif,.aiff,.ogg,.mp3,.csv"></label></p>
     <details class="checker-asked">
       <summary>What did you ask for? (optional)</summary>
       <p>Fill in what you know. Every file is compared with it.</p>
       <div class="playground-controls">
         <label>Length, s <input type="number" step="any" min="0" name="seconds"></label>
         <label>Tone, left or only channel, Hz <input type="number" step="any" min="0" name="tone_left_hz"></label>
         <label>Tone, right channel, Hz <input type="number" step="any" min="0" name="tone_right_hz"></label>
         <label>Loudness rises and falls at, Hz <input type="number" step="any" min="0" name="swells_hz"></label>
         <label>Depth of that, % <input type="number" step="any" min="0" max="100" name="swells_percent"></label>
         <label>RMS level, dB re full scale <input type="number" step="any" max="0" name="rms_dbfs"></label>
         <label>Left louder by, dB <input type="number" step="any" name="left_louder_db"></label>
         <label>Right later by, µs <input type="number" step="any" name="right_later_us"></label>
       </div>
       <p>For a set whose files differ, choose a table named <code>asked.csv</code> with the files instead.</p>
     </details>
     <p class="playground-actions">
       <button type="submit">Check the files</button>
       <span class="playground-status" role="status"></span>
     </p>
     <div class="checker-result" hidden></div>
   </form>
   <noscript><p>The checker needs JavaScript. The code below runs without it.</p></noscript>
   <script src="_static/sound-checker.js" defer></script>

The first check downloads Python for the browser, about 10 MB, from jsDelivr,
and ``music`` from PyPI. The ones after it start at once.

What it measures
----------------

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - In the report
     - What it is
   * - Silence
     - A millisecond or more at the start or the end that is 80 dB below the
       peak. Silence at the start delays the sound: subtract it from reaction
       times. The rest is measured without it.
   * - Parts
     - Stretches of sound with a fifth of a second of silence, or more,
       between them.
   * - RMS and peak
     - In decibels re full scale, over all channels together. A full-scale
       sine has an RMS level of -3.0 dB here; some programs call that 0.
   * - Tone
     - The strongest frequency of each channel, where a tenth of the power is
       around it. A noise or a sweep has none.
   * - Loudness
     - The rate, from 0.5 to 200 Hz, at which the loudness rises and falls,
       and the depth of the sine that fits it best. An amplitude modulation
       gives its own depth; two equal tones that beat give 67 %.
   * - Ears
     - Whether the two channels are identical or opposite in sign. If neither:
       how much louder the left one is, how many microseconds later the right
       one is where a delay of up to a millisecond explains the difference,
       and the band that holds 98 % of the difference.
   * - To look at
     - Three samples in a row at full scale, a sound that starts or stops
       without a fade, an offset, and a lossy format. In a set, also formats
       that differ, and RMS levels more than half a decibel apart.

The tone and the loudness of a sound in several parts are left out, since the
rhythm of the parts would pass for a modulation. Check one part at a time to
have them.

A short noise has peaks by chance. Under about a third of a second, or in a
band a third of an octave wide, one of them can pass for a tone, and a chance
swell for a modulation. So can a sweep over a narrow band pass for the tone in
its middle. A tone, a beat or a modulation that is there is found.

What was asked for
------------------

Code that makes a stimulus can run without an error and make another one: the
ears exchanged, a modulation at half its rate, 44,100 samples a second saved
as 48,000. Nothing fails, and few of these can be heard. So the file is
compared with the request, whoever or whatever wrote the code. A value counts
as met within:

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Asked for
     - Met within
   * - Length, silence at the ends
     - 1 ms
   * - Tones and loudness rates
     - 0.1 Hz or a thousandth, whichever is more. In a sound under a
       second, 0.1 Hz divided by its length in seconds
   * - The band in which the ears differ
     - 10 Hz or a thousandth, whichever is more
   * - Loudness depth
     - 2 percentage points
   * - Levels, and the left ear's over the right's
     - 0.5 dB
   * - Delay of the right ear
     - 10 µs. A steady tone repeats, so any whole number of its cycles more
       or less is met too: at 1000 Hz, 700 µs late is 300 µs early
   * - Sample rate, format, channels, parts, ears
     - Exactly

Where the numbers fit one of the usual mistakes, it is named: the ears are
swapped, both ears have the same sound, a rate is half or twice what it should
be, or the samples were computed for another rate than the file's.

A set is compared with a table, ``asked.csv``, chosen along with its files.
Its columns are any of those of ``report.csv``, and an empty cell asks for
nothing. A name can be a pattern, in which capitals do not matter, and
``tone_hz``, without a side, is asked of every channel:

.. code-block:: text

   file,seconds,tone_hz,tone_left_hz,tone_right_hz,rms_dbfs
   *.wav,10,,,,-25
   beat_10.wav,,,200,210,
   control.wav,,205,,,

The report of a set that is right can serve as the request for the next one:
save it as ``asked.csv``, and what changed is named.

What no file can say
--------------------

A methods section also needs what is not in the files:

- the headphones or loudspeakers, and the sound card or device;
- the level at the ear in dB SPL, the weighting, and how it was calibrated.
  The levels here are digital, and say nothing of how loud the sound was;
- the software that played the files, and whether it changed their sample
  rate;
- the shape and the length of the fades, and the seeds of any noise. If the
  sounds were computed, the code says all this at once: share it.

To cite the measurements, cite the package and the article it implements:
Fabbri, R., Vieira da Silva Junior, V., Pessotti, A. C. S., Corrêa, D. C., &
Oliveira Jr., O. N. (2017). `Musical elements in the discrete-time
representation of sound <https://arxiv.org/abs/1412.6853>`_.
arXiv:1412.6853.

The code
--------

This is what runs. It reads the folder ``stimuli``, with ``asked.csv`` if it is
there, and writes ``report.csv``, so after ``pip install music`` it does the
same on any machine.

.. code-block:: python

   import csv
   import math
   from fnmatch import fnmatchcase
   from pathlib import Path
   from unicodedata import normalize

   import music
   import music.mcp
   import numpy as np
   import soundfile


   def rms(sound):
       return np.sqrt(np.mean(sound ** 2))


   def tone(channel, strongest):
       """The strongest frequency, if a tenth of the power is within three
       bins of it; None for a noise or a sweep, whose power goes on beyond."""
       power = np.abs(np.fft.rfft(channel * np.hanning(len(channel)))) ** 2
       power[:2] = 0
       peak = int(power.argmax())
       near = power[max(0, peak - 3):peak + 4].sum()
       around = power[max(0, peak - 12):peak + 13].sum()
       alone = near > power.sum() / 10 and near > 0.4 * around
       return round(strongest, 2) if alone else None


   def modulation(channel, rate, about):
       """The rate at which the loudness swells, and the depth, up to 100 %,
       of the sine that fits it best; None if less than a third of what
       moves below 200 Hz moves at that rate, or for under four cycles. In a
       short sound few rates can be told apart, and more than a third must."""
       half = np.fft.fft(channel - channel.mean())
       half[len(half) // 2 + 1:] = 0
       loudness = 2 * np.abs(np.fft.ifft(half))
       window = np.hanning(len(loudness))
       moves = np.abs(np.fft.rfft((loudness - loudness.mean()) * window)) ** 2
       hertz = np.fft.rfftfreq(len(loudness), 1 / rate)
       moves[(hertz < 0.5) | (hertz > 200)] = 0
       bin_width = rate / len(loudness)
       near = np.abs(hertz - about) < 3.5 * bin_width
       least = 1 / 3 + 2 / 3 * min(1, 7 * bin_width / 200)
       if about < 4 * bin_width or moves[near].sum() < least * moves.sum():
           return None, None
       exact = music.mcp.measure(loudness, rate)["channels"][0]["strongest_hz"]
       if abs(exact - about) > bin_width:
           exact = about
       turns = np.arange(len(loudness)) / rate * exact
       window *= loudness
       swell = 2 * np.abs((window * np.exp(-2j * np.pi * turns)).sum())
       percent = min(100.0, 100 * float(swell / window.sum()))
       return round(exact, 2), round(percent, 1)


   def fit(left, right, lag):
       """The delay in samples that fits best near `lag`, and the share of the
       power that it leaves unexplained, away from the sound's ends."""
       turn = 2 * np.pi * np.fft.rfftfreq(len(left))
       other = np.fft.rfft(right)
       cross = np.fft.rfft(left) * np.conj(other)
       weight = np.abs(cross) * turn
       phase = np.angle(cross * np.exp(-1j * turn * lag))
       lag = lag + (weight * phase).sum() / (weight * turn).sum()
       inner = slice(len(left) // 10, len(left) - len(left) // 10)
       moved = np.fft.irfft(other * np.exp(1j * turn * lag), len(left))[inner]
       kept = (left[inner] @ moved) ** 2
       whole = (left[inner] @ left[inner]) * (moved @ moved)
       return lag, float(1 - kept / whole) if whole else 0.0


   def delay(left, right, rate):
       """How many microseconds later the right channel is, if a delay of up
       to a millisecond, and a level, are all that differ; otherwise None."""
       size = 2 * len(left)
       cross = np.fft.rfft(left, size) * np.conj(np.fft.rfft(right, size))
       reach = min(rate // 1000, len(left) - 1)
       lags = np.arange(-reach, reach + 1)
       alike = np.fft.irfft(cross, size)[-lags]
       # A tone's peaks, a cycle apart, are nearly alike. Which is the delay
       # shows in what the tone does more slowly, so each is tried on the middle
       # of the sound. If it does nothing, all fit, and the shortest is taken.
       beside = np.pad(alike, 1, constant_values=-np.inf)
       peaks = lags[(alike >= np.maximum(beside[:-2], beside[2:]))
                    & (alike >= alike.max() - 0.3 * abs(alike.max()))]
       cut = max(0, len(left) - 2 ** 16) // 2
       middle = slice(cut, len(left) - cut)
       fits = [fit(left[middle], right[middle], lag) for lag in peaks]
       least = 2 * min(rest for _, rest in fits) + 1e-8
       lag = min((lag for lag, rest in fits if rest <= least), key=abs)
       # To a sample from the correlation, and within it from the phases.
       turn = 2 * np.pi * np.fft.rfftfreq(size)
       weight = np.abs(cross) * turn
       phase = np.angle(cross * np.exp(-1j * turn * lag))
       lag = lag + (weight * phase).sum() / (weight * turn).sum()
       together = (cross * np.exp(-1j * turn * lag)).real.sum()
       if together < 0.99 * np.abs(cross).sum():
           return None
       return round(float(lag) / rate * 1e6, 1) + 0.0


   def ears(left, right, rate):
       """What the right channel does that the left one does not."""
       if np.array_equal(left, right):
           return {"ears": "identical"}
       if not (left.any() and right.any()):
           return {"ears": "one silent"}
       if np.allclose(left, -right, rtol=0, atol=2 ** -15):
           return {"ears": "opposite in sign"}
       # The band that holds 98 % of the difference between the two.
       power = np.cumsum(np.abs(np.fft.rfft(left - right)) ** 2)
       edges = np.searchsorted(power, power[-1] * np.array([0.01, 0.99]))
       low, high = edges * (rate / len(left))
       louder = 20 * np.log10(rms(left) / rms(right))
       return {"ears": "different",
               "left_louder_db": round(float(louder), 2) + 0.0,
               "right_later_us": delay(left, right, rate),
               "differ_from_hz": round(float(low), 1),
               "differ_to_hz": round(float(high), 1)}


   def notes(sound, form, rate):
       """What may not be meant to be there."""
       top = np.abs(sound) >= 1 - 2 ** -15
       if (top[:, 2:] & top[:, 1:-1] & top[:, :-2]).any():
           yield "at full scale for three samples in a row: clipped?"
       # A fade leaves the first and the last millisecond far below the rest.
       edge = max(1, rate // 1000)
       if rms(sound[:, :edge]) > 0.3 * rms(sound):
           yield "no fade in"
       if rms(sound[:, -edge:]) > 0.3 * rms(sound):
           yield "no fade out"
       offset = np.abs(sound.mean(axis=1)).max()
       if offset > 0.05 * rms(sound):
           yield f"an offset of {100 * offset:.1f} % of full scale"
       if form in ("MP3", "OGG"):
           yield "a lossy format, which may change what each ear gets"


   def check(path):
       """One file's row in the report."""
       info = soundfile.info(path)
       if info.duration > 120:
           raise ValueError("it is longer than two minutes")
       sound, rate = soundfile.read(path, always_2d=True)
       sound = sound.T
       row = {"file": path.name, "format": info.format,
              "samples": info.subtype_info, "sample_rate": rate,
              "channels": len(sound), "seconds": round(info.duration, 6)}
       peak = np.abs(sound).max(initial=0)
       if not peak > 0:
           raise ValueError("it is silent")
       # A millisecond or more at 80 dB below the peak, before the sound or
       # after it, is silence, and the rest is measured without it.
       heard = np.flatnonzero(np.abs(sound).max(axis=0) > peak / 10000)
       before, after = int(heard[0]), sound.shape[1] - int(heard[-1]) - 1
       before, after = (n if n >= rate / 1000 else 0 for n in (before, after))
       row["silence_before_ms"] = round(before / rate * 1000, 2)
       row["silence_after_ms"] = round(after / rate * 1000, 2)
       sound = sound[:, before:sound.shape[1] - after]
       # Parts are what a fifth of a second of silence, or more, separates.
       row["parts"] = 1 + int((np.diff(heard) > rate / 5).sum())
       found = music.mcp.measure(sound, rate)
       row["rms_dbfs"] = found["rms_dbfs"]
       row["peak_dbfs"] = found["peak_dbfs"]
       # In several parts, the parts' own rhythm would pass for a modulation.
       for side, channel, one in zip(("left", "right"), sound,
                                     found["channels"] * (row["parts"] == 1)):
           if one["strongest_hz"]:
               row[f"tone_{side}_hz"] = tone(channel, one["strongest_hz"])
           if one["loudness_moves_hz"]:
               row[f"swells_{side}_hz"], row[f"swells_{side}_percent"] = \
                   modulation(channel, rate, one["loudness_moves_hz"])
       if len(sound) == 2:
           row.update(ears(sound[0], sound[1], rate))
       row["look_at"] = "; ".join(notes(sound, info.format, rate))
       return row


   def span(rows, name, digits, unit):
       """A column in words: its one value, or its lowest to its highest."""
       values = sorted({round(row[name], digits) + 0.0 for row in rows})
       ends = [f"{value:.{digits}f}" for value in values[:1] + values[1:][-1:]]
       return f"{' to '.join(ends)} {unit}".replace("-", "\N{MINUS SIGN}")


   def differences(rows):
       """What is not the same in every file of a set."""
       for name, what in (("sample_rate", "sample rates"),
                          ("samples", "sample formats"),
                          ("channels", "numbers of channels")):
           kinds = sorted({row[name] for row in rows})
           if len(kinds) > 1:
               yield f"The {what} differ: {', '.join(map(str, kinds))}."
       levels = [row["rms_dbfs"] for row in rows]
       if max(levels, default=0) - min(levels, default=0) > 0.5:
           yield f"The RMS levels go from {span(rows, 'rms_dbfs', 1, 'dB')}."


   def methods(rows):
       """The files in words, for a methods section."""
       if not rows:
           return ""
       many = len(rows) > 1
       text = (f"The stimuli were {len(rows)} sound files" if many
               else "The stimulus was a sound file")
       kinds = {(row["channels"], row["format"], row["samples"],
                 row["sample_rate"]) for row in rows}
       if len(kinds) == 1:
           channels, form, samples, rate = kinds.pop()
           text += (f" ({channels} channel{'s' * (channels > 1)}, {form}, "
                    f"{samples}, {rate} samples per second)")
       text += (f", {span(rows, 'seconds', 3, 's')} long, with an RMS level "
                f"of {span(rows, 'rms_dbfs', 1, 'dB')} and a peak of "
                f"{span(rows, 'peak_dbfs', 1, 'dB')} re full scale, where a "
                "full-scale sine has an RMS level of \N{MINUS SIGN}3.0 dB.")
       if all(row.get("tone_left_hz") for row in rows):
           where = " in the left channel" * (rows[0]["channels"] == 2)
           text += (f" The strongest component{where} was at "
                    f"{span(rows, 'tone_left_hz', 1, 'Hz')}")
           if all(row.get("tone_right_hz") for row in rows):
               text += (" and in the right at "
                        f"{span(rows, 'tone_right_hz', 1, 'Hz')}")
           text += "."
       if len({row.get("swells_left_hz") or 0 for row in rows}) == 1 and \
               rows[0].get("swells_left_hz"):
           text += (" The loudness rose and fell at "
                    f"{span(rows, 'swells_left_hz', 1, 'Hz')}.")
       if all(row.get("ears") == "identical" for row in rows):
           text += " Both channels were identical."
       return text + (" These values were measured in the files with the "
                      f"Python package music {music.__version__} (Fabbri et "
                      "al., 2017).")


   # What can be asked for: its name in words, its unit, and how far from it a
   # file may be. The names in EXACT can be asked for too, and are met or not.
   ASKED = {
       "seconds": ("length", "s", 0.001),
       "silence_before_ms": ("silence before", "ms", 1),
       "silence_after_ms": ("silence after", "ms", 1),
       "rms_dbfs": ("RMS level", "dB", 0.5),
       "peak_dbfs": ("peak", "dB", 0.5),
       "tone_left_hz": ("left tone", "Hz", 0.1),
       "tone_right_hz": ("right tone", "Hz", 0.1),
       "swells_left_hz": ("left loudness rate", "Hz", 0.1),
       "swells_right_hz": ("right loudness rate", "Hz", 0.1),
       "swells_left_percent": ("left loudness depth", "%", 2),
       "swells_right_percent": ("right loudness depth", "%", 2),
       "left_louder_db": ("left over right level", "dB", 0.5),
       "right_later_us": ("right ear's delay", "\N{MICRO SIGN}s", 10),
       "differ_from_hz": ("ears differ from", "Hz", 10),
       "differ_to_hz": ("ears differ up to", "Hz", 10),
   }
   EXACT = ("format", "samples", "sample_rate", "channels", "parts", "ears")


   def asked_for(values):
       """The values of a request by their names, numbers as numbers."""
       wanted = {}
       for name, value in values.items():
           value = "" if value is None else str(value).strip()
           # A name without a side, such as tone_hz, is asked of both.
           if {name, name.replace("_", "_left_", 1)} & set(ASKED) and value:
               wanted[name] = float(value.replace(",", "."))
               if not np.isfinite(wanted[name]):
                   raise ValueError(f"{name} cannot be {value}")
           elif name in EXACT and value:
               wanted[name] = value
           elif value and name not in ("file", "look_at", "asked"):
               raise ValueError(f"the report has no {name!r} to ask for")
       return wanted


   def read_asked(text):
       """A table of requests, each with its file's name or a pattern."""
       # Where a comma is the decimal sign, spreadsheets put semicolons.
       comma = ";" if ";" in text.partition("\n")[0] else ","
       lines = csv.DictReader(text.splitlines(), delimiter=comma,
                              restkey="value without a name")
       return [((line.get("file") or "").strip() or "*", asked_for(line))
               for line in lines]


   def misses(row, wanted):
       """The values that are not the ones asked for, in words."""
       for name, value in wanted.items():
           found = row.get(name)
           if name in EXACT:
               if str(found) != value:
                   yield f"{name.replace('_', ' ')}: {found}, not {value}"
               continue
           words, unit, near = ASKED[name]
           if unit == "Hz":
               # A thousandth, or what so short a sound leaves undecided.
               near = max(near, value / 1000, 0.1 / row["seconds"])
           off = 0 if found is None else found - value
           if name == "right_later_us" and row.get("tone_left_hz") and \
                   not row.get("swells_left_hz"):
               # A steady tone that is later by a whole cycle is the same.
               off = math.remainder(off, 1e6 / row["tone_left_hz"])
           if found is None:
               yield f"{words}: none found, not {value:g} {unit}"
           elif abs(off) > near + 1e-9:
               times = {0.5: " (half)", 2: " (twice)"}.get(
                   round(found / value, 2) if unit == "Hz" and value else 0, "")
               if name == "rms_dbfs" and abs(value - found - 3.01) < 0.1:
                   times = " (3 dB: counted from a full-scale sine?)"
               yield f"{words}: {found:g} {unit}, not {value:g} {unit}{times}"


   def compare(row, wanted):
       """What differs from what was asked, after the mistake it looks like."""
       if row.get("ears") == "identical":
           row = {**row, "left_louder_db": 0.0, "right_later_us": 0.0}
       sides = ("left", "right")[:row["channels"]]
       wanted = {one: value for name, value in wanted.items() for one in (
           [name] if name in ASKED or name in EXACT
           else [name.replace("_", f"_{side}_", 1) for side in sides])}
       differ = list(misses(row, wanted))
       # The same request with the ears exchanged.
       sided, turned = {}, {}
       for name, value in wanted.items():
           if name in ("left_louder_db", "right_later_us"):
               sided[name], turned[name] = value, -value
           elif "_left_" in name:
               sided[name], turned[name.replace("left", "right")] = value, value
           elif "_right_" in name:
               sided[name], turned[name.replace("right", "left")] = value, value
       if row["channels"] == 2 and any(misses(row, sided)):
           if not any(misses(row, turned)):
               differ.insert(0, "the ears are swapped")
           elif row.get("ears") == "identical" and any(
                   wanted.get(name, value) != value
                   for name, value in turned.items()):
               differ.insert(0, "both ears have the same sound")
       # Samples computed for one rate and saved as another change every value.
       paces = [row[name] / value for name, value in wanted.items()
                if name.endswith("_hz") and value and row.get(name)]
       if paces and wanted.get("seconds"):
           pace = wanted["seconds"] / row["seconds"]
           if abs(pace - 1) > 0.005 and all(
                   abs(one / pace - 1) < 0.002 for one in paces):
               differ.insert(0, "as if computed for "
                             f"{row['sample_rate'] / pace:.0f} samples a "
                             f"second, not {row['sample_rate']}")
       return "; ".join(differ) or "as asked"


   def names(pattern, file):
       """Whether a request names a file, in capitals or not. Systems differ
       on both, and macOS may keep an accent apart from its letter."""
       pattern, file = (normalize("NFC", one).lower()
                        for one in (pattern, file))
       return fnmatchcase(file, pattern)


   def examine(paths, table=()):
       """The files' rows for the report, and what is wrong with the set."""
       rows, problems = [], []
       for path in paths:
           try:
               rows.append(check(path))
           except Exception as error:
               problems.append(f"{path.name} was not measured: {error}")
       for row in rows:
           # Every line that names the file counts, the last one first.
           wanted = {name: value for pattern, values in table
                     if names(pattern, row["file"])
                     for name, value in values.items()}
           if wanted:
               row["asked"] = compare(row, wanted)
       for pattern, _ in table:
           if not any(names(pattern, row["file"]) for row in rows):
               problems.append(f"{pattern} was asked for, and is not here")
       return rows, problems


   def write_report(rows, path):
       """Every value of every file, as a table that a spreadsheet opens."""
       names = list(dict.fromkeys(name for row in rows for name in row))
       with open(path, "w", newline="", encoding="utf-8") as file:
           writer = csv.DictWriter(file, names)
           writer.writeheader()
           writer.writerows(rows)


   request = Path("stimuli/asked.csv")
   table = read_asked(request.read_text(encoding="utf-8-sig")
                      if request.exists() else "")
   rows, problems = examine(
       sorted(set(Path("stimuli").glob("*")) - {request}), table)
   differ, summary = list(differences(rows)), methods(rows)
   write_report(rows, "report.csv")

.. _music-check:

On a command line
-----------------

In releases after 2.6.1 the package has the same code as a command, for a
folder of sounds, for the tests of an experiment or for an AI assistant that
has just written one:

.. code-block:: console

   $ music check stimuli --ask seconds=2 --ask tone_left_hz=200 --ask tone_right_hz=210
   1_right.wav: as asked
   2_swapped.wav: NOT AS ASKED: the ears are swapped; left tone: 210 Hz, not 200 Hz; right tone: 200 Hz, not 210 Hz

It reads the folder's ``asked.csv``, or the table that ``--asked`` names, and
``--report`` writes every value. It ends with status 1 if a file could not be
measured, is missing or is not what was asked for, so a test run stops there.
In Python, :mod:`!music.check` has the functions above.

To check an experiment's sounds on GitHub whenever they change, keep them in
``stimuli`` with their ``asked.csv``, and save this as
``.github/workflows/sounds.yml``:

.. code-block:: yaml

   name: sounds

   on: [push, pull_request]

   permissions:
     contents: read

   jobs:
     sounds:
       runs-on: ubuntu-latest
       steps:
         - uses: actions/checkout@v7
         - uses: actions/setup-python@v7
           with:
             python-version: "3.13"
         - run: python -m pip install "music==2.7.0"
         - run: music check stimuli

Putting a set right
-------------------

An offset, a missing fade and levels that differ can be repaired in the files.
This takes the offset away, gives each end a raised-cosine ramp of 10 ms, and
brings every file to one RMS level, with one factor for both ears so that the
difference between them is kept. It uses the names of the code above.

.. code-block:: python

   Path("corrected").mkdir(exist_ok=True)
   for path in sorted(Path("stimuli").glob("*.wav")):
       sound, rate = soundfile.read(path, always_2d=True)
       sound = sound.T - sound.T.mean(axis=1, keepdims=True)
       steps = min(round(0.010 * rate), sound.shape[1] // 2)
       ramp = np.sin(np.pi / 2 * np.arange(1, steps + 1) / (steps + 1)) ** 2
       sound[:, :steps] *= ramp
       sound[:, sound.shape[1] - steps:] *= ramp[::-1]
       sound *= 10 ** (-25 / 20) / rms(sound)
       write = music.write_wav_mono if len(sound) == 1 else \
           music.write_wav_stereo
       write(sound[0] if len(sound) == 1 else sound,
             str(Path("corrected") / path.name), sample_rate=rate,
             bit_depth=24, normalize=False)

Clipping cannot be undone: compute or record that sound again, at a lower
level. The :doc:`sound_maker` makes tones, sweeps, noises, beats and modulated
tones at exact values, and :doc:`recipes/headphone_check` computes the two
usual headphone checks.

Rather have it done? `BioSynCare <https://biosyncare.com>`__, which supports
the package's development, makes :doc:`sounds to order <made_to_order>`: a
set of stimuli checked and put right, or made from your description, with the
code and the measurements.

Is a measurement wrong, or missing? `Say so
<https://github.com/ttm/music/issues>`__, with the file if you can share it.
