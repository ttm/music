:og:description: Check the sound files of an experiment in the browser: levels, clipping, fades, silence, tones, modulation and what differs between the ears, for a whole set at once, with a paragraph for the methods section. Nothing is uploaded.
:og:title: Check audio stimuli online: levels, clipping, ramps, interaural differences

Sound checker
=============

What is in the sound files of your experiment? Choose them, all at once if
you like. Each is measured, what may not be meant to be there is pointed out,
and the numbers are put into a paragraph for the methods section. **The files
stay on your computer:** the package runs in your browser, and nothing is
uploaded.

.. raw:: html

   <form class="playground checker" aria-label="Sound checker" data-worker="_static/playground-worker.js">
     <p><label>Sound files: WAV, FLAC, AIFF, OGG or MP3, up to two minutes each
       <input type="file" multiple required accept=".wav,.flac,.aif,.aiff,.ogg,.mp3"></label></p>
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
       and the band that holds 99 % of the difference.
   * - To look at
     - Three samples in a row at full scale, a sound that starts or stops
       without a fade, an offset, and a lossy format. In a set, also formats
       that differ, and RMS levels more than half a decibel apart.

The tone and the loudness of a sound in several parts are left out, since the
rhythm of the parts would pass for a modulation. Check one part at a time to
have them.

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

This is what runs. It reads the folder ``stimuli`` and writes ``report.csv``,
so after ``pip install music`` it does the same on any machine.

.. code-block:: python

   import csv
   from pathlib import Path

   import music
   import music.mcp
   import numpy as np
   import soundfile


   def rms(sound):
       return np.sqrt(np.mean(sound ** 2))


   def tone(channel, strongest):
       """The strongest frequency, if a tenth of the power is within three
       bins of it; None for a noise or a sweep, which have no such tone."""
       power = np.abs(np.fft.rfft(channel * np.hanning(len(channel)))) ** 2
       power[:2] = 0
       peak = int(power.argmax())
       near = power[max(0, peak - 3):peak + 4].sum()
       return round(strongest, 2) if near > power.sum() / 10 else None


   def modulation(channel, rate, about):
       """The rate at which the loudness swells, and the depth, up to 100 %,
       of the sine that fits it best; None if less than a third of what
       moves below 200 Hz moves at that rate, or for under four cycles."""
       half = np.fft.fft(channel - channel.mean())
       half[len(half) // 2 + 1:] = 0
       loudness = 2 * np.abs(np.fft.ifft(half))
       window = np.hanning(len(loudness))
       moves = np.abs(np.fft.rfft((loudness - loudness.mean()) * window)) ** 2
       hertz = np.fft.rfftfreq(len(loudness), 1 / rate)
       moves[(hertz < 0.5) | (hertz > 200)] = 0
       bin_width = rate / len(loudness)
       near = np.abs(hertz - about) < 3.5 * bin_width
       if about < 4 * bin_width or moves[near].sum() < moves.sum() / 3:
           return None, None
       exact = music.mcp.measure(loudness, rate)["channels"][0]["strongest_hz"]
       if abs(exact - about) > bin_width:
           exact = about
       turns = np.arange(len(loudness)) / rate * exact
       window *= loudness
       swell = 2 * np.abs((window * np.exp(-2j * np.pi * turns)).sum())
       percent = min(100.0, 100 * float(swell / window.sum()))
       return round(exact, 2), round(percent, 1)


   def delay(left, right, rate):
       """How many microseconds later the right channel is, if a delay of up
       to a millisecond, and a level, are all that differ; otherwise None."""
       size = 2 * len(left)
       cross = np.fft.rfft(left, size) * np.conj(np.fft.rfft(right, size))
       reach = min(rate // 1000, len(left) - 1)
       lags = np.arange(-reach, reach + 1)
       alike = np.fft.irfft(cross, size)[-lags]
       near = lags[alike >= alike.max() * 0.999]
       lag = near[np.abs(near).argmin()]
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
       # The band that holds 99 % of the difference between the two.
       power = np.cumsum(np.abs(np.fft.rfft(left - right)) ** 2)
       edges = np.searchsorted(power, power[-1] * np.array([0.005, 0.995]))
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
           row.update(ears(*sound, rate))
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


   rows, problems = [], []
   for path in sorted(Path("stimuli").glob("*")):
       try:
           rows.append(check(path))
       except Exception as error:
           problems.append(f"{path.name} was not measured: {error}")
   differ, summary = list(differences(rows)), methods(rows)
   names = list(dict.fromkeys(name for row in rows for name in row))
   with open("report.csv", "w", newline="", encoding="utf-8") as file:
       writer = csv.DictWriter(file, names)
       writer.writeheader()
       writer.writerows(rows)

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
