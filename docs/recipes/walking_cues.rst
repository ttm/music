:og:description: Metronome files for studies of walking: regular, random or fractal (1/f) beats at each person's cadence, made in the browser or in Python, with a table of the beats' times, and compared with a published study's.
:og:title: Metronome cues for gait studies: regular, random and fractal (1/f)

Metronome cues for walking studies
==================================

Many studies ask people to walk to a beat set to their own pace. `Cursiol and
colleagues <https://doi.org/10.3389/fnagi.2025.1455432>`_ (2025) gave a beat
for every step, at the cadence each person had just walked at. `Marmelat and
colleagues <https://doi.org/10.1371/journal.pone.0091949>`_ (2014) gave one
for every stride, and let the time between beats vary the way it varies in
walking: a *fractal* metronome. `Sowalsky and colleagues
<https://doi.org/10.1001/jamanetworkopen.2026.2744>`_ (2026) compared a
regular metronome, a fractal one and music.

This page makes such cues, each as a sound file with a table of when every
beat begins, and compares them with those that Marmelat and colleagues
published. What a cue does for the person who walks is for the papers to say.

Make a cue
----------

Type the cadence and download the file, a WAV of 16 bits, which phones play as
computers do. A stride is two steps, so for a beat every stride give half the
cadence counted in steps.

.. raw:: html

   <noscript><p>The controls need JavaScript. The code below runs without them.</p></noscript>

.. container:: maker

   .. code-block:: python

      import music
      import numpy as np

      cadence = 107.0           # beats a minute, 30 to 200
      percent = 100.0           # % of that cadence, 50 to 150
      kind = "regular"          # regular, random or fractal
      spread = 2.0              # SD, % of the interval, 0 to 5
      minutes = 5.0             # min, 0.5 to 10
      seed = 1                  # 0 to 1000000, whole
      pitch = 600.0             # Hz, 100 to 10000
      beep = 50.0               # ms, 5 to 100
      ramp = 5.0                # ms, 0 to 50
      level = 20.0              # dB below full scale, 0 to 80
      rate = 44100              # 44100 or 48000

      interval = 60 / (cadence * percent / 100)
      count = int(minutes * 60 / interval)
      varied = np.zeros(count)
      if kind != "regular":
          hurst = {"random": 0.5, "fractal": 0.9}[kind]
          lag = np.arange(count + 1.0)
          alike = (np.abs(lag + 1) ** (2 * hurst) - 2 * lag ** (2 * hurst)
                   + np.abs(lag - 1) ** (2 * hurst)) / 2
          power = np.fft.fft(np.append(alike, alike[-2:0:-1])).real
          real, imaginary = np.random.default_rng(seed).standard_normal(
              (2, 2 * count))
          varied = np.fft.fft(np.sqrt(power / (2 * count))
                              * (real + 1j * imaginary)).real[:count]
          varied = (varied - varied.mean()) / varied.std()
      intervals = interval * (1 + spread / 100 * varied)
      starts = np.round(np.append(0, np.cumsum(intervals)) * rate).astype(int)

      music.set_table_reading("linear")
      tone = music.note(pitch, beep / 1000, music.waveform_table("sine"),
                        sample_rate=rate)
      tone *= 10 ** (-level / 20) / np.sqrt(np.mean(tone ** 2))
      t = np.arange(len(tone)) / rate
      edge = (np.minimum(t, t[::-1]) + 1 / rate) / (ramp / 1000 + 1 / rate)
      tone *= np.sin(np.pi / 2 * np.minimum(edge, 1)) ** 2
      sound = np.zeros(starts[-1] + len(tone))
      for start in starts:
          sound[start:start + len(tone)] = tone
      music.write_wav_mono(sound, "walking_cue.wav", sample_rate=rate,
                           bit_depth=16, normalize=False)
      np.savetxt("walking_cue_beats.csv", starts / rate, fmt="%.6f",
                 header="seconds", comments="")

The spread and the seed count for the random and the fractal cue alone. Use
another seed for each person, and keep it: the same values make the same file
again. The level is the beep's RMS before its ramps. The table has the second
at which each beat begins in the file, to set beside the times of the steps.
What you type stays in your browser.

.. raw:: html

   <script src="../_static/sound-maker.js" data-worker="../_static/playground-worker.js" defer></script>

The rest of the page is the same in Python, a piece at a time. Its sounds also
run in `a notebook in Google Colab
<https://colab.research.google.com/github/ttm/music/blob/master/examples/recipes/walking_cues.ipynb>`_,
with nothing to install.

A regular cue
-------------

One beep every 60 / 107 of a second, which was close to the average cadence
in the study of Cursiol and colleagues:

.. sound:: walking-cue-regular

   import music
   import numpy as np

   rate = music.get_sample_rate()

   def cue(intervals, pitch=600, beep=0.05):
       """A beep at once, and one after each interval, in seconds. Returns
       the sound, and when each beep begins."""
       with music.set_table_reading("linear"):
           tone = music.note(pitch, beep, music.waveform_table("sine"))
       starts = np.append(0, np.cumsum(intervals))
       starts = np.round(starts * rate).astype(int)
       sound = np.zeros(starts[-1] + len(tone))
       for start in starts:
           sound[start:start + len(tone)] = tone
       return sound, starts / rate

   sound, times = cue(np.full(16, 60 / 107))

The intervals are added up before they are rounded to samples, so nothing
drifts: each beep, the last one too, begins within half a sample, 11
microseconds, of its time.

A fractal cue
-------------

The time from one stride to the next varies by a few percent in healthy
walking, and long ones tend to follow long ones, over many strides. The
metronome that Marmelat and colleagues made has intervals of that kind: *fractional Gaussian noise*,
random numbers whose likeness :math:`k` beats apart is

.. math::

   \gamma_k = \tfrac{1}{2} \left(|k + 1|^{2H} - 2 |k|^{2H}
   + |k - 1|^{2H}\right).

With an exponent :math:`H` of 0.5 every interval is drawn afresh, a random
cue. With 0.9, theirs, the likeness fades slowly. The function below draws
such numbers exactly, by a Fourier transform of :math:`\gamma_k`. Then each
person's mean and standard deviation are given to them:

.. sound:: walking-cue-fractal

   import music
   import numpy as np

   rate = music.get_sample_rate()

   def cue(intervals, pitch=600, beep=0.05):
       """A beep at once, and one after each interval, in seconds. Returns
       the sound, and when each beep begins."""
       with music.set_table_reading("linear"):
           tone = music.note(pitch, beep, music.waveform_table("sine"))
       starts = np.append(0, np.cumsum(intervals))
       starts = np.round(starts * rate).astype(int)
       sound = np.zeros(starts[-1] + len(tone))
       for start in starts:
           sound[start:start + len(tone)] = tone
       return sound, starts / rate

   def fractal(count, hurst, seed):
       """Fractional Gaussian noise, set to a mean of 0 and an SD of 1."""
       lag = np.arange(count + 1.0)
       alike = (np.abs(lag + 1) ** (2 * hurst) - 2 * lag ** (2 * hurst)
                + np.abs(lag - 1) ** (2 * hurst)) / 2
       power = np.fft.fft(np.append(alike, alike[-2:0:-1])).real
       real, imaginary = np.random.default_rng(seed).standard_normal(
           (2, 2 * count))
       varied = np.fft.fft(np.sqrt(power / (2 * count))
                           * (real + 1j * imaginary)).real[:count]
       return (varied - varied.mean()) / varied.std()

   mean, sd = 1.12, 0.022          # seconds, a stride's: put yours here
   sound, times = cue(mean + sd * fractal(16, hurst=0.9, seed=1))

Measure the mean and the standard deviation on the same thing the beats are
for, strides or steps. Marmelat and colleagues gave each beat to a strike of
the right heel, with a standard deviation of 0.5 to 2 % of the mean. Sowalsky
and colleagues took it from each person's strides in a walk of two minutes.

A whole walk, and the table of its beats
----------------------------------------

.. code-block:: python

   walk, times = cue(mean + sd * fractal(256, hurst=0.9, seed=7))
   music.write_wav_mono(walk / 2, "walk_07.wav", normalize=False)
   np.savetxt("walk_07_beats.csv", times, fmt="%.6f", header="seconds",
              comments="")

``walk / 2`` leaves 6 dB between the beeps and full scale. The beeps here
start and stop at once, as the published ones do, which adds a click at either
end. The form above gives them ramps.

Which beats did people hear?
----------------------------

A metronome application says a tempo. A recording of it says what came out of
the loudspeaker. This reads when each beep begins, from a file or from a
recording made close enough that the beeps stand well above the room:

.. code-block:: python

   def beats(sound, rate):
       """When each beep begins, in seconds: where the sound passes a third
       of its peak after a fifth of a second below it."""
       loud = np.flatnonzero(np.abs(sound) > np.abs(sound).max() / 3)
       return loud[np.append(True, np.diff(loud) > rate / 5)] / rate

   recording, its_rate = music.read_audio("walk_07.wav",
                                          return_sample_rate=True)
   intervals = np.diff(beats(recording, its_rate))
   tempo = 60 / intervals.mean()               # beats a minute
   spread = 1000 * intervals.std()             # milliseconds

Turn off the accent some applications put on the first beat of a bar: the
others may stay below a third of its peak. Save the recording as WAV or FLAC,
and of one in stereo give one channel, ``recording[0]``.

Against the published cues
--------------------------

Marmelat and colleagues published 15-second samples of their cues, and the
intervals of every cue in their two experiments. Measured on 31 December 2026:

- **The beep.** It is a sine of 600 Hz that lasts 50 ms and has no ramps, at
  6,000 samples a second. ``cue`` at that rate gives the same samples, to a
  ten-thousandth of full scale.
- **The intervals.** Theirs are whole multiples of 1/300 of a second, the rate
  of their equipment. Here they fall on the samples of the sound.
- **The exponent.** Detrended fluctuation analysis estimates it from a series.
  Over the 12 series of 256 intervals they made with :math:`H` = 0.9 it gives
  0.91 on average, from 0.72 to 1.15. Over series of that length from
  ``fractal`` it gives 0.87 on average, and averages of twelve lie between 0.78
  and 0.95. So short a series does not settle its own exponent: report the one
  asked for, and the seed.

This is the analysis, with a line fitted in each window and window lengths
from 10 to 128 beats:

.. code-block:: python

   def fluctuation_exponent(intervals):
       """Detrended fluctuation analysis: how the spread of the summed
       intervals around a line grows with the length of the window."""
       path = np.cumsum(intervals - np.mean(intervals))
       lengths = np.unique(np.geomspace(10, 128, 50).astype(int))
       spreads = []
       for length in lengths:
           windows = path[:len(path) // length * length].reshape(-1, length)
           along = np.arange(length) - (length - 1) / 2
           slopes = windows @ along / (along @ along)
           left = (windows - windows.mean(axis=1, keepdims=True)
                   - np.outer(slopes, along))
           spreads.append(np.sqrt(np.mean(left ** 2)))
       return np.polyfit(np.log(lengths), np.log(spreads), 1)[0]

   exponent = fluctuation_exponent(np.diff(times))

The package's tests hold two of the published conditions, the 12 series of
each, and the beep, and make these comparisons at every run.

What to report
--------------

The article of a study is where the next one finds its cue. Beside the cadence
and how it was set, these make the sound again: a beat for every step or every
stride; regular, random or fractal, with the exponent, the standard deviation
and the seed; the beep's pitch, length and ramps; what played it, how loud it
was at the ear, and the tempo measured from a recording. A table of the beats'
times, published with the data, settles most of them at once.

:doc:`psychopy_bids` writes such a table as BIDS events. The
:doc:`../sound_checker` measures the levels, clipping and silence of a whole
set of files.

Citing it
---------

Cite the study whose design you follow, and `the package
<https://github.com/ttm/music#citation>`__ if you make the cues with it. This
page was made from the published papers and files. Its mistakes are ours, and
`an issue <https://github.com/ttm/music/issues>`__ is the way to report one.
Need cues made, checked and documented for a study or a product? `BioSynCare
<https://biosyncare.com>`__, which supports the package's development, makes
:doc:`sounds to order <../made_to_order>`.
