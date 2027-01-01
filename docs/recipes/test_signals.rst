:og:description: Test signals in Python with a known pitch at every sample, for checking pitch trackers, codecs, filters and audio models against the truth: vibrato, glides and jumps rendered band-limited by music, with their frequency path saved beside them.
:og:title: Test signals with a known pitch (F0) at every sample, in Python

Test signals with a known pitch at every sample
===============================================

To check a pitch tracker, a codec, a filter or a model, you need a signal
whose truth you know, and know at every sample rather than on average.
``bandlimited_frequency_path`` takes that truth as its input: one
frequency per sample, a path you write down, and returns the sound that
follows it. Its phase is the trapezoidal integral of the path, so the
path is the signal's instantaneous frequency, sample by sample; and its
partials stop short of the Nyquist frequency, so nothing folds back to
look like a pitch the signal does not have.

Every sound on this page plays in `a notebook in Google Colab
<https://colab.research.google.com/github/ttm/music/blob/master/examples/recipes/test_signals.ipynb>`_,
with nothing to install.

A vibrato on a glide
--------------------

A sawtooth gliding from 220 Hz to 330 Hz over four seconds, under a
vibrato of half a semitone each way, five times a second. The path is
the truth; the sound is what a tracker is given.

.. sound:: truth-vibrato

   import numpy as np
   import music
   from music.core.synths.frequency_path import bandlimited_frequency_path

   rate = music.get_sample_rate()
   t = np.arange(4 * rate) / rate
   glide = 220 * (330 / 220) ** (t / 4)
   path = glide * 2 ** (0.5 / 12 * np.sin(2 * np.pi * 5 * t))
   sound = bandlimited_frequency_path(path, waveform="sawtooth")

Saved together, the sound and its path are a test case anyone can run a
tracker on. A band-limited sawtooth rings past ±1 at each drop, as the
partials it keeps add up there, so it is halved to fit; ``normalize=False``
then writes the samples as computed, and the path goes beside them, a
row a sample:

.. code-block:: python

   music.write_wav_mono(sound / 2, "vibrato_glide.wav", normalize=False)
   np.savetxt("vibrato_glide_f0.csv", np.column_stack([t, path]),
              delimiter=",", header="time_s,f0_hz", comments="")

Jumps
-----

A pitch that steps from note to note, without a glide, is the hardest
case for a tracker that smooths: where does it say the note changed?
Here the truth changes at known samples.

.. sound:: truth-jumps

   import numpy as np
   import music
   from music.core.synths.frequency_path import bandlimited_frequency_path

   rate = music.get_sample_rate()
   notes = music.pitch_to_freq(220.0, (0, 7, 3, 10, 5, 12))
   path = np.repeat(notes, rate // 2)            # half a second each
   sound = bandlimited_frequency_path(path, waveform="square")

How far an estimate is from the truth
-------------------------------------

The signal is the path, integrated: a sine on the same path is the sine
of the path's trapezoidal sum, to the last bit.

.. code-block:: python

   sine = bandlimited_frequency_path(path, waveform="sine")
   phase = 2 * np.pi / rate * np.concatenate(
       [[0], np.cumsum((path[:-1] + path[1:]) / 2)])
   assert np.max(np.abs(sine - np.sin(phase))) < 1e-9

So an estimate's error is the estimator's. The phase of the analytic
signal, for one, is a tenth of a hertz off at the median, and wildly
wrong where the notes jump, which is what a test case with jumps is
for:

.. code-block:: python

   n = len(sine)
   gain = np.zeros(n)
   gain[0], gain[1:n // 2], gain[n // 2] = 1, 2, 1
   estimate = np.diff(np.unwrap(np.angle(
       np.fft.ifft(np.fft.fft(sine) * gain)))) * rate / (2 * np.pi)
   error = np.abs(estimate - path[:-1])
   assert np.median(error) < 0.2 and error.max() > 100      # hertz

:doc:`testing_audio_code` has this as a test file, to copy into the checks of
your own program.

Other truths
------------

- **A beat whose rate is exact.** :func:`music.monaural_beats` sums two
  tones a given number of hertz apart; :doc:`binaural_beats` measures it.
- **Noise of a known slope, again and again.** :func:`music.noise` takes
  its colour as a slope in decibels per octave and a ``seed`` that draws
  the same noise every time, without touching NumPy's global state.
- **What folding looks like.** :func:`music.note` reads its table as the
  MASS article does, so a rich waveform's partials above the Nyquist
  frequency fold back where they can be measured;
  :doc:`../bandlimited_synthesis` measures both, and the oscillators
  for a moving pitch, PolyBLEP and mipmapped, beside this one.

Testing audio software against these for a product or a paper?
`BioSynCare <https://biosyncare.com>`__, which supports the package's
development, offers help and :doc:`signals made to order
<../made_to_order>`.
