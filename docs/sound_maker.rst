:og:description: Make a tone, a sweep, a noise, a beat, an amplitude-modulated tone or a headphone check in the browser, at exactly the values you type, and download the WAV file. Nothing to install, and the Python that computed it is shown.
:og:title: Online stimulus generator: tones, sweeps, noise and beats as 24-bit WAV files

Sound maker
===========

Sounds that experiments, demonstrations and audio tests keep asking for.
Type the values, press the button and download the WAV file: 24 bits, at the
sample rate you choose. The package itself computes it, in your browser, by
running the code shown under the controls with your values in it. Copy that
code and you have the sound's exact description, and a way to compute it
again on any machine after ``pip install music``.

Levels are RMS, in decibels below digital full scale, of the sound before its
ramps, which take a little off a short one, and without its pauses. How loud
that is at the ear depends on your amplifier and headphones: start low, and
calibrate if the level matters. The package describes sounds and makes no
claim about what they do to a listener.

.. raw:: html

   <noscript><p>The controls need JavaScript. The code below runs without them.</p></noscript>

A tone
------

One steady note, with raised-cosine ramps at both ends. The square, the
triangle and the sawtooth are band-limited: they hold the harmonics below
half the sample rate and nothing folded back from above it.

.. container:: maker

   .. code-block:: python

      import music
      import numpy as np

      frequency = 1000.0        # Hz, 20 to 20000
      seconds = 1.0             # s, 0.05 to 60
      ramp = 10.0               # ms, 0 to 1000
      level = 20.0              # dB below full scale, 0 to 100
      waveform = "sine"         # sine, triangle, square or sawtooth
      rate = 48000              # 44100, 48000 or 96000

      music.set_table_reading("linear")
      sound = music.bandlimited_note(frequency, seconds, waveform=waveform,
                                     sample_rate=rate)
      sound *= 10 ** (-level / 20) / np.sqrt(np.mean(sound ** 2))
      t = np.arange(len(sound)) / rate
      edge = (np.minimum(t, t[::-1]) + 1 / rate) / (ramp / 1000 + 1 / rate)
      sound *= np.sin(np.pi / 2 * np.minimum(edge, 1)) ** 2
      music.write_wav_mono(sound, "tone.wav", sample_rate=rate,
                           bit_depth=24, normalize=False)

A sweep
-------

A sine whose frequency climbs or falls from one value to another, by equal
ratios in equal times or by equal steps. Its phase is the exact integral of
its frequency, not a running sum. :doc:`recipes/sweeps` measures a room with
one.

.. container:: maker

   .. code-block:: python

      import music
      import numpy as np

      start = 20.0              # Hz, 1 to 20000
      end = 20000.0             # Hz, 1 to 20000
      shape = "exponential"     # exponential or linear
      seconds = 5.0             # s, 0.05 to 60
      ramp = 10.0               # ms, 0 to 1000
      level = 20.0              # dB below full scale, 0 to 100
      rate = 48000              # 44100, 48000 or 96000

      t = np.arange(round(seconds * rate)) / rate
      if shape == "linear" or start == end:
          cycles = start * t + (end - start) * t ** 2 / (2 * seconds)
      else:
          growth = np.log(end / start) / seconds
          cycles = start * np.expm1(growth * t) / growth
      sound = np.sin(2 * np.pi * cycles)
      sound *= 10 ** (-level / 20) / np.sqrt(np.mean(sound ** 2))
      edge = (np.minimum(t, t[::-1]) + 1 / rate) / (ramp / 1000 + 1 / rate)
      sound *= np.sin(np.pi / 2 * np.minimum(edge, 1)) ** 2
      music.write_wav_mono(sound, "sweep.wav", sample_rate=rate,
                           bit_depth=24, normalize=False)

A noise
-------

Noise of a colour, between two frequencies. The same seed draws the same
noise again, sample for sample, so the seed belongs in your methods section.

.. container:: maker

   .. code-block:: python

      import music
      import numpy as np

      colour = "white"          # white, pink, brown, blue, violet or black
      lowest = 20.0             # Hz, 1 to 20000
      highest = 20000.0         # Hz, 1 to 20000
      seconds = 5.0             # s, 0.05 to 60
      seed = 1                  # 0 to 1000000, whole
      ramp = 10.0               # ms, 0 to 1000
      level = 30.0              # dB below full scale, 0 to 100
      rate = 48000              # 44100, 48000 or 96000

      sound = music.noise(colour, seconds, min_freq=lowest, max_freq=highest,
                          sample_rate=rate, seed=seed)
      sound *= 10 ** (-level / 20) / np.sqrt(np.mean(sound ** 2))
      t = np.arange(len(sound)) / rate
      edge = (np.minimum(t, t[::-1]) + 1 / rate) / (ramp / 1000 + 1 / rate)
      sound *= np.sin(np.pi / 2 * np.minimum(edge, 1)) ** 2
      music.write_wav_mono(sound, "noise.wav", sample_rate=rate,
                           bit_depth=24, normalize=False)

A beat
------

Two tones, half the beat's rate to each side of the carrier. Binaural, each
ear gets one, so use headphones. Monaural, both ears get half their sum.
Isochronic, one tone goes on and off at the rate instead, at once, so each
edge clicks.
:doc:`recipes/beats_and_control` computes the four stimuli of a published
study this way.

.. container:: maker

   .. code-block:: python

      import music
      import numpy as np

      kind = "binaural"         # binaural, monaural or isochronic
      carrier = 400.0           # Hz, 20 to 20000
      beat = 7.0                # Hz, 0.1 to 1000
      seconds = 10.0            # s, 0.05 to 60
      ramp = 10.0               # ms, 0 to 1000
      level = 20.0              # dB below full scale, 0 to 100
      rate = 48000              # 44100, 48000 or 96000

      music.set_table_reading("linear")
      make = {"binaural": music.binaural_beats,
              "monaural": music.monaural_beats,
              "isochronic": music.isochronic_tones}[kind]
      sound = make(carrier, beat, duration=seconds, sample_rate=rate)
      sound = np.array(np.broadcast_to(sound, (2, sound.shape[-1])))
      sound *= 10 ** (-level / 20) / np.sqrt(np.mean(sound ** 2))
      t = np.arange(sound.shape[-1]) / rate
      edge = (np.minimum(t, t[::-1]) + 1 / rate) / (ramp / 1000 + 1 / rate)
      sound *= np.sin(np.pi / 2 * np.minimum(edge, 1)) ** 2
      music.write_wav_stereo(sound, "beat.wav", sample_rate=rate,
                             bit_depth=24, normalize=False)

An amplitude-modulated tone
---------------------------

One tone whose amplitude swells and fades as a sine does: it is multiplied by
1 + *m* sin(2π *f* *t*), where *m* is the depth and *f* the modulation's
frequency. At 100 % it reaches silence once in each cycle.

.. container:: maker

   .. code-block:: python

      import music
      import numpy as np

      carrier = 1000.0          # Hz, 20 to 20000
      modulation = 40.0         # Hz, 0.1 to 1000
      depth = 100.0             # %, 0 to 100
      seconds = 2.0             # s, 0.05 to 60
      ramp = 10.0               # ms, 0 to 1000
      level = 20.0              # dB below full scale, 0 to 100
      rate = 48000              # 44100, 48000 or 96000

      # The package counts how far the amplitude falls from its highest,
      # which for an index m is 2 m / (1 + m).
      fall = 2 * depth / (100 + depth)
      music.set_table_reading("linear")
      sound = music.amplitude_modulation(carrier, modulation, fall,
                                         duration=seconds, sample_rate=rate)
      sound *= 10 ** (-level / 20) / np.sqrt(np.mean(sound ** 2))
      t = np.arange(len(sound)) / rate
      edge = (np.minimum(t, t[::-1]) + 1 / rate) / (ramp / 1000 + 1 / rate)
      sound *= np.sin(np.pi / 2 * np.minimum(edge, 1)) ** 2
      music.write_wav_mono(sound, "am_tone.wav", sample_rate=rate,
                           bit_depth=24, normalize=False)

A headphone check
-----------------

One trial of the Huggins pitch check of `Milne and colleagues (2021)
<https://doi.org/10.3758/s13428-020-01514-0>`_: three bursts of noise, a
second each, with pauses between them, and in the target one a narrow band
whose phase is opposite in the two ears. Change the seed for each trial.
:doc:`recipes/headphone_check` explains it, and measures the published
files.

.. container:: maker

   .. code-block:: python

      import music
      import numpy as np

      target = 2                # 1 to 3, whole
      seed = 1                  # 0 to 1000000, whole
      center = 600.0            # Hz, 100 to 2000
      width = 6.0               # % to each side, 1 to 50
      level = 25.0              # dB below full scale, 0 to 100
      rate = 44100              # 44100, 48000 or 96000

      rng = np.random.default_rng(seed)
      intervals = []
      for interval in (1, 2, 3):
          left = right = rng.standard_normal(rate)
          if interval == target:
              spectrum = np.fft.rfft(left)
              hertz = np.arange(len(spectrum))    # one second: 1 Hz a bin
              spectrum[np.abs(hertz - center) <= width / 100 * center] *= -1
              right = np.fft.irfft(spectrum, rate)
          intervals += [np.stack([left, right]), np.zeros((2, rate))]
      sound = np.concatenate(intervals[:-1], axis=1)
      sound *= 10 ** (-level / 20) / np.sqrt(np.mean(sound[:, :rate] ** 2))
      music.write_wav_stereo(sound, "headphone_check.wav", sample_rate=rate,
                             bit_depth=24, normalize=False)

.. raw:: html

   <script src="_static/sound-maker.js" data-worker="_static/playground-worker.js" defer></script>

What the page does not do
-------------------------

Nothing you type leaves your browser. The first sound downloads Python for
the browser, about 10 MB, from jsDelivr, and ``music`` from PyPI; the ones
after it start at once. A level too close to full scale for the sound's
peaks is refused rather than clipped: a noise peaks more than ten decibels
above its RMS.

Eighty sounds are ready to download, `on Zenodo <https://doi.org/10.5281/zenodo.25800371>`_,
under CC BY 4.0: tones, sweeps, noises, beats, modulated tones, trials of two
headphone checks and 36 Shepard tones, with a manifest of the values that
made each and a DOI to cite.

The :doc:`sound_checker` measures a file you made here, or any other set of
sound files, and writes the paragraph for a methods section.

Is the sound you need missing? `Ask for it
<https://github.com/ttm/music/issues>`__, with the values it takes.
:doc:`playground` draws a sound whose pitch moves,
:doc:`recipes/walking_cues` makes a metronome for a study of walking,
:doc:`recipes/vibration` a signal for a shaker, and the recipes go further.
Need a set of stimuli made, checked and documented for a study or a product? `BioSynCare <https://biosyncare.com>`__, which supports the
package's development, makes :doc:`sounds to order <made_to_order>`.
