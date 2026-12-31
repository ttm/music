:og:description: Make vibrotactile and vibroacoustic signals as WAV files, in the browser or in Python: steady, swelling, pulsed and in bursts. Two published signals made again from their articles, and a file that measures your shaker.
:og:title: Vibrotactile and vibroacoustic signals: make and measure them as WAV

Vibration signals for shakers
=============================

Shakers, voice coils, vibrating beds and many haptic devices take the same
signal a loudspeaker does, so a sound file can drive them. The signal is
mostly a low sine whose strength changes in some way, and articles often say
too little about it to make it again.

This page makes such signals, makes two published ones again from what their
articles say, and measures what a device does with them. What a vibration does
to a person is for the papers to say, and how much of it is safe is for the
device's maker and for the standards on exposure, ISO 2631-1 for the whole
body and ISO 5349-1 for the hands.

A motor with an off-centre weight, as in many game controllers, is another
matter: its voltage sets how fast it turns and how hard it shakes at once, and
no waveform sets them apart.

Make a signal
-------------

*Start with the amplifier turned down.* A small loudspeaker cannot play 40 Hz,
and tries to, so send the file to the device and not to a laptop or a phone.

.. raw:: html

   <noscript><p>The controls need JavaScript. The code below runs without them.</p></noscript>

.. container:: maker

   .. code-block:: python

      import music
      import numpy as np

      kind = "swell"            # steady, swell or pair
      frequency = 40.0          # Hz, 1 to 1000
      cycle = 10.0              # s, 0.02 to 60
      depth = 70.0              # %, 0 to 100
      rest = 0.0                # s, 0 to 60
      ramp = 10.0               # ms, 0 to 1000
      minutes = 1.0             # min, 0.05 to 5
      fade = 1.0                # s, 0 to 20
      level = 6.0               # dB below full scale, 0 to 60
      rate = 48000              # 44100 or 48000
      bits = 24                 # 16 or 24

      t = np.arange(round(minutes * 60 * rate)) / rate
      since = t % (cycle + rest) if rest else t       # since the cycle began
      sound = np.sin(2 * np.pi * frequency * since)
      if kind == "swell":
          sound *= 1 - depth / 200 * (1 + np.cos(2 * np.pi * since / cycle))
      if kind == "pair":
          sound -= np.sin(2 * np.pi * (frequency + 1 / cycle) * since)
          sound /= 2

      def rise(seconds, length):
          """From 0 to 1 over this length, along a squared sine."""
          part = np.clip(seconds / max(length, 1e-9), 0, 1)
          return np.sin(np.pi / 2 * part) ** 2

      if rest:
          sound *= rise(np.minimum(since, cycle - since),
                        min(ramp / 1000, cycle / 2))
      if fade:
          sound *= rise(np.minimum(t, t[::-1]), min(fade, 30 * minutes))
      sound *= 10 ** (-level / 20)
      music.write_wav_mono(sound, "vibration.wav", sample_rate=rate,
                           bit_depth=bits, normalize=False)

- **steady** is a plain sine. With a rest it comes in bursts, each as long as
  the cycle: 250 Hz with a cycle of 0.05 s and a rest of 0.45 s is a tap of
  50 ms twice a second.
- **swell** rises and falls once a cycle. The depth is how far its amplitude
  falls from the highest.
- **pair** adds a second sine a little higher, and the two beat once a cycle.

The ramp is at both ends of each burst or swell and counts only where there is
a rest. The fade is at both ends of the file. The level is the highest
amplitude's, against the loudest a file can hold.

For a longer session, repeat the file. With no fade, and a whole number of
cycles both of the sine and of the swell in it, its end runs into its
beginning. What you type stays in your browser.

.. raw:: html

   <script src="../_static/sound-maker.js" data-worker="../_static/playground-worker.js" defer></script>

The rest of the page is in Python. Its sounds also run in `a notebook in
Google Colab
<https://colab.research.google.com/github/ttm/music/blob/master/examples/recipes/vibration.ipynb>`_,
with nothing to install.

A swell
-------

A sine of frequency :math:`f` whose amplitude falls by a part :math:`d` once
every :math:`c` seconds, and is at its lowest at the start:

.. math::

   s(t) = \left[1 - \frac{d}{2}\left(1 + \cos\frac{2 \pi t}{c}\right)\right]
   \sin 2 \pi f t.

.. sound:: vibration-swell

   import music
   import numpy as np

   rate = music.get_sample_rate()

   def swell(freq, cycle, depth, seconds):
       """A sine whose amplitude falls by `depth` once every `cycle`."""
       t = np.arange(round(seconds * rate)) / rate
       strength = 1 - depth / 2 * (1 + np.cos(2 * np.pi * t / cycle))
       return strength * np.sin(2 * np.pi * freq * t)

   one = swell(40, cycle=10, depth=0.7, seconds=10)
   sound = np.tile(one, 2)                   # its end runs into its start

`Vilímek and colleagues <https://doi.org/10.3390/healthcare10061024>`_ (2022)
gave 40 Hz through a bed in this way: swells of 14 seconds with rests as long
between them for five minutes, then of 10 seconds, then of 6, and then five
minutes of the plain sine, with a modulation of 70 to 75 %. The first five
minutes are

.. code-block:: python

   one = np.append(swell(40, cycle=14, depth=0.7, seconds=14),
                   np.zeros(14 * rate))
   first = np.resize(one, 5 * 60 * rate)
   music.write_wav_mono(first / 2, "swells_14s.wav", normalize=False,
                        bit_depth=24)

A swell and its rest take 28 seconds, so five minutes hold ten of them, an
eleventh swell and 6 seconds of its rest. The text leaves open what theirs did
there, and which of the two usual measures the 70 to 75 % is: how far the
amplitude falls, as here, or the modulation index :math:`m`, which is a fall
of :math:`2m / (1 + m)`, 82 to 86 % for theirs.

One for the skin and one for the ears
-------------------------------------

`Braun Janzen and colleagues <https://doi.org/10.1371/journal.pone.0212021>`_
(2019) described their signal so well that most of it can be made again. A
sine of 40 Hz went with a tone of 160 Hz modulated at 40 Hz, and the volume
fell from 2.73 dB to -8 dB in 5.5 seconds and climbed back in as many, over
and over:

.. sound:: vibration-published

   import music
   import numpy as np

   rate = music.get_sample_rate()
   seconds = 11
   t = np.arange(seconds * rate) / rate
   way = np.abs(t % 11 / 5.5 - 1)            # 1, down to 0 at 5.5 s, and back
   volume = 10 ** ((-8 + (2.73 + 8) * way) / 20)
   skin = volume * np.sin(2 * np.pi * 40 * t)
   with music.set_table_reading("linear"):
       ears = volume * music.amplitude_modulation(160, 40, duration=seconds)
   sound = np.vstack([skin, ears]) / 2

The modulated tone has three partials, 120, 160 and 200 Hz, and those are the
peaks they report. In decibels the volume moves along straight lines, a fall of
71 % in amplitude. Their track also faded in over 1 second and out over 13.
The article does not say how strong the two were beside each other, nor how
deep the modulation at 40 Hz was: here their peaks are within half a decibel,
and it is full.

The file has two channels, the shaker's on the left and the headphones' on the
right. Played from one file, the two keep their timing to the sample. What the
two devices add to it has to be measured.

Two tones that beat
-------------------

An older way to make a low tone swell is to add another beside it. The
`patent of Skille and Sorsdal <https://patents.google.com/patent/US5101810A/en>`_
(1992) for vibroacoustic equipment puts the second 0.2 to 2 Hz away, on one
track of a tape, with the music on the other. Tones of 40 and 40.5 Hz swell
every two seconds, and are still in between:

.. code-block:: python

   with music.set_table_reading("linear"):
       beating = music.monaural_beats(carrier_freq=40.25, beat_freq=0.5,
                                      duration=8)

Music for a shaker
------------------

`Siedenburg and colleagues <https://doi.org/10.1038/s41598-024-57961-8>`_
(2024) sent music to the shakers of a chair through a low-pass filter, a
Butterworth of the sixth order at 200 Hz. They chose it as a compromise between
enough of the music and little sound from the chair itself:

.. code-block:: python

   from scipy.signal import butter, sosfilt

   def for_a_shaker(sound, cutoff=200, order=6):
       """What is left of a sound below the cutoff."""
       return sosfilt(butter(order, cutoff, fs=rate, output="sos"), sound)

   low = for_a_shaker(ears)

It takes 3 dB off at 200 Hz and 36 dB at 400 Hz, and what passes comes out
about 3 milliseconds late, 5 near the cutoff. Delay the headphones' channel by
as much if the two should agree.

What does the device do with it?
--------------------------------

A file sets what goes into the amplifier. What reaches the skin depends on the
device, and on the weight that rests on it. Shakers resonate: at the same
amplitude in the file, one frequency can come out many times stronger than
another. An accelerometer where the skin will be says how much.

This writes a file that plays each frequency for two seconds, and reads the
strength of each back from a recording of the accelerometer:

.. code-block:: python

   freqs = np.array([20, 25, 32, 40, 50, 64, 80, 100, 125, 160, 200, 250])

   def steps(freqs, drives):
       """Two seconds of each frequency, each at its own amplitude."""
       t = np.arange(2 * rate) / rate
       edge = np.minimum(np.minimum(t, t[::-1]) / 0.05, 1)
       return np.concatenate([
           drive * np.sin(np.pi / 2 * edge) ** 2 * np.sin(2 * np.pi * f * t)
           for f, drive in zip(freqs, drives)])

   def strengths(recording, freqs, rate):
       """The RMS at each step's own frequency, over a second inside it."""
       t = np.arange(rate) / rate
       found = []
       for step, f in enumerate(freqs):
           start = round((2 * step + 0.75) * rate)
           wave = np.exp(-2j * np.pi * f * t)
           found.append(np.sqrt(2) * abs(np.mean(
               recording[start:start + rate] * wave)))
       return np.array(found)

   drives = np.full(len(freqs), 0.1)
   music.write_wav_mono(steps(freqs, drives), "device_test.wav",
                        normalize=False, bit_depth=24)

Play ``device_test.wav``, record the accelerometer, and give ``strengths`` the
recording in m/s² with the rate it was made at. A recording that starts up to
half a second early or a fifth of a second late still reads right. Hum from
the mains counts only in the steps at its frequency and at the multiples of
it. Give the frequencies in whole hertz.

Here a simulated device takes the place of the real one, a weight on a spring
that resonates near 60 Hz:

.. code-block:: python

   def device(signal):
       """A simulated shaker's acceleration, in m/s²."""
       near = np.exp(-np.pi * 30 / rate)
       turn = 2 * near * np.cos(2 * np.pi * 60 / rate)
       return music.iir(signal, [40, -80, 40], [1, turn, -near ** 2])

   before = strengths(device(steps(freqs, drives)), freqs, rate)

The same 0.1 in the file comes out as anything from 0.3 to 6 m/s². To have the
same movement at every frequency instead, say what it is in acceleration. A
sine that moves :math:`x` to each side accelerates by :math:`(2 \pi f)^2 x`:

.. code-block:: python

   movement = 5e-6                              # metres to each side
   wanted = (2 * np.pi * freqs) ** 2 * movement / np.sqrt(2)       # RMS
   drives = drives * wanted / before
   after = strengths(device(steps(freqs, drives)), freqs, rate)

Now ``after`` is ``wanted``. The factor grows fast: 5 micrometres are 0.3 m/s²
at 40 Hz and 12 at 250 Hz. No drive may pass 1, which is full scale. A real
device is not quite proportional, and changes with the person on it, so play
the corrected steps once more and measure them again. :doc:`sweeps` finds the
harmonics that a device adds.

What to report
--------------

- The signal: frequency, shape, cycle, depth, rests, ramps and length, or the
  file itself.
- The strength on the skin, measured with the person's weight on the device:
  as a movement or an acceleration, and whether to one side, from end to end,
  or RMS. The three differ by up to 2.8 times.
- The device, its amplifier, where it touched and over what area.
- What could be heard. Shakers sound too, and people may answer to that.

And measure the files before the study. In that of Braun Janzen and colleagues
the second group's signal was meant as a sham. An analysis of its spectrum,
made when the study was over, showed that it was not one. They say so in the
article, which is how others can learn from it. The :doc:`../sound_checker`
finds the strongest tone of every file in a set, and its modulation where that
is faster than once in two seconds. Slower swells have to be looked at.

Citing it
---------

Cite the study whose signal you use, and `the package
<https://github.com/ttm/music#citation>`__ if you make it with this page. The
page was made from the published texts. The two studies whose signals it makes
again did not publish the files, so nothing here was compared with them. The
page's mistakes are ours, and `an issue
<https://github.com/ttm/music/issues>`__ is the way to report one. Need
signals made, checked and documented for a study or a product? `BioSynCare
<https://biosyncare.com>`__, which supports the package's development, makes
:doc:`sounds to order <../made_to_order>`.
