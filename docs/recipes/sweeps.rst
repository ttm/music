:og:description: Generate a 20 Hz to 20 kHz exponential sine sweep and recover the timing and strength of two simulated echoes by deconvolution in Python.

Measuring echoes with a sweep
=============================

A sweep lasts long enough that its echoes overlap the original sound.
An inverse filter compresses the sweep to a pulse and each echo to a
delayed copy. The result is the impulse response.

The test signal
---------------

*Turn the volume down before playing.* The pitch climbs from a low
rumble to a high whistle and may pass out of hearing. Each octave takes
the same time. The sweep also runs in `a notebook in Google Colab
<https://colab.research.google.com/github/ttm/music/blob/master/examples/recipes/sweeps.ipynb>`_.

.. sound:: exponential-sweep

   import music
   import numpy as np
   from music.core.synths.frequency_path import bandlimited_frequency_path

   rate = music.get_sample_rate()
   path = np.geomspace(20, 20000, 4 * rate)
   sound = bandlimited_frequency_path(path, waveform="sine", transition=0)
   fade = np.sin(np.linspace(0, np.pi / 2, rate // 100)) ** 2
   sound[:len(fade)] *= fade
   sound[-len(fade):] *= fade[::-1]

A room with two echoes
----------------------

Keep the direct sound at unit gain. Add a reflection at 30 ms and a
weaker one at 80 ms with its polarity reversed. Convolving the sweep
with these three taps gives the recording, including its tail.

.. code-block:: python

   response = np.zeros(round(0.1 * rate))
   response[0] = 1
   response[round(0.03 * rate)] = 0.5
   response[round(0.08 * rate)] = -0.25
   recording = np.convolve(sound, response)

Undoing the sweep
-----------------

Pad the sweep to the full recording length before taking its Fourier
transform. This leaves room for the last echo without wrapping it
around to the start. The inverse filter is the reciprocal of the sweep
spectrum. Multiplication by it performs convolution in the frequency
domain.

.. code-block:: python

   n = len(recording)
   spectrum = np.fft.rfft(sound, n)
   inverse = 1 / spectrum
   recovered = np.fft.irfft(np.fft.rfft(recording) * inverse, n)
   taps = np.flatnonzero(np.abs(recovered) > 0.1)
   print(1000 * taps / rate, recovered[taps])

The times in milliseconds should be 0, 30 and 80, with gains 1, 0.5
and −0.25. Passing the length to the inverse transform matters here
because the recording has an odd number of samples.

Exact division works in this noiseless simulation. With a microphone,
noise is amplified where the sweep has little energy. Keep the full
decay, align the recording with the playback and use a regularized
inverse such as ``spectrum.conj() / (abs(spectrum)**2 + floor)`` with a
positive power floor chosen for the noise level. Frequencies outside
the excited band cannot be measured reliably.
