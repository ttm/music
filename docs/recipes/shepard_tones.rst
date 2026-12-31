:og:description: Make a Shepard scale and a continuous Risset glide in Python, then compare the spectra of two notes twelve steps apart.
:og:title: Shepard tones and Risset glides in Python

A scale that keeps climbing
===========================

Play the first note again just after the thirteenth. They sound alike,
yet every step between them goes up. Each note is several sine waves
an octave apart. Follow one of them and it rises, but follow the loudest
part of the sound and it stays near 440 Hz.

Both sounds run in `a notebook in Google Colab
<https://colab.research.google.com/github/ttm/music/blob/master/examples/recipes/shepard_tones.ipynb>`_.

The Shepard scale
-----------------

Measure pitch in octaves from 440 Hz. The squared cosine gives a fixed
bell-shaped envelope, loudest at zero and silent three octaves either
side, at 55 and 3520 Hz. As a high partial fades out, a low one fades
in. The short ramps on each note keep the steps from clicking.

.. sound:: shepard-scale

   import music
   import numpy as np

   rate = music.get_sample_rate()
   t = np.arange(rate // 4) / rate
   ramp = np.minimum(t, t[-1] - t)
   window = np.minimum(ramp / 0.01, 1)

   def step(n):
       pitches = np.arange(-6, 4) + n / 12
       tone = np.zeros_like(t)
       for p in pitches[np.abs(pitches) < 3]:
           weight = np.cos(np.pi * p / 6) ** 2
           tone += weight * np.sin(2 * np.pi * 440 * 2**p * t)
       return window * tone / 3

   sound = np.concatenate([step(n) for n in range(25)])

Twelve steps add one to every pitch. That just shifts the octave
indices by one, so the same frequencies have the same weights.
Compare the magnitudes of the Fourier coefficients of the first
and thirteenth notes, including their ramps:

.. code-block:: python

   spectra = np.abs(np.fft.rfft(sound.reshape(25, -1)))
   np.testing.assert_allclose(spectra[0], spectra[12], atol=1e-8)

The continuous Risset glide
---------------------------

Now the steps disappear. A smooth whistling sound rises through three
octaves without a jump at the end of each one. Each partial doubles
in frequency every four seconds. To keep its phase continuous, integrate
the frequency: for a starting frequency *f* and growth rate *k*, the
number of cycles by time *t* is *f* times (exp(*kt*) − 1) divided by *k*.

.. sound:: risset-glide

   import music
   import numpy as np

   rate = music.get_sample_rate()
   t = np.arange(12 * rate) / rate
   k = np.log(2) / 4
   sound = np.zeros_like(t)
   for octave in range(-5, 3):
       pitch = np.clip(octave + t / 4, -3, 3)
       weight = np.cos(np.pi * pitch / 6) ** 2
       cycles = 440 * 2**octave * np.expm1(k * t) / k
       sound += weight * np.sin(2 * np.pi * cycles) / 3
   sound *= np.minimum(np.minimum(t, t[-1] - t) / 0.05, 1)
