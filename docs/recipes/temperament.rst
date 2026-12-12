:og:description: A just major third and an equal-tempered one in Python with music: both chords played, the beating between the tempered third and the fifth harmonic computed from the ratios and measured in the sound.

Just intonation against equal temperament
=========================================

A major third can be tuned two ways. In just intonation it is the ratio
5:4, so the third of a 220 Hz tone is exactly 275 Hz and its fourth
harmonic lands on the root's fifth: 4 * 275 Hz = 5 * 220 Hz = 1100 Hz.
In equal temperament the same step is four semitones, 2**(4/12) times the
root, which is close but not the same. The gap is small, and it beats.

Every sound on this page plays in `a notebook in Google Colab
<https://colab.research.google.com/github/ttm/music/blob/master/examples/recipes/temperament.ipynb>`_,
with nothing to install.

Two chords
----------

The root is 220 Hz and the third is a sawtooth, rich in harmonics so the
tuning difference is audible. First the just third, 5:4.

.. sound:: temperament-just

   import music

   root = 220.0
   just_third = root * 5 / 4
   sound = music.mix(music.bandlimited_note(root, duration=4, waveform="sawtooth"),
                     music.bandlimited_note(just_third, duration=4, waveform="sawtooth"))

Then the equal-tempered third, four semitones above the root.

.. sound:: temperament-equal

   import music

   root = 220.0
   et_third = root * 2 ** (4 / 12)
   sound = music.mix(music.bandlimited_note(root, duration=4, waveform="sawtooth"),
                     music.bandlimited_note(et_third, duration=4, waveform="sawtooth"))

The beat rate, computed and measured
------------------------------------

The tempered third's fourth harmonic is 4 times its frequency. The
root's fifth harmonic is 5 times 220 Hz. The difference between them is
the beat rate:

.. code-block:: python

   root = 220.0
   just_third = root * 5 / 4
   et_third = root * 2 ** (4 / 12)

   beat_hz = abs(5 * root - 4 * et_third)
   assert just_third == 275.0
   assert round(beat_hz, 4) == 8.7305

Isolating those two partials makes the beat the whole sound, and
measuring it recovers the rate:

.. sound:: temperament-beating

   import numpy as np
   import music

   rate = 44100
   t = np.arange(rate * 4) / rate
   root = 220.0
   et_third = root * 2 ** (4 / 12)

   fifth_partial = 0.4 * np.sin(2 * np.pi * 5 * root * t)
   tempered_fourth = 0.4 * np.sin(2 * np.pi * 4 * et_third * t)
   sound = fifth_partial + tempered_fourth

.. code-block:: python

   import numpy as np
   from music.mcp import measure

   rate = 44100
   t = np.arange(rate * 4) / rate
   root = 220.0
   et_third = root * 2 ** (4 / 12)
   sound = (0.4 * np.sin(2 * np.pi * 5 * root * t)
            + 0.4 * np.sin(2 * np.pi * 4 * et_third * t))

   channel = measure(sound, rate)["channels"][0]
   assert channel["strongest_hz"] == 1100.0
   assert abs(channel["loudness_moves_hz"] - abs(5 * root - 4 * et_third)) < 0.1

The just third has no beat to measure at those partials, because the two
frequencies are the same:

.. code-block:: python

   root = 220.0
   just_third = root * 5 / 4
   assert 5 * root == 4 * just_third
