:og:description: A just major third and an equal-tempered one in Python with music: both chords played, and the beat between the tempered third and the fifth harmonic computed from the ratios and measured in the chord itself.
:og:title: Just intonation and equal temperament in Python: the beats, measured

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

The root is 220 Hz, and both notes are sawtooths, rich in harmonics, so
that the third's fourth harmonic and the root's fifth are both there to
meet. First the just third, 5:4.

.. sound:: temperament-just

   import music

   root = 220.0
   just_third = root * 5 / 4
   sound = music.mix(
       music.bandlimited_note(root, duration=4, waveform="sawtooth"),
       music.bandlimited_note(just_third, duration=4, waveform="sawtooth"))

Then the equal-tempered third, four semitones above the root.

.. sound:: temperament-equal

   import music

   root = 220.0
   et_third = root * 2 ** (4 / 12)
   sound = music.mix(
       music.bandlimited_note(root, duration=4, waveform="sawtooth"),
       music.bandlimited_note(et_third, duration=4, waveform="sawtooth"))

The beat, computed
------------------

The tempered third's fourth harmonic is four times its frequency, and
the root's fifth harmonic is five times 220 Hz. Two tones that close
together sound as one whose loudness rises and falls at their
difference, the beat rate:

.. code-block:: python

   root = 220.0
   just_third = root * 5 / 4
   et_third = root * 2 ** (4 / 12)

   beat_hz = abs(5 * root - 4 * et_third)
   assert just_third == 275.0
   assert round(beat_hz, 4) == 8.7305

The beat, heard and measured
----------------------------

In the chord the beat is one strand among many partials. A band pass
around 1104 Hz, 20 Hz wide and applied twice so that its skirts fall
faster, keeps the two harmonics that meet there and takes away the
rest, so that the beat is the whole sound. This is the tempered chord
above, passed through it:

.. sound:: temperament-beating

   import music

   rate = music.get_sample_rate()
   root = 220.0
   et_third = root * 2 ** (4 / 12)
   chord = music.mix(
       music.bandlimited_note(root, duration=4, waveform="sawtooth"),
       music.bandlimited_note(et_third, duration=4, waveform="sawtooth"))
   a, b = music.band_pass(centre=1104 / rate, bandwidth=20 / rate)
   sound = music.iir(music.iir(chord, a, b), a, b)

``music.mcp.measure`` says how fast a sound's loudness moves, and
how far it falls. Through the same band pass, the tempered chord's
loudness moves at the rate computed above, to the nearest quarter
hertz, which is as fine as four seconds resolve; the just chord's barely
moves, because its two harmonics are one frequency:

.. code-block:: python

   import music
   from music.mcp import measure

   rate = music.get_sample_rate()
   root = 220.0
   a, b = music.band_pass(centre=1104 / rate, bandwidth=20 / rate)


   def around_1104_hz(third):
       chord = music.mix(
           music.bandlimited_note(root, duration=4, waveform="sawtooth"),
           music.bandlimited_note(third, duration=4, waveform="sawtooth"))
       return measure(music.iir(music.iir(chord, a, b), a, b),
                      rate)["channels"][0]


   tempered = around_1104_hz(root * 2 ** (4 / 12))
   assert abs(tempered["loudness_moves_hz"] - 8.7305) <= 0.25
   assert tempered["loudness_depth"] > 0.8

   just = around_1104_hz(root * 5 / 4)
   assert just["loudness_moves_hz"] is None
   assert just["loudness_depth"] < 0.05
   assert round(just["strongest_hz"]) == 1100
