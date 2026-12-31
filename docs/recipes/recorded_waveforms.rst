:og:description: Play any melody with the timbre of a recording, in Python: take one period of a WAV file's waveform, as the harmonics that come closest to it, check it against the harmonics the recording was made of, and read it at any pitch, with vibrato, glides and envelopes.
:og:title: Make a wavetable from a WAV file in Python

Wavetables from a recording
===========================

A wavetable is one period of a sound, read round and round at the rate the
wanted pitch sets. The four that come with the package are drawn from
equations. This page takes one out of a recording instead, so that a melody
can have the timbre of a string, a voice or a wet finger on a glass.

Every sound on this page plays in `a notebook in Google Colab
<https://colab.research.google.com/github/ttm/music/blob/master/examples/recipes/recorded_waveforms.ipynb>`_,
with nothing to install.

The recording
-------------

Yours is a file, which the next section reads. This page makes its own, out
of harmonics it knows, so that what is taken from it can be checked: a
string tuned to G3, 196 Hz, but a little sharp, plucked a seventh of the way
along. That sets how strong each harmonic starts, and each fades at its own
pace, the higher the sooner:

.. sound:: recorded-string

   import numpy as np
   import music

   rate = music.get_sample_rate()
   t = np.arange(2 * rate) / rate
   sound = sum(np.sin(np.pi * k / 7) / k * np.exp(-(1 + k / 4) * t)
               * np.sin(2 * np.pi * 196.6 * k * t) for k in range(1, 41))

One period of it
----------------

:func:`music.read_audio` returns a file's samples, and its rate when asked.
:func:`music.waveform_from_recording` takes the period out of them, given
the pitch, to within a semitone, so that the note's name is enough, and the
moment, in seconds:

.. code-block:: python

   music.write_wav_mono(sound, "string.wav", bit_depth=24)

   recording, rate = music.read_audio("string.wav", return_sample_rate=True)
   table = music.waveform_from_recording(recording, 196, at=0.2,
                                         sample_rate=rate)

It finds the pitch the string has, 196.6 Hz, and the harmonics of it that
come closest to eight periods of the recording. The table is one period of
those, and they are as strong in it as they were in the string at that
moment:

.. code-block:: python

   k = np.arange(1, 41)
   there = np.abs(np.sin(np.pi * k / 7)) / k * np.exp(-(1 + k / 4) * 0.2)
   taken = np.abs(np.fft.rfft(table))[k]
   assert np.allclose(taken / taken[0], there / there[0], atol=0.01)

A melody with it
----------------

Any routine that takes a ``waveform_table`` reads it, at any pitch, and
moves the pitch at every sample if it is asked to. The string plays what it
never played, with a vibrato it cannot do:

.. sound:: recorded-melody

   import numpy as np
   import music

   rate = music.get_sample_rate()
   t = np.arange(2 * rate) / rate
   string = sum(np.sin(np.pi * k / 7) / k * np.exp(-(1 + k / 4) * t)
                * np.sin(2 * np.pi * 196.6 * k * t) for k in range(1, 41))
   table = music.waveform_from_recording(string, 196, at=0.2)

   freqs = music.pitch_to_freq(196, [0, 4, 7, 12, 11, 7, 9, 5, 2, 0])
   seconds = [0.3, 0.3, 0.3, 0.6, 0.3, 0.3, 0.3, 0.3, 0.3, 1.2]
   sound = music.horizontal_stack(*[
       music.adsr(sonic_vector=music.note_with_vibrato(
           freq, duration, vibrato_freq=5.5, max_pitch_dev=0.25,
           waveform_table=table)) for freq, duration in zip(freqs, seconds)])

Two moments of it
-----------------

One period holds still, and a string does not: it is bright when it is
plucked, and mellow soon after. Two tables give that back, one from each
end of the recording, the first fading into the second as the note fades.
They line up, since every table starts where its first harmonic rises
through zero, so on the way from one to the other nothing cancels:

.. sound:: recorded-two-moments

   import numpy as np
   import music

   rate = music.get_sample_rate()
   t = np.arange(2 * rate) / rate
   string = sum(np.sin(np.pi * k / 7) / k * np.exp(-(1 + k / 4) * t)
                * np.sin(2 * np.pi * 196.6 * k * t) for k in range(1, 41))
   early, late = (music.waveform_from_recording(string, 196, at=at)
                  for at in (0.03, 1.2))


   def pluck(freq, duration):
       t = np.arange(int(duration * rate)) / rate
       bright = np.exp(-5 * t)
       tone = np.exp(-1.5 * t) * (
           bright * music.note(freq, duration, early)
           + (1 - bright) * music.note(freq, duration, late))
       return music.adsr(sonic_vector=tone, attack_ms=2, decay_ms=0,
                         sustain_level=0, release_ms=40)


   freqs = music.pitch_to_freq(196, [0, 4, 7, 12, 11, 7, 9, 5, 2, 0])
   seconds = [0.3, 0.3, 0.3, 0.6, 0.3, 0.3, 0.3, 0.3, 0.3, 1.5]
   sound = music.horizontal_stack(*map(pluck, freqs, seconds))

High notes
----------

Read a few octaves up, the higher harmonics of a table pass the Nyquist
frequency and fold back into the band, as any wavetable's do:
:doc:`../bandlimited_synthesis` says how much. ``max_harmonics`` leaves out
those the note has no room for:

.. code-block:: python

   high = 1760                          # A6, three octaves and more above
   fitting = music.waveform_from_recording(
       recording, 196, at=0.2, max_harmonics=int(rate / 2 / high),
       sample_rate=rate)


   def folded(table):
       """How much of a second's energy is off the note's harmonics."""
       energy = np.abs(np.fft.rfft(music.note(high, 1, table))) ** 2
       return 1 - energy[high::high].sum() / energy.sum()


   assert folded(table) > 0.005
   assert folded(fitting) < 1e-6

Where the pitch moves, the count that fits moves with it, and
:func:`music.render_oversampled` folds less without being told one.

What a period leaves out
------------------------

The table has the timbre and nothing else. How a note begins, fades and
moves is for the envelope and the vibrato to say, as above. What does not
repeat with the pitch is gone: a bow's scrape, the breath in a flute, the
room. So is a partial that is not a harmonic. A bell has no period to take,
and the routine warns where less than half of the sound is harmonics of the
pitch it was given.

In between are the strings of a piano, whose partials run sharp of its
harmonics, more the higher they are. ``periods=3`` takes in more of those,
since three periods tell a frequency from its neighbour less finely than
eight, and it follows a voice's vibrato more closely; it also averages less
of the noise away.
