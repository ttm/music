:og:description: The 36 Shepard tones of a 2026 mismatch-negativity experiment, recomputed in Python from the paper and compared sample by sample with the files its authors published, and the oddball sequence made with them.
:og:title: Shepard tones for an oddball (MMN) experiment in Python

Shepard tones for an oddball experiment
=======================================

Urte Roeber and Robert O'Shea asked how precisely the brain predicts the
next note of a scale. Their listeners heard Shepard tones climbing, or
falling, by a semitone at a time, and now and then one that strayed by a
third or two thirds of a semitone. The study is `How Precise Is Predictive
Coding for Things We Hear? Mismatch Negativity With Shepard Tones
<https://doi.org/10.1111/ejn.70624>`_ (European Journal of Neuroscience,
2026), and its authors published the 36 tones it used, `on OSF
<https://osf.io/gk6zs>`_, under CC BY 4.0.

This page computes those tones from their description and compares them
with the published files, sample by sample. Its sounds also run in `a
notebook in Google Colab
<https://colab.research.google.com/github/ttm/music/blob/master/examples/recipes/shepard_oddball.ipynb>`_,
with nothing to install.

What the paper states
---------------------

- 36 tones, a third of a semitone apart: one octave.
- Ten sine waves in each, an octave apart, between 9.73 and 9774 Hz.
- Levels between 22 and 56 dB, "determined by a Gaussian around the
  central frequency".
- 200 ms long, rising and falling in 10 ms, with 250 ms between tones.

Three choices are left to whoever makes the tones again, and the files
settle them:

- **The curve of the levels.** It is a raised cosine in decibels over the
  ten octaves, the curve of Roger Shepard's `first article on these tones
  <https://doi.org/10.1121/1.1919362>`_ (1964), rather than a Gaussian: 22
  dB at the lowest frequency, 56 dB five octaves above it, and 22 dB again
  at ten.
- **The phases.** Every sine wave starts at its peak: they are cosines.
- **The ramps and the scale.** The ramps are raised cosines, and each tone
  is divided by the sum of its amplitudes.

The 36 tones
------------

Partial *k* of tone *i*, both counted from 0, lies *k* + *i*/36 octaves
above 9.73 Hz. Here is every third tone, twelve semitone steps, and then the
first one again:

.. sound:: shepard-oddball-scale

   import music
   import numpy as np

   rate = music.get_sample_rate()
   sine = music.waveform_table("sine")

   def shepard(i):
       octaves = np.arange(10) + i / 36
       level = 22 + 34 * (1 - np.cos(2 * np.pi * octaves / 10)) / 2
       amplitudes = 10 ** (level / 20)
       with music.set_table_reading("linear"):
           tone = sum(
               amplitude * music.note_with_phase(
                   9.73 * 2 ** octave, phase=np.pi / 2,
                   waveform_table=sine, number_of_samples=rate // 5)
               for amplitude, octave in zip(amplitudes, octaves))
       ramp = np.sin(np.linspace(0, np.pi / 2, rate // 100 + 1)) ** 2
       tone[:len(ramp) - 1] *= ramp[1:]
       tone[-len(ramp):] *= ramp[::-1]
       return tone / amplitudes.sum()

   gap = np.zeros(rate // 4)
   sound = np.concatenate(
       [part for i in range(0, 37, 3) for part in (shepard(i % 36), gap)])

Against the published files
---------------------------

Rounded to 16 bits as the study's files were, 99.8 % of the samples of the
36 tones are those of the published files, and no other is more than one step
away. Those files take 32,767 steps as full scale. This package writes with
32,768, which makes a tone 0.0003 dB stronger, so multiply by 32767 / 32768
before writing if you want the same numbers. The comparison takes a few
lines. With the files of the ``stimulation/wav`` folder in ``wav``:

.. code-block:: python

   def steps_apart(i, folder="wav"):
       """How far tone i is from its file, in steps of 16 bits."""
       theirs = music.read_audio(f"{folder}/{i + 1:02d}of36.wav") * 32768
       return np.abs(np.round(shepard(i) * 32767) - theirs)

The package's tests hold two of the files, and compare them at every run.

The oddball sequence
--------------------

At least three standards a semitone apart come before each deviant. The
deviant falls one or two thirds of a semitone short of the note expected, or
as far past it, and the scale then goes on as if it had not strayed. Here
are the four kinds, once each, going up:

.. sound:: shepard-oddball

   import music
   import numpy as np

   rate = music.get_sample_rate()
   sine = music.waveform_table("sine")

   def shepard(i):
       octaves = np.arange(10) + i / 36
       level = 22 + 34 * (1 - np.cos(2 * np.pi * octaves / 10)) / 2
       amplitudes = 10 ** (level / 20)
       with music.set_table_reading("linear"):
           tone = sum(
               amplitude * music.note_with_phase(
                   9.73 * 2 ** octave, phase=np.pi / 2,
                   waveform_table=sine, number_of_samples=rate // 5)
               for amplitude, octave in zip(amplitudes, octaves))
       ramp = np.sin(np.linspace(0, np.pi / 2, rate // 100 + 1)) ** 2
       tone[:len(ramp) - 1] *= ramp[1:]
       tone[-len(ramp):] *= ramp[::-1]
       return tone / amplitudes.sum()

   def sequence(deviants, standards, start=0, direction=1):
       """Each tone's number, and how far it strays, in thirds of a
       semitone: a run of standards, then a deviant, for each deviant."""
       strays = []
       for deviant, run in zip(deviants, standards):
           strays += [0] * run + [deviant]
       strays = np.array(strays)
       expected = start + 3 * direction * np.arange(len(strays))
       return (expected + direction * strays) % 36, strays

   tones, strays = sequence(deviants=[-2, 1, -1, 2], standards=[5, 3, 4, 6])
   gap = np.zeros(rate // 4)
   sound = np.concatenate([part for i in tones for part in (shepard(i), gap)])

A block of the experiment has 586 standards and 80 deviants, 20 of each
kind, in an order drawn at random. At 450 ms from one tone to the next it
lasts 299.7 s, the "about 5 min" of the paper. How the lengths of the runs
were drawn is not stated; here the standards beyond the first three of each
run are dealt out evenly at random:

.. code-block:: python

   rng = np.random.default_rng(seed=1)
   deviants = rng.permutation(np.repeat([-2, -1, 1, 2], 20))
   standards = 3 + rng.multinomial(586 - 3 * 80, np.full(80, 1 / 80))
   tones, strays = sequence(deviants, standards)

   onsets = 0.45 * np.arange(len(tones))      # seconds, for the triggers
   block = np.concatenate([np.append(shepard(i), gap) for i in tones])
   music.write_wav_mono(block, "block.wav", normalize=False)

``strays`` and ``onsets`` are what an events file needs: :doc:`psychopy_bids`
writes one.

Citing it
---------

Cite the study for the design and the stimuli, and `the package
<https://github.com/ttm/music#citation>`__ if you compute them with it. This
page was made from the published paper and files. Its mistakes are ours, and
`an issue <https://github.com/ttm/music/issues>`__ is the way to report one.
