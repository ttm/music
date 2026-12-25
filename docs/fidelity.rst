:og:description: How the samples of music, a Python package for sound synthesis, are checked: against the equations of the MASS article, its reference code and measurements of the sound, with code to check one yourself.

How the fidelity is checked
===========================

The package's claim is that a routine's samples are the equation its
docstring states. This page shows how to check that for yourself, then
what the package's own tests compare with what, and last what none of it
establishes.

Checking a note yourself
------------------------

The docstring of :func:`music.note` states the article's
:ref:`equation 32 <eq-lut>`: sample *i* of a note of frequency *f* is entry
:math:`\lfloor i f \tilde\Lambda / f_s \rfloor` of a table holding one
period of the waveform in :math:`\tilde\Lambda` samples, counted round it.
In NumPy that is two lines, and the note is equal to them, not merely
close:

.. code-block:: python

   import numpy as np
   import music

   rate, freq = 44100, 440
   table = music.WAVEFORM_TRIANGULAR           # what note reads by default
   i = np.arange(2 * rate)                     # two seconds of samples

   entry = np.floor(i * freq * len(table) / rate).astype(int)
   expected = table[entry % len(table)]
   assert np.array_equal(music.note(freq, duration=2), expected)

A vibrato gives the note another frequency at every sample, so the place
in the table is the sum of the steps taken to reach it. This is what
"sample by sample" means in the rest of the documentation:

.. code-block:: python

   sine = music.WAVEFORM_SINE
   cycle = np.floor(i * 6 * len(sine) / rate).astype(int)     # at 6 Hz
   deviation = 0.5 * sine[cycle % len(sine)]                  # semitones
   f = freq * 2 ** (deviation / 12)           # the frequency at each sample

   entry = np.floor(np.cumsum(f * len(table) / rate)).astype(int)
   expected = table[entry % len(table)]
   vibrato = music.note_with_vibrato(freq, duration=2, vibrato_freq=6,
                                     max_pitch_dev=0.5)
   assert np.array_equal(vibrato, expected)

The floor is part of that equation, and it is also where a note leaves the
waveform its table samples, by up to a whole entry.
:func:`music.set_table_reading` has every routine take the straight line
between the two entries around the position instead, which is as easy to
check, against the entries and against the sine itself:

.. code-block:: python

   position = i * freq * len(sine) / rate
   entry = np.floor(position).astype(int)
   past = position - entry                    # of an entry, from 0 to 1
   expected = ((1 - past) * sine[entry % len(sine)]
               + past * sine[(entry + 1) % len(sine)])

   floor = music.note(freq, duration=2, waveform_table=sine)
   with music.set_table_reading("linear"):
       line = music.note(freq, duration=2, waveform_table=sine)
   assert np.abs(line - expected).max() < 1e-12

   exact = np.sin(2 * np.pi * freq * i / rate)
   assert 3e-4 < np.abs(floor - exact).max() < 4e-4
   assert np.abs(line - exact).max() < 2e-8   # a 24-bit file steps by 1.2e-7

Every routine that computes a sound displays its equation in the :doc:`api`,
or is made of routines that do, so any of them can be checked this way. An
equation that is the article's has its number there, which links to its row
in :doc:`equations`: that page goes the other way, from each of the
article's 88 equations to the routines that compute it. Read in Python, with
``help``, a docstring gives the equation's label in the article's LaTeX
source instead, since the article's later draft numbers them anew and keeps
the labels. The source sometimes leaves out the ``eq:``: ``eq:vbrF`` is
``vbrF`` there.

What the tests compare with what
--------------------------------

.. list-table::
   :header-rows: 1
   :widths: 24 50 26

   * - What is checked
     - Against what
     - Where it is recorded
   * - The routines the article describes
     - The article's numbered equations, each cited by that label
     - `tests/test_article.py
       <https://github.com/ttm/music/blob/master/tests/test_article.py>`__
   * - Every option of the routines that compute a sound
     - The equation in the routine's docstring, computed apart from the
       package: on tables of random entries, at three sample rates, with
       lengths counted in exact fractions
     - `tests/test_documented_equations.py
       <https://github.com/ttm/music/blob/master/tests/test_documented_equations.py>`__
   * - The routines the article's own code has
     - That code, run on the same inputs, sample by sample: which routines
       agree exactly, which differ and why, and which of the reference's do
       not run
     - `RECONCILIATION.md
       <https://github.com/ttm/music/blob/master/RECONCILIATION.md>`__
   * - Everything else
     - A property that defines the sound, measured in it: a noise's slope,
       a filter's response, a beat's rate, a peal against the tables of a
       ringers' manual of 1668
     - `tests/ <https://github.com/ttm/music/tree/master/tests>`__
   * - The tests themselves
     - Faults put in on purpose, one operation at a time, to see whether a
       test fails
     - `MUTATION_AUDIT.md
       <https://github.com/ttm/music/blob/master/MUTATION_AUDIT.md>`__
   * - This documentation
     - Itself. The suite runs the examples in the docstrings and the Python
       on these pages, but for the few that need the network, a sound
       device or a program that is not the package's
     - `tests/ <https://github.com/ttm/music/tree/master/tests>`__

The article, its code and this package do not always agree.
`DISCREPANCIES.md
<https://github.com/ttm/music/blob/master/DISCREPANCIES.md>`__ lists where,
which one the package follows, and why. `ASSESSMENT.md
<https://github.com/ttm/music/blob/master/ASSESSMENT.md>`__ lists what the
package does not do, and what nobody has checked.

What none of it establishes
---------------------------

- **Independent replication.** The article, its reference code and this
  package share an author. Agreement among them says the package does what
  was published, not that someone else arrived at the same samples.
- **That an equation is a good model.** :func:`music.localize` computes the
  distances from a point to two others exactly, and a head is not two
  points: its cues for height, and for front against back, are missing.
  A measured response supplies them, for the head it was measured on.
- **That nothing is left to find.** Tests go first to what a routine does
  by default, and an option can be wrong behind it: through 2.3.2 the
  linear decay of :func:`music.adsr` went to the wrong level, and only its
  exponential one had been compared with the equation. Comparing every
  option of every routine, in December 2026, found five more faults, each
  at the edge of something: a phase below zero, a pulse that ends on a
  sample, a cross-fade or a trill of no whole number of samples, a sound of
  an odd length. The changelog has them. What a comparison does not think
  to try, it does not find.
- **A band free of aliasing.** ``note`` follows its equation to the sample,
  and the equation folds partials above the Nyquist frequency back into the
  band. :doc:`bandlimited_synthesis` says when that matters and what to
  render with instead.
- **A waveform free of its table's steps.** By default the floor leaves
  what a sine strays from its frequency 79 dB below it, which is more than
  a 16-bit file's own rounding does. :func:`music.set_table_reading` takes
  that to 165, past what a 24-bit file holds.
- **What a listener hears.** The checks are of samples. One listener chose
  among the singer's timings, and one between two voices for it; no test
  with more has been run, and `issue 125
  <https://github.com/ttm/music/issues/125>`__ is where one is planned. And
  the package makes no claim about what a sound does to a listener.

From the samples to the ear
---------------------------

A file is not the array it was written from. Unless told otherwise a
writer first normalizes: it takes any constant offset away and scales the
sound to full scale. Then it rounds each sample to the file's depth, 16
bits by default. With ``normalize=False`` only the rounding is left:

.. code-block:: python

   tone = 0.5 * music.note(440, duration=1,
                           waveform_table=music.WAVEFORM_SINE)
   music.write_wav_mono(tone, "tone.wav", bit_depth=24, normalize=False)
   back = music.read_audio("tone.wav")
   assert np.abs(back - tone).max() <= 0.5 / 2 ** 23      # half a step

Past the file, the level in decibels is relative to full scale. The sound
pressure at the ear depends on the converter, the amplifier and the
headphones or loudspeakers, which the package cannot know: an experiment
that depends on it has to measure it.

Saying what was played
----------------------

What it takes to make a sound again is the version of the package, the
call with its parameters, the sample rate and, for a noise, the ``seed``.
``python -m music`` prints the version and how to cite the article, and
each release has a DOI of its own on `Zenodo
<https://doi.org/10.5281/zenodo.22151793>`__. A stimulus, or a session of
them, can also be written down in terms other software reads:
:doc:`sstim` shows how.
