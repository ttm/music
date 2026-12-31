:og:description: Auditory stimuli, test signals and sonifications made to order for a study or a product, each file measured and the code included, by the people behind the music package. What comes with it, work to look at, and what to write.

Sounds made to order
====================

Need the sounds of a study or a product, and would rather not write the code?
`BioSynCare <https://biosyncare.com>`__, which supports this package and is
led by its author, Renato Fabbri, takes commissioned work on it.

What to ask for
---------------

.. list-table::
   :header-rows: 1
   :widths: 36 64

   * - You have
     - You get
   * - The conditions of an experiment
     - The stimuli, each file measured against what you asked for
   * - A paper whose stimuli you need
     - Those stimuli computed from its text, compared with the published
       files where there are any, and a list of what the paper leaves open
   * - A set of sound files
     - The set checked and put right, with a report
   * - Data to be heard
     - Its sonification, with the mapping from values to sound written down
   * - A product or a program that makes or analyses sound
     - Test signals whose right answer is known, a review of the audio code,
       or ``music`` built into it
   * - A sound that ``music`` does not make yet
     - The feature, tested and documented like the rest of the package
   * - A lab, a class or a team
     - A course, a workshop or a talk

A set of stimuli comes with:

- the files, in the sample rate and format your software plays;
- the code that computes them, so a condition that changes later is a line to
  change and not a new order;
- a table of what was measured in each file: levels, length, frequencies,
  modulation, and what differs between the ears;
- a paragraph for the methods section.

What a sound does to a listener is your study's question, and no claim about it
comes with the work. The level at the ear depends on your headphones or
loudspeakers, and has to be calibrated where they are.

Work to look at
---------------

Nobody ordered these. They are public, with their code, so that you can judge
the work before you ask for any.

- :doc:`recipes/headphone_check`: two published checks computed from their
  papers, and measured beside their authors' files.
- :doc:`recipes/shepard_oddball`: the 36 tones of an experiment, equal to the
  published files to one step of 16 bits.
- :doc:`recipes/beats_and_control`: the four stimuli of an EEG study, at one
  RMS level, computed from the paper alone.
- `A collection of 80 reference sounds
  <https://doi.org/10.5281/zenodo.25800371>`__, with a table of the values
  that made each.
- :doc:`fidelity`: what the package's samples are compared with, and what the
  checks do not establish.

What to write
-------------

Copy this, fill in what you know, and leave out the rest:

.. code-block:: text

   Sounds made to order, with music

   What the sounds are for:
   What changes from one to another, and over which values:
   Length, sample rate and file format:
   A paper or files to start from:
   What will play them (software, headphones or loudspeakers):
   When you need them:
   Your budget, if there is one:

Send it through `BioSynCare's contact form
<https://biosyncare.com/work-with-us>`__. The form also serves people who want
to join BioSynCare, so keep the first line, which says what yours is about.
The reply comes by email, and what will be done, the price and the date are
agreed with you before any work starts.

Doing it yourself
-----------------

Most of this can also be done without us, and for free. The
:doc:`sound_maker` makes single sounds at exact values, the
:doc:`sound_checker` measures a set and has the code that puts it right, and
the :doc:`tutorial` starts from one note. Stuck, or missing something? `Open
an issue <https://github.com/ttm/music/issues>`__.
