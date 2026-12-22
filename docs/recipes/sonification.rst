:og:description: Sonify data in Python with music: a series of numbers as a melody, with the mapping from value to pitch stated, a scale's cost to the data measured, and the result checked.

Sonify data in Python
=====================

A sonification decides what a number becomes. Here a value becomes a
pitch, and three choices make the mapping: the value heard at a
reference pitch, the interval one unit is worth, and the time each value
takes. They are what the axes are to a chart, and as much a choice, so
they are written down where a listener, or a reader of the code, can
find them. The interval is counted in semitones because pitch is heard
in ratios: equal differences in the data are then equal intervals,
wherever they fall.

Every sound on this page plays in `a notebook in Google Colab
<https://colab.research.google.com/github/ttm/music/blob/master/examples/recipes/sonification.ipynb>`_,
with nothing to install.

A series as a melody
--------------------

Forty-eight steps of a random walk, drawn from a seed so that it is the
same walk every time. Zero sounds at 440 Hz, a unit is two semitones,
and each value lasts 0.15 s. Each note is a band-limited triangle shaped
by an envelope, so the notes join without clicks and have no partials
folded back from above the Nyquist frequency.

.. sound:: sonify-walk

   import numpy as np
   import music

   values = np.cumsum(np.random.default_rng(7).normal(size=48))
   REFERENCE, SEMITONES_PER_UNIT, SECONDS = 0.0, 2.0, 0.15

   freqs = 440 * 2 ** (SEMITONES_PER_UNIT * (values - REFERENCE) / 12)
   sound = music.horizontal_stack(*[
       music.adsr(sonic_vector=music.bandlimited_note(
           freq, duration=SECONDS, waveform="triangle"),
           attack_ms=10, decay_ms=0, sustain_level=0, release_ms=20)
       for freq in freqs])

On a scale, and what it costs
-----------------------------

Moved to the nearest degree of a scale, the same notes sound more like
music and are less like the data. The cost is a number: the largest
distance a note was moved, here in units of the data.

.. sound:: sonify-scale

   import numpy as np
   import music

   values = np.cumsum(np.random.default_rng(7).normal(size=48))
   semitones = 2.0 * values

   degrees = np.array(music.scale("dorian") + (12,))
   octave = np.floor(semitones / 12)
   nearest = degrees[np.argmin(np.abs(
       (semitones - 12 * octave)[:, None] - degrees), axis=1)]
   moved = 12 * octave + nearest
   largest_move = np.max(np.abs(moved - semitones)) / 2.0   # in units

   sound = music.horizontal_stack(*[
       music.adsr(sonic_vector=music.bandlimited_note(
           440 * 2 ** (step / 12), duration=0.15, waveform="triangle"),
           attack_ms=10, decay_ms=0, sustain_level=0, release_ms=20)
       for step in moved])

No two neighbouring degrees of a diatonic scale are more than a whole
tone apart, so no pitch is more than a semitone from the nearest: the
move is at most one semitone, half a unit here. Whether that is too much
depends on what the listener is to hear in the data.

Checking it
-----------

Each note can be measured back to its value, which is a test that the
mapping was applied as written:

.. code-block:: python

   import numpy as np
   import music
   from music.mcp import measure

   values = np.cumsum(np.random.default_rng(7).normal(size=48))
   freqs = 440 * 2 ** (2.0 * values / 12)
   note = music.bandlimited_note(freqs[0], duration=0.15, waveform="triangle")
   heard = measure(note, 44100)["channels"][0]["strongest_hz"]
   back = 12 * np.log2(heard / 440) / 2.0      # the value it stands for
   assert abs(back - values[0]) < 0.05

From the command line
---------------------

``music-sonify`` does the same to one column of a CSV file, writes the
sound to a WAV file, and prints the mapping it used:

.. code-block:: console

   music-sonify data.csv --column temperature --out temperature.wav

The command is in the releases after 2.3.2. Unless told otherwise, the
column's mean sounds at 440 Hz and the value
furthest from it an octave away; ``--reference-value``,
``--reference-hz`` and ``--semitones-per-unit`` set the mapping instead,
``--scale major`` moves each note to the nearest degree, and
``music-sonify --help`` lists the rest.

More
----

The package's `sonification example
<https://github.com/ttm/music/blob/master/examples/sonification.py>`_
sonifies the global mean temperature of each year since 1880 three ways,
the third as one line over a drone that marks the reference, with a tick
for each decade; :doc:`../listen` plays it. An AI agent can sonify a
series, and be told the mapping it used, through the package's
:doc:`MCP server <../agents>`, whose ``sonify`` tool does what this page
does.
