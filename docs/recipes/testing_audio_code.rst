:og:description: Test a pitch tracker or other audio analysis code with pytest, from sounds whose right answer is known: a test file and a GitHub Actions workflow to copy, the limits to set, and what four common mistakes look like.
:og:title: Test a pitch tracker with pytest, from sounds with known answers

Test code that analyses sound
=============================

If your program measures sound, give it a sound whose answer you know and
compare. A test that starts from numbers checks the arithmetic at the end. One
that starts from a sound checks the whole way there: reading, frames, windows,
times and units.

Here is a test file to copy, and a workflow that runs it on GitHub at every
change. They need ``music``, which brings only NumPy and soundfile with it, and
no sound files: the sounds are computed when the test runs, and are the same
every time.

This is the sound of one of the tests, half a semitone up and down five times a
second. It also plays in `a notebook in Google Colab
<https://colab.research.google.com/github/ttm/music/blob/master/examples/recipes/testing_audio_code.ipynb>`_.

.. sound:: known-vibrato

   import numpy as np
   import music
   from music.core.synths.frequency_path import bandlimited_frequency_path

   rate = music.get_sample_rate()
   t = np.arange(3 * rate) / rate
   path = 220 * 2 ** (50 / 1200 * np.sin(2 * np.pi * 5 * t))
   sound = bandlimited_frequency_path(path, waveform="sawtooth")

The test file
-------------

Save it as ``tests/test_known_sounds.py`` and run ``pytest``. It passes as it
is, because ``track`` holds a small pitch tracker, an autocorrelation. Replace
what is inside ``track`` with a call to your own code.

.. code-block:: python

   import numpy as np
   import pytest
   from music.core.synths.frequency_path import bandlimited_frequency_path

   RATE = 16000


   def track(sound, rate):
       """Call your own code here. Give back the time of each frame, in
       seconds, and the pitch found there, in hertz."""
       size, hop = round(0.04 * rate), round(0.01 * rate)
       low, high = rate // 1000, rate // 70          # 1000 Hz down to 70 Hz
       window = np.hanning(size)

       def match(x):
           return np.correlate(x, x, "full")[size - 1:][:high + 2]

       times, pitches = [], []
       for start in range(0, len(sound) - size + 1, hop):
           score = match(sound[start:start + size] * window) / match(window)
           peaks = [n for n in range(low, high)
                    if score[n - 1] < score[n] >= score[n + 1]]
           lag = next(n for n in peaks if score[n] > 0.9 * max(score[peaks]))
           a, b, c = score[lag - 1:lag + 2]
           lag += (a - c) / (a - 2 * b + c) / 2      # between two samples
           times.append((start + size / 2) / rate)
           pitches.append(rate / lag)
       return np.array(times), np.array(pitches)


   def sawtooth(path):
       """A sound that has this pitch, in hertz, at each of its samples."""
       sound = bandlimited_frequency_path(path, sample_rate=RATE,
                                          waveform="sawtooth")
       return 0.5 * sound / np.abs(sound).max()


   @pytest.mark.parametrize("pitch", [82.41, 220.0, 659.26])
   def test_a_steady_pitch(pitch):
       times, found = track(sawtooth(np.full(2 * RATE, pitch)), RATE)
       cents = 1200 * np.log2(found / pitch)
       assert np.abs(cents).max() < 5


   @pytest.mark.parametrize("pitch", [110.0, 220.0, 440.0])
   @pytest.mark.parametrize("speed", [5.0, 7.0])
   def test_a_vibrato_keeps_its_depth_and_its_time(speed, pitch):
       t = np.arange(3 * RATE) / RATE
       cents = 50 * np.sin(2 * np.pi * speed * t)
       times, found = track(sawtooth(pitch * 2 ** (cents / 1200)), RATE)

       # The sine of this speed that is nearest to the pitch found.
       angle = 2 * np.pi * speed * times
       waves = np.column_stack(
           [np.sin(angle), np.cos(angle), np.ones(len(angle))])
       a, b, middle = np.linalg.lstsq(
           waves, 1200 * np.log2(found / pitch), rcond=None)[0]
       depth = np.hypot(a, b)
       late = -np.arctan2(b, a) / (2 * np.pi * speed)

       assert abs(middle) < 5                        # cents
       assert 0.95 < depth / 50 < 1.02               # of the true depth
       assert abs(late) < 0.002                      # seconds

If your tracker says that some frames have no pitch, leave those out before
comparing, and test that they are few.

What a mistake looks like
-------------------------

A test that cannot fail checks nothing, so here are four common mistakes, put
into the tracker above one at a time. Each makes the tests fail.

.. list-table::
   :header-rows: 1
   :widths: 40 20 20 20

   * - The tracker
     - Largest error on a steady pitch
     - Depth of the vibrato kept
     - Time of the vibrato
   * - as above
     - 3.0 cents
     - 96 to 99%
     - right
   * - counts whole samples only, without the line marked *between two
       samples*
     - 19.3 cents
     - 88 to 98%
     - right
   * - gives the time a frame starts, and not its middle
     - 3.0 cents
     - 96 to 99%
     - 20.0 ms early
   * - spreads the times from 0 to the end of the sound, with
       ``np.linspace(0, len(sound) / rate, len(times))``
     - 3.0 cents
     - 85 to 93%
     - right
   * - has frames of 100 ms instead of 40
     - 3.0 cents
     - 82 to 94%
     - right

Three of the four leave the steady pitch as good as it was. The stretched times
are the hardest to see: they are right in the middle of the sound and wrong by
20 ms at its ends, and what shows is a vibrato that seems shallower than it is.

Where to set the limits
-----------------------

Run the tests on your code first, look at what they measure, and set each limit
a little beyond it. From then on, a change that makes anything worse fails. A
tracker that works in frames averages the pitch over each one, so it loses some
of a vibrato's depth, and how much is worth writing in your manual.

The limits above are not hard on good code. `Praat <https://www.praat.org>`_,
asked for a pitch between 70 and 1000 Hz every 10 ms, passes all of the tests
and keeps 97 to 98% of the vibrato's depth.

These are easy sounds: one voice, no noise, no room. Code that passes can still
fail on a recording.

Run it at every change
----------------------

Save this as ``.github/workflows/tests.yml``, and add what your program needs
to the line that installs.

.. code-block:: yaml

   name: tests

   on: [push, pull_request]

   permissions:
     contents: read

   jobs:
     tests:
       runs-on: ubuntu-latest
       steps:
         - uses: actions/checkout@v7
         - uses: actions/setup-python@v7
           with:
             python-version: "3.13"
         - run: python -m pip install pytest "music==2.7.0"
         - run: python -m pytest

The version is fixed so that the sounds change only when you decide.

If your program writes sound, :ref:`music check <music-check>` compares its
files with what they should be, in the same way.

Other answers to know
---------------------

Code that finds when a note begins needs notes that begin at known samples, and
code that measures level needs a known level:

.. code-block:: python

   import music

   starts = np.array([0.25, 0.61, 1.0125, 1.2, 1.875])       # seconds
   notes = np.zeros(round(2.5 * RATE))
   for start, pitch in zip(starts, [220, 330, 262, 392, 247]):
       note = music.adsr(
           sonic_vector=music.note(pitch, duration=0.15, sample_rate=RATE),
           attack_ms=2, sample_rate=RATE)
       first = round(start * RATE)
       notes[first:first + len(note)] += note

   # A sine of amplitude 0.1 is 20 dB below full scale at its peak, and its
   # root mean square is 3.01 dB less.
   sine = 0.1 * bandlimited_frequency_path(
       np.full(RATE, 1000.0), sample_rate=RATE, waveform="sine")
   level = 20 * np.log10(np.sqrt(np.mean(sine ** 2)))
   assert abs(level + 23.01) < 0.01

:doc:`test_signals` has a pitch that jumps, a beat of an exact rate and a noise
of a known slope. :doc:`walking_cues` has a metronome with a table of its
beats.

Who tests this way
------------------

`VibratoScope <https://github.com/tiagolbc/vibratoscope>`_, a program that
measures the vibrato of singing voices, has run `a test like this one
<https://github.com/tiagolbc/vibratoscope/blob/main/tests/test_audio_to_vibrato.py>`_
at every change since 1 January 2027. The author of ``music`` wrote it for
them. It covers the program's four pitch methods, and showed that one of them
gives a vibrato 9 to 26% shallower than it is. The program's manuals now warn
of it.

If you use one, `say so in an issue <https://github.com/ttm/music/issues>`_ and
it can be listed here, with what it found or without.

Testing audio software for a product or a paper?
`BioSynCare <https://biosyncare.com>`__, which supports the package's
development, offers tests, test signals and reviews of audio code
:doc:`made to order <../made_to_order>`.
