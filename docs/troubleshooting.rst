:og:description: Common problems with music, a Python package for sound synthesis, and what solves each: clicks between notes, files at the wrong pitch, levels that change on writing, stereo shapes, aliasing and missing extras.

Common problems
===============

Each section is a symptom, what makes it, and what to do. The code of every
section takes these to be imported:

.. code-block:: python

   import numpy as np
   import soundfile
   import music

A click between two notes
-------------------------

A note ends wherever its phase lands, and the next one starts at the
beginning of its waveform, so two notes joined as they are step from one
value to another. Give each an envelope before joining them, with
:func:`music.adsr`, or let one fade into the other with
:func:`music.cross_fade`:

.. code-block:: python

   first, second = music.note(261.63, 0.35), music.note(293.66, 0.35)
   raw = music.horizontal_stack(first, second)
   shaped = music.horizontal_stack(music.adsr(sonic_vector=first),
                                   music.adsr(sonic_vector=second))
   faded = music.cross_fade(first, second, duration_ms=20)

   assert np.abs(np.diff(raw)).max() > 1.7       # of the 2 from -1 to 1
   assert np.abs(np.diff(shaped)).max() < 0.04   # the notes' own steps
   assert np.abs(np.diff(faded)).max() < 0.04

A file at the wrong pitch or speed
----------------------------------

A sound rendered at one sample rate and played at another changes pitch and
length together. The package works at 44,100 Hz unless told otherwise, and
:func:`music.read_audio` warns when a file is at another rate. Ask for the
rate, and hand it on:

.. code-block:: python

   with music.set_sample_rate(48000):
       music.write_wav_mono(music.note(440, 1), "at_48k.wav")

   sound, rate = music.read_audio("at_48k.wav", return_sample_rate=True)
   music.write_wav_mono(sound, "copy.wav", sample_rate=rate)

If everything is to be at one rate, call ``music.set_sample_rate(48000)``
once, at the top of the script.

A level that changes on writing
-------------------------------

The writers scale each sound to full scale, as :func:`music.play_audio`
does, so a quiet sound and a loud one come out equally loud.
``normalize=False`` keeps the level a sound was rendered at, and a writer
then refuses one that goes past full scale rather than clip it:

.. code-block:: python

   quiet = 0.1 * music.note(440, 1)
   music.write_wav_mono(quiet, "loud.wav")
   music.write_wav_mono(quiet, "quiet.wav", normalize=False)
   assert np.abs(music.read_audio("loud.wav")).max() > 0.99
   assert np.abs(music.read_audio("quiet.wav")).max() < 0.11

A note that does not sound like a sine
--------------------------------------

It is not one. :func:`music.note` and most of its variations read a
triangle unless given another table; :func:`music.note_with_glissando`,
:func:`music.note_with_glissando_vibrato`,
:func:`music.bandlimited_note` and the stimuli read a sine. Say which you
want when it matters, and when two routines are to sound alike:

.. code-block:: python

   pure = music.note(440, 1, waveform_table=music.WAVEFORM_SINE)

Tones that should not be there, in a high note
----------------------------------------------

A waveform richer than a sine has partials, and those above half the sample
rate fold back below it, where they belong to no harmonic. The higher the
note and the brighter the waveform, the more of it folds.
:func:`music.bandlimited_note` leaves those partials out:

.. code-block:: python

   def off_its_harmonics(sound, freq):
       """The share of a one-second sound's energy off its harmonics."""
       energy = np.abs(np.fft.rfft(sound)) ** 2
       harmonics = np.arange(freq, len(energy), freq)
       return 1 - energy[harmonics].sum() / energy[1:].sum()

   folded = music.note(5000, 1, waveform_table=music.WAVEFORM_SAWTOOTH)
   clean = music.bandlimited_note(5000, 1, waveform="sawtooth")
   assert off_its_harmonics(folded, 5000) > 0.1
   assert off_its_harmonics(clean, 5000) < 1e-9

For a pitch that moves, FM or a hard gate, see
:doc:`bandlimited_synthesis`.

A stereo sound that is refused
------------------------------

Here a stereo sound is two rows, one for each ear: ``(2, n)``. soundfile,
SciPy and other audio libraries use a row for each sample, ``(n, 2)``. The
transpose, ``.T``, turns either into the other:

.. code-block:: python

   placed = music.localize(music.note(440, 1))            # (2, n)
   music.write_wav_stereo(placed, "placed.wav")
   frames, rate = soundfile.read("placed.wav")            # (n, 2)
   assert frames.shape == placed.T.shape
   shaped = music.adsr(sonic_vector=frames.T)             # (2, n) again

:func:`music.read_audio` returns ``(2, n)`` already. To mix a mono sound
with a stereo one, use :func:`music.mix_stereo`, which gives the mono one
to both ears.

A binaural beat that a spectrum does not show
---------------------------------------------

Each channel of :func:`music.binaural_beats` holds one steady tone, a few
hertz from the other's. Neither beats, so an analysis of one channel finds
nothing at the beat's rate, and that is how the stimulus is defined. It
needs headphones: over loudspeakers, or mixed down to one channel, the two
tones add up before they reach the ears, and make a monaural beat, which
is in the sound:

.. code-block:: python

   from music.mcp import measure                 # needs no extra

   beat = music.binaural_beats(carrier_freq=200, beat_freq=10, duration=2)
   left, right = measure(beat, 44100)["channels"]
   assert (left["strongest_hz"], right["strongest_hz"]) == (195, 205)
   assert left["loudness_moves_hz"] is None      # steady, as the right is

   (mixed,) = measure(beat.mean(axis=0), 44100)["channels"]
   assert mixed["loudness_moves_hz"] == 10

A noise that is different every time
------------------------------------

It is drawn anew at each call. A ``seed`` draws the same one again:

.. code-block:: python

   again = [music.noise("pink", 1, seed=7) for _ in range(2)]
   assert np.array_equal(*again)

A long sound that runs out of memory
------------------------------------

A sound is an array, held whole: eight bytes a sample, so an hour of stereo
at 44,100 Hz takes 2.5 GB, and rendering or writing it takes several times
that while it works. A :class:`music.StimulationSession` does not hold what
it writes: :meth:`~music.StimulationSession.write` renders it a part at a
time, and an hour takes a few hundred megabytes:

.. code-block:: python

   session = music.StimulationSession(end_ramp=1)
   session.add(music.binaural_beats, duration=5, ramp=1)     # 3600 for an hour
   session.write("long.wav")

Two phases are held whole all the same. The noise of
:func:`music.modulated_noise` cannot be drawn in parts, and drawing ten
minutes of it takes about 3 GB: add a long noise as several phases of a
minute or two, each with a ``ramp``. And what a function of your own renders
is held, eight bytes a sample.

Anything else is rendered in parts by hand, each written as it is made.
Tones join without a seam where each part holds whole cycles of them, as
every second of this beat does:

.. code-block:: python

   second = music.binaural_beats(carrier_freq=200, beat_freq=10, duration=1)
   with soundfile.SoundFile("long.wav", "w", samplerate=44100, channels=2,
                            subtype="PCM_16") as file:
       for _ in range(5):                             # 3,600 for an hour
           file.write(second.T)

   whole = music.binaural_beats(carrier_freq=200, beat_freq=10, duration=5)
   assert np.abs(music.read_audio("long.wav") - whole).max() < 1e-4

"module 'music' has no attribute 'note'"
----------------------------------------

An ``AttributeError`` that says so means that Python imported another
``music``: a script of yours called ``music.py``, in the folder you ran it
from. Give it another name. ``print(music.__file__)`` says which one was
imported.

If the name missing is another, and these pages show it, it is newer than
the version you have. These pages follow the repository, which can be ahead
of the last release; ``python -m music`` prints yours, and the `changelog
<https://github.com/ttm/music/blob/master/CHANGELOG.md>`__ says what each
version added. This installs the repository's:

.. code-block:: console

   pip install 'music @ git+https://github.com/ttm/music'

Something that is not installed
-------------------------------

``pip install music`` brings what synthesis, filters and files need. The
rest is optional, and each part names what it lacks when it is first used:

.. list-table::
   :header-rows: 1
   :widths: 56 44

   * - To use
     - Install
   * - :func:`music.play_audio`
     - ``pip install 'music[play]'``, and on Linux PortAudio:
       ``sudo apt install libportaudio2``
   * - :class:`music.PlainChanges`, :class:`music.Peals` and the other
       permutations
     - ``pip install 'music[structures]'``
   * - :func:`music.sing`
     - ``pip install 'music[singing]'`` and espeak-ng:
       ``sudo apt install espeak-ng``, or ``brew install espeak-ng``
   * - :func:`music.render_oversampled`
     - ``pip install 'music[antialias]'``
   * - ``music.stimulation.sstim``
     - ``pip install 'music[sstim]'``
   * - ``music-mcp``, the server for AI agents
     - ``pip install 'music[mcp]'``
   * - :meth:`PrimaryTables.draw_tables
       <music.PrimaryTables.draw_tables>`
     - ``pip install 'music[plot]'``
   * - :func:`music.hrir`
     - ``gzip``, which Linux and macOS have: :func:`music.setup_hrtf`
       fetches the measurements, once, and unpacks them with it

"CERTIFICATE_VERIFY_FAILED" on a Mac
------------------------------------

:func:`music.setup_hrtf` fetches the measurements over HTTPS, and the Python
that python.org's installer puts on a Mac comes without the certificates to
know a server by. The installer leaves a command that adds them, one for
each version of Python, in its folder in *Applications*, such as
*Python 3.14*: open *Install Certificates.command* there, and fetch again.

Still wrong?
------------

`Open an issue <https://github.com/ttm/music/issues>`__ with the code that
made the sound, what you expected and what you got. "It sounds wrong" is a
good enough reason: it has led to real corrections before.
