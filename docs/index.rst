:og:title: music: extreme-fidelity sound synthesis in Python
:og:description: music is a Python package for sound synthesis, sample by sample: notes, filters, noise, spatial audio, music theory, change ringing, binaural beats and singing.

.. The same sentence twice: link previews read the field above, search
   engines the description below.

.. meta::
   :description: music is a Python package for sound synthesis, sample by sample: notes, filters, noise, spatial audio, music theory, change ringing, binaural beats and singing.

music
=====

**Extreme-fidelity synthesis of musical elements.**

``music`` generates and manipulates music and sound in LPCM audio. It
implements the `MASS <https://github.com/ttm/mass/>`_ framework — *Music and
Audio in Sample Sequences* — a collection of psychophysical descriptions of
musical elements expressed as equations and corresponding Python routines.

.. code-block:: python

   import music

   notes = [music.note(440 * 2 ** (i / 12), duration=0.4) for i in range(12)]
   scale = [music.adsr(sonic_vector=note) for note in notes]
   music.write_wav_mono(music.horizontal_stack(*scale), "chromatic.wav")

The envelope brings each note to silence at its ends so that joining
different pitches does not introduce a click.

New here? :doc:`listen` plays what the package sounds like, each sound
under the code that computes it. The :doc:`tutorial` walks from a single
note to a short stereo piece, and explains what the sample-by-sample
model actually buys you.
:doc:`choosing_an_api` maps common tasks onto the few routines to start
with, :doc:`bandlimited_synthesis` renders without the folding a
wavetable read brings, and :doc:`sstim` writes stimuli as SSTIM
descriptions and renders them back. When something sounds wrong,
:doc:`troubleshooting` is the place to look.

What it is for
--------------

Work where the sound must be exactly what was specified, and where
someone may need to check that it is:

- **Science.** Stimuli for psychophysics and psychoacoustics, whose every
  frequency, duration, envelope and spatial cue is known to the sample.
  Sensory-stimulation research, with each stimulus described in `SSTIM
  <https://w3id.org/sstim>`_ so that a methods section can say exactly
  what was played. Auditory display and data sonification, with the
  mapping from data to sound stated rather than implied.
- **Art.** Composition and sound art: synthesis that follows its
  equations, permutations and change-ringing peals as melodies, notes
  whose vibrato and tremolo are bound to their pitch, and songs sung in
  any language espeak speaks.
- **Teaching.** Programming, acoustics, signal processing and music
  theory. A sound is an array of numbers, so a first program can be one
  the class hears: a scale is one list comprehension. And an equation
  can be read in a docstring and heard in its sound: aliasing, beats,
  filters, the harmonic series against the tempered scale.
- **Testing audio software.** Reference signals whose parameters are
  known at every sample -- a vibrato's pitch, a glide, a beat, a seeded
  noise of a given slope -- for checking pitch trackers, codecs, filters
  and models against what they should find, :doc:`at every change
  <recipes/testing_audio_code>`.
- **Products.** Sounds and stimulus sessions rendered to files for an
  app, a device or an installation to play, under the MIT license.

What it is not:

- **Not real-time.** It computes arrays and files;
  :func:`music.play_audio` plays one once it is finished. For live
  synthesis, use SuperCollider, Csound, Pure Data or pyo.
- **Not analysis.** It makes sound rather than describing recordings,
  which is what librosa and Essentia do.
- **Not notation or musicology.** Its theory gives scales, chords and
  intervals in semitones, to make sound with; for scores and corpora, use
  music21.
- **Not a generative model.** Nothing is learned: every sound comes from
  an equation you can read.
- **Not a medical device.** A stimulus is described, not prescribed. The
  package makes no claim about what any sound does to a listener.

What it does
------------

- **Synthesis** of notes and their variation, sample by sample: vibrato,
  glissando, FM and AM, Doppler, ADSR envelopes, tremolo, and noise of
  six colours.
- **Band-limited synthesis**, when asked for: notes whose partials stop
  short of the Nyquist frequency, oscillators for a pitch that moves, and
  any generator rendered at several times the rate and filtered.
- **Filters**: IIR and FIR, reverberation, loudness transitions, and the
  four filter designs the MASS article specifies.
- **Spatial audio**: interaural time and intensity differences computed at
  every sample, a source moving in a line or along an arc, and measured
  head-related transfer functions.
- **Music theory**: the diatonic modes, the minor scales and the
  symmetric ones, triads and tetrads, intervals and their names, the
  harmonic series.
- **Musical structures**: permutation groups, change-ringing peals and
  plain changes.
- **Bonds** that tie a note's vibrato and tremolo to its pitch, once, for
  a whole piece.
- **Sensory stimulation**: seven auditory stimuli named for the SSTIM
  techniques they implement, and sessions that sequence them, each of
  which can be written as an SSTIM description and rendered back; and a
  description another tool wrote, rendered from SSTIM's own terms.
- **Singing**: a lyric sung to a melody by speech synthesis and PSOLA,
  with a vibrato on long notes and accents on the beats, and the
  eCantorix engine as a second backend that sings the same score.
- **Input and output**: reading, writing and playing audio, mono and
  stereo, and a sequencer that schedules notes into a timeline.
- **AI agents**: an MCP server that offers the synthesis as tools, and
  answers every render with measurements of what it wrote.

What makes it precise
---------------------

**Sample-based synthesis.** State is updated at every sample. A note with a
vibrato has a different instantaneous frequency at each of its samples, and the
vibrato pattern is folded into the wavetable lookup rather than applied
afterwards — so the rendered sound is as close as it can be to the mathematical
model that describes it.

**Samples checked against their equations.** Every routine that computes a
sound displays its equation, or is made of routines that do. The tests
compute the equation apart from the package, with every option, and compare
the samples; and they compare them with the article's own code, where that
runs. :doc:`equations` goes from each of the article's 88 equations to the
routine that computes it. :doc:`fidelity` shows how to check one yourself,
and says what the checks do not establish.

If you use this package, please cite the article:

   Fabbri, Renato, et al. *Musical elements in the discrete-time representation
   of sound.* arXiv preprint `arXiv:1412.6853 <https://arxiv.org/abs/1412.6853>`_
   (2017).

Install
-------

.. code-block:: console

   pip install music

Then ``python -m music`` prints the version installed, where to read about
it, how to cite it and who supports its development.

Or from a checkout, which is convenient for hacking and debugging:

.. code-block:: console

   git clone https://github.com/ttm/music.git
   pip install -e music

Requires Python 3.10 or newer.

:meth:`PrimaryTables.draw_tables <music.PrimaryTables.draw_tables>` plots the
waveform tables and is the one thing that needs matplotlib, which is an extra:

.. code-block:: console

   pip install 'music[plot]'

Nothing else in the package uses it, and it is imported only when
``draw_tables`` runs, so leaving it out costs nothing else.

:func:`music.sing` sings with espeak-ng, a system program, and Praat,
through praat-parselmouth, which the singing extra installs:

.. code-block:: console

   sudo apt install espeak-ng        # or: brew install espeak-ng
   pip install 'music[singing]'

praat-parselmouth has wheels for Python 3.10 to 3.14, and none yet for 3.15.
The second backend, eCantorix, is a Perl program the package clones; the
:doc:`api` says what it needs.

:func:`music.render_oversampled` needs SciPy, and the SSTIM modules need
RDFLib and SSTIM's own validator:

.. code-block:: console

   pip install 'music[antialias]'
   pip install 'music[sstim]'

:func:`music.play_audio` plays through sounddevice, which on Linux needs the
PortAudio library as well. The permutation groups and change-ringing peals
are built from sympy's, about 74 MB most callers never need; their names
import without it, and building one says what to install:

.. code-block:: console

   pip install 'music[play]'
   pip install 'music[structures]'

The MCP server, with which an AI agent renders sounds and measures them,
is an extra too, and :doc:`agents` configures each client:

.. code-block:: console

   pip install 'music[mcp]'

Recipes
-------

Short pages, each answering one question with sounds to hear and code to
run, and each with a notebook that plays them in Google Colab:

- :doc:`recipes/binaural_beats`: three ways to make a beat, measured,
  and a session of them
- :doc:`recipes/psychopy_bids`: stimulus files, their SSTIM descriptions
  and a BIDS events table for an experiment
- :doc:`recipes/sweeps`: two echoes measured with a sweep, and a
  distortion's harmonics set apart from them
- :doc:`recipes/shepard_tones`: an endlessly rising scale and glide
- :doc:`recipes/test_signals`: a sound and its pitch at every sample,
  to test a pitch tracker against
- :doc:`recipes/testing_audio_code`: a test file and a GitHub workflow for a
  program that analyses sound, and what four common mistakes look like
- :doc:`recipes/sonification`: a value a note, with the mapping written
  down and measured back
- :doc:`recipes/recorded_waveforms`: a melody with the timbre of a
  recording, from one period of it
- :doc:`recipes/spatial_audio`: a source moved between the ears, and
  measured HRTFs
- :doc:`recipes/singing`: a lyric sung to a score, in any language
  espeak-ng speaks
- :doc:`recipes/change_ringing`: peals rung on bells tuned as in 1668
- :doc:`recipes/temperament`: a just major third against an
  equal-tempered one, and the beat the tempered one makes, measured in
  the chord

Published stimuli
-----------------

The sounds of published experiments, computed again from their papers and
compared with the authors' own files where there are some:

- :doc:`recipes/headphone_check`: the Huggins pitch and anti-phase checks
  for listening experiments run online, and a script that puts either into a
  jsPsych experiment
- :doc:`recipes/shepard_oddball`: 36 Shepard tones, and the sequence in
  which some stray from the scale
- :doc:`recipes/beats_and_control`: binaural beats and the monaural ones
  they were compared with
- :doc:`recipes/walking_cues`: metronome cues for studies of walking, regular
  or fractal, with a form that makes the file and a table of its beats
- :doc:`recipes/vibration`: signals for shakers and other vibrating devices,
  with a form that makes the file, and the strength of a device measured

To make a tone, a sweep, a noise, a beat or a headphone check of your own
and download it, with nothing to install, use the :doc:`sound_maker`. Eighty
such sounds are `on Zenodo <https://doi.org/10.5281/zenodo.25800371>`_, with a DOI
to cite.

To see what is in sound files you already have, a whole stimulus set at once,
use the :doc:`sound_checker`: levels, clipping, fades, silence, tones,
modulation and what differs between the ears, with a paragraph for the
methods section. It also says whether each file is what you asked for, and
names the usual mistakes. The files stay on your computer.

An AI agent can use the package too: :doc:`agents` says how.

Where things live
-----------------

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Module
     - What it holds
   * - :doc:`core.synths <api>`
     - Notes with vibrato, glissando, FM and Doppler; envelopes; noises;
       :doc:`band-limited <bandlimited_synthesis>` notes and oscillators
   * - :doc:`core.filters <api>`
     - ADSR, fades, FIR/IIR, reverb, loudness, stereo localization
   * - :doc:`core.io <api>`
     - Reading, writing and playing audio, mono and stereo
   * - :doc:`structures <api>`
     - Permutations, algebraic groups, change-ringing peals, and the
       tuning *Tintinnalogia* gives a ring of bells
   * - :doc:`sequencer <api>`
     - Scheduling notes into a timeline and rendering them
   * - :doc:`utils <api>`
     - Conversions, mixing, stacking, rhythm
   * - :doc:`theory <api>`
     - Scales, modes, chords, intervals and the harmonic series
   * - :doc:`bonds <api>`
     - Vibrato and tremolo tied to a note's pitch
   * - :doc:`hrtf <api>`
     - The KEMAR measurements, fetched and read by direction
   * - :doc:`stimulation <api>`
     - Binaural, monaural and isochronic beats, modulations, sessions,
       and their :doc:`SSTIM descriptions <sstim>`
   * - :doc:`singing <api>`
     - ``sing``, with the PSOLA singer and the eCantorix engine
   * - :doc:`tables <api>`
     - Waveform lookup tables
   * - :doc:`legacy <api>`
     - The ``CanonicalSynth``, ``IteratorSynth`` and ``Being``
       synthesizer classes
   * - :doc:`mcp <agents>`
     - The MCP server, ``music-mcp``, and the tools it offers AI agents
   * - :doc:`sonify <recipes/sonification>`
     - The ``music-sonify`` command: a CSV column as a melody

Everything in the :doc:`api` is re-exported flat from the top level, so
``music.note(...)`` works regardless of which submodule defines it.

Support
-------

.. image:: _static/biosyncare-logo.png
   :class: only-light
   :width: 180px
   :alt: BioSynCare
   :target: https://biosyncare.com

.. image:: _static/biosyncare-logo-white.png
   :class: only-dark
   :width: 180px
   :alt: BioSynCare
   :target: https://biosyncare.com

``music`` is supported by `BioSynCare <https://biosyncare.com>`__, which its
author leads. You can support it too, through `GitHub Sponsors
<https://github.com/sponsors/ttm>`__. BioSynCare also offers teaching,
consultancy, help in projects and companies, and commissioned features.
:doc:`made_to_order` says what to ask for, what comes with it and what to
write.

.. toctree::
   :maxdepth: 2
   :hidden:

   tutorial
   listen
   playground
   sound_maker
   sound_checker
   made_to_order
   choosing_an_api
   bandlimited_synthesis
   sstim
   agents
   fidelity
   equations
   troubleshooting
   api

.. toctree::
   :caption: Recipes
   :hidden:

   recipes/binaural_beats
   recipes/psychopy_bids
   recipes/sweeps
   recipes/shepard_tones
   recipes/test_signals
   recipes/testing_audio_code
   recipes/sonification
   recipes/recorded_waveforms
   recipes/spatial_audio
   recipes/singing
   recipes/change_ringing
   recipes/temperament

.. toctree::
   :caption: Published stimuli
   :hidden:

   recipes/headphone_check
   recipes/shepard_oddball
   recipes/beats_and_control
   recipes/walking_cues
   recipes/vibration

.. toctree::
   :caption: Project
   :hidden:

   GitHub <https://github.com/ttm/music>
   Issues <https://github.com/ttm/music/issues>
   Sponsor <https://github.com/sponsors/ttm>
   BioSynCare <https://biosyncare.com>
   MASS framework <https://github.com/ttm/mass/>
