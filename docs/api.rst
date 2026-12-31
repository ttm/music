:og:description: Every public routine of music, a Python package for sound synthesis: notes, envelopes, filters, noise, spatial audio, stimuli, music theory and singing, each with its parameters and the equation behind it.

API reference
=============

Every name below is re-exported from the top level: ``music.note(...)`` works
regardless of which submodule defines it. Three pages document what is not:
:doc:`bandlimited_synthesis` the oscillators for a pitch that moves,
:doc:`sstim` the reading and writing of descriptions, and :doc:`agents` the
tools of the MCP server.

.. currentmodule:: music

Sample rate
-----------

Every routine that takes a ``sample_rate`` defaults it to None, which means
the rate ``get_sample_rate`` returns: 44,100 Hz unless ``set_sample_rate``
has changed it, for the rest of a script or, in a ``with`` statement, for
one block. A rate given to a routine always wins.

.. autosummary::
   :toctree: generated
   :nosignatures:

   get_sample_rate
   set_sample_rate

Table reading
-------------

A routine given a waveform table takes, at each sample, the entry before
the position its frequency has reached, as MASS does. With
``set_table_reading("linear")`` every one takes the straight line between
the two entries around it, for the rest of a script or, in a ``with``
statement, for one block.

.. autosummary::
   :toctree: generated
   :nosignatures:

   get_table_reading
   set_table_reading

Synthesis
---------

Notes
~~~~~

Each returns a numpy array of PCM samples. ``note`` is the plain wavetable
lookup, as MASS specifies it; the rest layer vibrato, pitch transitions,
frequency modulation and movement onto it.

Every routine here, and every envelope and generator below, takes its
length as a ``duration`` in seconds or as a ``number_of_samples``, which
wins when given. A count is a whole number, ``100`` or ``100.0``, and a
fraction of one is refused rather than rounded; a negative duration or
count is no samples, except to the band-limited routines, which refuse
both. A frequency, a depth or a position that is NaN or infinite is
refused too, since there is no point of the table to read at it.

.. autosummary::
   :toctree: generated
   :nosignatures:

   note
   note_with_phase
   note_with_vibrato
   note_with_two_vibratos
   note_with_glissando
   note_with_glissando_vibrato
   note_with_two_vibratos_glissando
   note_with_vibratos_glissandos
   note_with_vibrato_seq_localization
   note_with_fm
   note_with_doppler
   trill

Band-limited rendering
~~~~~~~~~~~~~~~~~~~~~~

``bandlimited_note`` renders a fixed pitch without the partials above the
Nyquist frequency that ``note`` folds back into the band, and
``render_oversampled`` renders any generator at a multiple of the rate and
filters it, for the folding a table cannot prevent.
:doc:`bandlimited_synthesis` describes both, with the oscillators for a
pitch that moves.

.. autosummary::
   :toctree: generated
   :nosignatures:

   bandlimited_note
   render_oversampled

Sensory stimulation
~~~~~~~~~~~~~~~~~~~

Stimuli for sensory-stimulation work, each rendering one technique
catalogued in `SSTIM <https://w3id.org/sstim>`_, the Sensory Stimulation
Vocabulary. Every docstring names the SSTIM term it implements and states
whether the modulation is physically present in the signal or constructed
by the listener.

.. autosummary::
   :toctree: generated
   :nosignatures:

   binaural_beats
   monaural_beats
   isochronic_tones
   amplitude_modulation
   frequency_modulation
   modulated_noise
   spatial_motion

A protocol is a sequence of those rather than one of them.
:class:`~music.StimulationSession` holds that sequence and renders it as
one sound, joining the phases with crossfades centred on their boundaries
so that the session lasts exactly the sum of the durations it was given.

.. autosummary::
   :toctree: generated
   :nosignatures:

   StimulationSession
   StimulusPhase

Envelopes and noise
~~~~~~~~~~~~~~~~~~~

.. autosummary::
   :toctree: generated
   :nosignatures:

   am
   tremolo
   tremolos
   noise
   gaussian_noise
   silence

Ambience
~~~~~~~~

``tuning_ambience`` holds every frequency of a tuning at once, over a bed
of noise, for a section to begin or rest on. ``bell_tuning`` and
``pitch_to_freq`` give it a tuning.

.. autosummary::
   :toctree: generated
   :nosignatures:

   tuning_ambience

Filters
-------

Amplitude
~~~~~~~~~

.. autosummary::
   :toctree: generated
   :nosignatures:

   adsr
   adsr_stereo
   adsr_vibrato
   fade
   cross_fade
   loud
   louds

Spectral and spatial
~~~~~~~~~~~~~~~~~~~~

.. autosummary::
   :toctree: generated
   :nosignatures:

   fir
   iir
   reverb
   localize
   localize2
   localize_linear
   localize_hrtf
   stretches

Head-related transfer functions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``localize_hrtf`` applies a pair of impulse responses; these are where a
measured pair comes from. The package ships none: ``setup_hrtf`` fetches
the KEMAR measurements into the user's cache, once, and ``hrir`` reads one
direction out of them.

.. autosummary::
   :toctree: generated
   :nosignatures:

   setup_hrtf
   hrir
   available_azimuths
   hrtf_dir
   ELEVATIONS
   KEMAR_URL

Filter design
~~~~~~~~~~~~~

``iir`` applies coefficients; these compute them, from the four designs the
MASS article specifies. Cutoff, centre and bandwidth are fractions of the
sample rate, which ``fraction_of`` converts a frequency in Hertz into.

.. autosummary::
   :toctree: generated
   :nosignatures:

   low_pass
   high_pass
   band_pass
   band_reject
   fraction_of

Input and output
----------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   read_audio
   write_audio
   write_wav_mono
   write_wav_stereo
   play_audio
   normalize_mono
   normalize_stereo

Sequencing
----------

.. autosummary::
   :toctree: generated
   :nosignatures:

   Sequencer

Musical structures
------------------

Permutations, algebraic groups and change-ringing peals.

.. autosummary::
   :toctree: generated
   :nosignatures:

   InterestingPermutations
   transpose_permutation
   dist
   bell_tuning
   GenericPeal
   Peals
   PlainChanges
   print_peal

Music theory
------------

Scales, chords and the harmonic series, counted in semitones from a tonic or
root of zero -- which is what ``pitch_to_freq`` takes, so any of these
becomes frequencies and then sound in two steps.

.. autosummary::
   :toctree: generated
   :nosignatures:

   scale
   mode_by_rotation
   harmonic_series
   chord
   add_seventh
   invert
   interval
   interval_names
   interval_between
   consonance

The tables these read from are exported too: the scales, the chords,
the article's own table of partials, and the intervals.

.. autosummary::
   :toctree: generated
   :nosignatures:

   SCALES
   MODES
   MINOR_SCALES
   SYMMETRIC_SCALES
   DIATONIC_STEPS
   CHORDS
   TRIADS
   SEVENTHS
   HARMONIC_SERIES_AS_PRINTED
   SIMPLE_INTERVALS
   CONSONANCE

Bonds
-----

Relations tying a note's vibrato and tremolo to its frequency, so that a
piece decides once how its notes behave rather than note by note.

.. autosummary::
   :toctree: generated
   :nosignatures:

   Bonds
   proportional
   inversely_proportional
   stepped

Utilities
---------

Conversions
~~~~~~~~~~~

.. autosummary::
   :toctree: generated
   :nosignatures:

   hz_to_midi
   midi_to_hz
   midi_to_hz_interval
   pitch_to_freq
   db_to_amp
   amp_to_db
   rhythm_to_durations

Combining sonic vectors
~~~~~~~~~~~~~~~~~~~~~~~

.. autosummary::
   :toctree: generated
   :nosignatures:

   horizontal_stack
   mix
   mix_many
   mix_many_with_offsets
   mix_stereo
   mix_with_offset
   convert_to_stereo
   resolve_stereo
   pan_transitions
   profile

Wavetables
----------

.. autosummary::
   :toctree: generated
   :nosignatures:

   PrimaryTables
   waveform_table
   waveform_from_recording
   WAVEFORMS
   WAVEFORM_SINE
   WAVEFORM_TRIANGULAR
   WAVEFORM_SQUARE
   WAVEFORM_SAWTOOTH

The four tables are the ones used by default throughout the package, and
the names that appear in the synthesis signatures above, so
``music.note(waveform_table=music.WAVEFORM_SINE)`` works. They are
read-only, since every routine given no table reads one of them: a table
to change is a copy, ``music.WAVEFORM_SINE * 0.5``, or a new one from
``waveform_table``. A table can also be a period of a recorded sound, which
``waveform_from_recording`` takes out of it:
:doc:`recipes/recorded_waveforms` plays a melody with one.

Singing
-------

:func:`sing` sings a lyric to a melody, a syllable a note or, with an
underscore after it for each note more, held over several, as ABC writes
a melisma, with either of two backends that sing the same score at the
same pitches for the same lengths, so that the two can be compared.

The default, ``backend="psola"``, is the package's own singer. espeak-ng
says each syllable, and Praat's pitch-synchronous overlap-add, through
praat-parselmouth, holds it at its note's pitch and makes it the note's
length. A syllable said in less time than its note is said again, slower,
down to 80 words a minute, and only the middle of its vowel is lengthened,
so that its consonants keep the length they were said with; a held
syllable's vowel is held through all its notes, gliding from each to the
next. A long note is
sung with a vibrato, 0.35 semitones each way at 5.5 Hz, setting in a
quarter of a second into it, and the notes on the meter's strong beats are
sung up to 2.3 dB louder, as abc2midi accents them for eCantorix. It sings
eCantorix's effects, ``"tremolo"``, ``"melt"`` and ``"flite"``, with the
package's own tremolo, reverberation and resampling. It needs
``espeak-ng`` and ``pip install 'music[singing]'``, and :func:`sing` says
which is missing.

``backend="ecantorix"`` sings the same score with the external
`eCantorix <https://github.com/ttm/ecantorix>`_ engine, the default until
the package had its own singer, kept as the reference. Run
:func:`setup_engine` to clone it, and again after updating the package, to
bring the clone to the new version's revision. It also needs ``git``,
``make``, ``perl``, ``espeak``, ``abc2midi`` (the ``abcmidi`` package) and
``sox`` on the system, and the Perl modules ``MIDI``, ``Math::FFT``,
``URI::Escape`` and ``Digest::SHA``. :func:`setup_engine` and :func:`sing`
say which are missing.

The examples ``singing_backends.py`` and ``singing_effects.py`` sing the
same songs, and the effects, with both. ``tools/compare_singing.py``
measures both backends' pitch, length and render time against the score;
``tools/compare_singing_timing.py`` renders timings and syllable shapes for
a level-matched listening review; and ``tools/score_singing_asr.py`` has
Whisper, with ``pip install faster-whisper``, count the words it hears in
each.

.. autosummary::
   :toctree: generated
   :nosignatures:

   sing
   setup_engine
   get_engine
   make_test_song

Commands
--------

The package has three commands, and each says what it takes with
``--help``:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Command
     - What it does
   * - ``music``
     - Prints the version, the package's addresses and how to cite it, as
       ``python -m music`` does. ``music mcp`` is ``music-mcp``, under the
       name that clients of the MCP Registry run. In releases after 2.5.0
   * - ``music check``
     - Says whether sound files are what was asked for, and measures them:
       :ref:`music-check`. In releases after 2.6.1
   * - ``music-sonify``
     - Turns a column of a CSV file into a melody, and prints the mapping
       it used: :doc:`recipes/sonification`. In releases after 2.3.2
   * - ``music-mcp``
     - Serves the synthesis to an AI agent as tools, with
       ``pip install 'music[mcp]'``: :doc:`agents`

Legacy
------

Synthesizer classes kept for backwards compatibility, and as material for
making more music.

.. autosummary::
   :toctree: generated
   :nosignatures:

   Being
   CanonicalSynth
   IteratorSynth

Deprecated names
----------------

Second names for routines that have better ones. Each still works, warns
with a ``DeprecationWarning`` naming its replacement, and will be removed
in a major release. Renamed parameters still take their old names the
same way: those renamed for their unit -- ``attack_ms`` and the rest of
``adsr``'s and ``adsr_stereo``'s, ``cross_fade``'s ``duration_ms`` and the
writers' ``fades_ms`` -- and those renamed to the names their siblings
give them -- ``adsr``'s ``duration``, ``note_with_two_vibratos``'
``max_pitch_dev``, ``secondary_max_pitch_dev`` and
``secondary_vibrato_waveform_table``, ``note_with_two_vibratos_glissando``'s
two vibrato tables, ``note_with_vibrato_seq_localization``'s
``vibratos_max_pitch_devs``, and the ``sonic_vector`` that
``convert_to_stereo`` and ``stretches`` take.

.. autosummary::
   :toctree: generated
   :nosignatures:

   mix2
   mix_with_offset_
   read_wav
