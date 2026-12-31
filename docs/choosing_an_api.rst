:og:description: Which routine of music, a Python package for sound synthesis, to start with for each task: a note, a band-limited tone, noise, a stimulus, a melody or a sound placed in space.

Choosing the smallest API
=========================

Every public name is importable from ``music`` itself, which is a long
list, and most of it is variations. Start with the few routines below,
and reach for the specialized ones when a piece or an experiment needs
them. The recipes, in the menu, take several of these tasks from the first
line to a sound that has been measured.

.. list-table::
   :header-rows: 1
   :widths: 26 32 42

   * - Task
     - Start here
     - What to know
   * - Render a note
     - :func:`music.note`
     - The wavetable read as MASS reads it, sample for sample. Anything
       richer than a sine folds its partials above the Nyquist frequency
       back into the band, more the higher the note.
   * - Render a tone more exact than a 16-bit file
     - :func:`music.set_table_reading`
     - ``"linear"`` reads every table between its entries, in every routine
       that reads one, for a script or for one ``with`` block. The default
       is MASS's reading, the entry before.
   * - Render a rich waveform at a high pitch
     - :func:`music.bandlimited_note`
     - The table with the partials the pitch cannot hold taken out, read
       with interpolation; a sine by default. For a pitch that holds
       still: a glissando or FM makes partials of its own.
   * - Play notes with a recording's timbre
     - :func:`music.waveform_from_recording`
     - One period of the sound, as the harmonics that come closest to it:
       a table for any routine that reads one. How the note begins and
       fades is left to an envelope. See :doc:`recipes/recorded_waveforms`.
   * - Join notes without clicks
     - :func:`music.adsr`
     - Shape each note before joining them: a note ends wherever its
       phase lands, and a bare join steps. A hard gate makes broadband
       energy of its own, whatever the carrier.
   * - Move a pitch
     - :func:`music.note_with_vibrato`,
       :func:`music.note_with_glissando`, :func:`music.note_with_fm`
     - The frequency changes at every sample, inside the table's lookup.
       :doc:`recipes/test_signals` has the pitch at each sample as well.
   * - Render noise
     - :func:`music.noise`
     - A colour by name, or its slope in decibels per octave. ``seed``
       draws the same noise again.
   * - Filter a sound
     - :func:`music.low_pass` and its siblings, then :func:`music.iir`
     - Cutoffs are fractions of the sample rate, which
       :func:`music.fraction_of` makes of hertz. :func:`music.fir` applies
       a response you give, and :func:`music.reverb` a room.
   * - Place a sound in space
     - :func:`music.localize`, :func:`music.localize_linear`
     - The time and level differences between two ears, from geometry: left
       and right only. For height, and front against back,
       :func:`music.localize_hrtf` applies ears that were measured. See
       :doc:`recipes/spatial_audio`.
   * - Turn data into sound
     - :func:`music.pitch_to_freq`
     - Map a value to semitones rather than to hertz, so that equal
       differences are equal intervals wherever they fall.
       :doc:`recipes/sonification` does, and gives the command,
       ``music-sonify``, that does it to a column of a CSV file.
       ``examples/sonification.py`` plays a temperature record three
       ways, and :doc:`listen` plays the first.
   * - Name a scale, a chord or an interval
     - :func:`music.scale`, :func:`music.chord`, :func:`music.interval`
     - In semitones from a tonic of zero, which :func:`music.pitch_to_freq`
       turns into hertz.
   * - Ring changes, or permute anything
     - :class:`music.PlainChanges`, :class:`music.Peals`
     - ``act`` permutes any list: pitches, durations, places. Needs
       ``pip install 'music[structures]'``. See
       :doc:`recipes/change_ringing`.
   * - Hold a tuning as a drone, or a bed for what follows
     - :func:`music.tuning_ambience`
     - Every frequency at once, each from several detuned voices that
       swell on their own, over a noise. :func:`music.bell_tuning` and
       :func:`music.pitch_to_freq` give it a tuning.
   * - Place notes in time
     - :class:`music.Sequencer`
     - Notes at start times, overlapping as they will, rather than
       stacked end to end by hand.
   * - Render a named sensory-stimulation technique
     - :mod:`music.stimulation`
     - Binaural, monaural and isochronic beats, amplitude and frequency
       modulation, modulated noise and spatial motion, each tested for
       the property that defines it. None is a claim about what it does
       to a listener.
   * - Describe a stimulus for another tool, or render one it described
     - :func:`music.stimulation.sstim.to_sstim_graph`,
       :func:`~music.stimulation.sstim.render_sstim`
     - SSTIM 0.21.0 descriptions, with ``pip install 'music[sstim]'``;
       what SSTIM has no term for is given, never guessed.
   * - Run a phase-structured stimulation protocol
     - :class:`music.StimulationSession`
     - Phases in order, crossfaded rather than cut, lasting exactly the
       sum of their durations, each with the parameters it was given.
   * - Sing a lyric
     - :func:`music.sing`
     - Needs espeak-ng and ``pip install 'music[singing]'``. The words
       do not always come through clearly.
   * - Read or write files
     - :func:`music.read_audio`, :func:`music.write_audio`
     - Writers normalize levels unless given ``normalize=False``; preserve
       mix relationships by writing once, or by not normalizing. Ask
       ``read_audio`` for a file's rate with ``return_sample_rate=True``.
   * - Measure what was rendered
     - ``music.mcp.measure``
     - The level, each channel's strongest frequency, and how fast and how
       deeply its loudness moves. It needs no extra, and :doc:`agents`
       describes it.

Changing pitch, nonlinear effects and hard gates
------------------------------------------------

Use :func:`music.render_oversampled` with existing generators when
sample-rate conversion is part of the synthesis itself. It is opt-in and
requires ``pip install 'music[antialias]'``. This protects more general
modulated output than a static harmonic table, with increased memory and
rendering cost: 2x already removes FM's folding, while a hard gate or a
waveshaper needs a higher factor or ramps. For a rich wave whose pitch
moves, the mipmapped tables in ``music.core.synths.mipmap`` fold less
than 1e-8 of its energy, at a fixed cost per sample. :doc:`bandlimited_synthesis`
explains measurement and limits.

Machine-readable stimulus exchange
----------------------------------

The optional ``music.stimulation.sstim`` module writes the seven stimuli,
and sessions of them, as SSTIM 0.21.0 descriptions and renders them back;
it also renders a description another tool wrote, from SSTIM's terms and
what they cannot say. It is a separate module, rather than new names in
the flat API. See :doc:`sstim` for examples and validation.

Legacy classes
--------------

``music.legacy`` remains available for old code. Prefer functions in
``music.core`` and the focused ``music.stimulation`` package in
new projects.

Spectral accuracy
-----------------

``music.note`` reads its table exactly as MASS does, and is the one to
use when comparing results with the article or its reference code. A table
is read at the floor of each position, whose steps leave a sine's error
79 dB below it; where that is not enough, ``set_table_reading("linear")``
interpolates, and leaves it 165 dB below. What folds is another matter,
and the same either way.
``music.bandlimited_note`` is a separate decision: it filters a periodic
waveform's spectrum for the requested **fixed pitch**, then reads it
with linear interpolation. Near the Nyquist frequency a square or a
sawtooth approaches a sine, because only its lowest harmonics survive;
at a low pitch many more fit, so the table is filtered again for each
pitch, and cached.

This filters the *source waveform*. It does not prevent aliasing after
nonlinear effects, sampling-rate conversion, frequency modulation, or
isochronic gate discontinuities. Gibbs overshoot near sharp edges can
exceed full scale; apply gain/headroom before exporting. An optional
``rolloff_hz`` tapers harmonics below Nyquist instead of turning them
off abruptly as the pitch changes.

Measurements
------------

Run these without proprietary datasets or external service accounts:

.. code-block:: console

   python tools/benchmark_spectral_aliasing.py --json aliasing.json
   python tools/compare_stimulation_renderers.py --json stimulation.json

The first measures off-harmonic FFT energy and warmed render latency
against the MASS LUT. It uses coherent integer-frequency test tones,
not an inference from an arbitrary FFT peak. The second checks four
SSTIM-named stimulus techniques against independently written analytic
NumPy equations. The resulting JSON contains technique IRIs for
traceability, but is **not** an SSTIM RDF conformance claim.

For singing comparisons:

.. code-block:: console

   python tools/compare_singing.py --out singing-comparison
   python tools/prepare_singing_listening.py singing-comparison listening

Give the reviewer only ``listening/reviewer``. The backend key remains
in ``listening/organizer``. This prepares listening trials; it does
not supply listener observations, preference results, or intelligibility
measurements by itself.
