:og:description: Every numbered equation of the MASS article, "Musical elements in the discrete-time representation of sound" (arXiv:1412.6853), what it states, and the routine of the Python package music that computes it.

The article's equations
=======================

`Musical elements in the discrete-time representation of sound
<https://arxiv.org/abs/1412.6853>`__, the article the package implements,
has 88 numbered equations and a table of intervals. These are all of them,
in its order: what each states, and the routine that computes it.

The numbers are the ones printed in arXiv's PDF. The labels are the ones in
the article's LaTeX source, which its PDF does not show. The docstrings, the
tests and the repository's records use the label, because it stays the same
when an equation is added or moved: a later draft, in `the MASS repository
<https://github.com/ttm/mass/tree/master/doc>`__, has the mixing of sounds,
30 here, as its 22. In the :doc:`api` a label is shown as its number, linked
to this page.

A dagger, †, marks what `DISCREPANCIES.md
<https://github.com/ttm/music/blob/master/DISCREPANCIES.md>`__ has an entry
on: mostly slips of the article's typesetting that the package corrects, and
a few places where the equation does something other than its text says.

Every equation is checked by a test that cites its label, except 73, which
leaves open the functions it is about. :doc:`fidelity` says what the tests
compare, and how to check one yourself.

2.1 Duration
------------

.. list-table::
   :header-rows: 1
   :widths: 9 24 37 30

   * - Number
     - Label
     - What it states
     - What computes it
   * - .. _eq-dur:

       1
     - ``eq:dur``
     - A sound of :math:`\Delta` seconds is :math:`\lfloor \Delta f_s \rfloor`
       samples
     - :func:`music.note`, as every routine that takes a duration

2.2 Loudness
------------

.. list-table::
   :header-rows: 1
   :widths: 9 24 37 30

   * - Number
     - Label
     - What it states
     - What computes it
   * - .. _eq-potencia:

       2
     - ``eq:potencia``
     - The power of a sound: the mean of its samples squared
     - :func:`music.amp_to_db`
   * - .. _eq-decibels:

       3
     - ``eq:decibels``
     - The change in level, in decibels, between two powers:
       :math:`10 \log_{10}` of their ratio
     - :func:`music.amp_to_db`
   * - .. _eq-ampVol:

       4
     - ``eq:ampVol``
     - Twice the amplitude is 6 dB more
     - :func:`music.db_to_amp`
   * - .. _eq-potVol:

       5
     - ``eq:potVol``
     - Twice the power, :math:`\sqrt 2` times the amplitude, is 3 dB more
     - :func:`music.db_to_amp`
   * - .. _eq-dobraVol:

       6
     - ``eq:dobraVol``
     - 10 dB more is :math:`\sqrt{10} \approx 3.16` times the amplitude
     - :func:`music.db_to_amp`
   * - .. _eq-ampDec:

       7
     - ``eq:ampDec``
     - The amplitude of a level: :math:`10^{V_{dB} / 20}`
     - :func:`music.db_to_amp`

2.3 Pitch
---------

.. list-table::
   :header-rows: 1
   :widths: 9 24 37 30

   * - Number
     - Label
     - What it states
     - What computes it
   * - .. _eq-periodicidade:

       8
     - ``eq:periodicidade``
     - A sound of frequency :math:`f` repeats every :math:`f_s / f` samples
     - :func:`music.note`

2.4 Timbre
----------

.. list-table::
   :header-rows: 1
   :widths: 9 24 37 30

   * - Number
     - Label
     - What it states
     - What computes it
   * - .. _eq-sampleandoFormaDeOnda:

       9
     - ``eq:sampleandoFormaDeOnda``
     - A sound from any one period, sampled and repeated
     - :func:`music.note`, given that period; from a recording,
       :func:`music.waveform_from_recording`
   * - .. _eq-sinusoid:

       10
     - ``eq:sinusoid``
     - The sine
     - :func:`music.waveform_table`
   * - .. _eq-sawTooth:

       11 †
     - ``eq:sawTooth``
     - The sawtooth
     - :func:`music.waveform_table`
   * - .. _eq-triangular:

       12
     - ``eq:triangular``
     - The triangle
     - :func:`music.waveform_table`
   * - .. _eq-square:

       13 †
     - ``eq:square``
     - The square wave
     - :func:`music.waveform_table`

2.5 Spectra of sampled sounds
-----------------------------

.. list-table::
   :header-rows: 1
   :widths: 9 24 37 30

   * - Number
     - Label
     - What it states
     - What computes it
   * - .. _eq-recomposicaoFourier:

       14
     - ``eq:recomposicaoFourier``
     - A sound as the sum of its Fourier coefficients
     - :func:`music.noise`
   * - .. _eq-moduloEfase:

       15
     - ``eq:moduloEfase``
     - That sum for real samples, by magnitude and phase
     - Nothing: a step towards 21
   * - .. _eq-coefsPareados:

       16 †
     - ``eq:coefsPareados``
     - How many of the coefficients come in pairs
     - Nothing: a step towards 21
   * - .. _eq-equivalenciasFreqs:

       17
     - ``eq:equivalenciasFreqs``
     - A pair's frequencies mirror each other
     - Nothing: a step towards 21
   * - .. _eq-equavalenciasTermos:

       18
     - ``eq:equavalenciasTermos``
     - A pair's real parts are equal and its imaginary parts opposite
     - :func:`music.noise`
   * - .. _eq-equivalenciasModulos:

       19
     - ``eq:equivalenciasModulos``
     - A pair's magnitudes are equal
     - Nothing: a step towards 21
   * - .. _eq-equivalenciasFases:

       20
     - ``eq:equivalenciasFases``
     - A pair's phases are opposite
     - Nothing: a step towards 21
   * - .. _eq-reconsCompleta:

       21 †
     - ``eq:reconsCompleta``
     - A sound from the magnitudes and phases of its pairs
     - :func:`music.noise`

2.6 The basic note
------------------

.. list-table::
   :header-rows: 1
   :widths: 9 24 37 30

   * - Number
     - Label
     - What it states
     - What computes it
   * - .. _eq-notaBasica:

       22
     - ``eq:notaBasica``
     - A note: one period repeated for as long as it lasts
     - :func:`music.note`
   * - .. _eq-periodoUnico:

       23
     - ``eq:periodoUnico``
     - That period, of whatever waveform
     - :func:`music.note`
   * - .. _eq-notaBasicaTimbre:

       24
     - ``eq:notaBasicaTimbre``
     - The note made of that waveform
     - :func:`music.note`

2.7 Spatialization: localization and reverberation
--------------------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 9 24 37 30

   * - Number
     - Label
     - What it states
     - What computes it
   * - .. _eq-distOuvidos:

       25
     - ``eq:distOuvidos``
     - The distance from a source to each ear
     - :func:`music.localize` and :func:`music.localize_linear`
   * - .. _eq-dti:

       26
     - ``eq:dti``
     - The interaural time difference it makes, in seconds
     - :func:`music.localize`, :func:`music.localize_linear` and
       :func:`music.localize2`
   * - .. _eq-dii:

       27
     - ``eq:dii``
     - The interaural intensity difference it makes, in decibels
     - :func:`music.localize`, :func:`music.localize_linear` and
       :func:`music.localize2`
   * - .. _eq-locImpl:

       28
     - ``eq:locImpl``
     - The two applied: the farther ear hears the sound later and quieter
     - :func:`music.localize`
   * - .. _eq-angulo:

       29
     - ``eq:angulo``
     - The angle of a source at :math:`(x, y)`
     - :func:`music.localize`

2.8 Musical usages
------------------

.. list-table::
   :header-rows: 1
   :widths: 9 24 37 30

   * - Number
     - Label
     - What it states
     - What computes it
   * - .. _eq-mixagem:

       30
     - ``eq:mixagem``
     - Mixing: sounds added sample by sample
     - :func:`music.mix`, :func:`music.mix_stereo`, :func:`music.mix_many`,
       :func:`music.mix_with_offset` and :func:`music.mix_many_with_offsets`
   * - .. _eq-concatenacao:

       31 †
     - ``eq:concatenacao``
     - Concatenation: one sound after another
     - :func:`music.horizontal_stack`

3.1 Lookup table
----------------

.. list-table::
   :header-rows: 1
   :widths: 9 24 37 30

   * - Number
     - Label
     - What it states
     - What computes it
   * - .. _eq-lut:

       32
     - ``eq:lut``
     - A note read off a table of its waveform, at the steps its frequency sets
     - :func:`music.note`

3.2 Incremental variations of frequency and intensity
-----------------------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 9 24 37 30

   * - Number
     - Label
     - What it states
     - What computes it
   * - .. _eq-freqLinear:

       33
     - ``eq:freqLinear``
     - A frequency moving linearly from one value to another
     - :func:`music.note_with_glissando`
   * - .. _eq-indiceLinear:

       34
     - ``eq:indiceLinear``
     - The place in the table its steps add up to
     - :func:`music.note_with_glissando`
   * - .. _eq-serieAmostralLin:

       35
     - ``eq:serieAmostralLin``
     - The samples read there
     - :func:`music.note_with_glissando`
   * - .. _eq-freqExponencial:

       36
     - ``eq:freqExponencial``
     - A frequency moving exponentially, which is linearly in pitch
     - :func:`music.note_with_glissando` and the notes that add vibratos to
       one: :func:`music.note_with_glissando_vibrato`,
       :func:`music.note_with_two_vibratos_glissando`,
       :func:`music.note_with_vibratos_glissandos` and
       :func:`music.note_with_vibrato_seq_localization`
   * - .. _eq-indiceExponencial:

       37
     - ``eq:indiceExponencial``
     - The place in the table its steps add up to
     - :func:`music.note_with_glissando`
   * - .. _eq-serieAmostralLog:

       38
     - ``eq:serieAmostralLog``
     - The samples read there
     - :func:`music.note_with_glissando`
   * - .. _eq-seqAmp:

       39
     - ``eq:seqAmp``
     - An amplitude moving exponentially, sooner or later as :math:`\alpha`
       says
     - :func:`music.loud`
   * - .. _eq-transAmp:

       40
     - ``eq:transAmp``
     - That transition applied to a sound
     - :func:`music.loud`
   * - .. _eq-seqAmpDB:

       41
     - ``eq:seqAmpDB``
     - The same, by the change in decibels
     - :func:`music.loud`, :func:`music.louds` and :func:`music.fade`
   * - .. _eq-seqAmpLin:

       42
     - ``eq:seqAmpLin``
     - An amplitude moving linearly
     - :func:`music.loud`, :func:`music.louds` and :func:`music.fade`

3.3 Application of digital filters
----------------------------------

.. list-table::
   :header-rows: 1
   :widths: 9 24 37 30

   * - Number
     - Label
     - What it states
     - What computes it
   * - .. _eq-conv:

       43
     - ``eq:conv``
     - Convolution with an impulse response
     - :func:`music.fir`, and :func:`music.localize_hrtf` for each ear
   * - .. _eq-diferencas:

       44
     - ``eq:diferencas``
     - The recurrence that applies an IIR filter
     - :func:`music.iir`
   * - .. _eq-passa-baixas:

       45 †
     - ``eq:passa-baixas``
     - The coefficients of a low-pass filter
     - :func:`music.low_pass`
   * - .. _eq-passa-altas:

       46 †
     - ``eq:passa-altas``
     - The coefficients of a high-pass filter
     - :func:`music.high_pass`
   * - .. _eq-varAux:

       47
     - ``eq:varAux``
     - What the next two need, from their centre and bandwidth
     - :func:`music.band_pass` and :func:`music.band_reject`
   * - .. _eq-passa-banda:

       48 †
     - ``eq:passa-banda``
     - The coefficients of a band-pass filter
     - :func:`music.band_pass`
   * - .. _eq-rejeita-banda:

       49 †
     - ``eq:rejeita-banda``
     - The coefficients of a band-reject filter
     - :func:`music.band_reject`

3.4 Noise
---------

.. list-table::
   :header-rows: 1
   :widths: 9 24 37 30

   * - Number
     - Label
     - What it states
     - What computes it
   * - .. _eq-branco:

       50 †
     - ``eq:branco``
     - White noise: equal magnitudes and random phases, at the frequency of
       each coefficient
     - :func:`music.noise`; the frequencies, :func:`music.localize2` too
   * - .. _eq-rosa:

       51 †
     - ``eq:rosa``
     - Pink noise, 3 dB less each octave up
     - :func:`music.noise`
   * - .. _eq-marrom:

       52
     - ``eq:marrom``
     - Brown noise, 6 dB less
     - :func:`music.noise`
   * - .. _eq-azul:

       53
     - ``eq:azul``
     - Blue noise, 3 dB more
     - :func:`music.noise`
   * - .. _eq-violeta:

       54
     - ``eq:violeta``
     - Violet noise, 6 dB more
     - :func:`music.noise`
   * - .. _eq-preto:

       55
     - ``eq:preto``
     - Black noise, more than 6 dB less
     - :func:`music.noise`

3.5 Tremolo and vibrato, AM and FM
----------------------------------

.. list-table::
   :header-rows: 1
   :widths: 9 24 37 30

   * - Number
     - Label
     - What it states
     - What computes it
   * - .. _eq-vbrGamma:

       56
     - ``eq:vbrGamma``
     - The place in the vibrato's own table
     - :func:`music.note_with_vibrato`
   * - .. _eq-vbrAux:

       57
     - ``eq:vbrAux``
     - The oscillation read there
     - :func:`music.note_with_vibrato`
   * - .. _eq-vbrF:

       58
     - ``eq:vbrF``
     - The frequency it makes, up to :math:`\nu` semitones to each side
     - :func:`music.note_with_vibrato` and the notes with more than one, or a
       glissando too: :func:`music.note_with_two_vibratos`,
       :func:`music.note_with_glissando_vibrato`,
       :func:`music.note_with_two_vibratos_glissando`,
       :func:`music.note_with_vibratos_glissandos` and
       :func:`music.note_with_vibrato_seq_localization`
   * - .. _eq-vbrGamma2:

       59
     - ``eq:vbrGamma2``
     - The place in the note's table its steps add up to
     - :func:`music.note_with_vibrato`
   * - .. _eq-vbrT:

       60
     - ``eq:vbrT``
     - The note with a vibrato: the samples read there
     - :func:`music.note_with_vibrato`
   * - .. _eq-trA:

       61
     - ``eq:trA``
     - The amplitude of a tremolo, up to :math:`V_{dB}` decibels to each side
     - :func:`music.tremolo` and :func:`music.tremolos`
   * - .. _eq-trT:

       62
     - ``eq:trT``
     - The tremolo applied to a sound
     - :func:`music.tremolo`
   * - .. _eq-fmEsp:

       63 †
     - ``eq:fmEsp``
     - The spectrum of FM: sidebands at multiples of the modulator's frequency
       from the carrier's
     - :func:`music.note_with_fm`
   * - .. _eq-Bessel:

       64
     - ``eq:Bessel``
     - The Bessel functions that give their amplitudes
     - :func:`music.note_with_fm`
   * - .. _eq-specAM:

       65 †
     - ``eq:specAM``
     - The spectrum of AM: a sideband to each side of the carrier
     - :func:`music.am`
   * - .. _eq-fmGammaAux:

       66
     - ``eq:fmGammaAux``
     - The place in the modulator's table
     - :func:`music.note_with_fm`
   * - .. _eq-fmAux:

       67
     - ``eq:fmAux``
     - The oscillation read there
     - :func:`music.note_with_fm`
   * - .. _eq-fmF:

       68
     - ``eq:fmF``
     - The frequency it makes, up to :math:`\mu` hertz to each side
     - :func:`music.note_with_fm`
   * - .. _eq-fmGamma:

       69
     - ``eq:fmGamma``
     - The place in the carrier's table its steps add up to
     - :func:`music.note_with_fm`
   * - .. _eq-fmT:

       70
     - ``eq:fmT``
     - The note with FM: the samples read there
     - :func:`music.note_with_fm`
   * - .. _eq-amA:

       71
     - ``eq:amA``
     - The amplitude of AM: :math:`1 + \alpha t'_i`
     - :func:`music.am`
   * - .. _eq-amT:

       72
     - ``eq:amT``
     - AM applied to a sound
     - :func:`music.am`

3.6 Musical usages
------------------

.. list-table::
   :header-rows: 1
   :widths: 9 24 37 30

   * - Number
     - Label
     - What it states
     - What computes it
   * - .. _eq-vinculos:

       73
     - ``eq:vinculos``
     - The vibrato and the tremolo of a note as functions of its frequency,
       which are left open
     - :class:`music.Bonds` takes the functions
   * - .. _eq-fDoppler:

       74
     - ``eq:fDoppler``
     - The frequency heard while the source or the listener moves
     - :func:`music.note_with_doppler` and
       :func:`music.note_with_vibrato_seq_localization`
   * - .. _eq-p1rev:

       75 †
     - ``eq:p1rev``
     - The first period of a reverberation: separate returns, more and more
       likely
     - :func:`music.reverb`
   * - .. _eq-p2rev:

       76
     - ``eq:p2rev``
     - The second: noise
     - :func:`music.reverb`
   * - .. _eq-rev:

       77 †
     - ``eq:rev``
     - The one after the other, fading across both
     - :func:`music.reverb`
   * - .. _eq-adsr:

       78 †
     - ``eq:adsr``
     - The ADSR envelope, exponential or linear
     - :func:`music.adsr`
   * - .. _eq-adsrApl:

       79
     - ``eq:adsrApl``
     - The envelope applied to a sound
     - :func:`music.adsr`

4.1 Tuning, intervals, scales and chords
----------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 9 24 37 30

   * - Number
     - Label
     - What it states
     - What computes it
   * - .. _eq-micro:

       80
     - ``eq:micro``
     - A pitch as steps of an octave divided in :math:`\eta`, and as steps of
       another division
     - :func:`music.pitch_to_freq`, :func:`music.midi_to_hz`,
       :func:`music.hz_to_midi` and :func:`music.midi_to_hz_interval`, with
       :math:`\eta = 12`
   * - .. _eq-intervalos:

       Table 1
     - ``eq:intervalos``
     - The intervals: their names, how wide they are and how consonant
     - :func:`music.interval`
   * - .. _eq-escSim:

       81
     - ``eq:escSim``
     - The five symmetric scales, from the chromatic to the tritones
     - :func:`music.scale`
   * - .. _eq-escalas:

       82
     - ``eq:escalas``
     - The seven diatonic scales, or modes
     - :func:`music.scale`
   * - .. _eq-relacaoDia:

       83
     - ``eq:relacaoDia``
     - The seven from one pattern of steps, rotated
     - :func:`music.mode_by_rotation`
   * - .. _eq-escalasMenores:

       84
     - ``eq:escalasMenores``
     - The three minor scales
     - :func:`music.scale`
   * - .. _eq-serieHarmonica:

       85 †
     - ``eq:serieHarmonica``
     - The first twenty partials of the harmonic series, in semitones
     - :func:`music.harmonic_series`
   * - .. _eq-triades:

       86
     - ``eq:triades``
     - The four triads
     - :func:`music.chord`

4.4 Rhythm
----------

.. list-table::
   :header-rows: 1
   :widths: 9 24 37 30

   * - Number
     - Label
     - What it states
     - What computes it
   * - .. _eq-rhythmicUnit:

       87
     - ``eq:rhythmicUnit``
     - A unit of rhythm, by its level and its place in it
     - :func:`music.rhythm_to_durations`

4.7 Cyclic structures
---------------------

.. list-table::
   :header-rows: 1
   :widths: 9 24 37 30

   * - Number
     - Label
     - What it states
     - What computes it
   * - .. _eq-groups:

       88
     - ``eq:groups``
     - What makes a set of permutations a group
     - :class:`music.InterestingPermutations`
