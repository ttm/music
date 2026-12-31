:og:description: The four stimuli of a 2020 EEG study of binaural beats, recomputed in Python from the paper: 7 and 40 Hz beats around 400 Hz, binaural and monaural, at one RMS, measured.
:og:title: A binaural beat and its monaural control: EEG stimuli in Python

A binaural beat and its monaural control
========================================

A binaural beat needs a control that beats without needing two ears. Hector
Orozco Perez, Guillaume Dumas and Alexandre Lehmann compared the two in
`Binaural Beats through the Auditory Pathway: From Brainstem to Connectivity
Patterns <https://doi.org/10.1523/ENEURO.0232-19.2020>`_ (eNeuro, 2020).
Their control adds the same two tones into one signal, sent to both ears.

This page computes their four stimuli from the paper, which describes them
in enough detail to do it, and measures the result. What the beats do to a
listener is the paper's subject and not this page's. The sounds also run in
`a notebook in Google Colab
<https://colab.research.google.com/github/ttm/music/blob/master/examples/recipes/beats_and_control.ipynb>`_,
with nothing to install.

What the paper states
---------------------

.. list-table::
   :header-rows: 1

   * - Condition
     - Left ear
     - Right ear
     - Beat
   * - Theta, binaural
     - 396.5 Hz
     - 403.5 Hz
     - 7 Hz
   * - Gamma, binaural
     - 380 Hz
     - 420 Hz
     - 40 Hz
   * - Either, monaural
     - half the sum of the two tones
     - the same
     - as above

The two tones start in the same phase. All four stimuli have the same RMS,
at 48,000 samples a second, and play for eight minutes at 70 dB SPL.

The four stimuli
----------------

``music.binaural_beats(400, 7)`` puts its two tones 3.5 Hz to each side of
400 Hz, the lower one on the left, both starting at zero. Its monaural
counterpart is half their sum. Each is then brought to one RMS.

*Headphones.* Two seconds of each: theta binaural, theta monaural, gamma
binaural, gamma monaural.

.. sound:: beats-four-conditions

   import music
   import numpy as np

   def condition(kind, beat, seconds, rms=0.1):
       """One of the four stimuli, as (2, samples), at the RMS given."""
       make = {"binaural": music.binaural_beats,
               "monaural": music.monaural_beats}[kind]
       with music.set_table_reading("linear"):
           stimulus = make(carrier_freq=400, beat_freq=beat,
                           duration=seconds)
       stimulus = np.broadcast_to(stimulus, (2, stimulus.shape[-1]))
       return stimulus * rms / np.sqrt(np.mean(stimulus ** 2))

   sound = np.concatenate(
       [condition(kind, beat, seconds=2)
        for beat in (7, 40) for kind in ("binaural", "monaural")], axis=1)

The paper does not say whether the stimuli rise and fall gradually. These do
not, so expect a click where one gives way to the next.

Measuring them
--------------

.. code-block:: python

   from music.mcp import measure

   rate = music.get_sample_rate()
   binaural = measure(condition("binaural", 7, seconds=8), rate)
   monaural = measure(condition("monaural", 7, seconds=8), rate)

   [ear["strongest_hz"] for ear in binaural["channels"]]    # [396.5, 403.5]
   binaural["channels"][0]["loudness_moves_hz"]             # None: steady
   monaural["channels"][0]["loudness_moves_hz"]             # 7.0
   binaural["rms_dbfs"], monaural["rms_dbfs"]               # (-20.0, -20.0)

As the paper says, the beat is nowhere in either channel of the binaural
stimulus, and is the envelope of the monaural one. At one RMS the monaural
stimulus peaks 3 dB higher, since its two tones meet in one channel. Leave
room for that when you set the level.

The files for the experiment
----------------------------

The four at 48,000 samples a second, in 24 bits. Eight seconds of each are
enough to check them; the experiment played eight minutes,
``write_conditions(8 * 60)``, which take 550 MB:

.. code-block:: python

   def write_conditions(seconds):
       with music.set_sample_rate(48000):
           for beat, name in ((7, "theta"), (40, "gamma")):
               for kind in ("binaural", "monaural"):
                   music.write_wav_stereo(condition(kind, beat, seconds),
                                          f"{kind}_{name}.wav", bit_depth=24,
                                          normalize=False)

   write_conditions(seconds=8)

What no file can carry is the level at the ear. The paper calibrated its
earphones to 70 dB SPL with a sound level meter and a coupler, and a
replication has to do the same with its own.

Citing it
---------

Cite the study for the design, and `the package
<https://github.com/ttm/music#citation>`__ if you compute the stimuli with
it. :doc:`binaural_beats` explains the two kinds of beat, and how to write a
session down so that another lab can render it. This page was made from the
published paper. Its mistakes are ours, and `an issue
<https://github.com/ttm/music/issues>`__ is the way to report one.
