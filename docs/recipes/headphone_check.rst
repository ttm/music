:og:description: The Huggins pitch and anti-phase headphone checks for online listening experiments: a script for jsPsych that computes its sounds in the browser, the same stimuli in Python, and measurements beside the published files.
:og:title: Headphone check for online experiments, for jsPsych and in Python

A headphone check for online experiments
========================================

An experiment run in a browser cannot see whether its listeners wear
headphones. Alice Milne and colleagues published a check for it, `An online
headphone screening test based on dichotic pitch
<https://doi.org/10.3758/s13428-020-01514-0>`_ (Behavior Research Methods,
2021), and compared it with an earlier one by `Kevin Woods and colleagues
<https://doi.org/10.3758/s13414-017-1361-2>`_ (2017). Each trial of either
plays three sounds and asks which one is different.

This page computes both, so that you can draw as many new trials as you
need, and measures the result beside the published files. `Take either check
in your browser <https://ttm.github.io/music/headphone-check/>`__, or
:ref:`put it in your jsPsych experiment <headphone-check-jspsych>`. How well
they work is for the papers to say. The sounds also run in `a notebook in
Google Colab
<https://colab.research.google.com/github/ttm/music/blob/master/examples/recipes/headphone_check.ipynb>`_,
with nothing to install.

A trial of Huggins pitch
------------------------

*Headphones.* Three bursts of white noise, a second each, with pauses
between them. In two of the bursts both ears get the same noise. In the
target, here the second, the right ear gets it with its phase turned by 180°
in a narrow band around 600 Hz, 6 % to each side. Neither ear alone gets anything but noise.
Between the two, the paper reports, listeners hear a faint tone.

.. sound:: headphone-huggins

   import music
   import numpy as np

   rate = music.get_sample_rate()
   pause = np.zeros((2, rate))

   def huggins_trial(target, seed, center=600, width=0.06):
       """Three intervals of noise; the target one, 1, 2 or 3, has the
       phase of its right channel turned over in the band."""
       rng = np.random.default_rng(seed)
       intervals = []
       for interval in (1, 2, 3):
           left = right = rng.standard_normal(rate)
           if interval == target:
               spectrum = np.fft.rfft(left)
               hertz = np.arange(len(spectrum))    # one second: 1 Hz a bin
               spectrum[np.abs(hertz - center) <= width * center] *= -1
               right = np.fft.irfft(spectrum, rate)
           intervals += [np.stack([left, right]), pause]
       trial = np.concatenate(intervals[:-1], axis=1)
       return 0.99 * trial / np.abs(trial).max()

   sound = huggins_trial(target=2, seed=1)

The paper does not give the length of the pause: it is one second in the
published files.

Measuring the band
------------------

Where the two channels have opposite phases, their spectra say so. This
reads the edges of the band from any trial, computed or downloaded:

.. code-block:: python

   def inverted_band(trial, target):
       """The lowest and highest hertz at which the target's channels are
       opposed."""
       start = 2 * (target - 1) * rate
       left, right = np.fft.rfft(trial[:, start:start + rate])
       opposed = np.flatnonzero((left * right.conj()).real < 0)
       return opposed[0], opposed[-1]

   inverted_band(huggins_trial(target=2, seed=1), target=2)    # (564, 636)

That is 600 Hz and 6 % to each side, as the paper has it. In the 18 trials
that `the authors publish
<https://github.com/ChaitLabUCL/HeadphoneCheck_Test/tree/master/stimuli_HugginsPitch>`_,
the band goes from 563 to 635 Hz: as wide, and 1 Hz lower. To have theirs
exactly, give ``center=599, width=36 / 599``. Everything else measured the
same: 44,100 samples a second, one-second intervals, identical channels
outside the target.

One of the 18, ``HugginsPitch_set4_3.flac``, plays with ffmpeg and on macOS,
and stops the FLAC reference decoder and Python's ``soundfile`` with an
error, as of 30 December 2026. If your experiment reads the files with
Python, draw that trial again.

A trial of the anti-phase check
-------------------------------

*Headphones.* Three 200 Hz tones, one second each, with 100 ms ramps. One
is the standard. One, the target, is 6 dB quieter. The last, the foil, is as
strong as the standard, and has opposite signs in the two ears: loudspeakers
let the two cancel in the air, and headphones do not.

.. sound:: headphone-antiphase

   import music
   import numpy as np

   rate = music.get_sample_rate()

   def antiphase_trial(order):
       """Three tones in the order given: S is the standard, T the quieter
       target, F the foil."""
       with music.set_table_reading("linear"):
           tone = music.note(200, duration=1,
                             waveform_table=music.waveform_table("sine"))
       ramp = np.sin(np.linspace(0, np.pi / 2, rate // 10)) ** 2
       tone[:len(ramp)] *= ramp
       tone[-len(ramp):] *= ramp[::-1]
       ears = {"S": (1, 1), "T": (10 ** (-6 / 20),) * 2, "F": (1, -1)}
       gap = np.zeros((2, rate // 2))
       parts = [part for name in order
                for part in (np.outer(ears[name], tone), gap)]
       return 0.99 * np.concatenate(parts[:-1], axis=1)

   sound = antiphase_trial("SFT")

Measured in `the published files
<https://github.com/ChaitLabUCL/HeadphoneCheck_Test/tree/master/stimuli_AntiPhase>`_,
the pause is half a second, the target is 6.00 dB down, and the foil's right
channel is its left one with the sign changed, to within 1 % of the peak.
Here the change of sign is exact.

A set of trials
---------------

Milne et al. drew six trials for each listener from a pool of twelve, with
the target as often in each place. This writes such a pool, each file named for
its answer:

.. code-block:: python

   for trial in range(12):
       target = 1 + trial % 3
       music.write_wav_stereo(huggins_trial(target, seed=trial),
                              f"huggins_{trial + 1:02d}_{target}.wav",
                              normalize=False)

``normalize=False`` keeps the levels as computed. Send lossless files: a
lossy codec may treat the two channels together, and the difference between
them is the whole stimulus.

The :doc:`../sound_checker` reads a whole set of such files in the browser, and
says which band the two ears differ in.

.. _headphone-check-jspsych:

In a jsPsych experiment
-----------------------

`jsPsych <https://www.jspsych.org>`_ is a JavaScript library for experiments
that run in a browser. `headphone-check.js
<https://ttm.github.io/music/headphone-check/headphone-check.js>`_ gives it
both checks, and computes every sound in the participant's browser: there are
no files to host, no codec between the two ears, and new noise for each
participant. Save it beside your experiment, and load it after jsPsych 8 and
three of its plugins:

.. code-block:: html

   <script src="https://unpkg.com/jspsych@8"></script>
   <script src="https://unpkg.com/@jspsych/plugin-html-button-response@2"></script>
   <script src="https://unpkg.com/@jspsych/plugin-audio-button-response@2"></script>
   <script src="https://unpkg.com/@jspsych/plugin-call-function@2"></script>
   <link rel="stylesheet" href="https://unpkg.com/jspsych@8/css/jspsych.css">
   <script src="headphone-check.js"></script>
   <script>
     const jsPsych = initJsPsych();
     const check = headphoneCheck.createTimeline(jsPsych);
     const task = {
       timeline: [ /* your trials */ ],
       conditional_function: () => headphoneCheck.passed(jsPsych),
     };
     jsPsych.run([check, task]);
   </script>

The participant sets the volume, hears an example, and answers six trials
with no feedback, two with the target in each place. ``createTimeline`` takes
these options:

``screen``
    ``"huggins"``, the default, or ``"antiphase"``.
``trials``
    6, as in both papers.
``pass_mark``
    The trials that must be right: all 6 for Huggins pitch, which Milne et al.
    recommend, and 5 for the anti-phase check, as in Woods et al. With another
    number of trials the mark is yours to choose, and to justify.
``text``
    Words to use instead, for another language say. Those it has are in
    ``headphoneCheck.TEXT``.

Each trial's row in the data has ``target``, ``answer`` and ``correct``. For
the noises it also has the ``seed`` and the ``sample_rate``, from which
``headphoneCheck.hugginsTrial({target, seed, sampleRate})`` computes again
what that participant was played. The last row, whose ``part`` is
``"result"``, has ``correct_trials`` and ``passed``. Which of your
participants to leave out is for you to decide: to keep everyone and only
record the result, leave out the ``conditional_function``.

As in Milne et al., the example's target is there on any device, a real tone
in the noise or a quieter tone, and who does not hear it ends the check there.
The paper gives no level for that tone: here it is 15 dB below the noise.
Noises and full-strength tones have an RMS 14 dB below full scale. The
browser cannot know how loud that is at the ear, nor can the script.

The trials are the ones above. This package's tests run the script and compare
its samples with those of the Python functions on this page, and the sounds
that Chrome played were compared with them too, on 31 December 2026: the two
were within two steps of 16 bits.

Citing it
---------

Cite Milne et al. for the Huggins pitch check, Woods et al. for the
anti-phase one, and `the package <https://github.com/ttm/music#citation>`__
if you compute the trials with it. The authors' `own code and files
<https://github.com/ChaitLabUCL/HeadphoneCheck_Test>`_ run the whole test in
a browser. This page was made from the published papers and files. Its
mistakes are ours, and `an issue
<https://github.com/ttm/music/issues>`__ is the way to report one.
