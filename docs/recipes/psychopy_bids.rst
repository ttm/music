:og:description: Auditory stimuli for a PsychoPy experiment with music, in Python: beats at one rate by three mechanisms, each written with its SSTIM description, and the events table and sidecar a BIDS dataset keeps them in.

Auditory stimuli for PsychoPy and BIDS
======================================

An experiment needs its stimuli as files, a record of what each file is,
and a table of when each was presented. This page writes all three for a
small design: a 10 Hz beat made three ways, binaural, monaural and
isochronic. The nominal rate is the same and the mechanism is not, which
is the difference a description of the stimulus must keep and a label
such as "10 Hz beat" loses.

Every sound on this page plays in `a notebook in Google Colab
<https://colab.research.google.com/github/ttm/music/blob/master/examples/recipes/psychopy_bids.ipynb>`_,
with nothing to install.

The three, one after another
----------------------------

Binaural first, over headphones: 195 Hz in the left ear and 205 Hz in
the right. Then the two tones mixed in both ears, and then one tone
switched on and off ten times a second.

.. sound:: bids-three-beats

   import music

   session = music.StimulationSession()
   session.add(music.binaural_beats, duration=4, carrier_freq=200,
               beat_freq=10)
   session.add(music.monaural_beats, duration=4, ramp=0.5,
               carrier_freq=200, beat_freq=10)
   session.add(music.isochronic_tones, duration=4, ramp=0.5,
               carrier_freq=200, pulse_rate=10, ramp_duration=0.005)
   sound = session.render()

The stimulus files
------------------

BIDS keeps stimuli in a ``stimuli`` folder at the dataset's root. Each
is written as rendered, ``normalize=False``, in 24 bits, so no file is
scaled to fit and every sample is the one computed:

.. code-block:: python

   from pathlib import Path

   import music

   RATE = 48000
   STIMULI = {
       "binaural": (music.binaural_beats,
                    dict(carrier_freq=200, beat_freq=10)),
       "monaural": (music.monaural_beats,
                    dict(carrier_freq=200, beat_freq=10)),
       "isochronic": (music.isochronic_tones,
                      dict(carrier_freq=200, pulse_rate=10,
                           ramp_duration=0.005)),
   }

   folder = Path("dataset/stimuli/beats")
   folder.mkdir(parents=True, exist_ok=True)
   for name, (stimulus, parameters) in STIMULI.items():
       sound = stimulus(duration=6, sample_rate=RATE, **parameters)
       music.write_audio(sound, filename=str(folder / f"{name}.wav"),
                         sample_rate=RATE, bit_depth=24, normalize=False)

They peak alike and are not alike in loudness: the binaural beat's RMS
is 0.71 in each ear, the monaural one's 0.50 and the isochronic one's
0.46. Whether to match them, and to what, is the design's to decide, and
the level at the ear is a measurement of your headphones, not a property
of the files.

What each file is
-----------------

With ``pip install 'music[sstim]'``, each file gets its SSTIM
description beside it: the generator, every parameter, the channels and
what each carries. Name the resources under an IRI of your own; the
``example.org`` one here is for trying things out.

.. code-block:: python

   from music.stimulation.sstim import render_sstim, to_sstim_graph

   for name, (stimulus, parameters) in STIMULI.items():
       description = to_sstim_graph(
           stimulus, duration=6, sample_rate=RATE,
           base=f"https://example.org/my-lab/beats/{name}/", **parameters)
       description.serialize(str(folder / f"{name}.ttl"), format="turtle")

A description renders the same samples it was written from, so a file
can be checked against it, or made again where it was lost:

.. code-block:: python

   import numpy as np
   from music.stimulation.sstim import render_sstim

   for name, (stimulus, parameters) in STIMULI.items():
       again = render_sstim(str(folder / f"{name}.ttl"))
       assert np.array_equal(
           again, stimulus(duration=6, sample_rate=RATE, **parameters))

When each was presented
-----------------------

Twelve trials, four of each, in an order shuffled with a seed, six
seconds each with four of silence between. ``stim_file`` is a column
BIDS defines, a path under ``stimuli``; ``sstim_description`` is not,
so the sidecar says what it holds, as BIDS asks of any column it does
not define.

.. code-block:: python

   import csv
   import json
   import random

   order = list(STIMULI) * 4
   random.Random(1).shuffle(order)
   rows = [{"onset": 2.0 + 10.0 * trial, "duration": 6.0,
            "trial_type": name, "stim_file": f"beats/{name}.wav",
            "sstim_description": f"beats/{name}.ttl"}
           for trial, name in enumerate(order)]

   run = Path("dataset/sub-01/beh")
   run.mkdir(parents=True, exist_ok=True)
   with open(run / "sub-01_task-beats_events.tsv", "w",
             newline="") as table:
       writer = csv.DictWriter(table, fieldnames=list(rows[0]),
                               delimiter="\t", lineterminator="\n")
       writer.writeheader()
       writer.writerows(rows)

   sidecar = {
       "onset": {"Description": "When the stimulus file was to start, "
                                "from the start of the run: planned, "
                                "not measured at the ear.",
                 "Units": "s"},
       "trial_type": {"Description": "How the 10 Hz beat is made.",
                      "Levels": {
                          "binaural": "195 Hz left, 205 Hz right.",
                          "monaural": "195 and 205 Hz in both ears.",
                          "isochronic": "200 Hz gated at 10 Hz."}},
       "stim_file": {"Description": "The file played."},
       "sstim_description": {
           "Description": "The file's SSTIM description, Turtle, under "
                          "stimuli: what was rendered, as SSTIM "
                          "(https://w3id.org/sstim) describes it. "
                          "music.stimulation.sstim.render_sstim renders "
                          "the same samples from it."},
   }
   Path("dataset/task-beats_events.json").write_text(
       json.dumps(sidecar, indent=2) + "\n")

The sidecar sits at the dataset's root, so it applies to every
participant's run of the task.

Playing them in PsychoPy
------------------------

PsychoPy plays the files as they are. Its PTB backend has the lowest
latency PsychoPy offers; this sketch, not run by the package's tests,
plays each trial at its planned onset and logs when it asked for it:

.. code-block:: python

   import csv

   from psychopy import prefs
   prefs.hardware["audioLib"] = ["PTB"]
   from psychopy import core, sound

   with open("dataset/sub-01/beh/sub-01_task-beats_events.tsv") as table:
       trials = list(csv.DictReader(table, delimiter="\t"))

   clock = core.Clock()
   for trial in trials:
       stimulus = sound.Sound("dataset/stimuli/" + trial["stim_file"])
       core.wait(float(trial["onset"]) - clock.getTime())
       stimulus.play()
       trial["logged_onset"] = clock.getTime()
       core.wait(float(trial["duration"]))

Three times are different things, and a record keeps them apart: when a
trial was planned, the ``onset`` written above; when the software asked
for it, ``logged_onset``; and when the sound reached the ear, which only
a measurement gives, with a microphone at the headphones or the sound
card's loopback. Report which one a column holds.

What is checked, and what is not
--------------------------------

The package's tests run every block on this page but the PsychoPy one:
the files are written, each description renders exactly the samples of
its file, and the table and sidecar are written. They do not run the
BIDS validator: these are the pieces a dataset keeps its stimuli and
events in, not a dataset, which also needs its
``dataset_description.json`` and the participants' data. Run the
validator on the whole. SSTIM's `notes on HED and BIDS
<https://github.com/w3c-cg/sstim/blob/main/docs/ecosystem/HED_BIDS_INTEROP.md>`__
say what a description can and cannot carry into an events file, and
:doc:`../sstim` what a description holds.

Running an experiment with these? `BioSynCare
<https://biosyncare.com>`__, which supports the package's development,
offers help and commissioned work: `get in touch
<https://biosyncare.com/work-with-us>`__.
