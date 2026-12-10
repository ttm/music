:og:description: Binaural beats, monaural beats and isochronic tones in Python with music: each rendered sample by sample at exactly the rates you write, measured, sequenced into a session and described in SSTIM.

Binaural beats, monaural beats and isochronic tones in Python
=============================================================

Three ways to make a sound that beats at a rate you choose, each named
for the technique it implements in `SSTIM <https://w3id.org/sstim>`_,
the Sensory Stimulation Vocabulary. The frequency difference is the
stimulus here, so the package computes every sample from its equation
rather than approximating it, and you can check the result by
measuring it. A stimulus is described, not prescribed: the package
makes no claim about what any of these does to a listener.

Every sound on this page plays in `a notebook in Google Colab
<https://colab.research.google.com/github/ttm/music/blob/master/examples/recipes/binaural_beats.ipynb>`_,
with nothing to install.

A binaural beat
---------------

*Headphones.* One tone to each ear, 10 Hz apart around a 200 Hz carrier:
195 Hz on the left, 205 Hz on the right. Neither channel beats; the beat
is heard only when each ear gets its own tone. Played through speakers,
the two tones mix in the air and beat as a monaural beat would.

.. sound:: beats-binaural

   import music

   sound = music.binaural_beats(carrier_freq=200, beat_freq=10, duration=6)

``music.mcp.measure`` says what an agent, or a test, needs to know of a
sound it cannot hear: each channel's strongest frequency, and how fast
and how far its loudness moves.

.. code-block:: python

   import music
   from music.mcp import measure

   found = measure(music.binaural_beats(200, 10, duration=6), 44100)
   [channel["strongest_hz"] for channel in found["channels"]]   # [195.0, 205.0]
   found["channels"][0]["loudness_moves_hz"]                    # None: steady

A monaural beat
---------------

The same two tones in one channel. They add, and their sum swells and
fades ten times a second: the beat is in the sound itself, and any
speaker plays it.

.. sound:: beats-monaural

   import music

   sound = music.monaural_beats(carrier_freq=200, beat_freq=10, duration=6)

An isochronic tone
------------------

A tone switched on and off ten times a second, on half of each cycle.
Gated abruptly, each edge clicks; a ramp of 5 ms at each edge, as here,
softens it at the cost of a little of the gate's square shape.

.. sound:: beats-isochronic

   import music

   sound = music.isochronic_tones(carrier_freq=200, pulse_rate=10,
                                  duty_cycle=0.5, duration=6,
                                  ramp_duration=0.005)

The loudness of each moves at its rate, and measuring says so:

.. code-block:: python

   for stimulus in (music.monaural_beats(200, 10, duration=6),
                    music.isochronic_tones(200, 10, duration=6)):
       (channel,) = measure(stimulus, 44100)["channels"]
       assert channel["loudness_moves_hz"] == 10.0

A session
---------

Stimuli are delivered as a protocol: phases in order, crossfaded rather
than cut. A :class:`~music.StimulationSession` lasts exactly the sum of
the durations written down; here a binaural beat, an isochronic tone and
pink noise whose loudness moves at 4 Hz, six seconds each.

.. sound:: beats-session

   import music

   session = music.StimulationSession(end_ramp=1)
   session.add(music.binaural_beats, duration=6, carrier_freq=200,
               beat_freq=10)
   session.add(music.isochronic_tones, duration=6, ramp=1,
               carrier_freq=200, pulse_rate=10, ramp_duration=0.005)
   session.add(music.modulated_noise, duration=6, ramp=1,
               noise_type="pink", modulation_freq=4, seed=1)
   sound = session.render()

Written down, the same session is a description another lab, or another
program, can read: with ``pip install 'music[sstim]'``,

.. code-block:: python

   from music.stimulation.sstim import render_sstim, to_sstim_graph

   session = music.StimulationSession()
   session.add(music.binaural_beats, duration=6, carrier_freq=200,
               beat_freq=10)
   to_sstim_graph(session).serialize("session.ttl", format="turtle")
   again = render_sstim("session.ttl")       # the same samples

:doc:`../sstim` says what a description holds and what it leaves out.

The seven stimuli
-----------------

Beside these three, :func:`~music.amplitude_modulation`,
:func:`~music.frequency_modulation`, :func:`~music.modulated_noise` and
:func:`~music.spatial_motion` complete the techniques the package
renders. Each takes its rates in hertz and its duration in seconds; the
:doc:`../api` gives every parameter and the equation behind it. An AI
agent can render any of them, and measure what it rendered, through the
package's :doc:`MCP server <../agents>`.

Running an experiment, building a product or teaching a course with
these? `BioSynCare <https://biosyncare.com>`__, which supports the
package's development, offers help and commissioned work: `get in touch
<https://biosyncare.com/work-with-us>`__.
