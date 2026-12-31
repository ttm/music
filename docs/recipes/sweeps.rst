:og:description: Measure an impulse response in Python with an exponential sine sweep and Farina's inverse filter: two echoes read back at their delays and gains, and a distortion's harmonics found ahead of them, set apart.
:og:title: Exponential sine sweep in Python: impulse responses by Farina's method

Measuring echoes with a sweep
=============================

Play a sine whose frequency climbs exponentially through a room or a
device, record what comes back, and convolve the recording with an
inverse filter: what is left is the impulse response, each echo a pulse
at its delay with its gain. The method is Angelo Farina's, from
`Simultaneous measurement of impulse response and distortion with a
swept-sine technique <https://aes2.org/publications/elibrary-page/?id=10211>`_,
paper 5093 of the 108th Convention of the Audio Engineering Society
(2000). Because the sweep spends the same time on every octave, the
harmonics a distortion adds come out of the same convolution as pulses
of their own, ahead of the response and apart from it.

The sweep also runs in `a notebook in Google Colab
<https://colab.research.google.com/github/ttm/music/blob/master/examples/recipes/sweeps.ipynb>`_,
with nothing to install.

The sweep
---------

*Turn the volume down before playing.* The pitch climbs from a low
rumble at 20 Hz to a whistle at 20 kHz, and may pass out of hearing.
Each octave takes the same time: at time *t* the frequency is
``low * exp(t / L)``, where ``L = seconds / ln(high / low)``, and the
phase is that frequency's integral. Two short fades keep the ends from
clicking.

.. sound:: exponential-sweep

   import numpy as np
   import music

   rate = music.get_sample_rate()
   low, high, seconds = 20.0, 20000.0, 4.0
   L = seconds / np.log(high / low)
   t = np.arange(round(seconds * rate)) / rate
   sound = np.sin(2 * np.pi * low * L * (np.exp(t / L) - 1))
   fade = np.sin(np.linspace(0, np.pi / 2, rate // 100)) ** 2
   sound[:len(fade)] *= fade
   sound[-len(fade):] *= fade[::-1]

A room with two echoes
----------------------

Keep the direct sound at unit gain, add a reflection at 30 ms and a
weaker one at 80 ms with its polarity reversed, and convolve the sweep
with these three taps: that is the recording, its tail included.

.. code-block:: python

   response = np.zeros(round(0.1 * rate))
   response[0] = 1
   response[round(0.03 * rate)] = 0.5
   response[round(0.08 * rate)] = -0.25
   recording = np.convolve(sound, response)

The inverse filter
------------------

The inverse filter is the sweep played backwards, which lines up every
frequency the sweep passed through at one instant: the end of the
sweep. The sweep gives each hertz of a low octave more time than each
hertz of a high one, so its spectrum falls 3 dB an octave, and played
backwards it falls 3 dB more. The filter's envelope, ``exp(-t / L)``,
rises 6 dB an octave towards the top, and makes the two together flat.

Convolving the sweep with the filter gives a pulse at the sweep's last
sample, whose height is the scale of every response this filter
recovers. Convolving the recording with it gives the room's response
from that sample on, each echo at its delay with its gain:

.. code-block:: python

   inverse = sound[::-1] * np.exp(-t / L)


   def convolve(a, b):
       n = len(a) + len(b) - 1
       return np.fft.irfft(np.fft.rfft(a, n) * np.fft.rfft(b, n), n)


   start = len(sound) - 1
   gain = convolve(sound, inverse)[start]
   recovered = convolve(recording, inverse)[start:] / gain

   for ms, expected in ((0, 1), (30, 0.5), (80, -0.25)):
       assert abs(recovered[round(ms / 1000 * rate)] - expected) < 0.01

Each echo is a pulse of the band the sweep covered, 20 Hz to 20 kHz,
not a single sample: its neighbours hold about a tenth of its height.

Distortion, set apart
---------------------

A loudspeaker driven hard adds harmonics. Square and cube the sweep a
little before it reaches the room, and the second and third harmonics
of every frequency it passes through come with it:

.. code-block:: python

   driven = sound + 0.2 * sound ** 2 - 0.1 * sound ** 3
   heard = convolve(np.convolve(driven, response), inverse) / gain

At time *t* the sweep is at ``low * exp(t / L)``, so its *N*-th harmonic
is the frequency the sweep itself reaches ``L * ln(N)`` later, and the
filter lines it up that much earlier: the second harmonic's response
ends up 0.401 s ahead of the room's, the third's 0.636 s ahead, each
with the echoes after it. The room's own response is where it was, its
echoes in the same proportions. Only its scale changed, to 0.925,
because the cube takes three quarters of its size from the fundamental:
sin³ *x* = (3 sin *x* − sin 3\ *x*) / 4.

.. code-block:: python

   for order in (2, 3):
       ahead = round(L * np.log(order) * rate)
       window = heard[start - ahead - 100:start - ahead + 100]
       assert abs(np.argmax(np.abs(window)) - 100) <= 1

   room = heard[start:]
   assert abs(room[0] - (1 - 0.75 * 0.1)) < 0.01
   assert abs(room[round(0.03 * rate)] / room[0] - 0.5) < 0.01
   assert abs(room[round(0.08 * rate)] / room[0] + 0.25) < 0.01

In a real room
--------------

Dividing the recording's spectrum by the sweep's would return the three
taps exactly in this simulation, because nothing came between the two.
A microphone adds noise, and the division amplifies it wherever the
sweep has little energy, below 20 Hz and above 20 kHz; the inverse
filter, a sweep itself, holds nothing there to amplify. Record the
whole decay, align the recording with the playback, and trust the
response only within the band the sweep covered.
