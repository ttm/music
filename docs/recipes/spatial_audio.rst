:og:description: Spatial audio in Python with music: a source placed and moved by interaural time and level differences computed at every sample, and placed above or behind the listener with measured head-related transfer functions (HRTFs).

Spatial audio in Python: interaural differences and HRTFs
=========================================================

Two cues place a sound to one side: it reaches the nearer ear first, by
up to about two thirds of a millisecond, and louder. The package
computes both from the source's position at every sample, so a source
can move smoothly. They cannot say whether a sound is in front or
behind, or above: those cues are in how the head and the ears filter
it, which a measured head-related transfer function carries.

Every sound on this page plays in `a notebook in Google Colab
<https://colab.research.google.com/github/ttm/music/blob/master/examples/recipes/spatial_audio.ipynb>`_,
with nothing to install. All of them are for headphones.

A source that moves
-------------------

*Headphones.* A tone travelling from one side to the other: the
delay between the ears and the difference in level are worked out
anew for every sample of the journey.

.. sound:: space-passing

   import music

   tone = music.adsr(sonic_vector=music.bandlimited_note(
       330, duration=5, waveform="triangle"), attack_ms=200, release_ms=400)
   sound = music.localize_linear(tone, theta1=160, theta2=20, dist=0.8)

A stimulus that goes back and forth
-----------------------------------

*Headphones.* :func:`music.spatial_motion` moves a tone back and forth
between two directions at a set rate, here a round trip every four
seconds across the head, and is named for the SSTIM technique it
implements.

.. sound:: space-motion

   import music

   sound = music.spatial_motion(carrier_freq=300, motion_rate=0.25,
                                duration=8, theta1=180, theta2=0)

Above and behind, with measured ears
------------------------------------

``setup_hrtf()`` fetches Gardner and Martin's KEMAR measurements, made
on a dummy head at MIT, into your cache, about 1.3 MB, once.
``hrir()`` reads the pair of impulse responses measured nearest a
direction, and ``localize_hrtf()`` filters a sound through them:

.. code-block:: python

   import music

   music.setup_hrtf()
   _, _, left, right = music.hrir(elevation=30, azimuth=270)   # above, behind
   behind = music.localize_hrtf(music.note(duration=2), left, right)
   music.write_wav_stereo(behind, "behind.wav")

The package ships no measurements and models no head; it reads someone
else's. They were made at 44.1 kHz, and :func:`music.hrir` gives them at the
rate in use, so set that first, or give both the sound and the response the
same ``sample_rate``. A direction nobody measured is answered with the nearest one
somebody did, and :func:`music.available_azimuths` lists those at an
elevation.

What the geometry leaves out
----------------------------

``localize`` and ``localize_linear`` carry neither elevation nor
front-against-back, and say so in their notes in the :doc:`../api`. A
head-related transfer function the package computes itself, rather than
reads, is among what the code is waiting for: the README's *Plans* say
what that is.
