:og:description: Change ringing in Python with music: peals as permutations acting on bells' frequencies, so the peal is the melody, with five bells tuned by the rule of Tintinnalogia (1668), rung and held as a drone.

Change ringing in Python
========================

In change ringing, a band rings a set of bells in every order a method
allows, each row a permutation of the one before, until the bells come
back to rounds. The package rings peals as permutation groups and acts
them on any list you give, so on frequencies the peal is the melody. It
needs ``pip install 'music[structures]'``, for sympy's permutations.

Every sound on this page plays in `a notebook in Google Colab
<https://colab.research.google.com/github/ttm/music/blob/master/examples/recipes/change_ringing.ipynb>`_,
with nothing to install.

Tuning the bells
----------------

*Tintinnalogia*, the ringers' manual of 1668, tunes a ring from the
tenor, the biggest bell, upwards: "begin at the Tenor, or biggest Bell,
and count 3 whole Notes, then a half Note, or Sharp". It is a major
scale with the tenor as its tonic. On five bells the half note falls
between the second and the third, so from the tenor up the steps are a
tone, a tone, a semitone and a tone. With the tenor on E above middle C,
the bells from the treble down are:

.. code-block:: python

   import music

   tenor = 329.63                                    # E4, in hertz
   bells = music.bell_tuning(5, tenor=tenor)         # treble to tenor

The Twenty All Over
-------------------

Every bell in turn hunts up from the lead to behind the others, and the
bell that inherits the lead hunts next: on five bells, the twenty
changes the peal is named for. A peal is rung from rounds, the bells in
order from the treble down, and comes back to rounds, so the sound ends
on the row it began with.

.. sound:: ringing-twenty-all-over
   :needs: structures

   import music

   bells = music.bell_tuning(5, tenor=329.63)
   peals = music.Peals(nelements=5)
   peals.twenty_all_over()
   rows = peals.act("twenty_all_over", bells)
   rows.append(rows[0])                      # and back into rounds
   sound = music.horizontal_stack(*[
       music.adsr(sonic_vector=music.note(freq, duration=0.15),
                  attack_ms=5, decay_ms=100, sustain_level=-12,
                  release_ms=40)
       for row in rows for freq in row])

:func:`music.bell_tuning`, in the releases after 2.3.2, writes the rule
above for any number of bells, returning the frequencies from the treble to
the tenor, so a peal is rung on a tuning rather than on numbers to hand.

The tuning, before the bells
----------------------------

A tuning can be held as well as rung: every bell's pitch at once, as a
drone that gives the key before the peal begins.
:func:`music.tuning_ambience`, in the releases after 2.4.0, gives each
pitch three voices a few cents apart, so that they beat slowly against one
another, swells each on its own, and lays them over a quiet noise.

Five pitches rise out of silence, waver together for eight seconds, and
fade under the bells, which ring rounds four times.

.. sound:: ringing-ambience
   :needs: structures

   import music

   bells = music.bell_tuning(5, tenor=329.63)
   ambience = music.tuning_ambience(bells, duration=8, fade_duration=2,
                                    seed=1668)
   rounds = music.horizontal_stack(*[
       music.adsr(sonic_vector=music.note(freq, duration=0.2),
                  attack_ms=5, decay_ms=100, sustain_level=-12,
                  release_ms=40)
       for freq in bells * 4])
   sound = music.mix_with_offset(ambience, rounds, duration=-2)

The seed draws the same ambience again; two seeds, one for each ear, make
it a wide one. Its voices, swells, noise and fades are parameters, and its
waveform is any table, so :func:`music.waveform_from_recording` gives it an
instrument's.

Plain changes
-------------

``music.PlainChanges`` rings bells in every order once, by swapping
two of them at a time: twenty-four rows on four bells, a hundred and
twenty on five. :doc:`../listen` plays the four, and ``act`` rings them
on any list, not only bells.

What else the structures hold
-----------------------------

``music.Peals`` holds the peals *Tintinnalogia* names, among them the
Twenty All Over and An Eight and Forty, and the swaps, rotations and
mirrors their permutations are built from; the :doc:`../api` lists
them, and the tests check each peal against the manual's tables and
for truth, that no row repeats. The `campanology example
<https://github.com/ttm/music/blob/master/examples/campanology.py>`_
rings them with a synthesizer of its own, and the `bells example
<https://github.com/ttm/music/blob/master/examples/bells.py>`_ on bells
that sound like bells, each of five partials that die away at their own
rates.
