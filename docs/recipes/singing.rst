:og:description: Singing synthesis in Python with music: a lyric sung to a melody in any language espeak-ng speaks, a syllable a note or held over several, with a vibrato on long notes, accents on the strong beats and three effects.

Singing synthesis in Python
===========================

``music.sing`` sings a lyric to a melody. The package's own singer has
espeak-ng say each syllable and Praat's pitch-synchronous overlap-add
hold it at its note's pitch and length: a syllable said in less time
than its note is said again more slowly, only the middle of its vowel
is lengthened, so the consonants keep the length they were said with,
a long note gets a vibrato, and the strong beats of the meter are sung
louder. It needs espeak-ng, a system program, and Praat, through
``pip install 'music[singing]'``.

Every sound on this page plays in `a notebook in Google Colab
<https://colab.research.google.com/github/ttm/music/blob/master/examples/recipes/singing.ipynb>`_,
which installs both first.

A score, written as ABC writes it
---------------------------------

Syllables are joined by hyphens and words parted by spaces; each note is
a pitch in semitones above middle C and a length in units, ``L``, at
``Q`` units a minute, in a meter, ``M``. An underscore after a syllable
holds it over one note more: "Si" and "Ho" are each held over a dotted
eighth and the sixteenth after it, as Silent Night is sung now.

.. sound:: sing-silent-night
   :needs: singing

   import music

   sound = music.sing(
       text="Si-_lent night, Ho-_ly night, All is calm, all is bright,",
       notes=(7, 9, 7, 4, 7, 9, 7, 4, 14, 14, 11, 12, 12, 7),
       durs=(1.5, 0.5, 1, 3, 1.5, 0.5, 1, 3, 2, 1, 3, 2, 1, 3),
       M="6/8", L="1/8", Q="3/8=54")

In another language
-------------------

Any language espeak-ng speaks, by its code: here the opening of *Le
Temps des cerises*, in French, in eighths.

.. sound:: sing-cerises
   :needs: singing

   import music

   sound = music.sing(text="Quand nous chan-te-rons le temps des ce-ri-ses,",
                      notes=(0, 5, 5, 5, 5, 5, 7, 7, 7, 7, 7),
                      durs=(1, 1, 1, 1, 2, 1, 1, 1, 1, 1, 2),
                      M="6/8", L="1/8", Q=160, lang="fr")

Effects
-------

``effect`` takes the names of eCantorix's extra voices: ``"tremolo"``, a
tremolo in a reverberant room; ``"melt"``, the same with the voice
melted, its formants sinking with the pitch below 216 Hz, as tape
played slower does;
and ``"flite"``, the flite synthesizer's voice in place of espeak-ng's,
which needs flite installed. The first two ring a second past the line,
in stereo.

.. sound:: sing-tremolo
   :needs: singing

   import music

   sound = music.sing(text="A-ma-zing_ grace! How sweet the sound",
                      notes=(2, 7, 11, 7, 11, 9, 7, 4, 2),
                      durs=(1, 2, 0.5, 0.5, 2, 1, 2, 1, 3), M="3/4", Q=80,
                      effect="tremolo")

How well it is heard
--------------------

Whisper, a speech recogniser, hears more of the sung words with this
timing than with the plain stretch it replaced, or with eCantorix, the
engine the package kept as its second backend
(``backend="ecantorix"``). The README's *Singing* section gives the
counts and says what that backend needs, and
``tools/compare_singing.py`` measures both against the score: the pitch
of every note, the length and the render time.

An AI agent can sing a score through the package's :doc:`MCP server
<../agents>`, whose ``sing`` tool takes the same score.
