"""Sing the same songs with both of the package's singers, side by side.

``music.sing`` has two backends, and they sing the same score at the same
pitches, so the difference between them is the singing itself. The
default, ``psola``, is the package's own: espeak-ng says each syllable,
again and slower when its note is longer, and Praat's pitch-synchronous
overlap-add holds it at the note's pitch, lengthening only the middle of
its vowel and singing a long note with a vibrato, louder on the beats.
``ecantorix`` is the engine it replaced, kept as the reference.

The songs are four that many people know, all long out of copyright, in
four languages: the first verse of Amazing Grace, to the tune New
Britain; the first eight bars of Beethoven's Ode to Joy, to Schiller's
words; the first three lines of Le Temps des cerises; and the refrain of
Funiculì, funiculà, in Neapolitan, sung by espeak's female voice at the
pitch it is written at. The melodies are those of the scores in their
Wikipedia articles, a syllable held over a slur as an underscore holds
it, as "zing" in "A-ma-zing_ grace".

Each song is written once a backend, ``<song>.psola.wav`` and
``<song>.ecantorix.wav``, to be listened to in turn. Amazing Grace, the
slowest, is where they differ most: on a long note eCantorix holds what
espeak said at its slowest, and PSOLA holds a vowel. A held syllable,
PSOLA sings as a singer does, its vowel gliding from note to note;
eCantorix bends one saying of it, which its own documentation calls
poor, and bends each note after the first from where the last left the
pitch, so those come out up to two semitones off.

The psola backend needs espeak-ng (``sudo apt install espeak-ng``, or
``brew install espeak-ng``) and ``pip install 'music[singing]'``.
eCantorix needs its engine, which ``music.singing.setup_engine()``
clones, and Perl, abc2midi and sox; where a backend cannot sing, this
says what it lacks and sings with the other.
"""

import music

SONGS = {
    "amazing_grace": dict(
        text="A-ma-zing_ grace! How sweet the sound, that saved a_ wretch "
             "like me! I once_ was_ lost, but now_ am_ found. Was blind, "
             "but_ now I see.",
        notes=(2, 7, 11, 7, 11, 9, 7, 4, 2, 2, 7, 11, 7, 11, 9, 14, 11, 14,
               11, 14, 11, 7, 2, 4, 7, 7, 4, 2, 2, 7, 11, 7, 11, 9, 7),
        durs=(1, 2, 0.5, 0.5, 2, 1, 2, 1, 2, 1, 2, 0.5, 0.5, 2, 1, 2, 1,
              1.5, 0.5, 0.5, 0.5, 2, 1, 1.5, 0.5, 0.5, 0.5, 2, 1, 2, 0.5,
              0.5, 2, 1, 3),
        M="3/4", Q=80),
    "ode_an_die_freude": dict(
        text="Freu-de, schö-ner Göt-ter-fun-ken, Toch-ter aus E-ly-si-um, "
             "wir be-tre-ten feu-er-trun-ken, Himm-li-sche, dein "
             "Hei-lig-tum!",
        notes=(11, 11, 12, 14, 14, 12, 11, 9, 7, 7, 9, 11, 11, 9, 9,
               11, 11, 12, 14, 14, 12, 11, 9, 7, 7, 9, 11, 9, 7, 7),
        durs=(1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1.5, 0.5, 2,
              1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1.5, 0.5, 2),
        Q=112, lang="de"),
    # In 6/8, written in eighths, a comma alone the rest after "mo-queur".
    "le_temps_des_cerises": dict(
        text="Quand nous chan-te-rons le temps des ce-ri-ses, Et gai "
             "ros-si-gnol et mer-le mo-queur , Se-ront tous en fê-_te.",
        notes=(0, 5, 5, 5, 5, 5, 7, 7, 7, 7, 7, 7, 9, 9, 9, 9, 9, 10, 10,
               10, 10, 0, 9, 9, 9, 10, 9, 7, 5),
        durs=(1, 1, 1, 1, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 1, 1, 1, 1,
              1, 1, 1, 1, 1, 1, 3, 3, 3),
        M="6/8", L="1/8", Q=160, lang="fr"),
    "funiculi_funicula": dict(
        text="Jam-me, , jam-me , 'ncop-pa, jam-me jà, , Jam-me, , jam-me , "
             "'ncop-pa, jam-me jà, , fu-ni-cu-lì, fu-ni-cu-là! "
             "fu-ni-cu-lì, fu-ni-cu-là! 'ncop-pa, jam-me jà, , "
             "fu-ni-cu-lì, fu-ni-cu-là!",
        notes=(14, 12, 0, 14, 12, 0, 15, 14, 12, 15, 14, 0, 14, 12, 0, 14,
               12, 0, 15, 14, 12, 15, 10, 0, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
               7, 7, 7, 7, 7, 15, 17, 15, 12, 15, 10, 0, 7, 7, 8, 10, 8,
               7, 5, 3),
        durs=(3, 1, 2, 3, 1, 2, 2, 1, 2, 1, 5, 1, 3, 1, 2, 3, 1, 2, 2, 1,
              2, 1, 1, 1, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 6,
              2, 1, 2, 1, 1, 1, 1, 2, 1, 2, 1, 2, 1, 2),
        M="6/8", L="1/8", Q=300, lang="it+f2", transpose=0),
}

singers = ["psola", "ecantorix"]
for name, song in SONGS.items():
    for backend in list(singers):
        try:
            sound = music.sing(backend=backend, **song)
        except RuntimeError as missing:
            print(f"{backend} cannot sing here, and is left out: {missing}")
            singers.remove(backend)
            continue
        filename = f"{name}.{backend}.wav"
        music.write_wav_mono(sound, filename)
        print(f"{filename}: {len(sound) / 44100:.1f} s")
