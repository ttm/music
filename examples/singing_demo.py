"""Sing the first line of Amazing Grace, and write it to a WAV file.

The lyric is written as ABC notation writes one: the syllables of a word
joined by hyphens, the words parted by spaces, and an underscore after a
syllable for each note more it is held over, as "zing" is held from B
down to G. Each note is a pitch, in semitones above middle C, and a
length, in quarter notes at 80 a minute, in 3/4; the line is sung an
octave below the score, as a man sings it.

``music.sing`` needs espeak-ng (``sudo apt install espeak-ng``, or
``brew install espeak-ng``) and ``pip install 'music[singing]'``. With
``backend="ecantorix"`` it sings the same score with the eCantorix engine,
which ``music.singing.setup_engine()`` clones, and which needs Perl,
abc2midi and sox.
"""

import music

sound = music.sing(
    text="A-ma-zing_ grace! How sweet the sound, that saved a_ wretch "
         "like me!",
    notes=(2, 7, 11, 7, 11, 9, 7, 4, 2, 2, 7, 11, 7, 11, 9, 14),
    durs=(1, 2, 0.5, 0.5, 2, 1, 2, 1, 2, 1, 2, 0.5, 0.5, 2, 1, 3),
    M="3/4", Q=80)
music.write_wav_mono(sonic_vector=sound, filename="singing_demo.wav")
print(f"singing_demo.wav: Amazing Grace, {len(sound) / 44100:.1f} s")
