"""Sing eCantorix's effects with both of the package's singers.

eCantorix's extra voices give it three effects, and ``music.sing`` sings
each with either backend: ``tremolo``, a nine-hertz tremolo on each note
and a room after it; ``melt``, the same with espeak's female voice, its
formants a quarter higher, sinking with the pitch below 216 Hz; and
``flite``, flite's voice in place of espeak's, named by ``lang``. The
psola backend makes them with the package's own tremolo, reverberation
and resampling, set to what eCantorix's sox gives, as measured.

The line is the first two of Silent Night, in English, to the melody as
it is sung now: "Si" and "Ho" each held over a dotted eighth and the
sixteenth after it, in 6/8, a dotted quarter 54 times a minute.

Each is written once a backend, ``silent_night.<effect>.<backend>.wav``:
in stereo for the tremolo and the melted voice, which ring a second past
the line, as eCantorix's do. The flite effect needs ``flite``
(``sudo apt install flite``, or ``brew install flite``); see
``singing_backends.py`` for what each backend needs. Where one cannot
sing an effect, this says what it lacks and goes on.
"""

import music

SILENT_NIGHT = dict(
    text="Si-_lent night, Ho-_ly night, All is calm, all is bright,",
    notes=(7, 9, 7, 4, 7, 9, 7, 4, 14, 14, 11, 12, 12, 7),
    durs=(1.5, 0.5, 1, 3, 1.5, 0.5, 1, 3, 2, 1, 3, 2, 1, 3),
    M="6/8", L="1/8", Q="3/8=54")

# flite names its voices rather than its languages: slt is a woman's
# voice, and sings in tune with both backends.
EFFECTS = {"tremolo": {}, "melt": {}, "flite": {"lang": "slt"}}

for effect, voice in EFFECTS.items():
    for backend in ("psola", "ecantorix"):
        try:
            sound = music.sing(backend=backend, effect=effect,
                               **SILENT_NIGHT, **voice)
        except (RuntimeError, ValueError) as missing:
            print(f"{effect} with {backend} is left out: {missing}")
            continue
        filename = f"silent_night.{effect}.{backend}.wav"
        if sound.ndim == 2:
            music.write_wav_stereo(sound, filename)
        else:
            music.write_wav_mono(sound, filename)
        print(f"{filename}: {sound.shape[-1] / 44100:.1f} s, "
              f"{'stereo' if sound.ndim == 2 else 'mono'}")
