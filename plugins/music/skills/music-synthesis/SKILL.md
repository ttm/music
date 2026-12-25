---
name: music-synthesis
description: Synthesize sound with the music Python package, in code or through its MCP tools. Covers notes, chords and melodies, envelopes, band-limited waveforms, noise, binaural, monaural and isochronic beats and the other auditory stimuli, sessions, SSTIM descriptions, singing and data sonification, and checking each render by measuring it. Use when a user wants a sound, a stimulus or a sonification made, or Python that makes one.
---

# Sound synthesis with music

`music` renders sound exactly as specified, sample by sample, from
published equations. You cannot listen to what you make, so measure it:
every MCP tool answers with measurements, and `music.mcp.measure` gives
the same ones in Python. Check a render against what was asked before you
report it.

## Units and arrays

- Frequencies in hertz, durations in seconds, levels in decibels, pitch
  deviations in semitones.
- The sample rate is 44,100 unless set with `music.set_sample_rate` or
  passed as `sample_rate=` to a routine.
- A mono sound is a 1-D NumPy array; a stereo one has shape `(2, n)`,
  left first.

## Notes, melodies and chords

`music.bandlimited_note` has no partial above the Nyquist frequency, so a
sawtooth or square high up does not alias. `music.note` reads a table, a
triangle by default, as the MASS framework does, and folds partials back
when they pass Nyquist. Prefer `bandlimited_note` unless the MASS sound
is what is wanted.

A routine given a `waveform_table` takes the entry before each position,
which leaves a sine's error 79 dB below it. For a test tone, or a 24-bit
file, render inside `with music.set_table_reading("linear"):`, which leaves
165; `bandlimited_note` interpolates already.

`music.waveform_from_recording(recording, freq)` takes one period of a
recorded note, as a table for any `waveform_table`: the timbre of a file the
user has, at any pitch. It warns when the sound has no such pitch.

Shape each note with `music.adsr` before joining notes, or the joins
click: a note ends wherever its phase lands. `music.horizontal_stack`
plays sounds one after another; `music.mix_many` plays them at once, by
adding them.

```python
import music

semitones = music.scale("major")                 # (0, 2, 4, 5, 7, 9, 11)
freqs = music.pitch_to_freq(220, semitones)
melody = music.horizontal_stack(*[
    music.adsr(sonic_vector=music.bandlimited_note(freq, 0.3,
                                                   waveform="triangle"))
    for freq in freqs])
chord = music.mix_many([music.bandlimited_note(freq, 2)
                        for freq in music.pitch_to_freq(
                            220, music.chord("minor seventh"))])
```

## Writing

`music.write_wav_mono`, `music.write_wav_stereo` and `music.write_audio`
scale a sound to full scale by default. With `normalize=False` they write
the samples as computed and refuse a sound past ±1: mixing adds, and a
band-limited sawtooth or square rings past ±1 at its edges, so scale such
a sound first.

```python
music.write_wav_mono(melody, "melody.wav")
music.write_wav_mono(chord / 4, "chord.wav", normalize=False)
```

## Stimuli, sessions and SSTIM

The seven auditory stimuli are named as SSTIM names them:
`binaural_beats`, `monaural_beats`, `isochronic_tones`,
`amplitude_modulation`, `frequency_modulation`, `modulated_noise` and
`spatial_motion`. A protocol of them is a `music.StimulationSession`,
whose phases are crossfaded over each `ramp` and last exactly the sum of
their durations. A binaural beat is two tones, one to each ear, and is
heard as a beat only over headphones.

```python
from music.mcp import measure

beat = music.binaural_beats(carrier_freq=200, beat_freq=10, duration=6)
found = measure(beat, 44100)
assert [channel["strongest_hz"] for channel in found["channels"]] == [
    195.0, 205.0]

session = music.StimulationSession(end_ramp=1)
session.add(music.binaural_beats, duration=6, carrier_freq=200,
            beat_freq=10)
session.add(music.isochronic_tones, duration=6, ramp=1,
            carrier_freq=200, pulse_rate=10, ramp_duration=0.005)
sound = session.render()
assert sound.shape[-1] == 12 * 44100
```

With `pip install 'music[sstim]'`, `music.stimulation.sstim.to_sstim_graph`
describes a stimulus or session in SSTIM, and `render_sstim` renders a
description back to the same samples. SSTIM's own MCP server looks up
its terms and validates descriptions.

## Singing and sonification

`music.sing(text, notes, durs, M=..., L=..., Q=..., lang=...)` sings a
lyric to a score: syllables joined by hyphens, notes in semitones above
middle C, lengths in units of `L`. It needs espeak-ng and
`pip install 'music[singing]'`. For sonification, state the mapping you
chose, the reference value and pitch, and the semitones a unit moves,
so a listener can read values back from pitches; the MCP `sonify` tool
answers with that mapping.

## What not to say

A stimulus is described, not prescribed. Make no claim about what a sound
does to a listener: no effect on sleep, focus, mood or health. The package
is not a medical device.

The documentation, with a recipe for each of these tasks:
https://ttm.github.io/music/
