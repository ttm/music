<img src="https://raw.githubusercontent.com/ttm/music/master/docs/_static/logo.svg" alt="" width="96" height="96">

# Music

[![PyPI](https://img.shields.io/pypi/v/music.svg)](https://pypi.org/project/music/)
[![Python versions](https://img.shields.io/pypi/pyversions/music.svg)](https://pypi.org/project/music/)
[![CI](https://github.com/ttm/music/actions/workflows/ci.yml/badge.svg)](https://github.com/ttm/music/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-ttm.github.io%2Fmusic-blue.svg)](https://ttm.github.io/music/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](https://github.com/ttm/music/blob/master/LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22151793.svg)](https://doi.org/10.5281/zenodo.22151793)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ttm/music/blob/master/examples/listen.ipynb)
[![Supported by BioSynCare](https://img.shields.io/badge/supported%20by-BioSynCare-00424E.svg)](https://biosyncare.com)

**Extreme-fidelity synthesis of musical elements.**

Music generates and manipulates sound in LPCM audio, sample by sample. It
implements [MASS (Music and Audio in Sample Sequences)](https://github.com/ttm/mass/),
a collection of psychophysical descriptions of musical elements expressed as
equations and corresponding Python routines.

```python
import music

# a chromatic scale, written to a WAV file
notes = [music.note(440 * 2 ** (i / 12), duration=0.25) for i in range(13)]
scale = [music.adsr(sonic_vector=n) for n in notes]   # so the joins are silent
music.write_wav_mono(music.horizontal_stack(*scale), "scale.wav")
```

The `adsr` is not decoration. A note ends wherever its phase lands and the
next one opens at the bottom of its wavetable, so concatenating them raw
steps -- by up to the full scale, and on nine of this scale's twelve joins.
An envelope runs each note to silence at both ends, which is what makes the
joins joins rather than clicks.

🔊 **[Listen](https://ttm.github.io/music/listen.html)** — what the package
sounds like, each sound under the code that computes it; the same sounds
[in a notebook](https://colab.research.google.com/github/ttm/music/blob/master/examples/listen.ipynb)
run in Colab with nothing installed.
📖 **[Tutorial](https://ttm.github.io/music/tutorial.html)** — from a single
note to a short stereo piece.
📖 **[Where to start](https://ttm.github.io/music/choosing_an_api.html)** — the
few routines a common task needs.
📖 **[API reference](https://ttm.github.io/music/api.html)** — every routine
documented with an example, and with its equation where it computes a sound.
📐 **[The article's equations](https://ttm.github.io/music/equations.html)** —
all 88, by number, each with the routine that computes it.
🧪 **[Recipes](https://ttm.github.io/music/#recipes)** — binaural beats,
stimuli for PsychoPy and BIDS, sweeps, Shepard tones, test signals,
sonification, wavetables from a recording, spatial audio, singing, change
ringing, and just thirds against tempered ones: a page each, with its sounds
and a notebook.
🎧 **[Sound maker](https://ttm.github.io/music/sound_maker.html)** — a tone, a
sweep, a noise, a beat or a headphone check at the values you type, computed
in the browser and downloaded as a WAV file, with nothing to install.
👂 **[Headphone check for jsPsych](https://ttm.github.io/music/recipes/headphone_check.html)** —
two published checks for listening experiments run online, in one script that
computes its sounds in the participant's browser.
[Take one](https://ttm.github.io/music/headphone-check/).
🔍 **[Sound checker](https://ttm.github.io/music/sound_checker.html)** — what is
in the sound files of an experiment: levels, clipping, fades, silence, tones,
modulation and what differs between the ears, for a whole set at once, with a
paragraph for the methods section. It also says whether each file is what you
asked for, and names the usual mistakes. The files stay on your computer.
🧠 **[Published stimuli](https://ttm.github.io/music/#published-stimuli)** — the
sounds of four published studies, computed again from their papers and
compared with the authors' files where there are some.
📦 **[Sound collection](https://doi.org/10.5281/zenodo.25800371)** — 80 reference
sounds as WAV files, with the values that made each and a DOI to cite, under
CC BY 4.0.
📏 **[How the fidelity is checked](https://ttm.github.io/music/fidelity.html)**
— what the samples are compared with, and what that does not establish.
🔧 **[Common problems](https://ttm.github.io/music/troubleshooting.html)** —
clicks, wrong pitches, levels that change on writing, and extras not installed.
🤖 **[AI agents](https://ttm.github.io/music/agents.html)** — an MCP server
with which Claude, Codex or Copilot renders sounds and measures what it
rendered.

## What it is for

Work where the sound must be exactly what was specified, and where
someone may need to check that it is:

* **Science.** Stimuli for psychophysics and psychoacoustics, whose
  every frequency, duration, envelope and spatial cue is known to the
  sample. Sensory-stimulation research, with each stimulus described in
  [SSTIM](https://w3id.org/sstim) so that a methods section can say
  exactly what was played. Auditory display and data sonification, with
  the mapping from data to sound stated rather than implied.
* **Art.** Composition and sound art: synthesis that follows its
  equations, permutations and change-ringing peals as melodies, notes
  whose vibrato and tremolo are bound to their pitch, and songs sung in
  any language espeak speaks.
* **Teaching.** Programming, acoustics, signal processing and music
  theory. A sound is an array of numbers, so a first program can be one
  the class hears: a scale is one list comprehension. And an equation
  can be read in a docstring and heard in its sound: aliasing, beats,
  filters, the harmonic series against the tempered scale.
* **Testing audio software.** Reference signals whose parameters are
  known at every sample — a vibrato's pitch, a glide, a beat, a seeded
  noise of a given slope — for checking pitch trackers, codecs, filters
  and models against what they should find. A [test
  file](https://ttm.github.io/music/recipes/testing_audio_code.html) to copy
  into a program's own checks.
* **Products.** Sounds and stimulus sessions rendered to files for an
  app, a device or an installation to play, under the MIT license.

What it is not:

* **Not real-time.** It computes arrays and files; `play_audio` plays one
  once it is finished. For live synthesis, use SuperCollider, Csound, Pure
  Data or pyo.
* **Not analysis.** It makes sound rather than describing recordings,
  which is what librosa and Essentia do.
* **Not notation or musicology.** Its theory gives scales, chords and
  intervals in semitones, to make sound with; for scores and corpora,
  use music21.
* **Not a generative model.** Nothing is learned: every sound comes from
  an equation you can read.
* **Not a medical device.** A stimulus is described, not prescribed. The
  package makes no claim about what any sound does to a listener.

## Core features

* **Sample-based synthesis.** State is updated at every sample. A note with a
  vibrato has a different instantaneous frequency at each of its samples, and
  the vibrato pattern is folded into the wavetable lookup rather than applied
  afterwards, so the rendered sound is as close as it can be to the
  mathematical model that describes it.
* **Band-limited synthesis, when you ask for it.** A wavetable read at
  every sample folds the partials above the Nyquist frequency back into
  the band -- a 10 kHz sawtooth puts 24 % of its energy between its own
  harmonics -- and `note` keeps that, as MASS specifies.
  `bandlimited_note` renders a fixed pitch without them,
  `render_oversampled` renders any generator at several times the rate and
  filters it, for FM, glissandi and hard gates, and `music.core.synths`
  has oscillators for a pitch that moves.
* **Musical structures** with an emphasis on symmetry and discourse:
  permutation groups, change-ringing peals and plain changes.
* **Music theory** as the MASS companion paper states it: the seven diatonic
  modes and the single step pattern each is a rotation of, the three minor
  scales, the five symmetric ones, the triads and the tetrads that extend
  them, the intervals and their traditional names, and the harmonic series.
  All in semitones from a tonic of zero, so a scale becomes frequencies and
  then sound in two steps.
* **Filter design.** `iir` applies coefficients; `low_pass`, `high_pass`,
  `band_pass` and `band_reject` compute them, from the four designs the
  article specifies.
* **Head-related transfer functions.** `setup_hrtf()` fetches the KEMAR
  measurements into your cache and `hrir()` reads a direction out of them,
  at the sample rate you work at, so a source can be placed above you or
  behind you -- cues the geometric `localize` cannot carry. The package
  ships no measurements and models no head; it reads someone else's.
* **Bonds between a note's characteristics**, so a piece decides once how its
  notes behave rather than note by note -- a vibrato that speeds up as the
  line rises, a tremolo that only appears above middle C.
* **Sensory stimulation.** Seven auditory stimuli -- binaural, monaural and
  isochronic beats, amplitude and frequency modulation, modulated noise and
  spatial motion -- each named for the technique it implements in
  [SSTIM](https://w3id.org/sstim), the Sensory Stimulation Vocabulary, and a
  `StimulationSession` that renders a protocol of them: phases in order,
  crossfaded rather than cut, lasting exactly the sum of the durations you
  wrote down. The sample-accurate synthesis is the point here, because the
  frequency difference *is* the stimulus. Each stimulus, and a session,
  can be written as an SSTIM description and rendered back from one, and a
  description another tool wrote is rendered from SSTIM's own terms, given
  only what they cannot say.
* **Singing.** `sing` sings a lyric to a melody, a syllable a note or
  held over several, in any language espeak speaks. The package's own
  singer has espeak-ng say each syllable and Praat's PSOLA hold it at its
  note's pitch: a syllable shorter than its note is said again more
  slowly, only the middle of its vowel is lengthened so the consonants
  keep the length they were said with, a long note gets a vibrato, and
  the strong beats of the meter are sung louder. The
  [eCantorix](https://github.com/ttm/ecantorix) engine sings the same
  score as a second backend, kept as the reference, and both sing its
  tremolo, melted and flite voices.
* **`play_audio`** to listen to a result without saving a file, with the
  `play` extra.

Music can be used alone or with other packages, and it is well suited to the
audiovisualization of data. It works with
[Percolation](https://github.com/ttm/percolation) and
[Participation](https://github.com/ttm/participation) for harnessing open
linked social data, and with the [audiovisual analytics vocabulary and ontology
(AAVO)](https://github.com/ttm/aavo).

To understand the routines further, read
[Musical elements in the discrete-time representation of sound](https://github.com/ttm/mass/raw/master/doc/article.pdf).
**If you use this package, please cite that article.**

Every release is archived on Zenodo, so a specific version can be cited too:
[10.5281/zenodo.22151793](https://doi.org/10.5281/zenodo.22151793) always
resolves to the newest one. GitHub's *Cite this repository* button reads
[CITATION.cff](https://github.com/ttm/music/blob/master/CITATION.cff) and
gives you both, formatted.

## How to install

```console
pip install music
```

Requires Python 3.10 or newer. An old Python is dropped only when keeping it
holds something back, and in a minor release, never in a patch. Everything
needed to synthesise, filter and write audio comes with the package; its
dependencies are declared in
[pyproject.toml](https://github.com/ttm/music/blob/master/pyproject.toml).
`python -m music` then prints the version installed, where to read about
it, how to cite it and who supports its development.

The rest is optional, an extra at a time. `PrimaryTables.draw_tables()`,
which plots the waveform tables so you can look at them, needs matplotlib:

```console
pip install 'music[plot]'
```

Nothing else in the package uses it, and it is imported only when
`draw_tables` runs, so leaving it out costs nothing else.

`sing` needs espeak-ng, a system program, and Praat, through
praat-parselmouth:

```console
sudo apt install espeak-ng        # or: brew install espeak-ng
pip install 'music[singing]'
```

praat-parselmouth has wheels for Python 3.10 to 3.14, and none yet for 3.15.
The second backend, eCantorix, is a Perl program the package clones for
you; see [Singing](#singing) for what it needs.

`render_oversampled` needs SciPy, and writing stimuli as SSTIM
descriptions needs RDFLib and SSTIM's own validator:

```console
pip install 'music[antialias]'
pip install 'music[sstim]'
```

`play_audio` plays a sound through sounddevice, which on Linux needs the
PortAudio library as well (`sudo apt install libportaudio2`). The
permutation groups and change-ringing peals are built from sympy's, about
74 MB that most callers never need, so they are an extra too; their names
import without it, and building one says what to install:

```console
pip install 'music[play]'
pip install 'music[structures]'
```

The MCP server, with which an AI agent renders sounds and measures them,
is an extra too; [AI agents](https://ttm.github.io/music/agents.html)
configures each client:

```console
pip install 'music[mcp]'
```

To hack on it, install from a checkout so your edits take effect immediately;
[Contributing](#contributing) says what its checks need besides:

```console
git clone https://github.com/ttm/music.git
pip install -e music
```

## A closer look

Every routine returns a numpy array of PCM samples, so results compose with
each other and with anything else you can express in numpy.

### Sample rate

Every routine works at 44,100 Hz unless told otherwise. Rather than pass
`sample_rate` to each call, set it once -- for the rest of a script, or in
a `with` statement for one block; a rate given to a routine still wins:

```python
music.set_sample_rate(48000)
with music.set_sample_rate(96000):
    high = music.note(440, duration=1)    # 96,000 samples
samples, rate = music.read_audio("in.wav", return_sample_rate=True)
```

`read_audio` gives a file's rate when asked, and warns when the file is at
a rate other than the default and you did not ask, since played back at
the default it would be at the wrong pitch. The writers normalize to full
scale unless told `normalize=False`, which keeps the levels a piece was
rendered at across the files it is written to.

### Table reading

A routine reads its waveform table at the entry before each position, as
MASS does, and the table's steps leave what a sine strays from its frequency
79 dB below it, short of what a 16-bit file holds. One setting has every
routine take the straight line between the two entries instead, which leaves
165:

```python
with music.set_table_reading("linear"):
    exact = music.note_with_vibrato(freq=440, duration=1,
                                    waveform_table=music.WAVEFORM_SINE)
```

### Notes and envelopes

```python
note = music.note_with_vibrato(freq=220, duration=2,
                               vibrato_freq=6, max_pitch_dev=0.5)
shaped = music.adsr(sonic_vector=note, attack_ms=80,
                    sustain_level=-6, release_ms=200)
```

Durations are in seconds, envelope stages in milliseconds, levels in decibels
and pitch deviations in semitones — each parameter in the unit it is usually
thought about in. The few in milliseconds end in `_ms`, so a duration
without that ending is in seconds.

### Band-limited synthesis

`note` reads its table as MASS does, so a rich waveform's partials above
the Nyquist frequency fold back into the band. `bandlimited_note` drops
them for the note's pitch, and `render_oversampled` renders a whole
generator at a multiple of the rate, for what one pitch's table cannot
help:

```python
folded = music.note(10000, duration=1,
                    waveform_table=music.waveform_table("sawtooth"))
clean = music.bandlimited_note(10000, duration=1, waveform="sawtooth")
swept = music.render_oversampled(music.note_with_fm, duration=1,
                                 freq=6000, fm=300, max_fm_deviation=4000)
```

The sawtooth that kept 24 % of its energy off its harmonics keeps about
1e-16. [Band-limited synthesis](https://ttm.github.io/music/bandlimited_synthesis.html)
has the oscillators for a pitch that moves, by partials, with PolyBLEP or
from mipmapped tables, what each is measured to do, and where the folding
of FM, gates and waveshaping comes from, line by line.

### Scales, chords and intervals

Everything is counted in semitones from a tonic of zero, which is what
`pitch_to_freq` takes:

```python
freqs = music.pitch_to_freq(220.0, music.scale("dorian"))
chord = music.pitch_to_freq(220.0, music.chord("minor seventh"))
music.write_wav_mono(music.mix_many(
    [music.note(f, duration=1.5) for f in chord]), "chord.wav")
```

The seven modes are one step pattern read from seven places, and
`mode_by_rotation` reaches them that way rather than by name. Intervals
can be written the way a musician writes them:

```python
music.interval("M3"), music.interval("P11")     # (4, 17)
music.interval_names(6)                         # ('aug4', 'dim5', 'TT')
music.consonance("P4")                          # 'context dependent'
```

### Filters, designed

Cutoffs are fractions of the sample rate — `fraction_of` converts Hertz —
so the same coefficients describe the same filter at any rate:

```python
a, b = music.low_pass(music.fraction_of(1000))
muffled = music.iir(music.noise("white", duration=2), a, b)
```

### Bonds

A vibrato whose rate follows the pitch, and a depth that falls as it rises:

```python
voice = music.Bonds(vibrato_freq=music.proportional(1 / 40),
                    max_pitch_dev=music.inversely_proportional(400))
music.write_wav_mono(voice.render([220, 277, 330, 440], duration=0.5),
                     "bound.wav")
```

### Placing a source with measured ears

`localize` puts a source on the ear axis from its geometry alone, so it
cannot tell front from back. A measured response can:

```python
music.setup_hrtf()                       # once; about 1.3 MB into your cache
_, _, left, right = music.hrir(elevation=30, azimuth=270)   # above, behind
music.write_wav_stereo(music.localize_hrtf(music.note(duration=2),
                                           left, right), "behind.wav")
```

### Change ringing

Permutation groups and the peals of campanology, acted on any domain you like
— here on frequencies, so the peal *is* the melody. They need
`pip install 'music[structures]'`:

```python
peal = music.PlainChanges(4)                      # every permutation, once
rows = peal.act([220, 275, 330, 440])
notes = [music.adsr(sonic_vector=music.note(freq, duration=0.2))
         for row in rows for freq in row]          # shaped, as above
music.write_wav_mono(music.horizontal_stack(*notes), "campanology.wav")
```

### Spatialisation

A source moving from one side to the other, its interaural time and intensity
differences computed at every sample from its position:

```python
passing = music.localize_linear(music.note(330, duration=3),
                                theta1=150, theta2=30, dist=0.6)
music.write_wav_stereo(passing, "passing.wav")
```

### Sequencing

```python
seq = music.Sequencer()
for i, freq in enumerate([440, 550, 660]):
    seq.add_note(freq, start=i * 0.25, duration=1.0,
                 adsr_params={"attack_ms": 20, "release_ms": 400})
seq.write("chord.wav")
```

### Noise

Six colours, each defined by its gain per octave — brown at −6 dB, pink at −3,
white at 0, blue at +3, violet at +6, black at −12 — or any number you pass
instead:

```python
colours = [music.noise(kind, duration=0.5)
           for kind in ("brown", "pink", "white", "blue", "violet")]
music.write_wav_mono(music.horizontal_stack(*colours), "colours.wav")
```

A `seed` draws the same noise again, and leaves NumPy's global random
state alone.

### Sensory stimulation

Each stimulus is named for the SSTIM technique it implements, and a
session plays them in order, crossfaded:

```python
session = music.StimulationSession(end_ramp=0.5)
session.add(music.binaural_beats, duration=30, carrier_freq=200,
            beat_freq=10)
session.add(music.modulated_noise, duration=30, ramp=2,
            noise_type="pink", seed=1)
music.write_wav_stereo(session.render(), "session.wav")
```

With `pip install 'music[sstim]'`, the session can be written as SSTIM
descriptions of its stimuli, in the order the session plays them, and
rendered back from them sample for sample:

```python
from music.stimulation.sstim import render_sstim, to_sstim_graph

graph = to_sstim_graph(session, base="https://your-lab.example/plans/1/")
graph.serialize("session.ttl", format="turtle")
again = render_sstim("session.ttl")
```

A description says what a stimulus is, not that anyone heard it or that it
does anything. [Stimuli in SSTIM](https://ttm.github.io/music/sstim.html)
has the rest: a session written as SSTIM's own plan, a description another
tool wrote rendered from SSTIM's terms with only what they cannot say
given, and what can be rendered from a graph before anything is.

### Singing

A lyric is sung a syllable a note: syllables joined by hyphens, words
parted by spaces, and an underscore after a syllable for each note more it
is held over; each note a pitch in semitones above middle C and a duration
in quarter notes, at 120 a minute unless `L` and `Q` say otherwise, as ABC
notation writes them:

```python
grace = music.sing(text="A-ma-zing_ grace! How sweet the sound",
                   notes=(2, 7, 11, 7, 11, 9, 7, 4, 2),
                   durs=(1, 2, 0.5, 0.5, 2, 1, 2, 1, 3), M="3/4", Q=80)
music.write_wav_mono(grace, "grace.wav")

# in French, in eighths, trembling in a room: stereo, ringing a second past
cerises = music.sing(text="Quand nous chan-te-rons le temps des ce-ri-ses,",
                     notes=(0, 5, 5, 5, 5, 5, 7, 7, 7, 7, 7),
                     durs=(1, 1, 1, 1, 2, 1, 1, 1, 1, 1, 2),
                     M="6/8", L="1/8", Q=160, lang="fr", effect="tremolo")
music.write_wav_stereo(cerises, "cerises.wav")

# the same score with eCantorix, the reference: same pitches, same lengths
reference = music.sing(text="A-ma-zing_ grace! How sweet the sound",
                       notes=(2, 7, 11, 7, 11, 9, 7, 4, 2),
                       durs=(1, 2, 0.5, 0.5, 2, 1, 2, 1, 3), M="3/4", Q=80,
                       backend="ecantorix")
```

The default backend, `psola`, is the package's own. It needs espeak-ng and
`pip install 'music[singing]'`. espeak-ng says each syllable, and Praat's
pitch-synchronous overlap-add holds it at its note's pitch and length. A
syllable said in less time than its note is said again, down to 80 words a
minute, as eCantorix has espeak say it; then only the middle of its vowel is
lengthened, so the consonants keep their length. A syllable held over
several notes is said once and its vowel held through them, gliding from
each note to the next over a tenth of a second. A long note gets a vibrato,
0.35 semitones each way at 5.5 Hz, setting in a quarter of a second into it.
The notes on the meter's strong beats are sung up to 2.3 dB louder, the
accents abc2midi gives eCantorix. With this timing, Whisper, a speech
recogniser, heard 69 of 192 sung test words, against 44 with the plain
stretch it replaced and 59 with eCantorix; the vibrato and the accents left
that where it was. `effect` takes eCantorix's `"tremolo"`, `"melt"`
and `"flite"`, made with the package's own tremolo, reverberation and
resampling.

`backend="ecantorix"` sings with the [eCantorix](https://github.com/ttm/ecantorix)
engine. It was the default until the package had its own singer, and is
kept as the reference. Run `music.singing.setup_engine()` to clone it, at
the revision this package is pinned to, into your user cache directory (set
`MUSIC_ECANTORIX_DIR` to put it elsewhere). Run it again after updating this
package, to bring the clone to the new version's revision. It drives espeak
through a Makefile, so it also needs `git`, `make`, `perl`, `espeak`,
`abc2midi` (the `abcmidi` package) and `sox` on the system. It needs the
Perl modules `MIDI`, `Math::FFT`, `URI::Escape` and `Digest::SHA` too
(`cpan MIDI Math::FFT URI::Escape Digest::SHA`). `setup_engine()` says
which of these are missing.

To compare the two:
[singing_backends](https://github.com/ttm/music/tree/master/examples/singing_backends.py)
and [singing_effects](https://github.com/ttm/music/tree/master/examples/singing_effects.py)
sing the same songs and effects with each, side by side.
`python tools/compare_singing.py` measures both against the score: the pitch
of every note, the length and the render time.
`tools/compare_singing_timing.py` renders the singer's timings and syllable
shapes for a level-matched listening review, and
`tools/score_singing_asr.py` has Whisper count the words it hears in each.

## Examples

Inside [the examples folder](https://github.com/ttm/music/tree/master/examples) you can find some scripts that use the main features of Music.

* [listen.ipynb](https://github.com/ttm/music/tree/master/examples/listen.ipynb): every sound on [the Listen page](https://ttm.github.io/music/listen.html), each cell playing the one it computes; it [opens in Colab](https://colab.research.google.com/github/ttm/music/blob/master/examples/listen.ipynb) with nothing installed.
* [recipes](https://github.com/ttm/music/tree/master/examples/recipes): a notebook for each of [the recipe pages](https://ttm.github.io/music/#recipes), playing its sounds, each opening in Colab from its page.
* [chromatic_scale](https://github.com/ttm/music/tree/master/examples/chromatic_scale.py): writes twelve notes into a WAV file from a sequence of frequencies.
* [penta_effects](https://github.com/ttm/music/tree/master/examples/penta_effects.py): writes a pentatonic scale five times, plain, gliding up 30 Hz on each note, with a vibrato, with a Doppler shift and with FM, into a stereo WAV file.
* [noisy](https://github.com/ttm/music/tree/master/examples/noisy.py): writes into a WAV file a sequence of different noises.
* [thirty_notes](https://github.com/ttm/music/tree/master/examples/thirty_notes.py) and [thirty_numpy_notes](https://github.com/ttm/music/tree/master/examples/thirty_numpy_notes.py) generate a sequence of sounds by using a synth class (in this case the class [`Being`](https://github.com/ttm/music/tree/master/music/legacy/classes.py)).
* [campanology](https://github.com/ttm/music/tree/master/examples/campanology.py) and [geometric_music](https://github.com/ttm/music/tree/master/examples/geometric_music.py) both use `Being` as their synth, but this time with permutations.
* [bells](https://github.com/ttm/music/tree/master/examples/bells.py): rings the Twenty All Over on struck bells, whose hum, prime, tierce, quint and nominal stand at the ideal ratios Lehr gives, each decaying at its own rate.
* [isynth](https://github.com/ttm/music/tree/master/examples/isynth.py) also uses a synth class, but of a different kind, [`IteratorSynth`](https://github.com/ttm/music/tree/master/music/legacy/IteratorSynth.py), that iterates through arbitrary lists of variables.
* [singing_demo](https://github.com/ttm/music/tree/master/examples/singing_demo.py): sings the first line of Amazing Grace with `music.sing`, and writes it to a WAV file.
* [singing_backends](https://github.com/ttm/music/tree/master/examples/singing_backends.py): sings Amazing Grace, Beethoven's Ode to Joy, Le Temps des cerises and the refrain of Funiculì, funiculà, in English, German, French and Neapolitan, with both singing backends, a file each, to be heard side by side.
* [singing_effects](https://github.com/ttm/music/tree/master/examples/singing_effects.py): sings the first lines of Silent Night in eCantorix's tremolo, melted and flite voices with both backends.
* [scales_and_chords](https://github.com/ttm/music/tree/master/examples/scales_and_chords.py): renders the seven modes, a I–vi–IV–V7 cadence, and sixteen partials of the harmonic series over their own fundamental, where the octaves land on the tempered scale and nothing else does.
* [filtered_noise](https://github.com/ttm/music/tree/master/examples/filtered_noise.py): puts each of the four filter designs on white noise — the useful thing to hear a filter on — and sweeps a low pass across five octaves.
* [bonds](https://github.com/ttm/music/tree/master/examples/bonds.py): plays one line three times, changing only how its characteristics are bound to its pitch.
* [binaural_beats](https://github.com/ttm/music/tree/master/examples/binaural_beats.py): renders a binaural beat, two sine tones 4 Hz apart, one to each ear, under a slow tremolo the same on both, to be heard over headphones.
* [sensory_stimulation](https://github.com/ttm/music/tree/master/examples/sensory_stimulation.py): writes one file per SSTIM technique with `music.stimulation`, and one three-phase session, which is the form these stimuli are actually delivered in.
* [sstim_descriptions](https://github.com/ttm/music/tree/master/examples/sstim_descriptions.py): writes a stimulus and a planned session as SSTIM descriptions, renders both back, and renders an amplitude modulation another tool might have described, in SSTIM's terms alone.
* [aliasing_demo](https://github.com/ttm/music/tree/master/examples/aliasing_demo.py): writes a 10 kHz sawtooth twice, read from the table as MASS does and band-limited, at one gain, so the folding can be heard.
* [sonification](https://github.com/ttm/music/tree/master/examples/sonification.py): sonifies a data series, the global mean temperature of each year since 1880, as pitch, three ways: a note a year; the same notes moved to a scale, saying what the scale costs the data; and one line over a drone that marks the reference, with a tick each decade.
* [Singing](#singing), above, says what each singing backend needs.

## Package structure

The modules are:

* **core**:
  * **synths** for the synthesis of notes (including vibratos, glissandos, etc.), noises and envelopes, and the band-limited notes and oscillators.
  * **filters** for the application of filters such as ADSR envelopes, fades, IIR and FIR, reverb, loudness, and localization, and for designing the coefficients the IIR ones take.
  * **io** for reading, writing and playing audio, both mono and stereo.
  * **functions** for normalization.
* **structures** for higher level musical structures: permutations and the algebraic groups they form, change-ringing peals, and symmetry, built from sympy's, which the `structures` extra installs; and the tuning *Tintinnalogia* gives a ring of bells, which needs nothing extra.
* **theory** for scales, chords and the harmonic series. Counterpoint, harmonic expansion and modulation are described in the companion paper and are [not there yet](#plans).
* **bonds** for tying a note's vibrato and tremolo to its frequency, which is where an arbitrary construction of that kind goes.
* **legacy** for the synthesizer classes the examples play with, `CanonicalSynth`, `IteratorSynth` and `Being`, and for musical pieces rendered with them, which might be used as material to make more music.
* **stimulation** for sensory-stimulation work: the seven stimuli above, each carrying the SSTIM term it implements, `StimulationSession` for sequencing them into a protocol, and `music.stimulation.sstim`, which writes them as SSTIM descriptions, reads them back, and reads what other tools write.
* **singing** for `sing` and its two backends: `psola`, the package's own singer, and `perform`, which writes the score and runs the eCantorix engine that `bootstrap` clones and `paths` finds.
* **hrtf** for fetching the KEMAR measurements into your cache and reading a direction's impulse responses out of them.
* **tables** for the lookup tables of some basic waveforms, and for a table taken from a recording.
* **utils** for various functions regarding conversions, mix, etc.
* **sequencer** for scheduling notes into a timeline and exporting audio.
* **mcp** for the MCP server, `music-mcp`, and the `Tools` it offers AI
  agents, which the `mcp` extra installs.
  <!-- mcp-name: io.github.ttm/music -->
* **sonify** for `music-sonify`, the command that turns a column of a CSV
  file into a melody and prints the mapping it used, which needs nothing
  extra.

## Plans

[ROADMAP.md](ROADMAP.md) opens with the tasks now open, in order of
priority, and keeps the record of what each review and release since 1.8.1
found and fixed. [MUTATION_AUDIT.md](MUTATION_AUDIT.md) has the mutation
audits, area by area.

Concrete things the code itself is waiting for, rather than a wish list:

* **A head-related transfer function this package computes.** `music.hrtf`
  reads Gardner and Martin's KEMAR measurements, which closes the gap for
  anyone willing to fetch them, but the package models no head of its own:
  a direction nobody measured is answered with the nearest one somebody
  did. (`localize` and `localize2` still carry neither elevation nor
  front-against-back, and say so in their own notes.)
* **`Being.walk`'s `perm-walk` method**, which was never restored from its
  predecessor and is currently a reconstruction. (`Peals.twenty_all_over` and
  `Peals.an_eight_and_forty` no longer raise; this entry used to say they did.)
* **Counterpoint, harmonic expansion and modulation**, which the companion
  paper describes and `music.theory` does not implement.
* **Checking the routines MASS has no counterpart for.**
  [`RECONCILIATION.md`](RECONCILIATION.md) compares the package with the MASS
  reference implementation routine by routine — 22 of 35 are reproduced sample
  for sample, 9 diverge for reasons it states, and in 4 the reference itself
  does not run.
  [`tests/test_article.py`](tests/test_article.py) checks the article's
  equations instead of its code, and covers 88 of the 89 it labels: the
  other is a schema, which no test could settle.
  [`tests/test_documented_equations.py`](tests/test_documented_equations.py)
  computes the equation each routine displays, apart from the package and at
  each option, whether MASS has that routine or not. Routines without a MASS
  counterpart also have signal-property and composition tests, and the
  mutation audits measure, one area at a time, whether the assertions detect
  deliberate implementation errors.
  [`DISCREPANCIES.md`](DISCREPANCIES.md) is where the article, the reference
  implementation and this package are recorded as disagreeing, and
  [How the fidelity is checked](https://ttm.github.io/music/fidelity.html)
  explains all of it to a reader who has not opened the tests.
* **An article describing the package**, as a companion to the MASS one.

## Contributing

[`CONTRIBUTING.md`](CONTRIBUTING.md) is the longer version: what a change has
to survive, why a test that checks the shape of the output is worth little
here, and how to report something that sounds wrong. Participation is under
the [Code of Conduct](CODE_OF_CONDUCT.md).

The test, type-check, lint and documentation tooling comes with the `dev` and
`docs` extras, which bring what the checks import of the others. The
documentation and one of the examples sing, for which they need espeak-ng:

```console
sudo apt install espeak-ng        # or: brew install espeak-ng
pip install -e '.[dev,docs]'
```

On an Intel Mac, or under Rosetta, the `mcp` extra that `dev` brings needs
[one step more](https://ttm.github.io/music/agents.html#installing-it).
Then, from the checkout:

```console
pytest --cov=music --cov-branch --cov-fail-under=100  # the suite, at 100% line and branch coverage
mypy music                                   # type check
ruff check music tests examples tools conftest.py  # lint, at PEP 8's 79 columns
sphinx-build -b html -W docs docs/_build/html
python tools/run_examples.py                 # run every example
python tools/assessment_figures.py --fast    # the figures the docs quote
```

And the wheel, installed and run outside the checkout:

```console
pip install build
python -m build --wheel
python tools/check_wheel.py --wheel dist/*.whl
```

`pytest` alone runs the same tests without measuring their coverage. With
[pytest-xdist](https://pytest-xdist.readthedocs.io/) installed, `-n auto`
shares them among the processor's cores.

These checks run on every push to master and on every pull request; a branch
pushed on its own runs none of them until a pull request is opened from it.
Lint, types and tests run on **Python 3.10 through 3.15 on Linux**; a further
Linux job installs the exact lower bounds `pyproject.toml` declares and runs
the tests against those, so the floors cannot drift into fiction, another
sings with both backends and measures them against the score, and a third has
SSTIM's own client validate the descriptions of stimuli the package writes. The
docs build, examples and figures run once each. Installed wheels are checked on
**Linux, macOS and Windows with Python 3.12**. Sphinx treats documentation
warnings as errors.

`run_examples.py` exercises the code readers copy. A change that broke
three examples once passed every package check. `assessment_figures.py`
is there because the numbers in
`ASSESSMENT.md` and this file went stale four times in two days when
keeping them current was a habit rather than a check. Its measured
figures are one table in `ASSESSMENT.md`, written and checked at release;
in CI `--fast` checks what prose quotes, the version stamps and the
reconciliation register's counts.

Four more run at release time rather than in CI, being slower or
needing something the runner does not have:

```console
python tools/check_sdist.py         # build the sdist, unpack it, run its tests
python tools/article_coverage.py --strict # fail missing sources or test citations
python tools/mass_reconcile.py      # this package against the MASS reference
python tools/verify_subjects.py --strict # fail unexpected unresolved subjects
```

The last three need a [MASS](https://github.com/ttm/mass) checkout or the
network. MASS comparisons are documented in `RECONCILIATION.md` and
`DISCREPANCIES.md`; two known EuroSciVoc exceptions remain explicitly
unverified. Run the complete workflow during development with
`python tools/release.py verify --mass ../mass`. See
[RELEASING.md](RELEASING.md) for prerequisites and release behavior.

What depends on other people's servers or releases runs weekly, where it
holds no push up: the SSTIM tests against the newest SSTIM, the tests that
read the measured head-related responses, and the documentation's links.

Docstrings are [numpydoc](https://numpydoc.readthedocs.io/en/latest/format.html)
style throughout, and the code follows
[PEP 8](https://peps.python.org/pep-0008/). For the maths behind a routine,
examples of its use, and the article it comes from, read its docstring — or
the rendered [API reference](https://ttm.github.io/music/api.html).

## Support

<a href="https://biosyncare.com"><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ttm/music/master/docs/_static/biosyncare-logo-white.png"><img src="https://raw.githubusercontent.com/ttm/music/master/docs/_static/biosyncare-logo.png" alt="BioSynCare" width="180"></picture></a>

`music` has been developed and maintained in the open since 2016, and is
now supported by [BioSynCare](https://biosyncare.com) — brainwave
entrainment, breathing, and sensory sessions — which its author leads. If it
is useful to you, your research or your institution, please consider
supporting its continued development through
[GitHub Sponsors](https://github.com/sponsors/ttm).

Sponsorship pays for the unglamorous work that makes a scientific package
trustworthy — the fidelity tests, the full coverage, the documented
equations, the archived and citable releases — and keeps every bit of it
free for everyone.

**For institutions and companies**, BioSynCare offers:

- teaching: courses, workshops and training for labs, classes and teams;
- consultancy on sound synthesis, psychoacoustics, data sonification and
  sensory stimulation;
- help in your projects and companies, from bringing `music` into a product
  to the stimuli of an experiment, the sonification of your data or the
  sound of a work of art;
- commissioned features and sponsored development of `music`;
- talks, and reviews of audio and stimulus code;
- partnership in research and in grant proposals.

**[Sounds made to order](https://ttm.github.io/music/made_to_order.html)**
says what to ask for, what comes with it, and where to write, for these and
for anything else.

## Further information

[What it is for](#what-it-is-for), above, says who the package serves:
science, art, teaching programming and sound, the testing of audio
software, and products. Its [sonification example](https://github.com/ttm/music/tree/master/examples/sonification.py)
turns a temperature record into sound three ways.

[BioSynCare](https://biosyncare.com) makes sessions for iOS, Android and the
web from techniques the stimulation toolkit also renders, among them
binaural, monaural and isochronic beats. The toolkit describes its stimuli in
[SSTIM](https://w3c-cg.github.io/sstim/), the vocabulary of the W3C Sensory
Stimulation Vocabulary Community Group.

You can find an example in [Versinus](https://github.com/ttm/versinus), an animated visualization method for evolving networks that uses Music to render the musical track that represents networks structures.
