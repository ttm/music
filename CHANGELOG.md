## [2.7.0] - 2027-01-01

### Added

- **`music check` says whether sound files are what was asked for.** It
  measures files or folders, compares them with `--ask tone_hz=1000` or with a
  table, names the usual mistakes, and ends with status 1 where something is
  not as asked, so it can stand in an experiment's tests. A GitHub workflow to
  copy [runs it at every
  change](https://ttm.github.io/music/sound_checker.html#music-check).
  `--report` writes every value and `--methods` the paragraph for a methods
  section. The code is the sound checker's, in `music.check`.
- **An AI agent can check the sounds that its own code made.** The MCP
  server's `measure_audio` takes what was asked for and answers `as asked`, or
  what differs and the mistake it looks like, for a file from any tool.

### Documentation

- **A test file for programs that analyse sound.** Copy it, put a call to your
  pitch tracker in it, and it says how far the tracker is from sounds whose
  pitch is known, how much of a vibrato it keeps and how late it is. A GitHub
  workflow runs it at every change, and a table shows what four common mistakes
  measure. VibratoScope has run one since 1 January 2027. [Copy
  it](https://ttm.github.io/music/recipes/testing_audio_code.html).
- **Signals for shakers and other devices that vibrate.** A form makes the
  file in the browser: a steady low sine, one that swells, two that beat, or
  bursts, with rests, ramps and fades. The page makes the signals of two
  published studies again from what their articles say, sends one channel to
  the skin and one to the ears, and measures a device: it plays a file of
  steps, reads their strength from an accelerometer's recording, and corrects
  them to the same movement at every frequency. [Make
  one](https://ttm.github.io/music/recipes/vibration.html).
- **Metronome cues for studies of walking, regular or fractal.** A form makes
  the cue at a person's cadence, in the browser, as a WAV file with a table of
  when each beat begins. The intervals of a fractal cue are fractional Gaussian
  noise drawn exactly, and the tests compare the beep and the intervals' scaling
  exponent with those that Marmelat et al. (2014) published. The page also reads
  the beats back from a recording of any metronome. [Make
  one](https://ttm.github.io/music/recipes/walking_cues.html).
- **A headphone check for jsPsych, with no sound files to host.** One script
  puts the Huggins pitch check of Milne et al. or the anti-phase one of Woods
  et al. into an online experiment, volume, example, trials and score. It
  computes every sound in the participant's browser and records the seed of
  each noise, and the tests compare its samples with the Python functions of
  the same page. [Take one](https://ttm.github.io/music/headphone-check/).
- **The sound checker says whether a file is what was asked for.** The length,
  tones, modulation, levels and differences between the ears that somebody
  asked a program, a colleague or an AI assistant for are given in fields, or
  in a table for a whole set, and each file is compared with them within
  tolerances the page states. The usual mistakes are named: ears swapped, one
  sound in both ears, half or twice the rate, a level counted from a
  full-scale sine, and samples saved at another rate than they were computed
  for.
- **The sound checker measures every binaural beat.** Two tones that have
  nothing in common over the file's length, such as 200 and 210 Hz over a
  second, stopped it, and the file was reported as not measured. That was one
  in three of the beats tried.
- **The sound checker finds the delay between the ears in modulated tones.**
  A tone's cycles look alike, and in one in five of the amplitude-modulated
  tones tried the delay was a cycle or more off, by hundreds of microseconds.
  Each cycle is now tried against what the tone does more slowly.
- **The sound checker finds fewer tones and modulations that are not there.**
  A noise of a twentieth to a third of a second was often given one, and a
  sweep over a narrow band the tone in its middle. The page says when that can
  still happen. The band in which a headphone check's ears differ is found
  within 5 Hz, where it could be 24 Hz off.

## [2.6.1] - 2026-12-31

### Documentation

- **A page checks the sound files of an experiment in the browser.** The
  sound checker measures a whole set at once: levels, silence at the ends,
  tones, modulations, and how the two ears differ, down to a delay between
  samples. It points out clipping, missing fades, offsets and levels that
  differ, gives a report as CSV, and writes the paragraph for a methods
  section. The files are not uploaded, and the code it runs is on the page,
  with a second block that puts a set right.
- **The 80 sounds of the collection are on Zenodo.** Version 1.0, made with
  2.6.0, is at [10.5281/zenodo.25800371](https://doi.org/10.5281/zenodo.25800371),
  under CC BY 4.0, and the sound maker, the front page and the README link to
  it.
- **A page says what can be ordered.** Sounds made to order lists what
  BioSynCare, which supports the package, takes on, what comes with a set of
  stimuli, public work to judge it by, and what to write to the package's
  author. Every page that offers help now leads there, where they led to a
  contact form for people who want to join BioSynCare.
- **Search engines are given what the pages say of themselves.** The
  descriptions written for a search result reached only the previews of shared
  links; now they are the pages' own, and seventeen pages have a title in the
  words somebody would search for: "A scale that keeps climbing" is "Shepard
  tones and Risset glides in Python". The 136 pages of the API reference had
  no description, and have their routine's first sentence. The first page has
  one address instead of two, and Bing and the engines that share its notices
  are told of each page that changes, by `tools/indexnow.py`.
- **PyPI's one line says what the package does.** It named the framework
  the package is based on, which nobody looks for; it now names what the
  package makes.

## [2.6.0] - 2026-12-30

### Added

- **The package has a command of its own name.** `music` prints what
  `python -m music` does, and `music mcp` starts the MCP server, so a client
  that takes its servers from the MCP Registry can run it. Each release is
  listed there from now on, by a workflow that needs no key.

### Fixed

- **A whole-number frequency no longer turns into another sound where
  integers have 32 bits.** That is in a browser, through Pyodide, and on
  Windows with NumPy 1. The number of a sample times the frequency times the
  length of the table passed 2 ** 31 and wrapped round, with no error:
  `note(880)` was right for 149 samples and wrong after them, while
  `note(880.0)` was right throughout. The notes, vibratos, FM, AM, tremolos,
  the stimuli and the legacy synthesizer are affected, 19 of the 34 routines
  that render for a duration. Samples are now numbered in 64 bits
  everywhere, in the first example of the fidelity page too, which failed
  there. On other platforms nothing changes, to the last bit.

### Documentation

- **A playground computes a sound in the browser.** On its own page of the
  documentation, a glide and a vibrato are set with sliders and computed by
  the package itself, run by Pyodide. The page plays the sound, plots its
  pitch and its spectrum, and gives the WAV file and the pitch at every
  sample. What runs is the code the page shows, with the numbers set, so a
  copy of it computes the same sound elsewhere. Nothing is fetched until a
  sound is asked for.
- **A sound maker gives six kinds of sound to download.** A tone, a sweep, a
  noise, a beat, an amplitude-modulated tone and a headphone check, at the
  values typed and the sample rate chosen, computed in the browser as the
  playground computes its own and saved as 24-bit WAV files. Each control is
  a line of the code the page shows, and the tests read the lines by the same
  rules and compare what they compute with each sound's equation.
- **Three pages compute the stimuli of published experiments.** The headphone
  checks of Milne et al. (2021) and Woods et al. (2017), the Shepard tones of
  Roeber and O'Shea (2026), and the binaural beats and monaural controls of
  Orozco Perez et al. (2020). Each says what the paper leaves open. The
  Shepard tones, rounded as the authors' files are, equal them in 99.8 % of
  the samples and are one 16-bit step away in the others, and the tests hold
  two of the files.
- **A collection of 80 sounds can be made with one command.**
  `tools/sound_collection.py` writes tones, sweeps, noises, beats,
  amplitude-modulated tones, headphone checks and the 36 Shepard tones, with
  a manifest of each file's values, measured levels and SHA-256, by running
  the code the documentation shows.

## [2.5.0] - 2026-12-26

### Added

- **Waveform tables can be read between their entries.** Every routine
  that reads one takes the entry before each position, as MASS does, and
  still does by default. After `music.set_table_reading("linear")` each
  takes the straight line between the two entries around it, for the rest
  of a script or, in a `with` statement, for one block, as
  `set_sample_rate` sets the rate. What a sine strays from its frequency
  goes from 79 dB below it to 165, past what a 24-bit file holds; the
  default triangle becomes exact; and wide frequency modulation, whose
  modulator is a table too, goes from about 50 dB to more than 120. It
  takes about twice as long, which for a minute of a plain note is ten
  milliseconds more. A `Sequencer` and a `StimulationSession` keep the
  reading they were made with, as `table_reading`, and an SSTIM description
  names it where it is not the default: those written before read, and
  digest, as they did.
- **A waveform can be taken from a recording.**
  `music.waveform_from_recording(recording, freq)` returns one period of a
  recorded note as a table, which every routine with a `waveform_table`
  reads, at any pitch, inside a vibrato, a glissando or FM. Given the pitch
  to within a semitone, it finds the pitch the recording has and the
  harmonics of it that come closest to eight periods, by least squares: of a
  sound made of harmonics it returns those harmonics, to a ten-millionth of
  its peak. What does not repeat with the pitch, a bow's noise or a hum, is
  left out, and a sound that is mostly that is warned of. A new recipe,
  *Wavetables from a recording*, plays a melody with one and checks it.
  SoundFont files are still to be read
  ([#3](https://github.com/ttm/music/issues/3)).
- **A tuning can be held as an ambience.** `music.tuning_ambience(tuning)`
  sounds every frequency of a tuning at once, such as `bell_tuning`'s: each
  is held by several voices a few cents apart, which beat, each swelling by
  a slow tremolo of its own, over a noise as far below them as asked, and
  the whole fades in and out. A `seed` draws the same one again. The
  change-ringing recipe leads into the bells with one. This closes
  [#1](https://github.com/ttm/music/issues/1), which asked for the bells'
  tuning and for this.
- **A mark for the package.** A trefoil knot, drawn from the first three
  partials of a tone. Two place the strand, `x = sin t + 2 sin 2t` and
  `y = 2 cos 2t - cos t`, and the third says which part passes over where
  it crosses itself. It is a sound too: with x on the left channel and y on
  the right, an oscilloscope in X-Y mode draws the strand. The mark heads
  the README and the documentation's sidebar, is the site's icon in a
  browser's tab, which had none, and stands over the name in the picture
  that previews a link to the package. The file is `docs/_static/logo.svg`,
  and tests compare it with the equation, and that picture with it.
- **Python 3.15 is supported.** The lint, the types and the suite run on it
  for every push, as they do on 3.10 to 3.14. Singing is the exception:
  praat-parselmouth, which `music[singing]` installs, has no wheel for it
  yet.
- **Every exported function names its types.** Thirty-five did not, `adsr`,
  `fade`, `localize` and `mix_many` among them, so a type checker let any
  argument through and knew nothing of the result.

### Changed

- **`print_peal` tells bells of two digits apart.** From eleven bells on,
  the row 1, 0, 10, 11 printed as `101011`, which is also a row of six. A
  space now parts the bells of such a peal, and its numbers line up from
  row to row. A peal on ten bells or fewer prints as it did.
- **The MCP server's `sing` asks an agent for whole semitones.** Its
  schema said numbers, and half a semitone was refused by the singer
  after the call, as outside the notes it knows.

### Fixed

- **`sing` holds a note as evenly as the voice it is made from.** The
  default backend has Praat lay a syllable's pulses down at the note's
  pitch, each on a whole sample, and espeak speaks at 22,050 Hz, where a
  period of the G at 196 Hz lasts 112.5. Its periods came out 112 and 113
  samples long by turns, which is a tone an octave lower, 20 dB under the
  voice; every held note had about as much in it that was none of its
  harmonics. The pulses are laid down at 176,400 Hz now, which leaves it
  34 dB under the voice or lower. Each note is nearer the pitch of its
  vibrato and its glides, too. A note of two seconds takes some 60 ms more
  to sing, and one of four seconds a third of a second.
- **`sing` sings a vowel that stands alone, and does not name it.** espeak
  spells out an accented letter that is a syllable by itself, so the "é" of
  "é-toi-le" was sung "e accent aigu", and the Portuguese word "é" was sung
  "é agudo", and so in Spanish, Czech, Greek and others. Both backends sing
  the vowel now. A capital without an accent keeps its name, for the song
  of the alphabet.
- **`sing` keeps the apostrophes and the accents of a pasted lyric.** The
  default backend dropped a curly apostrophe, and sang "I’ll" as "ill" and
  "we’re" as "were". It dropped the signs that write the vowels of Hindi,
  Bengali, Tamil and other scripts, and sang another vowel. And an accent
  that a text keeps apart from its letter was lost to both backends, which
  sang "ça" as "ka".
- **eCantorix sings the word of a short line, not "note track".** That is
  a label abc2midi writes in the score's MIDI, the way it writes the words,
  and with `backend="ecantorix"` the engine took it for the lyric of a line
  of one syllable, and on Ubuntu for the first of two. The length and the
  pitch were right, so no test had noticed. The engine is fixed at
  `music-4`, the revision this version is pinned to. `setup_engine()` clones
  it and, run again, now brings to it an engine that an earlier version
  cloned, which it used to leave as it was.
- **eCantorix sings in tune the notes a syllable is held over.** The first
  of them was right and those after it were not: in Amazing Grace the second
  note of "zing" came 213 cents sharp, and one of a syllable held over five
  notes nine semitones. The default backend sang them right. This is fixed
  at `music-4` too.
- **Both singers read a lyric's marks alike.** A syllable of punctuation
  alone is a rest, and eCantorix kept to it for a comma, but held the
  syllable before over the note of a `*`, said "and" for an `&`, and put
  every syllable after a `|` at the end. It lost what followed a `%`, or a
  number after a hyphen, and sang two syllables on one note after a "…" and
  in Hindi. The default backend read a tilde, with which ABC joins two words
  on one note, as nothing: "in~the" was sung "inth".
- **`effect="melt"` sings with espeak-ng in the eCantorix backend.** The
  melted voice is found in a copy of espeak's data, which was made under
  the name that espeak 1.48 looks for; espeak-ng looks for another, found
  no voice, and failed.
- **A line of notes can change to a waveform table of another length.**
  `note_with_vibratos_glissandos` and `note_with_vibrato_seq_localization`
  read every table of the line as if it had the first one's length: of a
  longer one they played only the beginning, over and over, and a shorter
  one raised an `IndexError`. Their documentation asked for tables of one
  size; now any will do.
- **A stimulus of no samples still checks its arguments.** Asked for a
  duration of zero, `modulated_noise` took a colour there is not, and
  `isochronic_tones` a ramp of infinite length.
- **A rhythm given as a generator of `freqs` had no durations.**
  `rhythm_to_durations` read it to check its entries, and found nothing
  left to convert.
- **`sing` warns where flite's rms voice would lose the melody.** With
  `backend="ecantorix"`, `effect="flite"` and `lang="rms"` every note comes
  out near one pitch, whatever pitch is asked of flite. The default backend
  sings in tune with that voice, and either does with `"slt"`.

### Deprecated

- **`convert_to_stereo`'s `sound_vector` and `stretches`' `x`,** which are
  `sonic_vector` now, as in every other routine. The old names still work,
  and warn.

### Maintenance

- **`pip install -e '.[dev,docs]'` installs all that the checks need,**
  where it took five extras more. `dev` brings the extras the suite and the
  examples import, and `docs` the ones the documentation renders with.
- **Every function names its types,** the package's own helpers included,
  and `mypy` fails on one that does not, but in `legacy/`.
- **Every mutation audit was run again,** in twenty-one areas, `ambience`
  the newest. Three of the defects above came out of them. Each mutant's
  tests have a temporary folder of their own now: two that ended together
  tidied pytest's at once, one failed at it, and its mutant was counted as
  detected whatever its tests had found.
- **CI answers in a third of the time.** The validations by SSTIM's own
  client have a job of their own, without the coverage measurement that made
  one job take eighteen minutes where the others took three.

### Documentation

- **The reference says what each routine does, and no longer what it used
  to do wrong.** Some sixty docstrings told both. What they told of the
  past was already here.

## [2.4.0] - 2026-12-24

### Note for anyone upgrading

- **Some calls return other samples, each where what they returned was not
  their equation.** They are a linear `adsr`, or `adsr_stereo`; an
  oscillator read at a phase below zero, which a negative `phase` or
  frequency gives; `isochronic_tones` where rounding had made some pulses
  longer than others; a `cross_fade` of no whole number of samples, now a
  sample longer; a `trill` whose last note had been dropped or whose notes
  began a sample off; and `localize2`, of a sound of an odd number of
  samples or with `method="brute"`. Each is described under *Fixed*. Any
  other call to them returns what it did, sample for sample.
- **`hrir` gives a measured response at the rate in use.** At 44.1 kHz it
  returns the measurement, as before. At another rate it returned that
  same measurement and now interpolates it, so its length changes: 558
  samples at 48 kHz. Pass `sample_rate=44100` for the measurements as they
  are, at any rate.

### Added

- **Measured responses at any sample rate.** The KEMAR responses are at
  44.1 kHz, and a sound at another rate was placed somewhere else by them,
  since the delay between the ears is counted in samples: a click from the
  right reached the far ear 0.67 ms after the near one at 48 kHz, and 0.33
  at 96, where the measured delay is 0.73. `hrir` interpolates the response
  to the rate in use, or to its new `sample_rate`. From 22,050 Hz up, over
  all 710 directions, the filter it returns is the one measured to within
  0.5 % of its largest gain, from 100 Hz to nine tenths of the lower
  Nyquist frequency.

- **The article's five symmetric scales, by name.** `music.scale` knows
  "chromatic", "whole tones", "minor thirds", "major thirds" and
  "tritones", from `eq:escSim`, and `music.SYMMETRIC_SCALES` holds them.
  They were the last of the article's equations that the package did not
  have.

- **A ring of bells can be tuned the way Tintinnalogia tunes it.**
  `music.bell_tuning(n, tenor=220)` returns the frequencies of `n`
  bells from the treble to the tenor: a major scale counted up from
  the tenor, continued past one octave when the ring is big enough,
  in equal temperament. The tests read the semitone gaps back off
  the frequencies and check them against every worked example the
  book gives, on 4, 5, 6, 8, 10 and 12 bells, and check the six-bell
  ratios against the ones issue 1 states. The change ringing recipe
  tunes its bells with it instead of by hand.

- **A command line turns a CSV column into a melody.** `music-sonify
  data.csv --column temperature --out data.wav` reads one column of a
  spreadsheet with the standard library's csv, sonifies each value with
  `music.mcp.Tools.sonify`, writes the result to the given WAV file, and
  prints the mapping it used so the sound can be read back as data. A
  missing column, a cell that is not a number or a mapping the tool
  refuses ends in one line on standard error, as argparse reports a bad
  option; the sonification recipe shows the command.

- **The Listen page says in words what each sound is.** A sentence
  before each player describes what is heard, so a reader who cannot
  play the clips, or uses a screen reader, can follow the changes in
  pitch, rhythm and tone.

- **A recipe plays Shepard tones.** `docs/recipes/shepard_tones.rst`
  renders the endless Shepard scale and Risset's continuous glide, with
  a notebook, and checks by measurement that the spectrum after twelve
  steps is the one before them.

- **The MCP server's `render_noise` renders noise in a band.** `band=
  (500, 2000)` keeps the components from 500 Hz to 2 kHz and nothing
  else; None for either edge leaves it open, from 0 Hz or up to the
  Nyquist frequency. An edge that is not a number, edges out of order,
  or one above the Nyquist frequency, which nothing could render, is
  refused in words. The tests draw the same noise with a band and
  without one and check that the band keeps the spectrum inside it and
  takes away the power outside. Noise without a band keeps the file
  name it had.

- **A recipe sets a just major third against an equal-tempered one.**
  `docs/recipes/temperament.rst` plays both chords, computes the beat
  between the tempered third's fourth harmonic and the root's fifth,
  8.73 Hz on a 220 Hz root, and measures it in the chord as played: a
  band pass around 1104 Hz leaves the two harmonics, and the tempered
  chord's loudness moves at that rate while the just chord's holds
  still.

- **A recipe measures echoes with an exponential sine sweep.**
  `docs/recipes/sweeps.rst` sweeps from 20 Hz to 20 kHz, passes the
  sweep through a room with two echoes and recovers its impulse
  response with Farina's inverse filter, each echo at its delay and
  gain; a distortion added before the room comes out as the harmonics'
  own responses, ahead of the room's and apart from it, where the
  sweep's equation puts them. The tests check that the filter's pulse
  is flat over the band the sweep covered.

- **An example rings bells that sound like bells.** `examples/bells.py`
  rings the Twenty All Over on bells built from five partials, the
  hum, prime, tierce, quint and nominal at the ideal ratios Lehr gives,
  5:10:12:15:20, each decaying exponentially at its own rate, the hum
  slowest; the bells are tuned by `music.bell_tuning`.
  `tests/test_bells.py` runs the example and measures one strike: each
  partial's spectral peak within a hertz of Lehr's ratio, and each
  partial's fall over 1.5 s within 2 dB of the fall its decay time
  implies.

### Changed

- **A long session is written without being held in memory.**
  `StimulationSession.write` renders and writes it in parts of at most 24 s
  at 44.1 kHz, each stimulus going on across a seam from where it was, and
  the file is the one it wrote before, byte for byte. Ten minutes of
  binaural beats peaked at 2.7 GB of memory and peak at 0.16, and an hour
  takes no more. `render` returns the same array, for a quarter of the
  memory. The noise of `modulated_noise`, and what a function of the
  caller's own returns, are still held whole; the documentation says how to
  split a long noise.

- **GitHub builds each release and uploads it to PyPI.** `publish.yml` runs
  on the version's tag, and PyPI trusts that workflow rather than a key that
  someone holds. Each file has an attestation of the commit it was built
  from, which PyPI shows beside it.

### Fixed

- **A linear ADSR decays to its sustain level.** With
  `transition="linear"`, `adsr`, and `adsr_stereo` through it, read the
  decibels of `sustain_level` as the amplitude the decay ends on: with the
  defaults the envelope fell from 1 to -5, five times full scale and upside
  down, and jumped to the sustain's 0.56. It falls to 0.56 now, as the
  article's `eq:adsr` has it. The MASS reference makes the same mistake,
  and a test written to see that `adsr` passes its arguments on had
  expected it. The exponential envelope, which is the default, is as it
  was.

- **A trill plays every note its duration holds.** `trill` compared the
  end of each note, with its fraction of a sample, with the whole samples
  of the duration, and dropped a last note that ended on a fraction:
  0.75 s at 4 notes a second, at 22,050 Hz, gave two notes and 0.5 s of
  sound, and gives three now. And 19 notes a second for a second at 8 kHz
  came out a sample short, by a rounding in binary. A note's end is
  counted as every duration in the package is.

- **A cross-fade overlaps exactly what it fades.** The fades were cut to
  the whole samples in `duration_ms`, and the overlap was one sample longer
  whenever it held a fraction of one. A sound crossfaded into itself with
  linear fades over 5 ms at 44.1 kHz, 220.5 samples, peaked half a percent
  over its level, and over 0.5 ms five percent. It stays level now.

- **Isochronic pulses are all as long as the duty cycle says.**
  `isochronic_tones` compared a phase with the duty cycle in binary
  fractions, and where a pulse ends exactly on a sample the comparison
  could go either way: at 10 pulses a second and a duty cycle of 0.4, 37
  of 50 pulses were a sample longer than the others.

- **An oscillator reads its table at the floor of its phase below zero
  too.** `eq:lut` takes the floor, and the cast that did it goes towards
  zero, which below zero is the entry after. `note_with_phase` with a phase
  of -2.5, or `note` at -440 Hz, read an entry late while the phase was
  negative: one of 16,384, or 0.0004 of a sine's amplitude at most, but a
  sample out where the table has a jump. The MASS reference does the same,
  and the test of that index computed what it expected by the same cast.

- **`localize2` moves the highest component of a sound of odd length.** An
  odd number of samples has one more pair of coefficients than was
  counted. The last one stayed in the middle while the others moved to a
  side, and with `method="brute"` was left out. That method also takes a
  sound of a single sample now, which had failed in numpy's words.

- **The singer names one missing part in the singular.** Without
  praat-parselmouth alone, `sing` said it needs praat-parselmouth, "which
  are not installed".

### Documentation

- **The count of the article's equations leaves none out.**
  `tools/article_coverage.py` read only the labels that begin with `eq:`,
  and the documents said that 46 of 47 were checked. The article labels 89:
  the four waveforms, the glissandi, the vibrato, the tremolo and the
  signals of AM and FM were among those left out. 88 are cited by a test
  now, and the other is a schema, which no test could settle.

- **The article's equations have a page, by number.** `docs/equations.rst`
  goes from each of the 88 equations the article numbers to what it states
  and the routines that compute it, and marks those the article prints
  differently. In the reference, each equation a docstring names is a link
  to its row, by its number.

- **Every routine that computes a sound displays its equation.** The seven
  stimuli, the localizations, the fades, the normalizations, `trill`,
  `gaussian_noise`, `bandlimited_note` and `bell_tuning`, among others,
  described theirs in words. A test holds any new one to it, and names the
  18 with none to display, such as those made of other routines.

- **The formula of a tuplet is the one computed.** `rhythm_to_durations`
  gave, for rhythms written as frequencies, the formula that belongs to
  those written as durations. The code had it right.

- **The reference gives each parameter once.** 71 of its 132 pages listed
  every parameter twice, the second time with nothing but its type. And an
  equation wider than a phone breaks into lines instead of running off the
  page.

- **The common problems include two of `setup_hrtf`'s.** On a Mac, the
  Python of python.org's installer fetches nothing over HTTPS until its
  certificates are installed, and on Windows there may be no `gzip`.

- **Every equation is named by the routine that computes it.** README and
  the site said that each routine states its equation, and many docstrings
  named none: those of the waveform tables, of the conversions of pitch and
  level, and of the notes that combine glissandi and vibratos, among
  others. They state them now, and a test holds the docstrings to the
  equations it checks.

- **More of the article's own errors are recorded.** `eq:sawTooth` repeats
  a sample late; `eq:specAM` expands a product of sines into sines, where
  it makes cosines; the equations of the reverberation leave out the sound
  itself; and four more are a step out in an index or a range. `eq:square`
  has the sign opposite to the table of the article's code, which the
  package follows. `DISCREPANCIES.md` has each beside what the package
  computes, and a test of it. The package had them right, and no sample
  changes.

- **A page shows how the fidelity is checked.** `docs/fidelity.rst`
  computes a note and a vibrato from the article's equations in a few
  lines of NumPy and finds the package's samples equal, says what the
  tests compare with what, and says what none of it establishes: that
  anyone else arrived at the same samples, that an equation is a good
  model, that a band is free of aliasing, or what a listener hears.

- **A page answers the common problems.** `docs/troubleshooting.rst` goes
  from a symptom to what makes it and what to do: a click between notes,
  a file at the wrong pitch, a level that changes on writing, a stereo
  array the wrong way round, aliasing, a long sound that runs out of
  memory, a script of one's own called `music.py`, and what each optional
  part needs. The tests run its code.

- **The notebooks run what their pages show.** Colab opens them from
  `master`, and they installed the last release, so the change ringing one
  failed on `bell_tuning`. They install the package from the repository.

- **The instructions for contributors work as written.** `.[dev,docs]`
  alone left the suite stopping while it collected, mypy failing and the
  documentation unbuilt, since CI installs more. README, AGENTS.md and
  RELEASING.md name every extra the checks need, and espeak-ng, and a test
  holds them to what CI installs. CONTRIBUTING.md gives the coverage gate
  as it is, in the command and not in a setting, the jobs CI has besides,
  and what a new example, recipe or page has to come with.

- **The stimuli's docstrings keep to what is in the signal.** Where they
  said what a sound does to a listener they say what the samples hold, or
  give SSTIM's definition as SSTIM's. `amplitude_modulation` gives the
  amplitudes of its carrier and sidebands, and `spatial_motion` says it
  sweeps between two directions, where it said it orbits.

- **A third error in the article's cosine sum is recorded.**
  `eq:reconsCompleta` stops one pair of coefficients short, as the
  article's errata say; `DISCREPANCIES.md` has it beside the other two,
  and the test of that equation shows what is lost.

- **The tutorial chooses a waveform and reads a file.** A note's table is
  its timbre, `note` reads a triangle, and the tutorial said neither. It
  also leads on to the recipes and the pages added since it was written.

- **The guide to the API covers more tasks,** among them noise, filters,
  a moving pitch, a place in space, scales and change ringing; and the
  reference has a section on the package's three commands.

- **The MCP server's tools are documented as Python.** `music.mcp.Tools`,
  `measure` and `level`, which the recipes use, are in the reference, on
  the page about AI agents.

- **Signatures name their default tables.** The reference printed the ends
  of an array of 16,384 numbers where it now says `WAVEFORM_TRIANGULAR`.
  And 44 docstrings gained a See Also.

- **The documents about the package say what is so now.**
  `RECONCILIATION.md` no longer counts 12 equations checked,
  `DISCREPANCIES.md` points to the article's published errata rather than
  to a patch, `ASSESSMENT.md` no longer gives closed issues as open or
  every module as audited, and `ROADMAP.md` opens with the tasks that are
  open, in order of priority.

### Tests

- **Every option of every routine that makes a sound is compared with its
  equation.** `tests/test_documented_equations.py` computes the equation
  each docstring displays apart from the package, on tables of random
  entries, at three sample rates and with lengths counted in exact
  fractions. The comparison found the five defects above that follow the
  linear `adsr`, each at an edge the tests of the defaults did not reach.
  An option that nothing there compares fails a test.

- **The mutation audits cover the modules added since 2.3.2.**
  `music/sonify.py`, `music/structures/tuning.py` and `music/__main__.py`
  are each in an area, and the bands of `render_noise` were measured with
  the rest of the MCP server. What the audits left standing has a test, or
  a reason in `MUTATION_AUDIT.md`.

- **CI tries Python 3.15.** Its job is on trial, and fails nothing if it
  fails. The classifiers name 3.15 once the suite passes on it. The one test
  that failed there quoted Python's words for a command that fails, which
  3.15 changed, and now takes them from Python.

- **What others serve is checked every week.** A scheduled workflow fetches
  the KEMAR measurements and runs the tests that read them, which skip in
  every other job, and follows every link in the documentation. No push
  waits for it, since a server that is down is no fault of a change here.

- **42 more of the article's equations are cited by a test that checks
  them.** Two had one that did not say so. The others are written out in
  NumPy and compared with what the package renders: the waveforms, a
  glissando by ratio and by step, a transition of level, a vibrato, a
  tremolo, FM and AM sample by sample, and the pairs a real signal's
  spectrum is made of. So is the linear form of `eq:adsr`, of which only
  the exponential one was checked.

- **A test of the MCP server is skipped where its extra is missing,** as
  its neighbours are, rather than failing.

## [2.3.2] - 2026-12-13

### Changed

- **Descriptions are written in SSTIM 0.21.0, and validated against it,**
  where 2.3.1 named 0.20.0. `SSTIM_VERSION` says so, and
  `validate_sstim` and `tools/sstim_interop_check.py --official` check
  against it unless asked for another release. 0.21.0 removes, renames
  and deprecates nothing. It adds `sstim:relativeQuantity`, the quantity
  a subject-relative magnitude sets, which the package refuses on a node
  it reads, as it refuses every SSTIM term it does not render; and three
  rules, one of them that a channel's rate lie within the frequency
  extent of a signal it renders. The seven stimuli, a session, a planned
  session and the descriptions written elsewhere among the fixtures
  conform under it, with SSTIM's validator 0.2.0, the oldest the `sstim`
  extra accepts, and 0.5.1 alike.

## [2.3.1] - 2026-12-13

### Added

- **An MCP server lets AI agents synthesize with the package.**
  `pip install 'music[mcp]'` installs `music-mcp`, which offers nine
  tools to Claude, Codex, Copilot and any other MCP client: notes,
  noise, the seven auditory stimuli, sessions, SSTIM descriptions,
  singing and sonification, each written to a WAV file, plus music
  theory and the measurement of any file. An agent cannot listen, so
  every render answers with measurements of what was written: its
  length and level, each channel's strongest frequency, and how fast
  and how deeply its loudness moves. The tests check those against
  stimuli whose answer is known, a binaural beat's 195 and 205 Hz among
  them, and a mutation audit of the server, the package's twentieth
  area, reviewed every mutant they leave alive. It found the measures
  misled by an offset, which named a tone with one as a hertz and as
  moving at its own frequency; both now take the offset away first.
  Renders are levelled to −20 dBFS RMS, named for what was asked, and
  refused past ten minutes or out of range with the reason; the two
  tools that write nothing say so to the client. Its methods are
  `music.mcp.Tools`, for programs without a client. The
  [AI agents](https://ttm.github.io/music/agents.html) page configures
  each client.

- **Seven recipes, each answering a question a search would ask.**
  Binaural, monaural and isochronic beats; auditory stimuli for PsychoPy
  with their SSTIM descriptions and a BIDS events table; test signals
  with a known pitch at every sample; data sonification; spatial audio;
  singing; and change ringing on bells tuned as *Tintinnalogia* tunes
  them. Each plays its sounds on the page and in a Colab notebook, and
  `tests/test_recipes.py` runs every block in order. Writing them found
  that a band-limited sawtooth rings past full scale, which
  `normalize=False` rightly refuses; the page now halves it first.

- **Files for agents that work on or with the package.** `AGENTS.md`
  gives a coding agent the checks and the rules of `CONTRIBUTING.md`;
  a Claude Code plugin, `claude plugin marketplace add ttm/music`, adds
  the server and a skill on using the package, whose examples the tests
  run; and the documentation serves `llms.txt`, a map of its pages for
  language models.

- **A form for sharing what was made with the package.** A piece, a
  stimulus set, a sonification, a paper or a course can be shared from
  GitHub's New issue page, saying whether the documentation may link to
  it and name its maker. The Listen page ends by inviting it.

### Changed

- **The package says what it is for, and what it is not.** The README
  and the documentation's first page have a section on it: work where the
  sound must be exactly what was specified, in science, art, teaching
  programming and sound, the testing of audio software and products; and
  not real-time synthesis, analysis, notation, a generative model or a
  medical device, with the packages to use instead where there are some.
  The README had said the package was "primarily intended for artistic
  use, psychophysics experiments and data sonification", which left out
  teaching, testing and products. The package's docstring, the Zenodo
  description and `CITATION.cff`'s abstract say it too.

- **The installed-wheel check runs the quickstart PyPI shows, and
  `music-mcp`.** Release builds and CI's wheel job run the first Python
  block of the wheel's own description, the README's chromatic scale, in
  an empty folder with no audio device or optional extra. The standard
  library then reads the WAV back: mono, 44.1 kHz, about 3.25 seconds, no
  silent note. They also run the command the wheel declares, which must
  be `music-mcp` and answer `--version` with the wheel's own version.
  `tests/test_readme.py` ran that block from the checkout, and the
  server's tests import it from there; nothing ran either from a built
  wheel.

- **The `sstim` extra accepts every SSTIM validator from 0.2 on,** where
  2.3.0 accepted only 0.2. With 2.3.0, `pip install sstim 'music[sstim]'`
  installed SSTIM's 0.2.1 client, without the term search, the
  `Stimulus` builder, the validation options and the starter graphs its
  later releases added. The client has released weekly, and a cap went
  stale the day it was raised, so there is none; a weekly workflow runs
  the SSTIM tests, live, against its newest release instead. The
  descriptions the package writes, and the ones written elsewhere among
  its fixtures, conform to SSTIM's Full profile under the validator's
  0.2, 0.3, 0.4 and 0.5.1 alike.

- **The SSTIM interoperability checker identifies the exact input it renders.**
  It reads the Turtle once, records its SHA-256 digest, and reports the
  frozen release used for validation separately from the package's own
  SSTIM version. `--sstim-version` selects that release with `--official`.
  The SSTIM documentation also links to the project's directory entry.

- **The listening notebook closes with where to read further, how to cite
  the package and who supports it.** GitHub's New issue page offers
  commissioned work through BioSynCare, and the documentation's Install
  section names `python -m music`.

### Documentation

- **`trill` and `note_with_doppler` say how long their sounds are.**
  `trill` returns as many whole notes as fit in its duration, so that
  none is cut short, and nothing where not even one fits; its docstring
  had called the duration a maximum without saying why. The stereo output
  of `note_with_doppler` is longer than its duration by the initial
  interaural delay, which its docstring had said only of
  `number_of_samples`.

### Maintenance

- **Reports from the issue forms are labelled.** The forms for something
  that raises and for a wrong result asked GitHub for a `defect` label,
  which the repository has never had, so GitHub applied none; they now
  ask for `bug`.

## [2.3.0] - 2026-11-30

### Added

- **`python -m music` says what is installed, where to read about it,
  how to cite it and who supports it.** It prints the version, the
  project's links as the installed metadata lists them, the article the
  package implements, and the credit. `help(music)` prints the authors and
  the credit too, under AUTHOR and CREDITS.

### Changed

- **The package credits BioSynCare, which now supports its
  development.** The README carries its logo and a badge, names it under
  Further information, and its Support section lists what BioSynCare
  offers institutions and companies: teaching, consultancy, help in
  projects and companies, commissioned features, talks, reviews of code,
  and partnership in research. The documentation credits it in its
  sidebar, in the footer of every page, in a Support section on its first
  page and in the tutorial; and so do the package's docstring, its links
  on PyPI, `CITATION.cff`, `FUNDING.yml` and the footer of every release
  note. The
  Zenodo record lists BioSynCare.com first among the author's
  affiliations, where it came fourth, and BioSynCare as a sponsor:
  `tools/zenodo_sync.py` sends a name `.zenodo.json` lists as an
  organisation as one, where it sent every name as a person's.
  `tests/test_credits.py` lists every place, so a change to the credit is
  one decision.
- **The author's affiliations now include Æterni Anima.** It comes second,
  after BioSynCare.com, in `CITATION.cff` and in the Zenodo record. Æterni
  Anima is the informal group, led by the author since 2020, that develops
  BioSynCare.

## [2.2.0] - 2026-11-28

### Added

- **A syllable can be held over several notes,** as ABC writes a
  melisma: an underscore after it for each note more, "A-ma-zing_ grace",
  and in the middle of a word "Si-_lent", or "Si_-lent". The psola
  backend says it once, at espeak's own speed, and holds its vowel
  through its notes, gliding from each to the next over a tenth of a
  second, or half the shorter of the two where that is less, under one
  vibrato, with its last consonants at the end of its last note; it is
  sung as loud as its first. Said slower, as a syllable is for a long
  note, its consonants grew with it and filled its last note: the "ns"
  of "once", held from D down to B, filled most of the B, sung 51 cents
  sharp. Measured over the four songs below and Silent Night, every
  note the psola backend holds a syllable over is within 21 cents of
  its pitch.
  `held_syllables` gives each syllable of a lyric with the number of
  notes it is sung over, and `sing` refuses an underscore with no
  syllable before it to hold, with either backend, before it looks for
  either. eCantorix sings a held syllable as one saying bent from note
  to note, which its own documentation calls poor quality, and bends
  each note after the first from where the last bend left the pitch:
  the second note of "zing" comes out 213 cents sharp. That is the
  engine's, and is not fixed here.

### Changed

- **The singing examples sing songs people know, in four languages,**
  where they sang nursery rhymes. `singing_demo.py` sings the first line
  of Amazing Grace; `singing_backends.py` its first verse, the first
  eight bars of Beethoven's Ode to Joy, to Schiller's words, the first
  three lines of Le Temps des cerises and the refrain of Funiculì,
  funiculà, in Neapolitan, in a woman's voice; and `singing_effects.py`
  the first two lines of Silent Night. The README, the tutorial, the
  Listen page and its notebook, and `sing`'s own examples sing them too.
  All are long out of copyright, and the melodies are those of the
  scores in their Wikipedia articles, a syllable held where a slur holds
  it.
- **`sing()` called with nothing sings the first line of the Ode to
  Joy,** to Henry van Dyke's English words of 1907, "Joyful, joyful, we
  adore thee", where it sang Mary had a little lamb. It is sung in 4/4 at
  120 quarters a minute, the defaults every call keeps unless it gives
  its own, which are as they were: Amazing Grace, in 3/4 at 80, would
  have changed them for every call that leaves them out.

### Fixed

- **eCantorix sings a score written in eighths at its tempo.** abc2midi
  reads a bare `Q:160` as 160 quarter notes a minute, whatever `L` is,
  where ABC and the psola backend read 160 units of `L`: with
  `L="1/8"`, eCantorix sang in half the time. The score it sings now
  gives the tempo with its beat, `Q:1/8=160`.
- **eCantorix sings each syllable on the note the psola backend does.**
  abc2midi drops what a syllable begins with up to its first letter
  after a hyphen, and after a held syllable unless a space came before
  that one, so a rest written as a comma after a held syllable was
  dropped, and eCantorix sang the next word on the rest's note and every
  syllable after it a note early. A tilde, which ABC reads as a space
  within a syllable, now goes before each rest in the score eCantorix
  sings, as `abc_lyric` writes it. And a hyphen right after an
  underscore is moved before it, "Si-_lent": abc2midi read "Si_-lent" as
  "Si" held and then an empty syllable, which eCantorix held "Si" over
  too, a note more than the psola backend.

### Tests

- **Held syllables, read, said and sung:** with espeak and Praat stood
  in for, which notes each syllable is sung over, at what speed it is
  said, the glide and the vibrato it is handed, and how loud it is; and,
  in the singing job, a score with held syllables and a rest after one,
  every syllable of which both backends sing on its note, and every held
  note of which the psola backend sings in tune, and a score in eighths
  that both sing at its tempo.
- **The singing area of the mutation audit was measured again,** over
  held syllables. Its first run left ten new mutants alive. Four the
  tests were too weak to tell, and now tell: the width of a glide that
  the note before or after it narrows, which was tried only at a
  glide's ends and middle, and a held syllable's notes counted from its
  own start when it does not begin the line. Three were in code that
  could not be wrong, which is gone. The three that survive are the
  kinds `MUTATION_AUDIT.md` accepts, and one it accepted, the tremolo at
  its default rate, is detected now, by a test that sets another rate.

### Maintenance

- **`tools/score_singing_asr.py` hears a held syllable's word:** it
  scored the words of a lyric with the underscores left in them, so
  "Amazing_" was never heard.
- **The release gate reads a subject in Zenodo's copy of its vocabulary
  when the vocabulary itself does not answer.** GEMET went down with the
  rest of the European Environment Agency's servers on 27 November and
  stayed down, and its one concept stopped this release's gate after
  everything else had passed. `tools/verify_subjects.py` now looks a
  MeSH or GEMET identifier up in Zenodo's own copy of that vocabulary,
  the entry the record's subjects link to, when the vocabulary gives no
  answer at all, no connection or a server error on every try, and says
  which source confirmed it. A vocabulary that answers is never
  overruled, a different label still fails, and a subject neither
  confirms still stops the release.

## [2.1.0] - 2026-11-20

### Note for anyone upgrading

- **Some calls that wrote a wrong file, or returned a wrong sound, now
  raise instead.** `write_wav_mono` refuses a stereo sound, and
  `write_wav_stereo`, `write_audio`, `normalize_stereo` and `adsr_stereo`
  refuse more than two channels; `convert_to_stereo` folds more into two
  when that is what is wanted. `mix_with_offset` refuses an offset that
  reaches back past the start of the first sound, `Sequencer.add_note` a
  duration that is negative or not finite, and `sing` a duration written
  as a string ABC cannot read. Each says what it was given. `adsr_stereo`
  and `write_wav_stereo` give a mono sound to both channels, where one
  returned two bare envelopes and the other wrote one channel when it did
  not normalize.
- **Some calls that failed in Python's words, or numpy's, now fail in the
  package's, as `ValueError`.** A duration that is NaN or infinite is
  refused by every routine that counts one, where infinity was an
  `OverflowError`; `iir` refuses an empty `a`, or a number where `a` or
  `b` belongs, which were an `IndexError` and a `TypeError`; and
  `mix_stereo`, `mix_many`, `louds` and `tremolos` refuse what each
  cannot take, where they failed on a broadcast, a subscript or an
  index. `louds` also takes one `trans_devs`, `alpha` or `method` for
  every transition, and `mix_many` an array of offsets.
- **`setup_hrtf` refuses a directory that holds anything but the
  measurements,** where it deleted it to put them there: give it a new
  or an empty directory, or one it filled before. On a Python whose
  `tarfile` cannot filter what it unpacks, before 3.10.12 and 3.11.4, it
  says so before downloading, where it failed with a `TypeError` after.
- **A count of samples that is not a whole number is refused,** where
  each routine read one its own way. A whole count is taken in any type,
  `5.0` and NumPy's integers included; `number_of_samples=5.5`, NaN,
  infinity or a boolean is refused by name, as is an offset of 1.5
  samples to `mix_with_offset`. An oscillator refuses a frequency, a
  depth or a position that is NaN or infinite, where it returned a
  constant read from its table, or a sound of NaN.
- **The four default waveform tables are read-only,** `WAVEFORM_SINE`,
  `WAVEFORM_SAWTOOTH`, `WAVEFORM_SQUARE` and `WAVEFORM_TRIANGULAR`:
  scaling one in place raises, where it changed every routine's default.
  A table to change is a copy, `WAVEFORM_SINE * 0.5`, or a new one from
  `waveform_table`.
- **The stimulation routines refuse a carrier the sample rate cannot
  hold,** at or above the Nyquist frequency, and the beats a tone below
  zero, as SSTIM's descriptions were refused them already. A
  `StimulusPhase` refuses a duration, a ramp or a gain that is NaN or
  infinite, and a `StimulationSession` such an end ramp.

### Changed

- **Descriptions are checked against SSTIM 0.20.0,** the
  published-protocols release, which removes and deprecates nothing.
  Every description the package writes -- each of the seven stimuli, a
  program of phases and a planned session -- conforms to its Full
  profile, and so do the descriptions other tools wrote that the tests
  read, checked against the release itself. `validate_sstim` validates
  against it unless given another version.
- **The terms 0.20.0 added that would change a stimulus are refused when
  read, not ignored:** a channel's initial phase, randomly timed onsets,
  a level at a stage of delivery and an adaptive control law, as every
  term the package does not render already was. The ordered segments it
  added belong to a published protocol's schedule, which must cite the
  framework or the paper it comes from, so a session is still written as
  a program in the package's terms.

### Fixed

- **`adsr_stereo` returned two bare envelopes for a mono sound.** It read
  the sound's first two samples as its channels, took each for "no sound
  given", and built two envelopes of the default two seconds: the sound
  was nowhere in what came back. A mono sound, or one written as a single
  row, is now shaped in both channels, as `normalize_stereo` already took
  one, and a third channel is refused rather than dropped.
- **The writers wrote files their names say they do not.**
  `write_wav_mono` wrote a stereo sound as a file two frames long, in as
  many channels as the sound had samples, because soundfile reads an
  array's second axis as its channels, and failed on one longer than the
  1,024 channels libsndfile allows with "Format not recognised"; it
  refuses one now, saying what it was given, and takes a single row as
  the one channel it is. `write_wav_stereo` wrote a mono sound in two
  channels when it normalized it and in one when it did not, and now
  always writes two; a single row stopped it, and `normalize_stereo`,
  with an `IndexError`, and is mono now. Three channels were written as
  a stereo file of three, the first two normalized and the third as it
  was, and are refused, by the writers and by `normalize_stereo`.
  `write_audio` chooses its writer by the channel count, so a single row
  is written as one channel.
- **`sing` with eCantorix blamed a wrong melody on a missing engine.** It
  wrote the score only once it had found the engine, so with none
  installed, a duration too few or a note out of range was reported as
  the engine missing, though the docstring says these are checked first.
  Both backends now check the score before anything else. A duration
  written as a string went into eCantorix's score unread, `"x"`, `"0"`
  and `"3/0"` as they were, and the psola backend failed dividing by zero
  on the last. Each is refused now, as a length ABC cannot read or one of
  no time.
- **`mix_with_offset` failed in numpy's words for an offset past the
  start.** A negative offset reaching back further than the first sound
  is long was read from the end of the mix, as a negative index is, and
  stopped at a broadcast. It is refused, saying how far back an offset
  can reach, and an offset back to the first sound's start starts the two
  together, as it did.
- **`Sequencer.add_note` accepted a negative or an infinite duration.** A
  negative one rendered no note, without a word, and NaN and infinity
  failed when the sequence was rendered, far from the call that gave
  them. They are refused where they are given, as a start already was.
- **`bandlimited_note` accepted any waveform for a render of no
  samples,** since the name was read only where the table is built. It is
  checked with the other arguments.
- **Two messages named what is not there.** `noise` refused a colour it
  does not know by telling the caller to "Set ntype", the parameter's
  name before it was `noise_type`; it names `noise_type` now, and what it
  was given. `PlainChanges` warned that "peals are the same if there are
  1 hunts less", and now says how many hunts ring the same peal as how
  many.
- **The package configured the program's logging.** `mix_with_offset`
  and `read_audio` said what they were doing through `logging.debug`,
  which speaks for the root logger and gives it a handler when it has
  none. So the first mix, or the first file read, configured logging for
  the whole program, and a script that called `logging.basicConfig`
  afterwards found it did nothing: the level and the format it asked for
  were dropped, and its own INFO lines with them. Neither logs now, and
  a test refuses a module that speaks for the root logger.
- **The band-limited oscillators and `render_oversampled` refused NumPy's
  integers.** They asked `isinstance(value, int)`, so a rate read out of
  an array, or a count or a factor that came out of one, was refused in
  words that were true of it: 48,000 "must be 8000 to 192000 Hz". A whole
  number of NumPy's is taken as Python's is, as `set_sample_rate` already
  took one, and the generator `render_oversampled` calls is handed
  Python's; a boolean is refused still. Nor do the two oscillators that
  take a phase refuse one in NumPy's single precision, or one of its
  integers, any more.
- **`louds` read a method given as one string a letter at a time.**
  `method="linear"` was refused as `'l'`, `alpha=2` was "not
  subscriptable", and a fourth duration ran off the end of whichever
  three-entry default was left alone, as "tuple index out of range". One
  value now serves every transition, as `adsr` takes one `alpha` for its
  stages and `pan_transitions` one method for its moves, and an argument
  with too few entries is named. `tremolos`, whose defaults are laid out
  for two lines of three and four segments, names the argument without a
  segment, where it failed on the first default a layout outgrew.
- **`mix_stereo` refused a third channel in numpy's words,** a broadcast
  between a pair and a triple, even when given no second sound. It
  follows the rule the other routines that keep two channels follow: a
  mono sound, or a single row, in both, and more refused, with a pointer
  to `convert_to_stereo`.
- **`mix_many` failed on an array of offsets.** It asked `if offset:`,
  and numpy will not give an array one truth value. It takes any
  sequence now, and refuses by name a number, more offsets than sounds
  and a negative offset, which failed as "'int' object is not iterable",
  "list index out of range" and "negative dimensions are not allowed". A
  sound past the end of the list has no offset, as the docstring now
  says, and an offset is the silence put before a sound, which `end`
  then aligns as it aligns the rest.
- **`iir` failed on an empty feedforward array as numpy's `IndexError`.**
  The path short filters take, which 2.0.0 added, reads `a[0]` first;
  the loop it stands in for gave silence. An empty `a`, or a number or a
  matrix where `a` or `b` belongs, is refused by name.
- **A duration of NaN or infinity reached `math.floor`,** which said
  "cannot convert float NaN to integer", naming neither the duration nor
  the rate, and raised `OverflowError` for infinity, which a caller
  catching `ValueError` missed. `sample_count`, which counts every
  duration, refuses both in its own words.
- **SSTIM refused a rate, or a limit on samples, in NumPy's integers,**
  as "must be an integer", which it was: `to_sstim_graph`, the readers
  and `render_sstim` asked `isinstance(value, int)`, the question the
  fix above took out of the band-limited routines. They read whole
  numbers by `_rate.whole` now, and a description written at
  `np.int64(48000)` is the one written at 48,000.
- **`CanonicalSynth` rendered 0.35 s a sample short.** It counted a
  note's samples as the floor of the binary product, which 2.0.0
  replaced everywhere else with `sample_count`: 15,434 samples where
  `note()` renders 15,435, for ten durations of whole milliseconds under
  two seconds. Its notes and its tremolo count as every routine does.
- **`setup_hrtf` deleted the directory it was given.** The measurements
  were unpacked beside it and moved into place over whatever stood there,
  so a folder of one's own given as `directory`, or as `$MUSIC_HRTF_DIR`,
  was deleted with everything in it, `force` or not. It refuses one that
  holds anything but the measurements, or the part of them a fetch that
  did not finish left, before anything is downloaded, as `setup_engine`
  refuses a directory that holds no engine. A Python whose `tarfile`
  cannot filter what it unpacks is told so before the download, where
  the call failed with a `TypeError` after it.
- **`Sequencer.render` cost the square of the piece's length.** It grew
  the mix by a copy for every note, each the length of everything before
  it: 2,000 notes in a row, 200 s of audio, took half a minute, a tenth
  of a second of it synthesis. The mix is made once, at its final length,
  and each note added where it starts: the same piece, bit for bit, in a
  seventh of a second.
- **`mix_many` held a copy of the whole mix for every sound.** Each sound
  was padded to the mix's length and the copies summed, so 600 notes of a
  tenth of a second, at their offsets across a minute, held some 12 GB and
  took 25 seconds. The mix is made once and each sound added where it
  lies: the same mix, bit for bit, in a hundredth of a second.
- **A count of samples was five different things.** `note` and the
  envelopes handed `number_of_samples` to `np.arange`, which rounds a
  fraction up, so 5.5 rendered six samples; `silence`, `gaussian_noise`,
  `bandlimited_note` and the stimulation routines cut it down to five;
  `adsr`, `noise` and the sequence routines refused even 5.0, in numpy's
  words; and `render_oversampled` refused 5.0 in its own. A note and the
  envelope made for it, asked for one count, could differ by a sample.
  Every routine reads a count by one rule now: a whole number of any
  type, and no fraction.
- **The sequence routines read a negative count as a slice's end.**
  `note_with_vibrato_seq_localization` and `note_with_vibratos_glissandos`
  fit their render to `number_of_samples` by slicing it, and a negative
  end counts back: -5 gave all but the last five samples of the render,
  635,035 of them for the defaults, where every other routine gives none.
  They give none, and read the count before they render, where a count
  that was no count was refused by the slice, after the render.
- **`adsr` failed on a negative duration in numpy's words,** "negative
  dimensions are not allowed", where every other envelope answers one
  with no samples. It does too.
- **An oscillator at a frequency of NaN returned a constant.** Each reads
  its table at the whole part of a phase, and NaN and infinity cast to
  the most negative integer, one entry at every sample: `note(nan)` was a
  flat line read from the table, finite and plausible, with numpy's
  "invalid value encountered in cast" for the only notice. The
  glissandos refused such frequencies already; every reading of a table
  does now, for a frequency, a depth or a position that leaves its phase
  no number.
- **`Sequencer.add_note` took a frequency of NaN,** and the sequence
  failed only when it rendered, by the oscillator's refusal, which cannot
  say which note it was rendering. It refuses a `freq`, a `vibrato_freq`
  or a `max_pitch_dev` that is NaN or infinite where the note is added,
  as it refuses such a duration.
- **An oscillator returned its table's type.** A table of float32 gave a
  note of float32, and a table of integers a note of integers, where each
  is annotated to return float64; one of them read its tables as float64
  already. Each reads the table its note is made of as float64 now.
- **`louds` and `tremolos` refused one number where a sequence belongs in
  Python's words,** that an int "has no len()" or "is not iterable".
  They name the argument and the layout they take.
- **A sound with its frames in rows was told to fold its channels.**
  soundfile reads a file a frame to a row, so a second of stereo read
  with it, `(44100, 2)`, is 44,100 channels of two samples here, and the
  routines that keep two channels refused it with the advice to fold
  them with `convert_to_stereo`, which made it two samples. They say its
  transpose may be the sound, and `convert_to_stereo` says so as it
  folds one.
- **Scaling a default table in place changed every routine.**
  `quiet = music.WAVEFORM_SINE; quiet *= 0.5` halved the default depth of
  every vibrato and tremolo after it, since every routine given no table
  reads one of the four, and nothing said so. They are read-only now.
- **The stimulation routines rendered a carrier above the Nyquist
  frequency folded back.** A carrier of 5,000 Hz at 8,000 Hz sounded at
  3,000, and a beat whose lower tone fell below zero beat at another
  rate: a carrier of 3 Hz and a beat of 10 gave tones of -2 and 8 Hz,
  which beat at 6. SSTIM's descriptions were held to these bounds, and
  the routines that render them are now.
- **A session took NaN and failed only when it rendered.** A duration,
  a ramp or an end ramp that was NaN or infinite passed the check for a
  negative value, as NaN compares false to everything, and the session
  failed in Python's words, "cannot convert float NaN to integer", when
  it rendered; a gain of NaN rendered a session of NaN. Each is refused
  where it is given.
- **An infinite sample written as it was given was told to scale
  itself.** With `normalize=False` it was refused as a level past full
  scale, "scale it into [-1, 1] first"; it is refused as NaN is, as no
  sample at all.

### Tests

- **A docstring's prose may name as a keyword only an argument its
  routine takes.** `tremolo` told a reader to set `fa=0` or `dB=0`,
  `noise` documented `ntype=3.5` and `fade` ignored `alpha` if
  `transitions="linear"`: names they had once, or never. The Parameters
  sections were checked against the signatures, and the prose around them
  was not; `tests/test_docstring_signature.py` checks both now, leaving
  out the examples and the mathematics, where `name=` belongs to another
  routine or a sum.
- **The ten areas of the mutation audit whose code this changed were
  measured again,** over that code. A first run found casts to `float64`
  that the new channel helper made twice, which went, and that
  `mix_with_offset`'s debug logging, whose mutants the `utils` audit had
  accepted, configured the caller's logging: see Fixed. Of the 8,591
  mutants the second run made, the 328 that survive are the kinds
  `MUTATION_AUDIT.md` accepts. Twice a mutant it accepts as equivalent
  was counted as detected in a run of eight workers and survived every
  run of its own; the file says so, and counts both as surviving.
- **Nothing in the package speaks for the root logger,** which a test
  checks of every module, and a program that mixes a sound and then
  configures its logging gets the configuration it asked for.
- **A NumPy integer is a whole number to every routine that takes one,**
  and `_rate.whole` is the one rule: a boolean, a float and a string are
  refused by it.
- **The six areas of the mutation audit whose code the second reading
  changed were measured again,** `foundations`, `utils`, `envelopes`,
  `filters`, `legacy` and `sstim`, over that code. A first run found six
  mutants that made `tremolos`' refusal name another argument, which no
  test refused through, and one survivor the file had accepted that is
  not equivalent: `mix_stereo` padding no second sound to one sample, so
  that an empty sound mixed alone came back one sample long. Tests detect
  them now. Of the 7,378 mutants of the latest runs, the 729 that survive
  are the kinds `MUTATION_AUDIT.md` accepts.
- **A test's comment misread the offsets it pins.** It explained
  `mix_many_with_offsets`' 22,055 samples by the second vector's delay,
  rounded "twice over"; the offset delays the vector before it, as the
  docstring says, five samples from 22,050, and the test now says where
  each vector lands.
- **The three areas of the mutation audit whose code the third reading
  changed were measured again,** `sequencer`, `utils` and `hrtf`. A first
  run found one mutant every test let through: `mix_many` skipping its
  conversion to stereo, which its new mix survives whenever a stereo
  sound comes first, as one did in every test. A test with a mono sound
  first detects it. Of the 1,498 mutants of the latest runs, the 78 that
  survive are the kinds `MUTATION_AUDIT.md` accepts.
- **Every routine that takes a count is held to one rule,** by tests
  that find the routines with a `number_of_samples` themselves, so a new
  one is held to it too; and every oscillator is held to refusing a
  phase that is no number.
- **The nine areas of the mutation audit whose code the fourth reading
  changed were measured again,** `foundations`, `oscillators`,
  `envelopes`, `filters`, `noises`, `stimuli`, `bandlimited`, `utils` and
  `sequencer`. A first run found two gaps, both in the new code: reading
  a vibrato's or a modulation's table as float64 changed no sample a test
  made, nor any of a two-second vibrato, and is left to the table a note
  is made of; and the edge of the hint for a sound with its frames in
  rows, which a test now asks about. The new tests detect eight mutants
  earlier runs accepted, and each was detected again alone. Of the 6,336
  mutants of the latest runs, the 221 that survive are the kinds
  `MUTATION_AUDIT.md` accepts.
- **The test of a new thread's rate holds on every interpreter.** It
  said a new thread starts at 44,100 Hz, which a Python 3.14 run with
  `-X thread_inherit_context=1` does not do, nor the free-threaded
  build, which runs so by default. It expects what the interpreter does,
  a test runs both ways on 3.14, and another holds what keeps two threads
  apart either way: a setting never reaches a thread already running.
- **The three areas of the mutation audit whose code the fifth reading
  changed were measured again,** `stimuli`, `export` and `utils`. The
  first run found no gap. The new tests detect nine mutants earlier runs
  accepted -- the message of the writers' refusal of NaN, which a test
  now pins, and the cast of a phase's increments to float64, which a
  float32 vibrato table now needs -- and each was detected again alone.
  Of the 2,531 mutants of the latest runs, the 134 that survive are the
  kinds `MUTATION_AUDIT.md` accepts.

### Maintenance

- **`notes.md` is gone.** Its list was done -- the comparison with
  MASS, the split into subpackages, the examples -- but for an article
  describing the package, which the README lists under Plans.
- **Leftovers are gone from the code:** commented-out lines in
  `note_with_doppler`, `note_with_vibrato_seq_localization` and `Peals`,
  a stray `def sing(...)` comment in `perform.py`, and the
  brainstorm at the end of `pan_transitions`' notes. `noises` imports
  `normalize_mono` from beside it rather than through `import music`, a
  package half imported when the module is, and `note_with_doppler`'s
  mono branch keeps its distances in `distance`, not in `duration`, the
  name of a parameter. `perform.py`, run as a script, prints how many
  samples it sang, where it logged "finished" at a level nothing showed.
- **More leftovers are gone:** commented-out code in `localize2`,
  `rhythm_to_durations`, `Being.stay`,
  `InterestingPermutations.get_alternating` and `Notes.make_dict`, among
  it a question to nobody, "should match self.seqsize ?". One note in
  `localize2`, on why it doubles no coefficient, stays as a sentence.

### Documentation

- **The pages tell search engines and link previews what the package
  is.** Every page's title named only the version, `music 2.0.0`; it now
  says "music: extreme-fidelity sound synthesis in Python", and the
  sidebar names the version instead. The front page has a description,
  every page has Open Graph tags and a preview image, and the site
  publishes a sitemap of the pages a reader might be looking for. The
  `docs` extra installs sphinx-sitemap and sphinxext-opengraph for them.
- **The preview image is the package's own output.**
  `tools/social_preview.py` renders a phrase with the mipmapped
  band-limited oscillator, gliding from note to note with a vibrato, and
  draws its spectrogram beside the package's name and tagline.
- **A Listen page plays what the package sounds like.** Thirteen sounds,
  each under the code that computes it: a scale, a vibrato and a glide,
  a sawtooth that folds and one that does not, noise by colour, a low
  pass opening, a mode and a cadence, a vibrato bound to its pitch, plain
  changes, a temperature record, a source passing, a binaural beat, a
  session and a sung line. The build runs the code, through a `sound`
  directive, and writes each clip as FLAC at one loudness. The
  documentation's workflow fails if one cannot be rendered, and
  `tests/test_listen.py` runs every block.
- **The same sounds play in a notebook that runs in Colab.**
  `examples/listen.ipynb` plays each with IPython's `Audio`, and opens in
  Google Colab with nothing installed. `tools/listen.py` writes it from
  the page's blocks, and a test holds it to them. The tutorial says how
  to listen in a notebook.
- **An example sonifies data,** one of the three uses the README names
  for the package, and the only one that had no example.
  `examples/sonification.py` plays the global mean temperature of each
  year since 1880, NASA's GISTEMP record, as pitch: the mean of
  1951-1980 is 440 Hz and a degree Celsius is an octave, so equal
  differences in temperature are equal intervals wherever they fall. It
  writes the record three ways: a note a year; the same notes moved to
  the nearest degree of a scale; and one line through the years, over a
  drone an octave under the reference and a tick each decade, which are
  to the line what axes are to a chart. It prints what the scale costs
  the data: a year moves by 0.04 of a degree on average, and 70 of the
  141 changes from one year to the next are played as one note repeated.
  `tests/test_sonification.py` measures each year's pitch in the files,
  and the Listen page plays the first.
- **`localize_hrtf` says where its responses come from.** Its docstring
  said `ASSESSMENT.md` lists the lack of an HRTF as the package's
  largest gap, which it no longer does now that `music.hrtf` fetches
  the KEMAR measurements, and named neither `setup_hrtf` nor `hrir`. It
  now points to those two, says any other pair measured at the rate in
  use will do, and shows a note placed above and behind.
- **`spatial_motion` said the package had no head-related transfer
  function anywhere.** `localize_hrtf` has applied a measured one since
  1.6.0, and the review for 2.0.0 took the other notes that said so out.
  It now points to it, and to `hrir`.
- **Docstrings say what their routines do.** `midi_to_hz_interval` gives
  the ratio of two frequencies, not "the frequency interval in Hertz" it
  said; `tremolos`' example multiplied a note by `louds()`, and its notes
  said the lines were padded with ones, where each holds its last value;
  `note_with_fm` pointed to a `synth_note` and `write_wav_mono` to an
  `__n`, neither of which exists; `profile`'s return value rendered as a
  nameless `: dict`; `rhythm_to_durations` said its examples agree two by
  two and showed nothing, and now shows it; `localize` and `localize2`
  placed two of their example sources at angles written as metres, and
  all four to the right, where they now run from left to right; and `am`,
  `fade`, `trill`, `gaussian_noise` and `silence` had words missing, or
  wrong types.
- **The change-ringing examples shape their notes,** in the README, the
  tutorial and `PlainChanges`' docstring, as the Listen page's always
  did: a bare note ends wherever its phase lands, and joining them
  clicks, which the tutorial says a few sections before its peal.
- **The structures cite the book they ring.** `plain_changes` cited
  Stedman's *Campanalogia* at the address of *Tintinnalogia*, and
  `Peals` carried a developer's notes ("Wikipedia seemed ok last time")
  where its references belong. Both cite *Tintinnalogia*, as the named
  peals do.
- **`help(music)` says what the package is,** rather than "Top-level
  package for basic audio synthesis utilities", and the structures
  packages have docstrings of their own. The front page says the API
  reference, rather than the whole API, is importable from `music`.
- **The API reference lists every renamed parameter that still takes
  its old name,** not only those renamed for their unit, and the README's
  `cpan` command installs all four Perl modules it names.
- **`isynth.py` played one table, not four.** It set `tab_sequence`,
  and `CanonicalSynth` reads `table`, so every note was the default
  triangle; it sets `table_sequence`, and the notes cycle through the
  sine, triangle, square and sawtooth it lists.
- **The other examples.** `campanology.py`'s description came after its
  import, so it was no docstring; it promised three methods and listed
  two, the second through `M.core.V_`, which does not exist. It now
  describes the two it renders. Two examples spelled "synth" with a
  Cyrillic ѕ.
- **`low_pass` and `high_pass` said the cutoff is where they are 3 dB
  down,** which holds while it is small. The docstrings now say where
  the 3 dB point drifts to -- 0.1035 for a low pass at 0.1, 0.094 for a
  high pass -- that a low pass has none from a cutoff of 0.2805, where
  even the Nyquist frequency is less than 3 dB down, and that a high
  pass's never reaches 0.2363. `DISCREPANCIES.md` derives both, and the
  tests pin them.
- **Three statements of fact were wrong.** `hz_to_midi` takes a
  frequency of zero as machine epsilon, 2.2e-16 Hz, a pitch near -660,
  and said the smallest positive float, near -680; `fir` called its
  kernel symmetric when given an impulse response, which it uses as it
  is; and a test said the two-pole designs put their poles at
  1 - bandwidth, where the article's radius is 1 - 3 bandwidth.
- **The README and `CONTRIBUTING.md` said CI runs on every push.** It
  runs on every push to master and on every pull request; a branch
  pushed on its own runs nothing until a pull request is opened from it.
- **Fourteen references in the API reference led nowhere,** rendered as
  plain text where a link was meant. `sing` linked to `unit_seconds` and
  `accents`, which the reference has never listed, and to `setup_engine`
  by a path it is not documented at, as `setup_hrtf` did; `setup_hrtf`,
  `setup_engine`, `localize_linear`, `StimulationSession` and
  `PrimaryTables` linked to helpers, constants and an attribute the
  reference does not document; and `Bonds` to the names it binds. Each
  says what it meant, or links where the reference documents it. The
  members `Peals` and `IteratorSynth` inherit were listed on their pages
  with nothing to link to, and are documented there. The docs build is
  nitpicky now: a reference that leads nowhere fails it.
- **The tables the package exports had no pages,** so `scale`'s "one of
  SCALES" led nowhere and nothing listed the scales, the chords, the
  elevations measured or the four default wavetables. Each has its page
  in the API reference, with the comment that documents it where it is
  defined. autodoc did not find that comment for a name re-exported from
  `music`, and gave its type's docstring instead: `ELEVATIONS` was
  "Built-in immutable sequence".
- **The tutorial and the API reference say what a count of samples is,**
  a whole number, and what a negative one is.
- **The rate module said a new thread starts at 44,100 Hz.** On Python
  3.14's free-threaded build, or any 3.14 run with
  `-X thread_inherit_context=1`, a new thread starts with a copy of its
  starter's context, and at its rate. It says so, and what holds either
  way.
- **Smaller statements.** `waveform_table` said its size "Defaults to
  LAMBDA_TILDE", a constant the reference does not show, which is
  16,384; `note_with_doppler` and `note_with_vibrato_seq_localization`
  gave what they return without its shape, which their `stereo` sets;
  and `noise` and `modulated_noise` said what a seed is for in the words
  of the code's history rather than what it does.

## [2.0.0] - 2026-11-01

### Note for anyone upgrading

**Some calls now do something different, which is why this is a major
version.** Each change below was a trap, and each is either a fix or says
so when it is met:

- `pip install music` no longer installs sympy, termcolor or colorama.
  The permutation groups and peals need `pip install 'music[structures]'`;
  an environment that has them keeps them, and every name still imports
  without them -- building a structure says what to install.
- `number_of_samples=0` is zero samples. It meant "use `duration`", so
  pass None, the default, for that.
- `cross_fade` no longer fades the arrays it is given.
- `play_audio` raises `ImportError` without sounddevice, which
  `pip install 'music[play]'` installs, rather than logging and returning.
- `read_audio` warns when a file's rate is not the default and the rate
  was not asked for.
- `pan_transitions` moves by the `method` it is given, which it did not
  read: a call that passed 'circ' or 'exp' rendered linear ramps and now
  renders the law it named. The default is now 'lin', which a call that
  passed none got, so it renders as before.
- `mix_stereo(sound)` returns the sound in stereo. Since a cleanup in
  2024 it returned it mixed with itself, at twice its amplitude.
- `Bonds.render` fades each note in and out over 20 ms before joining
  them, which they clicked without; `fades_ms=0` joins them bare, as
  before.
- A duration that is a whole number of samples renders that many: 0.35 s
  at 44.1 kHz is 15,435 samples, and was 15,434. About one duration in
  fourteen written to two decimals is a sample longer than it was.

Old names keep working and warn: see **Deprecated**.

### Added

- **`set_sample_rate` and `get_sample_rate`: one default rate for every
  routine.** Every routine that takes a `sample_rate` defaulted it to
  44,100 on its own, so a caller at any other rate had to pass it to every
  call, and one that did not ran at 44.1 kHz without a word -- the package
  shipped that defect three times, in the writers' fades, `cross_fade` and
  `reverb`. Each now defaults to None, the rate `get_sample_rate` returns;
  `set_sample_rate(48000)` changes it for the rest of a thread or task,
  and `with set_sample_rate(48000):` for a block. A `Sequencer`, a
  `StimulationSession` and the oscillators keep the rate in effect when
  they are made, and `sing` resamples its line to it.
- **`read_audio(path, return_sample_rate=True)` returns the file's rate.**
  It returned the samples alone, so a 48 kHz file read and written back
  came out at 44.1 kHz, 9 % long and a semitone and a half flat, and
  nothing said so. Without the rate it now warns when the file's is not
  the default.
- **The writers take `normalize=False`, and write the level they are
  given.** Every file arrived at full scale, so a piece written a phrase
  to a file lost its dynamics, and scaling by hand first was undone by the
  writer. A sound reaching past full scale is refused rather than clipped.
- **A `play` extra, for `play_audio`, and a `structures` extra, for the
  permutations and peals.**
- **`silence`, `gaussian_noise` and `trill` take `number_of_samples`,**
  as every other routine that renders a duration does, and as the
  tutorial said they did; `gaussian_noise` takes a `seed`, as `noise`
  does, which draws the same noise again and leaves NumPy's global
  random state alone.
- **`reverb` takes a `seed`,** which draws the same room again. Its
  incidences and its tail came from NumPy's global state, so the psola
  singer seeded that state around every call and set it back after.
- **`Sequencer.write` and `StimulationSession.write` take `normalize`,**
  as the writers do, so a sequence or a session written beside others
  keeps its level, and write FLAC as well as WAV, by the extension:
  they write through `write_audio`, where each chose between the WAV
  writers itself.

### Changed

- **sympy, termcolor and colorama are the `structures` extra.** sympy and
  the mpmath it needs were about 74 MB of the 114 that `pip install music`
  installed, for the change-ringing structures alone. The structures
  import sympy when one is built rather than when their module is, so the
  names import without it, `from music import *` included, and are no
  longer deferred behind a module `__getattr__`.
- **Parameters in milliseconds say so in their names.** `adsr` and
  `adsr_stereo` take `attack_ms`, `decay_ms`, `release_ms` and
  `to_zero_ms`, `cross_fade` takes `duration_ms`, and the writers take
  `fades_ms`, among parameters in seconds: `cross_fade(a, b,
  duration=0.5)` crossfaded over half a millisecond, beside a `fade` whose
  `duration` is seconds.
- **`print_peal` turns on colour where Windows needs it, and nowhere
  else.** colorama's `init()` ran when the peals were imported and
  replaced `sys.stdout` for the whole process with a wrapper that strips
  colour from anything not sent to a terminal.
- **`pan_transitions` moves by the law it is given.** 'lin' is linear in
  amplitude, 'circ' keeps the power of a pan across, by cos and sin, and
  'exp' is linear in decibels, to or from silence by `fade`'s exponential
  fade; each was accepted and rendered as 'lin', and a test pinned it so
  that implementing them would be a decision. One name is now the law of
  every transition, and fewer durations or methods than transitions, an
  unknown method, and a negative amplitude for 'circ' or 'exp' are
  refused rather than met by an `IndexError` or a NaN.
- **`Bonds.render` fades each note in and out before joining them.** A
  note ends wherever its phase lands and the next opens at the bottom of
  its table, which is why the README shapes its scale; the one routine
  here that joins notes itself joined them bare, and the README's own
  line of bound notes clicked twice. Each note now fades over
  `fades_ms`, 20 ms by default, at which none of ninety random lines
  clicked by the suite's measure; zero joins them bare.
- **`adsr`'s length is `duration`, and two vibratos are named alike
  with a glissando or without.** `adsr` called it `envelope_duration`,
  where `fade`, `loud`, `tremolo`, `am` and `adsr_stereo` say
  `duration`. `note_with_two_vibratos` called its depths `nu1` and `nu2`
  and its second table `sec_vibrato_waveform_table`, where
  `note_with_two_vibratos_glissando` said `max_pitch_dev` and
  `secondary_max_pitch_dev`, and called its tables `tabv1` and `tabv2`;
  both now take `max_pitch_dev`, `secondary_max_pitch_dev`,
  `vibrato_waveform_table` and `secondary_vibrato_waveform_table`, the
  names `note_with_vibrato` and `note_with_glissando_vibrato` already
  used. `note_with_vibrato_seq_localization`'s `max_pitch_devs` is
  `vibratos_max_pitch_devs`, as `note_with_vibratos_glissandos` has it.
  Positional calls are unchanged.
- **`iir` is about nine times faster for every filter the designs
  compute,** and the same to the last bit. It called numpy twice at each
  sample, to sum a few products; a filter of fewer than eight
  coefficients a side now sums them as numpy does, over Python floats,
  with the feedforward half added across the whole signal at once. Two
  seconds of noise through `low_pass` took 0.45 s and take 0.05.
- **`reverb` reverberates a sound through its spectrum, about a hundred
  times faster.** `np.convolve` is always direct, and the response lasts
  as long as the reverberation, so every sample of the sound was
  multiplied by each of its 83,790: two seconds took a second and a
  half, and a three-minute piece more than two minutes. Multiplying the
  spectra takes a hundredth of a second for those two, and differs from
  the direct sum only in rounding, below one part in 1e14 of the peak.
  An empty sound gives an empty one back, where numpy refused it.

### Fixed

- **A duration lasted a sample less than it should, one time in
  fourteen.** Every routine counted `int(duration * sample_rate)`, and
  `0.35 * 44100` is 15434.999999999998 in binary floating point: a 0.35 s
  note was 15,434 samples, not the 15,435 the article's `eq:dur` counts,
  and so were 70 of the thousand durations from 0.01 s to 10 s written to
  two decimals. A line of them stacked end to end fell a sample behind the
  beat at every note, against the `Sequencer`, which rounds. A count is
  now the floor of the product rounded to a millionth of a sample, which
  removes the binary error and nothing a caller could mean.
- **A count of zero samples was two seconds of sound.** `note(duration=0)`
  rendered nothing and `note(number_of_samples=0)` 88,200 samples, as did
  `adsr`, `fade`, `loud`, `noise`, `tremolo` and every other routine that
  takes a count, because zero meant "not given". A count computed as zero
  was laundered into the default on its way through, and this changelog
  records at least five defects of that kind, each fixed where it was
  found. None means "not given" now,
  and the guards that worked around the convention are gone with it.
- **`cross_fade` faded the caller's arrays,** the one routine here that
  changed what it was given, so crossfading the same two sounds twice
  faded each twice. It works on copies, and takes any array-like.
- **`adsr` refused a stereo sound with a numpy broadcast error.** It took
  the two channels for the sound's length and built a two-sample
  envelope; it now shapes every channel alike, as `fade` does.
- **`play_audio` played nothing, silently, on a fresh install.**
  sounddevice was in no extra and no install instruction, and the routine
  logged a warning and returned without it. It now says what to install,
  and what is missing when it is PortAudio.
- **`sing` returned 44.1 kHz audio whatever rate the caller worked at.**
- **`adsr` takes a value for each of its stages, as its docstring has
  said since MASS.** `alpha` may be three values, for the attack, the
  decay and the release, and `db_dev` and `to_zero_ms` two, for the attack
  and the release. Neither MASS nor this package implemented the forms
  the documentation offered: a sequence reached numpy as a broadcast
  error. A sequence of another length is refused, and a scalar renders
  exactly as before.
- **Every envelope shapes a stereo sound, and what places one sound
  refuses two.** `am`, `loud`, `louds`, `tremolo` and `tremolos` failed on
  a stereo sound with numpy's words about broadcasting, while `fade` and
  `adsr` shaped it; every channel is shaped alike now. `reverb`,
  `localize`, `localize2` and `localize_linear` take one sound and say
  so: `localize2` answered a stereo one with four channels of nothing in
  particular, and no error at all. A sweep holds every routine that takes
  a sound to one answer or the other.
- **A negative exponent or ear distance is refused, not rendered as
  infinity.** A negative `alpha` -- the index that bends a transition, a
  vibrato or a tremolo -- raised zero to a negative power, and every
  glissando, vibrato, tremolo and exponential transition given one came
  back holding infinity behind a warning. A negative `zeta`, the distance
  between the ears, reached numpy as an array of negative length. Both
  are refused, and a sweep holds every numeric parameter below zero to
  working or being refused, as another already does at zero.
- **Warnings named a line inside the package, so each was shown once.**
  Python shows a warning with the line it names, once for each line.
  `convert_to_stereo`'s warning of channels past two, `localize2`'s of
  the brute-force method and `PlainChanges`' of hunts that change nothing
  each named their own line, whoever called, and `read_audio`'s of a
  file's rate named `read_wav`'s when called through it: the first
  caller saw the warning and every caller after did not. Each now names
  the first line outside the package, the caller's, however deep the
  call, and a test takes every route to each one.
- **A refusal names what it refuses.** `adsr` given a negative attack,
  release or `to_zero_ms` was refused by `fade` in words about a `perc`
  its caller never gave; a negative decay made the envelope longer than
  it was asked to be; and a `to_zero_ms` longer than its stage was
  refused even for a linear transition, which does not read it. `adsr`
  now refuses a negative duration by name, and a to-zero longer than its
  stage is the whole stage. A negative vibrato or tremolo index was
  refused without saying which: `alphav1` or `alphav2`.
- **The methods that take arguments refuse what they cannot use,** which
  no sweep had reached. Swept, they showed `PlainChanges` performing a
  peal on more bells than it was built for, or a change on hunts it had
  not laid out, and both peal classes acting on a domain of the wrong
  length, failing as an `IndexError`, a `KeyError` and sympy's
  `TypeError`; a `StimulationSession` taking any ramp shape as
  `'equal_power'`, a negative end ramp as none, a zero sample rate as
  silence and a negative one as a `ZeroDivisionError`; a `StimulusPhase`
  made by hand refusing nothing `add` refused; the legacy
  synthesizers' `adsrApply` and `tremoloEnvelope` failing in numpy on a
  stereo sound, and `adsrSetup` on a negative release; and
  `Being.render(0)` failing in numpy where no notes are no samples. Each
  now works or is refused by the package.
- **`bandlimited_note` refuses a fractional `table_size`,** which reached
  numpy's FFT as a `TypeError`, and takes a whole one written as a
  float, which did too.
- **`mix_stereo` given one sound returned it doubled.** Its second sound
  defaulted to an empty one, padded to the first's length, until a
  cleanup in 2024 made the default `None` and put the first sound in its
  place; a test then pinned the doubling. One sound comes back as it
  was, in stereo.
- **`mix_many` mixes stereo sounds.** It measured each with `len()`,
  which counts a stereo sound's channels, so stereo sounds of different
  lengths, or one with a mono sound, failed in numpy, and an empty list
  in Python's `max()`; `horizontal_stack()` with nothing failed in
  numpy. Mono sounds join stereo ones in both channels, offsets and
  padding run along the samples, and no sounds are no samples.
- **`normalize_stereo` turned a silent channel into a full-scale
  offset** when it normalized the channels apart without removing their
  bias: mapped onto [-1, 1] by its own range, which is none, the channel
  sat at -1. It stays silent.
- **What the converters could not convert is refused.**
  `rhythm_to_durations` divided by zero for a frequency of zero or a
  tuplet whose parts came to nothing, returned a negative duration as
  negative seconds, and dropped a tuplet given its span alone, with the
  time it spans. `amp_to_db` gave NaN for a negative ratio behind
  numpy's warning, and gives minus infinity for zero without one.
  `convert_to_stereo` failed on a number as an `IndexError` and took a
  third axis for channels.
- **The writers refuse fades they cannot apply.** One value in a
  sequence for `fades_ms` failed as an `IndexError`, a third was
  ignored, and a negative one was refused in words about an `attack_ms`
  the caller never gave. `read_audio` called an encoding it cannot read
  a WAV encoding, whatever the file was.

### Deprecated

- **`mix2`, `mix_with_offset_` and `read_wav`,** second names for
  `mix_many`, `mix_many_with_offsets` and `read_audio`. They still work,
  and warn. CONTRIBUTING.md states the policy: a retired name keeps
  working, warning, for at least a minor release, and goes only in a major
  one.
- **`attack_duration`, `decay_duration`, `release_duration`, `to_zero`,
  `cross_fade`'s `duration` and the writers' `fades`,** the names the
  millisecond parameters had. They still work, and warn.
- **`adsr`'s `envelope_duration`, `note_with_two_vibratos`' `nu1`, `nu2`
  and `sec_vibrato_waveform_table`, `note_with_two_vibratos_glissando`'s
  `tabv1` and `tabv2`, and `note_with_vibrato_seq_localization`'s
  `max_pitch_devs`,** the names those parameters had before they took
  their siblings'. They still work, and warn.

### Tests

- **Every routine that takes a duration and a count renders the same
  sound for 0.35 s as for the 15,435 samples it lasts.**
- **`iir` is checked bit for bit against a numpy sum at every sample,**
  for every filter of one to nine coefficients a side, across the length
  where its short path stops.
- **Every routine that takes a rate renders at the default rate exactly
  what it renders when handed it, and none may declare one of its own.**
  The second is a scan of the source, so a routine added with
  `sample_rate=44100` fails it.
- **Every routine that takes a sample count renders nothing for zero, in
  its own shape,** as the zero-duration sweep already required.
- **Each deprecated name still works and warns, and no export uses one
  itself.**
- **Every public method that takes arguments is called with ones that
  work, and then with each at its edge** -- a number at zero and below,
  a sequence empty, a sound in stereo and with no samples -- and works or
  is refused by the package, naming the argument. A method added without
  a call there fails the sweep. The sweeps of the exports' parameters at
  zero and below now ask the same naming of every refusal.
- **Every two numeric parameters of an export move together,** to zero
  or a thousandth of their defaults, where the sweeps had moved one at a
  time. That found `bandlimited_note`'s fractional `table_size`.
- **Every code block in the README and in the documentation's pages
  runs,** in order and in one namespace a page, as the tutorial's do;
  only the README's first had been run, for the clicks between its
  notes, and the fifteen in the band-limited and SSTIM guides and on the
  front page not at all. The singing block is left to CI's singing job,
  and the KEMAR measurements, which the suite does not fetch, are two
  short responses.
- **Every docstring keeps its sections in numpydoc's order,** which
  forty-three did not, the Examples mostly before the Notes.
- **Every area of the mutation audit was measured again,** over the
  code this release ships, and a nineteenth area holds the four modules
  it added. The runs found the singing resampler halving a component at
  the new Nyquist frequency, and tests too loose to see a change in much
  of what the release added; both are fixed. The ten areas a second
  review changed were measured again, and what those runs found untested
  is tested; of 15,646 mutants the 1,015 left are reviewed in
  `MUTATION_AUDIT.md`.

### Maintenance

- **The README and the documentation's front page say what is true of
  them now.** Leaving matplotlib out no longer makes `import music`
  faster, since only `draw_tables` imports it; the `IteratorSynth` link
  pointed at another file; `legacy` holds three synthesizer classes, not
  only pieces; and `penta_effects` glides each note up 30 Hz where the
  README said "with pitch".
- **`chromatic_scale` and `penta_effects` shape each note before joining
  them,** as the README's own scale does. They joined raw notes, nine
  clicks in the one and 205 in the other, under a README that opens by
  saying why that clicks; a test now runs both and counts none.
- **The Zenodo record's release notes keep the bold of a headline that
  opens with code.** The sync converted bold piece by piece between code
  spans, so a headline that is bold around one, as the one on
  `render_oversampled` is, reached the record with its asterisks: three
  of 1.11.0's did, and some of every release's since 1.1.0. Code spans
  are held out as placeholders now, and a test converts every section of
  the changelog.
- **ASSESSMENT.md's measured figures are one table, written at release.**
  They were quoted through its prose and checked by regular expressions
  on every push, so every change that added a test or a line was also a
  change to that file. `tools/assessment_figures.py --write` writes the
  table whole and the release gate checks it; on every push, `--fast`
  checks only what prose still quotes, the version stamps and the
  reconciliation register's counts.
- **The routines the article describes state its equation in their
  docstrings.** The README, the documentation's front page and the
  tutorial said every docstring carried the equation it implements;
  `iir` and the four filter designs did, and most of the rest only said
  to cite the article. Nineteen more state it now, in the parameters'
  own names, from the table lookup of `note` to the two periods of
  `reverb`,
  and where the package departs from the article -- the release of
  `adsr`, the `alpha` of a vibrato -- they say so; a test pins the one
  form, `adsr`'s bent stages, that no test had. Their notes lost what
  had gone stale: `localize` and `localize2` said no head-related
  transfer function was implemented, beside `localize_hrtf`, and `am`'s
  ended on advice for a stereo reverberation. `sing` has an example, so
  every export now has one.
- **The tutorial, the page on where to start, and an example say what
  they mean.** The tutorial's "exactly one period" of 440 Hz was 100
  samples, which is not one; it now takes 441 Hz, whose period is. Its
  units listed `envelope_duration`, it gave the angles of `localize` twice
  in two wordings, and it said the examples held "each of the above".
  The page on where to start spoke of a "calibrated oscillator" and a
  "MASS-compatible periodic LUT" where it meant a note read from a
  table, and now says what each routine is for in plain words. The
  README described the binaural beats example as for "relaxation or
  focus", an effect the package claims nowhere else and nothing tests;
  and the example, which shaped each channel apart, hands `tremolo` the
  stereo sound, which it shapes alike.

## [1.11.0] - 2026-10-19

### Note for anyone upgrading

**Nothing an existing call returns changes.** Everything below is new and
has to be asked for. `note` still reads its table as MASS does, sample for
sample, and `noise` and `modulated_noise` draw from NumPy's global random
state unless given a `seed`. `render_oversampled` needs
`pip install 'music[antialias]'` and `music.stimulation.sstim` needs
`pip install 'music[sstim]'`; `import music` needs neither.

### Added

- **`bandlimited_note` renders a note without the harmonics that fold.**
  `note` reads a rich waveform's table as MASS does, so the harmonics above
  the Nyquist frequency fold back into the band: a 10 kHz sawtooth puts
  24 % of its energy between its own harmonics. `bandlimited_note` drops
  them from the table for the note's pitch, which leaves about 1e-16, and
  reads it with linear interpolation; `rolloff_hz` fades the last
  harmonics out rather than cutting them. The pitch has to hold still: a
  glissando, FM, a hard gate or a nonlinearity applied afterwards makes
  harmonics that a table for one pitch could not have dropped.
  `examples/aliasing_demo.py` writes both 10 kHz sawtooths, at one gain,
  to be heard side by side.
- **`render_oversampled` renders a generator at a multiple of the rate,
  then filters and decimates,** for the folding a table cannot prevent:
  FM, glissandi, isochronic gates and waveshaping, whose components are
  made as the sound is rendered. It calls any generator that takes
  `number_of_samples` and `sample_rate` once, at 2 to 16 times the rate
  and 4 by default, and returns exactly the samples asked for, mono or
  channels first, at the level they were rendered. It decimates with
  SciPy's `resample_poly` through a low-pass that is flat to 90 % of the
  Nyquist frequency and about 100 dB down from it up, so what lies above
  the band is removed rather than folded. SciPy's default filter centres
  its transition on the Nyquist frequency instead, and passes what lies 5 %
  above it at -10.5 dB, whatever the factor. At 48 kHz, 4x takes a wide
  FM's folded power from -19 dB of its signal to -123 dB, where the
  default filter left -28 dB, and 2x does as well. What folds at the
  higher rate itself still folds: an abrupt gate's falls from -15 dB
  direct to -30 dB at 4x, and by 6 dB with each doubling of the factor
  after that. The top tenth of the band goes with the folding, the gate's
  edges are rounded, and the filter is most of the cost: a second of mono
  sound at 48 kHz took about 30 ms at 4x.
- **Oscillators for a pitch that moves, in `music.core.synths`.**
  `frequency_path.bandlimited_frequency_path` takes one frequency per
  sample and sums a sine, sawtooth, square or triangle partial by partial,
  fading each one out as it nears the Nyquist frequency, from a phase
  integrated trapezoidally, so that a linear sweep ends where its closed
  form does. `polyblep` corrects only a sawtooth's or a square's edges,
  with PolyBLEP, at a cost that does not grow with the number of
  harmonics: at 48 kHz and 10,001 Hz it leaves 0.68 % of a sawtooth's
  energy off its harmonics, where a naive one leaves 24 %, and 0.73 % of
  a square's against 19 %. Its `PolyBLEPOscillator` renders in chunks
  that join to within 1e-8 of one render. `mipmap` reads tables of a
  sawtooth's, square's or triangle's first partials, one for every count
  to 16 and four to an octave up to 1024, and fades between the two that
  bracket what fits below the Nyquist frequency. It folds 1e-14 of a
  sawtooth's energy at 10,001 Hz, and less than 1e-8 at any pitch
  tried, for up to twice PolyBLEP's time and 1.75 MiB of tables, and
  gives up part of the top of the band. Its `MipmapOscillator` renders in blocks as
  PolyBLEP's does. None of the three is exported at the top level.
- **A stimulus can be written in SSTIM and rendered back from it.**
  `music.stimulation.sstim.to_sstim_graph` describes any of the seven
  stimuli as an SSTIM 0.19.0 stimulus specification, as the call that
  renders it, with every default written out. Its signals, channels and
  renderings are in SSTIM's own terms, and so are each channel's
  frequencies -- its carrier, beat, modulation or tone frequency, its duty
  cycle, and a noise's colour as SSTIM's noise pattern -- so that a
  consumer reading only SSTIM's channel terms finds them. What SSTIM has
  no term for, a depth or a seed, is in the package's namespace rather
  than minted as SSTIM's. `render_sstim` renders a description as the call
  it records would, optionally oversampled, and `validate_sstim` checks
  one with SSTIM's own Full-profile validator.
- **Sessions are written too, as a program and as SSTIM's own plan.**
  `to_sstim_graph` writes a `StimulationSession`'s phases in order, with
  their ramps and gains, each phase an SSTIM stimulus, and renders it back
  as the session would. Given a `SessionPlan`, a session of a whole number
  of seconds from 60 to 7,200 is also an `sstim:SessionSpecification`,
  with the preset, creation time and master volume the plan gives, the
  reproducibility level `reproEquivalentPresentation`, and a digest of the
  program, the preset, the volume and the duration. Neither is ever an
  `sstim:SessionInstance`: nothing was delivered.
- **`from_sstim_graph` reads a description back, and refuses one it did
  not write.** A description the package wrote must state, in SSTIM's
  terms and in its own, exactly what the package writes for what it says,
  so one whose two sets of terms disagree, or that adds a gain or a phase,
  is refused rather than half believed. Annotations in other
  vocabularies are left alone.
- **A description another tool wrote is rendered from SSTIM's terms,
  given only what they cannot say.** Its mechanisms and signals say which
  of the seven stimuli it is; its carriers, rates, duty cycle, noise band
  and colour and its length are read from it; and the sample rate and
  what SSTIM has no term for -- a depth, a deviation, a seed, a geometry --
  are given, never taken from the package's defaults. The package's own
  description of the result must then state everything the given one
  does, whatever its node names, order, lexical forms and labels, and an
  SSTIM term the package does not render, such as a gain or a phase
  offset, is refused. Three descriptions written by hand, without the
  package, are in `tests/fixtures`, and `tools/sstim_interop_check.py`
  renders one from the command line, with digests of the samples and the
  arguments.
- **A binaural or monaural beat can also be rendered by a named
  convention,** `zero-phase-equal-gain-beats-v1`, rather than by the
  package's generator, because SSTIM fixes neither the tones' phases nor
  their gains.
- **`inspect_sstim` says what can be done with a description before
  anything renders:** whether it is a stimulus, a session or a planned
  session, whether the package wrote it, what rendering it still needs,
  and why it is unsupported, if it is. A description carrying the
  package's terms is judged by them, and never read by its SSTIM terms
  instead.
- **SSTIM is read locally, and within bounds:** a graph, a local file or
  Turtle text, never a URL, of at most 2 MiB and 15,000 triples, and
  `render_sstim` renders at most five million samples a channel unless
  given more. Writing or reading a description has no length cap. The
  bounds stop a large file being read by accident. They do not make a
  hostile one safe, since the parser has run before the triples are
  counted.
- **`noise` and `modulated_noise` take a `seed`,** and draw from a
  generator of their own, so the same seed gives the same noise and
  NumPy's global state is left alone. Without one they draw as they always
  have.
- **Tools that measure aliasing.** `tools/benchmark_spectral_aliasing.py`
  measures the energy off a static pitch's harmonics, and the render time.
  `tools/benchmark_oscillators.py` compares a naive oscillator, PolyBLEP,
  the mipmapped tables and summed partials at five pitches, along a sweep
  and rendered in blocks against the time each lasts.
  `tools/benchmark_dynamic_aliasing.py` renders FM, a waveshaper and a
  gate directly and at 4x and 8x, against a reference at 16x, at 44.1, 48
  and 96 kHz. `tools/attribute_aliasing.py` predicts, from each signal's
  line spectrum in closed form, which lines fold, where they land and with
  what power, and measures the package's renders at exactly those bins.
  `tools/compare_stimulation_renderers.py` checks four stimuli against
  sinusoids written out in NumPy. All of them measure a signal, not what
  a listener hears; [#125](https://github.com/ttm/music/issues/125) is for
  a listening test.
- **Tools that prepare listening tests, and run none.**
  `tools/prepare_polyblep_listening.py` and
  `tools/prepare_singing_listening.py` write pairs matched in RMS level,
  in random order, with a folder and a blank form for the listener and a
  key kept apart for whoever runs the test.

### Fixed

- **Two processes can sing with eCantorix at once.** The engine renders
  into the same files in one folder for every caller, so two processes
  singing with `backend="ecantorix"` together overwrote each other's:
  one failed, or sang the other's melody, as 15 of 30 racing renders did,
  without an error. A render now holds the folder from writing its score
  to reading its samples back, and a second one waits for it. Where
  Python has no `fcntl`, as on Windows, nothing is held.

### Tests

- **The singing that went into 1.10.0 after its mutation audit is audited
  too.** Measured again over the slower syllables, the held vowels, the
  vibrato, the accents and the eCantorix lock, its tests could not tell
  25 mutants from the code: nothing would have noticed the psola backend
  accenting by quarters whatever the unit, reading a vowel's energy from
  its samples rather than their squares, or losing the vowel of a
  syllable voiced from its first frame. Tests now catch each, 1805 of
  1843 mutants are detected, and the 38 left are reviewed in
  `MUTATION_AUDIT.md`.
- **The band-limited oscillators are mutation-audited.** Their tests
  measured spectra, and let 159 of 619 mutants through, the most of any
  area: every Fourier coefficient of the frequency path could change its
  size or sign, a square could be summed with a triangle's coefficients,
  PolyBLEP's sawtooth could run backwards, and oversampling could filter
  with another window or drop the generator's arguments, without moving
  a spectrum the tests read. `tests/test_bandlimited_audit.py` reads the
  samples instead, against each waveform's closed form and its Fourier
  series, PolyBLEP as its authors define it, and SciPy's `resample_poly`
  called directly, and pins every default and both sides of every bound.
  558 of 619 were detected then. Measured again with the mipmapped
  tables in the area, a cache had kept all 105 mutants of the tables'
  builders from running, and a decorator had kept `bandlimited_note`'s
  table filter out of mutmut's reach altogether: the tests clear both
  caches now, and 889 of 965 are detected, the 76 left reviewed in
  `MUTATION_AUDIT.md`. PolyBLEP's routines document their parameters.
- **A singing test no longer fails one run in some hundreds.** The
  comparison tool read each window's pitch from its largest
  autocorrelation peak, and where the voice changed within a window the
  peak at twice the period could edge out the first. Two such windows in
  one note read it an octave low, and the median of its windows split
  the difference: 147.5 Hz for 196, in 2 of 400 of Praat's random seeds.
  The singing was right. The reading now takes the shortest fraction of
  the peak that is nearly as periodic, which reads every note of every
  score, variant and seed the tests sing within about 10 cents, and the
  test seeds Praat's random generator, as those beside it do.
- **The SSTIM module is mutation-audited.** Measured against the tests it
  was written with, it let 394 of 3,020 mutants through: nothing pinned
  the form a description is written in or the plan's digest, so a change
  to either would have left every description written before it
  unreadable, unnoticed; bounds were tested on one side; a reader could
  take another resource's statement for its own; and refusals said what
  was wrong, not always where. `tests/test_sstim_audit.py` pins the
  format, computes the digest from its definition, tests each bound from
  both sides and reads each refusal whole. Writing it improved the module
  too: refusals name the signal, channel or rendering and the term they
  are about, each rendering has a label of its own, a control that cannot
  change the sound is neither asked for nor taken as stated, and a
  description's length is read from its first channel by name. 2,900 of
  3,011 mutants are now detected, and the 111 left are reviewed in
  `MUTATION_AUDIT.md`. The audit tool's dataclass adapter handles frozen
  dataclasses, in several files at once.
- **The noise seed is tested at both ends of its range,** with NumPy's own
  integers and with the values it refuses, and `noises` and `stimuli` are
  measured again with it: every mutant of the seed is detected.

### Maintenance

- **CI installs the two new extras,** validates SSTIM against its 0.19.0
  Full profile on Python 3.12, and publishes the aliasing benchmarks and
  the PolyBLEP listening pairs as artifacts. It prints the extended lint
  count too, for information, and the documentation is built with the
  SSTIM extra, whose module the reference imports.
- **The extras' lower bounds are tested,** as the core dependencies'
  are: the job that installs the lowest versions pyproject declares
  installs SciPy 1.11.1, RDFLib 7.0.0 and SSTIM 0.2.0 with them. SciPy's
  floor is 1.11.1, since 1.11.0 is yanked, and RDFLib, which
  `music.stimulation.sstim` imports, is declared rather than left to
  SSTIM's own requirements.
- **The license is declared as the SPDX expression `MIT`.** setuptools has
  deprecated the `{ file = "LICENSE" }` table and the license classifier,
  and stops building them after 2027-02-18, so building the package now
  needs setuptools 77 or later.
- **The source distribution carries every test fixture,** whatever its
  extension. `MANIFEST.in` listed only `.npz`, so the first fixture in
  another format would have been left out, and the release gate's sdist
  check would have failed on it.

### Documentation

- **A page on band-limited synthesis, and one on stimuli in SSTIM.** The
  first follows the folding from a fixed pitch to a moving one and to
  whatever the rendering does, with the benchmarks' figures and what they
  do not show. The second writes a stimulus and a session, renders
  descriptions other tools wrote, and says what can be rendered from a
  description and how safely one is read. Each ends with a reference to
  the functions it describes, which are not exported at the top level and
  which no page showed.
- **A page on where to start,** *Choosing the smallest API*, maps common
  tasks onto a few routines.
- **An example writes stimuli as SSTIM descriptions.**
  `examples/sstim_descriptions.py` writes a stimulus and a planned
  session, renders both back, and renders an amplitude modulation
  described by hand in SSTIM's terms alone, given its depth; CI runs it
  with the others.
- **The README describes both among the core features,** with a closer
  look at each and at sensory stimulation, the two extras under
  installation, and the example among the others. Its plans count the
  mutation audits' eighteen areas, where they said six.
- **The archival metadata describes and tags both.** `.zenodo.json`,
  `CITATION.cff` and `pyproject.toml` name band-limited synthesis and the
  SSTIM descriptions among what the package covers, with keywords for
  each.

## [1.10.0] - 2026-10-06

### Note for anyone upgrading

**This one changes what some calls return, and what `sing` sings with.**
Nothing is removed or renamed and no import breaks. Some calls now refuse
arguments they used to misread, and `sing` sings with the package's own
singer unless `backend="ecantorix"` asks for the engine it used to.

`rhythm_to_durations` now reads `bpm` as beats per minute: one beat lasts
`60 / bpm` seconds. An explicit `total_duration` now takes precedence over
both `bpm` and `duration`, as the parameter documentation has always said.
Callers supplying `bpm` or `total_duration` will see different results. To
set the beat length directly, pass `duration` and omit `total_duration`.

`louds` now pads a signal that is shorter than its envelope with silence, as
its documentation promises. It previously filled those added samples with
the last gain, so the output could add a constant-level tail.

Every linear-or-exponential transition now takes the same four names,
`lin`, `linear`, `exp` and `exponential`, and refuses any other.
`note_with_glissando` and `note_with_vibrato_seq_localization` read
anything but `exp` as linear, so `method="exponential"` now sweeps
exponentially where it swept linearly. `fade`, and `adsr` through it,
matched by substring, so a name such as `"explicit"` that used to fade
is now refused.

`transpose_permutation` now shifts a permutation rather than rebuilding it
as one ascending cycle through the points it moves. A single swap shifts
as before; anything else comes back different, since `(0 2 1)` used to
give `(1 2 3)` and now gives `(1 3 2)`. The result also keeps the
original's size where the shifted points fit, so it can act on the same
row. `InterestingPermutations(2)` no longer counts rounds among the
alternations outside the dihedral group.

`noise` now keeps every component from `min_freq` to `max_freq`, both
included. It rounded the band down at both ends, so the components it
keeps change wherever an edge falls between two, and one at `max_freq` is
now kept. An odd-length noise gains the highest component it always
lacked, and draws one more random number for it, so seeded draws after it
change; an even length draws what it did. `gaussian_noise`'s band stops at
the Nyquist frequency rather than doubling the level of what lay past it,
and `std=0` is refused rather than rendered.

`sing` now sings with `backend="psola"` by default: espeak-ng says each
syllable and Praat's PSOLA holds it at its note's pitch and length. It
needs espeak-ng and `pip install 'music[singing]'` rather than the
eCantorix engine, Perl and its modules, abc2midi and sox, and it sounds
different, its effects too. Pass `backend="ecantorix"` to sing with the
engine as before.

`sing`'s `lang`, `transpose` and `effect` now reach the engine. It never
read them: eCantorix loads its configuration with Perl's `do`, which has
not looked in the current directory since Perl 5.26, and the effects'
files were not where it looked. It also wrote the score an octave above
`reference`, so every note was sung at `reference + note - 12` in the
default voice. The default `transpose` is now -12, which sings there
still; a call that passes `transpose`, `lang` or `effect` now gets what
it asks for. The `tremolo` and `melt` effects render in stereo, and come
back as `(2, nsamples)`.

The legacy `Being.stay` stays on the window of the grid at `pointer`:
`method='straight'` read the window at the start of the grid instead.
Two of the Being's reference tables change: each row of `freq_sym` is
one octave of a symmetric scale, and each row of `freq_diatonic` one
degree of the scale, where all seven were the same octaves.

The legacy `Being.render` plays each note for its `d_`, with its own
vibrato and table. Every note lasted two seconds, because the `V_` it
renders through passed on only the pitch. `CanonicalSynth.render2` reads a
table of any length at its own length.

### Added

- **Two examples sing the same songs with both singers.**
  `examples/singing_backends.py` sings four songs, in English, French and
  German, and one slowly, with the package's singer and with eCantorix, a
  file each, to be heard side by side; `examples/singing_effects.py` sings
  eCantorix's tremolo, melted and flite voices with both. Where a backend
  cannot sing, each says what it lacks and sings with the other. CI's
  singing job sings them with both and keeps the recordings.
- **A listening experiment for clearer PSOLA syllables, and a recognizer
  to check the ear against.** `python tools/compare_singing_timing.py`
  sings five timings of the psola backend beside eCantorix: the backend's
  first, which said each syllable at espeak's speed and stretched its
  whole voiced part; espeak's speaking speed fitted to each note; an
  estimated vowel nucleus held; both; and `slowed`, both but only ever
  slowing espeak, and holding the nucleus only on a note longer than the
  syllable. It writes a local review page, recordings matched in RMS
  level, pitch and duration measurements and per-syllable diagnostics, and
  `--words` sings 48 one-syllable words at four note lengths.
  `python tools/score_singing_asr.py` then has Whisper, through
  faster-whisper, count the lyric's words it hears in each recording and
  score the lyric itself. Whisper `small` heard 69 of the 192 words with
  `slowed`, 44 with the first timing and 59 with eCantorix, and a listener
  heard it best in general, so it is the backend's timing. `--variants`
  also sings syllable shapes on that timing: a vibrato, which the backend
  now sings, and an attack and release, which cost short notes their
  consonants, Whisper heard 5 of 48 words against 16, and was left out;
  `--against` names the variant `score_singing_asr.py` compares the others
  with.
- **A second singing backend, `sing(backend="psola")`.** espeak-ng says
  each syllable, and Praat's PSOLA, through praat-parselmouth, holds it at
  its note's pitch for its note's length. A syllable said in less time
  than its note is said again slower, down to 80 words a minute, as
  eCantorix has espeak say it, and the strong middle of its vowel is held
  for the rest, so that its consonants keep the length they were said
  with, and a long note is sung with a vibrato, 0.35 semitones each way at
  5.5 Hz, setting in a quarter of a second into it; espeak is never
  hurried, since a syllable said faster was heard less clearly than one
  compressed. It sings the same score at the same pitches as eCantorix,
  and accents the same notes as much, the first and those on the meter's
  strong beats, up to 2.34 dB louder; it needs espeak-ng and
  `pip install 'music[singing]'` rather than Perl, abc2midi and sox. It is
  now the default; see Changed.
- **The psola backend sings eCantorix's effects,** made with the
  package's own tools and set to what eCantorix's sox gives, as measured.
  `tremolo` is a 9 Hz tremolo falling to half and back on each note, then
  the package's reverberation, its tail 10 dB under the direct sound and
  ringing 0.86 s against sox's 0.87, drawn once a channel for stereo,
  from a fixed seed so a line sounds the same each time, and leaving the
  caller's random state alone. `melt` sings that with espeak's female
  voice, its formants a quarter higher, and resampled below 216 Hz so
  they sink with the pitch, as eCantorix's melt voice does. `flite` has
  flite say each syllable and checks its voice first, since flite falls
  back to another without a word. All three sing in tune.
- **`music.sing`,** the singing entry point, is exported, as its engine's
  setup already was.
- **`tools/compare_singing.py` sings the same scores with both
  backends,** measures every note's pitch against the score in cents, the
  line's length and the render time, and writes the WAVs for listening.
- **CI sings.** A job installs both backends on Linux, clones the pinned
  engine, and runs the tests that sing and measure, which skip elsewhere.
- **`setup_engine` clones a pinned revision of eCantorix, `music-2`,**
  where it cloned whatever the default branch held. That revision of the
  fork reads its control files on Perl 5.26 and later, runs with the
  `perl` on PATH, finds espeak's data where espeak says it is, and keeps
  flite's renders out of espeak's cache; the fixes are offered upstream
  as divVerent/ecantorix#11.

### Changed

- **`sing` sings with PSOLA by default,** which installs with a system
  package and a pip extra, where eCantorix is a cloned Perl engine
  needing four Perl modules, abc2midi and sox. eCantorix stays, behind
  `backend="ecantorix"`, as the reference PSOLA is compared with.
  `examples/singing_demo.py` sings with the default, and CI's examples
  job now runs it.

### Fixed

- **`convert_to_stereo` cannot overflow integer PCM.** It now promotes
  integer samples to `float64` before summing extra channels.
- **`profile` counts frames, not channels.** For multichannel audio it
  also computes amplitude statistics without integer or `float32` square
  overflow.
- **`resolve_stereo` leaves the caller's dictionary alone.** It no longer
  replaces the stereo arguments in it.
- **`loud` refuses a method it does not know.** It accepts `lin`,
  `linear`, `exp` and `exponential` explicitly, and reports other method
  names with a clear `ValueError`, where it matched them by substring.
- **`fraction_of`, `reverb` and `stretches` refuse a nonpositive sample
  rate.** `reverb` also refuses a negative first-phase duration.
- **`stretches` accepts any iterable of durations.** A generator is no
  longer consumed by validation, an empty duration sequence gives an empty
  result, and audio that is neither mono nor `(2, samples)` stereo is
  refused by name.
- **`interval_names` names a whole float as an integer.** `16.0` was
  named `M10.0`, which `interval` cannot read back. A fraction of a
  semitone, which returned no names, is now refused.
- **`consonance` refuses a fraction of a semitone.** It truncated one, so
  4.7 was classified as a major third.
- **`interval` ignores surrounding whitespace for every name.** It
  stripped it only after the table lookup, so `" M3"` was read and
  `"TT "` refused.
- **`interval_between` refuses NaN and infinity by name.** They reached
  `round()`, which failed with a message about converting to an integer.
- **`loud`, `fade`, `adsr` and the glissandi agree on transition
  names.** `fade` matched them by substring, `loud` exactly, and the
  glissandi compared with `exp` alone, so one name could fade, be
  refused by the next stage of an `adsr`, and sweep linearly. `adsr`
  also checks its `transition` when every stage is empty.
- **`transpose_permutation` keeps each cycle's direction.** It returned
  one cycle through the moved points in ascending order, which reversed a
  three-cycle and merged separate swaps into one cycle, and sized the
  result so that a shifted swap could not act on its row. A shift below
  zero is refused.
- **`PlainChanges` refuses as many hunts as bells.** Only more than that
  was refused, and exactly as many failed with an `IndexError`. One bell
  and a negative number of hunts are refused by name too, and the
  `hunts` argument, which has never been read, now warns that it is not.
- **`print_peal` prints nine bells or more.** Its eight colours ran out
  and raised `IndexError`; they now repeat.
- **`even_odd` refuses a sequence that is not a permutation.** A repeated
  entry was read as a cycle, so `[1, 1]` was odd.
- **`InterestingPermutations` and `Peals` refuse one element and an
  unknown generation method by name.** Both failed inside sympy.
  sympy's alternating group of two sits on one point, so its rounds was
  counted outside the dihedral group; the pair is now written out.
- **`noise` refuses a band upside down, a slope that is not finite and
  a sample rate that is not positive.** They rendered silence, NaN, and a
  division by zero. A band above the Nyquist frequency is refused too,
  and all of them before the samples are counted.
- **`gaussian_noise` refuses a sample rate that is not positive and a
  band of no width.**
- **`reverb` at a rate below 30 Hz has a tail.** Its noise started at 15
  Hz, above the Nyquist frequency, so the tail was silence; the floor is
  now held at the Nyquist frequency there.
- **`silence` of a negative duration is empty,** as `noise` and `note`
  are, rather than numpy's "negative dimensions are not allowed".
- **`Sequencer` refuses what used to fail when it rendered.** A start of
  NaN or infinity, `adsr_params` or `spatial` naming the `sample_rate` or
  `sonic_vector` the sequencer supplies, and a sample rate that is not
  positive are refused when given. Writing a sequencer with no notes says
  so rather than blaming a duration computed as zero.
- **`stepped` reads its thresholds once.** A generator of them was
  read where the last call left off, so one frequency could fall in two
  different steps on two notes.
- **`Bonds.note` leaves what is not bound to the routine's own
  default,** rather than to a copy of it written in.
- **`PrimaryTables.make_tables` updates `size`,** which `draw_tables`
  sizes its axes by.
- **`hrir` refuses an angle that is not a finite number.** A NaN
  elevation read the measurements at -40 degrees.
- **The singing engine's requirements include what it runs.**
  `abc2midi` and `sox`, and the Perl modules `MIDI`, `Math::FFT`,
  `URI::Escape` and `Digest::SHA`, which the check did not ask for; it
  passed, and the render failed.
- **`sing` runs the engine with the `perl` it checked.** The script's
  `#!/usr/bin/perl` is another Perl on macOS, without the modules.
- **A render that writes nothing says what the engine said.** The
  Makefile pipes the script through `tee`, so `make` succeeded when it
  failed, and the missing file was read as libsndfile's "System error";
  a render left from an earlier call was read back as this one's.
- **`sing(backend="ecantorix")` sings its own score, not the last one.**
  It removed the last render before running the engine, but not the MIDI
  made from the last score, and `make` on macOS, GNU Make 3.81, reads a
  file's time only to the second: a score written in the second the last
  MIDI was made in looked no newer than it, and the engine sang the last
  melody again. The MIDI is now made afresh every time.
- **`sing` prepares the cache the effects read from,** copying their
  files and espeak's data, which the engine's Makefile copies from a
  Linux path.
- **`sing` refuses a `lang` or `transpose` that could run as code.** The
  engine reads its configuration as Perl, which it now does, so a voice
  name with a quote in it would have been run. `lang` must be an espeak
  voice name and `transpose` a finite number.
- **`sing` writes fractional durations as ABC does,** `/2` for a half,
  where `0.5` went into the score as it is. An unknown `effect` is
  refused before the engine is looked for.
- **The flite effect says what it needs.** It runs `flite` and `bc`, not
  espeak, and `lang` must name one of flite's voices. It "rendered"
  before only because the engine's cache held espeak's renders of the
  same syllables, which flite's shared.
- **`sing` reads the tempo before anything is sung.** eCantorix handed a
  `Q` of 0 to abc2midi, which called it malformed and stopped the build.
- **`sing` writes E and B with their natural sign,** as it writes every
  other note with its accidental. Written bare, they took the key's
  flats, so eCantorix sang `K="F"`'s B as B flat, and `K="Bb"`'s E as E
  flat too. The psola backend reads no key, so the two now agree.
- **A syllable spoken without a vowel is sung.** espeak says a syllable
  as it is spoken, and spoken French leaves the e of "Jacques" silent, so
  the "ques" of "Frè-re Jac-ques" was a bare /k/ with nothing to hold its
  note. Both backends now sing such a syllable as a singer does, with a
  schwa after it: espeak is asked for each syllable's IPA, and one with
  no vowel is handed over as its phonemes and `@`.
- **`setup_engine` will not clone over a directory holding something
  else,** and says which directory, rather than reporting git's exit
  status.
- **`CanonicalSynth` builds a stage of one sample without NaN.** It
  divided zero by zero.
- **The legacy test song's tremolo section changes its tremolo.** Two
  keywords renamed long ago, `sounduration` and `tre_freq`, were stored
  as attributes nothing reads. The sections after it keep the default
  rate they have always been heard at.
- **`Being`'s `rhythm4` fills one second,** as its three siblings do. It
  read `[1/4, 1/4, 1/3]`.

### Documentation

- **The tutorial sings, and has scales and chords, filters and sensory
  stimulation.** Four sections join it: intervals, scales and chords from
  `music.theory`; the filter designs; a binaural beat and a session; and
  singing, in English and in French with an effect, and what each backend
  needs. Its singing blocks run where espeak-ng and Parselmouth are
  installed, which CI's singing job is.
- **The README and the documentation say everything the package does.**
  Singing is a core feature in the README, with a section of its own on
  both backends, what each needs and how to compare them, and the package
  structure names `singing` and `hrtf`. The documentation's front page
  lists every capability and every module, the API reference describes the
  singer's timing, vibrato and accents, and `.zenodo.json`, `CITATION.cff`
  and `pyproject.toml` describe and tag singing.

## [1.9.0] - 2026-09-24

### Note for anyone upgrading

**This one changes what some calls return.** Nothing is removed or
renamed and no import breaks.

*Angles.* `localize` and `localize2` read `theta=0` as "no angle given"
and placed the source at `x` and `y`. Zero is now an angle: the right
ear's side for `localize`, straight ahead for `localize2`. `None` means
no angle, and is `localize`'s new default; `localize2` keeps its default
of -70, so a caller who passed `theta=0` to give a position now passes
`theta=None`.

*Rates.* `amplitude_modulation` at a zero rate returns the carrier at
full level, where it scaled it by the modulator table's first entry:
by half, for the default sine at full depth. `frequency_modulation` at a
zero rate holds the carrier's pitch. A negative modulation rate, a
`pulse_rate` that is not positive, and a `trill` of more notes a second
than the sample rate raise `ValueError`.

*Renders.* The far ear in `localize_linear` and `spatial_motion` is
silent until the sound reaches it, which changes its first samples for a
sound that does not start at zero. `localize2(method="brute")` returns
each partial in phase, and an output shorter by some thirty samples.
`reverb` at a rate other than 44.1 kHz has a tail spanning the whole band.
`pan_transitions` given a sound returns it panned, where it returned the
sound with the envelopes added to it, and `louds` given sample counts
uses the deviations it was given. Each repeat `stretches` makes is exactly
as long as its duration, where it could fall short.

### Fixed

- **A zero angle is an angle.** `localize(theta=0, distance=1)` placed the
  source at the default `x` and `y` rather than on the right ear's side,
  and `localize2(theta=0)` put a source meant to be straight ahead far to
  one side. `None` now leaves the angle out.

- **`isochronic_tones` requires a positive `pulse_rate`.** At zero a
  ramp divided by the pulse period and raised `ZeroDivisionError`; a
  negative rate ran the gate backwards, so each period began silent.
- **`amplitude_modulation` and `frequency_modulation` refuse a negative
  rate.** `modulated_noise` already did: for an asymmetric modulator
  table it is a different modulation, not the same one reversed.
- **A zero modulation rate leaves the carrier unmodulated.** It did in
  `modulated_noise`, but `amplitude_modulation` held its modulator at the
  table's first entry and scaled the carrier by it (by half, for the
  default sine at full depth), and `frequency_modulation` shifted its
  pitch the same way for a table that does not start at zero.
- **`spatial_motion` refuses a sound that is not mono.** Its message
  says so, where it used to be one about broadcasting, and a zero
  duration no longer renders two seconds of tone before returning
  nothing.
- **The far ear hears nothing before the sound reaches it.** The
  fractional delay behind `localize_linear` and `spatial_motion` read the
  first sample for every position before the start, so the far ear held
  it for the whole interaural delay: a click at the start arrived as a
  plateau some 27 samples long. Outside the signal it now reads silence,
  as `localize` pads.
- **A source on an ear is heard by that ear alone.** At zero distance the
  intensity ratio was 0 / 0, and `localize_linear` and `spatial_motion`
  returned NaN for that channel. Its limit, which `localize` already
  renders, is the near ear in full and the far one silent.
- **`localize2`'s brute-force method resynthesizes each partial in
  phase.** The FFT's angles are a cosine's and it read a sine table, so
  every partial came back a quarter cycle early: a sine as minus a
  cosine, and a sound of several partials as a different waveform. Its
  output is now longer than the input by the largest interaural delay,
  rather than by some thirty samples more.
- **`localize` accepts a list, as documented.** It raised `TypeError`
  when scaling one by the intensity ratio.
- **The localization routines render their default sound at the rate
  asked for.** Called without a sound, `localize`, `localize_linear` and
  `localize2` rendered the default note at 44.1 kHz whatever
  `sample_rate` was: at 8 kHz, eleven seconds of it at 40 Hz.
- **`pan_transitions` pans the sound it is given.** It mixed the
  envelopes into it rather than scaling it by them, so the sound came
  back unpanned under full-scale ramps, and panning silence returned the
  envelopes themselves. The result now has the sound's length, holding
  the final position past the end of the transitions, and each leg is a
  whole number of samples as other durations are.
- **`louds` given sample counts uses the deviations it was given.** That
  branch passed its arguments by position one place over, so each
  `alpha` became a deviation in decibels and `trans_devs` was never
  read: a 6 dB rise came out as 1 dB. A transition with no samples is
  refused by name, where both branches failed on its missing last value.
- **`reverb` handles a response that is all first period, or one sample
  long.** The first failed with a broadcast error, because `noise` reads
  zero samples as "not given"; the second divided 0 / 0. A duration of
  less than a sample is refused by name.
- **`trill` refuses notes shorter than a sample.** They rounded to zero
  samples, which `note` also reads as "not given": a millisecond at
  50,000 notes a second came back as twelve seconds.
- **`localize2` answers an empty sound with an empty stereo array.** The
  other localizers already did; its FFT refused zero points.
- **`sing` names a note outside the range it can write.** That range is
  MIDI 12 to 96, and it raised a bare `KeyError`. It also accepts
  `effect="flite"` for the voice it loads, keeping `"flint"`.
- **`stretches` makes each repeat as long as its duration.** Positions
  that rounded to one past the fragment's end were dropped rather than
  held, so a repeat fell short by half a fragment sample's worth of
  output: ten samples stretched to twelve seconds lost 26,460. An empty
  fragment gives an empty result rather than `ZeroDivisionError`.
- **`Sequencer.add_note` refuses a note that starts before zero.**
  Rendering placed it at a negative offset and failed with a broadcast
  error.
- **`convert_to_stereo` duplicates a single channel written as one row.**
  It returned the row unchanged, one channel from a routine promising
  two.
- **`reverb`'s tail spans the band at any rate.** It asked `noise` for a
  band up to half its own rate without passing the rate, so the band was
  built at 44.1 kHz: at 8 kHz the tail held 95% of its energy below
  680 Hz rather than near 4 kHz.

### Tests

- **The stimulus generators have a mutation audit.** The new `stimuli`
  area measures carriers at 8 kHz, the amplitude envelope, the isochronic
  gate and ramp sample by sample, the band and rate of modulated noise,
  the direction of a frequency sweep, the orbit's azimuth through several
  cycles, and every routine's declared defaults.
- **The localization filters have a mutation audit.** The new
  `localization` area checks each routine's delays and gains against
  geometry computed independently: the far ear of a ramp, exact tones
  through both `localize2` methods either side of the 4 kHz crossover,
  the fractional delay on a parabola, and the energy `brute` keeps.

### Documentation

- **`sing` has a docstring, as do the helpers that write its score.** It
  was the one public routine that raised without saying so.
- **Only `localize2` measures an angle from straight ahead,** and `hrir`
  and `spatial_motion` no longer say that every routine measures from
  the ear axis.
- **`localize2` says how it measures an angle.** From straight ahead and
  positive to the left, where `localize` and the other routines measure
  from the ear axis; and it has no distance, which its docstring used to
  ask for. `localize` states the speed of sound it uses (331.3 m/s at
  0 °C, not 331.2) and a diffraction delay of 0.7 ms rather than 0.7 s,
  and `localize_hrtf` no longer claims to use its `sample_rate`.

### Maintenance

- **An entry without a headline stops the release.** The Zenodo record
  summarises a release by each changelog entry's bold headline, and
  silently left out the entries without one: four of eight at 1.8.1.
  The release gate refuses them, `tools/zenodo_sync.py` refuses to send
  such a summary, and a test checks the newest section on every push. A
  headline whose bold ends at a comma is carried to the end of its
  sentence, rather than shown cut off there.
- **The subject check tries a vocabulary service three times.** GEMET
  failed now and then and answered a moment later, and twice that
  stopped a release gate that had passed everything else. A 4xx is
  still an answer, and is not retried.

## [1.8.3] - 2026-09-23

### Fixed

- **Localized sequences time every segment with the same clock.**
  `note_with_vibrato_seq_localization` now rounds every vibrato segment
  down to a whole sample, as its pitch and movement segments already do.
  Fractional sample counts previously added a sample to each segment,
  shifting modulation boundaries and sometimes extending the note.
- **A one-sample pitch transition no longer corrupts the rest of the
  note.** It divided by zero and poisoned the accumulated phase. Pitch
  endpoints must be positive, and a movement duration shorter than one
  sample raises `ValueError` because it cannot define a velocity.
- **A finished path holds the gain of its destination.** When movement
  ends before the note, its gain now corresponds to the final
  coordinates. It previously held the distance from one sample before
  arrival while already treating the source as stationary.
- **The localized sequence accepts the waveform tables it documents.**
  List, tuple and integer tables are converted to floating-point arrays
  before lookup and gain scaling.
- **`note_with_vibratos_glissandos` has the same corrections.** It also
  floors each vibrato segment to a whole sample and handles one-sample
  pitch transitions without corrupting the accumulated phase. It requires
  positive pitch endpoints and accepts nested list and tuple waveform
  tables. The `PV_` MASS comparison records the timing correction against
  its unchanged reference fixture.
- **`trill` times each note's envelope at its own sample rate.** It passed
  `sample_rate` to `note` but not to `adsr`, so at any rate but 44,100 Hz
  the 20 ms attack and decay and the 10 ms release were rescaled by the
  ratio: at 8 kHz each lasted 5.5 times as long.
- **A one-sample glissando sounds its starting frequency.** In
  `note_with_glissando`, `note_with_glissando_vibrato` and
  `note_with_two_vibratos_glissando` it divided zero by zero. Its
  frequency was NaN, which the integer table index turned into an
  arbitrary entry behind a `RuntimeWarning`. A zero curve index still
  jumps to the end, as in the sequences.
- **An exponential path holds a coordinate that does not change.** In
  `note_with_vibrato_seq_localization`, a source straight ahead (`x = 0`)
  or on the ears' axis (`y = 0`) was refused as if its path crossed the
  listener. The refusal of a coordinate that reaches or crosses zero now
  says so.

### Tests

- **The localized sequence is measured, not just run.** Tests check its
  pitch curves, independent vibratos, waveform changes, Doppler shifts,
  interaural delays and distance gain.
- **The unlocalized sequence and Doppler oscillator are measured too.**
  Tests check curved glides, modulation boundaries, independent vibratos
  and changing timbres, and each ear's Doppler frequency and distance
  gain, including initial delay, subsonic motion, temperature and short
  renders.
- **The oscillator mutation audit is closed.** Tests measure where short
  glissandi land, trills at another sample rate and at one note a second
  or fewer, and exponential paths on an axis. They check that only the
  glissando with a linear method suggests it, and pin the remaining
  routines' defaults. `MUTATION_AUDIT.md` records all 18 accepted
  survivors.

## [1.8.2] - 2026-09-21

### Fixed

- **The second vibrato reads the waveform table it was given.**
  `note_with_two_vibratos` and `note_with_two_vibratos_glissando` looked
  the second oscillatory pattern up in the *first* vibrato's table, as the
  MASS reference still does, so `sec_vibrato_waveform_table` and `tabv2`
  were accepted, documented, and used only for their length: asking for a
  square second vibrato under a sine first one gave back a sound identical
  to two sines. Two tables of different lengths were worse — the modulus
  came from the second table and the lookup from the first, so the shorter
  one was indexed past its end and raised `IndexError`. No mutant found
  this one: the name was wrong rather than the arithmetic, and swapping
  one valid table for another is not an edit mutation testing makes. The
  `VV` and `PVV` rows of `RECONCILIATION.md` stay sample-exact, both
  reconciliation cases passing the same table twice.
- **A distorted vibrato is a real number, and does not latch.** The same
  signed `** alpha` the tremolo carried also sat in the vibrato of
  `note_with_vibrato`, `note_with_two_vibratos`,
  `note_with_glissando_vibrato`, `note_with_two_vibratos_glissando`,
  `note_with_vibrato_seq_localization` and `note_with_vibratos_glissandos`
  — the last of these found only on a second pass, because its `**` ended
  a line and its index began the next one, so a search for `** alpha` did
  not see it. There the distorted quantity is a
  frequency, so the NaN flowed into the accumulated phase and then into an
  `int64` cast, which turns NaN into `INT64_MIN`; taken modulo the table
  length that is one fixed index. A note played normally until the vibrato
  pattern first went negative and then held **full-scale DC** for the rest
  of its length, every sample finite and inside full scale.
  `note_with_vibrato(duration=0.2, vibrato_freq=5, alpha=0.5)` rendered
  4,411 samples of a note and 4,409 of constant −1.0. The index now
  applies to the magnitude with the sign kept, through one shared
  `_signed_power` that returns an index of 1 untouched, so every
  undistorted render — which is every case in `RECONCILIATION.md` — is bit
  for bit what it was. The five *glissando* uses of `alpha` are unaffected:
  those raise the article's own non-negative ramp.
- **A distorted tremolo is a real number.** `tremolo` and `tremolos` raised
  the signed oscillation straight to `alpha`, which has no real value
  wherever the waveform is negative: `tremolo(alpha=0.5)` returned NaN for
  half of every envelope, behind a NumPy warning, and an even `alpha`
  rectified the pattern into one that could only ever boost. The index now
  applies to the magnitude with the sign kept, so `alpha=1` and every whole
  odd `alpha` compute what they always did and the rest are a
  distortion that stays symmetric in decibels. The article gives the
  tremolo no `alpha` at all; `DISCREPANCIES.md` records that.
- **`adsr` departs from zero and returns to it, as its docstring says.**
  `to_zero` is a duration in milliseconds, and it was passed on as a bare
  ratio where `fade` reads a percentage, making it a hundred times smaller
  than it says it is: below about 2.3 ms at 44.1 kHz it rounded to no
  samples at all, so `adsr(to_zero=1)` was byte-identical to
  `adsr(to_zero=0)` and the envelope began and ended at `db_dev`. The MASS
  reference carries the same line, so `AD` and `ADS` are now divergent rows
  of `RECONCILIATION.md` with a stated reason rather than sample-exact
  ones, and `trill` carries the correction through the notes it shapes.
- **`cross_fade` measures the overlap at the rate it was given.** The fades
  were cut at `sample_rate` while `mix_with_offset` placed the second sound
  at its own default of 44.1 kHz, so at every other rate the two sounds met
  at full level instead of crossing: a steady 3 and a steady 5 crossfaded
  at 8 kHz summed to 8. This is the defect the 1.8.1 export fades had, in
  the one other place a rate was not passed on.
- **`cross_fade` refuses an overlap it cannot make.** A duration of zero
  reached `fade` as "not supplied" and multiplied a whole sound by a
  two-second envelope, and a duration longer than the shorter of the two
  sounds ran off its end. Both raised a NumPy broadcast error naming two
  sample counts; both now raise `ValueError` naming the duration.

### Maintenance

- **The mutation audit covers the envelopes and the oscillators.**
  `tools/mutation_audit.py` takes an `--area`. The `envelopes` area mutates
  `am`, `tremolo`, `tremolos`, `adsr`, `adsr_vibrato`, `adsr_stereo`,
  `fade` and `cross_fade`; the `oscillators` area mutates
  `music/core/synths/notes.py`. The defects above came out of them. A
  mutant that hangs is now reported as detected rather than as an
  incomplete run: `trill` accumulates samples in a `while` loop, and four
  of its mutants run forever instead of returning a wrong answer. See
  `MUTATION_AUDIT.md`.

- **Installed-wheel CI covers Linux, macOS and Windows** on Python 3.12,
  including artifact provenance, WAV/FLAC rendering and session ramps.
  The full Python 3.10–3.14 suite and minimum-dependency checks run on
  Linux. Checkout, Python setup and Pages actions use Node 24 releases.
- **Release verification now runs the remaining manual checks.** Examples,
  strict article coverage, live MASS reconciliation and strict vocabulary
  checks run before publication. Unexpected missing evidence stops the
  gate; the two known EuroSciVoc exceptions remain visible. Explicit
  reference paths cannot silently fall back to a different checkout.
- **Built wheels are tested outside the checkout.** Release builds and CI
  install the selected wheel into a temporary directory and verify import
  and metadata origins, version, typing marker and rendered audio. An
  editable installation cannot make an incomplete wheel appear to work.
- **The release gate can run during development.** `release.py verify`
  checks and builds an already released version without publishing it.
  `--skip-gate` explicitly reports skipped verification; wheel smoke checks
  still run. Failed commands preserve both their reports and warnings.
- Complete the 1.8.1 Zenodo metadata sync after its API recovered: 19
  controlled subjects, 45 keywords and release notes verified in DataCite.

## [1.8.1] - 2026-09-16

### Fixed

- **Shared stereo normalization stays within full scale when the channels
  have different offsets.** With `remove_bias=False` and
  `normalize_sep=False`, the shared affine map now uses the range of the
  whole signal. Previously `[[0, 1], [1, 2]]` normalized to
  `[[-1, 1], [1, 3]]`, and writing it clipped the second channel flat.
  Default mean-removing normalization is unchanged.
- **File-export fades use the output sample rate.** Both writers now pass
  `sample_rate` into their envelope generator. A requested 100 ms fade in
  an 8 kHz file previously lasted about 551 ms; at 48 kHz it was about
  8% short. This also fixes `write_audio` and FLAC output. A NumPy array
  specifying the two fade durations is accepted by the writers as well
  as by their argument helper.
- **Session ramps are fitted before phases are placed.** Oversized and
  competing ramps are shortened to the available phase lengths, using
  the same effective crossfade for both neighbors. Short phases no longer
  produce invalid overlaps or silently lose their ending fade. Callable
  phases retain their total requested duration; array phases keep their
  samples and contribute the time left after their effective overlaps.

### Tests

- **Targeted mutation testing strengthens normalization, export and
  session assertions.** The selected tests detect 698 of 767 mutations,
  up from 617 after adding 68 cases, strengthening existing assertions
  and selecting two existing regression tests. All 69 survivors were
  reviewed and accepted with stated reasons. `MUTATION_AUDIT.md` records
  the scope, tool limitation and reproducible isolated runner. No further
  production defect was found during this audit.

### Documentation

- Record the September 2026 findings and prioritized follow-up work in
  `ROADMAP.md`, with the correctness patch and mutation audit completed
  and release-workflow checks next.
- Correct stale assessment counts and claims about interval naming;
  describe which figures the automatic assessment actually checks.
- Apply envelopes in the documentation landing-page example so adjacent
  notes do not click at the joins.
- Correct the archival abstract's article coverage to 46/47 equations
  (all 46 testable) and the assessment to 17/19 confirmed vocabulary
  subjects. Align release guidance with the existing stimulation metadata.

## [1.8.0] - 2026-09-10

### Note for anyone upgrading

**Unlike 1.7.0, this one changes what some routines return.** Nothing is
removed or renamed and no import breaks, but five things sound or measure
differently, and six that used to fail confusingly now refuse by name.

*Renders that differ.* `pan_transitions` moves between the points it was
given rather than interpolating every leg from the first, so anyone
passing more than two pan positions was getting a different sound from
the one they asked for and now gets theirs. `fade` returns the length it
was asked for at `perc=100` and with `method="linear"`, where it used to
return that plus two seconds. `trill` renders its last note when the note
length divides the duration exactly, where it used to drop it -- at
48 kHz that was a quarter of a half-second trill. `noise` and
`gaussian_noise` are correct for an odd number of samples, where one
raised and the other silently discarded an imaginary part worth 8.7 % of
the signal. `binaural_beats` and `monaural_beats` render nothing for a
zero duration, where they rendered two seconds of audio.

If you have rendered audio you need to reproduce bit-for-bit, those five
are the ones to check. Everything else in the package returns what it
returned in 1.7.0.

*Refusals where there was nonsense.* `mix` names a stereo argument
instead of failing inside numpy about broadcasting. The two exponential
glissandos that took no ratio -- `note_with_glissando_vibrato` and
`note_with_two_vibratos_glissando` -- refuse a non-positive frequency
rather than casting a NaN contour to a table index and rendering the
result. `fade` refuses a percentage outside [0, 100] and a method it does
not have. `normalize_mono`, `normalize_stereo` and both `write_wav`
routines say when there is nothing to normalize. `Being.stay` refuses a
way of sequencing it does not have. None of these was working before; all
of them were failing in a way that named the wrong thing.

*One thing that used to raise and now works:*
`CanonicalSynth.synthSetup` accepts the wavetables its three table
parameters are for. Passing one raised an ambiguous-truth-value error.


### Fixed
- **A zero duration renders nothing, everywhere.** Of the twenty-seven
  routines that take a duration, sixteen always did; in `binaural_beats`
  and `monaural_beats` it rendered **two seconds of audio**, and in
  `amplitude_modulation`, `isochronic_tones`, `modulated_noise` and
  `trill` it failed with a numpy message about broadcasting or about
  concatenating nothing. The remaining five refused, only one of them
  about the duration itself.

  The two-second answer is the one worth explaining. Every routine in
  `music.stimulation` sizes itself with a helper that returns zero
  honestly, and then renders with `note(number_of_samples=count)`, where a
  count of zero means "not supplied" and gives back the two-second
  default. The count was right; passing it on is what laundered it. So
  asking for no sound got two seconds of it, which is the one answer
  nobody could want. The same falsy-zero trap as the `fade` defect below.

  An empty render now keeps the shape the routine would otherwise have
  returned -- `(0,)` from a mono routine, `(2, 0)` from a stereo one -- so
  it still stacks and mixes with real sounds. `noise`, `gaussian_noise`
  and `note_with_doppler` briefly refused a zero duration instead; they
  render nothing again, which is what the other twenty-four always did.

- **`normalize_mono` and `normalize_stereo` say when there is nothing to
  normalize**, rather than letting numpy report a zero-size reduction.
  This is the other half of the decision above: if a zero duration is a
  legitimate request, the refusal belongs where an empty sound stops
  being something anyone can act on, which is the sink rather than the
  twenty-four routines that can legitimately render nothing. It is what
  `write_wav_mono` and `write_wav_stereo` report too, and it is one call
  from wherever the zero was computed.

- **A wholly linear `fade` came back longer than it was asked for**, in
  two separate ways. `perc` is how much of the fade is linear, and at 100
  the exponential part is zero samples long -- but `loud` reads
  `number_of_samples=0` as "use the default duration", so it returned two
  seconds of envelope instead of none. `method="linear"` handed the whole
  sample count to `loud` the same way, so a fade of zero duration came
  back two seconds long down that branch too. Three routines in this
  release fell into the same trap, in three different files. A half-second fade came back 110,250 samples rather
  than 22,050: the default length added to the one requested. The other
  side of the same split was already guarded. `fade(perc=100)` is now
  exactly `fade(method="linear")`, which is what it always meant.
- **Two of the three exponential glissandos rendered NaN as a sound.**
  They sweep by `start * (end / start) ** t`, so a start of zero divides
  and a negative frequency raised to a fractional power is NaN -- and the
  frequency contour is cast to an integer table index, so the NaN became
  some index and the render came back finite, plausible and meaningless.
  `note_with_glissando` refused this; `note_with_glissando_vibrato` and
  `note_with_two_vibratos_glissando` did not. One helper now refuses for
  all three, and a linear glissando may still sweep from zero.
- **`mix` read a stereo sound's two channels as its length.** It pads to
  the longer of its two arguments, and `len()` of a `(2, n)` array is 2,
  so a stereo argument reached numpy as a length of two and failed there
  with a message about broadcasting shapes -- naming neither the argument
  nor the mistake. It refuses now, and points at `mix_stereo`. The same
  defect `iir` had.
- **A trill dropped its last note whenever the note length divided the
  duration exactly.** The loop that lays the notes down stopped when the
  next one would not fit, and tested `<` where it meant `<=`, so a note
  landing precisely on the boundary was rejected. Half a second at eight
  notes a second is four notes; at 48,000 Hz it rendered three, a quarter
  of the duration missing. At 44,100 the note length is 5512.5 and the
  accumulated pointer landed just under the bound, so the same call was
  right and nothing noticed.

  Two tests recorded the defect as intended behaviour rather than
  catching it. One asserted three notes for a duration holding four, with
  a comment saying "the loop stops when the next one would not fit" -- it
  did fit. The other allowed the length to be wrong by `sample_rate / 8`,
  which is one whole note: a tolerance the size of the thing being counted
  cannot tell a right answer from a wrong one. Both now assert exactly.

- **`CanonicalSynth.synthSetup` could not be given a wavetable.** Its
  three table parameters were guarded with `if not table`, and a
  wavetable is a numpy array, so passing one raised "the truth value of
  an array with more than one element is ambiguous". Only the path that
  fills in a default had ever run. They test `is None` now.
- **`Being.stay` raised `UnboundLocalError` for a method it does not
  have.** 'straight' and 'perm' bind a sequence and anything else bound
  nothing, so the failure was reported from the line that tried to use
  the name rather than from the argument that was wrong -- the same rough
  edge `fade` had. It refuses by name now.
- **`InterestingPermutations.even_odd` guarded a cycle length that cannot
  be zero.** The loop it counts is entered only when the point is
  unvisited and its body runs before the condition is tested again, so
  the guard was always true. Removed, which an exhaustive check over all
  720 permutations of six elements confirms is safe.
- **Both noise routines were broken for an odd number of samples.** Each
  builds a spectrum and inverts it, and a real signal's spectrum has
  `X[N - k] = conj(X[k])` -- which needs `(N - 1) // 2` conjugate pairs
  whatever the parity. Both sliced at `N // 2` instead. `gaussian_noise`
  raised "could not broadcast input array from shape (5511,) into shape
  (5512,)"; `noise` wrote every conjugate one position early, left the
  last bin at zero, and inverted a spectrum that was not Hermitian --
  so the inverse transform came back complex and `.real` discarded an
  imaginary part worth 8.7 % of the signal, silently. An odd-length noise
  was not the noise its spectrum described.

  Half a second at 22,050 Hz is 11,025 samples, which is how this
  surfaced. Even lengths, including every default, are unchanged.

- **`gaussian_noise` refused a band reaching below 0 Hz by giving up on
  a negative array length.** `mean` and `std` name a band in units of
  3000 Hz, so `mean=0` asks for -750 to 750 Hz and `mean=1, std=3` for
  -1500 to 7500. The negative index reached `np.zeros(-1500)`, which is
  "negative dimensions are not allowed" -- numpy giving up on a line that
  was trying to do something else. The band is now read as the positive
  part of itself, and one lying entirely below zero is refused with the
  message that already existed for a band holding no frequency.

  Its `mean` and `std` also had `_description_` where their descriptions
  should be, which is the placeholder a docstring generator leaves. They
  name a band rather than a distribution, despite the routine's name and
  theirs, and now say so.

- **Five routines stopped somewhere unhelpful on a degenerate argument**,
  and each now refuses with a `ValueError` that names it: `noise` and
  `gaussian_noise` given a duration shorter than one sample (an
  `IndexError` and a division by zero), `gaussian_noise` given a `std` of
  zero, which zeroed every coefficient and then normalized an all-zero
  spectrum into NaN behind a warning, `note_with_doppler` given the same
  zero duration, `trill` given no notes per second, and
  `rhythm_to_durations` given nothing that fixes a duration, which divided
  `None` by a sum.
- **`fade` refuses a percentage outside [0, 100] and a method it does not
  have.** They reached an `IndexError` from inside the routine and an
  `UnboundLocalError` on a name it never bound.
- **`pan_transitions` interpolated every leg of a pan from the first
  position rather than from the one the leg before it reached.** The
  loop assigned its running start point once, before the loop, and never
  updated it, so with the defaults -- `p=((1,1),(1,0),(0,1),(1,1))` --
  the third leg ran `(1,1)` to `(1,1)` instead of `(0,1)` to `(1,1)`: a
  channel that should have risen from silence over two seconds sat at
  full amplitude for them, and the join before it stepped by the full
  scale, which is a click. Each leg now starts where the one before it
  ended, and the largest step anywhere in the default render falls from
  1.0 to 1.1e-5, which is the ramp's own step size.

  The docstring always said what it should do -- "each pan transition i
  starts and ends amplitude envelope of channel c in `p[i][c]` and
  `p[i+1][c]`" -- so this is the routine agreeing with its own
  documentation. It has no counterpart in the MASS reference, so nothing
  in `RECONCILIATION.md` moves. Anyone who was passing more than two pan
  positions was getting a different sound than they asked for and will
  now get the one they asked for.

### Added
- **`tests/test_artifacts.py`**, which sweeps every export that renders
  on its own defaults for two defects of the rendering rather than of the
  sound: a click, meaning a sample-to-sample step that the signal's own
  neighbourhood does not explain and that is large against its peak; and
  a DC offset, meaning a mean far from zero relative to RMS. Both are
  measured rather than eyeballed. The `pan_transitions` defect above is
  what it found. Issue #76.

  The steps that are not defects are registered with the reason each is
  there -- a gate is a step twice per pulse, an impulse response is an
  impulse, the far ear of a localisation is the near ear delayed and so
  begins with zeros -- and a test fails if a registered routine stops
  stepping, so the register cannot rot into a list of stale excuses.
  Separately registered are the renders the measure cannot speak about:
  a random signal has no neighbourhood that explains anything.

- **Four more artifact classes, measured**, in the same sweep. Each is a
  property of the synthesis rather than a defect, and each is now a number
  that cannot move without a test failing.

  *What a zero frequency renders.* An oscillator asked for no frequency
  never advances through its table and holds the value it starts at,
  which for a bare note is the bottom: a constant -1, a DC offset at full
  scale. Seven routines do it, and it is arithmetic rather than a defect.
  It is recorded because the DC sweep looks only at what a routine
  renders on its defaults, so this whole class of input was unexamined;
  the sweep over degenerate parameters now checks the mean too.

  *What the click measure cannot see.* It is relative -- a step counts
  when it stands eight times over the median step around it -- so how
  large a click must be depends on how fast the signal already moves. In
  silence any step is found, in a 110 Hz note it takes 9 % of full scale,
  in a 440 Hz note 36 %, and in a 4 kHz note nothing is detectable at
  all, since eight times the local median is past the ±1 a sample can
  hold. The sweep coming back clean means no render carries a seam-like
  or gate-like step, not that no render clicks. Measured by bisection and
  pinned, so the blind spot is a known quantity.

  *Aliasing.* A wavetable is read sample by sample with nothing
  band-limiting it, so every partial above Nyquist folds back down. A sine
  has one partial and nothing to fold, straying 1.2e-08 of its energy off
  the fundamental at any frequency. A sawtooth at 10 kHz has **24 % of its
  energy away from any harmonic of the note being played**; a square 19 %,
  a triangular 1.5 %. The measure is blind when the sample rate is a whole
  multiple of the frequency -- the folded partials land on multiples of the
  fundamental and hide behind the harmonics -- so a sawtooth at 100 Hz
  reads as perfectly clean and is not. A test says so, because a blind
  spot nobody wrote down is worse than no measure.

  *Level on write.* `write_wav_mono` normalizes everything it is handed,
  so a passage at a hundredth of full scale and one at twenty-six times it
  both arrive at exactly full scale. The docstring said the first half;
  the consequence is that a piece written a phrase at a time is a piece
  whose dynamics are gone.

  *Quantisation.* The default wavetable holds 16,384 entries but only
  8,193 distinct values, each a multiple of 1/4096, so a bare note carries
  thirteen bits of amplitude however wide the file is. The 16-bit round
  trip measures 121 dB where this waveform at this depth predicts 96, for
  that reason and no other -- and the prediction is for a triangle, not
  the sine `6.02b + 1.76` assumes, which is the point above. The quantiser clips rather than wraps at the rails,
  which is now tested directly rather than only through the normalization
  that would hide it.

  *Mixing.* Summing a render with itself is exactly twice it and summing
  it with its inverse is exact silence -- no phase error anywhere. But
  `mix_with_offset` truncates its offset to whole samples, so half a
  sample is no offset at all and a finely swept offset is a staircase.

- **The tolerances were audited the way the branches were.** Wrapping
  `pytest.approx` for one run and recording every scalar comparison gives,
  for each assertion, how wide its tolerance is against the quantity
  measured and how much of that width the real error uses. Thirteen sites
  allowed more than 5 % of the value; five used more than 90 % of what
  they allowed. That second number is the interesting one -- an assertion
  passing by the whole of its margin is either fragile or calibrated to a
  defect, and the trill was the second.

  Four are now exact rather than approximate: the trill's length, the
  count of pulse onsets in an isochronic tone (nineteen, because the gate
  opens on the first sample and `diff` finds no rising edge in front of
  it -- a fact about counting edges that `abs=1` was hiding), the length
  of an offset mix, and what a sample at +1.0 comes back as after a write
  (the rail, exactly one least significant bit under). A fifth, the gap
  between 3 dB and 10 log10 2, is deliberately pinned and stays.

- **The coverage gate counts branches, not just lines.** It read 100%
  while twelve conditions had only ever gone one way, and three of the
  defects above were sitting in them: a truth test on an array, an
  unbound name, and a guard that could not be false. `--cov-branch` is
  now in CI and in the release gate, and the suite covers 848 of 848
  branches as well as 2,782 of 2,782 lines.

  `tests/test_branches.py` exists for exactly this and said so in its
  own docstring -- "the suite reached only the default of each" -- so the
  new cases went there. Reaching a branch is not the same as covering
  it: the first eleven tests took the side that was already covered, and
  it took reading which *exit* was missing to write the ones that count.

- **`tests/test_theory_properties.py`**, the same treatment for the half
  of the API that is not sound: conversions between units, names for
  intervals, sets of semitones, permutation groups, and the bonds. Before
  these two files, 24 of 126 exports had a property or a combination
  checked against them.

  That half suits laws because almost all of it is exact, so none of
  these tests carries a tolerance. A conversion has an inverse, and the
  constants everyone knows -- A440 at MIDI 69, six decibels to a doubling
  -- say the inverse is the right one rather than merely self-consistent.
  A size in semitones has one set of names and each names it back. The
  seven modes are one step pattern rotated seven ways, which is what the
  README claims about them. A peal on `n` bells is `n!` rows, each a
  permutation of the same bells, each differing from the last by exactly
  one adjacent swap. The melodic minor rises as the natural minor with a
  raised sixth and seventh and falls as the natural minor unraised. And
  the two halves meet: a scale becomes frequencies becomes samples, and
  the pitch that comes out is the pitch that went in.

  It found no defect. Four laws failed on the way in and the code was
  right every time, so each became a test of what the code does rather
  than of what I assumed it did.

- **`tests/test_properties.py`**, for the range between a routine's
  defaults and the edge of its parameters -- ordinary values that are
  simply not the default ones, and routines used together rather than
  alone. It is what found the odd-length noise defect above.

  *Parameters.* Every timed routine is held to rendering exactly
  `duration * sample_rate` samples, at four rates from 8 kHz to 48 kHz
  and three durations; 24 of the 26 are exact to the sample, and the two
  that are not are registered with the reason. A note reads as the
  frequency it was asked for across two decades of pitch at every rate.

  *Analyses.* The same render read more than one way, because a defect
  that hides from one measure usually does not hide from three: a
  spectrum for where the partials are, an autocorrelation for where the
  period is, Parseval for whether the two agree about the energy, and
  monotonicity for a fade, which no spectral measure would notice.

  *Combinations.* Algebraic laws over composed routines -- two
  multiplicative shapers commute, mixing associates and commutes,
  stacking associates, every designed filter is linear and homogeneous --
  and two round trips through the disk, a stacked mono piece and a
  localised stereo one, checked by correlation rather than by level so
  that a swapped channel or a doubled fade would show.

- **`tests/test_degenerate.py`**, the sweep that found eight of the
  defects above -- the rest came from probing the same edges by hand
  before it existed, which is the argument for having it.
  It sets every numeric parameter of every export that renders on its own
  defaults to zero -- 155 pairs -- and holds each to one of two answers:
  it works, returning finite samples, or it refuses with a `ValueError`
  that says what the caller did. Never a `ZeroDivisionError`, an
  `IndexError`, an `UnboundLocalError` or a message about broadcasting,
  since those name the line that gave up rather than the argument that
  was wrong; and never a warning, because a warning here means the
  routine carried on and returned something built out of NaN.

- **Filter stability, across the whole parameter range.** An unstable
  filter is silent about it until it is not: nothing in the coefficients
  says so on inspection and nothing in the sound says so until it rings
  for ever or grows without bound. Every design's poles are now checked
  inside the unit circle at every cutoff, centre and bandwidth worth
  asking for -- the closest call is 0.999994, from a one-pole design at a
  cutoff of a millionth -- and every impulse response is under a millionth
  of its peak within a tenth of a second.

  Measuring this needs the package's own convention: `iir` puts a plus on
  the feedback sum, so the characteristic polynomial is
  `[b0, -b1, -b2, ...]` rather than `b`. Reading it the usual way reports
  a stable filter as unstable, which is how the measure was written the
  first time.

- **Intermodulation.** Amplitude and frequency modulation put their
  sidebands exactly where the model says -- a 5 kHz carrier modulated at
  300 Hz is 4700, 5000 and 5300 and nothing else -- and a carrier near the
  top of the band swung wide folds, which is the aliasing above arriving
  by a second route. A glissando swept past Nyquist stays finite and
  inside the band rather than breaking.

### Changed
- **The README's scale and the tutorial's melody shape their notes before
  stacking them**, and say why. A note ends wherever its phase lands and
  the next one opens at the bottom of its wavetable, so raw notes joined
  end to end step by up to the full scale -- on nine of the twelve joins
  in the scale the README opens with. `adsr` runs each note to silence at
  both ends and the joins fall to 1e-4. Nothing about `note` or
  `horizontal_stack` changed; the examples did.
- **`pan_transitions` says in its docstring that it does not read
  `method`.** 'lin', 'circ' and 'exp' all render the same linear ramp.
  `ASSESSMENT.md` lists it, and a test pins it, so implementing the three
  laws is a deliberate change rather than a surprise.

## [1.7.0] - 2026-09-06
### Note for anyone upgrading
**Nothing that imports from `music` breaks, and no routine that existed in
1.6.0 returns anything different.** Six names are added -- `setup_hrtf`,
`hrir`, `available_azimuths`, `hrtf_dir`, and the `ELEVATIONS` and
`KEMAR_URL` constants -- and none is removed or renamed.

`music.singing.paths._cache_root` still resolves; the function moved to
`music.utils.cache_root`, because two features now keep a large external
resource in the per-user cache and neither is a singing concept.

### Added
- **`music.hrtf`**, which fetches and reads real head-related impulse
  responses. `localize_hrtf` arrived in 1.6.0 as the step that applies a
  pair; this is where a pair comes from. `setup_hrtf()` fetches Gardner
  and Martin's KEMAR measurements -- 710 directions on a mannequin at MIT,
  freely redistributable, about 1.3 MB -- into the user's cache, the same
  arrangement `music.singing` uses for eCantorix and for the same reason.
  `hrir()` reads the direction nearest the one asked for, and reports
  which one that was.

  This is what `ASSESSMENT.md` has listed since the file existed as the
  largest gap in the package: the geometric routines carry neither
  elevation nor front-against-back, because they model a head as two
  points on an axis. A measured ear has no such symmetry. Front and behind
  differ by 0.37 in the impulse response and 40 degrees of elevation by
  0.54, measured in tests that run only where the measurements are
  installed and skip in CI. What CI checks is the reading, the two azimuth
  conventions and the nearest-angle search, against a synthetic dataset in
  MIT's layout.

  It closes that gap by reading someone else's measurements, not by
  modelling a head: a direction MIT did not measure is answered with the
  nearest one they did, and a mannequin is an approximation for any
  listener whose own ears differ. The geometric routines are untouched.

  The two azimuth conventions are the trap here. MIT measures from
  straight ahead, clockwise; this package measures from the ear axis,
  counter-clockwise, with 0 to the right. A test checks the conversion at
  the four cardinal directions, and another asserts that a source at
  azimuth 0 really is louder in the right ear.

### Fixed
- **The test suite downloaded from the internet.** `setup_hrtf` has a
  default for every argument, so the zero-argument sweep in
  `test_public_api.py` called it, and six CI runners each fetched the
  KEMAR measurements from MIT. It passed -- the call returns a path -- and
  only `hrir` failing on a runner that had not got there yet made any of
  it visible.

  `conftest.py` now refuses any non-local URL for the whole suite, so a
  test that reaches out fails instead of succeeding quietly. A `file://`
  URL still works, which is how the fetching path is tested against a
  local archive. Both routines are excluded from the sweep, and a test
  fails if that exclusion ever names something the package no longer
  exports.

- **`Bonds.render` refused an integer duration taken from an array.**
  `numpy.float64` subclasses `float` and `numpy.int64` does not, so
  testing for `(int, float)` sent it to the sequence branch, which
  iterated over a scalar and raised. It tests against `numbers.Real` now,
  which is what the rest of the package does and for the same reason.

### Changed
- **The per-user cache directory is decided in one place**, `utils.cache_root`,
  rather than inside `music.singing.paths`. Two features now keep a large
  external resource there and neither is a singing concept.

## [1.6.0] - 2026-09-06
### Note for anyone upgrading
**Nothing that imports from `music` breaks, and nothing returns anything
different.** Seven names are added -- `localize_hrtf`, `interval`,
`interval_names`, `interval_between`, `consonance`, and the
`SIMPLE_INTERVALS` and `CONSONANCE` tables -- and none is removed or
renamed. Every routine that existed in 1.5.0 renders the same samples.

The one thing worth knowing is what `localize_hrtf` is not: it applies a
pair of head-related impulse responses that the caller supplies, and the
package ships none. It is the convolution step, not an HRTF, and the gap
`ASSESSMENT.md` records is still open.

### Added
- **`localize_hrtf`**, which applies a pair of head-related impulse
  responses to a mono sound. The article says the complete localization --
  height, and front against back -- is given by an HRTF, and that applying
  one is a convolution; this is that convolution, once per ear.

  **It is not an HRTF and does not close the gap `ASSESSMENT.md` records.**
  The package ships no impulse responses, and where one comes from -- a
  measured database such as CIPIC, an interpolation between measured
  directions, a synthesised generic head -- is the research rather than the
  signal processing. A test asserts that no measured data is vendored, and
  the test that pins `localize` rendering 90 degrees and -90 degrees alike
  still passes, which is what would notice if this entry ever stopped
  being true.

- **Intervals by their traditional names**, in `music.theory.intervals` and
  exported as `interval`, `interval_names`, `interval_between` and
  `consonance`. `notesInMusic.tex` tabulates the simple intervals against
  their semitone counts and states the rules that generate the rest: a
  degree is one more than the steps it spans, a compound interval is the
  simple one plus a multiple of seven degrees, a major interval lowered by
  a semitone is minor, and a perfect or major one raised by a semitone is
  augmented. All of it is implemented and checked, including the article's
  own three worked examples -- `7 + P4 = P11`, `M9`, `m16` -- and its
  statement that `aug3` has five semitones.

  The two intervals the article declines to settle are recorded as
  unsettled rather than forced into a category: the perfect fourth, "a
  perfect consonance when considered as an inversion of the perfect fifth
  and a dissonance or an imperfect consonance otherwise", and the tritone,
  which is "consonant in some cultures".

  This was the last equation of the article that the package did not
  implement. `tools/article_coverage.py` now reports 46 of 47 cited by a
  test, which is all 46 that a test could settle; the one left is
  `eq:vinculos`, which is a schema rather than a formula and which
  `music.bonds` is the place for.

### Fixed
- **The Zenodo record carried the whole changelog.** 1.5.0 put fourteen
  thousand characters of it on the archival landing page, which is the
  right shape for a file a maintainer reads and the wrong one for a record
  someone lands on. `tools/zenodo_sync.py` now sends the headline of each
  entry -- the summary this changelog has already written -- with the
  upgrade note kept whole and a link to the rest. Four thousand characters
  rather than fourteen.

- **The source distribution shipped tests that could not run.** It carried
  thirty-eight test files and none of `conftest.py`, `pytest.ini`,
  `tools/`, `docs/` or `tests/fixtures/`, so unpacking the 1.5.0 tarball
  and running `pytest` gave two collection errors and no tests. Anyone
  building from source to verify it -- a distribution packager, or anyone
  doing `pip download --no-binary` -- got that. It has been true of every
  release, not just this one: `tests/test_tutorial.py` has always needed
  `docs/tutorial.rst` and `docs/` has never been in the tarball.

  There is a `MANIFEST.in` now, and `tools/check_sdist.py` builds the
  sdist, unpacks it and runs the suite from inside it. That check is part
  of the release gate, since every other check in the repository runs
  against the working tree, where the missing files are present.

  Both it and `tools/release.py` clear `music.egg-info` before building.
  setuptools reuses the `SOURCES.txt` it left there rather than re-reading
  the manifest, so a file dropped from `MANIFEST.in` keeps being shipped --
  which is how the new check passed the first time it was pointed at a
  deliberately broken manifest.

## [1.5.0] - 2026-09-05
### Note for anyone upgrading
**Two exported routines now produce different samples.**
`note_with_vibratos_glissandos` and `note_with_vibrato_seq_localization`
were multiplying their frequency contour by the wrong thing -- see the
first entry under Fixed -- so anything rendered with them before this
version was wrong, and re-rendering it will not match. Nothing else in the
package changes what it returns.

**Three names no longer resolve on `music`**: `music.Any`,
`music.TYPE_CHECKING` and `music.PackageNotFoundError` were implementation
imports that leaked into the namespace. They were never in `__all__` and
never documented, and are private aliases now. Import them from `typing`
and `importlib.metadata` as their owners intend.

**`music.profile` no longer raises.** It returns the dictionary its
docstring has always described, so a caller that was catching
`NotImplementedError` around it can stop.

### Added
- **Three examples for the new modules**: `scales_and_chords.py` renders the
  seven modes, a cadence and the harmonic series over its own fundamental;
  `filtered_noise.py` puts each of the four filter designs on white noise
  and sweeps a low pass across five octaves; `bonds.py` plays one line
  three times, changing only how its characteristics are bound to its
  pitch. `tools/run_examples.py` runs all thirteen on every release.

- **`music.bonds`**, the place `eq:vinculos` describes. That equation is a
  schema: it says the vibrato rate, the tremolo rate and their depths may
  each be a function of the note's frequency, and then says of those
  functions only that they "are arbitrary and dependent on musical
  intentions". No routine can implement a function the article declines to
  name, and no test can settle a claim like that. What can be built is
  where such a construction goes.

  `Bonds` takes any callable of the frequency -- or a constant -- for each
  of the four characteristics, and renders a sequence with every note bound
  at its own pitch. `proportional`, `inversely_proportional` and `stepped`
  are the two relations the article names as examples and one more for
  deciding by register. The tests check the place rather than a formula:
  that a bond is applied to every note, that it reads the note's own
  frequency, and that binding nothing gives the plain note.

- **`music.theory`**, the scales, chords and harmonic series of the MASS
  companion paper. `notesInMusic.tex` states the seven diatonic modes, the
  one step pattern every one of them is a rotation of, the three minor
  scales, the first twenty partials of the harmonic series, and the four
  triads with the thirds that extend them into tetrads. The package
  implemented none of it; it implements all of that now, exported as
  `scale`, `mode_by_rotation`, `harmonic_series`, `chord`, `add_seventh`
  and `invert`, with the tables beside them.

  Everything counts semitones from a tonic of zero, so `pitch_to_freq`
  turns a scale or a chord into frequencies and `note` turns those into
  sound. What the companion paper still describes and this does not is
  harmonic expansion, chromatic mediants, modulation and counterpoint.

- **Four IIR filter designs**, in `music.core.filters.design` and exported
  as `low_pass`, `high_pass`, `band_pass`, `band_reject` and
  `fraction_of`. `iir` applied coefficients a caller had to bring; these
  compute them, from `body.tex`'s equations `eq:passa-baixas`,
  `eq:passa-altas`, `eq:varAux`, `eq:passa-banda` and `eq:rejeita-banda`.
  This was the largest piece of the article's synthesis chapter the package
  left out.

  `tests/test_filter_design.py` checks each against the equation that
  writes it and against the behaviour the article claims for it: 3 dB down
  at the cutoff, a band as wide as asked for, a notch that reaches zero.

- **`DISCREPANCIES.md`**, where the article, the reference implementation
  and this package are recorded as disagreeing, with what each says, which
  one the package follows, and the test that fails if the disagreement
  stops being real.

- **`RECONCILIATION.md`**, the routine-by-routine comparison with the MASS
  reference implementation, and `tools/mass_reconcile.py`, which measures
  it. For each of the 35 routines and constants in the reference's
  `src/aux/functions.py`, the package either reproduces it sample for
  sample or diverges for a reason the register states: **26 exact, 5
  divergent, 4 where the reference does not run.** The tool fails when the
  register disagrees with what it measures, so a divergence cannot appear
  or widen without someone writing down why.

  This was the package's central unverified claim -- `ASSESSMENT.md` said
  the fidelity claim "rests on the docstrings rather than on a comparison",
  and issue #67 tracked it. Both that entry and the roadmap in `README.md`
  named `core/functions.py`, a 123-line file holding three routines; the
  line came from `notes.md`, written before the split into `synths/` and
  `filters/` that the same file's next bullet proposed.

  The reference is GPL-3 and this package is MIT, so it is never vendored.
  `tools/mass_reference.py` reads whatever checkout it is pointed at and
  only the numbers that come out of running it enter this repository, in
  `tests/fixtures/mass_reference.npz`. The reference also does not run:
  loading it at all needs four source patches, each listed with its reason.

- **`tests/test_article.py`**, which checks routines against the numbered
  equations of the article rather than against the reference
  implementation, citing each equation by the label its LaTeX source gives
  it, and **`tools/article_coverage.py`**, which measures how much of the
  article that is: **12 of 47 labelled equations** across `body.tex`,
  `spectra.tex` and `notesInMusic.tex`.

  `RECONCILIATION.md` established that the package agrees with the MASS
  reference implementation, and said in its own last section that this is
  not the same as agreeing with the article. This is the other leg. What it
  covers so far: the frequency a DFT coefficient stands for, the five noise
  colours coefficient by coefficient rather than by a fitted slope, power
  and the decibel, the Doppler ratio, and the tuning equation.

  It settles one row of the reconciliation register. `localize2` diverges
  from the reference for four corrections that were argued in comments; the
  first is now proved, because the article fixes the coefficient spacing at
  `f_i = i * f_s / Lambda` in `eq:branco` and the routine had read it as
  twice that. The test pins it through the consequence a listener could
  check: the crossover between the routine's two delay coefficients now
  falls at the 4 kHz it names rather than at a real 2 kHz.

- **The docstring examples now run.** `conftest.py` gives every example the
  namespace a reader has -- the package's exports, `numpy`, `Path` -- and a
  scratch working directory, and `pytest.ini` turns on `--doctest-modules`,
  so the 62 examples in `music/` are checked on every run rather than being
  prose formatted as code. `tests/test_docstring_references.py` fails if
  that setting is dropped.

  Running them found what static checking could not.
  `adsr(note_with_two_vibratos(...))` passed a sound as
  `envelope_duration`; `horizontal_stack([a, b])` handed a list to a
  routine taking `*arrays`, which numpy then tried to make one ragged array
  of; `write_wav_mono(note_with_vibrato_seq_localization())` gave a stereo
  pair to the mono writer. Each parses, each names real routines, and each
  raises. Two `# TODO: develop example` stubs in `legacy/` were being read
  by doctest as the expected output of the line above them, and are now
  examples.

- **`tests/test_mass_reconciliation.py`**, which checks the register on
  every push without needing a MASS checkout, and
  **`tests/test_docstring_references.py`**, which fails when a docstring
  points at a name that does not exist.

- **`tools/assessment_figures.py`**, which measures every number in
  `ASSESSMENT.md` and fails when the file disagrees with the package.
  CI runs the cheap half on every push -- the figures an AST scan can
  settle -- and the release gate runs all of it, so a release cannot go
  out describing a version that no longer exists.

  `ASSESSMENT.md` opens by saying that a snapshot nobody updates
  misrepresents the code it describes. It then went stale four times in
  two days and was corrected by hand each time, once during the
  preparation of 1.4.0 with the wrong test count already committed.
  Issue #70 asked for the practice of keeping it current; a practice
  that depends on remembering is the thing that kept failing, so this
  replaces it with a check.

  It found a figure wrong on its first run: `legacy/` is 1,150 lines,
  not the 1,110 the file had claimed for some time.

  Two things are deliberately not checked. The wall-clock time in the
  test-suite row is a property of the machine rather than of the
  package. And the history in the opening paragraphs quotes figures
  from when the file was wrong, which it has to keep quoting.

### Fixed
- **Twenty-four exports were missing from the published API reference.**
  `docs/api.rst` is a hand-written `autosummary` listing and nothing
  checked it, so Sphinx built clean under `-W` while four modules' worth of
  documented routines had no page at <https://ttm.github.io/music/>. Two of
  them, `mix2` and `mix_with_offset_`, had been missing for longer than
  this release. `tests/test_public_api.py` now fails in both directions: an
  export absent from the reference, and a reference entry the package does
  not export.

- **`music.profile` now does what its docstring says.** It was exported and
  documented as returning a dictionary while its body was a commented-out
  sketch, so it first returned `None` and then raised
  `NotImplementedError`. It now sorts a namespace by what its names hold,
  measures every array in it -- shape, sample count, duration at a given
  sample rate, mean, mean square, RMS, bounds, and the mean and spread of
  the RMS block by block, which is where a discontinuity shows -- and reads
  each array as PCM samples or as parametrisation, and its values as
  frequencies, decibels or MIDI pitches.

  The measurements and the readings are separate keys, and every reading
  carries the reason that produced it. The rules the docstring specified
  are heuristics; presenting them as determinations would have been the
  same kind of overclaim the function was already making.

- **Three names reached the `music` namespace that the package neither
  documents nor owns.** `typing.Any`, `typing.TYPE_CHECKING` and
  `importlib.metadata.PackageNotFoundError` were imported unaliased into
  `music/__init__.py`, so `music.Any` resolved. They are private aliases
  now, and `tests/test_public_api.py` fails on any name in the flat
  namespace that is neither in `__all__` nor a submodule. Submodules stay
  reachable: `music.core.io` is how a caller gets at the writers, and a
  docstring example uses exactly that.

- **`music/structures/permutations` had a module-level example that could
  not run**, with `>>>` where a continuation needed `...`.
  `tests/test_docstring_references.py` only walked the definitions inside a
  module and never its own docstring; it does both now.

- **`localize2` cited the article for a model the article does not
  contain.** Its notes said it "uses a less naive ITD and IID calculations
  as described in [1]". The 4 kHz crossover between its two delay
  coefficients and its head shadow of `1 + (f/1000) ** .8` appear in none
  of the article's sources: the article gives the geometric ITD and IID
  that `localize` implements, and one sentence saying low frequencies
  diffract and reach the far ear later. The docstring now says what the
  article does and does not support, and that the refinement is a rule of
  thumb rather than a published result.

- **Five docstring examples stated outputs the code does not produce.**
  `amp_to_db(2.0)` was shown returning `6.0` where it returns
  `6.020599913279624`, and `db_to_amp(6)` returning `2.0` where it returns
  `1.9952623149688795` -- the article writes those round figures with an
  approximately sign, and the conversions are exact. `pitch_to_freq()` was
  the substantive one: its example showed the frequencies for fourteen
  semitones beside a comment naming seven, so a reader checking a fifth
  against it would have read a ninth.

- **Two exported routines multiplied their frequency contour by the wrong
  thing.** `note_with_vibratos_glissandos` and
  `note_with_vibrato_seq_localization` had collapsed the reference's two
  accumulators -- one per vibrato, one per segment within a vibrato -- into
  a single name. Each outer pass discarded the vibrato before it, and each
  appended its own concatenation back into the list it was concatenating,
  so the contour was multiplied by every segment *and* by their joins.
  Both returned an array of the expected length with 99.9 % of its samples
  wrong, which is why the suite never noticed. Found by the reconciliation.

- **Ninety-two docstring cross-references named routines that do not
  exist.** `note` said `See Also: V, T` and its example called `H` -- MASS's
  names for `note_with_vibrato`, `tremolo` and `horizontal_stack`. Anyone
  following a cross-reference found nothing; anyone copying an example got
  a `NameError`. Eight further examples had lost the `...` prompt on their
  continuation lines and were not parseable Python at all, three called
  routines with the reference's parameter names rather than this package's,
  one wrote its own argument instead of its result, two had typos
  (`duraton`, `dtut2`), and one `See Also` entry named a shorthand that
  exists in neither this package nor the reference.

- **Nine reference defects are now on the record** rather than implicit in
  code that had quietly worked around them. Four mean a reference routine
  has never run: `loc2` and `R` read variables their own signatures do not
  declare, `noises` indexes with a float, and `FIR` calls a `convolve` that
  recurses into itself in both branches.

## [1.4.0] - 2026-09-04
### Note for anyone upgrading
**Nothing that imports from `music` breaks.** No exported name was
removed, and none was renamed without keeping the old one bound:
`read_wav` is still `read_wav`, now an alias for `read_audio`.
`music.stimulation` became a package rather than a single module, and
everything it exported is imported from the same place as before.

**Several routines do render differently, because they were wrong.**
This is the part to read before upgrading a piece of work that has to
sound the same as it did:

- **`localize2` placed sounds on the wrong side of the head.** Both of
  its methods now put the near ear louder *and* earlier; before, the
  louder ear arrived last. Its `brute` method also returned the wrong
  pitch -- a 400 Hz tone came back at 298 Hz. Anything rendered with
  `localize2` will sound different, and the old output was not what the
  routine documents.
- **`trill` ignored `sample_rate`**, so at anything other than 44100 Hz
  it produced the wrong duration at the wrong note rate. A one-second
  trill at 22050 Hz was two seconds long.
- **`gaussian_noise` raised `TypeError` for any duration that was not a
  whole number of seconds.** It works now, so calls that used to fail
  will start producing audio.

**Two routines now raise where they used to return.** `music.profile`
returned `None` while its docstring described a dictionary -- its body
had been commented out since it was written -- and raises
`NotImplementedError` now. `reverb` refuses a `first_phase_duration`
longer than its `duration`, which previously reached numpy as an
unhelpful broadcasting error.

**`localize_linear` is bit-identical to 1.3.0.** What changed there is
the worked example in its docstring, which rendered no movement at all.

**The dependency list changed**: `scipy` is gone and `soundfile` takes
its place. Nothing in the public API changes shape, but an environment
that installed `music` for scipy's sake will no longer get it, and
`soundfile` brings libsndfile with it.

### Added
- **`music.StimulationSession`**, a protocol: phases in order, each with
  its own stimulus, duration and gain, joined by crossfades rather than
  by cuts. **The session lasts exactly the sum of its phase durations.**
  A ramp is taken half from the phase before it and half from the phase
  after, so a transition is centred on the boundary instead of being
  inserted between the phases and stretching the protocol past the
  length its author wrote down -- ten minutes of stimulation stays ten
  minutes. Boundaries are rounded from elapsed time rather than summed
  from per-phase roundings, which is the same drift the phase
  integration carried until 1.3.0 and would have cost a long session
  several samples of length.

  Phases that disagree about channels are reconciled by promoting the
  session to stereo, never by flattening, because flattening is exactly
  what destroys a binaural beat. Crossfades are equal-power by default,
  since two different stimuli are uncorrelated and a linear pair would
  dig a 3 dB hole at every transition; `ramp_shape='linear'` is there
  for the correlated case, where it is the flat one instead.
- **`music.modulated_noise`**, broadband noise of a chosen colour,
  optionally amplitude-modulated. Unmodulated it is the continuous
  broadband stimulus SSTIM catalogues as `techBroadbandNoise`, the
  vehicle for stochastic resonance and for masking; modulated it is also
  `techAmplitudeModulation`, whose definition names a carrier tone *or
  noise*. The distinction is in the signal and not only in the label: at
  a rate of zero there is no envelope to find, and the test says so.
- **`music.spatial_motion`**, a source orbiting the listener at a chosen
  rate, rendering `sstim-v:techSpatialAuditory`. SSTIM distinguishes
  structured spatial trajectories from simple left/right crossfades, and
  this is on the right side of that line: the interaural time and
  intensity differences are computed per sample from the geometry. It
  will move a sound it did not synthesize, so a noise bed or an already
  rendered stimulus can be given a trajectory.
- **FLAC, read and written**, through `music.write_audio` and
  `music.read_audio`. The container comes from the extension and the
  channel count from the array, so a caller with a sound and a path no
  longer dispatches on either. `read_wav` is the same function under its
  older name and reads FLAC too; `write_wav_mono` and `write_wav_stereo`
  are unchanged and follow the extension as well.

  FLAC is lossless, and the tests say so in the only way that matters: a
  FLAC round trip is *bit for bit* the WAV round trip at the same depth,
  at 8, 16 and 24 bits, on a file roughly a third the size. That claim is
  worth testing rather than trusting here, because fidelity between the
  model and the samples is the thing this package sells.

  Lossy containers are deliberately not offered, though libsndfile would
  give them for nothing. Discarding what a listener is unlikely to notice
  is the one thing a package whose subject is psychophysical fidelity
  should not do quietly.

  FLAC has no 32-bit form and stores 8-bit signed where WAV stores it
  unsigned. Both are handled, and `bit_depth=32` on a `.flac` path now
  raises a message naming the depths FLAC has, rather than libsndfile's
  "Invalid combination of format, subtype and endian".

- **24-bit WAV, read and written.** `bit_depth=24` was a `ValueError`
  because `scipy.io.wavfile` could not write it; libsndfile can, so it now
  sits alongside 8, 16 and 32 in `BIT_DEPTHS` and in the round-trip tests.
  It is the depth most audio work actually wants.
- **An encoding this package cannot normalize is now refused by name.**
  `read_wav` checks the file's declared subtype and raises
  `unsupported WAV encoding: ...`. libsndfile will decode ADPCM and
  companded formats to float quite happily, but those have no full scale
  that this package's normalization is defined against, so being decoded
  is not the same as being supported. The test that covers it writes a
  real ADPCM file rather than mocking a reader's return value, which the
  two tests it replaces had to do.
- **`Peals.twenty_all_over` and `Peals.an_eight_and_forty` ring.** Both
  raised `NotImplementedError` while being exported and documented. They
  are implemented as the rules Tintinnalogia (1668) states -- the book
  this class already cited as its core reference -- and the tests check
  them against the tables it prints, row for row and in order, rather
  than by counting rows.

  `twenty_all_over` is a rule rather than a table: every bell hunts from
  the lead to the back in turn, which is `n * (n - 1)` changes on any
  number of bells and twenty on five. `an_eight_and_forty` is a
  composition for five, and says so if built for any other number: the
  fifth and fourth are whole hunts taking turns at the lead, and the
  three bells between them ring the plain changes on three -- the same
  six `music.PlainChanges` gives for three elements, which a test also
  checks. It rings until it comes round, which is what ends a peal;
  the forty eight falls out rather than being counted to.

- **`Being.walk`'s `perm-walk` method**, which had been lost with the
  code this package succeeded and raised rather than guessing. What is
  here is a **reconstruction, and its docstring says so**: it is
  `stay(method='perm')` -- the same cycle through `perms` -- with the
  window walking along the grid by `seqsize` for each permutation and
  the pointer left where it walked to. Staying and walking differ by
  whether the ground moves, and nothing else about the two methods
  differs either. Unlike `stay`, it never reads `domain`, because
  honouring a fixed domain is what would make the walk a stay.

- **CI runs the examples**, through `tools/run_examples.py`, which also
  runs them locally in one command. Every example is expected to
  complete with a zero exit status unless it is named in the script's
  `SKIP` table with a reason -- only `singing_demo.py` is, because it
  needs the external eCantorix engine -- so a new example is covered the
  moment it is added rather than when someone remembers to list it. Each
  runs in a scratch directory, since they write WAV files next to
  themselves.

  This exists because of a specific failure. Deferring the
  `music.structures` import removed the submodule attribute that three
  examples use, and the break survived the full suite at 100% coverage,
  a clean mypy, a clean ruff and a docs build. Every one of those checks
  looks at the package; none of them looks at a caller, and the examples
  are the only callers this repository has. The script was verified by
  reintroducing that exact break and confirming it fails on the three
  examples and exits non-zero.

- **`tools/audit_audio_tests.py`**, which classifies every test that
  renders audio by what it asserts about it and names the ones that
  assert nothing. It is how the batches of #67 are chosen: from a list
  rather than from memory. It under-reports rather than flatters -- a
  test doing something the heuristic does not recognise is filed lower
  than it deserves -- which is the right direction for a tool that picks
  work.

- **Value tests for four synthesis routines that had only their shape
  checked** (issue #67, a first pass). `note_with_phase`,
  `note_with_fm`, `note_with_glissando` and `trill` are now checked
  against the equations their docstrings describe, sample for sample
  where the routine is deterministic and spectrally where the claim is
  about pitch.

  The tests they join asserted a length and an amplitude range, which
  silence and white noise both satisfy. `note_with_fm(max_fm_deviation=0)`
  is now required to be a steady tone with nothing at the modulation
  rate; a glissando between equal frequencies is required not to move;
  a trill is required to alternate.

  One test documents something worth knowing about table synthesis:
  writing `(end - start) * samples / (count - 1)` and
  `(end - start) * (samples / (count - 1))` differ in the last bit, and
  since the lookup index is an integer floor, one bit is enough to
  change a sample. The test reproduces the implementation's grouping
  rather than tolerating the difference away.

- **Value tests for the filters and envelopes** (#67, second pass).
  `loud` is checked against `10 ** ((n/N) ** alpha * dev / 20)` sample
  for sample, where the existing test checked its two endpoints and any
  monotonic curve between them would have passed. `fade` must arrive at
  the decibels it was given, and its fade in must be its fade out
  reversed. `reverb` must decay by the decibels it was given. `stretches`
  must give *each* repeat the duration it asked for -- the existing test
  checked the total, which one segment wrong in each direction would
  satisfy -- and a squeezed repeat must be the whole fragment read
  faster rather than a truncation of it.

  One of these pins behaviour that is easy to lose: `fade`'s last
  `perc` runs linearly to true zero, because a decibel curve never
  reaches zero and a signal cut off at -80 dB still steps to silence,
  which is a click.

- **Value tests for the localization family** (#67, third pass), and a
  finding they turned up. `localize2` is checked against the geometry it
  models: a source on the median plane leaves the channels identical, a
  source at -theta is the source at +theta with the ears swapped, and
  the level difference grows with both frequency and angle, which is the
  IID the code applies.

  These are deliberately not called tests that localization is correct.
  There is no head-related transfer function anywhere in this package,
  and `localize2` says in its own docstring that its calculations are
  "not standard and are only to illustrate the method".

  **`localize2` worked at twice every frequency.** `df`, the spacing
  between FFT bins, was `2 * sample_rate / lambda_l` where it is
  `sample_rate / lambda_l`, so the interaural delay came out at exactly
  twice the ITD computed on the line above it, the level difference was
  the head-shadow of a tone an octave up, and the 4000 Hz crossover
  between the two delay coefficients fired at a true 2000 Hz. Fixed, and
  the realized delay is now the computed one to within a part in a
  million at every frequency tested.

- **Value tests for `adsr` and `note_with_doppler`** (#67, fourth pass).
  The envelope is checked stage by stage -- attack to unity, decay to
  the sustain level, release to silence, each over the milliseconds it
  was given, and each monotonic in the direction it should be. Only the
  sustain plateau had been checked before, and an envelope with the
  right plateau in the wrong place is still the wrong envelope.

  Doppler is checked against ``f' = f * c / (c + v)``: a stationary
  source is not shifted, a receding one is flattened by the equation at
  three velocities, a source passing the listener crosses its own pitch
  from sharp to flat, and the amplitude grows as it arrives. Its stereo
  pair favours the ear the source is on, which is the same convention
  the rest of the localization family follows.

  Both routines proved correct. `fir` and `iir` were examined too and
  needed nothing: their tests already check the closed form, the
  recurrence and linearity. The three of theirs the audit lists are
  about errors and cost rather than audio, which is the heuristic
  under-reporting as its docstring says it does.


### Fixed
- **`localize2` placed sounds on the wrong side of the head, in three
  separate ways.** Both of its methods now put the near ear louder
  *and* earlier, for a source given as an angle or as a position.

  - Both `ifft` branches added ``+2*pi*f*itd`` to the far ear, which
    advances it. A delay is ``-2*pi*f*tau``, so the louder ear arrived
    after the quieter one, on both sides and at every frequency. The
    delay had also been wrapped into one period of ``f`` first; a phase
    is periodic in ``2*pi`` already, so the wrap did nothing except
    wrap a positive and a negative value differently, which is how the
    two branches ended up inconsistent with each other.
  - `brute` stopped resynthesizing one bin short of the one carrying
    the energy over its cutoff -- the loudest bin. It rebuilt a 400 Hz
    tone from everything below 400 Hz and returned it peaking at
    298 Hz. Placing a sound should not change its pitch.
  - `brute` chose the delayed ear from `theta` and the amplified ear
    from `theta_`. Those disagree whenever a caller gives a position
    rather than an angle, since `theta` is 0 there: a source on the
    left came out louder in the left ear and earlier in the right.

  Which ear is near was not decided from outside. `localize` and
  `localize_linear` put the right ear at ``+zeta/2``, and `localize2`
  reaches the same convention by its own route -- ``arctan2(-x, y)``,
  with its IID amplifying the left ear for positive theta. A test now
  checks that `localize` and `localize2` place the same source on the
  same side.

- **`trill` ignored `sample_rate`.** The note length and the loop bound
  were hardcoded to 44100 while the argument was declared, documented,
  and passed to `note()` -- so a trill asked for at 22050 Hz rendered two
  seconds of audio for every one requested, at half the note rate. The
  same defect `number_of_samples` had until 1.3.0: an argument honoured
  in one place and ignored in another. Found by writing a test that
  asked what the duration should be, where the old test asked only
  whether some audio came back.

- **`reverb` named the wrong thing when its phases disagreed.** A
  `first_phase_duration` longer than `duration` left two arrays of
  different lengths, and numpy reported a broadcast failure naming two
  sample counts -- which says nothing about the two durations that
  caused it. `reverb(duration=0.1)` hit it on the default first phase of
  0.15 s. It now refuses, naming both durations.

- **`music.structures` stopped resolving as an attribute.** Introduced
  and fixed within this release, so no published version carried it;
  recorded because the way it survived every check is worth knowing.
  Deferring
  the structures import took the submodule attribute with it, because
  `music.structures` had only ever been bound as a side effect of the
  eager `from .structures import ...`. Three of the examples use
  `music.structures.peals.PlainChanges` and all three broke. Nothing in
  the suite touched it and CI does not run the examples, so it passed
  every check. `__getattr__` now resolves the submodule as well as the
  names, still lazily, and the tests cover both.
- **`gaussian_noise` could not take a fractional duration.** It kept its
  sample count as a float, so `np.random.uniform` was handed `22050.0`
  as a size and raised `TypeError`. Every duration that was not a whole
  number of seconds failed, which is most of the durations anyone would
  ask for. Found by annotating the signature -- the type checker asked
  what `duration * sample_rate` was, and the answer was wrong.

- **`localize_linear`'s example moved nothing.** It read
  `theta1=90, theta2=-90` and called it "a pass from the left to the
  right", but the azimuth in this package is measured from the ear axis:
  0 is the right ear's side and 180 the left, so 90 and -90 are both on
  the median plane, ahead and behind. Both render the same distance to
  both ears, so the example produced two identical channels and no
  movement whatsoever. The example is now `theta1=180, theta2=0`, and
  the convention is stated in the function's notes rather than left to
  be inferred. Anyone who copied that example was writing a mono sound
  into two channels.

  That the two are indistinguishable is not itself a defect -- front
  from back is an HRTF cue and this package has no HRTF, which it says
  in several places. A test now pins it -- ahead and behind
  must render the same two channels -- so that if an HRTF is ever
  added, that test fails and the notice arrives with it.

### Changed
- **Annotations across the exported API**, from 36 % to 56 % of the
  exported functions and 28 % to 37 % overall. The docstrings already
  stated these types in prose, where nothing checked them; the
  annotations state the same thing where mypy does.

  The rest were left deliberately. Their array parameters are genuinely
  permissive -- `array_like` here really does accept lists as well as
  arrays, which was checked rather than assumed -- so annotating them
  honestly means `np.asarray` coercion through the bodies rather than a
  signature edit. Attempted by signature alone it produced 583 mypy
  errors, and was reverted rather than papered over with a narrower type
  that would have rejected calls that work.

- **`import music` no longer imports sympy**, and takes roughly a third
  of the time it did: **~550-830 ms down to ~185-290 ms**, measured warm
  on 3.12. The permutation and change-ringing structures --
  `InterestingPermutations`, `Peals`, `PlainChanges`, `GenericPeal`,
  `dist`, `transpose_permutation` -- are reached through a module-level
  `__getattr__` rather than imported at the top, because importing
  `sympy.combinatorics` runs `sympy/__init__.py` first and drags in
  `sympy.polys` and the rest of the computer algebra system.

  **Nothing about the API changes.** `music.Peals`,
  `from music import Peals`, `help(music.Peals)` and `dir(music)` all
  behave as before, and sympy loads on the first of them; a caller who
  uses peals pays exactly what they paid, and a caller who only
  synthesizes sound stops paying for them. sympy remains a required
  dependency -- this is about when it is imported, not whether it is
  installed. Removing it would break the structures outright and change
  two signatures that take and return sympy `Permutation` objects.

  `tests/test_import_cost.py` pins it, in a subprocess, because the way
  this regresses is silent: one eager `from .structures import ...`
  anywhere puts the cost back with nothing failing.

- **WAV I/O moved from `scipy.io.wavfile` to `soundfile`, and scipy is no
  longer a dependency.** It was a hard requirement carrying 102 MB and
  imported for nothing but reading and writing WAV files -- two imports in
  the whole package, one of them in `music.singing`. Measured on a clean
  install of 3.12: **230 MB down to 133 MB**, and `import music` from
  **~760 ms to ~580 ms**. Nothing in the public API changes shape, and the
  quantisation contract is unchanged: `tests/test_fidelity.py` still pins
  unity gain and the one-step round trip, now at four bit depths instead
  of three.

  `read_wav` got shorter rather than longer. libsndfile divides an integer
  sample by its own full scale on the way to float, which is the
  normalization the function used to compute by hand from the numpy dtype,
  so the bit-depth arithmetic and the 8-bit midpoint correction are gone.
  What is left is the part that is genuinely this package's decision: a
  float WAV declares no full scale, so it is still scaled by its own peak.
- **The MeSH music-therapy subjects are back in `.zenodo.json`**, along
  with `Acoustic Stimulation`. They were removed at 1.2.0 as a claim the
  code did not back; the toolkit backs it now, and the same reasoning
  applies in reverse. `Intended Audience :: Healthcare Industry`, which
  had been in `pyproject.toml` making that claim on its own, is earned
  for the first time. Every MeSH identifier in the file was checked
  against the NLM lookup service and resolves to the term it declares.
- **`HRTF` is no longer a keyword in `pyproject.toml`.** There is no
  head-related transfer function in this package -- `ASSESSMENT.md`
  calls its absence the largest genuine gap -- and a keyword that
  surfaces the package in searches it can only disappoint is the same
  mistake the music-therapy subjects were, in the other direction.
- **`music.stimulation` is a package** rather than a single module, with
  the generators in `stimulation/stimuli.py` and the session in
  `stimulation/session.py`. Import paths are unchanged.
- **`localize_linear` and `spatial_motion` share their localization
  math** through `_localize_positions`, rather than the second one
  carrying a second copy of it. A source held still by either renders
  identically, and a test asserts it.

## [1.3.0] - 2026-09-01
### Note for anyone upgrading
**Nothing that imports from `music` breaks.** Two functions were renamed
for saying what they do -- `mix2` is now `mix_many` and `mix_with_offset_`
is now `mix_many_with_offsets` -- and both old names stay bound to the new
functions.

Two things do render differently, in both cases because they were wrong
before:

- `note_with_vibrato_seq_localization` and `note_with_vibratos_glissandos`
  now honour `number_of_samples`, which they had declared, documented and
  ignored. Code that passed it was getting a sound of whatever length the
  durations summed to; it now gets the length it asked for.
- Phase is integrated without accumulating drift. Of nine routines checked
  at one second, eight are bit-identical to 1.2.1; only long renders and
  fast modulations differ, and always towards the closed-form phase.

New: `music.stimulation`, five auditory stimuli named for the SSTIM
techniques they implement, and the `WAVEFORM_*` tables are now re-exported
from the top level.

### Added
- **The wavetables are re-exported from the top level**: `WAVEFORM_SINE`,
  `WAVEFORM_TRIANGULAR`, `WAVEFORM_SQUARE`, `WAVEFORM_SAWTOOTH`,
  `WAVEFORMS` and the `waveform_table` builder. They are the names that
  already appear in the synthesis signatures -- `note` documents
  `waveform_table=WAVEFORM_TRIANGULAR` -- but `music.WAVEFORM_SINE` raised
  `AttributeError`, so the one family of names a reader meets in every
  signature was the one family the flat API did not carry, and the
  reference explained where they were hiding instead. The obvious call now
  works. Purely additive; `music.utils` still holds them.
- **`music.stimulation`, five auditory stimuli for sensory-stimulation
  work**, each rendering one technique catalogued in SSTIM, the Sensory
  Stimulation Vocabulary developed in the W3C Sensory Stimulation
  Vocabulary Community Group. Every routine names the SSTIM term it
  implements and links its IRI, so a rendered stimulus can be described in
  the same words a protocol, a dataset or a device uses:
  `binaural_beats` (`sstim-v:techBinauralBeats`), `monaural_beats`,
  `isochronic_tones`, `amplitude_modulation` and `frequency_modulation`.

  SSTIM records, per technique, whether a rendering puts a modulation
  physically into the world or whether the listener constructs it, and
  that distinction is carried into the code because it decides what a
  recording of the output contains. Four of the five put a real
  modulation into the air. `binaural_beats` does not: each channel is a
  steady tone, neither contains the beat, and summing the two channels
  does not preserve the stimulus -- it produces an envelope numerically
  identical to `monaural_beats`, a different technique with a different
  mechanism and a different evidence base. Anything that downmixes that
  output has silently substituted one for the other, and the test suite
  holds both halves of this.

  `isochronic_tones` takes a `ramp_duration`. An abrupt gate is what the
  technique names, but it is also a step discontinuity twice per pulse:
  with a carrier and a pulse rate whose ratio is not a whole number, the
  step reaches nearly full scale and puts nine tenths of the energy above
  2 kHz into splatter that is not part of the stimulus. A few
  milliseconds of ramp removes it.

  The modulators are read from a wavetable rather than from `np.sin`, and
  `frequency_modulation` integrates the instantaneous frequency into the
  lookup index rather than modulating a finished tone, which is the
  sample-by-sample model the rest of the package follows. Issue #72;
  issues #73 and #75, which give `music` an IRI in SSTIM and have it
  render SSTIM specifications, both needed this to exist first.
- **`examples/sensory_stimulation.py`**, rendering one file per technique,
  and `examples/binaural_beats.py` rewritten to call the new routine
  instead of hand-rolling it.
- **Python 3.14 to the CI matrix**, which stopped at 3.13 although 3.14 was
  released in October 2025. The matrix now runs 3.10 through 3.14, and the
  separate job that installs the exact lower bounds `pyproject.toml` declares
  is unchanged.
- **Per-version `Programming Language :: Python` classifiers**, and
  `Typing :: Typed`. PyPI's Python-version facet had nothing to filter on:
  the only version classifier was the bare `:: 3`, so the package did not
  appear when anyone narrowed by interpreter version. `Typing :: Typed` was
  simply missing although `music/py.typed` has shipped all along. All 25
  classifiers validate against the trove list, which is what a release's
  metadata check enforces.

### Changed
- **`ASSESSMENT.md` records the phase-integration drift** as a known
  limitation, with the measurements. Issue #102 tracks the fix: the
  wavetable index is integrated with `np.cumsum`, whose error grows with
  render length -- 32 index entries of 16384 over an hour -- where
  compensated summation gives none. Inaudible below a minute, but the
  package claims fidelity to a mathematical model, and long sessions are
  what `music.stimulation` is for.
- **`ASSESSMENT.md` is now a living record of known limitations** rather than
  an audit of one commit. It had been written four days earlier and already
  described a package with 125 tests at 61 % coverage, against the 504 at
  100 % that were actually there -- a document that made the code look
  considerably worse than it was. It now leads with what the package does not
  do, every figure re-measured by running the code, and it drops the
  narration of fixes that `CHANGELOG.md` already carries. Issue #70.

- **`mix2` is now `mix_many`; `mix_with_offset_` is now
  `mix_many_with_offsets`.** Neither old name said what its function did.
  `mix2` was a numeral left from when it was the second mixer rather than
  the general one, and `mix_with_offset_` differed from `mix_with_offset`
  by a trailing underscore, which said nothing about the difference it
  marks: `mix_with_offset` takes two sounds and one offset, while
  `mix_many_with_offsets` takes as many sounds as it is given, each mixed
  into the result built so far at the offset that follows it.

  **Both old names stay bound to the renamed functions**, so nothing that
  imports them breaks. The API reference lists only the descriptive names;
  an alias listed beside its target documents one object twice.

  Three `See Also` entries advertised `mix2` as "a better mixer" without
  saying better at what. They now name what it actually offers over `mix`:
  a list of sounds of any lengths, per-sound offsets, and a choice of
  aligning their starts or their ends.

- `mix_many_with_offsets` no longer carries the commented-out alternative
  implementation it had kept since it was called `J_`, nor the `DEPRECATED`
  marker left behind beside it on a line that is not deprecated.

- The `Parameters` section of that same docstring described the arguments
  under the name `J_`, which nothing has exported since the rename to
  `mix_with_offset_`. The rendered reference documented a function readers
  could not import, and the `TODO` asking whether to "enhance/recycle `J_`
  and mix2 or delete them" is answered by the two renames above rather than
  left standing.

### Fixed
- **Phase integration no longer drifts with the length of the render**
  (issue #102). Every routine that synthesises a varying frequency
  accumulated the wavetable index with `np.cumsum`, whose running total
  keeps growing and so keeps losing low bits against it. The error grew
  with the render and grew in one direction -- drift, not noise. Measured
  against the exact phase for a 200 Hz carrier and a 16384 entry table, it
  reached 0.48 table entries at ten minutes and 32 at an hour, enough to
  change the entry that gets looked up.

  All 14 sites -- 13 in `core/synths/notes.py`, one in `stimulation.py` --
  now go through `_integrate_phase`, which folds the running total into
  one table period as it goes so it never grows, and carries between
  blocks through `ndarray.sum` and its pairwise summation. The error stops
  growing with length: 2.0e-7 at five seconds and 2.1e-7 at a minute,
  where the old way gave 3.6e-6 and 1.3e-2.

  **Almost nothing renders differently.** Of nine routines checked at one
  second, eight are bit-identical to what they produced before; only
  `frequency_modulation` moved, in 6 samples of 44100, by one table entry
  each. Longer renders and faster modulations will differ more, always in
  the direction of the closed-form phase.
- **`note_with_vibrato_seq_localization` and `note_with_vibratos_glissandos`
  declared `number_of_samples`, documented it as "the number of samples of
  the sound", and never read it.** A caller asking for a length got whatever
  the durations happened to sum to instead. Nine other routines in the same
  module take the parameter and honour it, so the two were silently
  inconsistent with their own module's convention.

  A sequence routine has no single `duration` to override -- its length is
  the sum of its segments -- so the two now fit the rendered result to the
  requested length, truncating it or padding it with silence along the last
  axis, which leaves a stereo result stereo.

  Only one of them carried a `FIXME`, and that marker had drifted onto the
  private helper above it when the helper was inserted between the comment
  and the function it described. The other carried nothing at all, so the
  defect read as one instance rather than two.

## [1.2.1] - 2026-08-31
Metadata only; the package itself is byte-identical to 1.2.0. It exists
because Zenodo could not archive 1.2.0, and the fix has to be inside the tag
Zenodo reads -- moving the 1.2.0 tag would have separated it from the sdist
PyPI was built from, which is the one thing the release procedure guarantees.

### Fixed
- **`.zenodo.json` failed Zenodo's release-time validator**, so 1.2.0 was
  published to PyPI and GitHub but never archived and never given a DOI.
  Zenodo answered the webhook with `202` both times and recorded the failure
  only on the repository's own page in its settings, where it reads
  `Extra metadata load failed` -- invisible from GitHub and from the API.

  The `dates` entry added in 1.2.0 for the repository's first commit used the
  REST API's shape, `{"date": ..., "type": "created"}`, in a file Zenodo
  validates against its *legacy* deposit schema, which wants
  `{"start": ..., "type": "Created"}`. Posting the file to Zenodo's own
  validator names it exactly: `metadata.dates`, "Invalid date provided."
  Nothing else in the file was wrong.

### Added
- `tests/test_zenodo_metadata.py`, which checks statically what that validator
  would have said: only keys Zenodo knows, dates in the ingestion's shape,
  names written family-first, and subjects carrying a scheme and a resolvable
  identifier. A malformed field there does not degrade a deposit, it fails the
  archive, and nothing else catches it until a release has already gone out.

## [1.2.0] - 2026-08-30
### Note for anyone upgrading
**matplotlib is no longer installed with the package.** If your code calls
`PrimaryTables.draw_tables()`, or relied on `import music` having pulled
matplotlib in for you, install `music[plot]` instead of `music`. Nothing else
in the package uses it. Everything that synthesises, filters or writes audio
is unaffected.

`iir()` returns exactly the values it did before, bit for bit; it is only
faster. `iir()` and `fir()` now raise instead of accepting a stereo array --
`iir()` used to return two samples of nonsense for one. Filter each channel
separately.

### Added
- A CI job that installs the **exact lower bounds** `pyproject.toml` declares
  -- numpy 1.26.4, scipy 1.12.0, matplotlib 3.7.1, sympy 1.12 -- and runs the
  suite on Python 3.10. Nothing had ever tested them: every other job resolves
  to the newest release, so the floors could drift into fiction without a
  single failure. They currently hold, with the whole suite passing.
- `tools/zenodo_sync.py` attaches the changelog entry for the record's version
  to the Zenodo deposit as an additional description of type `technical-info`,
  so a version record says what changed in that version and not only what the
  package is. The record's own description is still left alone. It converts
  the subset of markdown the changelog uses -- headings, nested bullets,
  inline code, links, bold -- and holds code spans out of the rest of the
  conversion, because this changelog quotes expressions such as
  `2 ** (bit_depth - 1)` whose asterisks a bold rule would otherwise pair with
  the next ones outside the span and emit tags that cross.
- Five fields of Zenodo metadata the deposit had been leaving empty, all
  carried in `.zenodo.json` so they survive every release:
  - **The software block.** `code:codeRepository`, `code:programmingLanguage`
    and `code:developmentStatus` were entirely absent, so nothing told a
    machine reading the record that this is Python.
  - **ROR-identified affiliations.** The author's affiliation was one string
    naming six institutions, which resolves to nothing. Two of them are in
    ROR -- Instituto de Física de São Carlos (`02f1crb75`) and Universidade de
    São Paulo (`036rp1748`) -- and are now linked; the rest stay as names,
    since they have no ROR entry.
  - **A `created` date of 2016-02-20**, the repository's first commit. The
    record's publication date is the release date, which made a decade of work
    look like a day of it.
  - **The MASS article as a reference**, distinct from the related identifier:
    one says the software derives from the article, the other cites it.
  - **The language**, `eng`.
- `iir()` gains a test that pins the recurrence it documents against a plain
  scalar implementation -- including the plus sign on the feedback term, which
  is not the convention `scipy.signal.lfilter` uses -- and one that fails if
  the cost stops being linear.

### Changed
- **matplotlib is an optional extra rather than a required dependency.** It was
  imported at the top of `music/tables.py` for `PrimaryTables.draw_tables()`,
  a convenience for looking at the tables, and nothing else in the package uses
  it. Importing it eagerly cost about **40% of `import music`** -- 1237 ms down
  to 743 ms, measured best-of-five -- and pulled contourpy, cycler, fonttools,
  kiwisolver, packaging, pillow, pyparsing and python-dateutil into every
  installation. It is imported inside `draw_tables` now, which raises a message
  naming `pip install 'music[plot]'` when it is absent.
- Development and documentation dependency floors raised to the majors CI
  actually exercises: mypy 2.0, ruff 0.14, sphinx 8.0, numpydoc 1.8. The old
  floors predate rule and default changes in those tools, so a contributor
  could pass locally and fail CI.
- `RELEASING.md` records what the 1.1.1 deposit settled: Zenodo's GitHub
  ingestion reads `.zenodo.json` for the title, the creators, the contributors,
  the description and the free-text keywords, and **ignores the `subjects`
  block**. All nineteen keywords came across; all ten controlled-vocabulary
  terms did not. Running `tools/zenodo_sync.py --write` after a release is
  therefore required rather than precautionary.

### Fixed
- **`iir()` was quadratic in the length of the signal.** It rebuilt a reversed
  copy of everything filtered so far on every sample, then threw all but the
  first `len(a)` of it away. One second of audio at 44.1 kHz took about three
  and a half seconds, and ten seconds of audio took over five minutes, which
  made the routine unusable on real material.

  Only the last `len(a)` inputs and `len(b) - 1` outputs are ever read, so the
  slices are now bounded by the filter order. One second of audio takes 192 ms,
  and cost grows linearly, so the gap widens with length.

  **Output values are unchanged, bit for bit.** The slices are multiplied and
  summed rather than dot-producted for exactly this reason: BLAS is free to
  reassociate a dot product, and in a recursive filter that difference
  compounds -- a dot-product version drifted by up to 1.4e-09. Verified
  identical across 405 cases including empty input, filters longer than the
  signal, and a pole at 0.999.
- **`iir()` returned two samples of nonsense for a stereo signal.** `len()` of
  a two-dimensional array counts channels, so a `(2, n)` input produced a
  two-element result rather than a filtered one -- silently. It raises now,
  as it also does for an empty `b` (which raised `IndexError` from the
  divisor) and for `b[0] == 0` (which produced an array of infinities behind a
  `RuntimeWarning`).
- **`translate_to_abc()` silently dropped notes.** It zipped pitches against
  durations, so the tail of whichever was longer vanished: five notes with
  three durations produced a three-note score, with no error. `write_abc()`
  appends the lyric line separately, so the words then pointed at notes that
  were no longer there. It raises now, naming both counts.
- `fir()` rejected bad input with numpy's own messages -- "object too deep for
  desired array" for a stereo array, "v cannot be empty" for an empty one --
  which name neither the argument nor the problem. It now names both, matching
  the guards `iir()` grew.
- The README said `structures` held "scales, chords, counterpoint, tunings".
  It holds permutations, peals and symmetry; none of those four exist. The
  sentence now describes what is there and links the issue for what is not.
- `Notes.make_dict()` built 96 note names and zipped them against 85 MIDI
  numbers, leaving eleven quietly unused. The slice is explicit now, so the
  range the dictionary covers is a decision rather than an accident of `zip`.
- A doctest in `PrimaryTables`'s class docstring called `draw_tables()` without
  a skip marker, so enabling `--doctest-modules` hung the suite on a plot
  window rather than failing it. All three examples in that module are marked
  now.
- `CITATION.cff` named version 1.1.1 while its version DOI still pointed at
  the 1.1.0 archive. The DOI can only be known after a release, so keeping it
  current is now a documented release step rather than something anyone
  remembers.
- `markdown_to_html` emitted a `<ul>` directly inside a `<ul>`, plus a stray
  `</li>`, for a list whose first item was already indented.
- `tools/release.py` carried a second copy of the changelog parser, with the
  same end-of-file bug fixed above in `zenodo_sync`. It imports the one
  implementation now, so the notes on a GitHub release and on a Zenodo deposit
  cannot disagree.
- `tools/zenodo_sync.py` could not find the changelog entry for the *oldest*
  release: its lookahead required a following heading, so the last section in
  the file never matched and its notes silently failed to attach.
- `tools/zenodo_sync.py` read the draft it was updating in Zenodo's legacy
  serialization and wrote it back to an API that speaks the other one, where a
  resource type is `{"id": ...}` rather than `{"title": ..., "type": ...}` and
  a relation is an object rather than a string. Writing the wrong shape back
  stripped exactly those fields, and the publish then failed validation on
  them. It now re-reads the draft as `application/vnd.inveniordm.v1+json`.
- A failed publish left a half-written draft on the record. The draft is now
  discarded on failure, so the published record is what it was.

## [1.1.1] - 2026-08-29
Documentation and metadata only; no change to any rendered sound. It exists
because the page PyPI shows can only be refreshed by an upload, and the
1.1.0 page predates both the tutorial and the DOI.

### Added
- `.zenodo.json`, so the Zenodo deposit for a release is built from the
  repository rather than from GitHub's guess at it. The 1.1.0 record had to be
  corrected by hand: it had listed the maintainers' GitHub display names as
  authors. This file carries the title, the author, Jacopo Donati as a
  contributor, the description, the keywords and the links to the article, to
  PyPI and to the documentation.
  It also carries the controlled-vocabulary subjects -- the MeSH, GEMET and
  EuroSciVoc terms -- each identified by its vocabulary's own URI, so the
  linked subjects survive a release rather than being retyped into the
  interface each time.
- `tools/zenodo_sync.py`, which pushes `.zenodo.json` onto a published Zenodo
  record through its API -- edit, update, publish, DOI unchanged. It resolves
  each controlled term to the identifier Zenodo knows it by and insists on an
  exact match, so the linked subjects no longer depend on whether the
  release-time ingestion honours them, and a record edited by hand can always
  be brought back in line with the file. Standard library only, and it needs
  no token to show what it would send.
- `tools/release.py`, which checks, builds and publishes a release. The
  version lives in three files that have to agree, the tag has to point at
  the commit the artifacts were built from rather than wherever master has
  since moved to, and PyPI will not release a version number back if any of
  it goes wrong -- so it refuses to proceed on any disagreement, and re-checks
  before it touches anything outside the machine.
- `RELEASING.md`, a checklist, including how to verify what actually landed
  (Zenodo's own record endpoint does not report subjects at all; the DataCite
  export does).
- `Documentation`, `Tutorial`, `Source` and `Changelog` links in the project
  metadata, which PyPI shows in its sidebar. There had been only `Homepage`,
  pointing at the repository, and `Issues`.

### Changed
- `CITATION.cff` matches the curated Zenodo record: the fuller title, a wider
  keyword list, and Renato Fabbri as the sole author, Jacopo Donati having
  been recorded as a contributor. The Citation File Format has no way to
  express a contributor for software, which is why that distinction lives in
  `.zenodo.json`.
- The README carries the DOI badge and links the tutorial.

### Fixed
- `Topic :: Multimedia :: Sound/Audio :: Sound Synthesis` was listed twice in
  the package classifiers.

## [1.1.0] - 2026-08-29
### Note for anyone upgrading
Four of the fixes below change rendered output. All are corrections -- the
previous behaviour was wrong in each case -- but they mean a render from this
version will not be byte-identical to one from 1.0.1:

1. **`PlainChanges(n)` returns a complete peal.** Above five bells the default
   hunt count covered a fraction of the symmetric group: 120 of 720 rows at
   six, 224 of 40320 at eight. Anyone who wants the shorter peal can still ask
   for it with `nhunts=2`.
2. **The waveform tables are exact.** Two of the four had drifted from the
   waveform they name -- the sawtooth stepped by `2/(size-1)` instead of
   `2/size`, and the triangle, the default table for every note, never reached
   full amplitude. A note changes by at most 2.4e-4 (-72 dBFS).
3. **WAV round trips are unity gain.** The writer scaled by
   `2 ** (bit_depth - 1) - 1` while the reader divided by `2 ** (bit_depth -
   1)`, a systematic one-LSB error on every file the package had written.
4. **`fir()` applies the response it is given.** It convolved with the
   magnitudes rather than their inverse transform, so a flat response was a
   boxcar average instead of the identity.

### Fixed
- `normalize_stereo()` corrupted a mono vector instead of rejecting or
  promoting it. A one-dimensional array had its first two *samples* read as
  the two channels, and since the mean of a scalar is itself, both were
  silently zeroed and the rest scaled by the wrong factor. It now gives a
  mono vector two identical channels, so `write_wav_stereo(mono)` produces a
  genuine stereo file rather than a damaged mono one.
- Nine defects that only appeared once every branch was exercised:
  - `pan_transitions()` and `CanonicalSynth.tremoloEnvelope()` truth-tested
    their `sonic_vector`, so passing one raised "the truth value of an array
    with more than one element is ambiguous". Both had a correct
    `is not None` check elsewhere in the same function.
  - `mix_with_offset()`'s stereo path passed `['s1', 's2']` to
    `resolve_stereo`, parameter names that had been renamed, and raised
    `KeyError`.
  - `mix_stereo()` tested for stereo with `len(x) != 2`, so a two-sample
    mono vector was taken for a channel pair and its "channels" indexed as
    scalars.
  - `mix_with_offset_()` rejected tuples, via an exact
    `type(a) not in (np.ndarray, list)` check.
  - `localize2()` raised for every odd-length input: the conjugate mirror
    ran to `max_coef`, which only balances when the length is even.
  - `normalize_mono()` and `normalize_stereo()` returned NaN for any
    constant signal. Only the all-zero case was guarded, and a constant is
    silence once its offset is removed.
  - `PlainChanges.peals` was never populated, so `act_all()` could not run
    on the class that builds two peals.
  - `Being.walk()` raised `UnboundLocalError` for an unrecognised method,
    and `Being.setPar()` was a silent no-op for anything but 'f'.
  - `CanonicalSynth.synthSetup()` left the vibrato and tremolo tables as
    None when the effect was switched off, and both are read
    unconditionally, so turning one off raised `TypeError`. A depth of zero
    already makes the modulation a no-op.
- An exponential position transition across the listener produced NaN audio:
  `start * (end / start) ** curve` has a negative base when the source
  changes sides, and a fractional power of that is not a real number. It now
  raises, naming 'lin' as the method for a path that crosses.
- `fir()` applied a magnitude response by convolving with the magnitudes
  themselves rather than with their inverse transform, so it was not really
  applying the response at all. The decisive case: a *flat* response, meaning
  "pass every frequency unchanged", convolved the signal with a run of ones --
  a boxcar moving average. It now transforms the zero-phase spectrum into an
  impulse response first, so a flat response is the identity and a low-pass
  is about a hundred times more selective than before. This is the default
  path: `freq` defaults to True.
- `iir()` raised `TypeError: can't multiply sequence by non-int` when given
  the "iterable of scalars" its parameters are documented as taking. Only
  numpy arrays worked. Its arithmetic was correct -- a one-pole matches its
  closed form exactly -- so only the input handling changed.
- The waveform lookup tables were three separate implementations of the same
  four definitions -- in `utils`, in `tables.PrimaryTables` and in
  `legacy.tables.Basic` -- and they had drifted: the first built its triangle
  as `hstack((t, t[::-1]))` and the other two as `hstack((t, -t))`, which
  differ at the peak sample. All three now come from
  `music.utils.waveform_table`, and `legacy.tables.Basic` is
  `PrimaryTables` under its historical name.
- Asking `PrimaryTables` for an odd `size` returned tables one sample short,
  the two built from halves having summed to `size - 1`.
- The mono branch of `note_with_vibrato_seq_localization()` had never run.
  Three faults, one behind the other: a per-segment value was assigned over
  the accumulator that the next line appended to, raising `AttributeError`;
  the `durations` parameter was clobbered by a local of the same name, so the
  next iteration indexed into an array; and `extend` was used where the
  stereo branch appends, leaving an inhomogeneous list for `np.prod`. Each
  fix is modelled on the working stereo branch beside it.
- `localize2(method="brute")` computed its buffer size as a float, which
  `np.zeros` refuses. The documented alternative to "ifft" had never worked.
- `music.legacy.pieces.testSong2` bound the *class* `CanonicalSynth` rather
  than an instance, so every call in the module was an unbound method missing
  `self`. The piece could not run at all; it now does.
- `CanonicalSynth.adsrApply()` gave the sustain stage a negative length on
  notes shorter than the attack, decay and release combined -- the same fault
  fixed earlier in `music.adsr`. The stages are compressed proportionally.
- `setup_engine()` cloned the eCantorix engine into the installed package
  directory, which fails on a read-only install, in a container, and for any
  second user of a shared `site-packages`, and which a `pip` upgrade discards.
  It now clones into the user's cache directory, overridable with
  `$MUSIC_ECANTORIX_DIR`. An existing in-package clone is still used, so
  installations set up by an older version keep working.
- The singing module's external dependencies -- `git`, `make`, `perl` and
  `espeak` -- were documented nowhere and checked nowhere. A missing one
  surfaced as a `CalledProcessError` about a path the caller had never seen.
  They are now checked up front, with an error naming what to install.
- `sing()` wrote its `.abc` file before checking anything, so a missing
  engine failed partway through. It now validates and creates the cache
  directory before writing.
- `Peals.transpositions_peal()` built each transposition with
  `Permutation(pair)`, which reads a cycle as an array form:
  `Permutation((0, 1))` is the identity and `Permutation((0, 2))` raises. The
  method could not produce a correct peal for any permutation. Pairs are now
  expanded as cycles over the original domain.
- `Peals.peals` was initialised to a list, but every other use indexes it by
  name, so `transpositions_peal` raised `TypeError`. It is a dict.
- `GenericPeal.act()` and `act_all()` raised `'NoneType' object cannot be
  interpreted as an integer` when no peal had been defined, and gave no hint
  about an unknown peal name. Both now say what is wrong.
- `setup_engine()` returned None when the engine was already present, so its
  return value could not be relied on; it now always returns the path.
- `make_test_song()` had eight notes for seven syllables, and `zip` silently
  dropped the surplus.
- `dist()` raised `IndexError` on the identity permutation, which has an empty
  support. It now returns zero, there being no displaced pair to measure.
- `PlainChanges(2)` and `PlainChanges(3)` warned that "peals are the same if
  there are 2 hunts less", advising the removal of more hunts than existed:
  the threshold was `nelements - 3`, which goes negative below four bells.
- `stretches()` raised `AttributeError` on abandoned scratch code and could
  index one sample past the fragment it was resampling.
- `trill()` raised `TypeError: 'module' object is not callable`. Submodules of
  `music.core.filters` share names with the functions re-exported from them,
  and the filters/synths import cycle bound the module during partial
  initialisation.
- `louds()` raised a broadcasting `ValueError` whenever the envelope was
  shorter than the sonic vector it was applied to.
- `write_wav_mono` / `write_wav_stereo` could not write 8-bit files, and the
  64-bit files they produced could not be read back by `read_wav`. Supported
  depths are now 8, 16 and 32, with the unsigned offset that 8-bit WAV
  requires.
- A scalar `fades` argument to the WAV writers was silently ignored.
- `adsr()` gave its sustain stage a negative length on sounds shorter than the
  attack, decay and release combined; the stages are now compressed
  proportionally. Zero-length stages no longer divide by zero or stretch the
  envelope, and single-sample transitions no longer leak NaN.
- `requires-python` corrected from `>=3.0` to `>=3.10`.
- Docstring markup that broke the API reference. `localize`, `localize2`,
  `mix_with_offset` and `mix_with_offset_` failed to render at all: the first
  two had a `# FIXME: hrtf?` comment inside a `See Also` section and a
  reference to an `hrtf` function that does not exist, the other two pointed
  at `(.functions).mix2`, which is not a resolvable target. A further dozen
  docstrings had malformed reStructuredText -- bullet continuations indented
  under nothing, pseudo-code blocks without a literal marker, `|d|` read as a
  substitution reference, `J_` as a link target, an unindented citation
  continuation in `iir`, and a doctest continuation line missing its `...`.
- Passing a tuple or an ndarray subclass as `sonic_vector` was silently
  ignored by `adsr`, `fade`, `loud`, `louds`, `tremolo`, `tremolos`, `am`,
  `reverb` and `adsr_stereo`: they detected a supplied vector with
  `type(x) in (np.ndarray, list)` and returned a default-duration envelope
  instead of the caller's audio. All sixteen sites now go through
  `music.utils.as_sonic_vector`. The historical scalar `0` sentinel still
  means "not supplied", so existing callers are unaffected.
- The WAV writers rejected a numpy integer scalar as `fades` with an
  `IndexError`, because `np.int64` does not subclass `int`.
- Writing a sonic vector containing NaN or infinity cast it to arbitrary
  integers and wrote them as audio; it now raises `ValueError`.
- `stretches()` raised `ZeroDivisionError` deep in its resample loop when a
  duration was zero; it now rejects non-positive durations up front.
- Writing and reading a WAV back was not unity gain: the writer scaled by
  `2 ** (bit_depth - 1) - 1` while `read_wav` divided by `2 ** (bit_depth
  - 1)`, so a round trip lost about 1.5 quantisation steps rather than the
  half step the quantiser costs. The writer now uses the same scale, and
  exactly representable levels survive a round trip unchanged.

### Changed
- `examples/noisy.py` said it wrote "a pentatonic scale with different
  effects"; it writes noises. Its separator beep is now shaped by an ADSR
  envelope, which is what the separator wanted anyway -- a raw note clicks at
  both ends -- and it writes the same note with and without the envelope so
  the difference can be heard on its own.
- `examples/chromatic_scale.py` gains the generated-scale alternative as a
  comment, starting from the C4 the listed scale starts on rather than from
  A4.
- The README is rewritten for the PyPI landing page it becomes. It opened with
  six shell blocks and no Python: the first code a visitor met was the Roadmap
  at line 128, showing an API that does not exist. It now opens with a working
  example, carries badges and a link to the reference, and gives each of the
  distinctive features -- envelopes, change ringing, spatialisation,
  sequencing, noise colours -- a short worked example. Every code block in it
  is executed as written and produces the files it claims.

  The Roadmap is replaced by *Plans*, listing what the code is actually
  waiting for rather than a sketch of names that were never written. The four
  sections on running the dev toolchain are folded into one *Contributing*
  section below the content a reader came for. Fixed a bullet that swallowed
  the paragraph after it, verified against PyPI's own renderer, and a link
  that pointed `penta_effects` at `chromatic_scale.py`.
- `Peals` inherits `GenericPeal`, which is what `GenericPeal` is for. It holds
  a mapping of named peals -- the model `GenericPeal.act(name, domain)` serves
  -- but did not inherit it, so it could build peals and then had no way to act
  them. `GenericPeal` had looked like dead code as a result: nothing inherited
  it, and `PlainChanges` defines its own `act`. `PlainChanges` still does,
  deliberately, being built from one peal rather than holding several, so its
  `act` takes the domain first.
- `Peals` takes `nelements`, having always passed none through to
  `InterestingPermutations` and so always been four elements -- which also
  fixed the size of the default domain the inherited `act` builds.
  `transpositions_peal` now rejects a permutation of a different size up
  front, rather than letting it fail later inside `act` as a sympy error
  about lengths.
- `localize_linear()` is implemented, and exported again. It positions the
  source at every sample along a straight path between two angles, derives the
  interaural intensity and time differences from that position, and applies
  them -- which is what its body computed but never used. Both cues are
  measured against the nearer ear, as `localize()` measures them against the
  nearer ear of its one fixed position, so a path that stays put reproduces
  `localize()`'s cues exactly and the output keeps its input's length.

  The delay changes by a fraction of a sample between samples, so it is
  applied by cubic Hermite interpolation: rounding to whole samples would
  quantize a smoothly moving source into audible steps, and linear
  interpolation costs about 1.5 dB at 8 kHz where cubic costs 0.3.
- `check_untyped_defs` is on. Most of this package is unannotated, and mypy
  skips the bodies of unannotated functions by default, so it had been
  reporting success while inspecting about a sixth of the code. Turning the
  flag on surfaced 177 errors; all are fixed, and CI now enforces it.
- `CanonicalSynth`, `Being` and `TestSong2` build their attributes by copying
  local variables onto the instance. Three `exec("self.{}={}")` calls did
  that; they are now plain `vars(self).update(...)`, and the attributes each
  class ends up with are declared at class level, so the surface is
  discoverable rather than implicit. `tests/test_legacy.py` pins it.
- Every docstring is numpydoc now. `music.structures`, `music.legacy` and
  `music.tables` used Google style -- `Attributes:`, `Parameters:`, `Returns:`
  with a trailing colon -- across 60 sections in eight files, which numpydoc
  cannot parse; publishing the API reference had worked around it by enabling
  `sphinx.ext.napoleon`. That extension is now removed, and the strict
  (`-W`) documentation build passing without it is the proof the conversion is
  complete: numpydoc alone would otherwise mangle any section left behind.
- `requirements.txt` now installs from `pyproject.toml` rather than repeating
  it. The two had drifted: it pinned `setuptools==69.0.2` (a build tool, not a
  runtime dependency, and the source of three open Dependabot alerts — two
  high) and `percolation==0.2.dev0`, which the package does not import, and
  its `==` pins contradicted pyproject's `>=` ranges.
- `localize_linear()` was never finished — its own body notes the missing
  return statement — and now raises `NotImplementedError` instead of crashing.
  It is no longer re-exported from `music`. Use `localize()` or
  `note_with_doppler()`.
- Module-level `np.random.uniform` and `note()` default arguments moved into
  their function bodies, dropping about 2.4 MB and half the import time.
- Tests import the package the way a user does, via a single root
  `conftest.py`, instead of per-file `sys.path` edits.
- `normalize_mono` / `normalize_stereo`: documented what `remove_bias`
  actually selects between (centre-and-scale versus an affine map onto
  [-1, 1]), and removed a stray duplicate entry from the Returns section.

### Added
- A DOI. Every release is archived on Zenodo from now on;
  [10.5281/zenodo.22151793](https://doi.org/10.5281/zenodo.22151793) resolves
  to the most recent one, and 1.1.0 specifically is
  [10.5281/zenodo.22151794](https://doi.org/10.5281/zenodo.22151794). Both are
  recorded in `CITATION.cff`.
- A [tutorial](https://ttm.github.io/music/tutorial.html) in the documentation,
  walking from a single note to a short stereo piece: what the arrays are, the
  units each parameter is expressed in, and a measurement showing that a
  vibrato's instantaneous frequency really does track the model at every
  sample. Every block on the page was run before it was written down.
- `CITATION.cff`, so GitHub renders a "Cite this repository" button and the
  request the README makes in prose becomes something a tool can act on. It
  names the package as the software and the MASS article as the preferred
  citation, which is what the documentation asks people to cite.
- Sphinx documentation, published to GitHub Pages from `master`. The
  reference groups all 69 exports by role rather than alphabetically, and CI
  builds it with `-W`, so a malformed docstring fails rather than rendering
  wrong. Fixing the docstrings this surfaced is listed under Fixed below.
  The package now uses one docstring style throughout.
- `music/singing/paths.py`, a single source of truth for where the engine
  lives and what it needs. The path was previously computed twice, in
  `bootstrap.py` and in `perform.py`, both at import time.
- Coverage is now 100%, enforced in CI. Reaching it is what surfaced the
  defects listed above: `tests/test_mixing.py`, `test_normalization.py`,
  `test_abc_notation.py`, `test_io_paths.py`, `test_branches.py` and
  `test_remaining_paths.py` cover the alternative branches of parametrised
  routines -- both channel modes, each `method`, each curve -- which is
  where every one of them was hiding.
- `tests/test_filters_response.py`, testing what the FIR and IIR filters do
  to a signal rather than that they return an array: a flat response is the
  identity, a low-pass removes the high band, an impulse response convolves
  as given, a one-pole matches `pole ** n`, and both filters are linear.
  Coverage of `impulse_response.py` went from 14% to 100%.
- `music.utils.waveform_table(kind, size)`, the single generator the tables
  now come from. Each waveform is written directly as a function of phase,
  which is exact at any size, and `tests/test_fidelity.py` asserts that
  against the continuous waveform rather than against whatever the code
  happens to emit.
- `tests/test_legacy.py`, covering the legacy synthesizers, which were the
  least-tested modules in the package. `CanonicalSynth` went from 11% to 97%,
  `IteratorSynth` from 25% to 100% and `testSong2` from 0% to 100%.
- The public API sweep now exercises non-default branches -- both channel
  modes and both localisation methods -- which is where the faults above
  were hiding.
- `tests/test_singing.py`, covering path resolution, the dependency check and
  the failure modes, none of which need the engine itself. It replaces
  `test_bootstrap.py` and `test_perform_failures.py`, which patched module
  internals that no longer exist -- and which had become vacuous: the latter
  passed because a mocked `open` broke `shutil.copy`, not for the reason it
  claimed.
- `tests/test_structures.py`, asserting what campanology and group theory
  actually guarantee about a plain-changes peal: that it visits each of the
  `n!` permutations exactly once, that consecutive rows differ by a single
  *adjacent* transposition — the constraint that makes a peal ringable — and
  that it opens on rounds. Coverage of `structures/peals/plain_changes.py`
  went from 10% to 86%, and of `structures/permutations.py` from 26% to 84%.
- `PlainChanges.saturating_hunts(nelements)`, naming the rule that was
  previously implicit in a warning message.
- `tests/test_fidelity.py`, checking that the synthesized *samples* match the
  equations the docstrings cite, not merely that they have the right shape:
  `note` and `note_with_vibrato` against their closed forms sample for
  sample, the vibrato's semitone span, tremolo and ADSR levels in the
  decibels their parameters are stated in, every noise colour's dB/octave
  slope, `localize`'s interaural delay and amplitude ratio against the ear
  geometry, and WAV round-trip error against the quantiser step.
- `tests/test_public_api.py`, sweeping every export callable with its
  documented defaults, plus a regression test for each defect above.
- GitHub Actions running ruff, mypy and pytest on Python 3.10-3.13. The
  `[tool.mypy]` section no longer pins `python_version`, so mypy targets the
  interpreter it runs under; pinned to 3.11 it could not parse numpy's own
  stubs when run on 3.12+.
- `py.typed`, so the package's type annotations reach consumers.
- `music.__version__`, sourced from package metadata.

## [1.0.1] - 2025-07-21
### Added
- `Sequencer` module for scheduling notes and writing renders.
- `play_audio` utility for quickly previewing sonic vectors.
- `singing_demo` and `binaural_beats` example scripts.
- Mypy configuration and type hints across the package.

### Changed
- WAV reading now detects bit depth automatically.
- Various bug fixes and documentation improvements.
