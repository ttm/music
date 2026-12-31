# Mutation audits

Line and branch coverage say a test *reached* a line. Mutation testing asks
the question directly: change the code, one edit at a time, and see whether
anything goes red. A surviving mutant is a line the suite runs without
depending on, and neither coverage measure can see one.

These are **bounded audits**, one area at a time, not a whole-package score.
The cost of a run is the test selection multiplied by the mutants, and the
output worth reading is the list of survivors rather than the percentage.
`tools/mutation_audit.py --list-areas` lists the areas. Every module that
defines anything is in one, and the others only re-export.

**Every area was measured again on 2026-12-25,** over one state of the
code, and `singing` once more that day, when its reading of a lyric had
changed; ten whose code had changed, on 2026-12-30; and `check`, which is
new, with the two areas that call it, on 2026-12-31. The table holds those
runs.
[2.0.0 — every area again](#200--every-area-again-2026-10-29) tells what
each round of runs since that release found, today's last, and gives each
area's surviving mutants now. The sections after it are each area's
earlier audits, kept as the record of what those found; the survivor IDs
in them are their own runs', since an edit to a function renumbers its
mutants.

| Area | Sources | Measured | Mutations | Detected | Surviving | Reviewed |
|---|---|---|---:|---:|---:|---|
| `export` | `core/functions.py`, `core/io.py`, `stimulation/session.py` | 2026-12-30 | 1184 | 1104 | 80 | all |
| `envelopes` | `synths/envelopes.py`, `filters/adsr.py`, `filters/fade.py` | 2026-12-30 | 830 | 802 | 28 | all |
| `oscillators` | `synths/notes.py` | 2026-12-30 | 1644 | 1626 | 18 | all |
| `ambience` | `synths/ambience.py` | 2026-12-25 | 168 | 167 | 1 | all |
| `stimuli` | `stimulation/stimuli.py` | 2026-12-30 | 706 | 699 | 7 | all |
| `localization` | `filters/localization.py` | 2026-12-30 | 687 | 668 | 19 | all |
| `utils` | `utils.py` | 2026-12-25 | 1186 | 1121 | 65 | all |
| `filters` | `filters/design.py`, `impulse_response.py`, `loud.py`, `reverb.py`, `stretches.py` | 2026-12-30 | 683 | 657 | 26 | all |
| `theory` | `theory/chords.py`, `intervals.py`, `scales.py` | 2026-12-25 | 214 | 213 | 1 | all |
| `structures` | `structures/permutations.py`, `tuning.py`, `peals/base.py`, `peals.py`, `plain_changes.py` | 2026-12-25 | 750 | 733 | 17 | all |
| `noises` | `synths/noises.py` | 2026-12-30 | 311 | 306 | 5 | all |
| `sequencer` | `sequencer.py` | 2026-12-25 | 149 | 149 | 0 | all |
| `bonds` | `bonds.py` | 2026-12-25 | 127 | 124 | 3 | all |
| `tables` | `tables.py` | 2026-12-25 | 502 | 476 | 26 | all |
| `hrtf` | `hrtf.py` | 2026-12-25 | 305 | 295 | 10 | all |
| `singing` | `singing/bootstrap.py`, `paths.py`, `perform.py`, `psola.py` | 2026-12-25 | 2310 | 2259 | 51 | all |
| `legacy` | `legacy/CanonicalSynth.py`, `IteratorSynth.py`, `classes.py`, `tables.py`, `pieces/testSong2.py` | 2026-12-30 | 1662 | 1171 | 491 | all |
| `bandlimited` | `synths/bandlimited.py`, `frequency_path.py`, `mipmap.py`, `oversampling.py`, `polyblep.py` | 2026-12-30 | 987 | 912 | 75 | all |
| `sstim` | `stimulation/sstim/`: `__init__.py`, `_capabilities.py`, `_others.py`, `_sessions.py`, `_stimuli.py`, `_vocabulary.py` | 2026-12-25 | 3045 | 2933 | 112 | all |
| `foundations` | `_rate.py`, `_reading.py`, `_setting.py`, `_deprecation.py`, `_warn.py`, `__main__.py`, `structures/_sympy.py` | 2026-12-31 | 210 | 200 | 10 | all |
| `agents` | `mcp.py`, `sonify.py` | 2026-12-31 | 1610 | 1578 | 32 | all |
| `check` | `check.py` | 2026-12-31 | 1543 | 1397 | 146 | all |

Each area names the files it mutates and the tests that judge them, and the
tests must cover every line and branch of those files between them, or
mutmut reports mutants no test reaches. All areas report none.

Every area ran with seven workers, on a machine kept awake. *Detected*
includes the mutants that hang, which a suite that finishes never accepts:
21 in `structures`' peals and permutations, 5 in `legacy`, 4 in `utils`'
`mix_many_with_offsets`, 2 in `oscillators`' `trill`, 2 in `singing`, and
one each in `envelopes` and `tables`. Each used up the processor time it
was allowed. A mutant can also run out of time by the clock, as when the
machine sleeps through its run, and counts as detected too, which could
hide a survivor; none did.

## 2.0.0 — every area again, 2026-10-29

This release changed sources in fifteen of the eighteen areas, all but
`theory`, `tables` and `hrtf`, and added four modules none of them held,
so every area was measured again, on the code the release ships; the
table at the top of this file holds the results. A
nineteenth area, `foundations`, now holds the four modules: the default
sample rate, the deprecation and warning helpers, and the structures'
lazy sympy import.

**What the runs found in the code.** One defect: the singing resampler
this release added for `sing` at rates other than 44.1 kHz kept the new
Nyquist bin as it was when it shortened a line, though that bin then
stands for its frequency and its negative, so a component there came out
at half its amplitude. Nineteen of its mutants survived, because its
tests resampled a 440 Hz sine, with nothing near either Nyquist
frequency, at lengths that were always even. It now doubles the bin, as
SciPy's `resample` does, and a test resamples white noise up and down,
at even and odd lengths, against the interpolation kernel summed in
time; all nineteen are detected. One branch was simplified rather than
tested: `note_with_glissando_vibrato`, where both its indices are 1,
raised the vibrato to the glissando's index, which, being 1, returned it
unchanged.

**What they found in the tests.** The rest of the new survivors were
tests too loose to see a change, nearly all of them in what this release
added: refusals matched by their last words rather than by the name
they give, a sweep that accepts any finite result where a refusal was
the point, a count of zero no sweep reaches, and tests that existed but
that no area selected. Each is closed: see the commits titled "Test
what ... found unchecked".

**How the runner changed.** The package's warnings name the caller's
line by walking out of the package, and mutmut's trampolines are frames
outside it, so a third adapter adds their file to what a warning walks
past, in the scratch copy only. The methods sweep's guard skips the
mutants mutmut keeps on a class, named with a `ǁ`. A mutant that
crashes the interpreter is counted as detected, as one that hangs
already was: the resampler's, sizing its FFTs from mutated arithmetic,
die allocating. And the scratch tree holds `examples/`, which a test
runs to count their clicks.

**Reading the survivor IDs.** An edit to a function renumbers its
mutants, so the IDs in the sections below are those sections' own runs.
Below, each area's current survivors are listed by function. Where they
are the kinds a section below accepts, with the reason it gives, the
list says so and gives the IDs they have now; the kinds new in 2.0.0 are
given their reasons here.

**Ten areas again, 2026-10-31.** A second review changed code in ten
areas: every routine that turns a duration into samples asks
`_rate.sample_count` now, `iir` has a short path and `reverb` convolves
through the spectrum, `adsr` and the routines with two vibratos took
their siblings' names for parameters and keep the old ones, and
`draw_tables` names its lines. Those areas were measured again, and the
table at the top holds their runs. They found three things the tests did
not see. Nothing told `sample_count`'s floor from a rounding, nor pinned
the millionth of a sample it rounds the product to. The spectral
convolution was checked at no length one past a power of two, where
padding to one short of it wraps, nor at a one-sample result, where the
inverse transform must be told its length. And the oscillators area did
not select the tests that give the two vibratos' old names, so every
mutant of the renaming survived, 51 of them. Each is tested, or
selected, now; and `iir`'s short path added a zero whose sign nothing
could see, which went. The rows below gave these ten areas' survivors in
those runs -- the kinds accepted already, renumbered by the new lines,
and one new kind, in `filters` -- until six of them were measured again,
on 2026-11-16.

**Ten areas again, 2026-11-16.** A review after 2.0.0 changed code in
ten areas: one helper now says what every routine that keeps two
channels takes, the writers and `adsr_stereo` among them; `sing` reads
its score before either backend runs; `mix_with_offset`,
`Sequencer.add_note` and `bandlimited_note` refuse what they failed on
or let through; the band-limited oscillators and `render_oversampled`
take NumPy's integers, by a rule `_rate` now keeps for `set_sample_rate`
too; and nothing logs through the root logger. The ten were measured
over that code twice, from a scratch clone holding it as one commit.
The first run found two things. The new helper's cast to `float64`, and
the casts before it in `normalize_stereo` and the mono writer, survived
as mutants of their own: each made a copy that `convert_to_stereo`, or
what writes the samples, makes again, and they are gone. And the
fourteen mutants of `mix_with_offset`'s debug logging survived, as the
`utils` audit accepted them; reading them showed that the call gave the
root logger a handler, which configured logging for any program that
mixed, so it is gone, with `read_audio`'s. The second run gave these
ten areas' rows below, and the runs before it the other nine's, but for
the six areas a second reading measured again the same day.

**A verdict a bulk run gives is not always one the mutant earns.** Twice
a mutant this file accepts as equivalent was counted as detected in a
run of eight workers, and survived every run of its own: `psola._warp`
19 in the first run, alone three times, and `io._as_given` 10 in the
second, alone twice. Both are counted as surviving. 2.0.0's run said
`MipmapOscillator.render` 41 was detected, which no test could do -- it
drops a `float64` that is NumPy's default -- and this one has it
surviving. A spurious detection of a mutant nobody had accepted would hide
a survivor, so until the cause was found, on 2026-12-25, an accepted
survivor that a run called detected was run again on its own before that
was believed. It was pytest's temporary folders, which the last of these
rounds describes.

**Six areas again, after a second reading, 2026-11-16.** A second
reading the same day changed code in `foundations`, `utils` and
`envelopes` again, and in `filters`, `legacy` and `sstim`: `louds` takes
one value for every transition and names an argument with too few, and
`tremolos` one without a segment; `mix_stereo` keeps the two-channel
rule, and `mix_many` reads its offsets by their shape; `iir` refuses
coefficients that are no sequence, and `sample_count` a duration that
is no number of samples; `CanonicalSynth` counts a duration as
everything else does, and SSTIM reads a rate or a limit as
`_rate.whole` does. The six were measured over that code from a fresh
scratch clone. The first run found two gaps in the new tests and one in
the old. Six mutants that made `tremolos`' refusal name another
argument survived, three for `alpha` and three for `waveform_tables`,
which no test refused through. And `mix_stereo`'s padding of no second
sound to one sample, rather than none, survived as it had in the runs
before, accepted with the casts beside it; it is not equivalent, since
alone an empty sound mixed to one sample of silence. Tests for both
detect them in a second run of `envelopes` and `utils`. Every other
survivor is a kind this file accepts, renumbered where its function
changed, and the six areas' rows below are those runs'. No mutant a run
before had surviving was called detected this time, so no verdict
needed checking alone.

**Three areas again, after a third reading, 2026-11-16.** A third
reading changed code in `sequencer`, `utils` and `hrtf`:
`Sequencer.render` and `mix_many` make their mix once, rather than copy
it for every sound, and `setup_hrtf` refuses a directory that holds
anything but the measurements, which it deleted, and a Python whose
`tarfile` cannot filter what it unpacks. The three were measured over
that code from a fresh scratch clone. The first run found one gap.
`mix_many` makes its mix in the shape its sounds have once they are all
stereo, so a mutant that skipped the conversion survived every test,
since each put a stereo sound first, and a mix made in the first
sound's shape holds a mono one after it; a test that puts a mono sound
first detects it, in a second run of `utils`. Every other survivor is a
kind this file accepts, renumbered where its function changed, and no
mutant a run before had surviving was called detected.

**Nine areas again, after a fourth reading, 2026-11-17.** A fourth
reading changed code in `foundations`, `oscillators`, `envelopes`,
`filters`, `noises`, `stimuli`, `bandlimited`, `utils` and `sequencer`:
every routine reads a count of samples by `whole_count` and
`render_length`, every oscillator refuses a phase that is no number and
reads the table its note is made of as float64, and `Sequencer.add_note`
refuses a pitch that is NaN or infinite. The nine were measured over
that code from a fresh scratch clone, with the reading's three new test
files added to the selections of the areas they exercise. The first run
found two gaps, both in the new code. Reading a vibrato's or a
modulation's table as float64 as well survived every test: such a table
sets a frequency, and a float32 one moved no sample of a two-second
vibrato, so those tables are left as they come and only the note's own
is read as float64. And `_frames_in_rows`' `shape[0] > 2` survived as
`>= 2`, since no caller asks it about two rows; a test now does. A
second run of `oscillators` and `utils` has neither. The new tests
detect eight mutants earlier runs accepted -- `convert_to_stereo`'s six
of its warning's words, which a test now pins, and the two of
`tremolos` that padded a shorter line, which a test of lines of no
samples meets -- and each was run again alone and detected there too.
Every other survivor is a kind this file accepts, renumbered where its
function changed.

**Three areas again, after a fifth reading, 2026-11-18.** A fifth
reading changed code in `stimuli`, `export` and `utils`: the stimulation
routines refuse a carrier the sample rate cannot hold and a beat whose
tone leaves the band, a session refuses a time or a gain that is no
number, the writers refuse an infinite sample as they refuse NaN, and
the four default waveform tables are read-only. The three were measured
over that code from a fresh scratch clone, with the tests of the tables'
types added to `utils`' selection. The first run found no gap: every
survivor is a kind this file accepts, renumbered where its function
changed. The new tests detect nine mutants earlier runs accepted --
`_quantize`'s seven of the words of its refusal of NaN, which a test of
the writers now pins, and `_integrate_phase`'s two that left its
increments in the type they came in, which a float32 vibrato table now
gives it -- and each was run again alone and detected there too.

**Ten areas, with three modules more, 2026-12-23.** Every option of every
routine was compared with its equation, which changed code in `utils`,
`oscillators`, `envelopes`, `stimuli` and `localization`. `hrtf`, `theory`
and `foundations` changed too, for a measured response at any rate, the
symmetric scales, and `music/__main__.py`, which joined the last; and
`structures` took in `tuning.py`, and `agents` `sonify.py`.
`tests/test_documented_equations.py`, which holds the comparison, joined
the selections of the nine areas it exercises. The runs found this:

- **A test that agreed with a mistake.** Four areas stopped before their
  first mutant, on a test that failed on the code as it stood.
  `test_finite_phases.py` took the entry it expected of a table by the
  cast the oscillators used, which goes towards zero where `eq:lut` has a
  floor, so it passed until they were corrected. The entries are written
  out now.
- **A rate tested only through another routine.** `mix_with_offset` with
  its rate dropped survived: `cross_fade` alone had given it an offset in
  seconds at another rate, and gives it a count of samples now. A test
  gives it one at each rate, and detects the mutant.
- **Edges.** The least rate `hrir` takes, of a sample a second, and what
  `python -m music` says in a checkout that is not installed each have a
  test.
- **A mutant that took the machine's memory.** `*` for `/` in the length
  of an interpolated response asks for some 10^12 samples, which macOS
  grants and then fills until something is killed. The length is an
  integer division now, and no edit of it gives a large one.

Every other survivor is a kind this file accepts, renumbered where its
function changed. The runs shared the machine with other work, on three to
eight workers, so each of the 32 mutants they counted as out of time was
run again alone. Every one ran on until it was stopped, after fifteen
seconds of processor time or more, or at a gigabyte of memory. Most fill
memory as they go, and `adsr` 153 took two gigabytes in five seconds: with
little memory to spare, give `--max-children` a small number.

**Every area again, 2026-12-25.** Since 2.4.0 stimuli and sessions render
in parts, an oscillator can read its table between the entries, a waveform
can be taken from a recording, the singer lays its pulses finer, and every
function names its types; and `ambience`, a new area, holds the ambience of
a tuning. All twenty-one were measured over one state of that code, from a
scratch clone. The runs found this:

- **Three defects, each under mutants that survived.** The two routines
  that play a line of notes read every waveform table as if it had the
  first one's length, so of a longer one only the beginning was heard, and
  a shorter one raised an `IndexError`: no test had given a line tables of
  two lengths. `modulated_noise` and `isochronic_tones`, asked for no
  samples, took arguments they refuse otherwise. And the search for a
  recording's pitch, in no release yet, could stop short of the best one
  where the partials are stretched, lose the last harmonic there is room
  for, and divide zero by zero for a recording whose squares underflow.
- **Tests that saw too little.** A stimulus of no samples was compared with
  another of none, which any two are. A phase was never asked for first in
  the middle, refusals were matched by less than they say, and nothing
  made a `fetch` fail where the singing engine is brought to its pinned
  revision. Four areas, `export`, `stimuli`, `localization` and `utils`,
  did not select the tests of a session written in parts. Each is closed.
- **Why bulk runs gave wrong verdicts.** pytest keeps the temporary folders
  of all its runs in one, and as a run ends it removes the links there that
  lead nowhere. mutmut runs the tests of several mutants at once, and where
  two ended together both removed the same link: the second failed with a
  `FileNotFoundError` of pytest's own, and its mutant was counted as
  detected. The day's first runs, of fourteen areas, hold seven such
  errors. Each mutant's tests have a temporary folder of their own now, by
  a fourth adapter, and the runs in the table hold none.
- **A test that crashed the interpreter.** NumPy solves least squares on
  macOS through Apple's Accelerate, which crashed when a forked process, as
  a mutant's tests are, asked it for a large one. The test that a note held
  from an even voice is as even did, and the four mutants no test before it
  detects, all accepted, came out with no verdict. It reads a spectrum now,
  and the four survive as they did.
- **What no mutant shows.** CI's Ubuntu then found eCantorix singing "note
  track", a label in the score's MIDI, for the word of a short line. The
  tests measured the pitch and the length of a note, and not what was said
  on it; and no edit of this package changes what abc2midi writes. A test
  reads that MIDI now, and `singing` was measured again over the code that
  reads a lyric since. Its first run asked for three cases more: a letter
  whose last byte is the least that abc2midi pairs, a vowel to be sung
  after a quotation mark, and a system whose own encoding is not UTF-8.

**Ten areas again, 2026-12-30.** Samples are numbered in 64 bits since that
day, whatever the platform's integer, which changed a line or more in ten
areas; and `foundations` holds the command `music`. Nine areas have the
survivors they had, one of them under another number. `foundations` had
sixteen more. One was `sample_numbers` with a `dtype` of `None`, which is
the platform's integer again: the stand-in for a 32-bit platform took any
`dtype` given for a wide one. The others were in what `music` prints, which
no test the area selects had asked for whole. All sixteen are detected now.

| Area | Survivors now | What they are |
|---|---:|---|
| `foundations` | 10 | `combinatorics` 4, `exc.name or ""` → `or "XXXX"`: only an error naming no module reaches it, and it is raised again either way. Equivalent. `whole`, which `set_sample_rate` and the band-limited routines now read whole numbers by, has every mutant detected, and so has `sample_count`'s refusal of NaN and infinity, and so have `whole_count` and `render_length`, by which every routine now reads a count of samples, and `_setting.py` and `_reading.py`, which hold what `set_sample_rate` and `set_table_reading` set. And nine of `about`, which `python -m music` prints: 6, 8, 9, the package's name or the header's in another case, which the metadata reads alike; 15, 16, 18, a link split elsewhere than at its first comma, of which each has one; 21, 24, the width of a column that has no rows; and 45, the article wrapped at 77 columns, where its lines break at the same words. |
| `export` | 80 | The kinds its section accepts, renumbered: `normalize_mono` 10, 12–24, `normalize_stereo` 7, 9–11, `_audio_format` 5, 7, `_subtype` 1, 2, 4, 6, 7, `_wav_subtype` 4, `_scaled` 4, 6, `_quantize` 4, 6, 33, `read_audio` 8, 11, 25, `play_audio` 5, `write_wav_mono` 39, 42–44, 71, 76, `write_wav_stereo` 40, 43, 44, 46, 80, 85, `_as_given` 3, 5, 9, 10, 12–17, `StimulusPhase.__post_init__` 25, 27, 28, `_ramp_shape` 2, and `StimulationSession._layout` 83 and `.__repr__` 7, 17. New, in a session written in parts: `_measured` 2 and `_parts` 2, where a run of exactly one part is cut in two, and summed the same; `_write_in_parts` 18, a peak that is measured before anything reads it, 30, the peak of a constant, which is silence either way, and 45 and 51, the format, which soundfile takes from the same name; `_envelope` 4 and 24, a ramp asked for none of its samples, and 34, `None` for `False`; `_phase_run` 6 and 8, the sound of a phase of no samples, which nothing reads, and 22 and 24, a cast that is made again where the phase is read; `_run` 77, a part no samples long; and `write` 20 and 25, the rate given with a refusal, which does not read it. |
| `envelopes` | 28 | As 2026-10-31's run gave them, but for `adsr_stereo` 55–58, the falsy sentinels for no sound, renumbered 58–61 by the call that now takes its two channels; `adsr`'s boundary that cannot bind and its falsy sentinel, 151 and 164 now, after it reads a negative length as no samples and ends a linear decay on an amplitude; and `tremolos`' 49 and 63, its padding of a shorter line, which are detected now, by a test that asks it for lines of no samples, and were detected again alone. The fourth reading's counts, phases and float64 tables have every mutant detected, and so has the linear decay; `adsr` 153, which multiplies the stages where it divides them, is the area's hang. New: `cross_fade` 109 and 113, the rate given to `mix_with_offset` beside a count of samples, which makes it unread, as for the four given to `fade`. |
| `oscillators` | 18 | As 2026-10-31's run gave them, renumbered where a fourth reading changed their functions: `note_with_vibrato_seq_localization` 41, 479, `note_with_doppler` 134, `_exponential_positions` 14, 17, 20–26, `_require_a_ratio` 8, 13, 14, `trill` 8, 41, and `_fit_to_samples` 11, its `<=` at a render exactly as long as the count, which pads by nothing. The reading's counts, its refusal of a phase that is no number and the float64 it reads each note's table as have every mutant detected, and so has the end of each of `trill`'s notes, counted as a duration is; its 53 and 54 never leave its loop. `_read_in_turn`, by which a line reads each of its tables at its own length, has every mutant detected. |
| `stimuli` | 7 | Each stimulus renders in parts now, by a routine of its own, which carries what was accepted of the whole. `_isochronic_tones` 56 and 64 tell where a pulse ends to a ten-billionth of a period rather than a billionth, 58 is `astype(None)`, which is `float64`, and 79 and 82 are the ramp's clip. Of 3,000 random settings, the first two rendered every one as the source does, and the last two to within 4e-14. `_spatial_motion` 37 is wording. New: `_defaults` 1, which runs as the package is imported, before mutmut turns a mutant on: its edit would fail every import. |
| `localization` | 19 | The kinds its section accepts, renumbered: `localize2` 16, 17, 174, 175 (wording); `localize2` 160, 231, 241 and `localize` 64 (`>=` at zero); `localize2` 104 (`<=` at the cutoff); and `localize2` 24, 26, `localize` 14, 16 and `localize_hrtf` 3, 5, 16, 18, 37, 39 (casts). The three of the Nyquist branch nothing reached went with it. |
| `utils` | 65 | As 2026-10-31's run gave them, but for these. `mix_with_offset`'s are 37 and 41, `mix_stereo`'s 21 and `mix_many`'s 7 and 9, the casts it always had. What `_integrate_phase` did is `_phase_of`'s since stimuli render in parts: 1, 5, 17, 19 and 28 there are those accepted of the first, which keeps 1, the length of a block; and `_phase_of` 3 is detected, by a test that asks for the middle first. New: `rhythm_to_durations` 105 doubles every share of a rhythm, which the sum they are divided by takes out. |
| `filters` | 26 | The kinds its section accepts, renumbered: `fir` 5, 7, 10, 12, `iir` 3, 5, 8, 10, 13, 15, 36, 42–44, 75, 92, `loud` 7, `louds` 1, 67, 75, `reverb` 5, 37, 38. New: `reverb` 94, the tail's seed drawn from 126 values rather than 2**63, which seeds it all the same; and, from the second pass, `_convolved` 11 and 12, the spectra padded to twice the power of two they need, or to the next one when the convolution is one short of it: the result is the same, to rounding, at up to twice the cost. `reverb`'s 102 and 104 went with the direct convolution they changed, and `stretches` 33 with the flag it did. The refusals readings after 2.0.0 added to `iir` and `louds` renumbered those after them, and have every mutant detected: the fourth's, of one number where `louds` takes a sequence, and its reading of each count, among them. |
| `theory` | 1 | As its section has it: `interval_names` 31. |
| `structures` | 17 | As 2.0.0's run gave them: `InterestingPermutations.even_odd` 25, 28, 29, `Peals.an_eight_and_forty` 35, 58, 63, 74, `PlainChanges.initialize_hunts` 11, 12, and `PlainChanges.perform_change` 51, 82, 84, 85, 106. `bell_tuning` 13, `None` for `False` where a tenor cannot be compared, which is refused the same way. New: `print_peal` 44 and 47, the width its numbers take in a peal with no rows, where there are none. |
| `noises` | 5 | As its section has them: `_band` 9, 19, and `noise` 104, 130, 142, its 112, 138, 150 renumbered by the import it now reads `normalize_mono` by and the refusal that names `noise_type`. Its count, read by `render_length` now, has every mutant detected. |
| `sequencer` | 0 | `add_note`'s refusal of a duration that is negative or not finite has its six mutants detected, and so has `render`, which makes its mix once, and `add_note`'s refusal of a pitch that is NaN or infinite. |
| `bonds` | 3 | As its section has them: `Bonds.note` 41, 43 and `Bonds.render` 18, its 40, 42 and 14 renumbered. |
| `tables` | 26 | All in `waveform_from_recording` and what it calls, new since 2.4.0; `PrimaryTables` has every mutant detected. `waveform_from_recording` 126, 141 and 144 are equalities no measured pitch meets, and 178 a spectrum an entry longer than the inverse transform reads. `_harmonics` 42 and 43 sum more lags than are read. Twenty of `_nearest_pitch`, 4, 9, 21, 44, 54, 56, 58–60, 63, 70, 72, 76, 90, 96–98 and 122–124, climb to the same pitch by other steps: from a finer or a wider grid, through more stages, with more harmonics sooner, or past an equality between floats. Its 8, a grid of thousands of times as many pitches, is the area's hang. |
| `hrtf` | 10 | As its section has them: `hrir` 1, 2, 53, the last now 61, and `setup_hrtf` 43, 44, 69, 70, renumbered 62, 63, 88, 89 by its refusals of a directory it would have deleted and of a `tarfile` that cannot filter, whose mutants are all detected. New: `setup_hrtf` 92 and 94, which unpack without naming the `data` filter, the default on Python 3.14, where the area ran; on 3.10 the test of an archive that writes outside its directory detects both. And `_at_rate` 11, which leaves the length of an interpolated response a fraction, of which `np.arange` counts the ceiling as well. |
| `singing` | 51 | As its section has them, with their numbers now. New: `_bring_to_the_pin` 3 and 19, `GIT` for `git` and `head` for `HEAD`, which macOS, where the area ran, finds all the same. New in the reading of a lyric: `sing` 166 and `write_abc` 70, the same encoding by its name in capitals; `_abc_syllable` 18, `None` for `False`; `_letter_sound` 32, what follows the last P rather than the first, where a vowel said after a P has one; and `_clean` 26, which keeps an X twice over, a letter. Two hang, `_at_the_default_rate` 48 and `_nucleus_from_frames` 43, whose `right = 1` for `right += 1` never leaves its loop. |
| `legacy` | 491 | As its section has them: the piece's 444 and `Being.__init__`'s 38, `Being.stay` 24, `_fit` 1, and `CanonicalSynth.adsrApply` 9, 36, 38 and `adsrSetup` 36, 38, 53, 56, its 6, 33, 35 and 30, 32, 47, 50 renumbered. `rawRender` and `tremoloEnvelope`, which now count a duration by `sample_count`, have every mutant detected. |
| `bandlimited` | 75 | As 2026-10-31's run gave them, renumbered where `whole` replaced four checks and `bandlimited_note` checks its waveform with its other arguments: `bandlimited_frequency_path` 13, 25, 36, 48, 58, 59, 72, 73, 77, 79, 95, 111, 113, 129, 158, 163, 175, 180, 204, 205, `bandlimited_note` 12, 24, 33, 43, 51, 70, 72, and `render_oversampled` 11, 23, 31, 39, 51, 53, 59, 62–65, 69, 71, 88, 89, 91, 92, 96, 114, 116, the last two lists renumbered again by a fourth reading, which reads their counts by `whole_count`; with `MipmapOscillator.render` 41, as its section accepts it. |
| `sstim` | 112 | As its section has them, `checked`'s 25 renumbered 26 by its reading of the rate as a whole number, and `render_sstim`'s 27, 29 and 30 renumbered 30, 32 and 33 by the count of its samples and of its limit. New: `read_stimulus` 82, the words of its refusal of two table readings. |
| `agents` | 32 | As its section has them. |
| `ambience` | 1 | `tuning_ambience` 147, `None` for `False` where a fade is told which way it goes. |

## `export` — normalization, export and session envelopes

Measured 2026-09-16 on Python 3.12.7, macOS, with `mutmut` 3.7.0.
The final input snapshot is `ef03962`; production code is unchanged from
the correctness patch in `896b493`.

### Result

The audit strengthened tests without finding another production defect.
It added 68 cases and tightened existing assertions. The resulting tests
detect 698 of 767 generated mutations (91.0%). All 69 survivors were
reviewed: 42 affect diagnostic/log text, 25 are equivalent for supported
public calls, and two change the default noise length by one sample.
None timed out, lacked tests, was skipped, crashed or remained untested.

| Module | Mutations | Initially detected | Finally detected | Surviving |
|---|---:|---:|---:|---:|
| `music/core/functions.py` | 150 | 118 | 130 | 20 |
| `music/core/io.py` | 274 | 197 | 235 | 39 |
| `music/stimulation/session.py` | 343 | 302 | 333 | 10 |
| **Total** | **767** | **617** | **698** | **69** |

The initial measurements used `896b493`, after the correctness patch and
its regression tests. Two passes were necessary because the first one
exposed only the session's free function; the table counts that shared
function once. The final pass combines all three files and also selects
two existing tests for quantizer clipping and empty-writer refusals.
Thus the 81 additional detections include the effect of selecting those
existing tests, as well as the new assertions.

### What the stronger tests catch

- Exporting an ADSR envelope instead of the supplied audio could preserve
  absolute levels and pass the previous fade test. It now checks the
  signed waveform, output length and quieter stereo channel too.
- Stereo export now checks the requested encoding and sample precision
  for every supported WAV/FLAC depth. Floating-point reads include DOUBLE
  WAV, as well as FLOAT.
- Normalization uses nonzero offsets, integer input and float32 input, so
  incorrect subtraction and lost floating-point conversion are visible.
  Writer tests check both normalization options and their defaults.
- Playback checks the samples and sampling rate passed to the device;
  no actual audio device is needed.
- Short session transitions use distinct levels and explicit expected
  sample sequences, including asymmetric competing ramps, odd/even
  rounding and array/callable mixtures. Constant unity on both sides
  could hide a misplaced transition.
- Sessions verify sampling-rate forwarding, float64 gain precision,
  zero-sample phases, normal two-sample closing fades and written PCM
  samples. Length-refusal diagnostics must report the actual counts.

### Accepted survivors

IDs below are the numeric suffix of mutmut's identifier for that function,
for example `music.core.functions.x_normalize_mono__mutmut_10`.
Session methods use the `StimulationSession` class prefix. IDs apply to
the recorded snapshot and tool version, not arbitrary later source edits.

#### Diagnostic/log text: 42

These change case, punctuation, explanatory text or logging. Refusals
still happen, and the tests check the useful error category rather than
every character of wording.

| Function | IDs |
|---|---|
| `functions.normalize_mono` | 10, 12–24 |
| `functions.normalize_stereo` | 11, 13–15 |
| `io._audio_format` | 5, 7 |
| `io._subtype` | 4, 6, 7 |
| `io._quantize` | 9–15 |
| `io.read_audio` | 4–9 |
| `io.play_audio` | 4 |
| `StimulationSession.add` | 15, 17, 18 |
| `StimulationSession.__repr__` | 7, 17 |

#### Equivalent for supported public calls: 25

| Function | IDs | Why accepted |
|---|---|---|
| `functions._scaled` | 4, 6 | Public callers already supply float64 arrays. |
| `io._subtype` | 1, 2 | Public callers pass the format explicitly. |
| `io._wav_subtype` | 4 | Omitted WAV argument selects the same default. |
| `io._quantize` | 4, 6 | Public callers already supply float64 arrays. |
| `io._quantize` | 41 | Depth 17 is refused before the changed boundary. |
| `io.read_audio` | 13, 25 | Default reads are float64; dividing an empty array changes nothing. |
| `io.write_wav_mono` | 20, 23, 24 | The omitted uniform-noise bound has the same default; affine noise changes cancel in normalization, apart from floating-point rounding. |
| `io.write_wav_mono` | 49, 54 | SoundFile infers the same validated file extension. |
| `io.write_wav_stereo` | 21, 24, 25 | The same default-bound and normalized-noise reasoning. |
| `io.write_wav_stereo` | 53, 58 | SoundFile infers the same validated file extension. |
| `session._ramp_shape` | 1 | Both zero-count paths produce an empty array. |
| `StimulationSession._layout` | 83 | With positive falling cost, proportional rising allocation is already at most capacity minus one; the changed upper clamp cannot bind. |
| `StimulationSession.render` | 55 | Both `False` and `None` select the falling ramp. |
| `StimulationSession.render` | 61, 62 | NumPy broadcasts mono into stereo; converting an already stereo input leaves it unchanged. |

#### Default noise length: 2

`io.write_wav_mono` 25 and `io.write_wav_stereo` 27 change the generated
default noise from 100,000 to 100,001 samples. The documentation promises
approximately two seconds. Tests check that real noise is rendered with
the documented channels and sampling rate; they do not freeze that
arbitrary length. These are observable changes, accepted explicitly.

## `envelopes` — the note-level amplitude envelopes

Measured 2026-09-20 on Python 3.12.7, macOS, with `mutmut` 3.7.0, on the
tree this file is committed with. No adapter: these three modules are plain
functions, so the decorated-class limitation below does not apply to them.

### Result

Unlike the first audit, this one **found three defects in the package**,
each in a documented parameter that no test depended on.

| Module | Mutations | Detected | Surviving |
|---|---:|---:|---:|
| `music/core/synths/envelopes.py` | 151 | 145 | 6 |
| `music/core/filters/adsr.py` | 188 | 178 | 10 |
| `music/core/filters/fade.py` | 222 | 203 | 19 |
| **Total** | **561** | **526** | **35** |

The first run, against the code as it stood, killed 439 of 550 with 110
survivors and one timeout. The totals differ because the corrections
changed the code being mutated: the three fixes added lines, and the
`tremolo` branch later collapsed into a call to the shared
`_signed_power` the oscillator area needed, removing nine mutants without
changing a sample. Nothing timed out, was skipped, crashed or went
untested in any run.

| Function | Mutations | Detected | Surviving |
|---|---:|---:|---:|
| `am` | 32 | 31 | 1 |
| `tremolo` | 39 | 38 | 1 |
| `tremolos` | 80 | 76 | 4 |
| `adsr` | 111 | 107 | 4 |
| `adsr_vibrato` | 3 | 3 | 0 |
| `adsr_stereo` | 74 | 68 | 6 |
| `fade` | 135 | 125 | 10 |
| `cross_fade` | 87 | 78 | 9 |

`adsr_vibrato` killed **none** of its three mutants to begin with. Its
whole body could be replaced by `adsr(**adsr_dict)` — dropping the note it
exists to render — and the suite stayed green, including its own doctest,
which asked only for `ndim == 1`.

### What it found

**A distorted tremolo was not a real number.** `tremolo` raised the signed
oscillation straight to `alpha`, so `tremolo(alpha=0.5)` was NaN wherever
the waveform was negative — half of every envelope, behind a NumPy warning
— and an even `alpha` rectified the pattern into one that could only boost.
Seven mutants of that branch survived, including one that swapped it with
its own `else`: the branch ran, and nothing looked at what came out. The
index now applies to the magnitude with the sign kept. `DISCREPANCIES.md`
has the table; the article gives the tremolo no `alpha` at all.

**`adsr` never reached zero.** `to_zero` is a duration in milliseconds and
reached `fade` as a bare ratio where `fade` reads a percentage, a hundred
times too small: below about 2.3 ms at 44.1 kHz it rounded to no samples,
so `adsr(to_zero=1)` was byte-identical to `adsr(to_zero=0)`. The mutant
that changed the default from 1 to 2 survived because the parameter did
nothing. The envelope now departs from zero and returns to it, and `AD`
and `ADS` are divergent rows of `RECONCILIATION.md` instead of exact ones,
because the reference carries the same line.

**`cross_fade` placed the overlap at the wrong rate.** The fades were cut
at `sample_rate` while `mix_with_offset` used its own default of 44.1 kHz,
so at any other rate the two sounds met at full level: a steady 3 and a
steady 5 crossfaded at 8 kHz summed to 8. No mutant found this one — an
argument that is absent cannot be mutated. It came out of writing the test
that kills the mutants around it, which is the other thing an audit is for.
A zero or oversized `duration` also reached NumPy as a broadcast failure
rather than a refusal; both now raise `ValueError` naming the duration.

The same signed `** alpha` sits in `note_with_vibrato`,
`note_with_two_vibratos`, `note_with_glissando_vibrato` and
`note_with_two_vibratos_glissando` (`notes.py` lines 559, 563, 1006, 1007,
1239, 1344 and 1345). There it is worse: the NaN frequencies reach an
`int64` cast of the accumulated phase, which turns them into `INT64_MIN`,
so the output is finite and wrong rather than visibly NaN. That is the
oscillator area, and it is left for the audit that covers it rather than
corrected blind here.

### What the stronger tests catch

- Every default in all eight signatures. Nothing called `am()`,
  `tremolo()`, `tremolos()`, `adsr()`, `adsr_stereo()`, `fade()` or
  `cross_fade()` bare and looked at the result, so the durations, rates,
  depths and frequencies they document were free to change. The tests now
  pin the length, the oscillation period and the depth.
- The settings these routines pass on. `tremolos` forwards five arguments
  to `tremolo` down two branches, `adsr` hands `transition`, `alpha` and
  `db_dev` to three separate calls, and `adsr_stereo` forwards eight to
  `adsr` twice; each could be dropped unnoticed. They are now compared
  against the routine they delegate to, called directly. **One of those
  comparisons held a defect in place** until 2026-12-22: `adsr` gave its
  linear decay the sustain's decibels for an amplitude, and the test, which
  made the same call, expected an envelope that fell to -6. A test written
  to tell a mutant from the code takes the code to be right. What the code
  computes has to be compared with something else first, here the linear
  form of `eq:adsr`, which `tests/test_article.py` now does.
- That a fade stays inside `[0, 1]` and moves in one direction. Scaling
  the linear tail by the reciprocal of its junction made an envelope leap
  to ten thousand, and no test saw it.
- That a crossfade between a steady 3 and a steady 5 is never quieter than
  3 nor louder than 5 — which is what distinguishes it from a sum, and
  what the level-1 signals the old test used could not tell apart.
- That `to_zero` buys the milliseconds of straight line it names, at both
  ends, and that an odd distortion index is still the plain power.

### Accepted survivors

All 35 were reviewed. None changes what a supported call returns.

| Kind | Count | Mutants |
|---|---:|---|
| `sonic_vector=0` → `1`, which `as_sonic_vector` maps alike | 6 | `am` 5, `tremolo` 6, `tremolos` 2, `adsr` 10, `adsr_stereo` 10, `fade` 8 |
| `sonic_vector1/2 = 0` → `None`/`1`, the same mapping | 4 | `adsr_stereo` 19–22 |
| `"exp"` → `"XXexpXX"` and `"linear"` → `"XXlinearXX"`: `fade` and `loud` dispatch on the substring, so the padded name still selects the same branch | 8 | `adsr` 5, `adsr_stereo` 5, `fade` 3, 53, 65, 99, 128, `cross_fade` 2 |
| A falsy sentinel replaced by another: `to=0` → `None`, `fade_out=0` → `None` | 5 | `adsr` 51, `fade` 58, 106, 121, `cross_fade` 70 |
| `sample_rate` passed to `fade` beside a `number_of_samples`, which makes it unread | 4 | `cross_fade` 61, 64, 69, 73 |
| A boundary that cannot bind: `stages >= lambda_adsr` scales by exactly 1.0; `amax = 1` when every tremolo has a sample; `<` → `<=` pads by nothing | 4 | `adsr` 38, `tremolos` 48, 60, 69 |
| Diagnostic wording. The refusal still happens and the tests check the category, not the characters | 4 | `fade` 16, `cross_fade` 12, 13, 14 |

IDs are the numeric suffix of mutmut's identifier for that function, for
example `music.core.filters.fade.x_fade__mutmut_16`, and apply to this
snapshot and tool version rather than to arbitrary later edits.

## `oscillators` — the notes, their vibratos and their glissandi

Measured 2026-09-23 on Python 3.12.7, macOS, with `mutmut` 3.7.0. No
adapter. The selection is now 35 test files: the previous 29 plus three
dedicated to sequential localization, two for the unlocalized sequence
and Doppler oscillator, and one for the glissandi, trills and defaults.
Together they reach every line and branch of `notes.py`.

**The area is closed, with all 18 survivors reviewed and accepted.** The
first two passes found the vibrato defects below. The third reviewed
all 80 survivors in `note_with_vibrato_seq_localization`, found the timing,
gain and input defects described below, and left only two accepted mutants.
The next pass closed the unlocalized sequence and Doppler targets below,
and the last one the 42 survivors in the remaining routines.

### Result

| | Mutations | Detected | Surviving |
|---|---:|---:|---:|
| First run | 1375 | 1124 | 251 |
| After the latching correction | 1396 | 1165 | 231 |
| After closing the vibrato routines | 1402 | 1248 | 154 |
| After closing sequential localization | 1426 | 1350 | 76 |
| After closing the unlocalized sequence and Doppler | 1439 | 1394 | 45 |
| After closing the remaining routines | 1460 | 1442 | 18 |
| After the second review's `trill` refusal | 1462 | 1444 | 18 |

Four mutants time out rather than returning a wrong answer in every run.
They are counted as detected: `trill` accumulates samples in a `while`
loop, and `pointer -= ns`, `i -= 1`, `i = 1` and a `*` turned `/` each
make that loop run forever. No suite that finishes accepts them, and the
runner no longer reports a run containing them as incomplete.

| Function | Mutations | Detected | Surviving | Was |
|---|---:|---:|---:|---:|
| `note_with_vibrato_seq_localization` | 523 | 521 | 2 | 81 |
| `note_with_vibratos_glissandos` | 151 | 151 | 0 | 22 |
| `note_with_doppler` | 182 | 181 | 1 | 14 |
| `_exponential_positions` | 29 | 20 | 9 | 8 |
| `_require_a_ratio` | 14 | 11 | 3 | 10 |
| `trill` | 52 | 50 | 2 | 6 |
| `_fit_to_samples` | 17 | 16 | 1 | 1 |
| `note_with_glissando` | 63 | 63 | 0 | 6 |
| `note_with_fm` | 39 | 39 | 0 | 4 |
| `note_with_phase` | 27 | 27 | 0 | 3 |
| `note` | 20 | 20 | 0 | 2 |
| `note_with_glissando_vibrato` | 86 | 86 | 0 | 25 |
| `note_with_two_vibratos_glissando` | 114 | 114 | 0 | 33 |
| `note_with_vibrato` | 57 | 57 | 0 | 13 |
| `note_with_two_vibratos` | 88 | 88 | 0 | 23 |

"Was" is the first run. The initial vibrato passes left 22 survivors across
the five unlocalized vibrato routines; the later sequence passes also
examine timing, timbre and spatial behavior. `_exponential_positions` has
more mutations than it had, because the last pass gave it a branch.

### What it found

**A fractional distortion index latched the render to full-scale DC.**
The same signed `** alpha` the envelope audit corrected in the tremolo sat
in the vibrato of five routines. There the distorted quantity is a
*frequency*, so the NaN did not stay visible: it flowed into the
accumulated phase and then into an `int64` cast, which turns NaN into
`INT64_MIN`, and modulo the table length that is one fixed index.
`note_with_vibrato(duration=0.2, vibrato_freq=5, alpha=0.5)` rendered
4,411 samples of a note and then 4,409 samples of constant −1.0. Every
sample finite, inside full scale, and meaningless.

Thirteen mutants of `note_with_vibrato` survived the first run, seven of
them arithmetic edits to the single line that computes the distorted
frequency, and one that swapped the branch with its own `else`. The branch
ran on every one of them. Nothing measured the pitch it produced, which is
exactly why the defect could sit there.

This is the defect `_require_a_ratio` already names, one parameter over —
"a negative frequency raised to a fractional power is NaN, which was then
cast to an integer table index and read out of the waveform table, so the
render came back finite, plausible and meaningless rather than failing".
That guard was written for the glissando endpoints and did not reach the
vibrato. `DISCREPANCIES.md` records what the article does and does not say.

**A sixth routine carried the same signed power, and a text search could
not see it.** `note_with_vibratos_glissandos` raises its vibrato pattern on
a line whose `**` ends one line and whose index begins the next, so the
`grep '\*\* *alpha'` that found the other five missed it, and the first
pass of this audit recorded five where there were six. The list is now from
an AST walk over every `Pow` node whose exponent names an index. There are
none left.

**The second vibrato read the first one's waveform table.** In
`note_with_two_vibratos` and `note_with_two_vibratos_glissando`, `tv2` was
looked up in `tabv1`, so `tabv2` and `sec_vibrato_waveform_table` were
accepted, documented, and used only for their length: a square second
vibrato under a sine first one gave back two sines. Two tables of different
lengths were worse — the modulus came from the second and the lookup from
the first, so the shorter was indexed past its end and raised `IndexError`.
The MASS reference has the same line; both reconciliation cases pass the
same table twice, so `VV` and `PVV` stay sample-exact.

**No mutant found either.** One was a name, not an arithmetic operator, and
swapping one valid table for another is not an edit mutmut makes; the other
was a line mutmut mutated freely but whose survivors read like the rest of
the distorted-path block. Both came out of writing the tests that kill the
mutants around them — the same way the `cross_fade` sample rate did. The
score measures the tests that exist against the code that exists, and
reading the code while writing them is where the rest comes from.

**A test can pass because of the defect it should catch.** The quadrant
test below named only the primary waveform table, and the table defect was
handing the same square wave to the second vibrato. It measured four clean
quadrants, passed, and broke the moment the defect was corrected.

### What the stronger tests catch

- The bent pitch itself. A square vibrato table holds each extreme for
  half the cycle, so the note is two steady tones and each one's frequency
  can be *measured* from its zero crossings rather than inferred. The
  tests match both halves against `freq · 2^(±(dev/12)^α)` to within a
  tenth of a percent, for four indices. That closed `note_with_vibrato`
  completely: 57 of 57.
- That no render latches, across all five routines that carry the index.
- That the two halves sit either side of the carrier, which is what an
  even index destroyed by pushing both the same way.
- That a glissando sweeps frequencies below one hertz. `_require_a_ratio`
  refuses an endpoint that is not positive, and nothing swept from or to
  a frequency in (0, 1], so the guard could have read `> 1` at either end.

### Sequential localization: completed 2026-09-23

The 80 survivors exposed tests that reached pitch curves, spatial paths and
mono gain without measuring what those paths produced. The new tests use
hand-calculated pitches, measured zero crossings, distinct carrier tables,
geometric distances and exact segment boundaries. They cover independent
vibrato lines, nonunit pitch-curve indices, mono/stereo motion, temperature,
initial interaural delay, and the state held after each control line ends.

The pass corrected these concrete failures:

- Vibrato segments rounded fractional sample counts up while pitch and
  movement rounded down. At 1 kHz, 2.5 ms and 5.5 ms vibratos occupied
  nine samples instead of seven, shifting their boundary and the final
  unmodulated tail. All three controls now use integer sample counts.
- A one-sample pitch glide divided by zero and poisoned the accumulated
  phase for the rest of the note. Positive curve indices now select its
  starting frequency; a zero index retains its immediate jump to the end.
- A finished path held gain one sample before its destination. A ten-sample
  move from `(0.3, 0.4)` to `(0.6, 0.8)` held a distance of 0.95 m instead
  of 1 m, leaving the rest of the mono note 5.26% too loud. The held gain
  now uses the exact final distance, per ear in stereo.
- Nonpositive pitch endpoints and movement durations below one sample
  reached undefined ratios or velocities. They now raise `ValueError`.
- Documented list/tuple waveform tables could not be indexed by arrays,
  and integer carrier tables could not receive floating-point gain. Tables
  are converted to floating-point arrays without modifying caller inputs.

Twenty regression cases failed against the original source before these
fixes. The final tests add array-like inputs and narrow cases identified by
the preliminary mutation run, including a two-sample glide and a curved
glide whose starting frequency is not one. The MASS `D_` comparison retains
its original fixture and tight phase bound while explicitly accounting for
the corrected counts and final gain; see `RECONCILIATION.md`.

The function now detects **521 of 523 mutants**. Both survivors are accepted:

| ID | Reason |
|---|---|
| 21 | Adds `XX` around the movement-duration error text; the same invalid input is refused with the same exception and useful diagnostic. |
| 498 | Changes `x[0] > 0` to `x[0] >= 0`; at zero both ears are equidistant and the initial delay is zero, so either padding branch returns the same samples. |

IDs use the `music.core.synths.notes.x_note_with_vibrato_seq_localization`
prefix. The final run used the working-tree changes on `bbb4d83`, with
`notes.py` SHA-256
`7015dfad1fd11f6bd258ebb531318f815a0b4d5a4a5e3dd2657c8ddd4d0243d0`.
The scratch audit records the base commit and per-file hashes; it is not an
audit of unchanged `bbb4d83`. The standard reproduction command below
archives committed files, so these changes must be committed before using
`--revision HEAD` to reproduce them. No repository commit was needed for
the scratch measurement.

That full area run took 397 seconds with two workers: 1,346 killed, four
timeouts and 76 survivors. Nothing was untested, skipped, suspicious or
interrupted. The two survivors above are the only ones in this function;
18 in `note_with_vibratos_glissandos`, 14 in `note_with_doppler` and 42
elsewhere remained outside that completed pass.

### Unlocalized sequence and Doppler: completed 2026-09-23

The next pass examined all 18 survivors in
`note_with_vibratos_glissandos` and all 14 in `note_with_doppler`.
The new tests measure curved pitch glides, independent modulation lines,
fractional segment boundaries, distinct carrier tables and the pitch held
when a control sequence finishes. Twelve sequence cases failed against
the previous implementation:

- A one-sample pitch transition divided by zero, corrupting the phase of
  subsequent samples. Positive curve indices now use the starting pitch;
  a zero index retains the immediate jump to the endpoint.
- Fractional vibrato durations rounded up, while pitch durations rounded
  down. Both now use the integer sample count for each segment.
- Nonpositive endpoints reached undefined exponential ratios. Each pitch
  segment now uses the same positive-endpoint guard as other glissandi.
- Nested list and tuple tables failed at indexed lookup. Converting each
  table with `np.asarray` supports those inputs and preserves array dtypes.

The `PV_` MASS case consequently changes from 1,590 to 1,586 samples.
Its original fixture is preserved. The comparator checks the complete
render against explicit floored durations and separately restores the
reference's vibrato counts, retaining the previous rare-table-step bound.
Tests reject corrupt original tails and supplementary renders as well as
additional timing, pitch, gain and nonfinite differences.

The Doppler tests found no production defect. They measure source defaults,
empty and single-sample renders, inverse-distance gain on diagonal paths,
temperature-dependent pitch at each ear and the initial interaural delay.
A phase ramp exposes the received frequency for comparison with radial
velocity computed independently from the path. Reflections of the path and
coincident ears additionally check whole-waveform symmetry.

The unlocalized sequence now detects **151 of 151 mutants**. Doppler
detects **181 of 182**; its only survivor is accepted:

| ID | Reason |
|---|---|
| 128 | Changes `x[0] > 0` to `x[0] >= 0`; a centered source has equal ear distances and zero initial delay, so both branches return the same samples. |

This ID uses the `music.core.synths.notes.x_note_with_doppler` prefix.
The final snapshot uses the working-tree changes on `c01827f`, with
`notes.py` SHA-256
`6088967074493c849398fdcfeb57dae60a75c460f9e7d0570b85a439ff9c5c7e`.
The scratch report records every Python input's hash and all 34 selected
test files; source and test hashes were checked against the final checkout.
The standard command below reproduces the audit once these changes are
committed.

The full area run took 334 seconds with two workers: **1,390 killed, four
known `trill` timeouts and 45 survivors**. Nothing was untested, skipped,
suspicious or interrupted. The two accepted localized-sequence survivors
and Doppler's one are unchanged in meaning; the other 42 survivors are
outside these completed passes.

### Remaining routines: completed 2026-09-23

The last pass examined the other 42 survivors. Sorted by what they
changed rather than where: 17 edited refusal text, 14 changed a default
argument, four could not change behavior and seven exposed an unasserted
behavior. The groups did not follow the function names. None of
`note_with_glissando`'s six touched its pitch curve; the pitch-curve
survivors were in the two glissando-vibrato routines.

It found three production defects. Seventeen regression cases failed
against the previous source:

- **`trill` timed its envelope at 44,100 Hz whatever its rate.** It passed
  `sample_rate` to `note` but not to `adsr`, whose durations are
  milliseconds, so at 8 kHz each attack, decay and release lasted 5.5
  times as long. No mutant can remove an argument that is not there. This
  one came from reading around the mutant that removed the rate from the
  `note` call, which survived because nothing ran a trill at another
  rate: the same way the `cross_fade` sample rate was found.
- **A one-sample glissando divided zero by zero** in `note_with_glissando`,
  `note_with_glissando_vibrato` and `note_with_two_vibratos_glissando`.
  The NaN frequency became `INT64_MIN` as a table index, so the sample
  read an arbitrary entry behind a `RuntimeWarning`. It now sounds the
  starting frequency, or the end for a zero index, as the sequences do.
- **An exponential path refused a coordinate held on an axis.** Each
  coordinate moves by its own ratio, and a source straight ahead keeps
  `x = 0`, so it was refused as a path that crosses the listener. An
  unchanged coordinate is now held, and the refusal of a coordinate
  that reaches or crosses zero says so.

The tests now measure:

- Where a glissando lands. The sweep's exponent is `samples / (n - 1)`,
  and an edit to that denominator moves the end of a second-long sweep
  by thousandths of a cent. Five samples at 64 Hz through a ramp table
  make each sample's integrated phase exact, for three curve indices.
- A trill's pitch and envelope timing at 8 kHz, and trills of one note a
  second or fewer. Only a rate of zero had been refused in a test, so the
  guard could have read `<= 1`.
- A single zero endpoint refused at either end and on either axis. Only
  opposite signs had been tested.
- A resting source on an exponential path. The scratch run left one
  survivor in the new branch, which returned a held coordinate as one
  value: that broadcasts invisibly while the other coordinate moves.
- Which refusals suggest `method="lin"`. Only `note_with_glissando`
  offers it, and the other two end with the values they were given.
- That bare calls of `note`, `note_with_phase`, `note_with_fm`,
  `note_with_glissando` and `trill` equal calls with their declared
  defaults, as the vibrato routines' already did.

Fifteen new survivors are accepted, with the three from earlier passes:

| Function | IDs | Reason |
|---|---|---|
| `_exponential_positions` | 14, 17 | `<` to `<=` in the sign test. A zero at either end is refused before it, so both comparisons agree wherever they run. |
| `_exponential_positions` | 20–26 | Case changes or `XX` around the refusal text. The same inputs are refused with the same exception. |
| `_require_a_ratio` | 8, 13, 14 | Case changes or `XX` around the refusal text. The tests check the hint's presence and the values the message ends with. |
| `_fit_to_samples` | 5 | `<=` to `<` at an equal length. The full slice and a zero-length pad return the same samples. |
| `trill` | 7 | `XX` around the refusal text. |
| `trill` | 34 | Drops `waveform_table=WAVEFORM_TRIANGULAR` from the `note` call. That is `note`'s default. |

IDs use the `music.core.synths.notes.x_<function>__mutmut_` prefix. The
final snapshot uses the working-tree changes on `a44c81b`, with
`notes.py` SHA-256
`b31fac556994e3d8cd12ef72848437fdabc78bdebb90f22d6729a677c269d9be`.
The scratch report records every Python input's hash and all 35
selected test files. The standard command below reproduces the audit
once these changes are committed.

The full area run took 582 seconds with two workers: **1,438 killed,
four known `trill` timeouts and 18 survivors**, every one accepted above
or in an earlier pass. Nothing was untested, skipped, suspicious or
interrupted.

The second review after 1.8.3 made `trill` refuse notes shorter than a
sample. A rerun on that source, `notes.py` SHA-256
`8e28e37b8708851c22df243dd0617901aebd17d9085c033f4ea2fab4eb7c8597`,
detects **1,444 of 1,462** with the same eighteen survivors; the `trill`
line deletion that was ID 32 is now 34. It took 357 seconds.

## `stimuli` — the sensory-stimulation generators

Measured 2026-09-23 on Python 3.12.7, macOS, with `mutmut` 3.7.0. No
adapter. The seven selected test files are the six that
`pytest --cov-context=test` found reaching `stimuli.py`, plus the one this
audit added. Together they reach every line and branch of it.

### Result

| | Mutations | Detected | Surviving |
|---|---:|---:|---:|
| First run | 404 | 329 | 75 |
| After the tests and corrections below | 427 | 423 | 4 |

The totals differ because the corrections added refusals and removed
two redundancies. Nothing timed out, lacked tests, was skipped or was
suspicious.

The 75 first-run survivors show that the module was tested for its shapes
and spectra, not its samples. Every arithmetic edit to the amplitude
envelope survived, since the tests only asked where the envelope's energy
sat. So did most edits to the orbit's phase, fold and azimuth, the
isochronic ramp's shape, and the sign of the frequency deviation.
`modulated_noise` could drop `min_freq`, `max_freq` or `sample_rate` on
the way to `noise`. No test ran any stimulus at a rate other than
44.1 kHz, so every call passing the rate to `note` could have dropped it.
Twenty-seven survivors were changed defaults.

### What it found

Ten regression cases failed against the previous source:

- **An isochronic train at a zero rate raised `ZeroDivisionError`** once
  it had a ramp, which divides by the pulse period. A negative rate ran
  the gate backwards, starting each period silent. `pulse_rate` must now
  be positive.
- **A zero modulation rate meant different things in siblings.**
  `modulated_noise` documents zero as unmodulated and returns the noise
  at full level. `amplitude_modulation` held its modulator at the table's
  first entry and scaled the carrier by it, which is half, for the default
  sine at full depth. `frequency_modulation` shifted its pitch the same way
  for any table not starting at zero. Both now leave the carrier alone.
  The survivors that refused a zero or sub-hertz rate prompted the
  decision, since a test of zero needs an answer to test against.
- **Negative modulation rates were refused only by `modulated_noise`.**
  `amplitude_modulation` and `frequency_modulation` now refuse them too,
  for the reason its docstring gives.
- **`spatial_motion` accepted a stereo sound** and failed inside the
  localization with a message about broadcasting. It now says what is
  wrong. A zero duration no longer renders two seconds of tone first.
- **The `float64` conversion of a moved sound is load-bearing.** Its
  mutants looked equivalent. Without it, a `float32` sound interpolates
  its fractional delay in single precision, and a boolean one raises.

Two redundancies went: `_nothing` had a default no caller used, and
`modulated_noise` converted `noise`'s output to the `float64` it already
was.

### What the tests catch

`tests/test_stimuli_audit.py` reads samples rather than spectra. A ramp
table renders a carrier's phase, and a constant table renders an envelope
or a gate by itself:

- Both binaural carriers, the monaural mean, and the gated, modulated and
  orbiting carriers at 8 kHz.
- The amplitude envelope `1 - depth * (1 - m) / 2` at crest, zero and
  trough for three depths, and the same envelope on a seeded noise bed.
- Unmodulated noise equal to `noise` with the same colour, band and rate.
- A frequency sweep that rises while the modulator is up.
- The isochronic gate to the sample, its edge included, with a duty
  cycle of one and with a linear ramp from each edge.
- The orbit against independently computed azimuths through two and a
  half triangular cycles, for two pairs of endpoints.
- One-sample and zero-length renders, `number_of_samples` for the noise
  and the orbit, zero and sub-hertz rates, and each routine's declared
  defaults.

### Accepted survivors

| Function | IDs | Reason |
|---|---|---|
| `isochronic_tones` | 48 | `.astype(None)` for `.astype(np.float64)`: NumPy's default type is `float64`. |
| `isochronic_tones` | 65 | `gate =` for `gate *=` in the ramp. The ramp is already zero wherever the gate is closed and the gate is one wherever it is open. |
| `isochronic_tones` | 68 | Drops the ramp's lower clip. Its values are negative only where the gate is closed, where the product is a zero of the other sign. |
| `spatial_motion` | 43 | `XX` around the refusal text. |

The two ramp mutants agreed with the source in all of 3,000 random
settings of rate, duty cycle, ramp, length and sample rate.

IDs use the `music.stimulation.stimuli.x_<function>__mutmut_` prefix.
The audit's own snapshot used the working-tree changes on `95cf57a`. A
later review corrected one docstring, and a rerun on that source,
`stimuli.py` SHA-256
`872b06e9fdb415ef01863d4617768118a4111e9a64cf887faa4b564d41da0763`,
detects the same 423 of 427 with the same four survivors. The first run
took 60 seconds with two workers.

Measured again on 2026-10-14, over `180aa8a`, after `modulated_noise`
took a `seed` it hands to `noise`: 425 of 429, in 47 seconds with four
workers. The seed's two mutations are detected by a test that it reaches
the bed, and the four survivors are the four above, at the same numbers.

## `localization` — interaural cues, fixed, per-frequency, moving and convolved

Measured 2026-09-23 on Python 3.12.7, macOS, with `mutmut` 3.7.0. No
adapter. The eighteen selected test files are the seventeen that
`pytest --cov-context=test` found reaching `localization.py`, plus the
one this audit added. Together they reach every line and branch of it.

### Result

| | Mutations | Detected | Surviving |
|---|---:|---:|---:|
| First run | 611 | 526 | 85 |
| After the tests and corrections below | 652 | 631 | 21 |

One first-run mutant timed out and is counted as detected. Nothing lacked
tests, was skipped or was suspicious.

Fifty-four of the 85 first-run survivors were in `localize2`, and its
`brute` method was barely measured. Replacing its accumulation `s += s_`
with `s = s_` survived. So did its amplitude, the arguments of its
resynthesis, its energy cutoff and its buffer size. The `ifft` method's
gain formula, its high-frequency delay coefficient and its 4 kHz boundary
went unmeasured too. `localize` was never checked for a source on the
left, or for an angle at a distance other than one. Nothing checked that
`localize_linear` reaches `theta2` at its last sample.

### What it found

Thirty-one regression cases failed against the previous source:

- **`brute` resynthesized every partial a quarter cycle early.** The
  FFT's angles are a cosine's, and it passed them as the phase of a sine
  table: a sine came back as minus a cosine, a sound of several partials
  as a different waveform. This is the "not giving good results for all
  sounds" the docstring admitted to. The MASS reference has the same line,
  but its `brute` raises `TypeError` before reaching it.
- **`brute`'s buffer ran some thirty samples past any delay.** It was
  sized without `zeta`, and by a coefficient chosen from the highest bin
  kept. Only the missing factor kept that choice from producing a buffer
  shorter than the delays it had to hold.
- **The far ear heard the first sample before the sound arrived.** The
  fractional delay read the nearest sample outside the signal, so the far
  ear held the first one for the whole interaural delay. A click at the
  start reached it as a plateau some 27 samples long. `localize` pads
  with silence, and now the delay line does too.
- **A source on an ear returned NaN.** At zero distance the intensity
  ratio was 0 / 0. Its limit is the near ear in full and the far one
  silent, which `localize` already rendered. `localize` itself divided by
  zero for a source on the left ear, and warned while getting it right.
- **`localize` rejected a list**, although it is documented as
  array_like.

Reading the module also corrected four docstrings: the speed of sound
(331.3, not 331.2), a diffraction delay of 0.7 ms rather than 0.7 s,
`localize_hrtf` claiming to use a `sample_rate` it ignores, and what a
zero angle means to `localize` and `localize2`.

**Then changed: a zero angle is an angle.** Both routines read `theta=0`
as "use `x` and `y`", so a source could not be placed at zero degrees:
`localize` put it at its default position and `localize2` far to one
side. Because `localize2`'s default angle is -70, passing zero was how
its callers gave a position, and existing tests did exactly that. The
sentinel is now `None`, the change is in the changelog's note for anyone
upgrading, and `localize2`'s docstring now says that it measures from
straight ahead where the others measure from the ear axis.

### What the tests catch

`tests/test_localization_audit.py` computes the geometry independently
and compares samples:

- The fractional delay against the textbook Catmull-Rom spline through a
  signal extended by silence, at every sample including both ends, and
  exactly on a parabola, where the spline is exact.
- The far ear's delay and gain on a ramp at three temperatures, and
  `localize`'s delays and gains on both sides, at an angle and distance,
  and truncated to whole samples either side of an integer.
- `localize_linear` against positions computed from its endpoints, for
  two, three and fifty samples, and for `float32` and boolean input.
- `localize2`'s `ifft` method on exact tones at the lowest bin, either
  side of 4 kHz and above a third of the spectrum, for both sides.
- `brute` on tones of three phases, at two sample rates, with the gain
  between the ears exact and the partials it keeps or drops by energy.
- A source exactly on either ear, and which ear an empty impulse response
  error names.

### Accepted survivors

| Function | IDs | Reason |
|---|---|---|
| `localize2` | 14, 15, 160, 161 | Case changes or `XX` around the refusal and the warning text. |
| `localize2` | 146, 222, 232 | `theta_ > 0` to `>=`. At zero the delay is zero and the gain one, so both branches render the same samples. |
| `localize` | 59 | `x > 0` to `>=`, for the same reason at `x = 0`. |
| `localize2` | 199, 201, 202 | Inside the Nyquist branch of `brute`, which the loop bound makes unreachable. |
| `localize2` | 90 | `energy < cutoff` to `<=`, which differs only where a cumulative energy equals 99% of the total exactly. |
| `localize` | 12, 14 | Drops the `float64` conversion. The array is always scaled by or stacked with `float64`. |
| `localize_hrtf` | 4, 6, 17, 19 | Drops the conversion of the sound or of one response; convolution promotes to the other operand's `float64`. |
| `localize_hrtf` | 38, 40 | Drops `dtype=np.float64` from `np.zeros`, whose default it is. |
| `localize_hrtf` | 1 | Changes the default of `sample_rate`, which the routine does not use. |

The conversion survivors were checked, not argued: int8, uint8, bool,
float32 and list inputs gave identical samples with and without each one.

The reviews after the audit made `None` the angle sentinel, rendered the
default sound at the requested rate and answered an empty sound with an
empty stereo array. The final snapshot includes all three.

IDs use the `music.core.filters.localization.x_<function>__mutmut_`
prefix. The final snapshot uses the working-tree changes on `9078d08`,
with `localization.py` SHA-256
`8bd02c2a7940af55d808e1bfa2f69f2d02e75c88ad1d21cee1bf4f573be2ce74`.
The run took 233 seconds with two workers.

## `utils` — conversions, mixing, profiles and rhythmic durations

Measured 2026-09-25 on Python 3.12.7, macOS, with `mutmut` 3.7.0. The
selected set of nine files passed 996 tests and exercised all 154 branch
outcomes in `music/utils.py`; the statement report's misses are imports,
constants and definitions loaded before per-test coverage starts.

The run covered `HEAD` at `2aaa207`, overlaid with the working-tree
`music/utils.py` and its three edited selected test files. The runner normally
archives committed revisions only; after these changes are committed, the
standard command below reproduces the audit without an overlay.

### Result

The run killed 821 of 915 mutations and timed out four more, which mutmut
counts as detected. Ninety survived and were reviewed. There were no
untested, skipped or suspicious mutations, and no crashes. The selected tests
also found real cases that line and branch coverage had missed.

- `profile` squared `int16` and `float32` samples before widening them,
  overflowing the mean square and RMS. It now measures real numeric arrays
  in `float64`, rejects complex arrays as unmeasurable, and counts the last
  axis as frames for multichannel audio.
- `convert_to_stereo` returned a one-row mono array unchanged and accumulated
  extra integer channels in the narrow source type. It now duplicates the
  row and performs channel sums in `float64`.
- `resolve_stereo` replaced stereo values in the caller's argument mapping.
  It now works from copied per-channel arguments.
- `rhythm_to_durations` used BPM as `bpm / 60`, let BPM defeat an explicit
  `total_duration`, and mishandled NumPy and empty frequency sequences. It
  now uses seconds per beat, honors the documented precedence and handles
  the tested array, empty and nested cases. The corrected BPM path is a
  documented divergence from MASS.
- The tests now assert exact mixed samples, offsets, block statistics,
  rhythm subdivisions and warning/error behavior. `mix` is also checked not
  to mutate its longer input.

### Accepted survivors

| Function | Mutants | Review |
|---|---|---|
| `waveform_table`, `horizontal_stack` | 44; 1 | At the triangle midpoint both comparison branches return 1; `False` and `None` are both false in the stack flag. |
| `mix` | 1–4, 9–15, 19 | Eleven change only the invalid-input message; 19 selects the other path for equal lengths and produces the same sum. |
| `mix_stereo` | 4, 6, 15, 17, 22 | Explicit casts are redundant for real sample arrays because padding promotes the result; 22 changes only the equal-length path. |
| `convert_to_stereo` | 19–24 | Warning text only. |
| `_integrate_phase` | 1, 4, 6, 7, 12, 14 | Block size and branch-boundary variants retain the same bounded phase; omitted dtypes are NumPy's float64 default for these outputs. |
| `mix_with_offset` | 32, 37, 39–52, 63, 66 | Equal-size bound, zero-buffer assignment and clipped slice-end variants are equivalent; the rest change debug logging. |
| `mix_many_with_offsets` | 11, 22, 38 | Error wording, an erased typing cast, and an index increment beyond the final argument. |
| `pan_transitions` | 42, 50, 52, 65 | At equal lengths the added repeat has zero columns; remaining differences are dtype defaults. |
| `_describe_array` | 7, 9, 11, 47, 48, 66, 67, 69, 70, 112, 121, 127 | Equivalent reshape/index forms, NumPy dtype/copy defaults, or a block count that selects no additional samples. |
| `_guess_role` | 41, 44, 76, 77, 90, 92, 95, 103–106, 110, 111 | Redundant heuristic boundaries, defaults with the same truth value, or explanation wording. |
| `rhythm_to_durations` | 8, 15, 28, 30–32, 50, 78 | Refusal wording; mutant 60, `2 / i` in a normalized nested ratio, cancels during normalization. |

The four timed-out mutants were `mix_many_with_offsets` 26, 31, 36 and 37;
each hangs and is therefore detected. `tests/test_mass_reconciliation.py` now
also checks that BPM and total-duration behavior against the fixture rather
than leaving this routine marked exact from its default-duration case.

## Tool limitation and adapter

The dataclass adapter applies to the `export`, `sequencer` and `sstim`
areas, the cache adapter to `bandlimited`, and those for trampolines and
for temporary folders to every area; the other modules define plain
functions or undecorated classes.

`mutmut` 3.7.0 skips decorated classes and property-decorated methods.
Without an adapter, the session file contributes only `_ramp_shape`:
18 mutations, leaving all of the session methods out.

The runner removes each `@dataclass` decorator in the temporary copy,
bare or called, and applies `dataclass(ClassName)` or, for instance,
`dataclass(frozen=True)(ClassName)` immediately after the class instead.
It finds them by parsing the file, which the `sequencer` area needed: the
adapter had named the session's two classes. An area may name several
files, as `sstim` names the three that define its frozen dataclasses.
Both classes are still dataclasses before any code uses them. Mutmut then
visits the ordinary methods. The adapted baseline tests and mutmut's
forced-failure check must pass before mutation results are collected.
No adapter is applied to the distributed package.

mutmut skips decorated functions too, and the one the package caches,
`bandlimited_note`'s `_filtered_table`, had never been mutated. A second
adapter removes its `@lru_cache(maxsize=128)` in the temporary copy and
applies `_filtered_table = lru_cache(maxsize=128)(_filtered_table)` after
it, so it is cached before anything calls it, and mutmut visits its body.
A cache outlives the test that fills it, and each mutant runs in a
process forked from the one that ran the tests unmutated, so the tests
that judge a cached function clear its cache first; the mipmapped
tables' tests do the same for theirs.

A third adapter applies to every area. The package warns through
`music/_warn.py`, which names the first line outside the package, and
the trampoline mutmut puts in front of each function it mutates is a
frame outside the package: under the audit a warning named mutmut's own
file, and the tests of where warnings point failed before the first
mutant ran. In the temporary copy only, the trampolines' file joins the
package among the frames a warning walks past, so those tests judge the
mutants as they judge the package.

A fourth applies to every area too. pytest keeps the temporary folders of
all its runs in one, which every run tidies as it ends, and two that end
together can fail at it, which mutmut counts as a detection. In the
temporary copy only, hooks added to `conftest.py` give each mutant's tests
a folder of their own and remove it as they end.

The `duration` property, `SstimCapability.can_render` and generated
dataclass methods remain outside mutation scope, though normal tests
exercise them. Code outside an area's
selected files is also outside that area. The runner pins the tool version
because its adapter and diff-export API depend on that behavior.
See the [mutmut source](https://github.com/boxed/mutmut) and
[documentation](https://mutmut.readthedocs.io/en/latest/).

## Reproduce

Use a development environment with the package's dev dependencies and
`mutmut==3.7.0`, then run from a Git checkout:

```console
python -m pip install mutmut==3.7.0
python tools/mutation_audit.py --list-areas
python tools/mutation_audit.py --area envelopes --revision HEAD
python tools/mutation_audit.py --area oscillators --revision HEAD
python tools/mutation_audit.py --area stimuli --revision HEAD
python tools/mutation_audit.py --area localization --revision HEAD
python tools/mutation_audit.py --area utils --revision HEAD
python tools/mutation_audit.py --area filters --revision HEAD
python tools/mutation_audit.py --area theory --revision HEAD
python tools/mutation_audit.py --area structures --revision HEAD
python tools/mutation_audit.py --area noises --revision HEAD
python tools/mutation_audit.py --area sequencer --revision HEAD
python tools/mutation_audit.py --area bonds --revision HEAD
python tools/mutation_audit.py --area tables --revision HEAD
python tools/mutation_audit.py --area hrtf --revision HEAD
python tools/mutation_audit.py --area singing --revision HEAD
python tools/mutation_audit.py --area legacy --revision HEAD
python tools/mutation_audit.py --area sstim --revision HEAD --max-children 8
python tools/mutation_audit.py --area bandlimited --revision HEAD --max-children 8
python tools/mutation_audit.py --area foundations --revision HEAD
python tools/mutation_audit.py --area agents --revision HEAD
python tools/mutation_audit.py --area ambience --revision HEAD
python tools/mutation_audit.py --area export --revision ef03962 --max-children 2
```

Omitting `--area` audits `export`, so the command the first audit recorded
still reproduces it. Uncommitted changes are excluded by default. For a
deliberate working-tree run, `--overlay-working-tree` copies the area sources
and selected tests into the revision's temporary archive; the report lists
every overlaid path. The runner leaves the working checkout untouched. It
prints the location of `audit.json`,
`survivors.patch` and mutmut's cache. The JSON records the area, the full
commit, the interpreter, the configuration, the runtime and every mutant's
exit code. The selected tests are in `tools/mutation_audit.py`.

Earlier runtimes, with four workers: 72 seconds for `envelopes`, 210 for
`oscillators`, and 84 for `export` with two. The latest oscillator pass took
582 seconds with two workers, `stimuli` 60 and `localization` 233, and
`theory` 24 to 50 with four, `structures` 172, `noises` 117,
`sequencer` 24, `bonds` 24, `tables` 12, `hrtf` 235, `singing` 55 and
`legacy` 321, and `sstim` 237 to 281 and `bandlimited` 38 to 113 with
eight. For 2.0.0, every area with eight, awake: `tables` 10 seconds,
`theory` 16, `sequencer` 22, `bonds` 23, `foundations` 27, `filters` 51,
`noises` 53, `export` 58, `stimuli` 74, `hrtf` 77, `bandlimited` 78,
`utils` 112, `singing` 146, `localization` 168, `structures` 205,
`envelopes` 217, `oscillators` and `sstim` 243, and `legacy` 335.
On 2026-12-25, with seven, in seconds: `theory` 7, `sequencer` 12, `bonds`
13, `ambience` 16, `foundations` 16, `noises` 45, `filters` 53,
`bandlimited` 54, `export` 56, `agents` 56, `stimuli` 72, `singing` 104,
`utils` 106, `sstim` 111, `hrtf` 116, `localization` 117, `structures`
149, `envelopes` 155, `tables` 158, `oscillators` 169 and `legacy` 174.
None is a candidate for CI at that cost — these are things to run
deliberately, read, and act on.

## `filters` — design, FIR/IIR, loudness, reverb and stretching

Measured 2026-09-25 on Python 3.12.7, macOS, with `mutmut` 3.7.0. The
178-test selection was built from per-test coverage contexts, then extended
with direct oracles for defaults, exact samples, frequency endpoints and
randomized paths. It passed; every source mutant was exercised.

The run covered `HEAD` at `700cc67`, with 17 working-tree paths overlaid:
the five source modules and their selected tests/support files. It took 85
seconds. Once committed, the standard command above reproduces this audit
without the overlay.

### Result

The run detected 505 of 531 mutations. Twenty-six survivors were reviewed;
none were untested, skipped, suspicious, timed out or crashed.

The full suite at this tree passed 4,175 tests. Its nine skipped doctest
items are `PrimaryTables.draw_tables`; the HRTF module examples,
`available_azimuths`, `hrir` and `setup_hrtf`; `singing.bootstrap`'s
`get_engine`, `setup_engine` and `make_test_song`; and `io.play_audio`. Each
is explicitly marked `+SKIP` in its docstring, for table drawing, external
HRTF or singing-engine setup, or audio-device playback. A focused run
confirmed 8 neighboring doctest items pass and all 9 skips come from that
option, not failures or missing-dependency skips.

The audit found several behavioral gaps:

- `louds` extended a shorter input signal with the final envelope gain,
  creating sound beyond the input where its documentation promises silence.
  It now pads with zeros.
- `loud` treated method names by substring and could silently accept an
  unknown method. It now accepts `lin`, `linear`, `exp` and `exponential`
  explicitly and raises `ValueError` for other values.
- `fraction_of`, `reverb` and `stretches` now reject nonpositive sample
  rates. `reverb` also rejects a negative first-phase duration.
- `stretches` now validates mono and two-channel stereo shapes, handles
  duration generators without consuming them during validation, and returns
  a correctly shaped empty result when no durations are requested.

The new exact tests also caught gaps in assertions for the FIR default
Nyquist endpoint, the reverb noise band and random stream, first-phase
incidence boundaries, and no-tail output dtype. A transition test now uses
a non-unit final gain so a wrong continuation formula cannot pass by
coincidence.

### Accepted survivors

IDs are mutmut suffixes for the recorded snapshot and tool version.

| Function | IDs | Why accepted |
|---|---|---|
| `fir` | 5, 7, 10, 12 | Removing either `float64` conversion leaves the other operand promoted to `float64`; the FFT path also yields a `float64` kernel. |
| `iir` | 3, 5, 8, 10, 13, 15 | The casts are redundant for the documented real PCM and coefficient inputs; differences require extended-precision or non-real inputs, for which no precision behavior is specified. |
| `iir` | 22, 28–30 | Error wording changes; invalid empty or zero divisors are still refused. |
| `iir` | 50, 67 | The longer coefficient slice is capped at the coefficient array's length, so both forms include the same terms. |
| `loud`, `louds` | 8; 2 | Replacing the scalar `0` sentinel with scalar `1` still makes `as_sonic_vector` return `None`. |
| `louds` | 33, 41 | On equal lengths the changed comparison only appends zero samples; the result is unchanged. |
| `reverb` | 23, 24 | The final explanatory wording changes; the duration refusal and its tested cause remain. |
| `reverb` | 5 | Both scalar defaults are treated as the same no-signal sentinel. |
| `reverb` | 78, 80 | `as_sonic_vector` and the response already produce `float64`, so the explicit result conversion is redundant. |
| `stretches` | 32 | `False` and `None` are both false in the mono/stereo branch. |

Remeasured 2026-09-30 at `841e809`, after `reverb` began holding its
noise's floor at the Nyquist frequency below 30 Hz, with the two tests of
that added to the selection: 501 of 527. The accepted survivors are
those above; `reverb`'s 78 and 80 are numbered 87 and 89 there.

## `theory` — scales, modes, chords, intervals and the harmonic series

Measured 2026-09-27 on Python 3.12.7, macOS, with `mutmut` 3.7.0. Per-test
coverage contexts over the full suite found that only `test_theory.py`,
`test_theory_properties.py`, four `test_degenerate.py` cases and four
`test_public_api.py` cases reach `music/theory/`; the selection is those,
and `test_theory_audit.py`, 659 tests in all.

The final run covered `HEAD` at `6f44763`, with 8 working-tree paths
overlaid: the three source modules and the selected test files. It took 50
seconds with four workers. Once committed, the standard command above
reproduces it without the overlay.

### Result

The first run detected 192 of 204 mutations. Eleven of the twelve survivors
were tests that did not exist:

- The article's three worked compound intervals, `P11`, `M9` and `m16`,
  and the simple ones read straight from the table left the parser
  unasserted on degrees 6, 7, 8 and 13 and above. Counting octaves from
  `degree + 1` rather than `degree - 1`, or taking the octave's degree 8
  as one octave up, gave `aug6`, `dim7`, `aug8` and `M13` the wrong size
  and passed.
- Nothing classified or named a minor ninth, so treating 13 semitones as
  a compound octave passed in both `consonance` and `interval_names`.
- `interval_between` was never given a frequency below 1 Hz, nor an upper
  frequency of zero with a message to check.
- `invert` was never asked for two octaves, where `12 / octaves` and
  `12 * octaves` part, and three defaults (`invert`'s degree,
  `mode_by_rotation`'s kappa and `harmonic_series`'s count) were run but
  not read.

`test_theory_audit.py` checks every quality with every degree up to three
octaves against an oracle built from the major scale rather than from the
module's table, and names, reads back and classifies every size up to five
octaves. The final run detected 213 of 214; the ten added mutations come
from the fixes below.

Reading the code around the mutants found four defects no mutant could
show, because each is an input the tests never gave:

- `interval_names(16.0)` returned `('M10.0',)`, a name `interval` cannot
  read, and `interval_names(4.5)` returned an empty tuple.
  `consonance(4.7)` truncated to 4 and called it a major third. Both now
  take a whole number of any numeric type and refuse a fraction.
- `interval` stripped whitespace only after looking the name up in the
  table, so `" M3"` was read and `"TT "` refused. It now strips first.
- `interval_between` passed NaN and infinity to `round()`, which failed
  with a message about converting to an integer. They are now refused as
  not positive and finite.
- `invert` read a negative `degree` from the top, as Python indexes,
  where its documentation promised an `IndexError`. That is useful and
  now documented rather than refused.

### Accepted survivor

| Function | IDs | Why accepted |
|---|---|---|
| `interval_names` | 31 | `continue` becomes `break` after the one name without a degree. That is `TT`, the last name of the tritone once `tri` is filtered out, so nothing follows it to skip. |

`interval("dim1")` is -1, as the article's rule gives it, where
`consonance` and `interval_names` refuse a negative interval. It is left as
the rule gives it, and `test_theory_audit.py` records the choice.

## Transition names — four areas re-run, 2026-09-27

`loud`, `fade`, `adsr`, `note_with_glissando` and
`note_with_vibrato_seq_localization` now share one check of their
transition names, `_transition_is_linear` in `utils.py`. The `utils`,
`envelopes`, `filters` and `oscillators` areas each gained
`tests/test_transition_methods.py`, and each was re-run at `bfd443f`, the
commit that made the change. None had a mutant without tests, and no
survivor was in the changed code: `utils` 836 of 930 with 4 hangs, 90
surviving; `envelopes` 528 of 555, 27; `filters` 492 of 518, 26;
`oscillators` 1435 of 1457 with 4 hangs, 18. `envelopes` lost eight
survivors along with the substring branches that held them. The recorded
results above are unchanged: they describe the revisions they name.

## `structures` — permutation families and change ringing

Measured 2026-09-27 on Python 3.12.7, macOS, with `mutmut` 3.7.0. Per-test
coverage contexts found `test_structures.py`, `test_peals_named.py` and 30
tests in seven other files reaching `music/structures/`, four of them
through the legacy `Being`. The selection is those and `test_structures_audit.py`, 256
tests. `symmetry.py` only re-exports, and is not mutated.

The final run covered `HEAD` at `bfd443f`, with 14 working-tree paths
overlaid: the four source modules and the selected test files. It took 172
seconds with four workers. Twenty-one mutants hang a peal that never comes
back to rounds, which the runner counts as detected.

### What reading and probing found

Before the first run, trying the routines on inputs their tests did not
use found five defects:

- `transpose_permutation` rebuilt the permutation as one cycle through
  its moved points in ascending order. That is right for a single swap,
  which is all the 2016 code used it for, and wrong for anything else:
  `(0 2 1)` came back as `(1 2 3)`, the same points cycled the other
  way, and two swaps `(0 1)(2 3)` as the four-cycle `(1 2 3 4)`. It was
  also sized to its highest point, so a shifted swap of four bells could
  not act on a row of four. It now shifts each cycle, keeps the size, and
  refuses a shift below zero. `test_additional.py` had pinned the old
  answer for `(0 2 1)`.
- `PlainChanges` documented a `hunts` argument that it overwrote on its
  first line, as it had since 2016. It now says so and warns when given
  one; laying the hunts out another way could produce a peal that never
  comes round.
- `print_peal` has eight colours and raised `IndexError` at the ninth
  bell. They now repeat.
- `even_odd` read a repeated entry as a cycle, so `[1, 1]` was odd. It
  refuses a sequence that is not a permutation.
- One element failed inside sympy for `InterestingPermutations` and
  `Peals`, and with an `IndexError` looking for a swap in `PlainChanges`;
  a negative `nhunts` with a `KeyError`; an unknown generation method as
  sympy's `NotImplementedError`. Each is now refused by name.

### Result

The first run, with those fixes and their tests in place, detected 546 of
725 mutations and left 179. Fifty-three were `print_peal`: termcolor
draws no colour when the output is not a terminal, so no test had ever
seen one, and even joining the digits with `XXXX` passed. Most of the
rest were the families `InterestingPermutations` builds, which the tests
counted rather than read: the swaps' order, the neighbour swaps, the
groupings by size and by step, the edge and vertex mirrors, the
alternations outside the polygon, and `PlainChanges.peal_sequence`.
`dist` survived `abs(a + b)` for `abs(a - b)`, as every swap it was given
involved bell 0.

`test_structures_audit.py` now describes each family without sympy's
groups: the dihedral group as the polygon's rotations and reflections,
the permutations by how many points they move, each distance as the
shorter way round, parity against sympy at odd sizes as well as even,
and `peal_sequence` as the change that takes each row to the next. It
prints with termcolor's colour forced on and off.

Two more defects came out of those tests:

- Every number of hunts from the saturating one to one fewer than the
  bells rang the same peal, as the warning says, but exactly as many
  hunts as bells passed the check and failed with an `IndexError`. The
  surviving mutant `nhunts >= nelements` was the correct check.
- sympy builds the alternating group of two elements on one point, so
  `InterestingPermutations(2)` counted rounds as an alternation outside
  the dihedral group. The pair is now written out, as the dihedral group
  of two already was.

Three simplifications removed equivalent mutants by saying what the code
meant: `dist` is `min(diff, size - diff)`, which its parity branches
computed; `transpose_permutation` leaves the size to sympy, which grows it
to fit; and attributes set to `None` and always overwritten are class
annotations, as the other families already were.

The final run detected 669 of 684.

On 2026-12-23 `tuning.py`, which tunes a ring of bells, joined the area.
Two of its 33 mutants survived a first run: one refused a tenor of 1,
which a test now gives it, and the other is accepted, above.

### Accepted survivors

| Function | IDs | Why accepted |
|---|---|---|
| `an_eight_and_forty` | 35, 74 | Searching for rounds from the third row rather than the second: the second is one change from rounds, so it is never rounds. |
| `an_eight_and_forty` | 58 | A hunt stopping one place short of the back: the other whole hunt then hunts down from there, and its first change is the swap the first would have made. The 48 rows are identical. |
| `an_eight_and_forty` | 63 | `turn -= 1` alternates the two hunts as `turn += 1` does, modulo 2. |
| `PlainChanges.__init__` | 12 | `stacklevel=3` for 2. Under mutmut's trampoline the extra frame is the caller's, so the warning lands in the test either way; the test checks it is not attributed to `plain_changes.py`. |
| `initialize_hunts` | 11, 12 | `nhunts <= 0` and `< 1` for `< 0`: zero has already been replaced by the saturating count, so for integers the three are one test. |
| `perform_change` | 47, 78, 80, 81, 102 | `domains` is a trace of the change procedure that nothing in the package or its tests reads. |
| `even_odd` | 25, 28, 29 | Counting cycle lengths down, subtracting them, or adding one rather than taking one per cycle changes the total by an even amount, so the parity is the same. |

## `noises` — coloured noise, Gaussian bands and silence

Measured 2026-09-28 on Python 3.12.7, macOS, with `mutmut` 3.7.0. The
selection is `test_noises_audit.py` and the 42 test files and functions
that per-test coverage contexts found reaching `noises.py`: 705 tests, the
reverb, stimulus and article checks among them. The final run covered
`HEAD` at `27bece4` with 16 working-tree paths overlaid, in 117 seconds.

### What probing found

- `noise` rounded its band down at both ends. A `min_freq` between two
  components let in the one below it, and a component exactly at
  `max_freq` was always left out. The band is now every component from
  `min_freq` to `max_freq`, both included; an edge the resolution divides
  exactly is not lost to rounding in the division.
- `noise` drew `length // 2` phases, one too few for an odd length, so
  its highest component, `(N - 1) / 2`, was always silent: a reverb tail
  of odd length lost the top of its band. An odd length now draws one
  more; an even length draws what it did, so a seeded render after one is
  unchanged.
- `noise` returned silence for a band upside down, NaN for a slope of NaN
  or infinity, and divided by zero at a sample rate of zero. It refuses
  each, and a band above the Nyquist frequency, before counting samples,
  so a noise of no samples still says what was wrong with its arguments.
- `gaussian_noise` zeroed its band after mirroring the spectrum, so a
  band reaching past the Nyquist frequency kept mirrored components at
  twice the level of the rest. It now zeroes, then mirrors, and stops at
  the Nyquist frequency. It also scaled its samples onto [-1, 1] before
  a normalization that takes out the mean and divides by the peak, which
  undoes that; the line is gone, and the output is unchanged.
- With both band ends included, `gaussian_noise(std=0)` became a sine at
  the one component its zero-width band held. A width that is not
  positive is now refused by name rather than by the grid.
- `silence(-1)` raised numpy's "negative dimensions"; like `noise` and
  `note`, it now gives no samples.

### A test that depended on the tests before it

The first runs marked three reference-frequency mutants as killed that
the selection passed when run by hand. mutmut runs a mutant's tests
fastest first, and in that order
`test_full_depth_takes_the_noise_envelope_to_silence` failed. It read the
smallest modulated sample, unseeded: the envelope's lowest point times
whatever noise lay under it, above the bound for 46 of 200 random states.
It passed in the suite only because of the state the tests before it
left. It now seeds, and measures the envelope against the same noise
unmodulated.

To look for others, the whole suite ran eight more times with numpy's
generator seeded before each test from its name and a changing base.
That test was the only failure.

### Result

The first run detected 251 of 303 mutations. The survivors were the
random phases, which nothing compared with the draws they came from; the
defaults of both routines and of `silence`; the flatness of the band at
its highest component; the message for an unknown colour; and every
change to `gaussian_noise`'s redundant rescaling. The final run, after
the fixes and `test_noises_audit.py`, detected 280 of 285.

### Accepted survivors

| Function | IDs | Why accepted |
|---|---|---|
| `_band` | 9, 19 | Rounding the edge to ten decimals rather than nine: both absorb the error of the division, which is near 1e-16. |
| `noise` | 125, 151, 163 | Each rescales the frequency the slope is measured from, which multiplies every component by one constant. The normalization takes it out; the article's test divides it out too. Numbered 107, 133 and 145 before the seed. |

Measured again on 2026-10-14, over `180aa8a`, after `noise` took a
`seed`: 298 of 303, in 54 seconds with four workers. Only two tests had
passed a seed, so `test_noises_audit.py` gained three for it: both ends
of the range a generator is seeded with, and NumPy's own integers; the
values outside it, a boolean, a float and a string among them; and a
seeded draw that is the same whatever NumPy's global state, and leaves
it alone, where an unseeded one still draws from it. The seed's 18
mutations are all detected, and the five survivors are the five above.

## `sequencer` — scheduling, rendering and mixing notes

Measured 2026-09-28 on Python 3.12.7, macOS, with `mutmut` 3.7.0. Eleven
tests reached `sequencer.py`; with `test_sequencer_audit.py` the selection
is 39. The module's two dataclasses needed the adapter above. The final
run covered `HEAD` at `27bece4` with 6 working-tree paths overlaid, in
24 seconds.

### What probing found

- A start of NaN or infinity was accepted and failed in `round()` when
  the sequence rendered. It is refused when the note is added.
- `adsr_params` or `spatial` naming `sample_rate` or `sonic_vector`,
  which the sequencer passes itself, failed as a `TypeError` when the
  note rendered. They are refused when it is added.
- A sample rate of zero rendered every note as no samples. It is refused
  when the sequencer is built.
- Writing a sequencer with no notes reached the normalization, which
  blamed a duration computed as zero. It now says there are no notes.

### Result

The first run detected 132 of 176 mutations. The 44 survivors showed that
nothing compared a render with what it is made of: a note's frequency,
duration and rate could be dropped, overlapping notes could replace
rather than add to one another, and a written file could lose its
samples or its rate, and every test still passed. `test_sequencer_audit.py`
checks each note against the routine the sequencer hands it to, sample
for sample, overlapping mono and stereo mixes against their sums, and a
written file against the render. A vibrato test at a depth of 2 missed a
dropped depth, since that is `note_with_vibrato`'s default; it uses 3.

Two simplifications removed the equivalent survivors that were left:
`render` starts from no samples, which the first stereo note makes stereo
as any later one would, rather than choosing a stereo start itself; and
mixing copies the sequence so far into its silence rather than adding it.
The final run detected all 157.

## `bonds`, `tables`, `hrtf` and `singing`

Measured 2026-09-28 on Python 3.12.7, macOS, with `mutmut` 3.7.0, each
over `HEAD` at `c2fd5d1` with its sources and tests overlaid. Each
selection is the tests per-test coverage contexts found reaching it and a
new `test_<area>_audit.py`: 378 tests for `bonds`, 62 for `tables`, 54
for `hrtf` and 86 for `singing`. Running the engine itself, below,
changed `singing`: it was remeasured on 2026-09-29 at `d3acf37`, over 99
tests, detecting 510 of 517, and again on 2026-09-30 at `be262cc`, after
`lang` and `transpose` were checked, detecting 520 of 527. The accepted
survivors are the same seven. The `psola` backend joined the area on
2026-09-30; see below.

### What reading, probing and the survivors found

- `stepped` read its thresholds on every call, so a generator of them
  was read where the last call left off: 220 Hz fell in the first step
  and, a note later, the second. They are read once, when the bond is
  made.
- `Bonds.note` filled an unbound vibrato or tremolo value with a copy of
  the routine's default. It now passes only what is bound, so the
  routine's own default applies. The copies matched; nothing kept them
  matching.
- `PrimaryTables.make_tables` rebuilt the tables at a new size and left
  `size` at the old one, which `draw_tables` sized its axes by.
- `hrir` took a NaN elevation to -40 degrees: NaN compared false with
  every measurement, so the search kept the first. A NaN or infinite
  azimuth failed in `round()`. Both are refused.
- The singing engine's Makefile turns the score into MIDI with
  `abc2midi`, which the requirements check did not ask for: it passed,
  and the build failed inside `make`. It is a requirement now, and the
  install hint names its package, `abcmidi`.
- The note table named MIDI 60 `c`, which `abc2midi` reads as 72, so every
  score was an octave above its `reference`. It now names 60 `C`.

### Running the engine

With `abc2midi`, `sox` and the Perl modules installed on 2026-09-29, the
engine was run end to end for the first time in this work, and it would
not sing until four more things were fixed.

- `ecantorix.pl` loads `MIDI`, `Math::FFT`, `URI::Escape` and
  `Digest::SHA`, and shapes every syllable with `sox`. The requirements
  check now asks for all of them. Its `#!/usr/bin/perl` is the system
  Perl on macOS, not the one the check found, so `sing` runs it with the
  `perl` on PATH.
- The Makefile pipes the script through `tee`, so `make` succeeded when
  the script failed, and `sing` read the missing file as libsndfile's
  "System error", or read an earlier render back as this one's. It now
  removes the old render first and says what the engine printed.
- The engine loads the configuration with Perl's `do "achant.conf"`,
  which since Perl 5.26 no longer looks in the current directory. So
  `lang`, `transpose` and `effect` had never reached it, and it sang
  everything at its own -24: measured, a note of 0 at every
  transposition came out at 64.6 Hz. Running it with the cache on
  `@INC` fixes that. With the table an octave high, every note had been
  sung at `reference + note - 12`; the default is now -12, which keeps
  it there, and `transpose=0` sings middle C at 262.5 Hz.
- The effects load their files from the engine's `examples/`, relative
  to the directory the engine runs in, and `melt` gives espeak a voice
  of its own, for which the Makefile copies espeak's data from a Linux
  path. `sing` now puts both in the cache. `tremolo` and `melt` render in
  stereo, and came back as `(nsamples, 2)`; they are `(2, nsamples)`.

`test_singing_engine.py` sings and measures: middle C and the C above at
`transpose=0`, the default an octave below the score, another language,
and each effect. It skips where the engine is not set up, and it is not
in the mutation selection: four workers rendering in one cache would
overwrite each other's files.
- A duration of 0.5 went into the score as `0.5`, which is not ABC, and
  `make_test_song` used halves and quarters. A number is now written as
  the fraction ABC takes, `/2` for a half; `-n` still means `1/n`.
- `setup_engine` ran `git clone` into a directory holding something else,
  and reported git's exit status. It refuses, and leaves it alone. An
  unknown `effect` is refused before the engine is looked for.

### What the survivors showed unasserted

`bonds` left its messages and three defaults unread, and a render at
another rate unchecked. `tables` left its install message unread.

`hrtf` surviving mutants were half of them invisible on this machine:
macOS's filesystem is case-insensitive, so `FULL` for `full`, `l` for
`L` and `GZIP` for `gzip` found the same files and program. The tests now
record the paths read, the program asked for and the command run, which
holds on any filesystem. The real measurements are installed here, so
`available_azimuths` without its directory read them and still passed;
the test now uses an elevation where the synthetic grid differs. The
download is now checked for its timeout, for staging beside the target,
for decoding gzip's message when it is not UTF-8, and for the `data`
filter refusing a member that climbs out of the staging directory.

`singing` read the note table through `converter`, built when the module
is imported, before mutmut forks for each mutant, so no change to the
table-building code could reach a test. The tests now build the table
afresh, and record what `sing` hands the engine: the files it writes,
the `make` command, the file it reads back and how.

### Accepted survivors

| Function | IDs | Why accepted |
|---|---|---|
| `Bonds.note` | 40, 42 | Dropping the `float64` conversion: every routine it calls already returns `float64`. |
| `Bonds.render` | 14 | `cast`'s type argument, which does nothing at run time. |
| `hrir` | 1, 2 | A default one degree off rounds to the same measurement. |
| `hrir` | 53 | `astype(None)` is `float64`. |
| `setup_hrtf` | 43, 44, 69, 70 | The names of the decompressed archive and the unpacked tree, inside a temporary directory nothing else reads. |
| `_abc_length` | 22, 23 | Limiting the fraction to 1001 rather than 1000, and `<= 0` for `< 0` after zero is refused. |
| `Notes.make_dict` | 29 | The octave with three apostrophes lies above MIDI 96, and is sliced off. |
| `Notes.make_dict` | 46, 49, 57 | `strict` on a zip of two lengths the slice makes equal. |
| `Notes.make_dict` | 8 | `XX` around the names' string: the pattern does not match `X`. |

## `singing` with the `psola` backend

The figures below precede the syllable timing the backend took on
2026-10-06: `_said_for`, `_slowed`, `_nucleus` and `_sung`'s `region`,
which say a syllable slower on a longer note and hold its vowel. They have
regression and signal tests, against stand-ins and the real engines, but
the area has not been re-run since, nor were the comparison tools ever in
it.

Measured 2026-09-30 at `ed193c7`, over 1101 mutations of the four singing
modules, with `test_singing_psola.py` added to the selection. That file
runs the backend against stand-ins for espeak-ng and Parselmouth, so it
covers every line where neither is installed; `test_singing_engine.py`
sings with the real ones and is left out of the selection, where four
workers rendering in one engine cache would overwrite each other.

The first run with the new module left 71 of 1097 alive. Most were in
the length and tempo parsers both backends share, `_note_length` and
`unit_seconds`, which nothing yet read exactly: ABC's slashes that
halve, a bare `Q` against `"beat=count"`, and the refusals, word for
word. The rest were the keyword arguments the backend hands
`subprocess.run`, the trim threshold, two boundaries in `_sung`, and the
backend's own defaults, which `sing` never leaves it to use. The final
run detected 1090 of 1101.

Measured again on 2026-10-01, over `19e5e5f` with two fixes to `_sung`
overlaid, both found by singing longer scores. A syllable said in
50 ms or less, as espeak says French "ques", stopped the backend with
Praat's error. And Praat's overlap-add writes into three times the
length of the sound it is given, so a note longer than that was cut
short: a four-second "laa" was sung for one second, then silence.
The fixes' 36 mutations were all detected, 1126 of 1137 in all, and
the same 11 survive, two of `_sung`'s renumbered.

And again the same day, over `8179776` with the schwa overlaid: a
syllable espeak says without a vowel is handed to either backend as
its phonemes and a schwa, to eCantorix through `$EDIT_SYLLABLES` in
the configuration it runs as Perl, where a test runs the generated
Perl on hostile syllables. Its 110 mutations were all detected, 1236
of 1247 in all, with the same 11 survivors; `psola.sing`'s 88 is now
103. Over `e007b90`, with the natural signs on E and B and the lookup
that leaves a lyric alone when espeak cannot be run, the figures and
the survivors are the same. Over `fc6c4e5`, with psola made the
default, its 5 new mutations were all detected, 1239 of 1252, with the
same survivors. A full test run made while that audit ran failed on
one of eCantorix's renders, and passed alone: a mutant that ignores
the engine directory's override can send the stubbed tests into the
real engine's cache. Sing for real only when no audit is running.

Over `1bd42da`, with eCantorix's effects in the psola backend overlaid,
the first run left 20 alive. Five were tests too weak to tell: no
convolution was cut short of its length or fell on a power of two, so
a transform too short to hold it went unseen; a resampling ratio of a
half gave the stand-in Sound's default rate; a stand-in for the
requirements answered whatever effect it was asked about; and nothing
checked which sound the melt effect hands to PSOLA. The final run
detected 1401 of 1416. Of the new survivors, three only lengthen the
convolution's transform, which leaves a linear convolution as it is,
one moves `_require_flite`'s colon to `_flite_voices`, and one leaves
the tremolo at its default rate, which is the backend's.

Measured again on 2026-10-14, over `9b5200b` with the tests below
overlaid, after everything that went into 1.10.0 since -- a syllable
said slower, its vowel's nucleus held, the vibrato and the accents --
and the lock that keeps eCantorix to one render at a time. The first
run detected 1780 of 1843, one of them a mutant that hung, and left 63
alive, 48 of them new. Twenty-five were tests too weak to tell. Nothing
asked the psola backend to accent by a unit other than a quarter, so
leaving the unit out of its accents went unseen. The nucleus was read
from a level rather than a tone, and on a level, energy read from the
samples themselves, or over two of them, looks the same; nor was it
read from a quiet onset that is voiced, which an energy counted from
anything but nothing makes no level at all. Its threshold was tried
only at a peak of 1, where 70 percent of the peak and 70 percent over
it agree, and it was never reached back to a syllable's first frame,
or across a stretch an odd number of frames long. Slowing was never
checked for the speaker, syllable and voice it asks, nor at exactly 5
percent, nor on a tie, and nothing sang a syllable said in exactly its
note's time. A hold shorter than 10 ms was tried only at the start,
`accents` was never called with its defaults or with a unit that is
none, and a MIDI file removed by its name in capitals, which on macOS
is the same file, went unseen. The final run detected 1805 of 1843.
The 23 new survivors are below, with the 15 accepted before, four of
them renumbered.

Measured again on 2026-11-27, over `7c25e3e` with the working tree's
held syllables committed in a copy: `held_syllables`, `_contour`,
`_glided`, `_said_for`'s `slowed`, `abc_lyric` and `_abc_tempo`, with the
tests below. The first run detected 2037 of 2096 and left 47 alive, ten
of them new, all in what held syllables brought. Four were tests too
weak to tell. The glide's width, which the note before it or after it
can narrow, was tried only at a glide's ends and middle, where any width
gives the same pitch; and a held syllable's notes were counted from its
own start only for one that began the line, where the line's start is
the same. Three were code that could not be wrong: `_contour` handed
`_glided` its notes less the first, which `_glided`, reading only the
steps between them, never needed, and `_said_for`'s `slowed` had a
default nothing used. Both are gone. The final run detected 2052 of
2092, one of them `_at_the_default_rate` 48, which hangs, and the
resampler's ten that crash the interpreter. Its 40 survivors are the 37
accepted before, three of them renumbered, and three new ones, below.
`_trembling` 8, accepted as the tremolo's default rate being the
backend's, is detected, in the run and alone: the tremolo's default is
the package's rate, and a test now sets another and checks that the
psola backend trembles at 44,100 Hz still.

Measured again on 2026-12-22, on Python 3.14.6 with NumPy 2.5.5, after the
refusal that names what is missing took "is" for one part and "are" for
two: the run detected 2054 of 2098, every mutant of the new wording among
them. The 40 survivors are the same, and four more are the resampler's,
which the runs before had counted as detected; no mutant crashed the
interpreter this time. Three hung: `_at_the_default_rate` 48,
`_nucleus_from_frames` 43, and `perform.sing` 42, which fails a test in
four seconds when it is run alone.

Measured again on 2026-12-25, after `setup_engine` learned to bring an
engine to its pinned revision, eCantorix to sing a held syllable in tune,
and the psola backend to lay its pulses on a grid eight times finer: the
first run left three mutants alive in `_bring_to_the_pin` that dropped the
check of its `fetch`, which no test had made fail; one does now. Of the
final run's 46 survivors, 44 are those of 2026-12-22, two of
`psola.sing`'s renumbered, and two are new, below.

| Function | IDs | Why accepted |
|---|---|---|
| `bootstrap._bring_to_the_pin` | 3, 19 | `GIT` for `git` and `head` for `HEAD`: macOS's file system finds either, and Linux's does not. |
| `psola._flite_voices` | 15 | `rpartition(":")` for `partition`: flite's voice line has one colon. |
| `Notes.make_dict` | 8, 29, 46, 49, 57 | As above: the `XX` the pattern ignores, the octave above 96, and `strict` on equal lengths. |
| `psola._fit` | 21 | `endpoint=None` is false, as `False` is. |
| `psola._sung` | 29 | A voiced frame above 1 Hz rather than 0: Praat gives an unvoiced frame 0 and a voiced one at least the 60 Hz floor. |
| `psola._sung` | 34 | Starting an unvoiced syllable's voiced stretch at 1 s: its end, 0, is before its start, so the stretch is not used either way. |
| `psola._convolved` | 6, 11, 12 | A transform longer than the convolution needs: the padding is zeros, and the convolution the same. |
| `psola.sing` | 49 | Note edges left as floats: each is taken `int()` before use. |
| `psola.sing` | 194 | The peak of an empty line taken as 1 rather than 0: nothing divided is nothing. |
| `psola.sing` | 172 | A held syllable handed its note edges one past its last: `_glided` reads none after its last note's end. |
| `perform._at_the_default_rate` | 39, 92 | `axis=-1` left out of the two FFTs, whose default it is. |
| `perform._at_the_default_rate` | 65, 76 | `>=` for `>` and `<=` for `<` between the two rates: where they are equal it has returned already. |
| `perform._meter` | 4 | `rpartition` for `partition`: a meter has one slash, and one with two is refused either way, in the same words. |
| `perform.accents` | 44 | A note's start counted backwards: it falls on a strong beat when the beat's length divides it, which is as true of the start negated. |
| `psola._said_for` | 12 | A syllable said in exactly its note's time handed to `_slowed`, which finds it within 5 percent at once and says nothing more. |
| `psola._nucleus` | 22 | A window of at least two samples rather than one: 20 ms is two samples or more at any rate above 75 Hz. |
| `psola._nucleus` | 31 | The first windows starting a sample later: one sample of 40 ms. |
| `psola._nucleus` | 47 | The energy multiplied by the window's length rather than divided: every whole window is scaled alike, which a threshold that is a fraction of the peak ignores, and the windows cut short are at the syllable's ends. |
| `psola._nucleus_from_frames` | 3, 5 | The arrays taken as given rather than as floats, which Praat's are. |
| `psola._nucleus_from_frames` | 8 | A voiced frame above 1 Hz rather than 0, as for `_sung` above. |
| `psola._nucleus_from_frames` | 20 | An unvoiced frame's level taken as -2 rather than -1: it only has to be below any level. |
| `psola._nucleus_from_frames` | 54 | `>` for `>=` at 30 ms less 1e-12: the tolerance already stands between them. |
| `psola._sung` | 50 | `<=` for `<` between a region's ends, which must also be more than 10 ms apart. |
| `psola._sung` | 109 | `>=` for `>` where a region reaches the syllable's end: at exactly three times the syllable nothing is padded, and the point it adds lies past the end, where the duration tier has nothing left to stretch. |
| `psola._vibrato` | 3, 5 | The times taken as given rather than as floats, which they are. |
| `psola._glided` | 3, 5 | The times taken as given rather than as floats, which they are, as `_vibrato`'s. |
| `psola._warp` | 3, 5 | The duration tier taken as given rather than as floats, which its points are. |
| `psola._warp` | 14, 16 | A grid of 50 or 2002 points rather than 2001: the rate is linear between the tier's points, which the grid holds, so the integral is exact either way, and only its inverse is read more coarsely, inside the tier's millisecond ramps. |
| `psola._warp` | 19 | The tier's points under a second left off the grid: between grid points a 2000th of the syllable apart, the integral moves by a fraction of a millisecond. |
| `psola._warp` | 17, 18, 20 | Points at the syllable's ends, or past them, added to the grid: `np.unique` drops those at its ends, and one past its end only places the last vibrato point past it. |

## `legacy` — the synthesizers, the Being and the demonstration piece

Measured 2026-09-28 on Python 3.12.7, macOS, with `mutmut` 3.7.0, over
`HEAD` at `c2fd5d1` with its five sources and tests overlaid, and again
on 2026-09-29 at `4d54ece`, after the fixes to `stay` and two reference
tables below. The selection is `test_legacy.py`,
`test_remaining_paths.py`, four more tests that reach the legacy
classes, and `test_legacy_audit.py`.

### What reading and probing found

- `V_` passed only the pitch to `note_with_vibrato`: the duration, the
  vibrato and the table were two seconds, 2 Hz, two semitones and a
  triangle whatever it was given, as they have been since 2017. So every
  note `Being.render` played lasted two seconds, whatever `d_` said.
- `CanonicalSynth.render2` took the table's length from `tables.size`,
  2048, rather than from the table it read, so any other table played at
  the wrong rate and read part of itself. It is now `rawRender` with the
  envelope, which it had repeated but for that.
- `adsrSetup` built a stage of one sample by dividing zero by zero.
- The demonstration piece passed `sounduration=` and `tre_freq=`, names a
  rename of `d` to `duration` had made of `sound=` two keywords ago.
  `absorbState` stored both as attributes nothing reads, so the note its
  comment says sounds like the next one was the tremolo envelope alone,
  and its tremolo rates changed nothing.
- `Being`'s `rhythm4` was `[1/4, 1/4, 1/3]` under the comment its three
  siblings share, "repetition of one second". It is four quarters.
- `freq_sym` took `j` notes of each symmetric step `j`, so its whole-tone
  row was two notes and its tritone row six, two and a half octaves. Each
  row is now one octave, `12 // j` notes, the start of the matching
  `freq_sym_` row.
- `notes_diatonic_` summed each rotation of the diatonic steps, which is
  12 every time, so all seven rows of `freq_diatonic` were the same
  octaves of 110 Hz. It is the scale's degrees, and each row one degree
  in every octave.
- `stay(method='straight')` read the first `seqsize` elements of the grid
  from `pointer % seqsize`, not the window at the pointer that
  `method='perm'` reads, and `'perm'` sliced that window without
  wrapping, so near the grid's end it came up short and the permutation
  refused it. Both now read the window at the pointer, wrapping round the
  end as a `'perm-walk'` window does. A test had pinned the old values;
  they were the window at the start of the grid, and it pins the new.

### Result

The first run detected 999 of 1637 mutations, five of them by hanging.
Of the 638 survivors, 549 were content rather than logic, and are below.
The other 89 were values the legacy tests never read: they checked
shapes and that samples were finite. `test_legacy_audit.py` checks
`rawRender` against the article's vibrato and phase equations, each ADSR
stage against the ramp it describes, `_fit` at both ends,
`IteratorSynth`'s cycling, and the walks, stays, defaults and written
file of a `Being`, exactly. The final run, on 2026-09-30 at `be262cc`,
detected 1154 of 1645, five by hanging.

### Accepted survivors

| Function | IDs | Why accepted |
|---|---|---|
| `TestSong2.__init__`, `TestSong2.render` | 444 mutants | The piece: every note, duration, rate and depth in it. A change to one is a different piece rather than a wrong one. The tests check that it renders, writes its files, and that the two notes its comment says sound alike do. |
| `Being.__init__` | 38 mutants | The reference sequences it stores in `resources` and no method reads: the harmonic and subharmonic spectra, the extended symmetric scales and the intensities. The rhythms, the one-octave symmetric scales and the diatonic rows are checked against what their names and comments say; these have nothing to check them against but themselves. |
| `adsrSetup` | 30, 32, 47, 50 | The `float64` of an integer range that is divided into floats anyway. |
| `adsrApply` | 33, 35 | The `float64` of `ones`, which is its default. |
| `adsrApply` | 6 | Compressing the stages when they exactly fill the note: at a ratio of one, `_fit` returns each stage as it is. |
| `_fit` | 1 | Returning the empty stage for a count of zero before `linspace` would: both are empty. |
| `Being.stay` | 24 | Adding one permutation more than it needs: the sequence is cut to `n`. |

The piece and the tables are left unpinned deliberately. Pinning the
piece would pin a performance: any edit to it, and any change in how a
platform rounds a phase, would fail, and nothing it caught would be a
defect. The tables that are pinned are the ones with a statement of
intent to check against, and that is where the three wrong ones were.

## `sstim` — stimuli and sessions as SSTIM descriptions

`music/stimulation/sstim/`, the six files that write the seven stimuli and
sessions of them as SSTIM descriptions, read them back, read descriptions in
SSTIM's terms alone, and render a beat by its named convention. Measured on
2026-10-15, first at 8ff9a90 with the tests the module was written with, and
again with the tests that run led to.

### Result

The first run, at `8ff9a90` with the SSTIM tests the module was written
with, made 3,020 mutants and detected 2,626: 394 survived.
`tests/test_sstim_audit.py` and the changes below brought a run over the
working tree that records them to 2,900 of 3,011, in 251 seconds with
eight workers; a run between the two, before the last of the tests,
detected 2,854 of 3,003. All 111 survivors are reviewed below.

### What it found

- **The form a description is written in was unpinned.** Renaming a node,
  relabelling one, writing the arguments' JSON unsorted or with spaces, or
  binding other prefixes all survived, because the reader rebuilds a
  description with the same writer it compares it against. After any such
  change, every description written before it would have been refused. The
  node names, the signal each rendering renders, each channel's placement,
  the labels, the JSON and the prefixes are now pinned as a format.
- **So was the plan's digest.** Mutants that changed what
  `sha256-music-plan-json-v1` hashes -- the order of its keys, its
  separators, its escaping, the names of its keys, the form of the volume,
  even the N-Triples themselves -- survived, because nothing computed the
  digest but the writer. A test now computes it from the definition the
  SSTIM page gives, which the page now states in full, for a preset IRI
  outside ASCII among others.
- **Bounds were tested on one side.** A carrier of half a hertz, a depth of
  zero, a duty cycle of one, a seed of zero, a noise band from 0 Hz, a
  beat's tones at either edge, the air temperature's limits, fifty phases,
  a phase of no gain, a master volume of zero, an `http` preset, and the
  byte and triple budgets exactly: each was a survivor, and each now has a
  test.
- **A reader could take another resource's statement for its own.** Reading
  a stimulus's regime, signals, channels, generator or parameters, a
  program's ramps or phases, or a plan's creation time, volume or duration
  from any subject rather than the description's own survived, and so did
  finding the description by any statement that names its class. Tests
  now put such statements on another resource -- a preset's own
  `dct:created` among them -- and read the description unchanged.
- **Refusals said what was wrong, not always where.** A test now reads each
  refusal whole, and writing them found two that said less than they
  could: a channel's unrendered terms were reported for "a channel",
  because its placement was read after them, and a number that was not one
  did not say which term held it. Each refusal now names the signal,
  channel or rendering and the term it is about.
- **What was given did not always reach the render.** A duration given for
  a beat described without one survived being dropped on the way to the
  convention's render, and the oversampling factor survived being dropped
  for the default of 4, which was the factor the test asked for.
- **A control that cannot matter was claimed as stated.** For an
  unmodulated noise the reader pinned the modulation's depth to its
  default and filed it among what the description states, so a caller who
  gave a depth was told the description said otherwise. It is now neither
  asked for nor taken as stated.
- **A length came from whichever channel RDFLib listed first.** A
  mutant reading every resource's channels, not the description's own,
  survived because which came first was a matter of iteration order. The
  reader now takes the length from the channel the package always names
  first, `channel-1`, and the comparison checks the others.
- **Labels said less than they could.** The two renderings of a modulated
  noise shared one label, and the modulation, the source tone and the
  motion signals did not give their frequencies. The renderings are now
  labelled by their mechanisms, and those signals by their frequencies.
- **Dead code.** The plan reader turned a `Z` time zone into `+00:00`,
  which RDFLib already does; the term formatter fell back on `repr` for
  objects without `n3`, which nothing passes it; and the Turtle reader
  initialised its text to a value nothing read. Each is gone.

### Accepted survivors

| Function | IDs | Why accepted |
|---|---|---|
| 85 mutants | `_check` (reading) 5; `_differences` 96; `_read` 19; `SstimBeat.render` 3; `_check_plan` 3, 19, 26, 48; `plan_graph` 25, 26; `program_graph` 4, 13, 21, 29, 47, 48, 66, 68, 69; `read_plan` 10, 40, 51, 65, 161; `read_program` 10, 72, 94, 180, 182, 183; `_check` (writing) 17, 18, 20, 36, 37, 39, 40, 58, 72, 99, 100, 101, 102, 139, 140; `checked` 25; `read_stimulus` 10, 21, 22, 23, 47, 52, 57, 71, 94; `_turtle` 13, 33, 34, 38, 39, 45; `check_base` 19, 20, 22, 23, 24; `read_graph` 6, 7, 17, 22, 23; `from_sstim_graph` 18, 19, 20, 39, 40, 41; `render_sstim` 27, 29, 30; `to_sstim_graph` 3, 12, 13, 14, 33 | Refusal wording: `XX` around the text, or its case changed. The refusal still happens; the tests check what is refused, and read whole every message that says where the problem is or what to give. |
| `plan_graph`, `program_graph`, `stimulus_graph` | 61, 63; 85, 87, 127, 129; 26, 28 | `datatype=XSD.integer` dropped from a literal of a Python `int`, which RDFLib types as `xsd:integer` anyway. |
| `_check_node` | 13, 15, 24, 26, 30 | `key=str` dropped from sorting `URIRef`s, which are strings, and `predicates(node, None)` written without its default. |
| `_close`, `_fixed` | 7; 18 | `rel_tol=1e-9` dropped, which is `math.isclose`'s default. |
| `plan_graph`, `read_plan` | 20; 127 | The whole-seconds tolerance of 1e-8 dropped. A session lasts a whole number of samples at a whole rate, so one within 1e-8 of a whole second is exactly whole. |
| `plan_graph` | 76, 95, 112 | The digest's JSON written with `ensure_ascii=None`, which is as false as `False`; its volume formatted `"F"`, which writes a finite decimal as `"f"` does; and encoded as `"UTF-8"`, the codec `"utf-8"` names. |
| `_optional` | 6 | `required=None` for `required=False`. |
| `_differences` | 39 | `span[1]` for `span[0]` in a message about the signal the package expects, which it writes as a point: both ends are the same. |
| `_turtle`, `read_graph` | 41, 43; 11, 13 | A file read in the locale's encoding, which is UTF-8 wherever the audit runs, or as `"UTF-8"`; and Turtle text parsed without naming the format, which RDFLib takes to be Turtle. The code names both. |

## `bandlimited` — static, moving and oversampled band-limited synthesis

`core/synths/bandlimited.py`, `frequency_path.py`, `mipmap.py`,
`oversampling.py` and `polyblep.py`: the prefiltered table for a fixed
pitch, the frequency path summed partial by partial, PolyBLEP's corrected
edges, mipmapped tables, and oversampling around a whole generator. Its
tests were selected from full-suite per-test coverage. Measured on
2026-10-16 at `1d27a71`, and again on 2026-10-19 at `f8bbb1d`, when the
mipmapped tables joined the area and oversampling took a filter of its
own, each time with the tests the modules were written with and with
those the run led to.

### Result

The first run made 619 mutants and detected 459, one by hanging: 159
survived, a quarter, the most of any area. `tests/test_bandlimited_audit.py`
brought a run over the working tree that records it to 558 of 619, in 42
seconds with eight workers; runs between the two detected 548 and 556.

The second measurement's first run made 952 mutants and let 194 through.
105 of them were in the two functions that build the mipmapped tables,
which no test could have caught, for the reason below. With the tests it
led to, and an adapter that reaches `bandlimited_note`'s filtered table for
the first time, the area makes 965 mutants and detects 889, in 75 seconds
with eight workers. All 76 survivors are reviewed below.

### What the first measurement found

- **A spectrum is not a sample, again.** The tests measured these
  oscillators by where their energy fell: off the harmonics, near the
  Nyquist frequency, in a jump. Every Fourier coefficient of the frequency
  path could change its size or its sign, a square or a sawtooth could be
  summed with a triangle's coefficients, partials above the Nyquist
  frequency could come back with a negative weight, and each test still
  passed, since the wrong waveform's spectrum can sit on the right
  harmonics. PolyBLEP's sawtooth could run backwards or be offset, and an
  oscillator that lost its waveform rendered a square for a sawtooth,
  which the sawtooth's spectral test accepts: every partial of a square
  is one of a sawtooth's. Tests now compare the frequency path with each
  waveform's closed form, and with its Fourier series term by term, and
  PolyBLEP with its authors' definition rendered a sample at a time.
- **Oversampling was not compared with its filter.** A Kaiser beta of 9.6
  for 8.6, and the generator called without the arguments passed for it,
  survived, because the comparison was with a reference at a higher rate,
  which both still approached. The render is now compared with SciPy's
  `resample_poly` called directly, and the beta is documented.
- **What precision a render keeps was unasserted.** Converting a
  generator's samples to float64 before filtering them, and a PolyBLEP
  block's frequencies before integrating them, both survived being
  dropped: with a float32 renderer, or float32 frequencies, the result
  moved by 1e-7. Tests render in single precision and compare with
  double.
- **Defaults and bounds.** No default of the four was pinned -- a 221 Hz
  note, 3 seconds, a table of 16,385, a rolloff of a hertz, 257 partials
  and a rate of 44,101 all survived -- and no bound from its own side: a
  rate of one, a pitch of half a hertz or above a third of the rate, a
  transition of one, 1 and 2,048 partials, a table of four, a factor of
  16, the rates 8,000 and 192,000, a duration given rather than a count,
  and the work and frame bounds exactly, at fifty million and at one
  over. The frame bound is reached without rendering fifty million
  frames, by a renderer that stops the test when it is called.
- **PolyBLEP's parameters were undocumented.** `polyblep_frequency_path`,
  `PolyBLEPOscillator` and its `render` now say what they take and give.

### What the second found

- **A cache outlives the test that fills it.** The mipmapped tables are
  built the first time a waveform is asked for, and kept. mutmut runs
  each mutant in a process forked from the one that ran the tests
  unmutated, so every table was built, by the original code, before any
  mutant was switched on, and all 105 mutants of the two functions that
  build them survived. mutmut's record of which tests reach a function
  was cut short the same way: it named only the first test to ask. The
  mipmap's tests now give each test an empty cache. `bandlimited_note`
  keeps its filtered tables with `functools.lru_cache`, a decorator, and
  mutmut 3.7.0 skips decorated functions, so the first measurement never
  mutated that function at all. An adapter now applies the cache after
  the function in the scratch copy, as the dataclass one does, and the
  tests clear it. Of its 38 mutants, two groups survived on tests that
  existed: no test read a table built at a size other than the default,
  so one built at 16,384 entries whatever was asked for passed; and
  nothing checked that the table the cache hands out is read-only.
- **A guard that could never act.** The mipmap's read kept its entry
  below the table's size, in case a phase a hair below one rounded up. It
  cannot: every table's size is a power of two, and multiplying by one is
  exact. The guard's mutant survived because the guard was dead code, and
  it is gone.
- **Slack shelters equivalent mutants.** The tables were written into an
  array allocated to its full length, each from a spectrum as long as
  the table's, with only the first partials set; lengthening or
  shortening either changed nothing. Each table is now built from exactly
  its partials, and the tables are joined, and those mutants are
  detected.
- **The filter's size was unpinned.** The decimation filter designed for
  101 dB rather than 100 survived: a stricter filter passes every test of
  the band. Tests now pin its length, 259, 515 and 2,053 taps at 2x, 4x
  and 16x, which is its cost and how far it reaches into the silence past
  a render.
- **What a new oscillator refuses, and takes.** Its refusals are matched
  by their whole text, not a fragment that a mutated message still
  contains; a pitch below one hertz renders, where a refusal of `f <= 1`
  had passed; and frequencies in single precision are integrated in
  double.

### Accepted survivors

| Function | IDs | Why accepted |
|---|---|---|
| 35 mutants | `bandlimited_note` 12, 21, 27, 37, 45, 50; `bandlimited_frequency_path` 13, 25, 36, 47, 57, 58, 71, 72, 94; `render_oversampled` 11, 22, 30, 38, 54, 57, 58, 59, 60, 83, 84, 86, 87, 91; `PolyBLEPOscillator.__init__` 14, 23, 36; `PolyBLEPOscillator.render` 9, 13, 27 | Refusal wording: `XX` around the text, or its case changed. The refusal still happens, and the tests check what is refused. |
| `bandlimited_note`, `bandlimited_frequency_path`, `render_oversampled`, `PolyBLEPOscillator.render`, `MipmapOscillator.render` | 58, 60; 76, 78, 110, 112, 203; 46, 48, 109, 111; 32, 34, 39, 41; 32, 34, 39, 41 | A dtype of `float64` dropped where NumPy's default, or the data's own, is already `float64`. |
| `_filtered_table` | 25, 37 | `astype(None)` for `astype(float)`, both `float64`; and the table's writeable flag set to `None` rather than `False`, which NumPy reads as false. |
| `render_oversampled` | 64, 66 | The generator's samples left in their own precision. SciPy filters in the precision of the filter's taps, which are `float64`, so a single-precision render is filtered in double either way. |
| `bandlimited_frequency_path` | 128 | A partial beyond the highest below the Nyquist frequency, whose weight is zero at every sample. |
| `bandlimited_frequency_path`, `_coefficient` | 157, 174; 5, 38 | A coefficient divided by `(-1)**n` rather than multiplied by it, which is the same: it is ±1. |
| `bandlimited_frequency_path`, `_coefficient` | 162, 179; 10, 43 | A sign of `(-1)**(k - 1)` for `(-1)**(k + 1)`, of the same parity, and `(-1)**((k - 1) / 2)` for `// 2`, whole for the odd partials it is used for. |
| `bandlimited_frequency_path`, `_filtered_table` | 204; 26 | A partial exactly at the Nyquist frequency kept rather than dropped: from a phase of zero it is `sin(πn)`, silent but for rounding and, in a table, the linear read between entries. |
| `_correction` | 4, 16 | `<=` for `<` at the edge of each correction, where both polynomials are zero. |
| `PolyBLEPOscillator.render`, `MipmapOscillator.render` | 45, 105, 106; 45 | A whole cycle added to the phase, and `- .5` or `+ 1.5` for `+ .5`, modulo one. |
| `MipmapOscillator.render` | 78 | `searchsorted` from the left rather than the right. The two differ only where exactly a table's count of partials fits, and there the right reads the table below at full weight, and the left the same table at full weight from the step below: the crossfade makes them one. |

## `check` — whether a sound file is what was asked for

`music/check.py`, the command `music check` and the code of the
documentation's sound checker. Judged by `tests/test_sound_checker.py`,
which runs each test on the page's code and on the module's, and
`tests/test_check.py`. `tests/test_docs_pages.py` compares the texts of the
two, so it would notice every mutant for the wrong reason, and is left out.

The first run, on 2026-12-31, left 203 of 1,407 alive. The tests written
from them asked for a request that names one ear, an offset that the ears
cancel, a peak at full scale, a set's levels just over and under half a
decibel apart, and a delay of a whole cycle. Two defects came to light
beside them, neither from a mutant but from random sounds whose answers are
known: the delay of an amplitude-modulated tone could be a cycle or more
off, and a steady tone's was not met when it was asked for a cycle away.

The 146 that survive are of these kinds:

- **Limits moved by less than any test's sound comes to them:** `<=` for
  `<`, and a neighbouring number for the bins, shares and levels that tell a
  tone, a modulation, a fade, a silence or a part. What they decide was
  measured on random noises, sweeps, tones and beats, not on one sound at a
  limit.
- **The same result by another way:** a power of 3 for 2 where a peak is
  looked for, twice or three times a loudness that is then divided by
  itself, a conjugate whose size is taken, `- 0.0` for `+ 0.0`, a longer
  transform, a last alignment that finds nothing left to align, and a longer
  middle to try a tone's cycles on, which is only slower.
- **Digits past those that are compared,** in what is rounded.
- **Words and names that mean the same:** an encoding in capitals, a
  character's name in small letters, `ASKED.CSV` on macOS, whose file names
  ignore case, and the name given to a value without one, which is refused
  either way.

## `agents` — the MCP server's tools and measurements

`music/mcp.py`, the server `music-mcp` that 2.3.1 adds: nine tools that
render notes, noise, stimuli, sessions, SSTIM descriptions and
sonifications to files, sing, and measure what an agent cannot hear,
with the levelling, limits and file naming they share. Judged by
`tests/test_mcp.py`. Measured on 2026-12-10 at `dbff530`, first with
the tests the module was written with, then four times over the working
tree as the tests and fixes below were made; and on 2026-12-12 at
`5940e7c`, after the tools learned to refuse a note, a phase or a
stimulus's parameters of the wrong kind.

### Result

The first run made 1,365 mutants and detected 1,073: 292 survived, in
55 seconds with eight workers. The tests and changes below brought a
fifth run over the working tree to 1,320 of 1,348, in 100 seconds; the
second, third and fourth left 42, 31 and 29. Two of the 1,320 ran out
of time rather than failing: each lifts `render_noise`'s limit on a
noise's length, and a test that asks for too long a noise then renders
it. All 28 survivors are reviewed below.

The run on 2026-12-12 detected 1,328 of 1,356, in 60 seconds. The eight
new mutants, all in the refusals, were detected; the 28 that survived
are the same, though `render_notes`' are numbered two higher, after
its refusal. The two that lift `render_noise`'s limit finished this
time, slowly, and failed the test that finds no refusal.

On 2026-12-23 `music/sonify.py`, the command `music-sonify`, joined the
area with its tests, `tests/test_sonify_cli.py`, and `render_noise` had
its `band` to measure. A first run left 98 of 1,599 alive: the 28, and 70
in what was new, 65 of them in the command's `main`, most in the words of
its help. Tests now read the help whole, the defaults, the mapping the
command prints, a column with a blank cell and a heading of two lines, a
band open below, and two bands of one noise. The run after them detected
1,567, in 138 seconds, and left the 28 and four more.

### What it found

- **No test rendered at another rate, or compared a render with what
  it renders.** The tests the module was written with checked that a
  file was written, its length and its level. Each tool's file is now
  compared, at 48 kHz, with the routine it calls called the same way,
  levelled as the tool levels it; a description is rendered and compared
  with the stimulus it describes; and defaults are read off calls that
  leave them out.
- **Nothing read a file's name.** Names are a kind and a digest of the
  request, so the same request reuses its file; a test now names a file
  for each of the seven kinds, and for two requests of each that
  differ.
- **Limits were tested past themselves, not on themselves.** Exactly the
  longest render, the most notes and the extreme rates are now accepted,
  the first value past each refused, and each length refused by its own
  name -- a note's, a phase's, a value's -- where the total would have
  refused it anyway. A description lasting 120 s, longer than SSTIM's
  default budget of samples, is rendered.
- **A sound with an offset was measured as moving.** The strongest
  frequency was read from a Hann-windowed spectrum with the bin at 0 Hz
  zeroed, but the window spreads an offset into the bin beside it, so a
  tone with an offset was named as a hertz. Its loudness, the magnitude
  of its analytic signal, kept the offset, which adds to the tone on one
  half of each cycle and takes from it on the other: a steady 100 Hz
  tone with an offset of a fifth of its amplitude was named as moving at
  100 Hz and falling by a third. Both now take the offset away first.
  The survivors that pointed there were the windowing's and the analytic
  signal's gain at 0 Hz.
- **A peak in the first bin was drawn towards 0 Hz.** The parabola that
  places a peak between bins read the zeroed bin below the first, and
  moved a peak there towards 0 Hz; a peak in the first bin or the last
  is now named at its bin. A test of the second bin keeps the parabola
  honest where it applies.
- **A note at the Nyquist frequency was accepted.** `sonify` refused
  notes above half the rate, but one at it renders as silence. It is
  refused too.
- **Measurement edges were unasserted.** The lowest and highest rates a
  movement is named at, the two cycles it needs, the twentieth of the
  loudness below which nothing is named, a modulation's depth against
  the percentiles that define it, a carrier at 16 kHz, a quiet tone, and
  beats whose lower tone lies in the bin a third of the way to the
  Nyquist frequency each have a test.
- **What the server says of itself was unread.** Its name, title,
  version, site and instructions, each tool's description, read whole,
  and its hints, the command line's `--version` with and without
  arguments, and its `--help`, now each have a test, and so does each
  refusal's message.
- **Code nothing needed.** A request was written to JSON with a
  fallback to `str` for values JSON cannot hold, which an agent cannot
  send; a description was serialized naming Turtle, RDFLib's default; a
  file was read with `always_2d`, which the measure's own `atleast_2d`
  makes redundant; each tool was named as its method, which the wrapper
  already keeps; and the command line was given `sys.argv`, which
  `argparse` reads by itself. Each is gone.

### Accepted survivors

| Function | IDs | Why accepted |
|---|---|---|
| `_envelope` | 5, 7, 8 | The analytic signal's doubled bins starting at 2 rather than 1, or ending one lower or higher. Bin 1 is one cycle over the whole sound, below anything named; the bins at the top are at or just below the Nyquist frequency, where a sound meant to be heard holds nothing, and one past is the Nyquist bin, which the next line sets. |
| `_envelope` | 10 | The doubled bins tripled, which, with the offset taken away, scales the loudness by 3/2: its depth, its rate and the threshold are all ratios of it. |
| `_envelope` | 11, 12, 13, 14, 18 | The gain at the Nyquist bin, set for no length, for the wrong one, or as 2: only a component at the Nyquist frequency, or at the bin just below, is weighed otherwise. |
| `_envelope` | 52 | The loudness's mean added to it rather than taken away before its spectrum. Under a Hann window a constant falls in the bins at 0 Hz and beside it, and the movement is sought from two cycles over the sound's length up. |
| `_envelope` | 87 | `<=` for `<` at the twentieth of the loudness, which a measured spectrum meets exactly only by rounding. |
| `_strongest` | 24 | `- 1e-300` for `+ 1e-300` in the guard that keeps a logarithm off zero: no bin beside a peak of a windowed spectrum is so small. |
| `level`, `measure` | 3, 5; 4, 6 | A dtype of `float64` dropped where the data's own is `float64`: every render the tools level is, and SoundFile reads as `float64`. |
| `Tools._written` | 30, 34, 37 | A WAV written with no subtype, or `"pcm_16"`: 16-bit PCM is SoundFile's default for WAV, and it reads the name in either case. |
| `sonify.main` | 63, 89, 100, 113 | `default=None` dropped from an option, which is `argparse`'s default. |
| `Tools.render_noise`, `Tools.render_notes`, `Tools.sonify` | 58, 59, 64; 179, 180, 182, 185; 170, 185 | An envelope's `attack_ms=20` or `release_ms=50` dropped, which are `adsr`'s defaults; and its `decay_ms` dropped or made 1, which changes nothing at a sustain of 0 dB: the decay falls from full level to full level. |

**Expand to another bounded area when changing it.** All twenty-one areas
now have reviewed survivors. Pick later areas by measuring which tests
reach their modules with per-test coverage contexts, then add a separate
entry to `AREAS` rather than widening an existing area. These bounded
measurements are not a whole-package mutation score.

What the areas have taught, worth carrying:

- **An absent argument cannot be mutated.** No edit to `cross_fade` could
  expose a `sample_rate` that was never passed to `mix_with_offset`, nor
  to `trill` one that was never passed to `adsr`; both came out of
  reading the code around the mutants. A score measures the tests that
  exist against the code that exists.
- **Sort survivors by what they change, not where they are.** The last
  42 were grouped by function, and the grouping said little: most were
  refusal text and defaults, and the pitch-curve ones sat in routines
  listed as small.
- **A branch can run on every test and still be unasserted.** The
  defects found so far sat inside branches with full line *and* branch
  coverage, under arithmetic that nothing measured. That is the shape to
  look for.
- **A spectrum is not a sample.** The stimulus tests measured where a
  modulation's energy sat and nothing about its shape, so every edit
  that kept the rate survived. A constant or ramp table reads the
  envelope or the phase directly.
- **An apparent equivalent deserves an experiment.** Two `float64`
  conversions in `spatial_motion` looked redundant; one line of other
  input types showed they were not.
- **A finite domain can be enumerated.** The interval notation has seven
  qualities and a handful of degrees per octave. The article's examples
  sampled three of them and happened to miss every degree where a wrong
  octave count differs; checking all 154 against an independent oracle
  takes a fraction of a second.
- **A survivor can be the fix.** `nhunts >= nelements` survived because
  no test tried as many hunts as bells, and that was the check the code
  needed: the original let them through to an `IndexError`. Try the
  mutant's boundary before calling it equivalent.
- **Output that depends on the terminal must be forced.** termcolor drew
  no colour under pytest, so fifty-three edits to `print_peal` changed
  nothing any test could see.
- **A kill can be a flake.** mutmut reorders tests, so an unseeded test
  that passes in the suite's order can fail in another and kill a mutant
  that changes nothing. When a result is surprising, run the selection by
  hand, in mutmut's order.
- **Compare with what the result is made of.** The sequencer delegates
  every note to another routine, so the test of a render is that routine
  called the same way, not a length or a peak.
- **A case-insensitive filesystem hides path mutants.** On macOS `FULL`
  finds `full`. Record the path a routine uses rather than whether it
  found something.
- **Work done at import is out of mutmut's reach.** A table built when
  the module loads is built before the fork, with the original code.
- **So is work a cache kept.** A table built on first use and kept is
  built by the first test to ask, in the unmutated run, and every
  mutant's process inherits it: the builder's mutants survive, and
  mutmut's record of which tests reach the builder names only that first
  test. Clear the cache in each test that judges what it holds.
- **Slack shelters equivalent mutants.** An array allocated longer than
  it needs, or a spectrum longer than the partials it holds, lets a
  mutant lengthen or shorten it to no effect. Building exactly what is
  used leaves such an edit nowhere to hide.
- **A round trip checks a writer against itself.** The SSTIM reader
  rebuilt each description with the writer it compared it to, so
  renaming a node or reordering the digest's JSON passed every test while
  leaving every earlier description unreadable. A format has to be
  tested against a fixed copy of itself, or a second computation from its
  definition.
- **A test can pass for a reason other than its own.** The whole-seconds
  test refused a plan one sample past 7,200 s, which the range check
  refuses first, with the same message, so the mutant it was written for
  survived. Put the case where only the check under test can refuse it.
- **Give a measurement what it would misread.** The MCP server's
  measures were tested on clean tones, and named a tone with an offset
  as a hertz and as moving at its own frequency. The survivors in the
  window and in the analytic signal's gain at 0 Hz were where to look;
  an offset was the input that showed it.
- **Where a routine takes several, give it several that differ.** Every
  test of a line of notes gave it waveform tables of one length, so nothing
  showed that it read them all at the first one's.
- **Read the errors, not only the counts.** The seven detections that were
  pytest's own had printed their tracebacks in every run's log. A detection
  looks like good news, so nobody had asked what it was made of.

Keep the sample-based assertions when refactoring these paths. Resolve the
property/decorator coverage limitation before interpreting any future
whole-package score.
