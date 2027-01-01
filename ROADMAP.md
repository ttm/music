# Repository findings and roadmap

What is open comes first, in order of priority, as of 2026-12-26. The
rest is the record, in the order it happened, of what each review and
release since 1.8.1 found and did. A section of the record says what was
so when it was written, and only the list below says what is still open.

## Open tasks

### For the ear

1. **Run the listening tests**
   ([#125](https://github.com/ttm/music/issues/125)). The tools prepare
   blinded pairs and a blank form. No claim about what a listener hears
   rests on them yet, and no default changes until one does. Nobody has
   listened, either, to how `sing` holds a syllable over several notes,
   which was chosen from measurements on 2026-11-27, nor to its pulses
   laid down finer, on 2026-12-25, which leave less under a held note that
   is none of its harmonics.

### Features, by the next real use

2. **Waveform tables from SoundFonts**
   ([#3](https://github.com/ttm/music/issues/3)). A recording gives one
   since 2026-12-25, through `waveform_from_recording`; reading `.sf2`
   files, whose samples are already cut at their loops, is what is left.
3. **Singing that asks espeak-ng only for the phonemes**
   ([#5](https://github.com/ttm/music/issues/5)): vowels from their
   spectra, beside the speech engine rather than instead of it, since
   consonants are where it would be weak. Smaller, on the way: a
   pitch-synchronous overlap-add in NumPy, which would remove
   praat-parselmouth, a compiled dependency. Worth it only if it sounds
   as good.
4. **Counterpoint, harmonic expansion and modulation,** which the
   companion paper describes and `music.theory` does not have. No issue
   asks for them yet.
5. **A head-related transfer function the package computes,** for the
   directions nobody measured.

### Waiting on others

- **What SSTIM has no terms for**
  ([#117](https://github.com/ttm/music/issues/117)): a modulation's depth,
  a deviation, a ramp, a seed, a geometry, how a session's segments join.
  They are proposed in
  [w3c-cg/sstim#7](https://github.com/w3c-cg/sstim/issues/7), and until
  then a description from elsewhere has to be given them. Also in #117: a
  reference shared between engines for phase, amplitude, random streams
  and localization; records of what was delivered, which only a real
  session can give; and isolation for reading untrusted Turtle.
- **eCantorix's fixes upstream,** in
  [divVerent/ecantorix#11](https://github.com/divVerent/ecantorix/pull/11)
  since 2026-09-30, and since 2026-12-26 in
  [#12](https://github.com/divVerent/ecantorix/pull/12), the notes a
  syllable is held over, and
  [#13](https://github.com/divVerent/ecantorix/pull/13), abc2midi's labels.
- **conda-forge,** in
  [staged-recipes#36109](https://github.com/conda-forge/staged-recipes/pull/36109),
  under the name `music-synthesis` since 2026-12-26. bioconda has a `music`,
  which is another program, and nobody answered whether both could have the
  name.
- **The article's errata,** in
  [ttm/mass#3](https://github.com/ttm/mass/pull/3) since 2026-12-25: those
  `DISCREPANCIES.md` recorded in the article itself, for its author to
  read. Two more are only the author's to settle, since the article and its
  code differ: the sign of `eq:square`, and whether the release of
  `eq:adsr` ends at its floor or at the sustain's share of it.
- **The open calls** ([#135](https://github.com/ttm/music/issues/135)): a
  published stimulus reproduced, a pitch tracker tested, a piece made.

### Smaller

- **An article describing the package,** as a companion to the MASS one.

### Left as they are, with reasons

What the audits found and did not change is
[below](#open-after-the-september-2026-audits): among it the edge of the
grid `Being` walks, `interval("dim1")`, and the `hunts` that
`PlainChanges` does not read.

## State at review, 2026-09-15

Reviewed against `7a8f07e` and the published `music` 1.8.0. This records
the review baseline; implementation and validation progress for the
correctness patch is recorded below.

The working tree was clean and matched GitHub's `master`. The 1.8.0 wheel
and source distribution matched PyPI's hashes. Latest CI and docs builds
passed. Local verification found 3,403 passing tests and nine skips, 100%
line and branch coverage, clean Ruff and mypy results, a successful Sphinx
build with warnings treated as errors, and 13 passing examples with the
external singing-engine example skipped.

The package has substantial tests against equations, spectra, musical
properties and recorded MASS outputs. The findings below are parameter
combinations those tests did not adequately check.

## Correctness patch for 1.8.1

### Stereo normalization outside full scale

`normalize_stereo([[0, 1], [1, 2]], remove_bias=False)` returned
`[[-1, 1], [1, 3]]`, violating its documented `[-1, 1]` range. The shared
normalization used a global minimum but an individual channel's range.
`write_wav_stereo` then clipped the second channel and lost its dynamics.
Default mean-removing normalization was unaffected.

The patch fixes the shared affine scale and tests differently offset
channels, their relative excursions, and exported samples.

### File-export fades calculated at the wrong sample rate

Both WAV writers omitted `sample_rate` when applying ADSR. A 100 ms fade
on an 8 kHz file reached full level at 551 ms; at 48 kHz fades were about
8% short. `write_audio` and FLAC inherited the same behavior. Disabled
fades and the default 44.1 kHz rate were unaffected.

The patch forwards the output rate and checks actual file timing at
8, 44.1, 48 and 96 kHz, for mono and stereo. It also fixes a related input:
`fades=np.array([10, 30])` raised an ambiguous-truth-value error before
reaching the helper that already accepts arrays.

### Session ramps mishandling short phases

Two 100 ms callable phases with a one-second interior ramp raised a NumPy
broadcasting error. Three constant phases of 1, 0.1 and 1 seconds with
one-second interior ramps overshot to 1.9 with linear crossfades. A single
100 ms phase with one-second opening and closing ramps silently lost its
closing fade and ended near full scale.

The patch resolves oversized and competing ramps before placing phases.
Tests cover ordinary layouts and callable session duration, both curve
shapes, endpoint fades, short middle phases, and arrays.

### Patch status

- Implementation completed in commit `896b493` on 2026-09-16. Regression
  tests first reproduced 22 normalization/export failures and 31 session
  failures against the original code.
- Shared stereo normalization now uses the combined range; file writers
  forward the output sample rate and accept NumPy fade pairs.
- Session ramps are shortened before placement, sharing one effective
  length between neighbors. Competing ramps retain both ends when there
  are samples for them; one- or two-sample phases with both outer fades
  render silence.
  Callable phases that round to zero samples are not invoked, avoiding
  the synthesis API's zero-count default-duration convention.
- Independent review probed mixed array/callable and mono/stereo layouts,
  checked matching transitions and output duration, and compared ordinary
  layouts with the previous implementation. It also found an unbalanced
  outer-ramp case, now covered by a regression test.
- Validation completed: **3,488 passed, 9 doctest items skipped by explicit
  `+SKIP` directives**, with **100% line and branch coverage** (2,807
  statements and 866 branches). Ruff and mypy
  pass; Sphinx passes with warnings treated as errors; 13 examples pass
  and the external singing-engine example skips. Assessment figures have
  been remeasured.
- The built source distribution passes all 3,488 tests from its unpacked
  contents. The wheel passes `twine check` and, installed in a temporary
  directory outside the checkout, reproduces the corrected normalization,
  fade timing and short-phase session behavior.
- These figures describe the correctness checkpoint before the mutation
  audit's additional tests. The current figures are in `ASSESSMENT.md`.
  Version 1.8.1 carries the patch and the strengthened tests; publishing,
  tagging and updating its archival citation follow `RELEASING.md`.

### Release verification

Version 1.8.1 was published on 2026-09-16:
[PyPI](https://pypi.org/project/music/1.8.1/),
[GitHub](https://github.com/ttm/music/releases/tag/v1.8.1),
[archival DOI](https://doi.org/10.5281/zenodo.22802569).
The complete release gate passed, including 3,556 passing tests and nine
skips, 100% line and branch coverage, and the unpacked sdist's tests.
An installed wheel outside the checkout reproduced all three fixes.
Both uploaded artifact hashes match the local builds. GitHub CI and docs
passed for the tagged commit, including Python 3.10–3.14 and minimum
dependency versions.

**Completed: Zenodo metadata sync, 2026-09-17.** The API recovered after
the prior day's repeated HTTP 504 responses. The published record now has
19 controlled subjects, 45 keywords, the current abstract and the 1.8.1
release notes, verified through Zenodo's DataCite export. The citation
already names the new archive; the package, Git tag and DOI are unchanged.

## Completed: measure whether the tests detect wrong answers

The first mutation audit, the `export` area, covers normalization, export
and session envelopes. It added 68 test cases and strengthened existing assertions;
the final selected tests detect 698 of 767 mutations, up from 617.
The 69 survivors were reviewed and accepted with reasons. No additional
production defect was found. [MUTATION_AUDIT.md](MUTATION_AUDIT.md) records
the reproduction command, tool limitation, runtime and survivor IDs.

## Completed: automate the remaining release checks

The release gate now runs examples, strict article coverage, live MASS
reconciliation and strict vocabulary verification. It validates the
selected reference path and shows the scientific and vocabulary reports,
including known exceptions. Missing resources and unexpected verification
gaps fail; they are not silently skipped.

Every release build now checks the installed wheel outside the checkout,
including package and metadata origins, version, typing marker and audio
samples. CI uses the same checker. `release.py verify` runs the gate and
build checks during development without requiring an unpublished version.
[RELEASING.md](RELEASING.md) documents dependencies, external resources,
the two known vocabulary exceptions and the broad `--skip-gate` bypass.

Validated on 2026-09-17 with
`python tools/release.py verify --mass ../mass`: 3,613 tests passed and
nine skipped with 100% line and branch coverage; docs, examples,
assessment figures, sdist tests and installed-wheel checks passed. The
external checks reproduced 46/47 labelled equations (all 46 testable),
26 exact/5 divergent/4 broken-reference routines, and 17 confirmed
subjects with the two declared exceptions. The new failure-path and
wheel-isolation regressions account for 57 additional test cases.

## Completed: the envelope mutation audit, and the three defects it found

Reviewed 2026-09-20. `tools/mutation_audit.py` now takes an `--area`, and
the second area covers the note-level amplitude envelopes: `am`, `tremolo`,
`tremolos`, `adsr`, `adsr_vibrato`, `adsr_stereo`, `fade` and `cross_fade`.
The test selection was chosen by measuring which tests reach those modules
(`pytest --cov-context=test`, then a query over the coverage database)
rather than by guessing, and covers every line and branch of all three
files, so no mutant went unreached.

The first run killed 439 of 550 mutants. `adsr_vibrato` killed **none** of
its three: its whole body could be replaced by `adsr(**adsr_dict)`,
dropping the note it exists to render, and the suite stayed green. Unlike
the first audit, this one found production defects.

### Three corrections

- **A distorted tremolo was not a real number.** `tremolo` raised the
  signed oscillation straight to `alpha`, so a fractional index returned
  NaN for half of every envelope — behind a NumPy warning, which
  `tests/test_degenerate.py` names as the one thing no routine here may
  return — and an even index rectified the pattern into one that could
  only boost. The index now applies to the magnitude with the sign kept:
  `alpha=1` is bit-identical, taking the branch the correction did not
  touch, so the `T` and `T_` rows of `RECONCILIATION.md` stay
  sample-exact; a whole odd `alpha` agrees to within the last bit. The article gives
  the tremolo no `alpha` at all; `DISCREPANCIES.md` records that.
- **`adsr` never reached zero.** `to_zero` is a duration in milliseconds
  and reached `fade` as a bare ratio where `fade` reads a percentage, a
  hundred times too small: below about 2.3 ms at 44.1 kHz it rounded to no
  samples, so `adsr(to_zero=1)` was byte-identical to `adsr(to_zero=0)`.
  The reference carries the same line, so `AD` and `ADS` are now divergent
  rows of `RECONCILIATION.md` with a stated reason rather than exact ones,
  and `trill` carries the correction through the notes it shapes. The
  register is 24 sample-exact, 7 divergent, 4 where the reference does not
  run.
- **`cross_fade` placed the overlap at the wrong rate**, cutting the fades
  at `sample_rate` while `mix_with_offset` used its own default of
  44.1 kHz, so at any other rate the two sounds met at full level: a
  steady 3 and a steady 5 crossfaded at 8 kHz summed to 8. The same defect
  the 1.8.1 export fades had. No mutant found this one — an argument that
  is absent cannot be mutated — it came out of writing the tests that kill
  the mutants around it. A zero or oversized `duration` also reached NumPy
  as a broadcast failure; both now raise `ValueError` naming the duration.

### Validation

3,663 tests pass with nine skips and 100% line and branch coverage (2,813
statements, 870 branches). Ruff and mypy are clean. The final audit detects
535 of 570 mutations; all 35 survivors were reviewed and accepted, and none
changes what a supported call returns: 23 are equivalent substitutions, 4 a
boundary that cannot bind, 4 an argument the callee does not read, and 4
diagnostic wording. Nothing timed out, was skipped or went untested.
[MUTATION_AUDIT.md](MUTATION_AUDIT.md) records both areas, the survivor
IDs and the reproduction commands.

## Completed: the oscillator vibratos, and the four defects they hid

Reviewed 2026-09-21. The third area, `oscillators`, mutates
`music/core/synths/notes.py`: 1,396 mutations judged by 29 test files that
between them cover every line and branch of it.

**The vibratos are done; the rest of the area is not.** Two passes: the
first went after the defect the envelope area pointed at, the second closed
every routine that carries a vibrato. Those passes left 22 survivors across
the five unlocalized vibrato routines, and three further defects came out.
At that checkpoint, 154 survivors remained unread, 80 of them in
`note_with_vibrato_seq_localization`. The subsequent localization pass is
recorded below; the oscillator area as a whole remains open.

### The defect

The signed `** alpha` corrected in the tremolo also sat in the vibrato of
`note_with_vibrato`, `note_with_two_vibratos`,
`note_with_glissando_vibrato`, `note_with_two_vibratos_glissando` and
`note_with_vibrato_seq_localization`. There the distorted quantity is a
*frequency*, so the NaN did not stay visible: it reached the accumulated
phase and then an `int64` cast, which turns NaN into `INT64_MIN`, and
modulo the table length that is one fixed index.
`note_with_vibrato(duration=0.2, vibrato_freq=5, alpha=0.5)` rendered
4,411 samples of a note and then 4,409 samples of constant −1.0 —
full-scale DC. Every sample finite and inside full scale, so nothing
checking for NaN, finiteness or clipping could see it.

Thirteen mutants of `note_with_vibrato` survived the first run, seven of
them arithmetic edits to the one line that computes the distorted
frequency, and one that swapped the branch with its own `else`. The branch
ran under every test; nothing measured the pitch it produced.

This is the defect `_require_a_ratio` already names for the *glissando*
endpoints — the guard written for the first did not reach the second. The
five glissando uses of `alpha` are unaffected: those raise the article's
own non-negative ramp.

### Three more, from the second pass

- **A sixth routine carried the same signed power.**
  `note_with_vibratos_glissandos` raises its vibrato on a line whose `**`
  ends one line and whose index begins the next, so the text search that
  found the other five could not see it and the first pass recorded five
  where there were six. The list is now from an AST walk over every `Pow`
  node whose exponent names an index; none is left.
- **The second vibrato read the first one's waveform table.** In
  `note_with_two_vibratos` and `note_with_two_vibratos_glissando`, `tabv2`
  and `sec_vibrato_waveform_table` were accepted, documented and used only
  for their length, so a square second vibrato under a sine first one gave
  back two sines; two tables of different lengths raised `IndexError`. The
  reference has the same line, and both reconciliation cases pass the same
  table twice, so `VV` and `PVV` stay sample-exact.
- **A glissando sweeps frequencies below one hertz.** Nothing swept from
  or to a frequency in (0, 1], so `_require_a_ratio`'s "positive" guard
  could have read `> 1` at either end.

Neither of the first two was found by a mutant. One was a name rather than
an operator; the other sat among survivors that read like the rest of the
distorted-path block. Both came out of writing the tests that kill the
mutants around them, as the `cross_fade` sample rate did.

### The correction

One shared `music.utils._signed_power`, used at all seven vibrato sites and
by the tremolo. It returns an index of exactly 1 untouched rather than
computing `x ** 1`, so every undistorted render — which is every case in
`RECONCILIATION.md` — is bit for bit what it was, with no dependence on how
a NumPy build rounds `power`.

### Validation

3,715 tests pass with nine skips and 100% line and branch coverage. Ruff
and mypy are clean. The area now detects 1,248 of 1,402 mutations, up from
1,124 of 1,375; `note_with_vibrato` and `note_with_two_vibratos` are closed
completely, and the glissando forms hold two survivors each. Four
mutants time out rather than answering, in both runs: `trill` accumulates
samples in a `while` loop and those four make it run forever. They are
counted as detected, and the runner no longer calls a run containing them
incomplete.

The test that closed `note_with_vibrato` is the one the defect could not
have survived: a square vibrato table holds each extreme for half a cycle,
so the note is two steady tones, and the frequency of each is *measured*
from its zero crossings and matched against `freq · 2^(±(dev/12)^α)`.

## Completed: sequential localization, 2026-09-23

The bounded pass through `note_with_vibrato_seq_localization` reviewed its
80 survivors. Tests now measure rendered pitch, waveform changes, Doppler
shift, geometric gain and interaural delay, including short and fractional
segments. The pass corrected inconsistent vibrato sample counts, a
one-sample glide that corrupted the remaining phase, and a finished path
that held gain just before its destination. It also added clear refusals
for invalid pitch endpoints and unrenderable movement durations, and made
documented array-like waveform tables work.

The routine now detects **521 of 523 mutations**. The two accepted
survivors change diagnostic decoration or choose an equivalent padding
branch at zero interaural delay. The full oscillator area detects
**1,350 of 1,426**, including the same four known `trill` timeouts.
`MUTATION_AUDIT.md` records the exact snapshot and survivor IDs.

The reference fixture is unchanged. `D_` now explicitly accounts for the
four surplus samples the reference creates and for its pre-destination
tail gain; the existing phase-comparison bound remains intact.

Validation: **3,801 passed, nine skipped**, with 100% line and branch
coverage. Ruff, mypy, strict Sphinx, all 13 runnable examples and the
installed-wheel checks pass. Live MASS reconciliation remains 24 exact,
seven explained divergences and four broken reference routines. The
assessment figures and changelog are current; these are unreleased changes.

## Completed: the unlocalized sequence and Doppler oscillator

Reviewed 2026-09-23, following the localization checkpoint in `c01827f`.
The next two targets were the 18 survivors in
`note_with_vibratos_glissandos` and the 14 in `note_with_doppler`.

Twelve new sequence regression cases failed against the old source. The
routine now floors vibrato durations to whole samples, renders one-sample
glides without corrupting subsequent phase, rejects nonpositive pitch
endpoints, and accepts nested list/tuple tables while preserving existing
array dtypes. The independent tests measure curved glides, multiple
vibratos, changing timbres and the state held after each sequence ends.

The Doppler pass found no production defect. It now measures each ear's
radial frequency and inverse-distance gain, temperature effects, initial
delay, diagonal motion and whole-waveform symmetries, including empty and
single-sample renders. Its docstring explicitly accounts for the initial
stereo delay padding in the returned sample count.

The `PV_` MASS fixture remains unchanged; its comparison accounts for the
four removed fractional-duration samples while checking the complete
original waveform and a separate render with the old vibrato counts.
Live reconciliation is now **23 exact, eight explained divergences and
four broken reference routines**.

The unlocalized sequence detects **151 of 151 mutants**. Doppler detects
**181 of 182**, with one equivalent centered-source delay branch accepted.
`MUTATION_AUDIT.md` records the numerical checks and accepted survivor.

Validation: **3,862 passed, nine skipped**, with **100% line and branch
coverage** (2,822 statements and 872 branches). Ruff, mypy, strict Sphinx,
all 13 runnable examples, strict article coverage and installed-wheel
checks pass. Independent review found no remaining issue.

## Completed: the remaining oscillator routines

Reviewed 2026-09-23. The last 42 oscillator survivors were 17 refusal-text
edits, 14 changed defaults, four equivalents and seven unasserted
behaviors. Seventeen regression cases failed against the old source:

- `trill` passed its sample rate to `note` but not to `adsr`, so at 8 kHz
  every attack, decay and release lasted 5.5 times as long.
- A one-sample glissando divided zero by zero in three routines, reading
  an arbitrary table entry. It now sounds the starting frequency.
- An exponential path refused a coordinate held at zero, such as a source
  straight ahead. It now holds any coordinate that does not change.

New tests measure short glissando endpoints, trills at 8 kHz and at one
note a second or fewer, single zero path endpoints, which refusals
suggest `method="lin"`, and the remaining routines' declared defaults.

The area now detects **1,442 of 1,460 mutations**. All 18 survivors are
accepted as refusal text or equivalent; `MUTATION_AUDIT.md` lists them.
The MASS reconciliation fixtures are unaffected, and `DISCREPANCIES.md`
records the three edge cases where the package now departs from the
reference.

## Completed: the stimulus generators

Reviewed 2026-09-23, as the fourth mutation area, `stimuli`. The first run
left **75 of 404** mutations alive: the module was tested for its shapes
and spectra, not its samples. The amplitude envelope, the orbit's
trajectory, the isochronic ramp, the sign of a frequency sweep and every
carrier's sample rate went unmeasured.

Ten regression cases failed against the old source:

- `isochronic_tones` raised `ZeroDivisionError` at a zero rate with a
  ramp, and ran backwards at a negative one. It now requires a positive
  `pulse_rate`.
- `amplitude_modulation` and `frequency_modulation` treated a zero rate
  as their modulator held at its first entry, halving the carrier or
  shifting its pitch. Zero now leaves the carrier alone, as
  `modulated_noise` documents. Both refuse a negative rate, as it does.
- `spatial_motion` refuses a stereo sound with a clear message.

The area now detects **423 of 427**, with four equivalent or text-only
survivors. `MUTATION_AUDIT.md` records them.

The release tooling also gained a guard. The Zenodo summary keeps only
each changelog entry's bold headline, and silently dropped the entries
without one. The gate, the sync and a test on every push now refuse them.

## Completed: the localization filters

Reviewed 2026-09-23, as the fifth mutation area, `localization`. The first
run left **85 of 611** mutations alive, 54 of them in `localize2`, whose
`brute` method survived even losing its accumulation.

Thirty-one regression cases failed against the old source:

- `brute` resynthesized each partial a quarter cycle early, reading the
  FFT's cosine angles into a sine table, and sized its buffer without
  `zeta`, some thirty samples past any delay.
- The fractional delay behind `localize_linear` and `spatial_motion` held
  the first sample for the whole interaural delay, so a click at the
  start reached the far ear as a 27-sample plateau.
- A source exactly on an ear returned NaN from the moving routines, and
  `localize` divided by zero on the left ear.
- `localize` rejected a list, although documented as array_like.

A zero angle read as "use `x` and `y`" in `localize` and `localize2`, so
no source could be placed at zero degrees. `None` is now the sentinel,
noted for anyone upgrading. The area detects **631 of 652**, with 21
survivors that are text, equivalent at a zero angle or checked by
experiment to be equivalent conversions. `MUTATION_AUDIT.md` records
them.

## Completed: a review of the work since 1.8.3

Reviewed 2026-09-23. A package-wide scan for the patterns the audits kept
finding found two more of the first. `reverb` asked `noise` for a band up
to half its rate without passing the rate, so at 8 kHz its tail sat below
680 Hz. The three localization routines rendered their default sound at
44.1 kHz whatever rate they were given. The other patterns turned up no
further cases: a zero read as "not given", an FFT angle read into a sine
table, and a clamped read outside a signal.

A second pass widened the scan and found five more defects:

- `pan_transitions` *added* its envelopes to the sound it was given
  rather than scaling it by them, so nothing was panned. A parameter the
  function never reads was the lead: `method`, documented as ignored.
- `louds` given sample counts passed its arguments one place over, so
  `trans_devs` was never read. A scan for positional arguments landing
  in a differently named parameter finds no other case.
- `reverb` failed for a response with no second period, and `trill` for
  notes shorter than a sample: both handed `number_of_samples=0` to a
  routine that reads it as "not given".
- `localize2` refused an empty sound, and `sing` a note outside its
  table, with a numpy and a `KeyError` message respectively.

It also gave `sing` its missing docstring, replaced the MASS names (`d`,
`nsamples`, `L()`) still used in parameter descriptions, and corrected
nine misspellings. Calling every routine that takes a sound with a plain
list found no other that refuses one.

A third pass tried what the first two had not: rates written into
function bodies as literals (none but one checked on purpose), every
duration rendered at 8 and 16 kHz (all 28 scale), casts that could turn
a NaN into a table index, and the modules no audit has reached. It found
`stretches` falling short of the durations it was given, by up to 26,460
samples for a short fragment; a negative start in the sequencer failing
as a broadcast error; and `convert_to_stereo` returning one channel for
a single row.

## Released: 1.9.0, 2026-09-24

The stimulus, localization and review corrections went out as 1.9.0, a
minor release because some calls now return something different; its
changelog section opens with a note for anyone upgrading. Zenodo archived
it as 10.5281/zenodo.22947874, about ninety minutes after accepting the
release event rather than the usual two.

## Completed: the `utils.py` mutation audit

Reviewed 2026-09-25. The nine-file selection passes 996 tests and covers all
154 branch outcomes in `music/utils.py`. The mutation run killed 821 of 915
mutants, timed out four, and left 90 reviewed survivors; none were untested
or skipped. `MUTATION_AUDIT.md` records the grouped survivor review.

The audit found defects that line and branch coverage had not exposed:

- `profile` squared narrow integer and `float32` samples before widening
  them, and described a multichannel audio buffer's channel count as its
  sample count. Statistics now use `float64`; multichannel duration uses the
  last axis, and integer stereo is flattened before block analysis.
- `convert_to_stereo` returned a one-row mono array as one channel and could
  overflow while summing integer PCM. It now duplicates that row and sums in
  `float64`.
- `resolve_stereo` changed the caller's argument mapping while splitting its
  channels. It now uses copied per-channel arguments.
- `rhythm_to_durations` treated 120 BPM as a two-second beat and did not let
  `total_duration` override BPM. It now uses `60 / BPM` seconds per beat,
  honors the documented precedence and accepts NumPy frequency sequences.
  The MASS comparison and release notes now record this deliberate API
  correction.

The final suite run passed 4,137 tests; nine doctest items were skipped by
explicit `+SKIP` directives.

## Completed: the remaining `core/filters/` mutation audit

Reviewed 2026-09-25. The bounded selection covers filter design, FIR/IIR,
loudness transitions, reverberation and stretching, beyond the earlier
ADSR/fade and localization audits. Its 178 selected tests detect 505 of 531
mutants; all 26 survivors were reviewed. The run found and fixed a loudness
padding defect, stricter method validation, missing sample-rate and shape
guards, and the loss of iterable stretch durations. See
`MUTATION_AUDIT.md` for the scope, reproduction command and survivor review.

The full repository suite passed 4,175 tests; nine doctest items were skipped
by explicit `+SKIP` directives.

## Completed: the `music/theory/` mutation audit

Reviewed 2026-09-27. Only the two theory test files and eight parametrized
cases elsewhere reach scales, chords and intervals. The first run detected
192 of 204 mutants; eleven of the twelve survivors were missing tests, on
interval degrees the article's worked examples do not use, the minor
ninth, sub-hertz frequencies and three unread defaults. With an exhaustive
oracle for the interval notation, the final run detects 213 of 214, and the
one survivor is equivalent. Reading around the mutants found four defects
none could show: `interval_names(16.0)` named `M10.0`, `consonance`
truncated a fractional interval, `interval` stripped whitespace after the
table lookup, and `interval_between` failed inside `round()` for NaN and
infinity. See `MUTATION_AUDIT.md`.

The full repository suite passed 4,495 tests; nine doctest items were skipped
by explicit `+SKIP` directives.

## Completed: one set of transition names

Reviewed 2026-09-27. `loud` matched its method exactly, `fade` by
substring and the glissandi against `"exp"` alone, so `adsr` could accept
a name in its attack and refuse it in its decay, and `"exponential"` swept
a glissando linearly. All five routines now share one check. The four
mutation areas that cover them were re-run at that commit; none had an
untested mutant or a survivor in the new code.

## Completed: the `music/structures/` mutation audit

Reviewed 2026-09-27. Probing before the first run found
`transpose_permutation` reversing three-cycles and merging swaps, an
unread `hunts` argument, `print_peal` failing at nine bells, `even_odd`
accepting non-permutations and one element failing inside sympy. The
first run then left 179 of 725 mutants: `print_peal`'s colours, which no
test could see without a terminal, and permutation families the tests
counted rather than read. Tests against definitions that do not go
through sympy's groups found two more: as many hunts as bells passed the
check and crashed, and sympy's two-element alternating group sits on one
point. The final run detects 669 of 684, and the 15 survivors are
equivalent or write a trace nothing reads. See `MUTATION_AUDIT.md`.

The full repository suite passed 4,779 tests; nine doctest items were skipped
by explicit `+SKIP` directives.

## Completed: the `noises` and `sequencer` mutation audits

Reviewed 2026-09-28. `noise` rounded its band down at both ends and never
drew a phase for an odd length's highest component; `gaussian_noise`
doubled what lay past the Nyquist frequency; both, and `silence`, took
degenerate arguments to silence, NaN or numpy errors. The sequencer's
tests never compared a render with the notes it is made of, so 44 of 176
mutants survived at first; all 157 of the final run are detected, and
`noises` detects 280 of 285. A surprising kill led to an unseeded test
that failed for one random state in four; eight runs of the whole suite
with every test seeded differently found no other. See
`MUTATION_AUDIT.md`.

The full repository suite passed 4,867 tests; nine doctest items were skipped
by explicit `+SKIP` directives.

## Completed: the rest of the package

Reviewed 2026-09-28: `bonds`, `tables`, `hrtf`, `singing` and `legacy`,
which leaves no module outside a mutation area but `symmetry.py`, which
only re-exports. Among what they found: a stepped bond that read a
generator of thresholds from where it last stopped; a NaN elevation read
as -40 degrees; a singing requirement, `abc2midi`, the check left out;
scores written an octave above their reference, which the default
transposition made up for; fractional durations written into ABC as
decimals; and a legacy `V_` that passed on only the pitch, so every
note a `Being` played lasted two seconds. See `MUTATION_AUDIT.md`.

On 2026-09-29 the singing engine was installed with everything it needs
and run end to end, which it had not been in this work. It had never read
its configuration, since Perl 5.26 stopped `do` looking in the current
directory, so `lang`, `transpose` and `effect` did nothing; it needed
`sox` and four Perl modules the check did not ask for; and a failed
render passed `make` unseen. `test_singing_engine.py` now sings and
measures the pitch wherever the engine is set up.

The eighteen areas have taught, worth carrying into a later audit:

- **An absent argument cannot be mutated.** The `cross_fade` and `trill`
  sample-rate defects were not found by any mutant, because no edit can
  expose an argument that was never passed. Both came out of reading the
  code around the mutants.
- **Sort survivors by what they change, not where they are.** Grouped by
  function, the last 42 oscillator survivors looked like pitch-curve
  work; most were refusal text and defaults.
- **A spectrum is not a sample.** A test that measures where energy sits
  lets through every edit that keeps the rate.
- **An exact position needs exact inputs.** `sin(pi)` is not zero, so a
  source "on the left ear" at 180 degrees never reached the guard it was
  meant to test.
- **A branch can run under every test and still be unasserted.** The
  defects found so far sat inside branches with full line *and* branch
  coverage, under arithmetic that nothing measured.
- **A finite domain can be enumerated.** The article's three compound
  intervals missed every degree where a wrong octave count shows; all 154
  quality and degree pairs to three octaves take a fraction of a second.
- **A survivor can be the fix.** `nhunts >= nelements` survived because
  nothing tried as many hunts as bells, which crashed.
- **A kill can be a flake.** mutmut reorders tests; a surprising kill is
  worth running by hand in its order.
- **The filesystem and the import can hide a mutant.** macOS finds
  `FULL` as `full`, and a table built at import is built before mutmut
  forks. Record what is used, and build afresh in the test.

Add each area to `AREAS` rather than widening an existing one, and select
its tests with per-test coverage contexts. Every module was then in an
area, but the eighteen bounded audits are still not a whole-package
mutation score: each measures its own sources against its own selection.
A change to a module is the time to re-run its area.

## Singing: next

Decided on 2026-09-30: keep eCantorix as the reference, fix it where it
lives, and build the package's own singer beside it, so the two can be
compared. Done: the fork's fixes and pin, the upstream pull request, the
`psola` backend and `tools/compare_singing.py`. Decided on 2026-10-01,
after listening: PSOLA is the default, since it installs with a system
package and a pip extra, where eCantorix is a cloned Perl engine with
four Perl modules, abc2midi and sox; eCantorix stays, behind
`backend="ecantorix"`, as the reference. Next, in
order:

1. **Listened, on 2026-10-01**, to ten scores sung by both from the same
   espeak, matched in loudness: PSOLA ties, and wins in some, sounding
   less artificial, but some of its syllables are less clear. Listening
   also found two of the backend's bugs, fixed, and that neither backend
   sang French "ques": espeak says it as a bare /k/, and both now give it
   a schwa, as a singer does.
2. **Clearer syllables, done 2026-10-06.** eCantorix asks espeak for the
   speed that fits each note, down to 80 words a minute; PSOLA took each
   syllable at espeak's speaking speed and stretched its whole voiced
   part, consonant transitions included.
   `python tools/compare_singing_timing.py` (2026-10-04) sings five
   timings beside eCantorix, matched in level, for listening, and
   `tools/score_singing_asr.py` (2026-10-05) has Whisper hear them. On the
   48 one-syllable words of `--words`, sung a word a note at four lengths,
   Whisper `small` heard the first timing lose its words as the notes
   lengthen: 16 of 48 at a quarter of a second, 7 at one and at two
   seconds. Fitting espeak's speed helped long notes and hurt short ones,
   where espeak made to speak faster than its default 175 words a minute
   is heard less than PSOLA compressing its usual speech; eCantorix, which
   does that, was heard least, 2 of 48. Holding an estimated vowel nucleus
   did more with espeak slowed than alone. `slowed` keeps what helped:
   espeak only ever slowed, and the nucleus held only on a note longer
   than the syllable, so a short note is sung exactly as before. Whisper
   `small` heard 69 of 192 words with it, against 44 with the first timing
   and 59 with eCantorix, and `large-v3-turbo` 106, against 72 and 90;
   pitch and length are as before. Heard on 2026-10-06, it was the best of
   the six in general, though not fantastic, and not always clearly better
   than all the others, and it is now the psola backend's timing. Where
   words are still unclear, the nucleus is a place to look: it is found by
   energy, not by phonemes, so a voiced consonant or a diphthong's glide
   can be held instead of a vowel.
3. **Shape each syllable, done 2026-10-06: a vibrato, and no envelope.**
   PSOLA held a syllable at one pitch. `tools/compare_singing_timing.py`,
   with `--variants slowed vibrato envelope shaped`, sings the shapes
   tried on the psola backend's timing: a vibrato as `note_with_vibrato`
   makes one, 0.35 semitones each way at 5.5 Hz, setting in a quarter of a
   second into a note and growing to full over 0.3 s, so a short note has
   none; `adsr`'s attack, decay to 3 dB down and release, of 20, 150 and
   60 ms; and both. Praat reads a pitch tier in the syllable as said,
   before the stretch, so the vibrato is drawn through the stretch's
   inverse, and keeps its rate on a vowel held twenty times its length:
   measured, 5.6 Hz and 36 cents each way, centred on the note to a cent.
   Whisper heard no difference with the vibrato, and fewer words with the
   envelope, 5 of 48 on quarter-second notes against 16, its attack
   covering the consonants. Heard on 2026-10-06: the vibrato kept, and the
   envelope, no difference to the ear, left out for what it cost the
   words. The psola backend sings every syllable with the vibrato.
4. **Accents for PSOLA, done 2026-10-06,** the rest of what `sing` does
   with eCantorix, whose effects the psola backend sings too (done
   2026-10-01). abc2midi 5.03 gives the first note of the score `sing`
   writes, which has no bar lines, a velocity of 105, a note on a strong
   beat 95 and any other 80; a strong beat comes every three of the
   meter's beats when they divide by three, every two when they divide by
   two, and once a bar otherwise, rather than on every beat as its
   documentation's `%%MIDI beat` suggests. eCantorix has espeak say each
   syllable at amplitude velocity / 127 * 200, which espeak's level
   follows to a twentieth of a decibel, so the psola backend sings each
   note at 165, 150 or 126 parts of 165, up to 2.34 dB apart. A test reads
   abc2midi's own MIDI in sixteen meters and finds the same accents.
5. **Own the PSOLA, open.** praat-parselmouth is a compiled dependency; a
   pitch-synchronous overlap-add in numpy would remove it, and belongs in
   a package about discrete-time synthesis. Worth it only if it sounds as
   good.
6. **Sing vowels from their spectra, open**, as issue #5 proposes: a
   glottal source through formant filters, with exact pitch and no speech
   engine, weak on consonants, so beside a speech engine rather than
   instead of it.

## Released: 1.10.0, 2026-10-06

The singing work and the corrections since 1.9.0 went out as 1.10.0, a
minor release because some calls now return something different and
`sing` sings with the package's own singer; its changelog section opens
with a note for anyone upgrading. Zenodo archived it as
10.5281/zenodo.23185652 within seconds of the release event, and the
record carries the nineteen controlled subjects, the fifty keywords and
the release notes, verified through its DataCite export.

## Completed: band-limited synthesis and SSTIM, 2026-10-10

Two things this file listed as waiting were taken up together, in seven
pull requests merged on 2026-10-10 and an eighth folded in on 2026-10-14:
the aliasing of `note`'s wavetables,
which it keeps as MASS has them, and the first of the feature choices
below, describing stimuli in SSTIM
([#75](https://github.com/ttm/music/issues/75)). Nothing that existed
changes what it returns; everything added has to be asked for, and the
changelog's 1.11.0 section lists it.

- [#114](https://github.com/ttm/music/pull/114): `bandlimited_note`, and
  the static-pitch spectral benchmark.
- [#116](https://github.com/ttm/music/pull/116): `render_oversampled`, and
  `sstim_io` for the five deterministic stimuli.
- [#118](https://github.com/ttm/music/pull/118): the band-limited
  frequency path; `sstim_advanced` for noise and spatial motion, and
  `sstim_program` for sessions.
- [#119](https://github.com/ttm/music/pull/119): the corrections below.
- [#120](https://github.com/ttm/music/pull/120): the dynamic benchmark
  against a reference at 16 times the rate, and `sstim_semantic`.
- [#121](https://github.com/ttm/music/pull/121): reading SSTIM locally and
  within bounds, and `inspect_sstim_capabilities`.
- [#123](https://github.com/ttm/music/pull/123): PolyBLEP, and the blinded
  listening pairs.
- [#124](https://github.com/ttm/music/pull/124), squashed onto master on
  2026-10-14: `sstim_contract`, rendering another tool's description given
  every control in a sidecar, with three descriptions written by hand and
  `tools/sstim_interop_check.py`; `sstim_planned`, a session as SSTIM's
  own plan; and the capability fix below.

### Corrected before release

A review of the first three, merged as #119 and first recorded in a file
of its own, `AUDIT_2026-10-10.md`, corrected five things:

1. **The frequency path's phase.** It summed each sample's frequency at
   the sample's start, which left a linear sweep from 1 to 12 kHz over
   0.1 s at 48 kHz 0.72 radians behind its closed form at the end, an RMS
   error of 0.29 on a sine. Integrating trapezoidally matches the closed
   form to rounding, and the test compares with the closed form rather
   than with a second implementation of the same sum.
2. **What the first SSTIM reader checked.** It accepted a graph whose
   channel modality, delivery medium, ear placement, or signal, channel
   and rendering classes contradicted the stimulus. They are required now,
   and a test tampers with each.
3. **The noise and spatial reader's input.** It read a parameter string
   of any length, and a missing channel duration escaped as an iterator's
   error. Both are refused with `ValueError`.
4. **The listening pairs' levels** were equalised before the audio was
   checked to be finite and not empty.
5. **A seeded noise** is checked to leave NumPy's global generator where
   it was.

A second review, on 2026-10-13, ran every example in the new pages, and
one failed: a noise or a spatial motion exported with a whole number of
seconds could not be read back, nor could a session holding one. The
readers rebuild the graph from what they read and refuse it if it
differs; they read a duration as a float, so `duration=15`, written
"15", was rebuilt "15.0". The tests used fractions of a second, and the
documentation's session example went through a Turtle file, whose
serializer writes "15.0" either way. `_decimal` now writes a number as
the float it will be read back as, and tests read whole seconds back
for a noise, a spatial motion and a session.

It took one fix from #124 ahead of the rest.
`inspect_sstim_capabilities` recognized a beat by its SSTIM terms before
looking at the package's, so a description whose two sets of terms
disagreed, 40 Hz in one and 10 Hz in the other, was reported as a
portable beat by the SSTIM ones, where `from_sstim_graph` refuses it. The
package's terms are now checked first, and a disagreement is refused;
the hunk and its tests were #124's own, so that #124 still applied. The
rest of #124 followed once its examples ran and its readers took
ordinary input -- whole seconds, integer volumes, local time zones --
which they did, at the declared minimum versions too. Its second copy of
the extended lint report was left out, and its page folded into the
SSTIM one.

The same review found the documentation's front page printing
"pitch-awarensynthesis", from newline escapes written into the source of
three pages, and folded five of the pages the work had added, written
one per pull request and each about both subjects, into two, one for each
subject. It moved the README's new sections from ahead of its core
features to among them. It folded the two dated files the work had left
at the repository's root into this section and `ASSESSMENT.md`: the audit
above, and the benchmark's first matrix,
`BENCHMARK_DYNAMIC_ALIASING_2026-10-10.md`, from
[CI run 38067785797](https://github.com/ttm/music/actions/runs/38067785797),
whose 48 kHz figures a local run reproduces exactly; the timings aside,
which are the machine's. And it wrote the changelog entries
for all of it, declared the license as an SPDX expression ahead of
setuptools' 2027-02-18 deadline, and made the source distribution carry
every fixture, which #124's Turtle and JSON files need.

Running two test suites at once on 2026-10-13 found one more, older
than all of this: eCantorix renders into the same files in one folder for
every caller, so two processes singing with it at once overwrote each
other's. The suites lost a MIDI file between `abc2midi` writing it and
the engine reading it; two singers racing, measured, came back with each
other's melody in 15 of 30 renders, without an error. A render now holds
the folder, by a lock on the folder itself, from writing its score to
reading its samples back, and the same race gives 0 of 30.

On 2026-10-15, before any of it was released, the seven SSTIM modules
became one, `music.stimulation.sstim`, with five functions:
`to_sstim_graph` writes a stimulus or a session, `from_sstim_graph`
reads one back, `render_sstim` renders one, `inspect_sstim` says what
can be done with one, and `validate_sstim` validates it. Its readers had
differed -- the first left statements it did not know alone, the others
refused any but their own -- and now share one rule: statements in
SSTIM's terms and the package's must be exactly those the package
writes, and statements in other vocabularies are left alone. A
description another tool wrote is read from its SSTIM terms, with only
what SSTIM has no term for given, where a sidecar had to spell out every
control, and each channel states its frequencies in SSTIM's own channel
terms. The five-million-sample cap moved from writing and reading to
rendering: it had kept any plan longer than about 113 s at 44.1 kHz from
being written, though SSTIM's run to two hours.

The mutation audits reached the new code last
([#113](https://github.com/ttm/music/issues/113)). The SSTIM package was
measured on 2026-10-15: nothing had pinned the form a description is
written in or the plan's digest, and 394 of 3,020 mutants survived. The
band-limited oscillators were measured on 2026-10-16, and 159 of 619
survived, the most of any area: their tests measured spectra, and a
spectrum is not a sample. Tests were added for each, and every module was
then in an area; `noises`, `stimuli` and `singing` had been measured
again on 2026-10-14, for the `seed` and for the singing work that went
into 1.10.0 after its area was first measured.

The rest of #115 was done on 2026-10-19. `tools/attribute_aliasing.py`
predicts, from each test signal's line spectrum in closed form -- FM's
Bessel sidebands, a waveshaper's Fourier series, a gate's pulse train --
which lines fold, where they land and with what power, and the package's
renders match it to 0.2 dB. It showed what the spectral difference had
hidden. `render_oversampled` decimated through `resample_poly`'s default
filter, whose transition is centred on the Nyquist frequency, so a wide
FM folded at -28 dB of its signal at 4x and at 8x alike. Its filter now
stops everything from the Nyquist frequency up, and the same FM folds at
-123 dB, at 2x as well as at 16x; what folds at the higher rate itself,
a gate's lines or a waveshaper's, falls only as the factor grows. The
dynamic benchmark had rendered its waveshaper from `note`'s default
triangle table and compared it with a closed form of a sine, a mismatch
its reading had put down to phase. `music.core.synths.mipmap` adds
mipmapped tables, which fold 1e-14 of a sawtooth's energy at 10,001 Hz
where PolyBLEP folds 0.68 %, and `tools/benchmark_oscillators.py`
compares the four oscillators at five pitches, along a sweep, and
rendered in blocks against the time each block lasts. No default
changes: the measurements are of signals, and the listening test that
would say whether anyone hears the differences has an issue of its own,
[#125](https://github.com/ttm/music/issues/125). The area's mutation
audit was run again with the tables in it. A cache had kept all 105
mutants of their builders from running, since mutmut forks each mutant
from a process whose tables were already built, and `bandlimited_note`'s
cached table filter, a decorated function, had never been mutated at
all. The tests clear both caches now, and 889 of 965 mutants are
detected.

What none of this establishes -- how anything sounds, or that another
engine renders the same samples from an SSTIM description -- is in
`ASSESSMENT.md`'s known limitations.

What SSTIM has no terms for and the listening tests were left open, and
are in [Open tasks](#open-tasks).

## Released: 1.11.0, 2026-10-19

The SSTIM module, band-limited synthesis and the work around them went
out as 1.11.0, a minor release in which everything is new and has to be
asked for: nothing an existing call returns changes. Zenodo archived it
as 10.5281/zenodo.23470273 within seconds of the release event, and the
record carries the nineteen controlled subjects, the fifty-five keywords
and the release notes, verified through its DataCite export. The notes
first showed three headlines with their asterisks, because the sync's
converter cut a line at its code spans before looking for bold. It no
longer does, and the record was synced again; every earlier release's
notes have the same fault.

## Completed: the review for 2.0.0, 2026-10-29

A review of everything since 1.11.0, and of what the sweeps had not yet
reached, found three kinds of thing, each in CHANGELOG.md under 2.0.0:

- **Traps in the API, changed in a major release.** A count of zero
  samples meant "not given" and rendered two seconds; parameters in
  milliseconds did not say so; `cross_fade` faded the caller's arrays;
  `pan_transitions` ignored its `method`; `mix_stereo` given one sound
  returned it doubled; and `Bonds.render` joined its notes bare. Each
  changed, under **Note for anyone upgrading**, and an old name still
  works and warns.
- **Inputs the routines met badly.** Swept at zero, below zero, in
  stereo, two parameters at a time, and through every method that takes
  arguments, routines failed in numpy, in Python's own words, or in a
  refusal naming a parameter the caller never gave. Each works now or is
  refused by the package, naming what it refuses, and the sweeps are
  tests.
- **One defect the mutation audits found:** the resampler this release
  added for singing at other rates halved a component at the new
  Nyquist frequency when it shortened a line.

Every area of the package was measured again, and a nineteenth holds
the four modules the release added; `MUTATION_AUDIT.md` has the runs,
and the tests they showed too loose to see a change are not any more.
The README's and the documentation's code blocks run as tests now, as
the tutorial's did, and the figures the tutorial quotes are recomputed.

A second pass, on 2026-10-31, read the package again for what the first
had not looked for:

- **Arithmetic the sweeps could not see.** Every routine counted a
  duration's samples as `int(duration * sample_rate)`, and the binary
  rounding of the product took a sample from one duration in fourteen
  written to two decimals: 0.35 s at 44.1 kHz was 15,434 samples, not
  15,435. One helper counts them all now, as the article's `eq:dur`
  does.
- **Cost.** `iir` called numpy twice a sample and `reverb` convolved
  directly with a response tens of thousands of samples long; the one is
  nine times faster, bit for bit, and the other a hundred, to rounding.
- **Names.** `adsr` called its length what no other envelope did, and
  the two routines with two vibratos named the same depths and tables
  differently; they share names now, and the old ones warn.
- **What the documentation claimed.** The README, the front page and the
  tutorial said every docstring stated its equation; the routines the
  article describes now do, in their parameters' names, and say where
  the package departs from it. The tutorial's one period that was not
  one, notes that said no HRTF existed beside `localize_hrtf`, and an
  example described as for "relaxation or focus" are gone.

The ten areas whose code this changed were measured again;
`MUTATION_AUDIT.md` has the runs.

## Released: 2.0.0, 2026-11-01

Both reviews went out as 2.0.0, a major release, because some calls now
do something different: the changelog's note for anyone upgrading lists
each, and every old name still works and warns. The release gate passed
whole on the commit the artifacts were built from, and CI on every job;
PyPI has the wheel and the source distribution. Zenodo archived it as
10.5281/zenodo.23852548 within five seconds of the release event, and the
sync gave the record its nineteen controlled subjects and the release
notes, all 54 of their bold headlines intact, 28 of them opening with
code, verified through the record and its DataCite export.

## Completed: a review after 2.0.0, 2026-11-16

A third reading of the code and of the documentation looked for what the
sweeps and the audits cannot see: a routine handed a sound in a layout it
does not expect, checks made in another order than the docstring
promises, state the package changes outside itself, and prose that names
what is not there. Each is in CHANGELOG.md under Unreleased:

- **Sounds in the wrong layout came back wrong, or failed in another
  library's words.** `adsr_stereo` returned two bare envelopes for a
  mono sound; `write_wav_mono` wrote a stereo sound as a file two frames
  long, a channel for each sample, and failed on one longer than the
  1,024 channels libsndfile allows as a "Format not recognised";
  `write_wav_stereo` wrote a mono sound in one channel when it did not
  normalize it, and three channels as a stereo file of three; and
  `normalize_stereo` normalized two of three channels, and stopped at a
  single row with numpy's `IndexError`. One helper now says, for every
  routine that keeps two channels, what it takes: a mono sound, or a
  single row, in both of them, and nothing with more.
- **Checks made out of the order promised.** `sing` with eCantorix found
  the engine before it read the score, so a wrong melody was reported as
  a missing engine, and a duration written as a string went into the
  score unread.
- **Refusals in numpy's words, or wrong ones, or none:** `mix_with_offset`
  for an offset reaching back past the first sound; `Sequencer.add_note`
  for a duration below zero or not finite; `bandlimited_note` for an
  unknown waveform when it renders no samples; and the band-limited
  oscillators and `render_oversampled`, which refused NumPy's integers in
  words that were true of them.
- **The package configured its caller's logging.** Two debugging lines
  spoke for the root logger, which gave it a handler, so a program that
  mixed a sound before it configured its logging found its configuration
  ignored.
- **Prose naming what is not there:** keyword arguments the routines do
  not take, which a test now looks for in every docstring's prose;
  `spatial_motion`'s claim that the package has no HRTF; examples showing
  another routine, or playing one table where they list four; and a
  reference to the wrong book.

The ten areas whose code this changed were measured again, and
`MUTATION_AUDIT.md` has the runs, with a caution about them: twice a run
of eight workers counted a mutant it accepts as equivalent as detected,
and it survived every run of its own. Why was not found.

A second reading the same day looked where the first had not: arguments
given in a shape a routine does not expect, values no duration can be,
and the numbers the documentation states.

- **Shapes met in another library's words.** `louds` read a method
  given as one string a letter at a time, and ran off the end of its own
  three-entry defaults at a fourth transition, as `tremolos` did of its
  two lines; `mix_stereo` met a third channel as a broadcast; `mix_many`
  met an array of offsets as numpy's ambiguous truth value; and `iir`
  met an empty feedforward array as an `IndexError`, on the path 2.0.0
  added for short filters. Each now takes what it can and names what it
  cannot.
- **No number of samples.** NaN and infinity reached `math.floor` from
  every routine that counts a duration; `sample_count` refuses them.
- **Rules left behind.** `CanonicalSynth` still floored the binary
  product 2.0.0 replaced everywhere else, and rendered 0.35 s a sample
  short; and SSTIM still asked `isinstance(rate, int)`, the question the
  first reading took out of the band-limited routines, so a rate read out
  of an array was refused as not an integer.
- **Numbers the documentation got wrong.** The one-pole filters' cutoff
  is their 3 dB point only while it is small, and from 0.2805 a low pass
  has none; `hz_to_midi`'s floor is machine epsilon, near -660, not the
  smallest float, near -680.

Two sweeps of the whole API found nothing further: every routine that
takes a `sample_rate` renders the same given one as under
`set_sample_rate`, and none changes an array its caller passed in. One
suspicion did not hold: the two-pole designs' radius, 1 - 3 bandwidth,
turns negative past a bandwidth of 1/3, but measured, a band centred at
a quarter of the rate still peaks there at any width, and what goes
wrong at other centres is what their docstrings already say. The six
areas whose code this changed were measured again, and
`MUTATION_AUDIT.md` has the runs.

A third reading looked at what neither had: what a routine does to the
files and directories it is given, what a render costs as a piece grows,
and what the documentation says about the project itself.

- **A directory deleted.** `setup_hrtf` moved the measurements into
  place over whatever stood at the directory it was given, so a folder
  of one's own was deleted with its files. It refuses one now, before
  downloading, and says so of a Python too old to filter what it
  unpacks.
- **Costs that grew with the square of a piece.** `Sequencer.render`
  copied the mix for every note, and `mix_many` padded every sound to
  the mix's length before summing: 2,000 notes took half a minute, and
  600 short sounds across a minute held 12 GB. Both make the mix once
  now, bit for bit as before. A minute of audio through every heavier
  routine found nothing else past a few seconds: `localize2`'s loop over
  its bins takes three and a half, and `mix_many_with_offsets` still
  mixes each sound into a copy of the mix so far, a third of a second
  for 300 notes. Both are left as they are.
- **What the documentation says of the project.** The README and
  `CONTRIBUTING.md` said CI runs on every push; it runs on pushes to
  master and on pull requests. A test explained the number it pins by a
  rounding that does not happen.

Every public routine that raises says what it raises, and no message
names an argument that is not there; both were checked across the
package. The three areas whose code this changed were measured again,
and `MUTATION_AUDIT.md` has the runs.

A fourth reading looked at what every routine shares rather than at any
one of them: how each reads a count of samples, a frequency and a table,
what the documentation links to, and a sound laid out as another library
lays one out.

- **A count read five ways.** `note` rounded `number_of_samples=5.5` up,
  `silence` down, `adsr`, `noise` and the sequence routines refused even
  5.0 in numpy's words, and the sequence routines read a negative count
  as a slice's end, all but the last five samples of a fourteen-second
  render for -5. Every routine reads a count by one rule now: a whole
  number of any type, no fraction, and a negative one is no samples, as
  a negative duration is -- `adsr` failed on that too -- except to the
  band-limited routines, which refuse both.
- **A phase that is no number.** Every oscillator read its table at NaN
  cast to an integer, one entry at every sample, so a NaN frequency gave
  a flat line; each refuses one now, as the glissandos did. A table of
  float32 or of integers gave a note of its type; each returns float64,
  as annotated. The spatial routines are left as they are: a NaN angle
  gives a sound of NaN there, which nothing mistakes for a sound, or, in
  `localize`, Python's "cannot convert float NaN to integer".
- **References that led nowhere.** Fourteen references in the API
  reference rendered as plain text, to helpers it does not list or by
  paths it does not use, and the exported tables had no pages at all.
  The docs build is nitpicky now, so the next such reference fails it.
- **A sound with its frames in rows.** soundfile reads a file a frame to
  a row, and such a sound was refused with the advice to fold its 44,100
  "channels" into two; the refusal names the transpose.

The second reading's two sweeps still hold -- no routine changes an
array it is given, nor returns one sharing its memory, and every routine
renders the same at a rate given as at the same rate set -- and the
suite raises no warning but the package's own. The areas whose code
this changed were measured again, and `MUTATION_AUDIT.md` has the runs.

A fifth reading looked at what the package shares between calls, at
what its documentation says of defaults, shapes and threads, and at the
bounds its SSTIM layer kept that the routines under it did not.

- **A shared table changed in place.** Every routine given no table
  reads one of four, and they were writable: one scaled in place changed
  every default after it. They are read-only.
- **Bounds kept in one place and not another.** SSTIM's descriptions
  refused a carrier the rate cannot hold, and a beat whose tone leaves
  the band; the routines that render them rendered both, folded back.
  They refuse them now. A session took NaN for a time or a gain and
  failed only when it rendered, in Python's words.
- **What the documentation said of threads.** A new thread does not
  start at 44,100 Hz on every Python: on 3.14's free-threaded build it
  starts at the rate of the thread that started it.

Sweeps that found nothing to change: no function is dead, the code on
every documentation page runs, every public routine has an example,
each stated default matches its signature but one, each optional extra
names itself when it is missing, every example writes what it says it
writes, and the singers' commands go to no shell and take no syllable
as an option.

Left as they are. `convert_to_stereo` calls its sound `sound_vector` and
`stretches` calls it `x`, which elsewhere is a position, where every
other routine says `sonic_vector`; renaming a required parameter needs a
default, which the sweep of routines run on their defaults would then
call, and it waits for a reason to change their signatures. (Both say
`sonic_vector` since 2026-12-25, and take the old name with a warning: the
old one is read before the call, so the signature needed no default.) The
KEMAR responses are at 44.1 kHz and place a source elsewhere at another rate,
which `hrir` and `localize_hrtf` say and nothing checks. And the
normalizers return NaN for a sound holding one, which the writers then
refuse.

## Released: 2.1.0, 2026-11-20

The five readings after 2.0.0 went out as 2.1.0, a minor release: some
calls that wrote a wrong file or returned a wrong sound now raise, as
the changelog's note for anyone upgrading lists, and nothing is
removed. The release gate passed whole on the commit the artifacts were
built from, and CI on every job; PyPI has the wheel and the source
distribution. Zenodo archived it as 10.5281/zenodo.24405019 within six
seconds of the release event, and the sync gave the record its nineteen
controlled subjects and the release notes, all 75 of their bold
headlines intact, 23 of them opening with code, verified through the
record and its DataCite export.

## Completed: held syllables, and songs people know, 2026-11-27

On 2026-11-20 the maintainer found the singing examples' words and
melodies poor, and espeak's voice bad. The voice is a question of its
own, for the ear, below; the songs were not, and asked for a syllable
held over several notes, which every familiar song has and `sing` could
not sing.

- **A syllable held over several notes.** ABC writes a melisma with an
  underscore after the syllable for each note more, and abc2midi, which
  eCantorix reads the score through, already held one so. The psola
  backend now reads the lyric as ABC does, `held_syllables`, says a held
  syllable once and sings it as one. Three choices, each measured on the
  songs below and looked at in spectrograms, none yet heard:
  1. Said at espeak's own speed. Said slower to last all its notes, as
     a single long note's syllable is, its consonants grew too, and its
     last fall in its last note: held from B down to G, "zing" was two
     thirds "ng" on the G. Said for its first note alone, the "ns" of
     "once" filled most of its B, which measured 51 cents sharp; at
     espeak's own speed the vowel carries into the B, 17 cents off.
  2. A glide of a tenth of a second, half a cosine centred on the next
     note's start, or over half the shorter note. Every held note of the
     songs measures within 21 cents of its pitch, and every other within
     9.
  3. One vibrato through the syllable; as loud as its first note; the
     melted voice's formants where its first note puts them.
- **The songs.** Amazing Grace, the Ode to Joy, Le Temps des cerises,
  the refrain of Funiculì, funiculà, and Silent Night, from the LilyPond
  scores in their Wikipedia articles: a slur became a held syllable, a
  tie a longer note, the excerpts' leading rests went and their last
  notes fill their bars. All are long out of copyright. Silent Night's
  score marks the slur of "Si-lent" and not the same figure's in "Ho-ly"
  and "Vir-gin", which are held too, as they are sung.
- **What singing them found in eCantorix.** Two defects, fixed in the
  score the package writes for it: abc2midi reads a bare `Q:` as
  quarters whatever `L` is, so a score in eighths was sung in half its
  time; and it drops a rest written after a held syllable, so every
  syllable after it was sung a note early. One is not fixed: the engine
  bends a held syllable's later notes from the syllable's average pitch
  where sox bends each from the last, so they miss, by 213 cents in
  "zing". It is in the engine, in the fork, `ttm/ecantorix` at
  `music-2`.
- **Whisper,** `large-v3-turbo` with the settings of October, on the
  plain-voice takes, against the same songs sung flat, each held
  syllable on one note, heard as many words or one more: 21 of 26 in
  Amazing Grace either way, 8 and 7 of 12 in the Ode, 11 and 10 of 17
  in Le Temps des cerises, 9 of 10 in Silent Night, and none of the
  refrain, whose Neapolitan it writes "Chami". The Ode has no held
  syllable, and its two takes differ only in how they were written to
  disk, so a word either way is the recognizer's own. eCantorix's takes
  were heard worse except in Amazing Grace: 4 of 12, 4 of 17, and 24 of
  26. `small` heard all of them worse, and in no order.
- **The voice: espeak-ng stays.** The blind comparison of espeak-ng
  against Piper, a neural voice, both through the psola singer, was
  rebuilt on these five songs on 2026-11-27, its first takes, of
  2026-11-20, lost to a temporary folder macOS emptied before they were
  heard. The maintainer chose espeak-ng in Amazing Grace, the Ode to
  Joy, Le Temps des cerises and Silent Night, and Piper in Funiculì,
  funiculà, its Italian woman's voice against espeak's female variant.
  Every answer was the second take, which was espeak-ng in four songs,
  so an order effect cannot be ruled out; Whisper agreed, hearing
  espeak-ng's words better in every song it could write, 21 of 26
  against 10 in Amazing Grace and 9 of 10 against 2 in Silent Night.
  MBROLA could not join: espeak-ng drives it by reading Linux's `/proc`,
  which macOS does not have.

## Released: 2.2.0, 2026-11-28

Held syllables and the songs went out as 2.2.0, a minor release:
`sing()` called with nothing sings the Ode to Joy where it sang Mary had
a little lamb, and nothing is removed. The gate first stopped on the
evening of 2026-11-27, on one archival subject: GEMET went down with the
rest of the European Environment Agency's servers, their status page
with them, and gave no answer in 36 tries over three hours. Rather than
skip the check, the gate now reads a subject whose vocabulary gives no
answer at all in Zenodo's own copy of that vocabulary, the entry the
record links to, and names that copy in its report; a vocabulary that
answers is never overruled. GEMET's Music was confirmed there, and the
release moved to the 28th with that change. The release gate then passed
whole on the commit the artifacts were built from, and CI on every job;
PyPI has the wheel and the source distribution. Zenodo archived it as
10.5281/zenodo.24614308 within six seconds of the release event, and the
sync gave the record its nineteen controlled subjects and the release
notes, all nine of their bold headlines intact, two of them opening with
code, verified through the record and its DataCite export.

## Released: 2.3.0, 2026-11-30

Who stands behind the package went out as 2.3.0, a minor release:
`python -m music` prints the version, the project's links, the article to
cite and the credit, `help(music)` names the authors and the credit, and
nothing is removed. BioSynCare, which now supports the package's
development, is credited in the README, the documentation, the project's
links on PyPI and the Zenodo record, where Æterni Anima joined the
author's affiliations. The release gate passed whole on the commit the
artifacts were built from; GEMET again gave no answer, and its subject was
confirmed in Zenodo's copy, as the gate has allowed since 2.2.0. CI passed
on every job, and PyPI has the wheel and the source distribution. Zenodo
archived it as 10.5281/zenodo.24674532 within six seconds of the release
event, already in the BioSynCare community, and the sync gave the record
its nineteen controlled subjects, the author's affiliations as a list
rather than one string, and the release notes, all three of their bold
headlines intact, one of them opening with code, verified through the
record and its DataCite export.

## Released: 2.3.1, 2026-12-13

The synthesis offered to AI agents, and searches answered with recipes,
went out as 2.3.1, with the library's public API unchanged: the MCP
server `music-mcp`, in the `mcp` extra, which answers every render with
measurements of what it wrote; seven recipes, each with a notebook;
files for agents that work on or with the package; a form for sharing
what was made with it; and what the package is for, and what it is not,
said wherever the package describes itself. The `sstim` extra accepts
every validator from 0.2 on. The recipes' first run in CI failed in the
singing job, which has no rdflib: a block of the BIDS recipe used a
name that only a block left out there imports. It imports it now, the
tests run each such page as if rdflib were missing, and the release
gate passed whole again on that commit, as did every CI job. GEMET again
gave no answer, and its subject was confirmed in Zenodo's copy. PyPI has
the wheel and the source distribution. Zenodo archived the release as
10.5281/zenodo.25145002 within five seconds of the release event, dated
the day the changelog gives, already in the BioSynCare community, and
the sync gave the record its nineteen controlled subjects, the author's
affiliations and the release notes, all eleven of their bold headlines
intact, verified through the record.

## Released: 2.3.2, 2026-12-13

Descriptions written in SSTIM 0.21.0, and validated against it, went
out as 2.3.2 the same day as 2.3.1, so that what PyPI installs names the
vocabulary the documentation, built from master, already named. 0.21.0
removes, renames and deprecates nothing; the one term it adds is refused
on a node the package reads, as every SSTIM term it does not render is.
The library's API is unchanged. The release gate passed whole on the cut
commit, as did every CI job; GEMET again gave no answer, and its subject
was confirmed in Zenodo's copy. PyPI has the wheel and the source
distribution. Zenodo archived the release as 10.5281/zenodo.25157685
within five seconds of the release event, dated the day the changelog
gives, already in the BioSynCare community, and the sync gave the record
its nineteen controlled subjects, the author's affiliations and the
release notes, verified through the record.

## Completed: eight contributions, 2026-12-20

Eight pull requests, answering eight issues that asked for them, were
merged on one day, the last four after changes made on their branches.
Each is in CHANGELOG.md, under Unreleased:

- `bell_tuning`, the tuning *Tintinnalogia* gives
  ([#139](https://github.com/ttm/music/pull/139)), and an example that
  rings it on bells of five decaying partials
  ([#143](https://github.com/ttm/music/pull/143)).
- `music-sonify`, a CSV column as a melody
  ([#140](https://github.com/ttm/music/pull/140)).
- Noise in a band, from the MCP server
  ([#137](https://github.com/ttm/music/pull/137)).
- Recipes for Shepard tones
  ([#141](https://github.com/ttm/music/pull/141)), for echoes measured
  with a sweep ([#142](https://github.com/ttm/music/pull/142)) and for a
  just third against a tempered one
  ([#138](https://github.com/ttm/music/pull/138)).
- A sentence on each sound of the Listen page, for a reader who cannot
  play it ([#136](https://github.com/ttm/music/pull/136)).

SSTIM had published a record of the package the day before, of its
identity only and reviewed by its own author, which closed
[#73](https://github.com/ttm/music/issues/73).

## Completed: a review of the documentation, 2026-12-22

Every document, docstring and page was read against the code, and what it
told a reader to do was done, in a fresh clone.

- **The instructions for contributors did not work.** `.[dev,docs]` alone
  leaves the suite stopping while it collects, mypy with errors and the
  documentation unbuilt: CI had been installing four extras more. A bare
  `pytest` passes at any coverage, where CONTRIBUTING said it fails below
  100 %. A test now holds the documented line to what CI installs.
- **A notebook failed in Colab.** Colab opens the notebooks from `master`,
  and they installed the last release, which has no `bell_tuning`. They
  install the package from the repository now.
- **A linear ADSR fell to -5.** `adsr(transition="linear")` took the
  sustain's decibels for an amplitude, since MASS. Every line of it was
  covered and every mutant reviewed; the test the audit had added compared
  the decay with the call `adsr` makes, and so expected the mistake. It was
  found by writing out the second form `eq:adsr` gives, which nobody had.
  The other choices of transition, and the options of the mixing, the
  normalizing, the panning, `fir` and a session's ramps, were then measured
  against their docstrings, and do what they say.
- **The count of the article's equations left out half of them.** "46 of
  47" was of the labels that begin with `eq:`. The article labels 89: the
  waveforms, the glissandi, the vibrato, the tremolo and the signals of AM
  and FM were not counted, and few tests named them, though the package's
  samples turned out to be right. 87 are cited now. One is not
  implemented, the symmetric scales, and one is a schema.
- **The article has more errors than were on record,** found by reading its
  89 equations as they are typeset beside the tests that cite them. Some of
  those tests checked a corrected form without saying so.
- **The docstrings did not all name their equations,** where README and the
  site said they did: 17 of the 46 then checked were in no routine's. Every
  equation the package computes is now, and a test holds it.
- **Documents had outlived what they described.** `RECONCILIATION.md`
  counted 12 equations checked long after there were more,
  `DISCREPANCIES.md` offered as a patch the errata the article has since
  published, and `ASSESSMENT.md` gave closed issues as open and an import
  time that no longer depended on matplotlib.
- **A third departure in `eq:reconsCompleta`.** The errata list where its
  sum stops; `DISCREPANCIES.md` and the test of that equation did not, and
  do now.
- **Claims about listeners.** The stimuli's docstrings said in places what
  a sound does to whoever hears it. They say what is in the signal, or
  what SSTIM says.
- **What was missing.** Pages on how the fidelity is checked and on common
  problems; the reference of the MCP server's tools as Python; how to add
  a recipe; a See Also in 44 docstrings; and signatures that name a
  default table rather than print it.

What it found and did not do is in [Open tasks](#open-tasks).

## Completed: every option against its equation, 2026-12-23

The linear `adsr` had been wrong behind a default that was right, so every
option of every routine that computes a sound was compared with its
equation, computed apart from the package. The options agreed but for
five, and the comparison is now `tests/test_documented_equations.py`.

- **Five more defects, each at an edge.** A table was read an entry late
  below a phase of zero, by a cast that goes towards zero where `eq:lut`
  has a floor; `trill` dropped a last note that ended on a fraction of a
  sample; `cross_fade` overlapped a sample more than it faded, over the
  same fractions; rounding in binary made some of `isochronic_tones`'
  pulses a sample longer than others; and `localize2` did not move the
  highest component of a sound of an odd length. The reference has the
  first one too.
- **A test had the first one's mistake.** It computed the entry it expected
  with the cast the code used. It was found when the mutation audits
  stopped on it. The entries are written out now.
- **Docstrings described equations in words.** The seven stimuli, the
  localizations, the fades and the normalizations were among them. Each
  displays its equation, and a test names the 18 routines that have none
  to display, with the reason. Writing them out found the formula for
  tuplets in `rhythm_to_durations` to be another case's.
- **The article's equations have a page,** `docs/equations.rst`: each by
  its published number, what it states, and the routines that compute it.
- **`hrir` gives a measured response at the rate in use,** where it gave
  the samples of 44.1 kHz at any rate, which place a source elsewhere. The
  interpolation was measured over all 710 directions.
- **The symmetric scales are in `music.scale`,** so no equation the article
  labels is left out of the package.
- **The code added since 2.3.2 is in the mutation audits,** which found
  what its tests did not pin, among it the help and the refusals of
  `music-sonify`, a band of noise open below, and a tenor of 1 Hz.
- **Two checks run every week,** in a workflow no push waits for: the tests
  that read the KEMAR measurements, fetched each time, which had never run
  in CI, and the documentation's links, but for one page that refuses
  programs.

What it found and did not do is in [Open tasks](#open-tasks).

## Completed: a session written in parts, 2026-12-24

`StimulationSession.write` held the whole session several times over. Each
stimulus is now written once, as a function of the index of a sample, so
any run of its samples can be had alone; the frequency modulation, whose
phase accumulates, keeps the total it folded last, and the moving source
reads as far behind a part as the far ear hears it late. The session mixes
and writes parts of at most 2^20 samples, cut where NumPy's sum halves an
array, so that the mean it takes out is the whole's to the last bit. NumPy
before 2.3 cuts it elsewhere, and there the last digit can differ: with
1.26.4, none of the 53 million samples of a ten-minute file did, at 32 bits.

- 662 renders and files of before and after are the same byte for byte:
  every stimulus at three rates, sessions of all of them with both ramp
  shapes, WAV at its four depths and FLAC at two, normalized and not, with
  parts of three sizes.
- Ten minutes at 44.1 kHz, rendered and written, peaked at 2.7 GB for
  binaural beats and 3.0 for four stimuli in turn, and peak at 0.16 and
  0.31. An hour of each peaks at 0.13 and 0.25.
- A noise is drawn whole, since every sample of it depends on its length,
  and takes what it took: 2.8 GB for ten minutes in one phase. Splitting it
  into phases is documented.
- `render`, which returns the whole, is built from the same parts, and
  peaks at 0.6 GB for the ten minutes of beats, where it took 2.4.
- The mutation audits of the areas it changed, `export`, `stimuli`, `utils`
  and the localization filters, are to be run again: the numbers of their
  accepted mutants in `MUTATION_AUDIT.md` are those of the code before.

## Released: 2.4.0, 2026-12-24

What the reviews of 2026-12-22 and 23 corrected, the eight contributions of
the 20th and a session written in parts went out as 2.4.0. It is the first
version that GitHub built and uploaded, from its tag, as PyPI's trusted
publisher: PyPI has the wheel and the source distribution, each with the
attestation of commit `f36b0e0`. The release gate passed whole on that
commit, as did every CI job. Its first run had stopped at the subjects,
because python.org's Python 3.14 has no certificates on a Mac until they are
installed, and `verify_subjects.py` alone did not use certifi's; it does
now. GEMET gave no answer, and its subject was confirmed in Zenodo's copy.
Zenodo archived the release as 10.5281/zenodo.25614157.

## Completed: the open tasks that needed nobody else, 2026-12-25

What the list above asked for that needed no decision, no listener and no
account. `CHANGELOG.md` has an entry for each that changed the package:

- **The old site leads here.** `pythonmusic.github.io`, which search
  engines still gave for the package, redirects to the documentation.
- **Tables read between their entries, when asked.**
  `set_table_reading("linear")`, off by default, takes what a sine strays
  from its frequency from 79 dB below it to 165.
- **A waveform from a recording,** the first half of
  [#3](https://github.com/ttm/music/issues/3): `waveform_from_recording`.
- **A tuning held as an ambience,** `tuning_ambience`, which closed
  [#1](https://github.com/ttm/music/issues/1).
- **Types on every function,** which `mypy` requires now, and one name,
  `sonic_vector`, for a sound in every signature.
- **Python 3.15,** and one line, `pip install -e '.[dev,docs]'`, for all
  that the checks need.
- **Bells of two digits told apart** by `print_peal`. Ringers write 0, E
  and T for the tenth to the twelfth, which the numbers here, counted from
  0, would clash with, so a space parts them instead.
- **The singer's voices.** Praat's overlap-add starts each pulse on a whole
  sample, and at the 22,050 Hz espeak speaks at, a period of the G below
  middle C lasts 112.5: the "period-doubled" German "Ent" was that, and
  every held note had some of it. The pulses are laid down at 176,400 Hz,
  which takes what is none of the note's harmonics from about 21 dB under
  it to 34 or lower. Whisper hears the word lists as it did, 69 words of 192
  against 68 with its small model, and 101 against 103 with its
  large-v3-turbo. In eCantorix, the notes a syllable is held over are in
  tune, `melt` sings with espeak-ng, and flite's rms voice is warned of; and
  it sings the word of a line of one syllable, where it had sung the words
  "note track", a label abc2midi writes in the score's MIDI. CI's Ubuntu
  showed that one, by a note with no pitch in the middle of a held syllable,
  and what each singer says for a lyric was then compared mark by mark: a
  vowel that stands alone, as in "é-toi-le", is sung and not named, a pasted
  "I’ll" is not "ill", and Hindi keeps its vowels.
- **The article's errata,** offered in
  [ttm/mass#3](https://github.com/ttm/mass/pull/3).
- **All twenty-one mutation audits.** They found three defects, all
  mended: a line of notes read each of its waveform tables at the first
  one's length, a stimulus of no samples did not check its arguments, and
  the search for a recording's pitch could stop short. And they gave the
  reason why a bulk run had now and then called detected a mutant that no
  test detects, which `MUTATION_AUDIT.md` tells.
- **CI answers in a third of the time.** The validations by SSTIM's own
  client ran under coverage, in one job that took eighteen minutes where the
  others took three; they have a job of their own, without it.
- **How long a Python is supported,** decided on 2026-12-26 and written in
  the README: until keeping it holds something back, and then to the next
  minor release. 3.10 stays. It had its last release on 2026-10-01, but
  without it a few lines of the tests and of one example would be simpler,
  and none of the package's; and the newest NumPy and SciPy need 3.12, so CI
  would still test older ones on 3.11.

Left, with the reason: a pitch-synchronous overlap-add in NumPy, and vowels
from their spectra, are worth having only if they sound as good, which
takes listeners; SoundFont files, counterpoint and a computed head-related
transfer function wait for a use.

## Released: 2.5.0, 2026-12-26

What the open tasks of the day before brought went out as 2.5.0, with the
rule on how long a Python is supported. The release gate passed whole on
commit `6229252`, as did every CI job, and GitHub built and uploaded the
wheel and the source distribution from the tag. GEMET gave no answer again,
and its subject was confirmed in Zenodo's copy. Zenodo archived the release
as 10.5281/zenodo.25655814. The same day eCantorix's two latest fixes were
offered to the original, and the conda-forge recipe took a name of its own.

## Released: 2.6.0, 2026-12-30

A user of a browser's Python, or of Windows with NumPy 1, heard another
sound where a frequency was a whole number: samples are numbered in 64 bits
now. With it went the command `music`, by which the clients of the MCP
Registry start the server; the sound maker; and three pages that compute
published stimuli again. The suite ran in Chrome's own 32-bit Python, and
ten areas of the mutation audit were measured again. The release gate
passed whole on commit `fb82aed`, as did every CI job. On the first try the
type check failed, on the NumPy released that month, which the everyday
environment did not have. GEMET gave no answer, and its subject was
confirmed in Zenodo's copy. Zenodo archived the release as
10.5281/zenodo.25800065, and the MCP Registry lists it as
`io.github.ttm/music`. The same day the sound collection, 80 files that
`tools/sound_collection.py` made with 2.6.0, went to a record of its own,
10.5281/zenodo.25800371.

## Released: 2.6.1, 2026-12-31

The package is 2.6.0's, line for line: what changed is what people find.
A page checks the sound files of an experiment in the browser, another says
what can be ordered and reaches the author, and search engines are given
each page's title and description, since an index that held PyPI's page and
GitHub's held one of the documentation's 165. The release was for PyPI's
page, which changes only with a version and still led to another project's
contact form. The gate passed whole on commit `635b639`, as did every CI
job. A subject was confirmed in Zenodo's copy again, its own vocabulary
giving no answer. Zenodo archived the release as 10.5281/zenodo.25819609.

## Released: 2.7.0, 2027-01-01

`music check` says whether sound files are what was asked for, and an AI
agent can ask the same of the MCP server. Released for the projects that
run `music` at every change: they install a version, as VibratoScope has
since the same day, and no version had the command. Trying it in the
installed-wheel check, which runs on Windows too, showed that a pattern
such as `*.wav` met other files there than elsewhere; names are now read
alike on every system. The gate stopped once, on the source distribution, which
lacked the headphone check's script that its tests read, and then passed
whole on commit `b1b8704`, as did every CI job. A subject was confirmed in
Zenodo's copy again, its own vocabulary giving no answer. Zenodo archived
the release as 10.5281/zenodo.25869184.

## Open after the September 2026 audits

What the audits found and did not fix, and why. Each is recorded where
the behaviour is, too.

- **eCantorix's defects are fixed in the fork, and offered upstream.**
  `ttm/ecantorix` at `music-4` reads its control files on Perl 5.26 and
  later, runs with the `perl` on PATH, finds espeak's data where espeak
  says it is, reports a failed render, keeps flite's renders out of
  espeak's cache, sings in tune the notes a syllable is held over, and
  never sings a label abc2midi writes beside the words; `setup_engine`
  clones that tag and, run again, brings to it an engine cloned at an
  earlier one. divVerent/ecantorix#11 offers the general fixes to the
  original, which still has the defects, #12 that of the held notes and #13
  that of the labels. `sing` keeps its workarounds, because an engine stays
  what it was until `setup_engine` is run again.
- **Singing is verified on macOS and in CI, not everywhere.** Both
  backends were run and measured on macOS, and the CI job sings with both
  on Ubuntu, with every effect. The engine's other extra voices (`poly`,
  `rubberband`, `mb-en1`, the last needing mbrola) are not offered through
  `effect`.
- **eCantorix's flite effect ignores the melody in flite's rms voice,**
  the one its own flite example sings with: every note comes out near
  90 Hz, 6.5 semitones flat at C3 and 18.5 at C4, measured 2026-10-01.
  In kal and slt it sings in tune, and the psola backend's flite effect
  sings in tune in all three. It is flite's own: rms says a syllable near
  one pitch, whatever pitch it is asked for. `sing` warns of it since
  2026-12-25.
- **The two backends are compared by pitch, length and time, not by
  ear.** `tools/compare_singing.py` measures what can be measured. On
  2026-09-30 eCantorix sang every note within five cents on macOS and ten
  on Ubuntu, in CI, and PSOLA within three on both; both lines were as
  long as their scores. PSOLA
  rendered each score in about a quarter of a second; eCantorix took from
  under a second, where its cache already held the syllables, to half a
  minute for a voice it had not met. Which sounds better, and which is
  easier to understand, is for listening to the WAVs it writes.
- **`Being.walk(method='straight')` does not wrap** where every other
  window does. A caller that walks off the grid gets an `IndexError`;
  wrapping would change what an existing caller gets. `stay` was
  changed, because what it read was not the window at all.
- **`Being`'s `intensity_octaves` may stop one short.** Its comment says
  its steps run from 10 dB to half a decibel; `range(1, 20)` stops at
  10/19 dB. Whether 20 was meant is not clear enough to change a table
  someone may read.
- **`interval("dim1")` is -1**, as the article's rule gives it, where the
  routines that measure upward refuse a negative interval.
- **`PlainChanges` does not read `hunts`.** It now warns. Laying hunts out
  another way needs a check that the peal still comes round, which was
  not written.
- **The legacy demonstration piece and the rest of `Being`'s tables are
  not pinned by tests.** A test of the piece would pin a performance, not
  a correctness; the spectra, the extended scales and the intensities
  have nothing to be checked against but themselves. `MUTATION_AUDIT.md` counts them as content.
- **The mutation audits are bounded and are not run in CI.** Each takes
  from seconds to ten minutes, measures its own sources against its own
  selection, and misses what mutmut cannot reach: decorated properties,
  work done at import, and on macOS any path that differs only in case.

## Other maintenance

- **Completed:** correct stale assessment and roadmap prose: interval
  naming exists;
  article coverage is 46/47; mypy checked 47 files; 13 examples ran.
  The assessment now describes the selected figures that are checked;
  expanding those checks remains optional follow-up work.
- **Completed:** refresh the local editable installation without changing
  dependencies. Its old `1.3.0.dist-info` made current code report 1.3.0
  outside the repository; after the release it reports 1.8.1 from either
  location.
  Published artifacts were unaffected.
- **Completed:** installed-wheel CI runs on Linux, macOS and Windows
  with Python 3.12, alongside the full Ubuntu Python 3.10–3.14 matrix and
  minimum-dependency job. Checkout, Python setup and Pages actions now
  use Node 24 releases.
- **Completed:** shape the notes in the documentation landing-page example,
  as the README and tutorial already do, to avoid raw concatenation clicks.

## Feature choices after correctness work

Stimulation interoperability was done from 2026-10-10 to 2026-10-15, with
RDF tooling in an optional extra
([#75](https://github.com/ttm/music/issues/75)). The other choices listed
here are in [Open tasks](#open-tasks), under the next real use.

Partial typing, legacy classes, the aliasing `note` keeps from MASS where
the band-limited routines are not asked for, and externally fetched
HRTF/singing resources remain documented limitations. Broad lint or typing
rewrites come after the demonstrated correctness issues.
