# Quality assessment and known limitations

*A living record, not a point-in-time audit. What the code can measure
about itself is in **Figures**, below, written from the code at every
release; the section that matters most is **Known limitations** -- what
the package does not do, stated by the people who know.*

The first version of this file graded the repository once, in August 2026,
and was already stale four days later: it reported 125 tests at 61 % coverage
against a package that had 504 at 100 %. A snapshot that nobody updates
misrepresents the code it describes, and it undersells it in exactly the
places recent work improved. So this file is now kept current with the code.

Its figures were then quoted through the prose and checked against the
package on every push, by regular expressions over the sentences that held
them. That kept them true; it also made every change that added a test or
a line a change to this file as well, and a reflowed sentence a check that
silently stopped running. So the figures the code can measure are one
table, which `tools/assessment_figures.py` writes whole, and the prose
refers to it rather than restating it:

```console
python tools/assessment_figures.py           # report any drift
python tools/assessment_figures.py --write   # correct it
python tools/assessment_figures.py --fast    # the quoted figures alone
```

The release gate runs the complete check, so every released copy of this
file carries figures measured from that release; between releases the
table describes the last one, and says which. What prose still quotes
changes only when something meaningful does -- the version each of the
three living documents stamps itself with, here and in `RECONCILIATION.md`
and `DISCREPANCIES.md`, and the reconciliation register's counts wherever
they appear -- and `--fast` checks those on every push. The three stamps
all said 1.4.0 at 1.7.0, with every number around them correct and
current, because a stamp was the one figure the script never read.

The test count is what `pytest` collects rather than what passes. A few
tests skip when an optional external resource is absent -- the KEMAR
measurements `music.hrtf` reads, the singers `music.singing` drives -- so
the number that passes depends on the machine it ran on, and a figure that
does is not a figure. Everything collected that runs, passes.

## Figures

<!-- BEGIN FIGURES: written by `python tools/assessment_figures.py --write`; change the script, not the table. -->
Measured **2026-12-24**, at `music` 2.4.0.

| Figure | Value |
|---|---|
| Package | 67 modules, 21,887 lines |
| Public API | 133 names |
| Tests | 10,372 collected by `pytest`, in 36,584 lines |
| Docstring examples | 143 docstrings, each run as a doctest |
| Examples | 20 scripts, every one run by `tools/run_examples.py` |
| Line and branch coverage | 100 % of 5,491 statements and 1,880 branches: 0 statements missed, 0 branches taken only one way |
| Annotation coverage | 233 / 444 functions (52 %); 70 / 104 exported (67 %) |
| Docstring coverage | 262 / 284 public definitions (92 %) |
| Extended lint, `ruff check --select ALL music` | 3,791 findings, the largest kinds 827 quote-style, 570 missing argument annotations and 87 missing return annotations |
| `legacy/` | 1,255 lines |
<!-- END FIGURES -->

## How this was measured

The figures below come from running the code. The table combines the
latest suite checks with specialized measurements; the counts that change
with ordinary work are in **Figures**, written by the script, and the rest
are settled by the tests and tools each row names.

| Check | Command | Result |
|---|---|---|
| Test suite | `pytest -q` | **every test passes** that runs: doctest items marked `+SKIP` skip, and the tests that sing where their backend is not set up |
| Coverage | `pytest --cov=music --cov-branch --cov-fail-under=100` | **100 %** of lines and branches |
| Type check | `mypy music` | **clean**, every module |
| Lint | `ruff check music tests examples tools conftest.py` | **clean** |
| Lint, extended rule set | `ruff check --select ALL music` | counted in **Figures** |
| Annotation coverage | AST scan | in **Figures** |
| Docstring coverage | AST scan | in **Figures** |
| Docstring/signature agreement | `tests/test_docstring_signature.py` | every documented parameter exists, in signature order |
| Docstring cross-references | `tests/test_docstring_references.py` | every name a See Also or an example points at exists |
| MASS reconciliation | `tools/mass_reconcile.py` | **22 of 35 routines sample-exact**; 9 divergent with a stated reason, 4 where the reference does not run |
| Article coverage | `tools/article_coverage.py --strict` | **88 of 89 labelled equations** cited by a test; **all 88** that a test could settle |
| Documented equations | `tests/test_documented_equations.py` | every routine that computes a sound displays its equation, and its samples are that equation computed apart from the package, at each option: tables of random entries, three sample rates, lengths in exact fractions |
| Docstring examples | `pytest --doctest-modules` | **every one runs** but those marked `+SKIP` |
| Examples | `python tools/run_examples.py` | **every one runs** |
| Public API | `tests/test_public_api.py` | every export callable on its own defaults |
| Sample rate | `tests/test_sample_rate.py` | every export that takes a rate renders at the default rate exactly what it renders when handed it, and none declares a rate of its own |
| Deprecated names | `tests/test_deprecation.py` | each still works and warns; no export uses one itself |
| Warnings | `tests/test_warnings.py` | every route to each of the package's warnings names the caller's line, and the package warns only through the helper that finds it |
| Rendering artifacts | `tests/test_artifacts.py` | every render swept for clicks and DC offset; the steps that remain are registered with a reason, and the measures' blind spots are measured |
| Aliasing | `tests/test_artifacts.py` | a sine strays **1.2e-08** of its energy off the harmonics at any frequency; a sawtooth strays **24 %** at 10 kHz |
| Band-limited oscillators | `tools/benchmark_spectral_aliasing.py`, `tools/benchmark_oscillators.py` | `bandlimited_note`'s sawtooth strays **1.2e-16** at 10 kHz; at 10,001 Hz and 48 kHz, PolyBLEP's sawtooth **0.68 %** and square **0.73 %**, the mipmapped tables' sawtooth **1.3e-14**, and **9.3e-9** at 110 Hz |
| Oversampling | `tools/attribute_aliasing.py`, `tools/benchmark_dynamic_aliasing.py` | at 48 kHz, 4x takes the folded power of a wide FM from **-19 to -123 dB** of its signal, and of an abrupt gate from **-15 to -30 dB**; predicted from each signal's closed-form lines to within **0.2 dB** of the package's renders |
| Round-trip noise | `tests/test_artifacts.py` | **48 dB** at 8-bit, **121** at 16, **145** at 24, against what was written |
| Filter stability | `tests/test_artifacts.py` | every design's poles inside the unit circle across its whole parameter range |
| Degenerate parameters | `tests/test_degenerate.py` | **148** (routine, parameter) pairs set to zero, and below it: each works or is refused with a `ValueError` naming the parameter |
| Parameter pairs | `tests/test_degenerate.py` | every two numeric parameters of a routine together, at zero or a thousandth of their defaults: each pair works or is refused with a `ValueError` naming one of them |
| Methods | `tests/test_methods.py` | every public method taking arguments, called with ones that work and then with each at its edge -- zero, below, empty, stereo: each works or is refused with a `ValueError` naming the argument |
| Zero durations | `tests/test_degenerate.py` | every routine that takes a duration renders nothing for a zero one, in the shape it would otherwise have |
| Zero samples | `tests/test_degenerate.py` | every routine that takes a sample count renders nothing for a count of zero, likewise |
| Length, rate and pitch | `tests/test_properties.py` | **24 of 26** timed routines render exactly `duration * sample_rate` at four rates; the other two are registered |
| Composition | `tests/test_properties.py` | shapers commute, mixing associates, designed filters are linear; pieces survive a write and a read |
| Theory and structures | `tests/test_theory_properties.py` | conversions invert, interval names round-trip, the modes are one pattern rotated, a peal on `n` bells is `n!` rows one adjacent swap apart |
| Import cost | `import music`, warm, 3.12 | **~185-290 ms**, and no sympy in `sys.modules` |
| Archival subjects | `tools/verify_subjects.py --strict` | **17 of 19** resolve to the term they declare; 2 documented EuroSciVoc exceptions remain unverified |

`mypy` runs with `check_untyped_defs = true`, so it inspects function bodies
rather than skipping the unannotated ones — which is most of them. A clean
result here is a real result, not the vacuous one an earlier configuration
produced.

## Where it stands

| Grade | What earns it |
|---|---|
| **Exceptional** | Docstrings and scientific grounding: every equation of the article that the package computes is named by the routine that computes it, which a test holds, and `RECONCILIATION.md` now measures the correspondence routine by routine rather than asserting it |
| **Excellent** | Conceptual architecture; breadth of synthesis primitives; the release and archival process, which is reproducible and produces a citable DOI per version |
| **Very good** | Test suite and its coverage gate; Linux CI across Python 3.10–3.14 including a job pinned to the declared lower bounds; installed-wheel checks on Linux, macOS and Windows with Python 3.12 |
| **Good** | Curated flat public API; examples; published API reference; the sensory-stimulation toolkit, whose stimuli are each tested against the property that defines them rather than against their shape |
| **Needs work** | Annotation coverage, which **Figures** gives; the `legacy/` subpackage |

## Known limitations

The point of this file. Nothing here is a surprise defect; all of it is
either documented in the code or tracked in the issue list.

### Gaps the code names about itself

- **The head-related transfer function is a dataset the user fetches, not
  something the package models.** `localize`, `localize2`,
  `localize_linear` and `spatial_motion` say in their own notes that they
  carry neither the elevation of a source nor whether it is in front or
  behind: they model a head as two points on an axis, so azimuths of 90
  and -90 degrees render the same two channels, and a test asserts that
  they still do.

  `music.hrtf` closes that for callers who want it. `setup_hrtf()` fetches
  Gardner and Martin's KEMAR measurements -- 710 directions, freely
  redistributable, about 1.3 MB -- into the user's cache, `hrir()` reads
  one direction out of them, and `localize_hrtf` convolves a sound with
  the pair. A source in front and one behind differ by up to 0.37 in a
  sample of the left ear's response, on a scale where full scale is 1, and
  one at an elevation of 40 degrees from one at the horizon by up to 0.54.
  The tests that measure this skip where the measurements are not
  installed, which is every job a push waits for: there CI checks the
  reading, the two azimuth conventions, the nearest-angle search and the
  interpolation against a synthetic dataset in MIT's layout. A workflow
  that runs weekly fetches the measurements and tests them.

  What it is not is a model. The package computes no transfer function of
  its own, so a direction MIT did not measure is answered with the nearest
  one they did -- ten degrees of elevation, and five of azimuth at best.
  The measurements are of a mannequin, an approximation for any listener
  whose own ears differ. They are at 44.1 kHz, and `hrir` gives them at the
  rate in use, by interpolation: within 0.5 % of each response's largest
  gain, from 100 Hz to nine tenths of the lower of the two Nyquist
  frequencies, at every rate from 22,050 Hz up, over all 710 directions.
  And the geometric routines are untouched, so anything that used them
  before is unchanged.

- **One of the article's equations is not checked, and could not be.**
  `tests/test_article.py`, `tests/test_theory.py`, `tests/test_bonds.py` and
  `tests/test_filter_design.py` check routines against the article's
  numbered equations, citing each by the label its LaTeX source gives it,
  and `tools/article_coverage.py` measures the result across `body.tex`,
  `spectra.tex` and `notesInMusic.tex`: 88 of 89. `eq:vinculos` is a
  schema rather than a formula. `music.bonds` is where such a formula would
  go, and its tests check that place rather than a function the article
  declines to name. `docs/equations.rst` lists them all by the number the
  article gives each, with the routines that compute it.
- **An option can be wrong where the default is right.** Most of a
  routine's tests call it on its defaults or on round numbers. In
  December 2026 the linear form of `adsr` was found wrong that way, and
  then every option of every routine was compared with the equation in its
  docstring, which found five more faults: a table read an entry late below
  a phase of zero; isochronic pulses a sample longer than others; a
  cross-fade that overlapped a sample more than it faded; a trill a note
  short; and the highest component of a sound of an odd length, which
  `localize2` did not move. `tests/test_documented_equations.py` keeps the
  comparison.
  What it does not cover is what no equation here states: how a voice
  sounds, and whether an option should exist.
- **Nothing here says the article is right.** The tests establish that the
  package computes what the paper writes. Where the paper and the reference
  implementation disagree with each other, or where the paper disagrees
  with itself, `DISCREPANCIES.md` records which one the package follows and
  why. The errors of typesetting among them, found by reconstructing what
  the paper specifies, are in its
  [published errata](https://github.com/ttm/mass/blob/master/doc/errata.md).
- **The stimulation toolkit renders stimuli; it does not demonstrate that
  they do anything.** Every routine in `music.stimulation` is tested against
  the property that defines it — a binaural beat has no beat in either
  channel, an isochronic train gates at the rate asked for, an
  amplitude-modulated carrier puts its envelope where it said it would — and
  those tests are about the signal, which is all a synthesis library can
  speak to. Whether a 10 Hz stimulus entrains anything in a listener is a
  question for the literature the SSTIM terms point at, not for this
  repository. The `Music Therapy` subjects in `.zenodo.json` and the
  `Intended Audience :: Healthcare Industry` classifier say what the package
  is *for*; they are not evidence of efficacy, and nothing here should be
  read as clinical.
- **Two archival subjects cannot be confirmed from their identifiers.**
  `tools/verify_subjects.py --strict` queries MeSH and GEMET and compares
  their preferred labels with `.zenodo.json`: sixteen MeSH terms and one
  GEMET concept agree with the file. Earlier manual checks of the two
  EuroSciVoc identifiers received empty RDF graphs, without a preferred
  label. The tool does not query those identifiers; it lists the exact
  identifier/scheme/term triples as documented, unverified exceptions.
  Any additional unresolved subject or mismatched label fails the release
  gate. A vocabulary that gives no answer at all, as GEMET gave none while
  2.2.0 was released, is read in Zenodo's own copy of it, the entries the
  record's subjects link to, and the report names that copy as the
  source; a subject neither confirms still fails. The two exceptions
  remain a limit on the claim, not evidence that their terms are wrong.
- **An SSTIM description says what a stimulus is, not how to render it
  sample for sample elsewhere.** All seven stimuli, and a session of them,
  are written in SSTIM 0.21.0's terms and checked against its Full
  profile, and that checks the description: SSTIM fixes no oscillator,
  phase, gain, fade or random generator, so another engine can render a
  valid description differently and be right. Rendering one back sample
  for sample takes the package's own terms beside SSTIM's -- the
  generator, its arguments, the seed -- and the package's algorithms; a
  seed reproduces a noise in this implementation, with no contract
  across libraries. A description another tool wrote is read from
  SSTIM's terms, but what SSTIM has no term for -- a modulation's depth, a
  deviation, a ramp, a seed, a geometry, and the sample rate -- has to be
  given, and the render is then the package's; only a binaural or
  monaural beat needs nothing but the rate, and it can be rendered by a
  convention the reader names, zero phase and equal gains, that another
  engine could follow. A reader refuses an SSTIM term it does not render,
  such as a gain, so a richer description from elsewhere is refused
  rather than rendered as less than it says. A session is a plan, in the
  package's terms or, from a minute up, as SSTIM's own
  `SessionSpecification`, whose digest identifies the plan as the package
  writes it; it is never an `sstim:SessionInstance`, which would claim a
  delivery. And the bounds on reading Turtle, 2 MiB and 15,000 triples,
  are no sandbox: a small hostile file can exhaust the parser before its
  triples are counted. Issue #117 tracks what remains.

- **Notes concatenated raw click at the join, and whether they do
  depends on arithmetic rather than on anything musical.** A note ends
  wherever its phase lands and the next one opens at the bottom of its
  wavetable, so `horizontal_stack` of two raw notes steps -- by up to the
  full scale, against a largest step of 0.04 within a note. It happens
  only when the frequency and the duration do not multiply out to a whole
  number of cycles, which is why it is so easy to miss: 440 Hz for a
  quarter second is 110 cycles and joins cleanly, and 443 Hz for the same
  quarter second steps by 1.04. A chromatic scale from 440 Hz is whole
  cycles at the root and mid-cycle nearly everywhere else, so nine of its
  twelve joins clicked in the example the README opens with, which is the
  first code anyone here runs.

  This is what a bare oscillator does rather than a defect, and the
  envelopes are the answer: `adsr` runs a note to silence at both ends
  and the join falls to 1e-4. The README and the tutorial now shape their
  notes before stacking them and say why, and
  `tests/test_artifacts.py` measures both the raw seam and the shaped one,
  so neither can change without someone deciding to change it. What the
  package does not have is a routine that joins notes *without* an
  envelope -- no zero-crossing alignment, no automatic micro-fade at a
  seam. Found by the work of issue #76, since closed.

- **An oscillator asked for no frequency renders full-scale DC.** It
  never advances through its table, so it holds the value the table
  starts at, which for a bare note is the bottom of it: a constant -1.
  That is a DC offset of 1.0 against RMS, the worst there is. Seven
  routines do it -- `note` and its variants, and
  `frequency_modulation` -- and it is arithmetic rather than a defect: a
  frequency of zero has no cycle to advance through.

  It is listed because nothing looked at it for most of this work. The DC
  sweep examines what each routine renders on its *defaults*, so an
  offset that only appears for some input was outside it. The sweep over
  degenerate parameters now checks the mean as well, with these seven
  registered, so the class has somewhere to be recorded.

- **Mutation testing covers every module that defines anything, in
  twenty areas.** The audits change each module, one operation at a
  time: the 36 that 1.10.0 had, in sixteen areas, the SSTIM package and
  the band-limited oscillators added since, in two more, the four
  modules 2.0.0 added, with `music/__main__.py`, in a nineteenth, and
  the MCP server, with the command that turns a CSV into a melody, in a
  twentieth. All twenty areas are complete, with their surviving
  mutants individually reviewed. The modules in none only re-export.
  These tests exposed timing, gain, modulation, envelope-rate, phase,
  padding, naming, permutation and refusal defects that line and branch
  coverage had not revealed. `noises`, `stimuli` and `singing` were
  measured again on 2026-10-14: for the `seed` the first two took, and
  for the singing that went into 1.10.0 after its area was first
  measured -- the slower syllables, the held vowels, the vibrato and the
  accents -- whose tests could not tell 25 mutants from the code until
  tests were added for them. The SSTIM package was measured on
  2026-10-15, and its tests could not tell 394 of 3,020 mutants from the
  code: nothing pinned the form a description is written in or the
  plan's digest, so a change to either would have left every description
  written before it unreadable. Tests now pin both, and of 3,011 mutants
  the 111 left change only a refusal's wording or nothing at all. The
  band-limited oscillators, measured on 2026-10-16, let 159 of 619
  through, the most of any area: their tests measured spectra, and every
  Fourier coefficient of the frequency path, and PolyBLEP's sawtooth,
  could change without moving one. Tests now read their samples, against
  each waveform's closed form and PolyBLEP's own definition. Measured
  again on 2026-10-19 with the mipmapped tables, a cache had kept 105
  mutants of the tables' builders from ever running, and a decorator had
  kept `bandlimited_note`'s table filter out of reach; the tests clear
  both caches now, and of 965 mutants the 76 left change only wording or
  nothing at all.

  [MUTATION_AUDIT.md](MUTATION_AUDIT.md) records the scope, assertions,
  survivor IDs and reproduction command. The tool skips decorated classes
  and functions, so isolated adapters were needed to reach session
  methods and the one cached function; properties remain outside
  mutation scope. The measured results apply to those
  files and their selected tests. And an audit cannot see what the code and
  its test get wrong together: a test that one added expected a linear
  `adsr` to fall to -6 on its way to a sustain of -6 dB, as it did until
  2026-12-22, and another took the entry an oscillator reads by the cast
  that made it wrong below a phase of zero.

  **Every area was measured again for 2.0.0,** on 2026-10-29, over the
  code it ships. The runs found one defect, in the resampler this
  release added for singing at other rates, which halved a component at
  the new Nyquist frequency when it shortened a line; and tests too loose
  to see a change in much of what the release added -- refusals matched
  by their last words, a sweep that took any finite result for a render,
  a count of zero nothing reached. Both are fixed. A second review, on
  2026-10-31, changed code in ten areas, which were measured again; of
  15,646 mutants, the 1,015 left are reviewed in MUTATION_AUDIT.md, which
  gives each area's IDs now and why each is accepted.

- **The click measure is relative, so it is blind in fast passages.** A
  step counts as a click when it stands eight times over the median step
  of the block around it, which means how large a click must be depends
  on how fast the signal already moves. In silence any step is found; in
  a 110 Hz note it takes 9 % of full scale; in a 440 Hz note 36 %; and in
  a 4 kHz note **nothing is detectable at all**, since a sine there
  advances about 0.57 per sample and eight times that is past the ±1 a
  sample can hold. No threshold fixes the last case: where the signal's
  own steps are the largest steps available, a relative measure has
  nothing to compare against.

  So the sweep coming back clean means no render carries a seam-like or
  gate-like step -- which is what it was built to find, and what it did
  find: a full-scale step at a pan join, a delayed channel opening out of
  zeros, nine clicking joins in the README's own example, all of them
  standing 47 times or more over their neighbours. A click buried in a
  bright, fast passage it would not see. The figures above are measured
  by bisection and pinned, so the blind spot is a known quantity rather
  than an assumption.

  The DC measure has a smaller one: an offset below about 3 % of peak
  passes, since a shorter render's mean wanders on its own.

- **The synthesis aliases, and how much depends on the table and the
  note.** A wavetable is read sample by sample with nothing band-limiting
  it, so every partial above the Nyquist frequency folds back down and
  lands where it does not belong. A sine has one partial and nothing to
  fold: it strays 1.2e-08 of its energy off the fundamental at any
  frequency, which is the table read itself, and which
  `set_table_reading("linear")` takes away. The rich tables carry
  partials all the way up, and at 10 kHz a **sawtooth has 24 % of its
  energy away from any harmonic of the note being played** -- a
  triangular 1.5 %, a square 19 %. At 1 kHz the same three are 2.7 %,
  0.0016 % and 1.8 %.

  This is what the method costs rather than a defect in it. MASS
  specifies a table read at every sample, and a band-limited table is a
  different instrument. It is measured and pinned so that it cannot
  change unnoticed, and so that anyone rendering high notes from a rich
  table knows what they are getting.

  **The band-limited routines remove most of it, when asked.**
  `bandlimited_note` drops a table's partials above the Nyquist frequency
  for the note's pitch, which leaves a 10 kHz sawtooth 1.2e-16 of its
  energy off its harmonics, and holds only while the pitch does.
  For a pitch that moves, `bandlimited_frequency_path` fades each partial
  out near Nyquist; PolyBLEP corrects a sawtooth's or a square's edges,
  leaving 0.68 % and 0.73 % at 10,001 Hz and 48 kHz; and mipmapped tables
  leave 1.3e-14 there and 9.3e-9 at 110 Hz, giving up part of the top of
  the band for it. None of them bounds the sidebands fast modulation
  makes, which no count of instantaneous harmonics can.
  `render_oversampled` renders a whole generator at up to sixteen times
  the rate and decimates through a filter that stops everything from the
  Nyquist frequency up: at four times a wide FM's folded power falls from
  -19 dB of its signal to -123 dB, and at two to -119 dB, and the top
  tenth of the band goes with it. What folds past the higher rate's own Nyquist
  still folds -- an abrupt gate's falls only from -15 dB to -30 dB at
  4x, and 6 dB more with each doubling -- and a hard gate's edges are
  rounded. At 4x it takes about 30 ms a second of mono sound, 15 to 26
  times a direct render. `tools/attribute_aliasing.py` predicts each of
  these from the signal's closed-form line spectrum, and the package's
  renders match the prediction to 0.2 dB. A truncated harmonic series
  overshoots full scale near its edges, so a band-limited note needs
  headroom when written. Every figure here measures the signal: the
  listening pairs the tools prepare have not been listened to, which
  [#125](https://github.com/ttm/music/issues/125) is for. `note` and the
  rest are unchanged, so everything above still holds for them.

  Worth knowing about the measurement too: it is blind whenever the
  sample rate is a whole multiple of the frequency, since then the folded
  partials land on multiples of the fundamental and cannot be told from
  harmonics. A sawtooth at 100 Hz reads as clean as arithmetic allows and
  is not clean. A test keeps that written down.

  The same folding reaches a caller by a second route. Amplitude and
  frequency modulation put their sidebands exactly where the model says --
  a 5 kHz carrier modulated at 300 Hz is 4700, 5000 and 5300 and nothing
  else -- but a carrier near the top of the band swung wide puts sidebands
  past Nyquist, and those come back down too: an 18 kHz carrier swung by
  8 kHz shows partials below 10 kHz, which is the lowest the modulation
  could legitimately reach. Measured, not fixed by default;
  `render_oversampled` removes it when asked. Separately, at a deviation
  of kilohertz `frequency_modulation` puts about -50 dB of its signal
  elsewhere in the band, because its modulator is read from a table
  without interpolation; that falls 20 dB with each tenfold smaller
  deviation, to the -79 dB the carrier's own table leaves.
  `set_table_reading("linear")` interpolates both, and leaves less than
  -120 dB.

- **Writing normalizes unless told not to, so by default a file's level
  is not the render's level.** `write_wav_mono` runs `normalize_mono` over
  everything it is given: a passage at a hundredth of full scale and one
  at twenty-six times it both arrive at exactly full scale, so **a piece
  written a phrase at a time with the defaults is a piece whose dynamics
  are gone** -- each phrase comes back at the same peak. Stack the
  phrases and write once, or pass `normalize=False`, which writes the
  samples as they are and refuses one reaching past full scale rather
  than clipping it. Before that option, scaling by hand could not help:
  the writer undid it. All three tested.

- **The round-trip figures are not the ones the textbook formula gives,
  and the reason is the waveform rather than the file.** `6.02b + 1.76`
  is the signal-to-noise of a quantised full-scale *sine*; the default
  wavetable is triangular, whose RMS is `1/sqrt(3)` rather than
  `1/sqrt(2)`, which is 1.77 dB less signal for the same peak. Measured
  against the triangular figure instead, 8-bit lands at 48.1 against 48.2
  predicted and 24-bit at 144.6 against 144.5. Only 16-bit is an outlier,
  for the reason below.

  A separate and much smaller cost: a PCM integer is one code shorter on
  the positive side, so a sample above `(rail - 0.5) / rail` rounds to a
  code that does not exist and is clipped, losing up to a whole least
  significant bit. At eight bits that band is the top 0.4 % of the range
  and a note lands in it. It is worth knowing and it is not worth much:
  zeroing every rail-clipped error in a one-second note moves the 8-bit
  measurement by 0.06 dB. An earlier version of this file said it was
  what made that row read 48 dB, which it is not.

- **A note carries thirteen bits of amplitude by default, whatever the
  file says.** The default wavetable holds 16,384 entries but only 8,193 distinct
  values, every one a multiple of 1/4096. So a 16-bit file cannot lose
  anything a bare note has -- the round trip measures 121 dB where this
  waveform at this depth predicts 96 -- and a 24-bit file buys nothing at
  all.
  Anything that shapes a note afterwards, an envelope or a mix, leaves the
  grid behind; a bare note does not. Nor is it a finer triangle for it: a
  sample is up to an entry late. `set_table_reading("linear")` reads
  between the entries, which for a triangle is exact.

- **A zero duration renders nothing, and the refusal lives at the
  sinks.** Asking for no sound gives an empty array, in the shape the
  routine would otherwise have returned -- `(0,)` from a mono routine,
  `(2, 0)` from a stereo one -- and the sequence operations carry one
  through as the identity it is: `horizontal_stack` and `mix` pass it by,
  `adsr` shapes it into itself. So a caller building notes from computed
  durations need not filter the zeros out first, which is the part that
  goes wrong.

  Where an empty sound stops being something anyone can act on is at the
  sinks, and that is where it is refused: `normalize_mono` and
  `normalize_stereo` say there is nothing to normalize, which is what
  `write_wav_mono` and `write_wav_stereo` report too. Two routines are
  registered as refusing earlier and say why -- `reverb`, whose
  `first_phase_duration` makes a zero total a conflict between two
  parameters, and `rhythm_to_durations`, which returns durations rather
  than samples.

  This was a convention rather than a decision until it was written down,
  and it had drifted. Of the twenty-seven routines that take a duration,
  sixteen rendered nothing, five refused, four failed with a numpy
  message, and two rendered **two seconds of audio**. The two are the
  interesting ones -- every routine in `music.stimulation` sizes itself
  correctly and then renders with `note(number_of_samples=count)`, where a
  count of zero meant "not supplied", so an honest zero was laundered into
  the default on the way past. A count of zero is zero samples now, which
  `tests/test_degenerate.py` sweeps as it sweeps the zero duration.

- **An offset below one sample is discarded rather than rounded.**
  `mix_with_offset` takes seconds and delays by the whole samples they
  last, counted down, so half a sample is no offset at all, and a caller
  sweeping an offset finely gets a staircase rather than a sweep. Honest
  for a routine that only indexes, but it puts comb filtering and
  fractional delays out of reach this way. Pinned rather than fixed:
  rounding would be a different routine and resampling a much larger
  one.

### Scope and dependencies

- **A sound is held whole in memory,** but for two: what the band-limited
  oscillators render, which keep their phase from one call to the next,
  and what `StimulationSession.write` writes. A session's noise is still
  drawn whole, since it is the inverse transform of a spectrum as long as
  itself: ten minutes at 44.1 kHz peak at 2.8 GB, and as ten phases of a
  minute at 0.8, measured on 2026-12-24.
- **Singing needs external programs.** `music.sing` has two backends.
  The default, `psola`, needs espeak-ng and praat-parselmouth; without
  them `singing_demo.py` cannot run, so the CI job that runs the examples
  installs both. `backend="ecantorix"`, kept as the reference, is a Perl
  engine `setup_engine()` clones, at a pinned revision, into the user's
  cache directory; it needs `abc2midi`, `sox`, espeak and four Perl
  modules, which the requirements check names. Both sing eCantorix's
  effects, and the `flite` one needs `flite`.
  `test_singing_engine.py` skips each backend that is not set up. Both
  were run and measured on macOS, and a CI job sings with both on
  Ubuntu. Issue #5 tracks synthesis from per-phoneme spectra, which would
  still ask espeak-ng for the phonemes, and need nothing else.
- **PSOLA's syllable timing was chosen by a recognizer and one listener.**
  Since 2026-10-06 the psola backend says a syllable slower when its note
  is longer, holds the strong middle of its vowel for the rest, and sings
  a long note with a vibrato, which Whisper heard no less clearly. On the
  48-word lists of `tools/compare_singing_timing.py --words`, at four note
  lengths, `tools/score_singing_asr.py` had Whisper `small` hear 69 of 192
  words with it, 44 with the timing it replaced and 59 with eCantorix, and
  `large-v3-turbo` 106, 72 and 90; one listener heard it best in general,
  though not fantastic, and not always clearly better than the others. A
  recognizer trained on speech, with a language model, stands in for a
  listener and is not one. Its count is also fragile: eCantorix's sox
  dithers, so its recordings differ in their last bits from run to run,
  and that alone moved `small` between 56 and 61 of its words over three
  runs. The nucleus is found by energy, not by phonemes, so a loud voiced
  consonant or a diphthong's glide can be held instead of a vowel. Tests
  check pitch, duration, long-note sustain, that a note shorter than its
  syllable is sung as before, and that the experiment's `vibrato`, found
  by a search of its own, is the package's singer sample for sample.
  How a syllable held over several notes is sung -- said at espeak's own
  speed, its vowel held through its notes, gliding a tenth of a second
  from each to the next -- was chosen from measurements and spectrograms,
  on 2026-11-27, and no one has listened to it yet.
- **eCantorix misses the notes a syllable is held over.** It sings a
  held syllable as one saying bent from note to note, which its own
  documentation calls poor quality, and it writes each note's bend from
  the syllable's average pitch where sox reads each from where the last
  left it, so every note after the first is off by the first's distance
  from that average: the second note of "zing", in Amazing Grace, 213
  cents sharp. The syllables land on their notes; the fix is the
  engine's, in the fork, and is not made.
- **With espeak 1.48, PSOLA sings German "Ent" period-doubled.** In "Al-le
  mei-ne Ent-chen", Praat's pitch tracker finds that note at 98 Hz as well
  as at its 196 Hz, in every timing the experiment sings, the current one
  included, so the comparison measures it an octave or a fourth low.
  eCantorix, from the same espeak, does not, and with espeak-ng, which the
  package prefers, PSOLA sings it within a cent. Found on 2026-10-05; not
  yet explained.
- **Waveform tables are synthetic only.** No SoundFont or WAV-derived
  tables; issue #3.
- **matplotlib is an extra**, needed only by `PrimaryTables.draw_tables()`,
  which imports it when it runs.
- **The structures need sympy, which is an extra.** The permutation and
  change-ringing structures cannot be written without reimplementing a
  permutation group, and two exported signatures take and return sympy
  `Permutation` objects, so it is part of their API rather than an
  implementation detail. But it is the largest dependency, about 74 MB
  with its mpmath, and most callers never touch a peal, so
  `pip install 'music[structures]'` installs it, with termcolor and
  colorama for `print_peal`. The structures import it when one is built,
  so every name imports without it, `from music import *` included, and
  building one says what to install.

### Debt that is not breakage

- **Annotation coverage is incomplete**, in the package and across the
  exported API; **Figures** gives both. The
  package type-checks cleanly with bodies inspected, so this is missing
  documentation of intent rather than missing safety. What remains is not
  a matter of typing time: the functions still unannotated are the ones
  whose array parameters are genuinely permissive -- `array_like` really
  does mean lists as well as arrays here, which was checked -- and
  annotating them honestly needs `np.asarray` coercion through the
  bodies rather than a signature edit. Doing it by signature alone
  produced 583 mypy errors and was reverted.
- **The extended lint set reports thousands of findings** on `music/`,
  almost all stylistic; **Figures** counts them and their three largest
  kinds, quote style and missing argument and return annotations. The
  configured set — `E`, `W`, `F` — is clean. The
  gap between the two is a deliberate choice about which rules earn their
  noise, not an oversight.
- **`legacy/`**, whose size **Figures** gives, is kept for
  `CanonicalSynth`, `IteratorSynth` and the `Being` class. It is covered
  and type-checked, but it is not where new work should go.

## No longer true

Items the previous version of this file listed as open, since closed. The
CHANGELOG carries the detail; this is only so the record does not read as
worse than the code.

- **A session was held whole to be written,** and several times over: ten
  minutes of binaural beats at 44.1 kHz peaked at 2.7 GB, and an hour
  would have taken six times that. `StimulationSession.write` renders in
  parts of at most 24 s, each stimulus going on from the sample it had
  reached, and the file is the same byte for byte. The ten minutes peak at
  0.16 GB, and so, within a tenth of a gigabyte, does an hour, measured
  on 2026-12-24.
- **Every routine defaulted its sample rate to 44,100 on its own.** A
  caller at any other rate had to pass it to every call, and a call that
  did not ran at 44.1 kHz without a word: the package did it to itself in
  the writers' fades, `cross_fade` and `reverb`. Every `sample_rate` now
  defaults to the rate `get_sample_rate` returns, which `set_sample_rate`
  changes, and `tests/test_sample_rate.py` holds every export to it and
  refuses a routine that declares a rate of its own.
- **`read_audio` lost a file's rate.** A 48 kHz file read and written back
  came out at 44.1 kHz, 9 % long and a semitone and a half flat. It gives
  the rate when asked, and warns when a file's differs from the default
  and was not asked for.
- **A count of zero samples was two seconds of sound,** in every routine
  that takes one, while a zero duration was nothing. Zero is zero now.
- **`cross_fade` faded the arrays it was given,** the one routine that
  changed its inputs; **`adsr` refused a stereo sound** with a numpy
  broadcast error; and **`play_audio` played nothing, silently,** without
  sounddevice, which no extra declared. All three fixed, and tested.
- **Parameters in milliseconds were named like the ones in seconds,** so
  `cross_fade(a, b, duration=0.5)` crossfaded over half a millisecond. They
  end in `_ms`, and the old names still work and warn.
- **Names could not be retired.** Second names such as `mix2` were kept
  bound with nothing telling their callers to move. They warn now, and
  CONTRIBUTING.md says when one may go.
- **`pip install music` installed a computer algebra system,** and
  importing the peals replaced `sys.stdout` for the whole process. sympy
  is the `structures` extra, and `print_peal` changes nothing outside
  Windows.

- **Three parameter combinations escaped the 1.8.0 suite.** The
  September 2026 review found shared stereo normalization exceeding full
  scale for differently offset channels, export fades timed at 44.1 kHz
  regardless of the output rate, and session ramps that failed or lost
  their closing fade when phases were short. Version 1.8.1
  fixes these with tests of exported samples, fade timing, and
  competing ramps. [ROADMAP.md](ROADMAP.md) records the reproductions and
  validation; [MUTATION_AUDIT.md](MUTATION_AUDIT.md) records the completed
  targeted audit and the test gaps it closed.

- **`core/functions.py` was never the file the claim rested on.** This
  entry, and the roadmap in `README.md`, named a 123-line file holding three
  routines. The reference is `src/aux/functions.py` in ttm/mass: 2,997 lines
  and 35 routines, which map onto the whole of `music/core/` and parts of
  `music/utils.py`. The line came from `notes.md`, written before the split
  into `synths/` and `filters/` that the same file's next bullet proposed.
  `RECONCILIATION.md` is the comparison that entry was asking for, and
  `tools/mass_reconcile.py` fails when the register in it disagrees with
  what it measures. Issue #67.
- **Two exported routines multiplied their frequency contour by the wrong
  thing.** `note_with_vibratos_glissandos` and
  `note_with_vibrato_seq_localization` had collapsed the reference's two
  accumulators into one name, so each vibrato discarded the one before it
  and each appended its own concatenation back into the list it was
  concatenating. Both returned an array of the expected length with 99.9 %
  of its samples wrong, which is why the suite never noticed. Found by the
  reconciliation, and now covered by it.
- **Ninety-two docstring cross-references pointed at names that do not
  exist.** `note` said `See Also: V, T` and its example called `H` — MASS's
  names for `note_with_vibrato`, `tremolo` and `horizontal_stack`, none of
  which this package exports. Eight more examples had lost the `...` prompt
  on their continuation lines and were not parseable Python, and three
  called routines with the reference's parameter names. All corrected, with
  `tests/test_docstring_references.py` failing on any of them.
- **`music.profile` raised `NotImplementedError`.** Its body had been a
  commented-out sketch since it was written, so it was first an exported,
  documented function returning `None` while its docstring described a
  dictionary, and then one that raised. The docstring is now a description:
  the function sorts a namespace by what its names hold, measures every
  array in it, and reads each array as PCM samples or as parametrisation.
  Measurement and inference are kept in separate keys, and every guess
  carries the reason that produced it, because the rules the specification
  gave are heuristics and saying so is cheaper than being wrong quietly.
- **Three names reached `music.` that the package neither documents nor
  owns.** `typing.Any`, `typing.TYPE_CHECKING` and
  `importlib.metadata.PackageNotFoundError` were imported unaliased into
  `__init__.py`, so `music.Any` resolved, in an API this file calls
  curated. They are private aliases now, and `tests/test_public_api.py`
  fails on any name in the flat namespace that is neither in `__all__` nor
  a submodule.
- **The six defects in exported API** — including two functions that could
  never succeed and a systematic one-LSB gain error on every WAV the package
  had written — are fixed, with `tests/test_fidelity.py` pinning the
  properties that were wrong.
- **`legacy/` type errors**: gone; `mypy music` is clean.
- **Phase integration drifting on long renders**: the wavetable index was
  accumulated with `np.cumsum`, whose error grew with the render and grew
  in one direction -- 32 table entries of 16384 over an hour. All 14 sites
  now fold the running total into one table period as they go, and the
  error no longer grows with length: 2.0e-7 at five seconds and 2.1e-7 at
  a minute, against 3.6e-6 and 1.3e-2 before. Issue #102.
- **Three duplicate waveform table definitions**: `music.legacy.tables.Basic`
  is now an alias for `music.tables.PrimaryTables` rather than a third copy.
- **Two exported routines documented parameters that did not exist.**
  `note_with_vibrato` said `max_pitch_deviation` for `max_pitch_dev`, and
  `note_with_two_vibratos` said `secondary_vibrato_waveform_table` for
  `sec_vibrato_waveform_table`, so code written from the reference raised
  `TypeError`. Twenty-four defects of that family were fixed, and
  `tests/test_docstring_signature.py` now fails on any of them.
- **The two named peals, and `Being.walk`'s `perm-walk`.** All three
  raised `NotImplementedError`. `twenty_all_over` and
  `an_eight_and_forty` are implemented from the rules Tintinnalogia
  states and checked against the tables it prints; `perm-walk` is a
  reconstruction, and says so.
- **`gaussian_noise` could not take a fractional duration**, having kept
  its sample count as a float. Found by annotating it.
- **`localize_linear`'s worked example moved nothing.** It passed
  `theta1=90, theta2=-90` and called it a pass from the left to the right,
  but this package measures azimuth from the ear axis, so both angles sit on
  the median plane and the example rendered two identical channels. Anyone
  who copied it got a mono sound in a stereo file. The example is corrected
  and the convention is now stated rather than left to be inferred — an
  instance of exactly what issue #67 exists to find, caught by writing a
  test that expected the documented behaviour and getting silence.
- **`setup_engine()` writing into `site-packages`**: it uses the user's cache
  directory, which survives an upgrade and works on a read-only install.
- **No published API docs**: they are at <https://ttm.github.io/music/>,
  built with warnings as errors on every push.
- **No CI**: lint, types and tests run on Python 3.10 through 3.14 on Linux,
  plus a job that installs the exact lower bounds `pyproject.toml` declares.
  Docs build on Python 3.12; installed-wheel checks use that version on
  Linux, macOS and Windows.

## Is anything perfect?

Still no, and the file this section used to name shows why.
`music/core/filters/reverb.py` is small, at 100 % coverage, fully
documented, and clean under both the default lint set and the type
checker. Until the review after 1.8.3 it also built its noise tail at
44.1 kHz whatever rate it was given, and nothing measured that. Coverage
says a line ran; it cannot say the line was right. The mutation audits
come closest to asking, and they cover the synthesis in twenty areas,
each against its own tests: not a whole-package score.
