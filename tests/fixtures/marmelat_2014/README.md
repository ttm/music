From the supporting information of Vivien Marmelat, Kjerstin Torre, Peter J.
Beek and Andreas Daffertshofer, "Persistent Fluctuations in Stride Intervals
under Fractal Auditory Stimulation", PLoS ONE 9(3): e91949 (2014),
https://doi.org/10.1371/journal.pone.0091949, downloaded on 31 December 2026.

- `intervals_h05.csv` and `intervals_h09.csv`: the 256 intervals between the
  metronome's beats, for each of the 12 participants of Experiment 2 (a column
  each), in the conditions H05 and H09. From Data S1, the sheets `IOI H05` and
  `IOI H09`, where they are in milliseconds. Here they are in units of 1/300
  of a second, in which all are whole numbers.
- `beep_6000hz.csv`: the first 310 samples of `Exp1_ISO.mov`, from Audio S1,
  which has 6,000 a second.

They are licensed under CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/), and not under the licence of
this repository. `tests/test_walking_cues.py` compares what
`docs/recipes/walking_cues.rst` computes with them.
