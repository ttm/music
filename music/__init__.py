"""Extreme-fidelity synthesis of musical elements, sample by sample.

The routines of the MASS framework, from the article "Musical elements in
the discrete-time representation of sound", and what has been built on
them: notes, envelopes, filters, noise, spatial audio, music theory,
change ringing, sensory stimulation and singing. Every routine returns a
numpy array of PCM samples. Those of the API reference are importable
from here, as ``music.note``, ``music.adsr`` or ``music.write_wav_mono``;
the oscillators for a pitch that moves are in ``music.core.synths``, and
SSTIM descriptions in ``music.stimulation.sstim``.

It is for work where the sound must be exactly what was specified:
science, art, teaching programming and sound, the testing of audio
software, and products. It renders offline, analyses nothing, learns
nothing, and makes no claim about what any sound does to a listener.

The tutorial and the reference are at https://ttm.github.io/music/.
Its development is supported by BioSynCare, https://biosyncare.com.
"""

from importlib.metadata import (PackageNotFoundError as _NotFound,
                                version as _version)

try:
    __version__ = _version("music")
except _NotFound:  # pragma: no cover - running from a checkout
    __version__ = "0.0.0.dev0"

# help(music) prints these under AUTHOR and CREDITS.
__author__ = "Renato Fabbri, Jacopo Donati"
__credits__ = "Developed with support from BioSynCare, https://biosyncare.com"

from ._rate import get_sample_rate, set_sample_rate
from ._reading import get_table_reading, set_table_reading
from .utils import (
    WAVEFORM_SAWTOOTH,
    WAVEFORM_SINE,
    WAVEFORM_SQUARE,
    WAVEFORM_TRIANGULAR,
    WAVEFORMS,
    amp_to_db,
    convert_to_stereo,
    db_to_amp,
    horizontal_stack,
    hz_to_midi,
    midi_to_hz_interval,
    midi_to_hz,
    mix_many_with_offsets,
    mix_many,
    mix_stereo,
    mix_with_offset_,
    mix_with_offset,
    mix,
    mix2,
    pan_transitions,
    pitch_to_freq,
    profile,
    resolve_stereo,
    rhythm_to_durations,
    waveform_table
)
from .core import (
    band_pass,
    bandlimited_note,
    band_reject,
    fraction_of,
    high_pass,
    localize_hrtf,
    low_pass,
    adsr_stereo,
    adsr_vibrato,
    adsr,
    am,
    cross_fade,
    fade,
    fir,
    gaussian_noise,
    iir,
    localize,
    localize2,
    localize_linear,
    loud,
    louds,
    noise,
    render_oversampled,
    normalize_mono,
    normalize_stereo,
    note_with_doppler,
    note_with_fm,
    note_with_glissando_vibrato,
    note_with_glissando,
    note_with_phase,
    note_with_two_vibratos_glissando,
    note_with_two_vibratos,
    note_with_vibrato_seq_localization,
    note_with_vibrato,
    note_with_vibratos_glissandos,
    note,
    read_audio,
    read_wav,
    reverb,
    silence,
    stretches,
    tremolo,
    tremolos,
    trill,
    tuning_ambience,
    write_audio,
    write_wav_mono,
    write_wav_stereo,
    play_audio,
)
from .tables import PrimaryTables, waveform_from_recording
from .stimulation import (
    StimulationSession,
    StimulusPhase,
    amplitude_modulation,
    binaural_beats,
    frequency_modulation,
    isochronic_tones,
    modulated_noise,
    monaural_beats,
    spatial_motion,
)
from .singing import get_engine, make_test_song, setup_engine, sing
from .legacy import Being, CanonicalSynth, IteratorSynth
from .bonds import (Bonds, inversely_proportional, proportional,
                    stepped)
from .hrtf import (ELEVATIONS, KEMAR_URL, available_azimuths, hrir,
                   hrtf_dir, setup_hrtf)
from .sequencer import Sequencer
from .theory import (CHORDS, CONSONANCE, DIATONIC_STEPS,
                     HARMONIC_SERIES_AS_PRINTED,
                     MINOR_SCALES, MODES, SCALES, SEVENTHS,
                     SIMPLE_INTERVALS, SYMMETRIC_SCALES, TRIADS,
                     add_seventh, chord,
                     consonance, harmonic_series, interval,
                     interval_between, interval_names, invert,
                     mode_by_rotation, scale)

# The permutation and change-ringing structures are built from sympy's
# permutation groups, which the `structures` extra installs. They import it
# when a structure is built rather than when they are imported, so these
# names cost nothing at `import music` -- sympy was about half of it -- and
# stay importable without it, `from music import *` included; building one
# without sympy says what to install. They were deferred behind a module
# `__getattr__` for the import cost alone, which this made unnecessary.
from .structures import (bell_tuning, dist, GenericPeal,
                         InterestingPermutations, Peals, PlainChanges,
                         print_peal, transpose_permutation)

__all__ = [
    'Bonds',
    'get_sample_rate',
    'set_sample_rate',
    'get_table_reading',
    'set_table_reading',
    'ELEVATIONS',
    'KEMAR_URL',
    'available_azimuths',
    'hrir',
    'hrtf_dir',
    'setup_hrtf',
    'localize_hrtf',
    'CONSONANCE',
    'SIMPLE_INTERVALS',
    'consonance',
    'interval',
    'interval_between',
    'interval_names',
    'inversely_proportional',
    'proportional',
    'stepped',
    'CHORDS',
    'DIATONIC_STEPS',
    'HARMONIC_SERIES_AS_PRINTED',
    'MINOR_SCALES',
    'MODES',
    'SCALES',
    'SEVENTHS',
    'SYMMETRIC_SCALES',
    'TRIADS',
    'add_seventh',
    'chord',
    'harmonic_series',
    'invert',
    'mode_by_rotation',
    'scale',
    'band_pass',
    'bandlimited_note',
    'band_reject',
    'fraction_of',
    'high_pass',
    'low_pass',
    'WAVEFORMS',
    'WAVEFORM_SAWTOOTH',
    'WAVEFORM_SINE',
    'WAVEFORM_SQUARE',
    'WAVEFORM_TRIANGULAR',
    'waveform_from_recording',
    'waveform_table',
    'StimulationSession',
    'StimulusPhase',
    'amplitude_modulation',
    'binaural_beats',
    'frequency_modulation',
    'isochronic_tones',
    'modulated_noise',
    'monaural_beats',
    'spatial_motion',
    '__version__',
    'adsr_stereo',
    'adsr_vibrato',
    'adsr',
    'am',
    'amp_to_db',
    'Being',
    'bell_tuning',
    'CanonicalSynth',
    'convert_to_stereo',
    'cross_fade',
    'db_to_amp',
    'dist',
    'fade',
    'fir',
    'gaussian_noise',
    'GenericPeal',
    'get_engine',
    'setup_engine',
    'sing',
    'horizontal_stack',
    'hz_to_midi',
    'iir',
    'InterestingPermutations',
    'IteratorSynth',
    'localize',
    'localize2',
    'localize_linear',
    'loud',
    'louds',
    'make_test_song',
    'midi_to_hz_interval',
    'midi_to_hz',
    'mix_many_with_offsets',
    'mix_many',
    'mix_stereo',
    'mix_with_offset_',
    'mix_with_offset',
    'mix',
    'mix2',
    'noise',
    'render_oversampled',
    'normalize_mono',
    'normalize_stereo',
    'note_with_doppler',
    'note_with_fm',
    'note_with_glissando_vibrato',
    'note_with_glissando',
    'note_with_phase',
    'note_with_two_vibratos_glissando',
    'note_with_two_vibratos',
    'note_with_vibrato_seq_localization',
    'note_with_vibrato',
    'note_with_vibratos_glissandos',
    'note',
    'pan_transitions',
    'Peals',
    'pitch_to_freq',
    'PlainChanges',
    'PrimaryTables',
    'print_peal',
    'profile',
    'read_audio',
    'read_wav',
    'resolve_stereo',
    'reverb',
    'rhythm_to_durations',
    'silence',
    'stretches',
    'transpose_permutation',
    'tremolo',
    'tremolos',
    'trill',
    'tuning_ambience',
    'write_audio',
    'write_wav_mono',
    'write_wav_stereo',
    'play_audio',
    'Sequencer'
]
