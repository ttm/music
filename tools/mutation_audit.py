#!/usr/bin/env python3
"""Run one bounded mutation audit of this package in a scratch copy.

Install mutmut==3.7.0 into the development environment, then run:
    python tools/mutation_audit.py --area envelopes --revision HEAD

Each area names the files to mutate and the tests to judge them with; see
``AREAS`` below and ``--list-areas``. An area is deliberately small, because
the cost of a run is the test selection multiplied by the mutants, and
because the output worth reading is the surviving mutants rather than a
score. The default area is the one audited first, so the command recorded
in MUTATION_AUDIT.md keeps reproducing that run.

By default only committed files at the requested revision are used; the
optional working-tree overlay copies the selected area sources and tests into
that snapshot. The scratch tree, per-mutant results and surviving diffs are
retained outside the checkout. See MUTATION_AUDIT.md for each area's scope
and the dataclass adapter's limits.
"""
from __future__ import annotations

import argparse
import ast
import importlib.metadata
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time

ROOT = Path(__file__).resolve().parent.parent

#: Files the audit copies into the scratch tree besides the package and its
#: tests, because some selected test reads them: ``RECONCILIATION.md`` holds
#: the reference comparison, ``docs/`` the tutorial and API listing,
#: ``README.md`` the figures checked against the code, and ``examples/`` the
#: scripts a test runs to count their clicks.
SUPPORT = ['conftest.py', 'pytest.ini', 'tests/', 'tools/',
           'RECONCILIATION.md', 'docs/', 'README.md', 'examples/']

#: The bounded areas this runner knows how to audit. ``sources`` are mutated;
#: ``tests`` judge the mutants and must cover every line and branch of the
#: sources between them, or mutmut reports mutants no test reaches. Add an
#: area rather than widening one: see MUTATION_AUDIT.md.
AREAS = {
    # Audited 2026-09-16 with the 1.8.1 correctness patch.
    'export': {
        'sources': (
            'music/core/functions.py',
            'music/core/io.py',
            'music/stimulation/session.py',
        ),
        'tests': (
            'tests/test_documented_equations.py',
            'tests/test_session_in_parts.py',
            'tests/test_normalization.py',
            'tests/test_io_paths.py',
            'tests/test_io.py',
            'tests/test_audio_formats.py',
            'tests/test_fidelity.py',
            'tests/test_stimulation_session.py',
            'tests/test_mass_reconciliation.py',
            'tests/test_artifacts.py::test_the_quantizer_clips_rather_than_wraps',
            'tests/test_degenerate.py::test_writing_nothing_says_there_is_nothing',
            'tests/test_sample_rate.py',
            'tests/test_table_reading.py',
            'tests/test_deprecation.py',
            'tests/test_warnings.py',
            'tests/test_methods.py',
        ),
        'dataclass_adapter': 'music/stimulation/session.py',
    },
    # Oscillator timing: the notes, their vibratos and their glissandi.
    'oscillators': {
        'sources': (
            'music/core/synths/notes.py',
        ),
        'tests': (
            'tests/test_documented_equations.py',
            'tests/test_degenerate.py',
            'tests/test_properties.py',
            'tests/test_fidelity.py',
            'tests/test_artifacts.py',
            'tests/test_branches.py',
            'tests/test_public_api.py',
            'tests/test_article.py',
            'tests/test_stimulation.py',
            'tests/test_remaining_paths.py',
            'tests/test_audio_formats.py',
            'tests/test_bonds.py',
            'tests/test_hrtf.py',
            'tests/test_notes_extra.py',
            'tests/test_synths.py',
            'tests/test_seq_localization_pitch.py',
            'tests/test_seq_localization_spatial.py',
            'tests/test_seq_localization_edges.py',
            'tests/test_vibratos_glissandos_audit.py',
            'tests/test_doppler_audit.py',
            'tests/test_glissando_trill_audit.py',
            'tests/test_utils.py',
            'tests/test_mass_reconciliation.py',
            'tests/test_theory_properties.py',
            'tests/test_localize_linear.py',
            'tests/test_sequencer.py',
            'tests/test_spectral.py',
            'tests/test_filter_design.py',
            'tests/test_io_paths.py',
            'tests/test_legacy.py',
            'tests/test_stimulation_session.py',
            'tests/test_theory.py',
            'tests/test_filters.py',
            'tests/test_hrtf_dataset.py',
            'tests/test_normalization.py',
            'tests/test_tutorial.py',
            'tests/test_transition_methods.py',
            'tests/test_sample_rate.py',
            'tests/test_table_reading.py',
            # The old names of the two vibratos' parameters, which only
            # these tests give.
            'tests/test_deprecation.py',
            'tests/test_warnings.py',
            'tests/test_sample_counts.py',
            'tests/test_integer_width.py',
            'tests/test_finite_phases.py',
            'tests/test_table_types.py',
        ),
        'dataclass_adapter': None,
    },
    # The note-level amplitude envelopes: ADSR, fades and tremolo/AM.
    'envelopes': {
        'sources': (
            'music/core/synths/envelopes.py',
            'music/core/filters/adsr.py',
            'music/core/filters/fade.py',
        ),
        'tests': (
            'tests/test_documented_equations.py',
            'tests/test_degenerate.py',
            'tests/test_public_api.py',
            'tests/test_io_paths.py',
            'tests/test_properties.py',
            'tests/test_fidelity.py',
            'tests/test_branches.py',
            'tests/test_artifacts.py',
            'tests/test_remaining_paths.py',
            'tests/test_article.py',
            'tests/test_mass_reconciliation.py',
            'tests/test_legacy.py',
            'tests/test_filters.py',
            'tests/test_bonds.py',
            'tests/test_envelopes.py',
            'tests/test_notes_extra.py',
            'tests/test_mixing.py',
            'tests/test_audio_formats.py',
            'tests/test_theory_properties.py',
            'tests/test_tutorial.py',
            'tests/test_transition_methods.py',
            'tests/test_sample_rate.py',
            'tests/test_table_reading.py',
            'tests/test_deprecation.py',
            'tests/test_warnings.py',
            'tests/test_sample_counts.py',
            'tests/test_integer_width.py',
            'tests/test_finite_phases.py',
            'tests/test_table_types.py',
        ),
        'dataclass_adapter': None,
    },
    # The sensory-stimulation generators: beats, pulses, modulations and
    # motion. Selected from `pytest --cov-context=test`.
    'stimuli': {
        'sources': (
            'music/stimulation/stimuli.py',
        ),
        'tests': (
            'tests/test_documented_equations.py',
            'tests/test_session_in_parts.py',
            'tests/test_stimulation.py',
            'tests/test_stimuli_audit.py',
            'tests/test_degenerate.py',
            'tests/test_properties.py',
            'tests/test_public_api.py',
            'tests/test_artifacts.py',
            'tests/test_stimulation_session.py',
            'tests/test_sample_rate.py',
            'tests/test_table_reading.py',
            'tests/test_sample_counts.py',
            'tests/test_integer_width.py',
            'tests/test_finite_phases.py',
            'tests/test_table_types.py',
        ),
        'dataclass_adapter': None,
    },
    # Interaural time and intensity cues: fixed, per-frequency, moving
    # and convolved. Selected from `pytest --cov-context=test`.
    'localization': {
        'sources': (
            'music/core/filters/localization.py',
        ),
        'tests': (
            'tests/test_documented_equations.py',
            'tests/test_session_in_parts.py',
            'tests/test_localize_linear.py',
            'tests/test_localization_audit.py',
            'tests/test_hrtf.py',
            'tests/test_hrtf_dataset.py',
            'tests/test_fidelity.py',
            'tests/test_degenerate.py',
            'tests/test_branches.py',
            'tests/test_remaining_paths.py',
            'tests/test_article.py',
            'tests/test_mass_reconciliation.py',
            'tests/test_audio_formats.py',
            'tests/test_filters.py',
            'tests/test_properties.py',
            'tests/test_public_api.py',
            'tests/test_sequencer.py',
            'tests/test_stimulation.py',
            'tests/test_stimuli_audit.py',
            'tests/test_tutorial.py',
            'tests/test_sample_rate.py',
            'tests/test_warnings.py',
        ),
        'dataclass_adapter': None,
    },
    # Shared utilities: conversions, mixing, waveform tables, profiles and
    # rhythmic durations. Selected from pytest's per-test coverage contexts.
    'utils': {
        'sources': (
            'music/utils.py',
        ),
        'tests': (
            'tests/test_documented_equations.py',
            'tests/test_session_in_parts.py',
            'tests/test_branches.py',
            'tests/test_utils.py',
            'tests/test_mixing.py',
            'tests/test_remaining_paths.py',
            'tests/test_artifacts.py',
            'tests/test_degenerate.py',
            'tests/test_fidelity.py',
            'tests/test_envelopes.py',
            'tests/test_additional.py',
            'tests/test_transition_methods.py',
            'tests/test_sample_rate.py',
            'tests/test_table_reading.py',
            'tests/test_deprecation.py',
            'tests/test_warnings.py',
            'tests/test_sample_counts.py',
            'tests/test_integer_width.py',
            'tests/test_finite_phases.py',
            'tests/test_table_types.py',
        ),
        'dataclass_adapter': None,
    },
    # Filter design and application, loudness transitions, reverberation
    # and time stretching. Selected from full-suite per-test coverage.
    'filters': {
        'sources': (
            'music/core/filters/design.py',
            'music/core/filters/impulse_response.py',
            'music/core/filters/loud.py',
            'music/core/filters/reverb.py',
            'music/core/filters/stretches.py',
        ),
        'tests': (
            'tests/test_documented_equations.py',
            'tests/test_filter_design.py',
            'tests/test_filters_response.py',
            'tests/test_filters.py',
            'tests/test_filters_audit.py',
            'tests/test_artifacts.py::test_a_one_pole_design_is_stable_at_any_cutoff[0.49-high_pass]',
            'tests/test_artifacts.py::test_a_two_pole_design_is_stable_anywhere_in_its_grid[0.4-0.25-band_reject]',
            'tests/test_branches.py::test_stretches_rejects_a_non_positive_duration',
            'tests/test_article.py::test_iir_is_the_difference_equation_diferencas_writes',
            'tests/test_article.py::test_the_reverberation_is_the_two_periods_equations_p1rev_and_p2rev',
            'tests/test_article.py::test_the_reverberation_decays_by_exactly_the_curve_it_documents',
            'tests/test_degenerate.py::test_a_parameter_at_zero_does_not_quietly_add_a_bias[band_pass-bandwidth]',
            'tests/test_degenerate.py::test_a_parameter_at_zero_does_not_quietly_add_a_bias[high_pass-cutoff]',
            'tests/test_degenerate.py::test_a_parameter_at_zero_works_or_is_refused_clearly[band_reject-centre]',
            'tests/test_degenerate.py::test_a_parameter_at_zero_works_or_is_refused_clearly[reverb-duration]',
            'tests/test_degenerate.py::test_a_parameter_at_zero_works_or_is_refused_clearly[low_pass-cutoff]',
            'tests/test_fidelity.py::test_stretching_nothing_gives_nothing[shape0]',
            'tests/test_fidelity.py::test_loud_is_the_decibel_curve_it_documents',
            'tests/test_fidelity.py::test_loud_with_no_deviation_is_unity_gain',
            'tests/test_fidelity.py::test_reverb_decays_by_the_decibels_it_was_given',
            'tests/test_fidelity.py::test_stretches_gives_each_repeat_the_duration_it_asked_for',
            'tests/test_fidelity.py::test_every_stretch_lasts_exactly_its_duration',
            'tests/test_fidelity.py::test_stretches_squeezes_rather_than_truncates',
            'tests/test_mass_reconciliation.py::test_the_exact_cases_reproduce_the_reference',
            'tests/test_mass_reconciliation.py::test_the_package_runs_where_the_reference_cannot[FIR]',
            'tests/test_public_api.py::test_louds_pads_the_envelope_to_the_signal',
            'tests/test_public_api.py::test_sonic_vector_accepts_any_array_like[reverb]',
            'tests/test_public_api.py::test_stretches_resamples_to_the_requested_durations',
            'tests/test_tutorial.py::test_every_tutorial_block_runs',
            'tests/test_filters_audit.py::test_louds_pads_a_short_signal_with_silence',
            'tests/test_noises_audit.py::test_a_reverb_at_a_rate_below_the_noise_floor_still_has_a_tail',
            'tests/test_noises_audit.py::test_a_reverb_at_an_ordinary_rate_keeps_the_15_hz_floor',
            'tests/test_transition_methods.py',
            'tests/test_sample_rate.py',
            'tests/test_degenerate.py::test_zero_samples_render_nothing',
            'tests/test_degenerate.py::test_a_stereo_sound_is_shaped_or_refused_clearly',
            'tests/test_degenerate.py::test_an_envelope_shapes_each_channel_as_it_would_alone',
            'tests/test_degenerate.py::test_a_parameter_below_zero_works_or_is_refused_clearly',
            'tests/test_sample_counts.py',
            'tests/test_integer_width.py',
        ),
        'dataclass_adapter': None,
    },
    # Scales, modes, chords, intervals and the harmonic series of the MASS
    # companion paper. Selected from full-suite per-test coverage.
    'theory': {
        'sources': (
            'music/theory/chords.py',
            'music/theory/intervals.py',
            'music/theory/scales.py',
        ),
        'tests': (
            'tests/test_theory.py',
            'tests/test_theory_properties.py',
            'tests/test_theory_audit.py',
            'tests/test_degenerate.py::test_a_parameter_at_zero_does_not_quietly_add_a_bias[harmonic_series-partials]',
            'tests/test_degenerate.py::test_a_parameter_at_zero_does_not_quietly_add_a_bias[mode_by_rotation-kappa]',
            'tests/test_degenerate.py::test_a_parameter_at_zero_works_or_is_refused_clearly[harmonic_series-partials]',
            'tests/test_degenerate.py::test_a_parameter_at_zero_works_or_is_refused_clearly[mode_by_rotation-kappa]',
            'tests/test_public_api.py::test_export_runs_with_its_documented_defaults[chord]',
            'tests/test_public_api.py::test_export_runs_with_its_documented_defaults[harmonic_series]',
            'tests/test_public_api.py::test_export_runs_with_its_documented_defaults[mode_by_rotation]',
            'tests/test_public_api.py::test_export_runs_with_its_documented_defaults[scale]',
        ),
        'dataclass_adapter': None,
    },
    # Permutation families, the change-ringing peals built from them, and
    # the tuning of the bells that ring them.
    # Selected from full-suite per-test coverage.
    'structures': {
        'sources': (
            'music/structures/permutations.py',
            'music/structures/peals/base.py',
            'music/structures/peals/peals.py',
            'music/structures/peals/plain_changes.py',
            'music/structures/tuning.py',
        ),
        'tests': (
            'tests/test_structures.py',
            'tests/test_peals_named.py',
            'tests/test_structures_audit.py',
            'tests/test_additional.py::test_permutation_helpers',
            'tests/test_article.py::test_the_permutation_structures_satisfy_the_axioms_of_equation_groups',
            'tests/test_article.py::test_the_rotations_are_a_group_in_their_own_right',
            'tests/test_branches.py::test_a_generic_peal_acts_all_on_a_domain_it_is_given',
            'tests/test_branches.py::test_a_peal_acts_all_of_them_on_a_domain_it_is_given',
            'tests/test_branches.py::test_a_peal_acts_on_the_domain_and_peal_it_is_given',
            'tests/test_branches.py::test_even_odd_agrees_with_sympy_for_every_permutation',
            'tests/test_branches.py::test_generic_peal_needs_nelements_for_a_default_domain',
            'tests/test_branches.py::test_interesting_permutations_of_a_pair',
            'tests/test_branches.py::test_plain_changes_act_all_records_every_peal',
            'tests/test_branches.py::test_plain_changes_acts_on_a_given_domain',
            'tests/test_branches.py::test_plain_changes_acts_on_its_own_domain_by_default',
            'tests/test_legacy.py::test_set_size_and_set_perms_record_what_they_are_given',
            'tests/test_legacy.py::test_stay_accepts_a_numpy_domain',
            'tests/test_legacy.py::test_stay_falls_back_to_the_grid_when_no_domain_is_set',
            'tests/test_legacy.py::test_stay_permutes_the_domain',
            'tests/test_remaining_paths.py::test_perform_peal_builds_its_own_hunts_when_given_none',
            'tests/test_theory_properties.py::test_a_peal_becomes_a_melody_of_the_right_length',
            'tests/test_theory_properties.py::test_each_change_swaps_one_adjacent_pair',
            'tests/test_theory_properties.py::test_interesting_permutations_are_permutations',
            'tests/test_theory_properties.py::test_plain_changes_ring_every_row_once',
            'tests/test_theory_properties.py::test_transposing_a_permutation_shifts_what_it_moves',
            'tests/test_tutorial.py::test_every_tutorial_block_runs',
            'tests/test_import_cost.py',
            'tests/test_warnings.py',
            'tests/test_methods.py',
        ),
        'dataclass_adapter': None,
    },    # Coloured, Gaussian-band and silent noise. Selected from full-suite
    # per-test coverage.
    'noises': {
        'sources': (
            'music/core/synths/noises.py',
        ),
        'tests': (
            'tests/test_documented_equations.py',
            'tests/test_noises_audit.py',
            'tests/test_article.py',
            'tests/test_stimulation.py::test_full_depth_takes_the_noise_envelope_to_silence',
            'tests/test_stimulation.py::test_modulated_noise_puts_the_envelope_at_the_modulation_rate',
            'tests/test_stimulation.py::test_noise_colour_changes_the_spectral_tilt',
            'tests/test_stimulation.py::test_spatial_motion_can_move_a_sound_it_did_not_synthesize',
            'tests/test_stimulation.py::test_unmodulated_noise_is_the_bare_noise_bed',
            'tests/test_stimulation.py::test_zero_depth_leaves_the_noise_bed_alone',
            'tests/test_degenerate.py::test_a_gaussian_noise_refuses_a_band_with_nothing_in_it',
            'tests/test_degenerate.py::test_a_parameter_at_zero_does_not_quietly_add_a_bias',
            'tests/test_degenerate.py::test_a_parameter_at_zero_works_or_is_refused_clearly',
            'tests/test_degenerate.py::test_a_zero_duration_renders_nothing',
            'tests/test_degenerate.py::test_a_zero_duration_renders_nothing_down_every_branch',
            'tests/test_properties.py::test_a_noise_spectrum_describes_a_real_signal',
            'tests/test_properties.py::test_a_render_is_as_long_as_the_duration_and_rate_it_was_given',
            'tests/test_properties.py::test_a_whole_short_piece_renders_at_either_rate',
            'tests/test_properties.py::test_noise_renders_at_any_rate_including_an_odd_number_of_samples',
            'tests/test_properties.py::test_the_energy_in_the_samples_is_the_energy_in_the_spectrum',
            'tests/test_stimuli_audit.py::test_a_bare_call_renders_the_defaults_it_declares',
            'tests/test_stimuli_audit.py::test_a_one_sample_stimulus_is_one_sample',
            'tests/test_stimuli_audit.py::test_the_noise_and_the_orbit_honour_number_of_samples',
            'tests/test_stimuli_audit.py::test_the_noise_envelope_is_the_same_envelope_on_the_same_bed',
            'tests/test_stimuli_audit.py::test_unmodulated_noise_is_the_band_it_was_asked_for_at_its_rate',
            'tests/test_filters_audit.py::test_filter_defaults_keep_their_documented_sample_spans',
            'tests/test_filters_audit.py::test_reverb_applies_the_response_by_convolution',
            'tests/test_filters_audit.py::test_reverb_defaults_to_a_point_one_five_second_first_phase',
            'tests/test_filters_audit.py::test_reverb_with_no_first_phase_leaves_the_noise_random_stream_alone',
            'tests/test_fidelity.py::test_noise_colour_has_its_documented_spectral_slope',
            'tests/test_fidelity.py::test_numeric_noise_type_is_taken_as_decibels_per_octave',
            'tests/test_fidelity.py::test_reverb_decays_by_the_decibels_it_was_given',
            'tests/test_filters.py::test_a_one_sample_reverb_is_the_direct_sound',
            'tests/test_filters.py::test_reverb_minimal_operation',
            'tests/test_filters.py::test_the_reverb_tail_spans_the_band_at_any_rate',
            'tests/test_public_api.py::test_export_runs_with_its_documented_defaults',
            'tests/test_public_api.py::test_noise_accepts_a_numeric_gain_per_octave',
            'tests/test_public_api.py::test_sonic_vector_accepts_any_array_like',
            'tests/test_synths.py::test_gaussian_noise_takes_a_fractional_duration',
            'tests/test_synths.py::test_noise_and_silence_generation',
            'tests/test_synths.py::test_noise_no_warnings',
            'tests/test_synths.py::test_a_seed_draws_the_same_gaussian_noise_and_leaves_numpy_alone',
            'tests/test_synths.py::test_a_count_of_samples_is_the_duration_it_stands_for',
            'tests/test_artifacts.py::test_what_the_click_measure_can_and_cannot_see',
            'tests/test_branches.py::test_noise_rejects_an_unknown_colour',
            'tests/test_mass_reconciliation.py::test_the_package_runs_where_the_reference_cannot',
            'tests/test_tutorial.py::test_every_tutorial_block_runs',
            'tests/test_sample_rate.py',
            'tests/test_degenerate.py::test_zero_samples_render_nothing',
            'tests/test_sample_counts.py',
            'tests/test_integer_width.py',
        ),
        'dataclass_adapter': None,
    },
    # A tuning held as a drone: its samples, and what they are for.
    'ambience': {
        'sources': (
            'music/core/synths/ambience.py',
        ),
        'tests': (
            'tests/test_documented_equations.py',
            'tests/test_ambience.py',
            'tests/test_sample_counts.py',
            'tests/test_integer_width.py',
        ),
        'dataclass_adapter': None,
    },
    # The note sequencer: scheduling, per-note rendering and mixing.
    # Selected from full-suite per-test coverage.
    'sequencer': {
        'sources': (
            'music/sequencer.py',
        ),
        'tests': (
            'tests/test_sequencer_audit.py',
            'tests/test_remaining_paths.py::test_sequencer_applies_an_adsr_envelope',
            'tests/test_remaining_paths.py::test_sequencer_mixes_mono_and_stereo_notes_together',
            'tests/test_remaining_paths.py::test_sequencer_mixes_stereo_then_mono',
            'tests/test_remaining_paths.py::test_sequencer_places_a_note_in_space_and_writes_stereo',
            'tests/test_remaining_paths.py::test_sequencer_renders_a_vibrato_note',
            'tests/test_sequencer.py::test_a_note_cannot_start_before_the_sequence',
            'tests/test_sequencer.py::test_sequencer_basic_mono',
            'tests/test_sequencer.py::test_sequencer_stereo_spatial',
            'tests/test_sequencer.py::test_sequencer_write',
            'tests/test_sequencer.py::test_a_sequence_is_written_as_write_audio_writes_it',
            'tests/test_theory_properties.py::test_a_sequencer_puts_its_notes_where_it_was_told',
            'tests/test_tutorial.py::test_every_tutorial_block_runs',
            'tests/test_sample_rate.py',
            'tests/test_table_reading.py',
            'tests/test_methods.py',
        ),
        'dataclass_adapter': 'music/sequencer.py',
    },    # Bonds between a note's characteristics and its frequency. Selected
    # from full-suite per-test coverage.
    'bonds': {
        'sources': (
            'music/bonds.py',
        ),
        'tests': (
            'tests/test_bonds_audit.py',
            'tests/test_bonds.py',
            'tests/test_theory_properties.py::test_a_proportional_bond_is_the_line_it_describes',
            'tests/test_theory_properties.py::test_a_stepped_bond_takes_the_value_of_the_threshold_it_falls_under',
            'tests/test_theory_properties.py::test_an_inversely_proportional_bond_is_the_curve_it_describes',
            'tests/test_degenerate.py::test_a_parameter_at_zero_does_not_quietly_add_a_bias',
            'tests/test_degenerate.py::test_a_parameter_at_zero_works_or_is_refused_clearly',
            'tests/test_public_api.py::test_export_runs_with_its_documented_defaults',
            'tests/test_sample_rate.py',
            'tests/test_methods.py',
        ),
        'dataclass_adapter': None,
    },
    # The waveform tables PrimaryTables holds and draws. Selected from
    # full-suite per-test coverage.
    'tables': {
        'sources': (
            'music/tables.py',
        ),
        'tests': (
            'tests/test_waveform_from_recording.py',
            'tests/test_documented_equations.py',
            'tests/test_tables_audit.py',
            'tests/test_legacy.py',
            'tests/test_tables.py::test_draw_tables_plots_all_four',
            'tests/test_tables.py::test_draw_tables_says_what_to_install_when_matplotlib_is_absent',
            'tests/test_tables.py::test_primary_tables_delegates_to_the_one_generator',
            'tests/test_tables.py::test_primary_tables_holds_exactly_the_size_requested',
            'tests/test_tables.py::test_primary_tables_records_its_size',
            'tests/test_tables.py::test_primary_tables_shapes',
            'tests/test_remaining_paths.py::test_adsr_with_a_note_rendered_during_setup',
            'tests/test_remaining_paths.py::test_synth_still_modulates_with_its_defaults',
            'tests/test_remaining_paths.py::test_synth_without_vibrato_or_tremolo',
            'tests/test_remaining_paths.py::test_tremolo_envelope_applied_to_a_sonic_vector',
            'tests/test_branches.py::test_a_canonical_synth_keeps_tables_it_was_constructed_with',
            'tests/test_branches.py::test_a_canonical_synth_sets_up_with_the_tables_it_is_given',
            'tests/test_fidelity.py::test_every_table_source_agrees',
            'tests/test_methods.py',
        ),
        'dataclass_adapter': None,
    },
    # Reading and fetching the KEMAR head-related impulse responses.
    # Only the dataset tests reach it, on a synthetic copy.
    'hrtf': {
        'sources': (
            'music/hrtf.py',
        ),
        'tests': (
            'tests/test_hrtf_audit.py',
            'tests/test_hrtf_dataset.py',
        ),
        'dataclass_adapter': None,
    },
    # Writing the score for the eCantorix singing engine, and finding and
    # installing the engine. Selected from full-suite per-test coverage.
    'singing': {
        'sources': (
            'music/singing/bootstrap.py',
            'music/singing/paths.py',
            'music/singing/perform.py',
            'music/singing/psola.py',
        ),
        'tests': (
            'tests/test_singing_audit.py',
            'tests/test_singing_psola.py',
            'tests/test_singing.py',
            'tests/test_abc_notation.py',
            'tests/test_remaining_paths.py::test_make_test_song_sings_its_phrase',
            'tests/test_remaining_paths.py::test_sing_reports_a_missing_makefile',
            'tests/test_sample_rate.py',
        ),
        'dataclass_adapter': None,
    },
    # Stimuli and sessions as SSTIM descriptions: writing them, reading
    # them back, reading what other tools write, and the beat convention.
    # The tests are the SSTIM ones, whose coverage of these files is
    # complete on its own.
    'sstim': {
        'sources': (
            'music/stimulation/sstim/__init__.py',
            'music/stimulation/sstim/_capabilities.py',
            'music/stimulation/sstim/_others.py',
            'music/stimulation/sstim/_sessions.py',
            'music/stimulation/sstim/_stimuli.py',
            'music/stimulation/sstim/_vocabulary.py',
        ),
        'tests': (
            'tests/test_sstim_stimuli.py',
            'tests/test_sstim_sessions.py',
            'tests/test_sstim_others.py',
            'tests/test_sstim_inspect.py',
            'tests/test_sstim_io_limits.py',
            'tests/test_sstim_interop_cli.py',
            'tests/test_sstim_audit.py',
            'tests/test_sample_rate.py',
            'tests/test_table_reading.py',
        ),
        'dataclass_adapter': (
            'music/stimulation/sstim/_others.py',
            'music/stimulation/sstim/_sessions.py',
            'music/stimulation/sstim/_stimuli.py',
        ),
    },
    # Band-limited synthesis: the prefiltered static-pitch table, the
    # frequency path summed partial by partial, PolyBLEP's corrected edges,
    # mipmapped tables and oversampling around a whole generator. Selected
    # from full-suite per-test coverage.
    'bandlimited': {
        'sources': (
            'music/core/synths/bandlimited.py',
            'music/core/synths/frequency_path.py',
            'music/core/synths/mipmap.py',
            'music/core/synths/oversampling.py',
            'music/core/synths/polyblep.py',
        ),
        'tests': (
            'tests/test_documented_equations.py',
            'tests/test_alias_attribution.py',
            'tests/test_bandlimited.py',
            'tests/test_bandlimited_audit.py',
            'tests/test_frequency_path.py',
            'tests/test_mipmap.py',
            'tests/test_oscillator_benchmark.py',
            'tests/test_oversampling.py',
            'tests/test_polyblep.py',
            'tests/test_legacy_pitch_antialias.py',
            'tests/test_dynamic_aliasing_benchmark.py',
            'tests/test_polyblep_listening.py',
            'tests/test_spectral_benchmark.py',
            'tests/test_degenerate.py::test_a_parameter_at_zero_does_not_quietly_add_a_bias',
            'tests/test_degenerate.py::test_a_parameter_at_zero_works_or_is_refused_clearly',
            'tests/test_degenerate.py::test_a_zero_duration_renders_nothing',
            'tests/test_degenerate.py::test_a_zero_duration_renders_nothing_down_every_branch',
            'tests/test_properties.py::test_a_render_is_as_long_as_the_duration_and_rate_it_was_given',
            'tests/test_public_api.py::test_export_runs_with_its_documented_defaults',
            'tests/test_sstim_audit.py::test_the_oversampling_factor_asked_for_is_the_one_used',
            'tests/test_sstim_stimuli.py::test_oversampled_render_matches_the_manual_call',
            'tests/test_sample_rate.py',
            'tests/test_degenerate.py::test_zero_samples_render_nothing',
            'tests/test_sample_counts.py',
            'tests/test_integer_width.py',
        ),
        'dataclass_adapter': None,
        # bandlimited_note's table is filtered once a pitch and cached.
        'cache_adapter': ('music/core/synths/bandlimited.py',),
    },
    # The legacy synthesizers, the Being and the demonstration piece.
    # Selected from full-suite per-test coverage.
    'legacy': {
        'sources': (
            'music/legacy/CanonicalSynth.py',
            'music/legacy/IteratorSynth.py',
            'music/legacy/classes.py',
            'music/legacy/tables.py',
            'music/legacy/pieces/testSong2.py',
        ),
        'tests': (
            'tests/test_legacy_audit.py',
            'tests/test_legacy.py',
            'tests/test_integer_width.py',
            'tests/test_remaining_paths.py',
            'tests/test_branches.py::test_a_being_can_sequence_by_permutation',
            'tests/test_branches.py::test_a_being_refuses_a_way_of_sequencing_it_does_not_have',
            'tests/test_branches.py::test_a_canonical_synth_keeps_tables_it_was_constructed_with',
            'tests/test_branches.py::test_a_canonical_synth_sets_up_with_the_tables_it_is_given',
            'tests/test_sample_rate.py',
            'tests/test_methods.py',
        ),
        'dataclass_adapter': None,
    },
    # The default sample rate, the deprecation and warning helpers and the
    # structures' lazy sympy, which arrived after 1.11.0, and what
    # `python -m music` prints.
    'foundations': {
        'sources': (
            'music/_rate.py',
            'music/_reading.py',
            'music/_setting.py',
            'music/_deprecation.py',
            'music/_warn.py',
            'music/__main__.py',
            'music/structures/_sympy.py',
        ),
        'tests': (
            'tests/test_sample_rate.py',
            'tests/test_table_reading.py',
            'tests/test_deprecation.py',
            'tests/test_warnings.py',
            'tests/test_import_cost.py',
            'tests/test_sample_counts.py',
            'tests/test_integer_width.py',
            'tests/test_credits.py::test_python_m_music_lays_out_the_links_and_the_article',
            'tests/test_credits.py::test_python_m_music_works_in_a_checkout_that_is_not_installed',
            'tests/test_credits.py::test_music_mcp_starts_the_server_with_what_follows',
            'tests/test_credits.py::test_the_command_says_its_version_and_how_the_server_starts',
            'tests/test_check.py::test_music_check_is_the_package_s_command',
        ),
        'dataclass_adapter': None,
    },
    # Added with the MCP server, which renders for agents and measures
    # what it rendered; the measurements are what an agent checks a render
    # by, so they are what most needs a test to notice when they change.
    # `music-sonify` is one of its tools on a command line.
    'agents': {
        'sources': (
            'music/mcp.py',
            'music/sonify.py',
        ),
        'tests': (
            'tests/test_mcp.py',
            'tests/test_sonify_cli.py',
            'tests/test_check.py::test_an_agent_is_told_whether_a_file_is_what_it_asked_for',
        ),
        'dataclass_adapter': None,
    },
    # Added with `music check`: a check that passes what it should not is
    # worse than none. `test_docs_pages.py` compares its text with the
    # page's, which would notice any mutant for the wrong reason, so it is
    # not one of the tests here.
    'check': {
        'sources': (
            'music/check.py',
        ),
        'tests': (
            'tests/test_check.py',
            'tests/test_sound_checker.py',
        ),
        'dataclass_adapter': None,
    },
}


def _dataclass_decorator(node):
    """The ``@dataclass`` or ``@dataclass(...)`` decorating `node`, if any."""
    for decorator in node.decorator_list:
        target = (decorator.func if isinstance(decorator, ast.Call)
                  else decorator)
        if isinstance(target, ast.Name) and target.id == 'dataclass':
            return decorator
    return None


def expose_dataclasses(tree, relative_path):
    """Apply dataclass after each class so mutmut visits its methods.

    mutmut 3.7.0 skips decorated classes. This changes only the scratch
    copy: each class decorated with ``@dataclass``, bare or called, loses
    the decorator and is followed by ``Name = dataclass(Name)`` or
    ``Name = dataclass(frozen=True)(Name)``, so it is still the same
    dataclass before anything uses it. Property-decorated methods remain
    outside mutmut's scope.

    Only an area whose sources define decorated classes needs this:
    ``export`` for the session, ``sequencer``, and ``sstim``.
    """
    path = tree / relative_path
    source = path.read_text()
    lines = source.splitlines(keepends=True)
    classes = [node for node in ast.parse(source).body
               if isinstance(node, ast.ClassDef)
               and _dataclass_decorator(node) is not None]
    if not classes:
        raise SystemExit(f'dataclass adapter found no dataclass in '
                         f'{relative_path}')
    # From the end, so earlier line numbers stay put.
    for node in reversed(classes):
        decorator = _dataclass_decorator(node)
        text = ast.get_source_segment(source, decorator)
        applied = (f'{text}({node.name})' if isinstance(decorator, ast.Call)
                   else f'dataclass({node.name})')
        lines.insert(node.end_lineno, f'\n\n{node.name} = {applied}\n')
        if lines[decorator.lineno - 1].strip() != '@' + text:
            raise SystemExit(f'dataclass adapter no longer matches '
                             f'{node.name}')
        del lines[decorator.lineno - 1]
    path.write_text(''.join(lines))


def _cache_decorator(node):
    """The ``@lru_cache``, ``@lru_cache(...)`` or ``@cache`` on `node`."""
    for decorator in node.decorator_list:
        target = (decorator.func if isinstance(decorator, ast.Call)
                  else decorator)
        name = (target.attr if isinstance(target, ast.Attribute)
                else getattr(target, 'id', None))
        if name in ('lru_cache', 'cache'):
            return decorator
    return None


def expose_cached_functions(tree, relative_path):
    """Apply each cache after its function so mutmut visits the body.

    mutmut 3.7.0 skips decorated functions, as it skips decorated
    classes. This changes only the scratch copy: each top-level function
    decorated with a cache loses the decorator and is followed by
    ``name = lru_cache(...)(name)``, so it is cached, as before, before
    anything calls it.

    A cache also outlives the test that fills it, and mutmut forks each
    mutant's run from the process that ran the tests unmutated. The tests
    of a cached function must clear the cache, or a mutant of it never
    runs: ``bandlimited``'s do.
    """
    path = tree / relative_path
    source = path.read_text()
    lines = source.splitlines(keepends=True)
    functions = [node for node in ast.parse(source).body
                 if isinstance(node, ast.FunctionDef)
                 and _cache_decorator(node) is not None]
    if not functions:
        raise SystemExit(f'cache adapter found no cached function in '
                         f'{relative_path}')
    # From the end, so earlier line numbers stay put.
    for node in reversed(functions):
        decorator = _cache_decorator(node)
        text = ast.get_source_segment(source, decorator)
        lines.insert(node.end_lineno,
                     f'\n\n{node.name} = {text}({node.name})\n')
        if lines[decorator.lineno - 1].strip() != '@' + text:
            raise SystemExit(f'cache adapter no longer matches {node.name}')
        del lines[decorator.lineno - 1]
    path.write_text(''.join(lines))


def skip_trampolines(tree):
    """Let a warning name the caller's line past mutmut's trampolines.

    The package warns through ``music/_warn.py``, which names the first
    line outside the package. The trampoline mutmut 3.7.0 puts in front
    of each function it mutates is a frame outside the package, so in the
    audit a warning named mutmut's file, and the tests of where warnings
    point failed before the first mutant ran. This changes only the
    scratch copy: the trampolines' file joins the package among the
    frames a warning walks past.
    """
    from mutmut.mutation import trampoline
    path = tree / 'music' / '_warn.py'
    source = path.read_text()
    skipped = '_SKIPPED = (os.path.dirname(__file__) + os.sep,)\n'
    if source.count(skipped) != 1:
        raise SystemExit('trampoline adapter no longer matches '
                         'music/_warn.py')
    path.write_text(source.replace(skipped, skipped.replace(
        ',)', f', {trampoline.__file__!r})')))


#: What :func:`separate_temporary_folders` adds to the scratch copy's
#: conftest.py.
OWN_FOLDER = '''

_OWN_FOLDER = {}


def pytest_sessionstart(session):
    import tempfile

    parent = Path(__file__).resolve().parent / "temporary"
    parent.mkdir(exist_ok=True)
    _OWN_FOLDER[os.getpid()] = tempfile.mkdtemp(dir=parent)
    os.environ["PYTEST_DEBUG_TEMPROOT"] = _OWN_FOLDER[os.getpid()]


def pytest_unconfigure(config):
    import shutil

    shutil.rmtree(_OWN_FOLDER.pop(os.getpid(), ""), ignore_errors=True)
'''


def separate_temporary_folders(tree):
    """Give the tests of each mutant a temporary folder of their own.

    pytest keeps the temporary folders of all its runs in one, and as a
    run ends it removes the links left there that lead nowhere. mutmut
    runs the tests of many mutants side by side, and when two ended
    together both removed the same link: the second failed with an error
    of pytest's own, and its mutant was counted as detected, whatever its
    tests had found. It happened to about one mutant in two thousand. This
    changes only the scratch copy.
    """
    path = tree / 'conftest.py'
    source = path.read_text()
    if any(name in source for name in ('def pytest_sessionstart',
                                       'def pytest_unconfigure')):
        raise SystemExit('conftest.py has hooks of its own that the '
                         'adapter for temporary folders would replace')
    path.write_text(source + OWN_FOLDER)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--area', default='export', choices=sorted(AREAS),
                        help='which bounded area to audit (default: export)')
    parser.add_argument('--list-areas', action='store_true',
                        help='print each area with its sources, and stop')
    parser.add_argument('--revision', default='HEAD')
    parser.add_argument('--max-children', type=int, default=2)
    parser.add_argument(
        '--overlay-working-tree', action='store_true',
        help=('copy this area’s source and selected test files over the '
              'archive'))
    args = parser.parse_args()
    if args.list_areas:
        for name, area in sorted(AREAS.items()):
            print(name)
            for source in area['sources']:
                print(f'    {source}')
        return 0
    area = AREAS[args.area]
    sources, tests = area['sources'], area['tests']
    version = importlib.metadata.version('mutmut')
    if version != '3.7.0':
        raise SystemExit(f'expected mutmut 3.7.0, found {version}')
    revision = subprocess.check_output(
        ['git', 'rev-parse', '--verify', args.revision + '^{commit}'],
        cwd=ROOT, text=True).strip()
    archived = subprocess.check_output(
        ['git', 'archive', revision], cwd=ROOT)
    tree = Path(tempfile.mkdtemp(prefix='music-mutation-'))
    print(f'Auditing {args.area} at {revision}\nScratch tree: {tree}',
          flush=True)
    with tarfile.open(fileobj=io.BytesIO(archived)) as archive:
        archive.extractall(tree, filter='data')
    overlay = []
    if args.overlay_working_tree:
        paths = set(sources)
        paths.update(test.split('::', 1)[0] for test in tests)
        for relative in sorted(paths):
            source = ROOT / relative
            destination = tree / relative
            if source.is_dir():
                shutil.copytree(source, destination, dirs_exist_ok=True)
            elif source.is_file():
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, destination)
            else:
                raise SystemExit(
                    f'working-tree overlay path does not exist: {relative}')
            overlay.append(relative)
        print(f'Overlaid {len(overlay)} working-tree paths', flush=True)
    adapted = area['dataclass_adapter']
    if isinstance(adapted, str):
        adapted = (adapted,)
    for relative in adapted or ():
        expose_dataclasses(tree, relative)
    cached = area.get('cache_adapter', ())
    for relative in cached:
        expose_cached_functions(tree, relative)
    skip_trampolines(tree)
    separate_temporary_folders(tree)
    config = {
        'source_paths': ['music/'],
        'only_mutate': list(sources),
        'also_copy': list(SUPPORT),
        'pytest_add_cli_args': ['-o', 'addopts=', '-p', 'no:cacheprovider'],
        'pytest_add_cli_args_test_selection': list(tests),
        'max_stack_depth': -1,
        'use_setproctitle': False,
    }
    with (tree / 'pyproject.toml').open('a') as stream:
        stream.write('\n[tool.mutmut]\n')
        for key, value in config.items():
            stream.write(f'{key} = {json.dumps(value)}\n')
    start = time.monotonic()
    subprocess.run(
        [sys.executable, '-m', 'mutmut', 'run', '--max-children',
         str(args.max_children)], cwd=tree, check=True)
    elapsed = time.monotonic() - start
    subprocess.run([sys.executable, '-m', 'mutmut', 'export-cicd-stats'],
                   cwd=tree, check=True)
    stats = json.loads(
        (tree / 'mutants/mutmut-cicd-stats.json').read_text())
    results = {}
    for source in sources:
        metadata = tree / 'mutants' / (source + '.meta')
        results.update(json.loads(metadata.read_text())['exit_code_by_key'])
    report = {
        'area': args.area,
        'revision': revision,
        'python': sys.version,
        'mutmut': version,
        'elapsed_seconds': round(elapsed, 2),
        'configuration': config,
        'dataclass_adapter': list(adapted or ()),
        'cache_adapter': list(cached),
        'working_tree_overlay': overlay,
        'stats': stats,
        'exit_code_by_mutant': results,
    }
    (tree / 'audit.json').write_text(json.dumps(report, indent=2) + '\n')
    # These APIs are private, hence the version pin above.
    from mutmut.configuration import Config
    from mutmut.__main__ import get_diff_for_mutant

    os.chdir(tree)
    Config.ensure_loaded()
    with (tree / 'survivors.patch').open('w') as stream:
        for name, code in sorted(results.items()):
            if code == 0:
                stream.write(f'# {name}\n')
                stream.write(get_diff_for_mutant(name) + '\n')
    print(json.dumps(stats, indent=2))
    print(f'{elapsed:.1f} seconds; report and survivor diffs in {tree}')
    # A mutant that hangs has been detected: no suite that finishes
    # accepts it. `trill` accumulates samples in a while loop, so four of
    # its mutants run forever rather than returning a wrong answer, and
    # counting those as an incomplete run would fail every audit of that
    # file. A mutant that crashes the interpreter is detected too: the
    # singing resampler sizes its FFTs by arithmetic that, mutated, asks
    # numpy for buffers it dies allocating. The categories below are the
    # ones that really leave a mutant without a verdict.
    undecided = sum(value for key, value in stats.items()
                    if key not in ('killed', 'survived', 'total', 'timeout',
                                   'segfault'))
    if stats.get('timeout'):
        print(f"{stats['timeout']} mutant(s) timed out; a mutant that hangs "
              f"is detected, not surviving")
    if stats.get('segfault'):
        print(f"{stats['segfault']} mutant(s) crashed the interpreter; a "
              f"mutant that crashes is detected, not surviving")
    return 1 if undecided else 0


if __name__ == '__main__':
    raise SystemExit(main())
