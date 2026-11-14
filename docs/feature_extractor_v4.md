# Feature Extractor V4

## Purpose

V4 is the canonical dataset-agnostic global symbolic-music feature extractor
for emotion scoring and cross-dataset evaluation. It maps one complete MIDI
performance to one unified global feature vector. It contains no emotion
labels, dataset splits, pianist metadata, functional-track assumptions, or
generator-specific behavior.

Earlier internal extractors supported EMOPIA+ functional-track analysis and
later generator experiments. V4 does not add new music-theory features; it
migrates the latest global formulas into a neutral interface.

## Input policy

- Single-track piano MIDI: all valid non-drum notes are used.
- Multi-track piano performance: all non-empty, non-drum instruments are
  merged without relying on instrument or track names.
- Exact cross-track duplicates with identical onset, offset, pitch, and
  velocity are counted once. Duplicates within one track are preserved.
- Empty and metadata-only tracks do not contribute notes or instrument count.

`duplicate_note_events_removed` is extraction metadata, not a model feature.

V4 assumes that every note-bearing non-drum track belongs to the performance
being evaluated. Therefore, do not pass an EMOPIA+ functional-representation
file whose separate Chord track is an annotation rather than part of the
performance. For EMOPIA, use the original performance MIDI (for example the
EMOPIA 1.0 MIDI) or an already prepared Melody + Texture + Bass merge. This
boundary is intentional: V4 does not inspect track names to guess which notes
are annotations.

## Output schema

Identifier and status columns:

- `sample_id`
- `midi_path`
- `file_name`
- `extraction_status`
- `error_message`
- `duplicate_note_events_removed`

Basic and tonal metadata:

- `number_of_instruments`
- `duration_sec`
- `note_count`
- `key_source`
- `key_name`
- `midi_initial_key_signature`
- `midi_key_signature_change_count`
- `music21_estimated_key_name`
- `music21_key_correlation`
- `midi_music21_key_agreement`

Canonical numeric global features:

- `estimated_tempo`
- `global_note_density_per_sec`
- `global_onset_density_per_sec`
- `global_mean_velocity`
- `global_velocity_std`
- `global_rhythm_irregularity`
- `global_mean_pitch`
- `global_pitch_range`
- `mode_binary`
- `estimated_mode_continuous`
- `global_scale_tone_ratio`
- `global_polyphony_mean_active`
- `global_register_spread_mean`
- `global_pairwise_consonance_mean`
- `global_pairwise_consonance_std`
- `global_pairwise_consonance_p10`

Diagnostic alias:

- `global_pairwise_dissonance_mean`

The dissonance alias is exactly the negative of consonance mean. Never include
both columns in one model.

The current global-only arousal Random Forest uses a 13-column subset of the
numeric schema: all activity, dynamics, pitch, texture, and consonance columns
above except `mode_binary`, `estimated_mode_continuous`, and
`global_scale_tone_ratio`. V4 preserves those 13 names exactly.

## Key behavior

V3 core had one dataset-dependent branch: MIDI files inside an EMOPIA+ tree
could read external key annotations. V4 never reads sidecar annotations.
It uses whole-piece music21 estimation first and an embedded MIDI key-signature
event only as a fallback. This is necessary for the same extraction contract
to hold across datasets.

Consequently, `mode_binary`, `key_source`, `key_name`, and
`global_scale_tone_ratio` may intentionally differ between V3 EMOPIA+-aware
output and V4. Non-tonal values may differ only when V4 removes exact
cross-track duplicate notes or excludes empty instruments from the instrument
count. Otherwise the V3 core and V4 formulas are unchanged.

## Manual extraction

```bash
python scripts/extract_midi_features_v4.py \
  --input-dir <midi_folder_or_file> \
  --output-csv <output.csv>
```

Use `--sample-id-strategy relative` if different subdirectories contain files
with the same stem. Failures stay in the main CSV and are also written to
`<output_stem>_failed.csv` unless `--failed-csv` is supplied.

## Manual compatibility check

If an earlier extractor and its outputs are available locally, run it and V4
on the same small MIDI folder, writing two separate CSV files. Then compare
their common global columns:

```bash
python scripts/compare_feature_extractors.py \
  --old-csv <v3_core.csv> \
  --v4-csv <v4_global.csv> \
  --output-csv <v3_vs_v4_comparison.csv>
```

The comparison treats matching missing values as equal and uses configurable
absolute and relative tolerances for numeric values. Review tonal differences
and any rows where `duplicate_note_events_removed > 0` using the documented
V4 policies above.
