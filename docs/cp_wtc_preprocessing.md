# CP-WTC preprocessing

This project keeps the raw dataset in `CP-WTC/` and writes derived data to
`data/cp_wtc_processed/`. The preparation step does not run the compatible
v3 feature extractor and does not train a classifier.

## Verified local format

- Annotation columns: `pianist_name,pianist_id,short_name,mean_A,mean_V`.
- MIDI layout: `symbolic/midi/<Pianist>/<01..48>.midi`.
- Timestamp layout: one row per piece and six `MM:SS` cut points, ordered
  Schiff, Gould, Richter, Tureck, Hewitt, Gulda.
- The table contains end cut points for excerpts starting at zero. By default,
  the script adds one second to include the complete displayed final second.
  The separate two-second fadeout instruction concerns audio rendering and is
  not converted into additional MIDI content.

## Outputs

- `cp_wtc_manifest.csv`
- `midi_8bars/CPWTC_<piece>_<pianist>.mid`
- `preprocessing_config.json`
- `diagnostics/unmatched_annotations.csv`
- `diagnostics/unmatched_midi.csv`
- `diagnostics/invalid_timestamps.csv`
- `diagnostics/empty_or_short_excerpts.csv`
- `diagnostics/processing_errors.csv`
- `diagnostics/label_distribution.csv`
- `diagnostics/split_summary.csv`

The split is deterministic at piece level, so all six performances of one Bach
piece stay together. Continuous robust means are preserved. Binary columns use
1/0 and remain empty at an exact midpoint; companion label columns explicitly
record `high`, `low`, or `neutral`.

## Manual use

Audit paths and mappings without creating output:

```bash
python scripts/prepare_cp_wtc.py --dry-run
```

Create the processed dataset:

```bash
python scripts/prepare_cp_wtc.py \
  --cp-wtc-root CP-WTC \
  --output-root data/cp_wtc_processed
```

Use `--help` to inspect timestamp, split, overwrite, and logging options.
Review the manifest and every diagnostic table before running a separate
global feature-extraction step.

## Assumptions to review

- The local timestamp file provides one end cut point per performance rather
  than separate start/end fields, so the script uses start = 0.
- The default one-second end offset follows the file's “include full last
  second” note. Override it with `--timestamp-end-offset-sec` if a different
  convention is confirmed.
- The local dataset copy has no `symbolic/alignments/` directory. The script
  therefore assumes the transcribed performance MIDI uses the same seconds
  timeline as the recording. It does not invent an alignment correction:
  timestamps beyond MIDI duration, empty excerpts, and processing errors are
  written to diagnostics for manual review.
