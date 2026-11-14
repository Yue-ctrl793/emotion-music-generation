# Interpretable Symbolic Music Emotion Scoring

This repository contains the core code for an ongoing research project on
interpretable emotion analysis and controllable generation for symbolic piano
music. The current release focuses on a dataset-agnostic MIDI feature extractor,
arousal/valence classifiers, cross-dataset evaluation, and an interactive scorer.

The project studies two questions:

1. Which interpretable musical properties are associated with high/low arousal
   and valence?
2. How well do these relationships transfer between pop piano (EMOPIA) and
   classical piano performance (CP-WTC)?

## Pipeline

```text
MIDI
  -> 16 global interpretable features
  -> arousal and valence classifiers
  -> Q1/Q2/Q3/Q4 diagnostic scores
  -> evaluation, visualization, or candidate reranking
```

The canonical V4 extractor merges valid non-drum note events across tracks and
does not require melody, bass, texture, or chord track labels. It therefore
supports both single-track and multi-track piano MIDI.

## Global Features

The model-ready representation contains 16 features:

- **Timing and activity:** estimated tempo, note density, onset density, and
  rhythm irregularity
- **Dynamics:** mean velocity and velocity variability
- **Pitch and texture:** mean pitch, pitch range, active polyphony, and register
  spread
- **Tonality:** binary mode, continuous estimated mode tendency, and scale-tone
  ratio
- **Consonance:** duration-weighted pairwise consonance mean, standard deviation,
  and lower-tail (p10) value

See [`docs/feature_extractor_v4.md`](docs/feature_extractor_v4.md) for definitions.

## Repository Structure

```text
src/features/global_midi_extractor_v4.py    Feature definitions and extraction
scripts/extract_midi_features_v4.py         Batch extraction CLI
scripts/prepare_cp_wtc.py                   CP-WTC preprocessing and grouped splits
scripts/train_emopia_v4_internal_benchmark.py
scripts/train_cp_wtc_v4_grouped_cv.py       Piece-grouped nested evaluation
scripts/train_v4_cross_dataset_baselines.py EMOPIA, CP-WTC, and mixed baselines
scripts/evaluate_cp_wtc_v4_external_benchmark.py
scripts/analyze_v4_mixed_shap.py            Directional tree-model diagnostics
scripts/score_midi_emotion_v4.py            Command-line scorer
apps/emotion_scorer_app.py                  Interactive Streamlit demo
```

Raw datasets, processed MIDI files, experiment caches, and large historical
outputs are intentionally excluded from version control.

## Installation

Python 3.11 or 3.12 is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Extract Features

```bash
python scripts/extract_midi_features_v4.py \
  --input-dir path/to/midi \
  --output-csv outputs/features.csv \
  --sample-id-strategy relative
```

The output includes extraction status, errors, metadata, and all global
features. Failed files are retained in a separate CSV instead of being silently
dropped.

## Train Cross-Dataset Baselines

After preparing dataset-specific manifests and V4 feature tables:

```bash
python scripts/train_v4_cross_dataset_baselines.py \
  --emopia-features path/to/emopia_features.csv \
  --emopia-split-dir path/to/emopia_splits \
  --cp-features path/to/cp_wtc_features.csv \
  --cp-manifest path/to/cp_wtc_manifest.csv \
  --output-dir outputs/v4/cross_dataset_baselines \
  --model-dir models/v4/cross_dataset_baselines
```

The script compares Elastic Net, Random Forest, and Gradient Boosting for
separate binary arousal and valence tasks. CP-WTC performances are grouped by
composition to prevent the same work from appearing across train and test data.

## Score MIDI Files

Compact mixed-domain deployment models are included for demonstration. Joblib
artifacts should only be loaded from a trusted source.

```bash
python scripts/score_midi_emotion_v4.py \
  --input-dir path/to/midi \
  --output-csv outputs/scores.csv \
  --model-family all
```

The four quadrant scores are derived from two binary model outputs and should be
treated as ranking heuristics, not calibrated listener probabilities.

## Interactive Demo

```bash
streamlit run apps/emotion_scorer_app.py
```

The app accepts one or more MIDI files, extracts V4 features, compares Elastic
Net with Random Forest, displays the most supported quadrant, and provides a
lightweight audio preview.

## Selected Results

![Mixed Elastic Net coefficients](docs/assets/mixed_elasticnet_standardized_coefficients.png)

![Cross-dataset benchmark](docs/assets/internal_vs_external_benchmark.png)

![Random Forest SHAP directions](docs/assets/mixed_random_forest_shap.png)

These results are exploratory. Cross-dataset shifts, limited classical sample
size, label construction, and probability calibration remain important
limitations. Feature associations describe model behavior and do not establish
causal effects on perceived emotion.

## Data

- [EMOPIA](https://annahung31.github.io/EMOPIA/): pop-piano MIDI with quadrant
  emotion labels
- [CP-WTC](https://github.com/CPJKU/The-CP-WTC-Dataset): classical piano
  performances with continuous valence/arousal annotations

Please obtain each dataset from its official source and follow its license and
usage terms. No original dataset files are redistributed here.

