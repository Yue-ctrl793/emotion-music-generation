# Symbolic Piano Emotion Scorer App

Run from the project root:

```bash
streamlit run apps/emotion_scorer_app.py
```

The app supports two input routes:

1. Upload one or more `.mid` / `.midi` files.
2. If locally available, load prepared high-score, low-score, and
   model-disagreement examples from prior generation experiments. These MIDI
   files are not distributed with the repository.

For each MIDI it:

- extracts the canonical 16 V4 global features;
- computes mixed-domain ElasticNet and Random Forest arousal / valence outputs;
- predicts the most likely quadrant for every uploaded MIDI;
- shows the two model predictions, consensus score, and agreement;
- renders a local WAV preview so the selected MIDI can be heard in the page;
- shows signed local ElasticNet feature contributions;
- allows the complete score and feature table to be downloaded as CSV.

The app does not run EMO-Disentangler itself, retrain a classifier, or treat model outputs as listener ground truth.

