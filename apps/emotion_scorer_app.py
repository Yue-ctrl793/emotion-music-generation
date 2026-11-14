"""Interactive V4 symbolic-piano emotion scorer.

Run from the project root with:

    streamlit run apps/emotion_scorer_app.py

The app uses the mixed-domain ElasticNet as an interpretable primary scorer and
the mixed-domain Random Forest as a nonlinear secondary check. Quadrant scores
are diagnostic ranking heuristics, not calibrated listener probabilities.
"""

from __future__ import annotations

import io
import sys
import tempfile
from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import pretty_midi
import streamlit as st
from scipy.io import wavfile


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features.global_midi_extractor_v4 import (  # noqa: E402
    GLOBAL_MODEL_FEATURE_COLUMNS,
    GlobalMidiFeatureExtractorV4,
)


MODEL_DIR = PROJECT_ROOT / "models/v4/cross_dataset_baselines/mixed/deployment_train_val"
DEMO_EXAMPLES = PROJECT_ROOT / "outputs/v4/generation_scorer_demo_120/listening_examples.csv"
MODEL_FAMILIES = ("elasticnet", "random_forest")
DISPLAY_NAMES = {"elasticnet": "ElasticNet", "random_forest": "Random Forest"}
QUADRANTS = ("Q1", "Q2", "Q3", "Q4")
QUADRANT_LABELS = {
    "Q1": "high arousal / high valence",
    "Q2": "high arousal / low valence",
    "Q3": "low arousal / low valence",
    "Q4": "low arousal / high valence",
}
FEATURE_LABELS = {
    "estimated_tempo": "Estimated tempo",
    "global_note_density_per_sec": "Note density / sec",
    "global_onset_density_per_sec": "Onset density / sec",
    "global_mean_velocity": "Mean velocity",
    "global_velocity_std": "Velocity variability",
    "global_rhythm_irregularity": "Rhythm irregularity",
    "global_mean_pitch": "Mean pitch",
    "global_pitch_range": "Pitch range",
    "mode_binary": "Mode (major=1)",
    "estimated_mode_continuous": "Estimated mode tendency",
    "global_scale_tone_ratio": "Scale-tone ratio",
    "global_polyphony_mean_active": "Active polyphony",
    "global_register_spread_mean": "Register spread",
    "global_pairwise_consonance_mean": "Consonance mean",
    "global_pairwise_consonance_std": "Consonance variability",
    "global_pairwise_consonance_p10": "Consonance p10",
}
COLORS = {
    "ElasticNet": "#2878B5",
    "Random Forest": "#D95F59",
    "Q1": "#2878B5",
    "Q2": "#D95F59",
    "Q3": "#737373",
    "Q4": "#59A14F",
}


st.set_page_config(
    page_title="Symbolic Piano Emotion Scorer",
    page_icon="🎹",
    layout="wide",
)
st.markdown(
    """
    <style>
    .block-container {padding-top: 1.5rem; padding-bottom: 2rem; max-width: 1450px;}
    [data-testid="stMetric"] {border-top: 2px solid #dedede; padding-top: 0.65rem;}
    [data-testid="stSidebar"] {border-right: 1px solid #e7e7e7;}
    .small-note {color: #606060; font-size: 0.88rem; line-height: 1.4;}
    </style>
    """,
    unsafe_allow_html=True,
)


def _positive_probability(model: object, matrix: pd.DataFrame) -> np.ndarray:
    classes = np.asarray(model.classes_)
    index = np.flatnonzero(classes == 1)
    if len(index) != 1:
        raise ValueError(f"Expected binary model classes containing 1; found {classes}.")
    return model.predict_proba(matrix)[:, int(index[0])]


def _quadrant_scores(arousal_high: float, valence_high: float) -> Dict[str, float]:
    return {
        "Q1": arousal_high * valence_high,
        "Q2": arousal_high * (1.0 - valence_high),
        "Q3": (1.0 - arousal_high) * (1.0 - valence_high),
        "Q4": (1.0 - arousal_high) * valence_high,
    }


@st.cache_resource(show_spinner=False)
def load_models() -> Dict[Tuple[str, str], object]:
    models = {}
    for family in MODEL_FAMILIES:
        for task in ("arousal", "valence"):
            path = MODEL_DIR / f"{family}_{task}.joblib"
            models[(family, task)] = joblib.load(path)
    return models


@st.cache_data(show_spinner=False)
def extract_uploaded_midi(file_name: str, midi_bytes: bytes) -> Dict[str, object]:
    suffix = Path(file_name).suffix.lower() or ".mid"
    with tempfile.NamedTemporaryFile(suffix=suffix) as handle:
        handle.write(midi_bytes)
        handle.flush()
        extractor = GlobalMidiFeatureExtractorV4(Path(handle.name))
        return extractor.extract()


@st.cache_data(show_spinner=False)
def extract_local_midi(path_text: str) -> Dict[str, object]:
    return GlobalMidiFeatureExtractorV4(Path(path_text)).extract()


def _synthesize_midi_preview(midi: pretty_midi.PrettyMIDI) -> bytes:
    """Render a lightweight piano-like WAV preview without an external soundfont."""
    sample_rate = 22050
    max_duration = 90.0
    duration = min(float(midi.get_end_time()) + 0.8, max_duration)
    audio = np.zeros(max(1, int(np.ceil(duration * sample_rate))), dtype=np.float32)

    for instrument in midi.instruments:
        if instrument.is_drum:
            continue
        for note in instrument.notes:
            start = max(0.0, float(note.start))
            if start >= duration:
                continue
            sounding_duration = max(0.03, min(float(note.end), duration) - start)
            rendered_duration = min(sounding_duration + 0.65, duration - start)
            sample_count = int(rendered_duration * sample_rate)
            if sample_count <= 0:
                continue
            time = np.arange(sample_count, dtype=np.float32) / sample_rate
            frequency = 440.0 * (2.0 ** ((int(note.pitch) - 69) / 12.0))
            wave = np.zeros(sample_count, dtype=np.float32)
            for harmonic, strength in ((1, 1.0), (2, 0.42), (3, 0.20), (4, 0.10), (5, 0.05)):
                if frequency * harmonic < sample_rate / 2:
                    wave += strength * np.sin(2.0 * np.pi * frequency * harmonic * time)
            attack = 1.0 - np.exp(-time / 0.004)
            decay = 0.28 + 0.72 * np.exp(-time / 1.15)
            release = np.ones_like(time)
            after_release = time > sounding_duration
            release[after_release] = np.exp(
                -(time[after_release] - sounding_duration) / 0.16
            )
            amplitude = 0.055 * (float(note.velocity) / 127.0) ** 1.35
            rendered = amplitude * attack * decay * release * wave
            start_sample = int(start * sample_rate)
            end_sample = min(start_sample + sample_count, len(audio))
            audio[start_sample:end_sample] += rendered[: end_sample - start_sample]

    peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
    if peak > 0:
        audio = np.tanh(audio * (0.88 / max(peak, 0.22)))
        audio /= max(float(np.max(np.abs(audio))), 1e-8)
        audio *= 0.92
    buffer = io.BytesIO()
    wavfile.write(buffer, sample_rate, (audio * 32767).astype(np.int16))
    return buffer.getvalue()


@st.cache_data(show_spinner=False)
def render_uploaded_midi(file_name: str, midi_bytes: bytes) -> bytes:
    del file_name
    return _synthesize_midi_preview(pretty_midi.PrettyMIDI(io.BytesIO(midi_bytes)))


@st.cache_data(show_spinner=False)
def render_local_midi(path_text: str) -> bytes:
    return _synthesize_midi_preview(pretty_midi.PrettyMIDI(path_text))


def score_feature_row(
    sample_id: str,
    midi_path: str,
    features: Dict[str, object],
    models: Dict[Tuple[str, str], object],
) -> pd.DataFrame:
    matrix = pd.DataFrame([{column: features.get(column, np.nan) for column in GLOBAL_MODEL_FEATURE_COLUMNS}])
    rows = []
    for family in MODEL_FAMILIES:
        arousal = float(_positive_probability(models[(family, "arousal")], matrix)[0])
        valence = float(_positive_probability(models[(family, "valence")], matrix)[0])
        quadrant_scores = _quadrant_scores(arousal, valence)
        row = {
            "sample_id": sample_id,
            "midi_path": midi_path,
            "model_family": family,
            "arousal_high_probability": arousal,
            "valence_high_probability": valence,
            "predicted_quadrant": max(quadrant_scores, key=quadrant_scores.get),
            **{f"{quadrant.lower()}_score": value for quadrant, value in quadrant_scores.items()},
        }
        rows.append(row)
    return pd.DataFrame(rows)


def elasticnet_contributions(
    features: Dict[str, object],
    models: Dict[Tuple[str, str], object],
    task: str,
) -> pd.DataFrame:
    pipeline = models[("elasticnet", task)]
    matrix = pd.DataFrame([{column: features.get(column, np.nan) for column in GLOBAL_MODEL_FEATURE_COLUMNS}])
    imputed = pipeline.named_steps["imputer"].transform(matrix)
    scaled = pipeline.named_steps["scaler"].transform(imputed)
    coefficients = pipeline.named_steps["model"].coef_[0]
    contribution = scaled[0] * coefficients
    frame = pd.DataFrame(
        {
            "feature": GLOBAL_MODEL_FEATURE_COLUMNS,
            "label": [FEATURE_LABELS.get(feature, feature) for feature in GLOBAL_MODEL_FEATURE_COLUMNS],
            "contribution": contribution,
        }
    )
    frame["abs_contribution"] = frame["contribution"].abs()
    return frame.sort_values("abs_contribution", ascending=False)


def load_demo_options() -> pd.DataFrame:
    if not DEMO_EXAMPLES.exists():
        return pd.DataFrame()
    frame = pd.read_csv(DEMO_EXAMPLES)
    keep = [
        "selection_reason",
        "target_quadrant",
        "candidate_id",
        "midi_path",
        "consensus_target_quadrant_score",
    ]
    frame = frame[keep].drop_duplicates(subset=["candidate_id", "selection_reason"])
    frame["absolute_path"] = frame["midi_path"].map(
        lambda value: str((PROJECT_ROOT / str(value)).resolve())
    )
    frame = frame[frame["absolute_path"].map(lambda value: Path(value).exists())]
    frame["display"] = frame.apply(
        lambda row: (
            f"{row['target_quadrant']} · {row['candidate_id']} · "
            f"{row['selection_reason'].replace('_', ' ')}"
        ),
        axis=1,
    )
    return frame


def probability_figure(scored: pd.DataFrame) -> go.Figure:
    plot_rows = []
    for _, row in scored.iterrows():
        name = DISPLAY_NAMES[row["model_family"]]
        plot_rows.extend(
            [
                {"Model": name, "Dimension": "High arousal", "Probability": row["arousal_high_probability"]},
                {"Model": name, "Dimension": "High valence", "Probability": row["valence_high_probability"]},
            ]
        )
    frame = pd.DataFrame(plot_rows)
    figure = px.bar(
        frame,
        x="Probability",
        y="Dimension",
        color="Model",
        orientation="h",
        barmode="group",
        color_discrete_map=COLORS,
        range_x=[0, 1],
    )
    figure.add_vline(x=0.5, line_dash="dash", line_color="#555555", opacity=0.65)
    figure.update_layout(
        height=290,
        margin=dict(l=15, r=15, t=15, b=10),
        legend_title_text="",
        xaxis_title="Model probability",
        yaxis_title="",
    )
    return figure


def quadrant_figure(scored: pd.DataFrame) -> go.Figure:
    rows = []
    for _, row in scored.iterrows():
        name = DISPLAY_NAMES[row["model_family"]]
        for quadrant in QUADRANTS:
            rows.append(
                {
                    "Model": name,
                    "Quadrant": quadrant,
                    "Score": row[f"{quadrant.lower()}_score"],
                }
            )
    frame = pd.DataFrame(rows)
    figure = px.bar(
        frame,
        x="Quadrant",
        y="Score",
        color="Model",
        barmode="group",
        color_discrete_map=COLORS,
        range_y=[0, 1],
        category_orders={"Quadrant": list(QUADRANTS)},
    )
    figure.update_layout(
        height=290,
        margin=dict(l=15, r=15, t=15, b=10),
        legend_title_text="",
        yaxis_title="Heuristic quadrant score",
        xaxis_title="",
    )
    return figure


def contribution_figure(frame: pd.DataFrame, title: str) -> go.Figure:
    selected = frame.head(8).sort_values("contribution")
    colors = np.where(selected["contribution"] >= 0, "#2878B5", "#D95F59")
    figure = go.Figure(
        go.Bar(
            x=selected["contribution"],
            y=selected["label"],
            orientation="h",
            marker_color=colors,
            hovertemplate="%{y}<br>log-odds contribution: %{x:.3f}<extra></extra>",
        )
    )
    figure.add_vline(x=0, line_color="#333333", line_width=1)
    figure.update_layout(
        title=title,
        height=350,
        margin=dict(l=15, r=15, t=45, b=15),
        xaxis_title="Contribution toward high label",
        yaxis_title="",
    )
    return figure


def make_export(scores: pd.DataFrame, feature_rows: pd.DataFrame) -> pd.DataFrame:
    return scores.merge(feature_rows, on=["sample_id", "midi_path"], how="left")


st.title("Symbolic Piano Emotion Scorer")

with st.sidebar:
    source = st.segmented_control(
        "Input",
        options=["Upload MIDI", "Examples"],
        default="Examples",
    )

inputs = []
used_ids: Dict[str, int] = {}
if source == "Upload MIDI":
    uploads = st.file_uploader(
        "MIDI files",
        type=["mid", "midi"],
        accept_multiple_files=True,
    )
    for upload in uploads:
        base_id = Path(upload.name).stem
        used_ids[base_id] = used_ids.get(base_id, 0) + 1
        sample_id = base_id if used_ids[base_id] == 1 else f"{base_id}_{used_ids[base_id]}"
        inputs.append((sample_id, upload.name, upload.getvalue(), "upload"))
else:
    demo = load_demo_options()
    if demo.empty:
        st.warning("Demo examples are not available.")
    else:
        defaults = (
            demo[demo["selection_reason"] == "highest_consensus"]
            .groupby("target_quadrant", sort=True, as_index=False)
            .head(1)["display"]
            .tolist()
        )
        selected = st.multiselect(
            "Examples",
            options=demo["display"].tolist(),
            default=defaults,
            label_visibility="collapsed",
        )
        for label in selected:
            row = demo.loc[demo["display"] == label].iloc[0]
            inputs.append((row["candidate_id"], row["absolute_path"], b"", "local"))

if not inputs:
    st.info("Upload MIDI files or select demo examples.")
    st.stop()

models = load_models()
feature_records = []
score_frames = []
audio_sources = {}
input_order = []
failures = []
progress = st.progress(0, text="Analyzing MIDI")
for index, (sample_id, path_text, midi_bytes, input_type) in enumerate(inputs):
    try:
        if input_type == "upload":
            features = extract_uploaded_midi(path_text, midi_bytes)
        else:
            features = extract_local_midi(path_text)
        feature_records.append(
            {
                "sample_id": sample_id,
                "midi_path": path_text,
                **{column: features.get(column, np.nan) for column in GLOBAL_MODEL_FEATURE_COLUMNS},
            }
        )
        score_frames.append(score_feature_row(sample_id, path_text, features, models))
        audio_sources[sample_id] = (path_text, midi_bytes, input_type)
        input_order.append(sample_id)
    except Exception as error:
        failures.append({"MIDI": sample_id, "Error": f"{type(error).__name__}: {error}"})
    progress.progress((index + 1) / len(inputs), text=f"Analyzed {index + 1} of {len(inputs)}")
progress.empty()

if failures:
    st.error(f"{len(failures)} MIDI file(s) could not be scored.")
    st.dataframe(pd.DataFrame(failures), hide_index=True, width="stretch")
if not score_frames:
    st.stop()

scores = pd.concat(score_frames, ignore_index=True)
feature_rows = pd.DataFrame(feature_records)
prediction_rows = []
for order, sample_id in enumerate(input_order):
    sample = scores[scores["sample_id"] == sample_id]
    en = sample[sample["model_family"] == "elasticnet"].iloc[0]
    rf = sample[sample["model_family"] == "random_forest"].iloc[0]
    consensus_scores = {
        quadrant: float(
            np.mean([en[f"{quadrant.lower()}_score"], rf[f"{quadrant.lower()}_score"]])
        )
        for quadrant in QUADRANTS
    }
    predicted = max(consensus_scores, key=consensus_scores.get)
    prediction_rows.append(
        {
            "_order": order,
            "MIDI": sample_id,
            "Predicted quadrant": predicted,
            "Arousal": "high"
            if np.mean([en["arousal_high_probability"], rf["arousal_high_probability"]]) >= 0.5
            else "low",
            "Valence": "high"
            if np.mean([en["valence_high_probability"], rf["valence_high_probability"]]) >= 0.5
            else "low",
            "Model support": consensus_scores[predicted],
            "ElasticNet": en["predicted_quadrant"],
            "Random Forest": rf["predicted_quadrant"],
            "Agreement": "Yes" if en["predicted_quadrant"] == rf["predicted_quadrant"] else "No",
        }
    )
predictions = pd.DataFrame(prediction_rows).sort_values("_order")

st.subheader("Predictions")
st.dataframe(
    predictions.drop(columns="_order"),
    hide_index=True,
    width="stretch",
    column_config={
        "Model support": st.column_config.ProgressColumn(
            min_value=0.0, max_value=1.0, format="%.3f"
        ),
    },
)

export = make_export(scores, feature_rows)
st.download_button(
    "Download CSV",
    data=export.to_csv(index=False).encode("utf-8"),
    file_name="midi_emotion_scores_v4.csv",
    mime="text/csv",
)

st.divider()
selected_sample = st.selectbox("MIDI", predictions["MIDI"].tolist())
sample_scores = scores[scores["sample_id"] == selected_sample]
sample_features = feature_rows[feature_rows["sample_id"] == selected_sample].iloc[0].to_dict()
prediction = predictions[predictions["MIDI"] == selected_sample].iloc[0]

path_text, midi_bytes, input_type = audio_sources[selected_sample]
try:
    with st.spinner("Rendering audio preview"):
        audio_bytes = (
            render_uploaded_midi(path_text, midi_bytes)
            if input_type == "upload"
            else render_local_midi(path_text)
        )
    st.audio(audio_bytes, format="audio/wav")
except Exception as error:
    st.warning(f"Audio preview unavailable: {type(error).__name__}: {error}")

metric_columns = st.columns(5)
metric_columns[0].metric("Predicted quadrant", prediction["Predicted quadrant"])
metric_columns[1].metric("Model support", f"{prediction['Model support']:.3f}")
metric_columns[2].metric("Mean velocity", f"{sample_features['global_mean_velocity']:.1f}")
metric_columns[3].metric("Note density", f"{sample_features['global_note_density_per_sec']:.2f}/s")
metric_columns[4].metric("Tempo", f"{sample_features['estimated_tempo']:.1f} BPM")

left, right = st.columns(2)
with left:
    st.plotly_chart(probability_figure(sample_scores), width="stretch", config={"displayModeBar": False})
with right:
    st.plotly_chart(quadrant_figure(sample_scores), width="stretch", config={"displayModeBar": False})

with st.expander("ElasticNet feature contributions", expanded=True):
    left, right = st.columns(2)
    with left:
        arousal_contrib = elasticnet_contributions(sample_features, models, "arousal")
        st.plotly_chart(
            contribution_figure(arousal_contrib, "Arousal"),
            width="stretch",
            config={"displayModeBar": False},
        )
    with right:
        valence_contrib = elasticnet_contributions(sample_features, models, "valence")
        st.plotly_chart(
            contribution_figure(valence_contrib, "Valence"),
            width="stretch",
            config={"displayModeBar": False},
        )

with st.expander("V4 features"):
    feature_table = pd.DataFrame(
        {
            "Feature": [FEATURE_LABELS.get(feature, feature) for feature in GLOBAL_MODEL_FEATURE_COLUMNS],
            "Column": GLOBAL_MODEL_FEATURE_COLUMNS,
            "Value": [sample_features.get(feature, np.nan) for feature in GLOBAL_MODEL_FEATURE_COLUMNS],
        }
    )
    st.dataframe(feature_table, hide_index=True, width="stretch")

