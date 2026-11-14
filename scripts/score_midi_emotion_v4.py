"""Score arbitrary piano MIDI or pre-extracted V4 rows with deployment models.

The default model family is ElasticNet for a transparent, smooth baseline.
Use ``--model-family all`` to expose RF/GB agreement or disagreement. The four
quadrant scores are a conditional-independence heuristic constructed from two
binary probabilities; they are not calibrated continuous valence/arousal.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, Iterable, List

import joblib
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features.global_midi_extractor_v4 import (  # noqa: E402
    GLOBAL_MODEL_FEATURE_COLUMNS,
    GlobalMidiFeatureExtractorV4,
    empty_feature_values,
)


MODEL_FAMILIES = ("elasticnet", "random_forest", "gradient_boosting")
MIDI_SUFFIXES = {".mid", ".midi"}


def find_midi_files(source: Path) -> List[Path]:
    if source.is_file():
        return [source] if source.suffix.lower() in MIDI_SUFFIXES else []
    if not source.exists():
        raise FileNotFoundError(f"MIDI input does not exist: {source}")
    if not source.is_dir():
        raise NotADirectoryError(f"MIDI input is not a file or directory: {source}")
    return sorted(
        path
        for path in source.rglob("*")
        if path.is_file() and path.suffix.lower() in MIDI_SUFFIXES
    )


def extract_midi_rows(source: Path) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for midi_path in find_midi_files(source):
        sample_id = (
            midi_path.stem
            if source.is_file()
            else midi_path.relative_to(source).with_suffix("").as_posix()
        )
        try:
            extractor = GlobalMidiFeatureExtractorV4(midi_path)
            row = {
                "sample_id": sample_id,
                "midi_path": str(midi_path),
                "extraction_status": "ok",
                "error_message": "",
                **extractor.extract(),
            }
        except Exception as error:
            row = {
                "sample_id": sample_id,
                "midi_path": str(midi_path),
                "extraction_status": "error",
                "error_message": f"{type(error).__name__}: {error}",
                **empty_feature_values(),
            }
        rows.append(row)
    return pd.DataFrame(rows)


def load_feature_rows(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    missing = sorted(set(GLOBAL_MODEL_FEATURE_COLUMNS).difference(frame.columns))
    if missing:
        raise ValueError("Feature CSV is missing V4 columns: " + ", ".join(missing))
    if "sample_id" not in frame:
        frame["sample_id"] = [f"row_{index:06d}" for index in range(len(frame))]
    if "midi_path" not in frame:
        frame["midi_path"] = ""
    if "extraction_status" not in frame:
        frame["extraction_status"] = "ok"
    if "error_message" not in frame:
        frame["error_message"] = ""
    return frame


def reference_bounds(paths: Iterable[Path]) -> pd.DataFrame | None:
    frames = []
    for path in paths:
        frame = pd.read_csv(path)
        missing = sorted(set(GLOBAL_MODEL_FEATURE_COLUMNS).difference(frame.columns))
        if missing:
            raise ValueError(f"Reference {path} is missing: {', '.join(missing)}")
        frames.append(frame[GLOBAL_MODEL_FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce"))
    if not frames:
        return None
    reference = pd.concat(frames, ignore_index=True)
    return pd.DataFrame(
        {
            "lower": reference.quantile(0.01),
            "upper": reference.quantile(0.99),
        }
    )


def add_ood_diagnostics(frame: pd.DataFrame, bounds: pd.DataFrame | None) -> pd.DataFrame:
    result = frame.copy()
    result[GLOBAL_MODEL_FEATURE_COLUMNS] = result[GLOBAL_MODEL_FEATURE_COLUMNS].apply(
        pd.to_numeric, errors="coerce"
    )
    missing = result[GLOBAL_MODEL_FEATURE_COLUMNS].isna()
    result["missing_feature_count"] = missing.sum(axis=1)
    if bounds is None:
        result["ood_feature_count"] = np.nan
        result["ood_features"] = "reference_not_provided"
        return result
    low = result[GLOBAL_MODEL_FEATURE_COLUMNS].lt(bounds["lower"], axis=1)
    high = result[GLOBAL_MODEL_FEATURE_COLUMNS].gt(bounds["upper"], axis=1)
    outside = (low | high) & ~missing
    result["ood_feature_count"] = outside.sum(axis=1)
    result["ood_features"] = outside.apply(
        lambda row: ";".join(row.index[row.to_numpy()].tolist()), axis=1
    )
    return result


def positive_probability(pipeline: object, matrix: pd.DataFrame) -> np.ndarray:
    classes = np.asarray(pipeline.classes_)
    positive = np.flatnonzero(classes == 1)
    if len(positive) != 1:
        raise ValueError(f"Expected binary classes containing 1, found {classes}.")
    return pipeline.predict_proba(matrix)[:, int(positive[0])]


def quadrant_probabilities(arousal: np.ndarray, valence: np.ndarray) -> Dict[str, np.ndarray]:
    return {
        "Q1": arousal * valence,
        "Q2": arousal * (1.0 - valence),
        "Q3": (1.0 - arousal) * (1.0 - valence),
        "Q4": (1.0 - arousal) * valence,
    }


def score_family(frame: pd.DataFrame, model_dir: Path, family: str) -> pd.DataFrame:
    arousal_model = joblib.load(model_dir / f"{family}_arousal.joblib")
    valence_model = joblib.load(model_dir / f"{family}_valence.joblib")
    valid = frame["extraction_status"].eq("ok")
    result = frame.copy()
    result["model_family"] = family
    result["arousal_high_probability"] = np.nan
    result["valence_high_probability"] = np.nan
    if valid.any():
        matrix = frame.loc[valid, GLOBAL_MODEL_FEATURE_COLUMNS]
        result.loc[valid, "arousal_high_probability"] = positive_probability(
            arousal_model, matrix
        )
        result.loc[valid, "valence_high_probability"] = positive_probability(
            valence_model, matrix
        )
    arousal = result["arousal_high_probability"].to_numpy(dtype=float)
    valence = result["valence_high_probability"].to_numpy(dtype=float)
    scores = quadrant_probabilities(arousal, valence)
    for quadrant, score in scores.items():
        result[f"{quadrant.lower()}_heuristic_score"] = score
    score_matrix = np.column_stack([scores[q] for q in ("Q1", "Q2", "Q3", "Q4")])
    predicted = np.full(len(result), "", dtype=object)
    finite = np.isfinite(score_matrix).all(axis=1)
    predicted[finite] = np.asarray(("Q1", "Q2", "Q3", "Q4"))[np.argmax(score_matrix[finite], axis=1)]
    result["predicted_quadrant_heuristic"] = predicted
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--input-dir",
        help="Extract and score one MIDI file or all MIDI files under a directory.",
    )
    source.add_argument("--input-features", help="Score an existing V4 feature CSV.")
    parser.add_argument(
        "--model-dir",
        default="models/v4/cross_dataset_baselines/mixed/deployment_train_val",
    )
    parser.add_argument(
        "--model-family",
        choices=(*MODEL_FAMILIES, "all"),
        default="elasticnet",
    )
    parser.add_argument(
        "--reference-features",
        action="append",
        default=[],
        help="Repeat for EMOPIA and CP feature CSVs to enable 1st/99th percentile OOD flags.",
    )
    parser.add_argument("--target-quadrant", choices=("Q1", "Q2", "Q3", "Q4"))
    parser.add_argument("--output-csv", required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.input_dir:
        frame = extract_midi_rows(Path(args.input_dir).expanduser())
        if frame.empty:
            raise ValueError(f"No MIDI files found under {args.input_dir}")
    else:
        frame = load_feature_rows(Path(args.input_features).expanduser())
    bounds = reference_bounds(Path(path).expanduser() for path in args.reference_features)
    frame = add_ood_diagnostics(frame, bounds)
    families = MODEL_FAMILIES if args.model_family == "all" else (args.model_family,)
    model_dir = Path(args.model_dir).expanduser()
    scored = pd.concat(
        [score_family(frame, model_dir, family) for family in families],
        ignore_index=True,
    )
    if args.target_quadrant:
        scored["target_quadrant"] = args.target_quadrant
        scored["target_quadrant_heuristic_score"] = scored[
            f"{args.target_quadrant.lower()}_heuristic_score"
        ]
    scored["probability_note"] = (
        "binary classifier output; quadrant score assumes A/V conditional independence"
    )
    output_path = Path(args.output_csv).expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(output_path, index=False)
    failures = int(scored["extraction_status"].ne("ok").sum() / len(families))
    print("V4 emotion scoring complete")
    print(f"  input samples: {len(frame)}")
    print(f"  model families: {', '.join(families)}")
    print(f"  extraction failures: {failures}")
    print(f"  output: {output_path}")


if __name__ == "__main__":
    main()
