"""Train and internally evaluate V4 global EMOPIA emotion classifiers.

The benchmark trains two independent binary tasks (arousal and valence) with
the same 16 V4 global features and three model families: ElasticNet logistic
regression, Random Forest, and histogram gradient boosting.

Official song-grouped EMOPIA train/validation/test splits are preserved.
Exact clip assignments are preferred; original EMOPIA clips absent from the
EMOPIA+ clip lists are assigned only through the official song-level split.
Validation selects hyperparameters. Test is used once for internal evaluation.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features.global_midi_extractor_v4 import (  # noqa: E402
    GLOBAL_MODEL_FEATURE_COLUMNS,
)


TASKS = {
    "arousal": {
        "Q1": 1,
        "Q2": 1,
        "Q3": 0,
        "Q4": 0,
    },
    "valence": {
        "Q1": 1,
        "Q2": 0,
        "Q3": 0,
        "Q4": 1,
    },
}
MODELS = ("elasticnet", "random_forest", "gradient_boosting")
SPLITS = ("train", "val", "test")
QUADRANT_PATTERN = re.compile(r"(?:^|[^A-Za-z0-9])(Q[1-4])(?=$|[^A-Za-z0-9])")
SAMPLE_PATTERN = re.compile(r"^(Q[1-4])_(.+)_([0-9]+)$")


PARAMETER_GRIDS: Mapping[str, Mapping[str, Sequence[object]]] = {
    "elasticnet": {
        "model__C": (0.01, 0.1, 1.0, 10.0),
        "model__l1_ratio": (0.1, 0.5, 0.9),
    },
    "random_forest": {
        "model__max_depth": (None, 12),
        "model__max_features": ("sqrt", 0.75),
        "model__min_samples_leaf": (2, 5),
    },
    "gradient_boosting": {
        "model__learning_rate": (0.03, 0.07, 0.1),
        "model__max_leaf_nodes": (7, 15, 31),
        "model__l2_regularization": (0.0, 1.0),
    },
}


def infer_quadrant(value: object) -> str | None:
    if pd.isna(value):
        return None
    match = QUADRANT_PATTERN.search(str(value))
    return match.group(1).upper() if match else None


def normalize_sample_id(value: object) -> str:
    return Path(str(value)).stem


def song_id_from_sample_id(sample_id: str) -> str:
    match = SAMPLE_PATTERN.match(sample_id)
    if not match:
        raise ValueError(
            f"Cannot parse EMOPIA song ID from sample_id {sample_id!r}; expected "
            "Q1-Q4_<song_id>_<clip_index>."
        )
    return match.group(2)


def read_split_csv(path: Path, required_column: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Official split file not found: {path}")
    frame = pd.read_csv(path)
    if required_column not in frame.columns:
        raise ValueError(f"{path} must contain column {required_column!r}.")
    return frame


def load_official_split_maps(split_dir: Path) -> Tuple[Dict[str, str], Dict[str, str]]:
    clip_to_split: Dict[str, str] = {}
    song_to_split: Dict[str, str] = {}
    for split in SPLITS:
        clip_frame = read_split_csv(split_dir / f"{split}_clip.csv", "clip_name")
        for raw_name in clip_frame["clip_name"].dropna():
            sample_id = normalize_sample_id(raw_name)
            previous = clip_to_split.get(sample_id)
            if previous is not None and previous != split:
                raise ValueError(f"Clip appears in multiple splits: {sample_id}")
            clip_to_split[sample_id] = split

        song_frame = read_split_csv(split_dir / f"{split}_SL.csv", "songID")
        for raw_song_id in song_frame["songID"].dropna():
            song_id = str(raw_song_id)
            previous = song_to_split.get(song_id)
            if previous is not None and previous != split:
                raise ValueError(f"Song appears in multiple splits: {song_id}")
            song_to_split[song_id] = split
    return clip_to_split, song_to_split


def prepare_feature_rows(raw: pd.DataFrame, split_dir: Path) -> pd.DataFrame:
    frame = raw.copy()
    status_column = next(
        (column for column in ("extraction_status", "status") if column in frame),
        None,
    )
    if status_column is not None:
        failed = ~frame[status_column].astype(str).str.lower().eq("ok")
        if failed.any():
            id_column = "sample_id" if "sample_id" in frame else frame.columns[0]
            examples = frame.loc[failed, id_column].head(10).tolist()
            raise ValueError(
                f"Feature CSV contains {int(failed.sum())} failed rows: {examples}"
            )

    id_column = next(
        (
            column
            for column in ("sample_id", "file_name", "filename", "midi_path", "file_path")
            if column in frame
        ),
        None,
    )
    if id_column is None:
        raise ValueError("Feature CSV must contain sample_id or a filename/path column.")
    frame["sample_id"] = frame[id_column].map(normalize_sample_id)
    if frame["sample_id"].duplicated().any():
        duplicates = frame.loc[
            frame["sample_id"].duplicated(keep=False), "sample_id"
        ].tolist()
        raise ValueError(f"Duplicate sample IDs in feature CSV: {duplicates[:10]}")

    missing_features = sorted(set(GLOBAL_MODEL_FEATURE_COLUMNS).difference(frame.columns))
    if missing_features:
        raise ValueError("Missing V4 global features: " + ", ".join(missing_features))
    numeric = frame[GLOBAL_MODEL_FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    all_missing = numeric.columns[numeric.notna().sum(axis=0).eq(0)].tolist()
    if all_missing:
        raise ValueError("Features are entirely missing: " + ", ".join(all_missing))
    frame[GLOBAL_MODEL_FEATURE_COLUMNS] = numeric

    frame["quadrant"] = frame["sample_id"].map(infer_quadrant)
    invalid_quadrant = ~frame["quadrant"].isin(TASKS["arousal"])
    if invalid_quadrant.any():
        examples = frame.loc[invalid_quadrant, "sample_id"].head(10).tolist()
        raise ValueError(f"Could not infer Q1-Q4 for: {examples}")
    frame["song_id"] = frame["sample_id"].map(song_id_from_sample_id)

    clip_to_split, song_to_split = load_official_split_maps(split_dir)
    assigned_splits: List[str] = []
    assignment_sources: List[str] = []
    for sample_id, song_id in zip(frame["sample_id"], frame["song_id"]):
        clip_split = clip_to_split.get(sample_id)
        song_split = song_to_split.get(song_id)
        if clip_split is not None and song_split is not None and clip_split != song_split:
            raise ValueError(
                f"Official clip/song split disagreement for {sample_id}: "
                f"clip={clip_split}, song={song_split}"
            )
        if clip_split is not None:
            assigned_splits.append(clip_split)
            assignment_sources.append("official_clip")
        elif song_split is not None:
            assigned_splits.append(song_split)
            assignment_sources.append("official_song_fallback")
        else:
            assigned_splits.append("unassigned")
            assignment_sources.append("unassigned")
    frame["split"] = assigned_splits
    frame["split_assignment_source"] = assignment_sources

    unassigned = frame[frame["split"].eq("unassigned")]
    if not unassigned.empty:
        examples = unassigned["sample_id"].head(10).tolist()
        raise ValueError(
            f"{len(unassigned)} samples are absent from official clip and song splits: "
            f"{examples}"
        )
    if set(frame["split"]) != set(SPLITS):
        raise ValueError(f"Expected train/val/test rows; found {sorted(frame['split'].unique())}")

    leakage = frame.groupby("song_id")["split"].nunique()
    if (leakage > 1).any():
        bad_songs = leakage[leakage > 1].index.tolist()
        raise ValueError(f"Song leakage across splits: {bad_songs[:10]}")
    for task, mapping in TASKS.items():
        frame[f"{task}_binary"] = frame["quadrant"].map(mapping).astype(int)
    return frame.reset_index(drop=True)


def build_pipeline(model_name: str, random_state: int, n_jobs: int) -> Pipeline:
    if model_name == "elasticnet":
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        penalty="elasticnet",
                        solver="saga",
                        max_iter=20000,
                        random_state=random_state,
                    ),
                ),
            ]
        )
    if model_name == "random_forest":
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=500,
                        random_state=random_state,
                        n_jobs=n_jobs,
                    ),
                ),
            ]
        )
    if model_name == "gradient_boosting":
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    HistGradientBoostingClassifier(
                        max_iter=300,
                        early_stopping=False,
                        random_state=random_state,
                    ),
                ),
            ]
        )
    raise ValueError(f"Unknown model: {model_name}")


def fit_with_balanced_weights(
    model: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
) -> Pipeline:
    weights = compute_sample_weight(class_weight="balanced", y=y)
    model.fit(X, y, model__sample_weight=weights)
    return model


def predict_positive_probability(model: Pipeline, X: pd.DataFrame) -> np.ndarray:
    classes = np.asarray(model.classes_)
    positive = np.flatnonzero(classes == 1)
    if len(positive) != 1:
        raise ValueError(f"Expected binary classes containing 1, got {classes}.")
    return model.predict_proba(X)[:, int(positive[0])]


def metric_row(
    model_name: str,
    task: str,
    split: str,
    y: pd.Series,
    probability: np.ndarray,
) -> Dict[str, object]:
    prediction = (probability >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    return {
        "model": model_name,
        "task": task,
        "split": split,
        "n_samples": len(y),
        "n_features": len(GLOBAL_MODEL_FEATURE_COLUMNS),
        "decision_threshold": 0.5,
        "accuracy": accuracy_score(y, prediction),
        "balanced_accuracy": balanced_accuracy_score(y, prediction),
        "roc_auc": roc_auc_score(y, probability),
        "f1": f1_score(y, prediction),
        "brier_score": brier_score_loss(y, probability),
        "log_loss": log_loss(y, probability, labels=[0, 1]),
        "confusion_tn": int(tn),
        "confusion_fp": int(fp),
        "confusion_fn": int(fn),
        "confusion_tp": int(tp),
    }


def prediction_rows(
    model_name: str,
    task: str,
    split: str,
    metadata: pd.DataFrame,
    y: pd.Series,
    probability: np.ndarray,
) -> pd.DataFrame:
    result = metadata.copy()
    result["model"] = model_name
    result["task"] = task
    result["split"] = split
    result["true_label"] = y.to_numpy()
    result["predicted_label"] = (probability >= 0.5).astype(int)
    result["predicted_probability"] = probability
    return result


def calibration_rows(
    model_name: str,
    task: str,
    split: str,
    y: pd.Series,
    probability: np.ndarray,
    n_bins: int,
) -> pd.DataFrame:
    observed, predicted = calibration_curve(
        y,
        probability,
        n_bins=n_bins,
        strategy="quantile",
    )
    return pd.DataFrame(
        {
            "model": model_name,
            "task": task,
            "split": split,
            "bin": np.arange(1, len(observed) + 1),
            "mean_predicted_probability": predicted,
            "observed_positive_rate": observed,
        }
    )


def tune_on_validation(
    model_name: str,
    task: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    random_state: int,
    n_jobs: int,
) -> Tuple[Dict[str, object], pd.DataFrame]:
    rows: List[Dict[str, object]] = []
    best_params: Dict[str, object] | None = None
    best_auc = -np.inf
    for candidate_index, params in enumerate(
        ParameterGrid(PARAMETER_GRIDS[model_name]), start=1
    ):
        model = build_pipeline(model_name, random_state, n_jobs)
        model.set_params(**params)
        fit_with_balanced_weights(model, X_train, y_train)
        probability = predict_positive_probability(model, X_val)
        metrics = metric_row(model_name, task, "val_search", y_val, probability)
        rows.append(
            {
                "candidate": candidate_index,
                **metrics,
                "parameters_json": json.dumps(params, sort_keys=True),
            }
        )
        auc = float(metrics["roc_auc"])
        if auc > best_auc:
            best_auc = auc
            best_params = dict(params)
    if best_params is None:
        raise RuntimeError(f"No valid parameter candidate for {model_name}/{task}.")
    return best_params, pd.DataFrame(rows)


def feature_importance_rows(
    model_name: str,
    task: str,
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    repeats: int,
    random_state: int,
    n_jobs: int,
) -> pd.DataFrame:
    if model_name == "elasticnet":
        coefficients = model.named_steps["model"].coef_[0]
        return pd.DataFrame(
            {
                "model": model_name,
                "task": task,
                "importance_type": "standardized_coefficient",
                "feature": GLOBAL_MODEL_FEATURE_COLUMNS,
                "importance": coefficients,
                "importance_std": np.nan,
                "abs_importance": np.abs(coefficients),
            }
        ).sort_values("abs_importance", ascending=False)

    result = permutation_importance(
        model,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=repeats,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    return pd.DataFrame(
        {
            "model": model_name,
            "task": task,
            "importance_type": "test_permutation_roc_auc",
            "feature": GLOBAL_MODEL_FEATURE_COLUMNS,
            "importance": result.importances_mean,
            "importance_std": result.importances_std,
            "abs_importance": np.abs(result.importances_mean),
        }
    ).sort_values("importance", ascending=False)


def split_summary(frame: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for split in SPLITS:
        local = frame[frame["split"].eq(split)]
        rows.append(
            {
                "split": split,
                "n_samples": len(local),
                "n_songs": local["song_id"].nunique(),
                "official_clip_assignments": int(
                    local["split_assignment_source"].eq("official_clip").sum()
                ),
                "official_song_fallback_assignments": int(
                    local["split_assignment_source"].eq("official_song_fallback").sum()
                ),
                **{
                    f"{quadrant}_count": int(local["quadrant"].eq(quadrant).sum())
                    for quadrant in ("Q1", "Q2", "Q3", "Q4")
                },
                "arousal_high_count": int(local["arousal_binary"].eq(1).sum()),
                "arousal_low_count": int(local["arousal_binary"].eq(0).sum()),
                "valence_high_count": int(local["valence_binary"].eq(1).sum()),
                "valence_low_count": int(local["valence_binary"].eq(0).sum()),
            }
        )
    return pd.DataFrame(rows)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Train ElasticNet, Random Forest, and Gradient Boosting binary "
            "arousal/valence models using all 16 V4 global features."
        )
    )
    parser.add_argument("--input-csv", required=True)
    parser.add_argument(
        "--split-dir",
        default="data/raw/EMOPIA+/split",
        help="Directory containing official *_clip.csv and *_SL.csv files.",
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--permutation-repeats", type=int, default=20)
    parser.add_argument("--calibration-bins", type=int, default=10)
    parser.add_argument(
        "--skip-permutation",
        action="store_true",
        help="Skip test-set permutation importance for a faster first run.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    input_path = Path(args.input_csv).expanduser()
    split_dir = Path(args.split_dir).expanduser()
    output_dir = Path(args.output_dir).expanduser()
    model_dir = Path(args.model_dir).expanduser()
    internal_model_dir = model_dir / "internal_train_only"
    external_model_dir = model_dir / "external_train_val"
    for path in (output_dir, internal_model_dir, external_model_dir):
        path.mkdir(parents=True, exist_ok=True)

    frame = prepare_feature_rows(pd.read_csv(input_path), split_dir)
    frame[
        ["sample_id", "song_id", "quadrant", "split", "split_assignment_source"]
    ].to_csv(output_dir / "split_assignments.csv", index=False)
    split_summary(frame).to_csv(output_dir / "split_summary.csv", index=False)
    for feature_path in (
        model_dir / "selected_features.json",
        internal_model_dir / "selected_features.json",
        external_model_dir / "selected_features.json",
    ):
        with feature_path.open("w", encoding="utf-8") as handle:
            json.dump(GLOBAL_MODEL_FEATURE_COLUMNS, handle, indent=2)

    matrices = {
        split: frame.loc[frame["split"].eq(split), GLOBAL_MODEL_FEATURE_COLUMNS]
        for split in SPLITS
    }
    metadata_columns = ["sample_id", "song_id", "quadrant", "split_assignment_source"]
    metadata = {
        split: frame.loc[frame["split"].eq(split), metadata_columns].reset_index(drop=True)
        for split in SPLITS
    }

    metric_rows: List[Dict[str, object]] = []
    prediction_frames: List[pd.DataFrame] = []
    calibration_frames: List[pd.DataFrame] = []
    search_frames: List[pd.DataFrame] = []
    selected_rows: List[Dict[str, object]] = []
    importance_frames: List[pd.DataFrame] = []

    for task in TASKS:
        targets = {
            split: frame.loc[frame["split"].eq(split), f"{task}_binary"].reset_index(drop=True)
            for split in SPLITS
        }
        X_train = matrices["train"].reset_index(drop=True)
        X_val = matrices["val"].reset_index(drop=True)
        X_test = matrices["test"].reset_index(drop=True)

        for model_name in MODELS:
            best_params, search = tune_on_validation(
                model_name,
                task,
                X_train,
                targets["train"],
                X_val,
                targets["val"],
                args.random_state,
                args.n_jobs,
            )
            search_frames.append(search)
            selected_rows.append(
                {
                    "model": model_name,
                    "task": task,
                    "selection_metric": "validation_roc_auc",
                    "parameters_json": json.dumps(best_params, sort_keys=True),
                }
            )

            internal_model = build_pipeline(model_name, args.random_state, args.n_jobs)
            internal_model.set_params(**best_params)
            fit_with_balanced_weights(internal_model, X_train, targets["train"])
            joblib.dump(
                internal_model,
                internal_model_dir / f"{model_name}_{task}.joblib",
            )

            for split, matrix in (("val", X_val), ("test", X_test)):
                probability = predict_positive_probability(internal_model, matrix)
                metric_rows.append(
                    metric_row(model_name, task, split, targets[split], probability)
                )
                prediction_frames.append(
                    prediction_rows(
                        model_name,
                        task,
                        split,
                        metadata[split],
                        targets[split],
                        probability,
                    )
                )
                calibration_frames.append(
                    calibration_rows(
                        model_name,
                        task,
                        split,
                        targets[split],
                        probability,
                        args.calibration_bins,
                    )
                )

            if not args.skip_permutation or model_name == "elasticnet":
                importance_frames.append(
                    feature_importance_rows(
                        model_name,
                        task,
                        internal_model,
                        X_test,
                        targets["test"],
                        args.permutation_repeats,
                        args.random_state,
                        args.n_jobs,
                    )
                )

            X_train_val = pd.concat([X_train, X_val], ignore_index=True)
            y_train_val = pd.concat(
                [targets["train"], targets["val"]], ignore_index=True
            )
            external_model = build_pipeline(model_name, args.random_state, args.n_jobs)
            external_model.set_params(**best_params)
            fit_with_balanced_weights(external_model, X_train_val, y_train_val)
            joblib.dump(
                external_model,
                external_model_dir / f"{model_name}_{task}.joblib",
            )

    pd.DataFrame(metric_rows).to_csv(output_dir / "model_metrics.csv", index=False)
    pd.concat(prediction_frames, ignore_index=True).to_csv(
        output_dir / "predictions.csv", index=False
    )
    pd.concat(calibration_frames, ignore_index=True).to_csv(
        output_dir / "calibration_bins.csv", index=False
    )
    pd.concat(search_frames, ignore_index=True).to_csv(
        output_dir / "hyperparameter_search.csv", index=False
    )
    pd.DataFrame(selected_rows).to_csv(
        output_dir / "selected_hyperparameters.csv", index=False
    )
    if importance_frames:
        pd.concat(importance_frames, ignore_index=True).to_csv(
            output_dir / "feature_importance.csv", index=False
        )

    manifest = {
        "input_csv": str(input_path),
        "split_dir": str(split_dir),
        "extractor": "global_midi_extractor_v4",
        "features": GLOBAL_MODEL_FEATURE_COLUMNS,
        "tasks": list(TASKS),
        "models": list(MODELS),
        "selection_split": "val",
        "selection_metric": "roc_auc",
        "internal_test_split": "test",
        "random_state": args.random_state,
        "class_balance": "balanced_sample_weight_fitted_on_each_training_set",
        "internal_models": str(internal_model_dir),
        "external_models_refit_on_train_val": str(external_model_dir),
    }
    with (output_dir / "run_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)

    metrics = pd.DataFrame(metric_rows)
    print("EMOPIA V4 internal benchmark complete")
    print(f"  samples: {len(frame)}")
    print(f"  features: {len(GLOBAL_MODEL_FEATURE_COLUMNS)}")
    print(f"  song-level leakage: none")
    for row in metrics[metrics["split"].eq("test")].itertuples(index=False):
        print(
            f"  {row.model}/{row.task}: test ROC-AUC={row.roc_auc:.4f}, "
            f"balanced_accuracy={row.balanced_accuracy:.4f}, F1={row.f1:.4f}"
        )
    print(f"  outputs: {output_dir}")
    print(f"  models: {model_dir}")


if __name__ == "__main__":
    main()
