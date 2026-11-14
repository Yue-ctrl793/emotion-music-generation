"""Evaluate all EMOPIA-trained V4 binary emotion models on CP-WTC.

This is a frozen external evaluation: CP-WTC is never used for model or
threshold selection. Binary metrics exclude exact-midpoint neutral labels,
while correlations with continuous robust VA scores retain all finite rows.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    roc_auc_score,
)


TASKS = ("arousal", "valence")
MODELS = ("elasticnet", "random_forest", "gradient_boosting")
QUADRANTS = ("Q1", "Q2", "Q3", "Q4")


def load_feature_columns(model_dir: Path) -> List[str]:
    path = model_dir / "selected_features.json"
    if not path.exists():
        raise FileNotFoundError(f"Feature-order file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        columns = [str(value) for value in json.load(handle)]
    if not columns or len(columns) != len(set(columns)):
        raise ValueError(f"Invalid feature list in {path}")
    return columns


def prepare_rows(features_path: Path, manifest_path: Path) -> pd.DataFrame:
    features = pd.read_csv(features_path)
    manifest = pd.read_csv(manifest_path)
    status_column = next(
        (column for column in ("extraction_status", "status") if column in features),
        None,
    )
    if status_column is not None:
        failed = ~features[status_column].astype(str).str.lower().eq("ok")
        if failed.any():
            id_column = "sample_id" if "sample_id" in features else features.columns[0]
            examples = features.loc[failed, id_column].head(10).tolist()
            raise ValueError(
                f"CP-WTC feature CSV contains {int(failed.sum())} failed rows: {examples}"
            )

    if "sample_id" not in features:
        name_column = next(
            (
                column
                for column in ("file_name", "filename", "midi_path", "file_path")
                if column in features
            ),
            None,
        )
        if name_column is None:
            raise ValueError("Feature CSV must contain sample_id or a filename/path.")
        features["sample_id"] = features[name_column].map(
            lambda value: Path(str(value)).stem
        )
    else:
        features["sample_id"] = features["sample_id"].astype(str)

    required_manifest = {
        "sample_id",
        "piece_num",
        "pianist_id",
        "pianist_name",
        "robust_arousal",
        "robust_valence",
        "arousal_binary",
        "valence_binary",
        "quadrant",
        "q_label_valid",
        "group_split",
    }
    missing_manifest = sorted(required_manifest.difference(manifest.columns))
    if missing_manifest:
        raise ValueError("CP-WTC manifest is missing: " + ", ".join(missing_manifest))
    if features["sample_id"].duplicated().any():
        raise ValueError("Duplicate sample_id values in CP-WTC feature CSV.")
    if manifest["sample_id"].duplicated().any():
        raise ValueError("Duplicate sample_id values in CP-WTC manifest.")

    metadata_columns = [
        "sample_id",
        "piece_num",
        "pianist_id",
        "pianist_name",
        "robust_arousal",
        "robust_valence",
        "arousal_label",
        "valence_label",
        "arousal_binary",
        "valence_binary",
        "quadrant",
        "q_label_valid",
        "group_split",
        "external_eval_all",
        "source_dataset",
    ]
    metadata_columns = [column for column in metadata_columns if column in manifest]
    joined = features.merge(
        manifest[metadata_columns],
        on="sample_id",
        how="outer",
        validate="one_to_one",
        indicator=True,
    )
    unmatched = joined["_merge"].ne("both")
    if unmatched.any():
        examples = joined.loc[unmatched, ["sample_id", "_merge"]].head(10)
        raise ValueError(
            f"Feature/manifest matching failed for {int(unmatched.sum())} rows:\n"
            + examples.to_string(index=False)
        )
    return joined.drop(columns="_merge").reset_index(drop=True)


def positive_probability(model: object, matrix: pd.DataFrame) -> np.ndarray:
    classes = np.asarray(model.classes_)
    positive = np.flatnonzero(classes == 1)
    if len(positive) != 1:
        raise ValueError(f"Expected binary classes containing 1, got {classes}.")
    return model.predict_proba(matrix)[:, int(positive[0])]


def correlation(x: pd.Series, y: pd.Series, rank: bool = False) -> float:
    pair = pd.DataFrame(
        {"x": pd.to_numeric(x, errors="coerce"), "y": pd.to_numeric(y, errors="coerce")}
    ).dropna()
    if len(pair) < 2 or pair["x"].nunique() < 2 or pair["y"].nunique() < 2:
        return float("nan")
    if rank:
        pair = pair.rank(method="average")
    return float(pair["x"].corr(pair["y"]))


def metric_row(
    model_name: str,
    task: str,
    scope: str,
    group_value: str,
    frame: pd.DataFrame,
) -> Dict[str, object]:
    truth = pd.to_numeric(frame["true_label"], errors="coerce")
    evaluable = truth.isin([0, 1])
    local = frame.loc[evaluable]
    y = truth.loc[evaluable].astype(int)
    probability = local["predicted_probability"].astype(float)
    prediction = (probability >= 0.5).astype(int)
    if local.empty:
        raise ValueError(f"No evaluable {task} rows for {scope}={group_value}.")
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    auc = roc_auc_score(y, probability) if y.nunique() == 2 else np.nan
    continuous_column = f"robust_{task}"
    return {
        "dataset": "CP-WTC",
        "model": model_name,
        "task": task,
        "scope": scope,
        "group_value": group_value,
        "n_scored": len(frame),
        "n_evaluable": len(local),
        "n_neutral_or_missing": int((~evaluable).sum()),
        "n_low": int(y.eq(0).sum()),
        "n_high": int(y.eq(1).sum()),
        "decision_threshold": 0.5,
        "accuracy": accuracy_score(y, prediction),
        "balanced_accuracy": balanced_accuracy_score(y, prediction),
        "roc_auc": auc,
        "f1": f1_score(y, prediction, zero_division=0),
        "brier_score": brier_score_loss(y, probability),
        "log_loss": log_loss(y, probability, labels=[0, 1]),
        "confusion_tn": int(tn),
        "confusion_fp": int(fp),
        "confusion_fn": int(fn),
        "confusion_tp": int(tp),
        "pearson_probability_vs_continuous_va": correlation(
            frame["predicted_probability"], frame[continuous_column]
        ),
        "spearman_probability_vs_continuous_va": correlation(
            frame["predicted_probability"], frame[continuous_column], rank=True
        ),
    }


def build_metric_rows(predictions: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for (model_name, task), local in predictions.groupby(["model", "task"]):
        rows.append(metric_row(model_name, task, "all", "all", local))
        for split, group in local.groupby("group_split", sort=True):
            rows.append(metric_row(model_name, task, "cp_group_split", str(split), group))
        for pianist, group in local.groupby("pianist_id", sort=True):
            rows.append(metric_row(model_name, task, "pianist", str(pianist), group))
    return pd.DataFrame(rows)


def build_calibration_rows(predictions: pd.DataFrame, n_bins: int) -> pd.DataFrame:
    rows: List[pd.DataFrame] = []
    for (model_name, task), local in predictions.groupby(["model", "task"]):
        truth = pd.to_numeric(local["true_label"], errors="coerce")
        evaluable = truth.isin([0, 1])
        observed, predicted = calibration_curve(
            truth.loc[evaluable].astype(int),
            local.loc[evaluable, "predicted_probability"],
            n_bins=n_bins,
            strategy="quantile",
        )
        rows.append(
            pd.DataFrame(
                {
                    "dataset": "CP-WTC",
                    "model": model_name,
                    "task": task,
                    "bin": np.arange(1, len(observed) + 1),
                    "mean_predicted_probability": predicted,
                    "observed_positive_rate": observed,
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def derive_quadrant_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    keys = [
        "sample_id",
        "piece_num",
        "pianist_id",
        "pianist_name",
        "quadrant",
        "q_label_valid",
        "group_split",
        "model",
    ]
    wide = predictions.pivot(
        index=keys,
        columns="task",
        values="predicted_probability",
    ).reset_index()
    if not set(TASKS).issubset(wide.columns):
        raise ValueError("Could not pair arousal and valence predictions.")
    wide["predicted_arousal_binary"] = (wide["arousal"] >= 0.5).astype(int)
    wide["predicted_valence_binary"] = (wide["valence"] >= 0.5).astype(int)
    mapping = {
        (1, 1): "Q1",
        (1, 0): "Q2",
        (0, 0): "Q3",
        (0, 1): "Q4",
    }
    wide["predicted_quadrant"] = [
        mapping[(arousal, valence)]
        for arousal, valence in zip(
            wide["predicted_arousal_binary"], wide["predicted_valence_binary"]
        )
    ]
    wide = wide.rename(
        columns={
            "arousal": "arousal_high_probability",
            "valence": "valence_high_probability",
            "quadrant": "true_quadrant",
        }
    )
    return wide


def quadrant_metrics_and_confusion(
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    valid = frame[frame["q_label_valid"].astype(str).str.lower().isin(["true", "1"])].copy()
    valid = valid[
        valid["true_quadrant"].isin(QUADRANTS)
        & valid["predicted_quadrant"].isin(QUADRANTS)
    ]
    metric_rows: List[Dict[str, object]] = []
    confusion_rows: List[Dict[str, object]] = []
    for model_name, local in valid.groupby("model"):
        metric_rows.append(
            {
                "dataset": "CP-WTC",
                "model": model_name,
                "n_evaluable": len(local),
                "accuracy": accuracy_score(
                    local["true_quadrant"], local["predicted_quadrant"]
                ),
                "balanced_accuracy": balanced_accuracy_score(
                    local["true_quadrant"], local["predicted_quadrant"]
                ),
                "macro_f1": f1_score(
                    local["true_quadrant"],
                    local["predicted_quadrant"],
                    labels=QUADRANTS,
                    average="macro",
                    zero_division=0,
                ),
            }
        )
        matrix = confusion_matrix(
            local["true_quadrant"],
            local["predicted_quadrant"],
            labels=QUADRANTS,
        )
        for true_index, true_quadrant in enumerate(QUADRANTS):
            for predicted_index, predicted_quadrant in enumerate(QUADRANTS):
                confusion_rows.append(
                    {
                        "dataset": "CP-WTC",
                        "model": model_name,
                        "true_quadrant": true_quadrant,
                        "predicted_quadrant": predicted_quadrant,
                        "count": int(matrix[true_index, predicted_index]),
                    }
                )
    return pd.DataFrame(metric_rows), pd.DataFrame(confusion_rows)


def build_internal_external_comparison(
    external_metrics: pd.DataFrame,
    internal_metrics_path: Path | None,
) -> pd.DataFrame:
    external = external_metrics[external_metrics["scope"].eq("all")].copy()
    external.insert(0, "evaluation", "cp_wtc_external_all")
    if internal_metrics_path is None:
        return external
    internal = pd.read_csv(internal_metrics_path)
    required = {"model", "task", "split"}
    if not required.issubset(internal.columns):
        raise ValueError(f"Internal metrics must contain {sorted(required)}.")
    internal = internal[internal["split"].eq("test")].copy()
    internal.insert(0, "evaluation", "emopia_internal_test")
    common_columns = [
        "evaluation",
        "model",
        "task",
        "n_samples",
        "accuracy",
        "balanced_accuracy",
        "roc_auc",
        "f1",
        "brier_score",
        "log_loss",
    ]
    external = external.rename(columns={"n_evaluable": "n_samples"})
    return pd.concat(
        [internal.reindex(columns=common_columns), external.reindex(columns=common_columns)],
        ignore_index=True,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run frozen EMOPIA-trained V4 arousal/valence models on CP-WTC."
    )
    parser.add_argument("--features-csv", required=True)
    parser.add_argument("--manifest-csv", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--internal-metrics-csv", default=None)
    parser.add_argument("--expected-samples", type=int, default=288)
    parser.add_argument("--calibration-bins", type=int, default=10)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    model_dir = Path(args.model_dir).expanduser()
    output_dir = Path(args.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    feature_columns = load_feature_columns(model_dir)
    frame = prepare_rows(
        Path(args.features_csv).expanduser(),
        Path(args.manifest_csv).expanduser(),
    )
    if args.expected_samples and len(frame) != args.expected_samples:
        raise ValueError(f"Expected {args.expected_samples} CP-WTC rows, found {len(frame)}.")
    missing_features = sorted(set(feature_columns).difference(frame.columns))
    if missing_features:
        raise ValueError("CP-WTC features are missing: " + ", ".join(missing_features))
    matrix = frame[feature_columns].apply(pd.to_numeric, errors="coerce")

    prediction_frames: List[pd.DataFrame] = []
    metadata_columns = [
        "sample_id",
        "piece_num",
        "pianist_id",
        "pianist_name",
        "robust_arousal",
        "robust_valence",
        "quadrant",
        "q_label_valid",
        "group_split",
    ]
    for model_name in MODELS:
        for task in TASKS:
            model_path = model_dir / f"{model_name}_{task}.joblib"
            if not model_path.exists():
                raise FileNotFoundError(f"Expected model not found: {model_path}")
            model = joblib.load(model_path)
            model_columns = getattr(model, "feature_names_in_", None)
            if model_columns is not None and list(model_columns) != feature_columns:
                raise ValueError(f"Feature order mismatch in {model_path}")
            probability = positive_probability(model, matrix)
            predictions = frame[metadata_columns].copy()
            predictions["model"] = model_name
            predictions["task"] = task
            predictions["true_label"] = pd.to_numeric(
                frame[f"{task}_binary"], errors="coerce"
            )
            predictions["predicted_label"] = (probability >= 0.5).astype(int)
            predictions["predicted_probability"] = probability
            prediction_frames.append(predictions)

    all_predictions = pd.concat(prediction_frames, ignore_index=True)
    external_metrics = build_metric_rows(all_predictions)
    calibration = build_calibration_rows(all_predictions, args.calibration_bins)
    quadrant_predictions = derive_quadrant_predictions(all_predictions)
    quadrant_metrics, quadrant_confusion = quadrant_metrics_and_confusion(
        quadrant_predictions
    )
    internal_path = (
        Path(args.internal_metrics_csv).expanduser()
        if args.internal_metrics_csv
        else None
    )
    comparison = build_internal_external_comparison(external_metrics, internal_path)

    all_predictions.to_csv(output_dir / "external_predictions.csv", index=False)
    external_metrics.to_csv(output_dir / "external_model_metrics.csv", index=False)
    calibration.to_csv(output_dir / "external_calibration_bins.csv", index=False)
    quadrant_predictions.to_csv(
        output_dir / "derived_quadrant_predictions.csv", index=False
    )
    quadrant_metrics.to_csv(output_dir / "derived_quadrant_metrics.csv", index=False)
    quadrant_confusion.to_csv(
        output_dir / "derived_quadrant_confusion.csv", index=False
    )
    comparison.to_csv(output_dir / "internal_vs_external_metrics.csv", index=False)
    with (output_dir / "evaluation_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "features_csv": args.features_csv,
                "manifest_csv": args.manifest_csv,
                "model_dir": str(model_dir),
                "features": feature_columns,
                "models": list(MODELS),
                "tasks": list(TASKS),
                "decision_threshold": 0.5,
                "model_selection_on_cp_wtc": False,
                "neutral_binary_rows_excluded_from_classification_metrics": True,
                "continuous_va_rows_retained_for_correlations": True,
            },
            handle,
            indent=2,
        )

    overall = external_metrics[external_metrics["scope"].eq("all")]
    print("CP-WTC V4 frozen external evaluation complete")
    print(f"  samples: {len(frame)}")
    print(f"  features: {len(feature_columns)}")
    for row in overall.itertuples(index=False):
        print(
            f"  {row.model}/{row.task}: ROC-AUC={row.roc_auc:.4f}, "
            f"balanced_accuracy={row.balanced_accuracy:.4f}, "
            f"Spearman={row.spearman_probability_vs_continuous_va:.4f}"
        )
    print(f"  outputs: {output_dir}")


if __name__ == "__main__":
    main()
