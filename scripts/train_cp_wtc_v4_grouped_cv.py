"""Run leakage-safe CP-WTC-only grouped cross-validation with V4 features.

The outer cross-validation loop produces out-of-fold predictions. The inner
loop selects hyperparameters using only pieces available in the corresponding
outer training fold. Both loops group by ``piece_num``, so all six pianist
performances of a Bach piece remain together.

This script intentionally uses the same 16 V4 global features, model families,
parameter grids, preprocessing, and balanced sample weighting as the EMOPIA V4
internal benchmark. Exact-midpoint neutral labels are retained in the source
manifest but excluded from the relevant binary task.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import ParameterGrid, StratifiedGroupKFold


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train_emopia_v4_internal_benchmark import (  # noqa: E402
    MODELS,
    PARAMETER_GRIDS,
    build_pipeline,
    fit_with_balanced_weights,
    predict_positive_probability,
)
from src.features.global_midi_extractor_v4 import (  # noqa: E402
    GLOBAL_MODEL_FEATURE_COLUMNS,
)


TASKS = ("arousal", "valence")
METADATA_COLUMNS = (
    "sample_id",
    "piece_num",
    "pianist_id",
    "pianist_name",
    "quadrant",
    "q_label_valid",
    "group_split",
    "robust_arousal",
    "robust_valence",
    "arousal_binary",
    "valence_binary",
)


def normalize_sample_id(value: object) -> str:
    return Path(str(value)).stem


def normalize_piece_num(value: object) -> str:
    if pd.isna(value):
        raise ValueError("piece_num contains a missing value.")
    try:
        numeric = float(value)
        if numeric.is_integer():
            return str(int(numeric))
    except (TypeError, ValueError):
        pass
    return str(value).strip()


def prepare_rows(features_path: Path, manifest_path: Path) -> pd.DataFrame:
    if not features_path.exists():
        raise FileNotFoundError(f"Feature CSV not found: {features_path}")
    if not manifest_path.exists():
        raise FileNotFoundError(f"CP-WTC manifest not found: {manifest_path}")

    features = pd.read_csv(features_path)
    manifest = pd.read_csv(manifest_path)

    status_column = next(
        (column for column in ("extraction_status", "status") if column in features),
        None,
    )
    if status_column is not None:
        failed = ~features[status_column].astype(str).str.lower().eq("ok")
        if failed.any():
            examples = features.loc[failed].head(10)
            raise ValueError(
                f"Feature CSV contains {int(failed.sum())} failed rows:\n"
                + examples.to_string(index=False)
            )

    if "sample_id" not in features:
        source_column = next(
            (
                column
                for column in ("file_name", "filename", "midi_path", "file_path")
                if column in features
            ),
            None,
        )
        if source_column is None:
            raise ValueError("Feature CSV needs sample_id or a filename/path column.")
        features["sample_id"] = features[source_column].map(normalize_sample_id)
    else:
        features["sample_id"] = features["sample_id"].map(normalize_sample_id)
    manifest["sample_id"] = manifest["sample_id"].map(normalize_sample_id)

    for name, frame in (("features", features), ("manifest", manifest)):
        if frame["sample_id"].duplicated().any():
            duplicate_ids = frame.loc[
                frame["sample_id"].duplicated(keep=False), "sample_id"
            ].tolist()
            raise ValueError(f"Duplicate sample IDs in {name}: {duplicate_ids[:10]}")

    missing_features = sorted(
        set(GLOBAL_MODEL_FEATURE_COLUMNS).difference(features.columns)
    )
    if missing_features:
        raise ValueError("Missing V4 model features: " + ", ".join(missing_features))
    missing_metadata = sorted(set(METADATA_COLUMNS).difference(manifest.columns))
    if missing_metadata:
        raise ValueError("Manifest is missing: " + ", ".join(missing_metadata))

    numeric_features = features[GLOBAL_MODEL_FEATURE_COLUMNS].apply(
        pd.to_numeric, errors="coerce"
    )
    entirely_missing = numeric_features.columns[
        numeric_features.notna().sum(axis=0).eq(0)
    ].tolist()
    if entirely_missing:
        raise ValueError("Features are entirely missing: " + ", ".join(entirely_missing))
    features[GLOBAL_MODEL_FEATURE_COLUMNS] = numeric_features

    joined = features.merge(
        manifest[list(METADATA_COLUMNS)],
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
    joined = joined.drop(columns="_merge")
    joined["piece_num"] = joined["piece_num"].map(normalize_piece_num)
    if joined["piece_num"].nunique() < 2:
        raise ValueError("At least two piece_num groups are required.")

    for task in TASKS:
        joined[f"{task}_binary"] = pd.to_numeric(
            joined[f"{task}_binary"], errors="coerce"
        )
        joined[f"robust_{task}"] = pd.to_numeric(
            joined[f"robust_{task}"], errors="coerce"
        )
    return joined.reset_index(drop=True)


def safe_correlation(x: pd.Series, y: pd.Series, rank: bool = False) -> float:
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
    outer_fold: str | int,
    frame: pd.DataFrame,
) -> Dict[str, object]:
    y = frame["true_label"].astype(int)
    probability = frame["predicted_probability"].astype(float)
    prediction = (probability >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    return {
        "dataset": "CP-WTC",
        "evaluation": "piece_grouped_nested_cv",
        "model": model_name,
        "task": task,
        "scope": scope,
        "outer_fold": outer_fold,
        "n_samples": len(frame),
        "n_pieces": frame["piece_num"].nunique(),
        "n_low": int(y.eq(0).sum()),
        "n_high": int(y.eq(1).sum()),
        "n_features": len(GLOBAL_MODEL_FEATURE_COLUMNS),
        "decision_threshold": 0.5,
        "accuracy": accuracy_score(y, prediction),
        "balanced_accuracy": balanced_accuracy_score(y, prediction),
        "roc_auc": roc_auc_score(y, probability),
        "f1": f1_score(y, prediction, zero_division=0),
        "brier_score": brier_score_loss(y, probability),
        "log_loss": log_loss(y, probability, labels=[0, 1]),
        "sensitivity": tp / (tp + fn) if tp + fn else np.nan,
        "specificity": tn / (tn + fp) if tn + fp else np.nan,
        "confusion_tn": int(tn),
        "confusion_fp": int(fp),
        "confusion_fn": int(fn),
        "confusion_tp": int(tp),
        "pearson_probability_vs_continuous_va": safe_correlation(
            frame["predicted_probability"], frame[f"robust_{task}"]
        ),
        "spearman_probability_vs_continuous_va": safe_correlation(
            frame["predicted_probability"],
            frame[f"robust_{task}"],
            rank=True,
        ),
    }


def grouped_splits(
    frame: pd.DataFrame,
    task: str,
    n_splits: int,
    random_state: int,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    if frame["piece_num"].nunique() < n_splits:
        raise ValueError(
            f"{task}: {n_splits} folds requested but only "
            f"{frame['piece_num'].nunique()} pieces are available."
        )
    splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )
    dummy = np.zeros(len(frame), dtype=np.int8)
    y = frame[f"{task}_binary"].astype(int).to_numpy()
    groups = frame["piece_num"].to_numpy()
    splits = list(splitter.split(dummy, y, groups))
    for fold, (train_index, test_index) in enumerate(splits, start=1):
        train_groups = set(groups[train_index])
        test_groups = set(groups[test_index])
        overlap = train_groups.intersection(test_groups)
        if overlap:
            raise AssertionError(f"{task} fold {fold} leaks pieces: {sorted(overlap)}")
        if len(np.unique(y[train_index])) != 2 or len(np.unique(y[test_index])) != 2:
            raise ValueError(
                f"{task} fold {fold} does not contain both classes in train/test."
            )
    return splits


def tune_grouped_inner_cv(
    model_name: str,
    task: str,
    frame: pd.DataFrame,
    n_splits: int,
    random_state: int,
    n_jobs: int,
    outer_fold: int,
) -> Tuple[Dict[str, object], pd.DataFrame]:
    X = frame[GLOBAL_MODEL_FEATURE_COLUMNS].reset_index(drop=True)
    y = frame[f"{task}_binary"].astype(int).reset_index(drop=True)
    groups = frame["piece_num"].reset_index(drop=True)
    splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state + outer_fold,
    )
    inner_splits = list(splitter.split(X, y, groups))

    search_rows: List[Dict[str, object]] = []
    best_params: Dict[str, object] | None = None
    best_mean_auc = -np.inf
    best_std_auc = np.inf
    for candidate, params in enumerate(ParameterGrid(PARAMETER_GRIDS[model_name]), start=1):
        fold_aucs: List[float] = []
        for inner_fold, (train_index, val_index) in enumerate(inner_splits, start=1):
            train_groups = set(groups.iloc[train_index])
            val_groups = set(groups.iloc[val_index])
            if train_groups.intersection(val_groups):
                raise AssertionError(
                    f"Inner leakage in {task} outer={outer_fold} inner={inner_fold}."
                )
            model = build_pipeline(model_name, random_state, n_jobs)
            model.set_params(**params)
            fit_with_balanced_weights(model, X.iloc[train_index], y.iloc[train_index])
            probability = predict_positive_probability(model, X.iloc[val_index])
            fold_aucs.append(roc_auc_score(y.iloc[val_index], probability))

        mean_auc = float(np.mean(fold_aucs))
        std_auc = float(np.std(fold_aucs, ddof=0))
        search_rows.append(
            {
                "model": model_name,
                "task": task,
                "outer_fold": outer_fold,
                "candidate": candidate,
                "inner_folds": n_splits,
                "mean_inner_roc_auc": mean_auc,
                "std_inner_roc_auc": std_auc,
                "parameters_json": json.dumps(params, sort_keys=True),
            }
        )
        if mean_auc > best_mean_auc or (
            np.isclose(mean_auc, best_mean_auc) and std_auc < best_std_auc
        ):
            best_mean_auc = mean_auc
            best_std_auc = std_auc
            best_params = dict(params)

    if best_params is None:
        raise RuntimeError(f"No valid parameters for {model_name}/{task}/fold {outer_fold}.")
    return best_params, pd.DataFrame(search_rows)


def fold_importance(
    model_name: str,
    task: str,
    outer_fold: int,
    model: object,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    repeats: int,
    random_state: int,
    n_jobs: int,
) -> pd.DataFrame:
    if model_name == "elasticnet":
        values = model.named_steps["model"].coef_[0]
        deviations = np.full(len(values), np.nan)
        importance_type = "outer_fold_standardized_coefficient"
    else:
        result = permutation_importance(
            model,
            X_test,
            y_test,
            scoring="roc_auc",
            n_repeats=repeats,
            random_state=random_state + outer_fold,
            n_jobs=n_jobs,
        )
        values = result.importances_mean
        deviations = result.importances_std
        importance_type = "outer_fold_permutation_roc_auc"
    return pd.DataFrame(
        {
            "model": model_name,
            "task": task,
            "outer_fold": outer_fold,
            "importance_type": importance_type,
            "feature": GLOBAL_MODEL_FEATURE_COLUMNS,
            "importance": values,
            "importance_std_within_fold": deviations,
            "abs_importance": np.abs(values),
        }
    )


def summarize_importance(frame: pd.DataFrame) -> pd.DataFrame:
    grouped = frame.groupby(
        ["model", "task", "importance_type", "feature"], sort=False
    )
    summary = grouped.agg(
        fold_count=("outer_fold", "nunique"),
        importance_mean=("importance", "mean"),
        importance_std_across_folds=("importance", "std"),
        mean_abs_importance=("abs_importance", "mean"),
        mean_within_fold_importance_std=("importance_std_within_fold", "mean"),
    ).reset_index()
    signs = grouped["importance"].agg(
        positive_fold_count=lambda values: int((values > 0).sum()),
        negative_fold_count=lambda values: int((values < 0).sum()),
        zero_fold_count=lambda values: int((values == 0).sum()),
    ).reset_index()
    return summary.merge(
        signs,
        on=["model", "task", "importance_type", "feature"],
        validate="one_to_one",
    ).sort_values(["task", "model", "mean_abs_importance"], ascending=[True, True, False])


def calibration_rows(predictions: pd.DataFrame, n_bins: int) -> pd.DataFrame:
    rows: List[pd.DataFrame] = []
    for (model_name, task), local in predictions.groupby(["model", "task"]):
        observed, predicted = calibration_curve(
            local["true_label"].astype(int),
            local["predicted_probability"].astype(float),
            n_bins=n_bins,
            strategy="quantile",
        )
        rows.append(
            pd.DataFrame(
                {
                    "dataset": "CP-WTC",
                    "evaluation": "piece_grouped_nested_cv_oof",
                    "model": model_name,
                    "task": task,
                    "bin": np.arange(1, len(observed) + 1),
                    "mean_predicted_probability": predicted,
                    "observed_positive_rate": observed,
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def fold_summary(assignments: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for (task, fold), local in assignments.groupby(["task", "outer_fold"]):
        rows.append(
            {
                "task": task,
                "outer_fold": fold,
                "n_samples": len(local),
                "n_pieces": local["piece_num"].nunique(),
                "n_low": int(local["true_label"].eq(0).sum()),
                "n_high": int(local["true_label"].eq(1).sum()),
                "piece_leakage": False,
            }
        )
    return pd.DataFrame(rows)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate ElasticNet, Random Forest, and Gradient Boosting on CP-WTC "
            "with nested StratifiedGroupKFold grouped by piece_num."
        )
    )
    parser.add_argument("--features-csv", required=True)
    parser.add_argument("--manifest-csv", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=4)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--permutation-repeats", type=int, default=20)
    parser.add_argument("--calibration-bins", type=int, default=10)
    parser.add_argument(
        "--skip-permutation",
        action="store_true",
        help="Skip RF/GB permutation importance for a faster first run.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    features_path = Path(args.features_csv).expanduser()
    manifest_path = Path(args.manifest_csv).expanduser()
    output_dir = Path(args.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    frame = prepare_rows(features_path, manifest_path)
    prediction_frames: List[pd.DataFrame] = []
    fold_metric_rows: List[Dict[str, object]] = []
    assignment_frames: List[pd.DataFrame] = []
    audit_rows: List[Dict[str, object]] = []
    search_frames: List[pd.DataFrame] = []
    selected_rows: List[Dict[str, object]] = []
    importance_frames: List[pd.DataFrame] = []

    for task in TASKS:
        evaluable = frame[f"{task}_binary"].isin([0, 1])
        task_frame = frame.loc[evaluable].reset_index(drop=True)
        task_frame[f"{task}_binary"] = task_frame[f"{task}_binary"].astype(int)
        outer_splits = grouped_splits(
            task_frame, task, args.outer_folds, args.random_state
        )

        for outer_fold, (train_index, test_index) in enumerate(outer_splits, start=1):
            outer_train = task_frame.iloc[train_index].reset_index(drop=True)
            outer_test = task_frame.iloc[test_index].reset_index(drop=True)
            train_pieces = set(outer_train["piece_num"])
            test_pieces = set(outer_test["piece_num"])
            overlap = train_pieces.intersection(test_pieces)
            if overlap:
                raise AssertionError(f"Outer fold {outer_fold} leaks pieces: {overlap}")
            audit_rows.append(
                {
                    "task": task,
                    "outer_fold": outer_fold,
                    "train_piece_count": len(train_pieces),
                    "test_piece_count": len(test_pieces),
                    "overlap_piece_count": len(overlap),
                    "overlap_pieces": "|".join(sorted(overlap)),
                }
            )

            assignment = outer_test[
                ["sample_id", "piece_num", "pianist_id", "quadrant"]
            ].copy()
            assignment["task"] = task
            assignment["outer_fold"] = outer_fold
            assignment["true_label"] = outer_test[f"{task}_binary"].to_numpy()
            assignment_frames.append(assignment)

            for model_name in MODELS:
                best_params, search = tune_grouped_inner_cv(
                    model_name=model_name,
                    task=task,
                    frame=outer_train,
                    n_splits=args.inner_folds,
                    random_state=args.random_state,
                    n_jobs=args.n_jobs,
                    outer_fold=outer_fold,
                )
                search_frames.append(search)
                selected_search = search.loc[
                    search["parameters_json"].eq(json.dumps(best_params, sort_keys=True))
                ].iloc[0]
                selected_rows.append(
                    {
                        "model": model_name,
                        "task": task,
                        "outer_fold": outer_fold,
                        "selection_method": "inner_piece_grouped_cv",
                        "selection_metric": "mean_inner_roc_auc",
                        "selected_mean_inner_roc_auc": selected_search[
                            "mean_inner_roc_auc"
                        ],
                        "selected_std_inner_roc_auc": selected_search[
                            "std_inner_roc_auc"
                        ],
                        "parameters_json": json.dumps(best_params, sort_keys=True),
                    }
                )

                X_train = outer_train[GLOBAL_MODEL_FEATURE_COLUMNS]
                y_train = outer_train[f"{task}_binary"].astype(int)
                X_test = outer_test[GLOBAL_MODEL_FEATURE_COLUMNS]
                y_test = outer_test[f"{task}_binary"].astype(int)
                model = build_pipeline(model_name, args.random_state, args.n_jobs)
                model.set_params(**best_params)
                fit_with_balanced_weights(model, X_train, y_train)
                probability = predict_positive_probability(model, X_test)

                prediction = outer_test[
                    [
                        "sample_id",
                        "piece_num",
                        "pianist_id",
                        "pianist_name",
                        "quadrant",
                        "group_split",
                        "robust_arousal",
                        "robust_valence",
                    ]
                ].copy()
                prediction["model"] = model_name
                prediction["task"] = task
                prediction["outer_fold"] = outer_fold
                prediction["true_label"] = y_test.to_numpy()
                prediction["predicted_label"] = (probability >= 0.5).astype(int)
                prediction["predicted_probability"] = probability
                prediction_frames.append(prediction)
                fold_metric_rows.append(
                    metric_row(model_name, task, "outer_fold", outer_fold, prediction)
                )

                if model_name == "elasticnet" or not args.skip_permutation:
                    importance_frames.append(
                        fold_importance(
                            model_name=model_name,
                            task=task,
                            outer_fold=outer_fold,
                            model=model,
                            X_test=X_test,
                            y_test=y_test,
                            repeats=args.permutation_repeats,
                            random_state=args.random_state,
                            n_jobs=args.n_jobs,
                        )
                    )

    assignments = pd.concat(assignment_frames, ignore_index=True)
    leaked = assignments.groupby(["task", "piece_num"])["outer_fold"].nunique()
    if (leaked > 1).any():
        bad = leaked[leaked > 1].index.tolist()
        raise AssertionError(f"Pieces assigned to multiple outer folds: {bad[:10]}")
    duplicate_oof = assignments.duplicated(["task", "sample_id"]).any()
    if duplicate_oof:
        raise AssertionError("A sample appears in more than one outer test fold.")

    predictions = pd.concat(prediction_frames, ignore_index=True)
    overall_rows: List[Dict[str, object]] = []
    for (model_name, task), local in predictions.groupby(["model", "task"]):
        overall_rows.append(
            metric_row(model_name, task, "overall_oof", "all", local)
        )
    metrics = pd.concat(
        [pd.DataFrame(fold_metric_rows), pd.DataFrame(overall_rows)], ignore_index=True
    )

    assignments.to_csv(output_dir / "fold_assignments.csv", index=False)
    fold_summary(assignments).to_csv(output_dir / "fold_summary.csv", index=False)
    pd.DataFrame(audit_rows).to_csv(output_dir / "group_leakage_audit.csv", index=False)
    predictions.to_csv(output_dir / "oof_predictions.csv", index=False)
    metrics.to_csv(output_dir / "model_metrics.csv", index=False)
    pd.concat(search_frames, ignore_index=True).to_csv(
        output_dir / "hyperparameter_search.csv", index=False
    )
    pd.DataFrame(selected_rows).to_csv(
        output_dir / "selected_hyperparameters_by_fold.csv", index=False
    )
    calibration_rows(predictions, args.calibration_bins).to_csv(
        output_dir / "calibration_bins.csv", index=False
    )
    if importance_frames:
        importances = pd.concat(importance_frames, ignore_index=True)
        importances.to_csv(output_dir / "feature_importance_by_fold.csv", index=False)
        summarize_importance(importances).to_csv(
            output_dir / "feature_importance_summary.csv", index=False
        )

    neutral_counts = {
        task: int((~frame[f"{task}_binary"].isin([0, 1])).sum()) for task in TASKS
    }
    run_manifest: Mapping[str, object] = {
        "features_csv": str(features_path),
        "cp_wtc_manifest_csv": str(manifest_path),
        "extractor": "global_midi_extractor_v4",
        "features": GLOBAL_MODEL_FEATURE_COLUMNS,
        "models": list(MODELS),
        "tasks": list(TASKS),
        "evaluation": "nested_stratified_group_k_fold",
        "group_column": "piece_num",
        "outer_folds": args.outer_folds,
        "inner_folds": args.inner_folds,
        "random_state": args.random_state,
        "class_balance": "balanced_sample_weight_within_each_training_fold",
        "neutral_or_missing_rows_excluded_by_task": neutral_counts,
        "permutation_repeats": args.permutation_repeats,
        "permutation_skipped": args.skip_permutation,
        "leakage_check": "passed",
    }
    with (output_dir / "run_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(run_manifest, handle, indent=2)

    print("CP-WTC V4 piece-grouped nested CV complete")
    print(f"  source rows: {len(frame)}")
    print(f"  unique pieces: {frame['piece_num'].nunique()}")
    print(f"  features: {len(GLOBAL_MODEL_FEATURE_COLUMNS)}")
    print("  grouping: piece_num (all pianist performances kept together)")
    print("  piece leakage: none")
    for row in metrics[metrics["scope"].eq("overall_oof")].itertuples(index=False):
        print(
            f"  {row.model}/{row.task}: OOF ROC-AUC={row.roc_auc:.4f}, "
            f"balanced_accuracy={row.balanced_accuracy:.4f}, F1={row.f1:.4f}"
        )
    print(f"  outputs: {output_dir}")


if __name__ == "__main__":
    main()
