"""Train and compare EMOPIA-only, CP-WTC-only, and mixed V4 baselines.

The three regimes use the same 16 V4 global features, model families, parameter
grids, and preprocessing. Hyperparameters are selected on validation data only.
Every regime is evaluated separately on the held-out EMOPIA test set and the
piece-grouped CP-WTC test set.

Two artifact sets are saved:

* ``evaluation_train_only`` models are fitted on training data only and produce
  the reported test metrics.
* ``deployment_train_val`` models are refitted on train + validation after model
  selection. They are intended for later scoring, not for re-evaluating the
  same test sets.

CP-WTC rows always retain the deterministic ``group_split`` created by
``prepare_cp_wtc.py``; the script asserts that no ``piece_num`` crosses splits.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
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
from sklearn.model_selection import ParameterGrid
from sklearn.utils.class_weight import compute_sample_weight


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.evaluate_cp_wtc_v4_external_benchmark import (  # noqa: E402
    prepare_rows as prepare_cp_rows,
)
from scripts.train_emopia_v4_internal_benchmark import (  # noqa: E402
    MODELS,
    PARAMETER_GRIDS,
    build_pipeline,
    predict_positive_probability,
    prepare_feature_rows as prepare_emopia_rows,
)
from src.features.global_midi_extractor_v4 import (  # noqa: E402
    GLOBAL_MODEL_FEATURE_COLUMNS,
)


TASKS = ("arousal", "valence")
REGIMES = ("emopia_only", "cp_only", "mixed")
DATASETS = ("EMOPIA", "CP-WTC")
SPLITS = ("train", "val", "test")


def normalize_piece_num(value: object) -> str:
    if pd.isna(value):
        raise ValueError("CP-WTC piece_num contains a missing value.")
    try:
        numeric = float(value)
        if numeric.is_integer():
            return str(int(numeric))
    except (TypeError, ValueError):
        pass
    return str(value).strip()


def prepare_emopia(features_path: Path, split_dir: Path) -> pd.DataFrame:
    if not features_path.exists():
        raise FileNotFoundError(f"EMOPIA feature CSV not found: {features_path}")
    frame = prepare_emopia_rows(pd.read_csv(features_path), split_dir).copy()
    frame["dataset"] = "EMOPIA"
    frame["group_id"] = frame["song_id"].astype(str)
    frame["piece_num"] = np.nan
    frame["pianist_id"] = np.nan
    frame["pianist_name"] = np.nan
    frame["robust_arousal"] = np.nan
    frame["robust_valence"] = np.nan
    return frame


def assert_cp_piece_splits(frame: pd.DataFrame) -> None:
    required = {"piece_num", "split"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError("CP-WTC rows are missing: " + ", ".join(sorted(missing)))
    leakage = frame.groupby("piece_num")["split"].nunique()
    if (leakage > 1).any():
        bad = leakage[leakage > 1].index.tolist()
        raise ValueError(f"CP-WTC piece leakage across train/val/test: {bad[:10]}")
    if set(frame["split"].unique()) != set(SPLITS):
        raise ValueError(
            f"Expected CP-WTC train/val/test; found {sorted(frame['split'].unique())}."
        )


def prepare_cp(features_path: Path, manifest_path: Path) -> pd.DataFrame:
    frame = prepare_cp_rows(features_path, manifest_path).copy()
    missing_features = sorted(
        set(GLOBAL_MODEL_FEATURE_COLUMNS).difference(frame.columns)
    )
    if missing_features:
        raise ValueError("CP-WTC is missing V4 features: " + ", ".join(missing_features))
    frame[GLOBAL_MODEL_FEATURE_COLUMNS] = frame[GLOBAL_MODEL_FEATURE_COLUMNS].apply(
        pd.to_numeric, errors="coerce"
    )
    frame["piece_num"] = frame["piece_num"].map(normalize_piece_num)
    frame["split"] = frame["group_split"].astype(str).str.lower()
    frame["dataset"] = "CP-WTC"
    frame["group_id"] = frame["piece_num"]
    frame["song_id"] = np.nan
    for task in TASKS:
        frame[f"{task}_binary"] = pd.to_numeric(
            frame[f"{task}_binary"], errors="coerce"
        )
    assert_cp_piece_splits(frame)
    return frame


def task_rows(frame: pd.DataFrame, task: str) -> pd.DataFrame:
    evaluable = frame[f"{task}_binary"].isin([0, 1])
    result = frame.loc[evaluable].copy()
    result[f"{task}_binary"] = result[f"{task}_binary"].astype(int)
    return result.reset_index(drop=True)


def regime_rows(
    emopia: pd.DataFrame,
    cp_wtc: pd.DataFrame,
    regime: str,
    split: str,
) -> pd.DataFrame:
    if regime == "emopia_only":
        return emopia[emopia["split"].eq(split)].copy()
    if regime == "cp_only":
        return cp_wtc[cp_wtc["split"].eq(split)].copy()
    if regime == "mixed":
        return pd.concat(
            [
                emopia[emopia["split"].eq(split)],
                cp_wtc[cp_wtc["split"].eq(split)],
            ],
            ignore_index=True,
        )
    raise ValueError(f"Unknown regime: {regime}")


def balanced_dataset_class_weights(
    y: pd.Series,
    datasets: pd.Series,
) -> np.ndarray:
    """Give each dataset equal total weight and balance classes within it."""

    y = y.reset_index(drop=True)
    datasets = datasets.reset_index(drop=True)
    weights = np.zeros(len(y), dtype=float)
    unique_datasets = sorted(datasets.unique())
    for dataset in unique_datasets:
        positions = np.flatnonzero(datasets.eq(dataset).to_numpy())
        local_y = y.iloc[positions]
        if local_y.nunique() != 2:
            raise ValueError(
                f"Training subset {dataset} does not contain both binary classes."
            )
        local_weights = compute_sample_weight(class_weight="balanced", y=local_y)
        local_weights = local_weights / local_weights.sum()
        weights[positions] = local_weights / len(unique_datasets)
    weights *= len(weights) / weights.sum()
    return weights


def fit_model(
    model: object,
    frame: pd.DataFrame,
    task: str,
) -> object:
    X = frame[GLOBAL_MODEL_FEATURE_COLUMNS]
    y = frame[f"{task}_binary"].astype(int).reset_index(drop=True)
    datasets = frame["dataset"].reset_index(drop=True)
    weights = balanced_dataset_class_weights(y, datasets)
    model.fit(X, y, model__sample_weight=weights)
    return model


def validation_score(
    model: object,
    validation: pd.DataFrame,
    task: str,
) -> Tuple[float, Dict[str, float]]:
    per_dataset: Dict[str, float] = {}
    for dataset, local in validation.groupby("dataset", sort=True):
        y = local[f"{task}_binary"].astype(int)
        if y.nunique() != 2:
            raise ValueError(
                f"Validation subset {dataset}/{task} does not contain both classes."
            )
        probability = predict_positive_probability(
            model, local[GLOBAL_MODEL_FEATURE_COLUMNS]
        )
        per_dataset[str(dataset)] = float(roc_auc_score(y, probability))
    # A macro average prevents the larger dataset from dominating mixed selection.
    return float(np.mean(list(per_dataset.values()))), per_dataset


def tune_on_validation(
    regime: str,
    model_name: str,
    task: str,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    random_state: int,
    n_jobs: int,
) -> Tuple[Dict[str, object], pd.DataFrame]:
    rows: List[Dict[str, object]] = []
    best_params: Dict[str, object] | None = None
    best_score = -np.inf
    for candidate, params in enumerate(ParameterGrid(PARAMETER_GRIDS[model_name]), start=1):
        model = build_pipeline(model_name, random_state, n_jobs)
        model.set_params(**params)
        fit_model(model, train, task)
        score, per_dataset = validation_score(model, validation, task)
        row: Dict[str, object] = {
            "regime": regime,
            "model": model_name,
            "task": task,
            "candidate": candidate,
            "selection_metric": "macro_dataset_validation_roc_auc",
            "selection_score": score,
            "parameters_json": json.dumps(params, sort_keys=True),
        }
        for dataset in DATASETS:
            row[f"{dataset.lower().replace('-', '_')}_validation_roc_auc"] = (
                per_dataset.get(dataset, np.nan)
            )
        rows.append(row)
        if score > best_score:
            best_score = score
            best_params = dict(params)
    if best_params is None:
        raise RuntimeError(f"No valid hyperparameters for {regime}/{model_name}/{task}.")
    return best_params, pd.DataFrame(rows)


def metric_row(
    regime: str,
    model_name: str,
    task: str,
    dataset: str,
    frame: pd.DataFrame,
    probability: np.ndarray,
) -> Dict[str, object]:
    y = frame[f"{task}_binary"].astype(int)
    prediction = (probability >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    return {
        "regime": regime,
        "model": model_name,
        "task": task,
        "test_dataset": dataset,
        "n_samples": len(frame),
        "n_groups": frame["group_id"].nunique(),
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
    }


def prediction_frame(
    regime: str,
    model_name: str,
    task: str,
    frame: pd.DataFrame,
    probability: np.ndarray,
) -> pd.DataFrame:
    columns = [
        "dataset",
        "sample_id",
        "group_id",
        "song_id",
        "piece_num",
        "pianist_id",
        "pianist_name",
        "quadrant",
        "robust_arousal",
        "robust_valence",
    ]
    result = frame[columns].copy()
    result["regime"] = regime
    result["model"] = model_name
    result["task"] = task
    result["true_label"] = frame[f"{task}_binary"].astype(int).to_numpy()
    result["predicted_label"] = (probability >= 0.5).astype(int)
    result["predicted_probability"] = probability
    return result


def importance_frame(
    regime: str,
    model_name: str,
    task: str,
    model: object,
    test_frame: pd.DataFrame,
    repeats: int,
    random_state: int,
    n_jobs: int,
) -> pd.DataFrame:
    if model_name == "elasticnet":
        values = model.named_steps["model"].coef_[0]
        deviations = np.full(len(values), np.nan)
        importance_type = "standardized_coefficient"
        test_dataset = "not_applicable"
    else:
        result = permutation_importance(
            model,
            test_frame[GLOBAL_MODEL_FEATURE_COLUMNS],
            test_frame[f"{task}_binary"].astype(int),
            scoring="roc_auc",
            n_repeats=repeats,
            random_state=random_state,
            n_jobs=n_jobs,
        )
        values = result.importances_mean
        deviations = result.importances_std
        importance_type = "held_out_test_permutation_roc_auc"
        test_dataset = str(test_frame["dataset"].iloc[0])
    return pd.DataFrame(
        {
            "regime": regime,
            "model": model_name,
            "task": task,
            "test_dataset": test_dataset,
            "importance_type": importance_type,
            "feature": GLOBAL_MODEL_FEATURE_COLUMNS,
            "importance": values,
            "importance_std": deviations,
            "abs_importance": np.abs(values),
        }
    )


def split_summary(emopia: pd.DataFrame, cp_wtc: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for dataset, frame in (("EMOPIA", emopia), ("CP-WTC", cp_wtc)):
        for split in SPLITS:
            local = frame[frame["split"].eq(split)]
            rows.append(
                {
                    "dataset": dataset,
                    "split": split,
                    "n_samples": len(local),
                    "n_groups": local["group_id"].nunique(),
                    "arousal_evaluable": int(local["arousal_binary"].isin([0, 1]).sum()),
                    "valence_evaluable": int(local["valence_binary"].isin([0, 1]).sum()),
                    "Q1_count": int(local["quadrant"].eq("Q1").sum()),
                    "Q2_count": int(local["quadrant"].eq("Q2").sum()),
                    "Q3_count": int(local["quadrant"].eq("Q3").sum()),
                    "Q4_count": int(local["quadrant"].eq("Q4").sum()),
                }
            )
    return pd.DataFrame(rows)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compare EMOPIA-only, CP-WTC-only, and mixed binary emotion models "
            "using the same 16 V4 global features."
        )
    )
    parser.add_argument("--emopia-features", required=True)
    parser.add_argument("--emopia-split-dir", default="data/raw/EMOPIA+/split")
    parser.add_argument("--cp-features", required=True)
    parser.add_argument("--cp-manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--permutation-repeats", type=int, default=20)
    parser.add_argument(
        "--skip-permutation",
        action="store_true",
        help="Skip RF/GB test-set permutation importance.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    output_dir = Path(args.output_dir).expanduser()
    model_root = Path(args.model_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    model_root.mkdir(parents=True, exist_ok=True)

    emopia = prepare_emopia(
        Path(args.emopia_features).expanduser(),
        Path(args.emopia_split_dir).expanduser(),
    )
    cp_wtc = prepare_cp(
        Path(args.cp_features).expanduser(),
        Path(args.cp_manifest).expanduser(),
    )
    split_summary(emopia, cp_wtc).to_csv(
        output_dir / "dataset_split_summary.csv", index=False
    )

    search_frames: List[pd.DataFrame] = []
    selected_rows: List[Dict[str, object]] = []
    metric_rows: List[Dict[str, object]] = []
    prediction_frames: List[pd.DataFrame] = []
    importance_frames: List[pd.DataFrame] = []

    for regime in REGIMES:
        evaluation_dir = model_root / regime / "evaluation_train_only"
        deployment_dir = model_root / regime / "deployment_train_val"
        evaluation_dir.mkdir(parents=True, exist_ok=True)
        deployment_dir.mkdir(parents=True, exist_ok=True)
        for directory in (evaluation_dir, deployment_dir):
            with (directory / "selected_features.json").open("w", encoding="utf-8") as handle:
                json.dump(GLOBAL_MODEL_FEATURE_COLUMNS, handle, indent=2)

        for task in TASKS:
            emopia_task = task_rows(emopia, task)
            cp_task = task_rows(cp_wtc, task)
            train = regime_rows(emopia_task, cp_task, regime, "train").reset_index(drop=True)
            validation = regime_rows(emopia_task, cp_task, regime, "val").reset_index(drop=True)
            tests = {
                "EMOPIA": emopia_task[emopia_task["split"].eq("test")].reset_index(drop=True),
                "CP-WTC": cp_task[cp_task["split"].eq("test")].reset_index(drop=True),
            }

            for model_name in MODELS:
                best_params, search = tune_on_validation(
                    regime=regime,
                    model_name=model_name,
                    task=task,
                    train=train,
                    validation=validation,
                    random_state=args.random_state,
                    n_jobs=args.n_jobs,
                )
                search_frames.append(search)
                best_json = json.dumps(best_params, sort_keys=True)
                selected_search = search[search["parameters_json"].eq(best_json)].iloc[0]
                selected_rows.append(
                    {
                        "regime": regime,
                        "model": model_name,
                        "task": task,
                        "selection_metric": "macro_dataset_validation_roc_auc",
                        "selection_score": selected_search["selection_score"],
                        "parameters_json": best_json,
                    }
                )

                evaluation_model = build_pipeline(
                    model_name, args.random_state, args.n_jobs
                )
                evaluation_model.set_params(**best_params)
                fit_model(evaluation_model, train, task)
                joblib.dump(
                    evaluation_model,
                    evaluation_dir / f"{model_name}_{task}.joblib",
                )

                elastic_importance_written = False
                for test_dataset, test in tests.items():
                    probability = predict_positive_probability(
                        evaluation_model, test[GLOBAL_MODEL_FEATURE_COLUMNS]
                    )
                    metric_rows.append(
                        metric_row(
                            regime,
                            model_name,
                            task,
                            test_dataset,
                            test,
                            probability,
                        )
                    )
                    prediction_frames.append(
                        prediction_frame(
                            regime, model_name, task, test, probability
                        )
                    )
                    if model_name == "elasticnet":
                        if not elastic_importance_written:
                            importance_frames.append(
                                importance_frame(
                                    regime,
                                    model_name,
                                    task,
                                    evaluation_model,
                                    test,
                                    args.permutation_repeats,
                                    args.random_state,
                                    args.n_jobs,
                                )
                            )
                            elastic_importance_written = True
                    elif not args.skip_permutation:
                        importance_frames.append(
                            importance_frame(
                                regime,
                                model_name,
                                task,
                                evaluation_model,
                                test,
                                args.permutation_repeats,
                                args.random_state,
                                args.n_jobs,
                            )
                        )

                train_val = pd.concat([train, validation], ignore_index=True)
                deployment_model = build_pipeline(
                    model_name, args.random_state, args.n_jobs
                )
                deployment_model.set_params(**best_params)
                fit_model(deployment_model, train_val, task)
                joblib.dump(
                    deployment_model,
                    deployment_dir / f"{model_name}_{task}.joblib",
                )

    pd.concat(search_frames, ignore_index=True).to_csv(
        output_dir / "hyperparameter_search.csv", index=False
    )
    pd.DataFrame(selected_rows).to_csv(
        output_dir / "selected_hyperparameters.csv", index=False
    )
    pd.DataFrame(metric_rows).to_csv(output_dir / "model_metrics.csv", index=False)
    pd.concat(prediction_frames, ignore_index=True).to_csv(
        output_dir / "test_predictions.csv", index=False
    )
    if importance_frames:
        pd.concat(importance_frames, ignore_index=True).to_csv(
            output_dir / "feature_importance.csv", index=False
        )

    manifest: Mapping[str, object] = {
        "emopia_features": args.emopia_features,
        "emopia_split_dir": args.emopia_split_dir,
        "cp_features": args.cp_features,
        "cp_manifest": args.cp_manifest,
        "features": GLOBAL_MODEL_FEATURE_COLUMNS,
        "regimes": list(REGIMES),
        "models": list(MODELS),
        "tasks": list(TASKS),
        "selection": {
            "emopia_only": "EMOPIA validation ROC-AUC",
            "cp_only": "CP-WTC validation ROC-AUC",
            "mixed": "unweighted mean of EMOPIA and CP-WTC validation ROC-AUC",
        },
        "training_weights": (
            "equal total weight per dataset; balanced binary classes within each dataset"
        ),
        "evaluation_models": "trained on train only; used for reported test metrics",
        "deployment_models": "refitted on train+val after selection; do not reuse test for tuning",
        "cp_group_column": "piece_num",
        "cp_piece_leakage_check": "passed",
        "random_state": args.random_state,
    }
    with (output_dir / "run_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)

    metrics = pd.DataFrame(metric_rows)
    print("V4 cross-dataset baseline comparison complete")
    print("  regimes: EMOPIA-only, CP-WTC-only, mixed")
    print("  test metrics are reported separately for EMOPIA and CP-WTC")
    print("  CP-WTC split grouping: piece_num; leakage: none")
    for row in metrics.itertuples(index=False):
        print(
            f"  {row.regime}/{row.model}/{row.task}/{row.test_dataset}: "
            f"ROC-AUC={row.roc_auc:.4f}, balanced_accuracy={row.balanced_accuracy:.4f}"
        )
    print(f"  outputs: {output_dir}")
    print(f"  models: {model_root}")


if __name__ == "__main__":
    main()
