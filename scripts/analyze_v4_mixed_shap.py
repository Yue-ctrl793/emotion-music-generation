"""Explain mixed V4 tree models with directional SHAP values.

The script uses the held-out EMOPIA and CP-WTC test rows and the matching
``evaluation_train_only`` models. Positive SHAP values push the prediction
toward the positive class (high arousal or high valence); negative values push
toward the low class. SHAP describes the fitted model, not causal effects.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train_v4_cross_dataset_baselines import (  # noqa: E402
    prepare_cp,
    prepare_emopia,
    task_rows,
)
from src.features.global_midi_extractor_v4 import (  # noqa: E402
    GLOBAL_MODEL_FEATURE_COLUMNS,
)


MODELS = ("random_forest", "gradient_boosting")
TASKS = ("arousal", "valence")
DATASETS = ("EMOPIA", "CP-WTC")


def positive_class_shap_values(explainer: object, matrix: np.ndarray) -> np.ndarray:
    """Normalize SHAP's old/new binary-class output shapes."""
    raw = explainer.shap_values(matrix)
    if isinstance(raw, list):
        if len(raw) != 2:
            raise ValueError(f"Expected two binary SHAP arrays, found {len(raw)}.")
        values = np.asarray(raw[1], dtype=float)
    else:
        values = np.asarray(raw, dtype=float)
        if values.ndim == 3 and values.shape[-1] == 2:
            values = values[:, :, 1]
        elif values.ndim == 3 and values.shape[0] == 2:
            values = values[1]
    if values.ndim != 2:
        raise ValueError(f"Unexpected SHAP array shape: {values.shape}")
    return values


def transform_for_tree(pipeline: object, frame: pd.DataFrame) -> np.ndarray:
    matrix = frame[GLOBAL_MODEL_FEATURE_COLUMNS]
    transformed = pipeline[:-1].transform(matrix)
    return np.asarray(transformed, dtype=float)


def direction_label(delta: float, tolerance: float = 1e-9) -> str:
    if delta > tolerance:
        return "higher values push high"
    if delta < -tolerance:
        return "higher values push low"
    return "no clear direction"


def summarize_shap(
    model_name: str,
    task: str,
    dataset: str,
    metadata: pd.DataFrame,
    feature_matrix: np.ndarray,
    shap_values: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    long_frames = []
    summary_rows = []
    for index, feature in enumerate(GLOBAL_MODEL_FEATURE_COLUMNS):
        feature_values = feature_matrix[:, index]
        contributions = shap_values[:, index]
        finite = np.isfinite(feature_values) & np.isfinite(contributions)
        local_values = feature_values[finite]
        local_shap = contributions[finite]
        if len(local_values):
            q25, q75 = np.quantile(local_values, [0.25, 0.75])
            low = local_shap[local_values <= q25]
            high = local_shap[local_values >= q75]
            low_mean = float(np.mean(low)) if len(low) else np.nan
            high_mean = float(np.mean(high)) if len(high) else np.nan
            delta = high_mean - low_mean
            correlation = (
                float(pd.Series(local_values).corr(pd.Series(local_shap), method="spearman"))
                if len(np.unique(local_values)) > 1
                else np.nan
            )
        else:
            q25 = q75 = low_mean = high_mean = delta = correlation = np.nan
        summary_rows.append(
            {
                "regime": "mixed",
                "model": model_name,
                "task": task,
                "test_dataset": dataset,
                "feature": feature,
                "n_samples": int(finite.sum()),
                "mean_abs_shap": float(np.mean(np.abs(local_shap))) if len(local_shap) else np.nan,
                "mean_shap": float(np.mean(local_shap)) if len(local_shap) else np.nan,
                "feature_q25": q25,
                "feature_q75": q75,
                "low_value_mean_shap": low_mean,
                "high_value_mean_shap": high_mean,
                "high_minus_low_shap": delta,
                "spearman_feature_shap": correlation,
                "direction": direction_label(delta),
            }
        )
        local = metadata.loc[finite, ["sample_id", "quadrant"]].reset_index(drop=True)
        local["regime"] = "mixed"
        local["model"] = model_name
        local["task"] = task
        local["test_dataset"] = dataset
        local["feature"] = feature
        local["feature_value"] = local_values
        local["shap_value"] = local_shap
        long_frames.append(local)
    return pd.DataFrame(summary_rows), pd.concat(long_frames, ignore_index=True)


def display_name(feature: str) -> str:
    return feature.removeprefix("global_").replace("_per_sec", "/sec").replace("_", " ")


def directional_beeswarm(
    summaries: pd.DataFrame,
    values: pd.DataFrame,
    model_name: str,
    dataset: str,
    output_path: Path,
    top_n: int,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 8), constrained_layout=True)
    rng = np.random.default_rng(42)
    scatter = None
    for axis, task in zip(axes, TASKS):
        ranked = (
            summaries[
                summaries["model"].eq(model_name)
                & summaries["task"].eq(task)
                & summaries["test_dataset"].eq(dataset)
            ]
            .nlargest(top_n, "mean_abs_shap")
            .iloc[::-1]
        )
        for y_position, feature in enumerate(ranked["feature"]):
            local = values[
                values["model"].eq(model_name)
                & values["task"].eq(task)
                & values["test_dataset"].eq(dataset)
                & values["feature"].eq(feature)
            ]
            raw_feature = local["feature_value"].to_numpy(dtype=float)
            low, high = np.nanquantile(raw_feature, [0.05, 0.95])
            if not np.isfinite(low) or not np.isfinite(high) or high <= low:
                color_value = np.full(len(local), 0.5)
            else:
                color_value = np.clip((raw_feature - low) / (high - low), 0.0, 1.0)
            jitter = rng.uniform(-0.22, 0.22, len(local))
            scatter = axis.scatter(
                local["shap_value"],
                y_position + jitter,
                c=color_value,
                cmap="coolwarm",
                vmin=0,
                vmax=1,
                s=20,
                alpha=0.78,
                linewidths=0,
            )
        axis.axvline(0, color="#333333", linewidth=1)
        axis.set_yticks(range(len(ranked)))
        axis.set_yticklabels([display_name(value) for value in ranked["feature"]])
        axis.set_xlabel("SHAP contribution: low  ←  0  →  high")
        axis.set_title(f"{task.capitalize()}: top {len(ranked)}")
        axis.grid(axis="x", color="#dddddd", linewidth=0.7)
    if scatter is not None:
        colorbar = fig.colorbar(scatter, ax=axes, shrink=0.72, pad=0.02)
        colorbar.set_ticks([0, 1], labels=["Low feature value", "High feature value"])
    pretty_model = model_name.replace("_", " ").title()
    fig.suptitle(
        f"Mixed {pretty_model} directional SHAP on {dataset} test data\n"
        "Positive contributions push high arousal / high valence",
        fontsize=15,
        fontweight="bold",
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emopia-features", default="outputs/v4/emopia_features_v4.csv")
    parser.add_argument("--emopia-split-dir", default="data/raw/EMOPIA+/split")
    parser.add_argument("--cp-features", default="outputs/v4/cp_wtc_features_v4.csv")
    parser.add_argument("--cp-manifest", default="data/cp_wtc_processed/cp_wtc_manifest.csv")
    parser.add_argument(
        "--model-dir",
        default="models/v4/cross_dataset_baselines/mixed/evaluation_train_only",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/v4/cross_dataset_baselines/shap_mixed",
    )
    parser.add_argument("--top-n", type=int, default=10)
    return parser


def main() -> None:
    try:
        import shap
    except ImportError as error:
        raise RuntimeError("SHAP is required: python -m pip install shap") from error

    args = build_parser().parse_args()
    output_dir = Path(args.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    emopia = prepare_emopia(Path(args.emopia_features), Path(args.emopia_split_dir))
    cp_wtc = prepare_cp(Path(args.cp_features), Path(args.cp_manifest))
    test_frames = {
        "EMOPIA": emopia[emopia["split"].eq("test")].reset_index(drop=True),
        "CP-WTC": cp_wtc[cp_wtc["split"].eq("test")].reset_index(drop=True),
    }

    summary_frames = []
    long_frames = []
    model_dir = Path(args.model_dir).expanduser()
    for model_name in MODELS:
        for task in TASKS:
            pipeline = joblib.load(model_dir / f"{model_name}_{task}.joblib")
            estimator = pipeline.named_steps["model"]
            explainer = shap.TreeExplainer(estimator)
            for dataset, raw_test in test_frames.items():
                test = task_rows(raw_test, task)
                matrix = transform_for_tree(pipeline, test)
                shap_values = positive_class_shap_values(explainer, matrix)
                if shap_values.shape != matrix.shape:
                    raise ValueError(
                        f"SHAP shape {shap_values.shape} != feature shape {matrix.shape}"
                    )
                summary, long = summarize_shap(
                    model_name,
                    task,
                    dataset,
                    test,
                    matrix,
                    shap_values,
                )
                summary_frames.append(summary)
                long_frames.append(long)

    summaries = pd.concat(summary_frames, ignore_index=True)
    values = pd.concat(long_frames, ignore_index=True)
    summaries.to_csv(output_dir / "mixed_tree_shap_direction_summary.csv", index=False)
    values.to_csv(output_dir / "mixed_tree_shap_values_long.csv", index=False)
    for model_name in MODELS:
        for dataset in DATASETS:
            safe_dataset = dataset.lower().replace("-", "_")
            directional_beeswarm(
                summaries,
                values,
                model_name,
                dataset,
                output_dir / f"mixed_{model_name}_{safe_dataset}_directional_shap.png",
                args.top_n,
            )

    print("Mixed tree-model SHAP analysis complete")
    print(f"  models: {', '.join(MODELS)}")
    print("  positive SHAP: pushes high arousal / high valence")
    print(f"  outputs: {output_dir}")


if __name__ == "__main__":
    main()
