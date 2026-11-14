"""Create reusable figures for the CP-WTC V4 piece-grouped CV benchmark."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


MODELS = ("elasticnet", "random_forest", "gradient_boosting")
MODEL_LABELS = {
    "elasticnet": "ElasticNet",
    "random_forest": "Random Forest",
    "gradient_boosting": "Gradient Boosting",
}
MODEL_COLORS = {
    "elasticnet": "#3274A1",
    "random_forest": "#E1812C",
    "gradient_boosting": "#3A923A",
}
TASKS = ("arousal", "valence")
TASK_LABELS = {"arousal": "Arousal", "valence": "Valence"}


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "figure.titlesize": 15,
            "legend.fontsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.22,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_overall_metrics(metrics: pd.DataFrame, output: Path) -> None:
    overall = metrics[metrics["scope"].eq("overall_oof")]
    specs = (
        ("roc_auc", "ROC-AUC", True),
        ("balanced_accuracy", "Balanced accuracy", True),
        ("brier_score", "Brier score (lower is better)", False),
    )
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.4))
    x = np.arange(len(MODELS))
    for row, task in enumerate(TASKS):
        local = overall[overall["task"].eq(task)]
        for column, (metric, title, higher_is_better) in enumerate(specs):
            axis = axes[row, column]
            values = [
                local.loc[local["model"].eq(model), metric].iloc[0] for model in MODELS
            ]
            bars = axis.bar(
                x,
                values,
                color=[MODEL_COLORS[model] for model in MODELS],
                width=0.68,
            )
            axis.bar_label(bars, fmt="%.3f", padding=2, fontsize=8)
            axis.set_title(title)
            axis.set_xticks(x, [MODEL_LABELS[model] for model in MODELS], rotation=12)
            axis.set_ylabel(TASK_LABELS[task] if column == 0 else "")
            if higher_is_better:
                axis.set_ylim(0.4, 1.03)
            else:
                axis.set_ylim(0, max(0.3, max(values) * 1.25))
    fig.suptitle("CP-WTC-Only Piece-Grouped Cross-Validation", y=1.01)
    fig.text(
        0.5,
        -0.01,
        "Nested CV grouped by piece_num; all six pianist performances stay in one fold.",
        ha="center",
        color="#555555",
        fontsize=9,
    )
    fig.tight_layout()
    save(fig, output)


def plot_fold_auc(metrics: pd.DataFrame, output: Path) -> None:
    folds = metrics[metrics["scope"].eq("outer_fold")]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.7), sharey=True)
    rng = np.random.default_rng(42)
    for axis, task in zip(axes, TASKS):
        local = folds[folds["task"].eq(task)]
        for position, model in enumerate(MODELS):
            values = local.loc[local["model"].eq(model), "roc_auc"].to_numpy(float)
            jitter = rng.uniform(-0.06, 0.06, size=len(values))
            axis.scatter(
                np.full(len(values), position) + jitter,
                values,
                s=45,
                color=MODEL_COLORS[model],
                alpha=0.8,
                zorder=3,
            )
            axis.hlines(
                np.mean(values),
                position - 0.2,
                position + 0.2,
                color="#222222",
                linewidth=2,
            )
        axis.set_title(TASK_LABELS[task])
        axis.set_xticks(range(len(MODELS)), [MODEL_LABELS[m] for m in MODELS], rotation=12)
        axis.set_ylim(0.35, 1.02)
        axis.axhline(0.5, color="#777777", linestyle="--", linewidth=0.9)
    axes[0].set_ylabel("Outer-fold ROC-AUC")
    fig.suptitle("Variation Across Held-Out Piece Folds", y=1.02)
    fig.tight_layout()
    save(fig, output)


def plot_correlations(metrics: pd.DataFrame, output: Path) -> None:
    overall = metrics[metrics["scope"].eq("overall_oof")]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.7), sharey=True)
    x = np.arange(len(MODELS))
    width = 0.36
    for axis, task in zip(axes, TASKS):
        local = overall[overall["task"].eq(task)]
        pearson = [
            local.loc[
                local["model"].eq(model),
                "pearson_probability_vs_continuous_va",
            ].iloc[0]
            for model in MODELS
        ]
        spearman = [
            local.loc[
                local["model"].eq(model),
                "spearman_probability_vs_continuous_va",
            ].iloc[0]
            for model in MODELS
        ]
        first = axis.bar(x - width / 2, pearson, width, color="#6A3D9A", label="Pearson")
        second = axis.bar(x + width / 2, spearman, width, color="#1B9E77", label="Spearman")
        axis.bar_label(first, fmt="%.2f", padding=2, fontsize=8)
        axis.bar_label(second, fmt="%.2f", padding=2, fontsize=8)
        axis.set_title(TASK_LABELS[task])
        axis.set_xticks(x, [MODEL_LABELS[m] for m in MODELS], rotation=12)
        axis.set_ylim(-0.1, 1.0)
    axes[0].set_ylabel("OOF probability vs continuous CP-WTC rating")
    axes[1].legend(frameon=False)
    fig.suptitle("Continuous VA Association from Out-of-Fold Predictions", y=1.02)
    fig.tight_layout()
    save(fig, output)


def plot_importance(importance: pd.DataFrame, output: Path, top_n: int) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.4))
    for row, task in enumerate(TASKS):
        for column, model in enumerate(MODELS):
            axis = axes[row, column]
            local = importance[
                importance["task"].eq(task) & importance["model"].eq(model)
            ].nlargest(top_n, "mean_abs_importance")
            local = local.sort_values("mean_abs_importance", ascending=True)
            values = local["importance_mean"].to_numpy(float)
            colors = np.where(values >= 0, "#3274A1", "#C44E52")
            axis.barh(local["feature"], values, color=colors)
            axis.axvline(0, color="#333333", linewidth=0.8)
            if row == 0:
                axis.set_title(MODEL_LABELS[model])
            if column == 0:
                axis.set_ylabel(TASK_LABELS[task])
            label = (
                "Mean standardized coefficient"
                if model == "elasticnet"
                else "Mean held-out permutation importance"
            )
            axis.set_xlabel(label)
    fig.suptitle("Top V4 Features Across Piece-Grouped Outer Folds", y=1.01)
    fig.tight_layout()
    save(fig, output)


def plot_calibration(calibration: pd.DataFrame, output: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.8), sharex=True, sharey=True)
    for row, task in enumerate(TASKS):
        for column, model in enumerate(MODELS):
            axis = axes[row, column]
            local = calibration[
                calibration["task"].eq(task) & calibration["model"].eq(model)
            ].sort_values("mean_predicted_probability")
            axis.plot([0, 1], [0, 1], color="#777777", linestyle="--", linewidth=1)
            axis.plot(
                local["mean_predicted_probability"],
                local["observed_positive_rate"],
                marker="o",
                color=MODEL_COLORS[model],
                linewidth=1.6,
            )
            if row == 0:
                axis.set_title(MODEL_LABELS[model])
            if column == 0:
                axis.set_ylabel(f"{TASK_LABELS[task]} observed high rate")
            axis.set_xlabel("Mean predicted probability")
            axis.set_xlim(0, 1)
            axis.set_ylim(0, 1)
            axis.set_aspect("equal", adjustable="box")
    fig.suptitle("Out-of-Fold Probability Calibration", y=1.01)
    fig.tight_layout()
    save(fig, output)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plot CP-WTC V4 piece-grouped cross-validation results."
    )
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--top-n", type=int, default=8)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    input_dir = Path(args.input_dir).expanduser()
    output_dir = Path(args.output_dir).expanduser()
    required = {
        "metrics": input_dir / "model_metrics.csv",
        "importance": input_dir / "feature_importance_summary.csv",
        "calibration": input_dir / "calibration_bins.csv",
    }
    missing = [str(path) for path in required.values() if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing grouped-CV outputs: " + ", ".join(missing))

    configure_style()
    metrics = pd.read_csv(required["metrics"])
    importance = pd.read_csv(required["importance"])
    calibration = pd.read_csv(required["calibration"])
    plot_overall_metrics(metrics, output_dir / "01_overall_oof_metrics.png")
    plot_fold_auc(metrics, output_dir / "02_outer_fold_roc_auc.png")
    plot_correlations(metrics, output_dir / "03_continuous_va_correlations.png")
    plot_importance(importance, output_dir / "04_feature_importance.png", args.top_n)
    plot_calibration(calibration, output_dir / "05_oof_calibration.png")
    print("CP-WTC grouped-CV figures complete")
    print(f"  output_dir: {output_dir}")


if __name__ == "__main__":
    main()
