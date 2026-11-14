"""Create reusable visual diagnostics for internal/external emotion benchmarks."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Iterable, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


MODEL_ORDER = ("elasticnet", "random_forest", "gradient_boosting")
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
TASK_ORDER = ("arousal", "valence")
TASK_LABELS = {"arousal": "Arousal", "valence": "Valence"}
QUADRANTS = ("Q1", "Q2", "Q3", "Q4")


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
            "grid.linewidth": 0.7,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def save_figure(fig: plt.Figure, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def model_positions() -> Tuple[np.ndarray, list[str]]:
    return np.arange(len(MODEL_ORDER), dtype=float), [
        MODEL_LABELS[model] for model in MODEL_ORDER
    ]


def plot_internal_external(metrics: pd.DataFrame, output_path: Path) -> None:
    metric_specs = (
        ("roc_auc", "ROC-AUC", True),
        ("balanced_accuracy", "Balanced accuracy", True),
        ("brier_score", "Brier score (lower is better)", False),
    )
    evaluations = (
        ("emopia_internal_test", "EMOPIA internal test", "#4C4C4C"),
        ("cp_wtc_external_all", "CP-WTC external", "#2A9D8F"),
    )
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 7.8), sharex="col")
    x, labels = model_positions()
    width = 0.36
    for row_index, task in enumerate(TASK_ORDER):
        task_frame = metrics[metrics["task"].eq(task)]
        for column_index, (metric, title, higher_is_better) in enumerate(metric_specs):
            axis = axes[row_index, column_index]
            for eval_index, (evaluation, legend_label, color) in enumerate(evaluations):
                values = []
                for model in MODEL_ORDER:
                    local = task_frame[
                        task_frame["evaluation"].eq(evaluation)
                        & task_frame["model"].eq(model)
                    ]
                    values.append(local.iloc[0][metric] if len(local) else np.nan)
                offset = (eval_index - 0.5) * width
                bars = axis.bar(
                    x + offset,
                    values,
                    width=width,
                    color=color,
                    alpha=0.9,
                    label=legend_label,
                )
                axis.bar_label(bars, fmt="%.2f", padding=2, fontsize=8)
            axis.set_title(title)
            axis.set_xticks(x, labels, rotation=12)
            axis.set_ylabel(TASK_LABELS[task] if column_index == 0 else "")
            if higher_is_better:
                axis.set_ylim(0.45, 1.02)
            else:
                maximum = task_frame[metric].max()
                axis.set_ylim(0, max(0.26, maximum * 1.25))
            if row_index == 0 and column_index == 0:
                axis.legend(frameon=False, loc="lower left")
    fig.suptitle("EMOPIA Internal Test vs CP-WTC External Generalization", y=1.01)
    fig.text(
        0.5,
        -0.01,
        "All models use the same 16 V4 global features; CP-WTC was not used for model selection.",
        ha="center",
        color="#555555",
        fontsize=9,
    )
    fig.tight_layout()
    save_figure(fig, output_path)


def plot_threshold_behavior(external: pd.DataFrame, output_path: Path) -> None:
    overall = external[external["scope"].eq("all")].copy()
    overall["specificity"] = overall["confusion_tn"] / (
        overall["confusion_tn"] + overall["confusion_fp"]
    )
    overall["sensitivity"] = overall["confusion_tp"] / (
        overall["confusion_tp"] + overall["confusion_fn"]
    )
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True)
    x, labels = model_positions()
    width = 0.36
    for axis, task in zip(axes, TASK_ORDER):
        local = overall[overall["task"].eq(task)]
        sensitivity = [
            local.loc[local["model"].eq(model), "sensitivity"].iloc[0]
            for model in MODEL_ORDER
        ]
        specificity = [
            local.loc[local["model"].eq(model), "specificity"].iloc[0]
            for model in MODEL_ORDER
        ]
        bars_a = axis.bar(
            x - width / 2,
            sensitivity,
            width,
            color="#D55E00",
            label="Sensitivity (high class)",
        )
        bars_b = axis.bar(
            x + width / 2,
            specificity,
            width,
            color="#0072B2",
            label="Specificity (low class)",
        )
        axis.bar_label(bars_a, fmt="%.2f", padding=2, fontsize=8)
        axis.bar_label(bars_b, fmt="%.2f", padding=2, fontsize=8)
        axis.set_title(TASK_LABELS[task])
        axis.set_xticks(x, labels, rotation=12)
        axis.set_ylim(0, 1.08)
        axis.axhline(0.5, color="#777777", linewidth=0.8, linestyle="--")
    axes[0].set_ylabel("External-test rate at threshold 0.5")
    axes[1].legend(frameon=False, loc="lower right")
    fig.suptitle("CP-WTC Threshold Behavior", y=1.02)
    fig.tight_layout()
    save_figure(fig, output_path)


def plot_correlations(external: pd.DataFrame, output_path: Path) -> None:
    overall = external[external["scope"].eq("all")]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.7), sharey=True)
    x, labels = model_positions()
    width = 0.36
    for axis, task in zip(axes, TASK_ORDER):
        local = overall[overall["task"].eq(task)]
        pearson = [
            local.loc[
                local["model"].eq(model),
                "pearson_probability_vs_continuous_va",
            ].iloc[0]
            for model in MODEL_ORDER
        ]
        spearman = [
            local.loc[
                local["model"].eq(model),
                "spearman_probability_vs_continuous_va",
            ].iloc[0]
            for model in MODEL_ORDER
        ]
        bars_a = axis.bar(
            x - width / 2, pearson, width, color="#6A3D9A", label="Pearson"
        )
        bars_b = axis.bar(
            x + width / 2, spearman, width, color="#1B9E77", label="Spearman"
        )
        axis.bar_label(bars_a, fmt="%.2f", padding=2, fontsize=8)
        axis.bar_label(bars_b, fmt="%.2f", padding=2, fontsize=8)
        axis.set_title(TASK_LABELS[task])
        axis.set_xticks(x, labels, rotation=12)
        axis.set_ylim(0, 1.0)
    axes[0].set_ylabel("Correlation with continuous CP-WTC VA")
    axes[1].legend(frameon=False, loc="upper right")
    fig.suptitle("Do Binary Model Scores Track Continuous Emotion Ratings?", y=1.02)
    fig.tight_layout()
    save_figure(fig, output_path)


def plot_continuous_relationship(predictions: pd.DataFrame, output_path: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(14.2, 8.2), sharey=True)
    for row_index, task in enumerate(TASK_ORDER):
        x_column = f"robust_{task}"
        for column_index, model in enumerate(MODEL_ORDER):
            axis = axes[row_index, column_index]
            local = predictions[
                predictions["task"].eq(task) & predictions["model"].eq(model)
            ][[x_column, "predicted_probability"]].dropna()
            x = local[x_column].to_numpy(float)
            y = local["predicted_probability"].to_numpy(float)
            axis.scatter(x, y, s=16, alpha=0.32, color=MODEL_COLORS[model], edgecolors="none")
            if len(local) >= 2 and np.ptp(x) > 0:
                slope, intercept = np.polyfit(x, y, 1)
                x_line = np.linspace(x.min(), x.max(), 100)
                axis.plot(x_line, slope * x_line + intercept, color="#222222", linewidth=1.5)
            spearman = pd.Series(x).rank().corr(pd.Series(y).rank())
            axis.text(
                0.04,
                0.93,
                f"Spearman = {spearman:.2f}",
                transform=axis.transAxes,
                va="top",
                fontsize=9,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8},
            )
            if row_index == 0:
                axis.set_title(MODEL_LABELS[model])
            if column_index == 0:
                axis.set_ylabel(f"{TASK_LABELS[task]} high probability")
            axis.set_xlabel(f"CP-WTC robust {task}")
            axis.set_ylim(-0.03, 1.03)
    fig.suptitle("External Model Probability vs Continuous CP-WTC Ratings", y=1.01)
    fig.tight_layout()
    save_figure(fig, output_path)


def plot_quadrant_confusion(confusion: pd.DataFrame, output_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.25))
    image = None
    for axis, model in zip(axes, MODEL_ORDER):
        local = confusion[confusion["model"].eq(model)]
        matrix = (
            local.pivot(index="true_quadrant", columns="predicted_quadrant", values="count")
            .reindex(index=QUADRANTS, columns=QUADRANTS)
            .fillna(0)
            .to_numpy(float)
        )
        row_totals = matrix.sum(axis=1, keepdims=True)
        normalized = np.divide(matrix, row_totals, out=np.zeros_like(matrix), where=row_totals > 0)
        image = axis.imshow(normalized, vmin=0, vmax=1, cmap="Blues")
        for row in range(4):
            for column in range(4):
                value = normalized[row, column]
                color = "white" if value > 0.55 else "#202020"
                axis.text(column, row, f"{value:.0%}\n({int(matrix[row, column])})", ha="center", va="center", color=color, fontsize=8)
        axis.set_title(MODEL_LABELS[model])
        axis.set_xticks(range(4), QUADRANTS)
        axis.set_yticks(range(4), QUADRANTS)
        axis.set_xlabel("Predicted quadrant")
        axis.grid(False)
    axes[0].set_ylabel("True quadrant")
    if image is not None:
        colorbar = fig.colorbar(image, ax=axes, fraction=0.025, pad=0.03)
        colorbar.set_label("Row-normalized proportion")
    fig.suptitle("Derived Quadrant Confusion from Two Binary Models", y=1.02)
    fig.subplots_adjust(left=0.06, right=0.91, bottom=0.14, top=0.84, wspace=0.28)
    save_figure(fig, output_path)


def plot_calibration(calibration: pd.DataFrame, output_path: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(13.8, 8.0), sharex=True, sharey=True)
    for row_index, task in enumerate(TASK_ORDER):
        for column_index, model in enumerate(MODEL_ORDER):
            axis = axes[row_index, column_index]
            local = calibration[
                calibration["task"].eq(task) & calibration["model"].eq(model)
            ].sort_values("mean_predicted_probability")
            axis.plot([0, 1], [0, 1], color="#777777", linestyle="--", linewidth=1)
            axis.plot(
                local["mean_predicted_probability"],
                local["observed_positive_rate"],
                marker="o",
                markersize=4,
                linewidth=1.8,
                color=MODEL_COLORS[model],
            )
            if row_index == 0:
                axis.set_title(MODEL_LABELS[model])
            if column_index == 0:
                axis.set_ylabel(f"{TASK_LABELS[task]} observed high rate")
            if row_index == 1:
                axis.set_xlabel("Mean predicted probability")
            axis.set_xlim(0, 1)
            axis.set_ylim(0, 1)
            axis.set_aspect("equal", adjustable="box")
    fig.suptitle("CP-WTC External Probability Calibration", y=1.01)
    fig.tight_layout()
    save_figure(fig, output_path)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plot reusable internal/external emotion benchmark diagnostics."
    )
    parser.add_argument("--comparison-csv", required=True)
    parser.add_argument("--external-metrics-csv", required=True)
    parser.add_argument("--predictions-csv", required=True)
    parser.add_argument("--quadrant-confusion-csv", required=True)
    parser.add_argument("--calibration-csv", required=True)
    parser.add_argument("--output-dir", required=True)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    configure_style()
    output_dir = Path(args.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    comparison = pd.read_csv(Path(args.comparison_csv).expanduser())
    external = pd.read_csv(Path(args.external_metrics_csv).expanduser())
    predictions = pd.read_csv(Path(args.predictions_csv).expanduser())
    confusion = pd.read_csv(Path(args.quadrant_confusion_csv).expanduser())
    calibration = pd.read_csv(Path(args.calibration_csv).expanduser())

    plot_internal_external(comparison, output_dir / "01_internal_vs_external.png")
    plot_threshold_behavior(external, output_dir / "02_external_threshold_behavior.png")
    plot_correlations(external, output_dir / "03_continuous_va_correlations.png")
    plot_continuous_relationship(predictions, output_dir / "04_probability_vs_continuous_va.png")
    plot_quadrant_confusion(confusion, output_dir / "05_derived_quadrant_confusion.png")
    plot_calibration(calibration, output_dir / "06_external_calibration.png")
    print("Emotion benchmark visualizations complete")
    for path in sorted(output_dir.glob("*.png")):
        print(f"  {path}")


if __name__ == "__main__":
    main()
