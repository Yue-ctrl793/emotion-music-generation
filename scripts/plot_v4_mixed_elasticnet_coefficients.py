"""Plot mixed-domain ElasticNet standardized coefficients for both tasks."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


FEATURE_LABELS = {
    "estimated_tempo": "estimated tempo",
    "global_note_density_per_sec": "note density/sec",
    "global_onset_density_per_sec": "onset density/sec",
    "global_mean_velocity": "mean velocity",
    "global_velocity_std": "velocity std",
    "global_rhythm_irregularity": "rhythm irregularity",
    "global_mean_pitch": "mean pitch",
    "global_pitch_range": "pitch range",
    "mode_binary": "mode binary",
    "estimated_mode_continuous": "estimated mode continuous",
    "global_scale_tone_ratio": "scale tone ratio",
    "global_polyphony_mean_active": "polyphony mean active",
    "global_register_spread_mean": "register spread mean",
    "global_pairwise_consonance_mean": "pairwise consonance mean",
    "global_pairwise_consonance_std": "pairwise consonance std",
    "global_pairwise_consonance_p10": "pairwise consonance p10",
}


def plot_coefficients(frame: pd.DataFrame, output_path: Path, top_n: int) -> None:
    selected = frame[
        (frame["regime"] == "mixed")
        & (frame["model"] == "elasticnet")
        & (frame["importance_type"] == "standardized_coefficient")
    ].copy()
    if selected.empty:
        raise ValueError("No mixed ElasticNet standardized coefficients found.")

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.2))
    max_abs = 0.0
    task_frames = {}
    for task in ("arousal", "valence"):
        task_frame = (
            selected[(selected["task"] == task) & (selected["abs_importance"] > 1e-12)]
            .sort_values("abs_importance", ascending=False)
            .head(top_n)
            .sort_values("importance")
            .copy()
        )
        task_frame["display_feature"] = task_frame["feature"].map(FEATURE_LABELS).fillna(
            task_frame["feature"]
        )
        task_frames[task] = task_frame
        if not task_frame.empty:
            max_abs = max(max_abs, float(task_frame["importance"].abs().max()))

    limit = max_abs * 1.12 if max_abs else 1.0
    for axis, task in zip(axes, ("arousal", "valence")):
        task_frame = task_frames[task]
        colors = np.where(task_frame["importance"] >= 0, "#2878B5", "#D95F59")
        axis.barh(task_frame["display_feature"], task_frame["importance"], color=colors)
        axis.axvline(0, color="#333333", linewidth=1)
        axis.set_xlim(-limit, limit)
        axis.set_xlabel("Standardized coefficient")
        axis.set_title(task.capitalize(), fontsize=15, weight="bold")
        axis.grid(axis="x", alpha=0.22)
        axis.set_axisbelow(True)

    fig.suptitle(
        "Mixed-domain ElasticNet: top standardized coefficients",
        fontsize=18,
        weight="bold",
    )
    fig.text(
        0.5,
        0.015,
        "Positive coefficients predict high arousal / high valence; negative coefficients predict low.",
        ha="center",
        color="#555555",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.92), w_pad=5)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--importance-csv",
        default="outputs/v4/cross_dataset_baselines/feature_importance.csv",
    )
    parser.add_argument(
        "--output",
        default=(
            "outputs/v4/cross_dataset_baselines/figures/"
            "mixed_elasticnet_standardized_coefficients.png"
        ),
    )
    parser.add_argument("--top-n", type=int, default=10)
    args = parser.parse_args()
    plot_coefficients(pd.read_csv(args.importance_csv), Path(args.output), args.top_n)
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
