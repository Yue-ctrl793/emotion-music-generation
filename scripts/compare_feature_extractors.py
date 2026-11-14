"""Compare already-generated old and V4 feature CSVs without extracting MIDI."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features.global_midi_extractor_v4 import GLOBAL_FEATURE_COLUMNS


TEXT_COLUMNS = {
    "key_source",
    "key_name",
    "midi_initial_key_signature",
    "music21_estimated_key_name",
}


def resolve_id_column(frame: pd.DataFrame, requested: str | None, side: str) -> str:
    if requested:
        if requested not in frame.columns:
            raise ValueError(f"{side} CSV has no id column {requested!r}.")
        return requested
    for candidate in ("sample_id", "filename", "file_name", "midi_path", "file_path"):
        if candidate in frame.columns:
            return candidate
    raise ValueError(f"Could not infer an ID column for the {side} CSV.")


def normalize_id(value: object) -> str:
    return Path(str(value)).stem


def prepare(frame: pd.DataFrame, id_column: str, side: str) -> pd.DataFrame:
    result = frame.copy()
    status_column = "extraction_status" if "extraction_status" in result else "status"
    if status_column in result:
        result = result[result[status_column].astype(str).str.lower().eq("ok")].copy()
    result["_comparison_id"] = result[id_column].map(normalize_id)
    if result["_comparison_id"].duplicated().any():
        duplicate = result.loc[
            result["_comparison_id"].duplicated(keep=False), "_comparison_id"
        ].tolist()
        raise ValueError(f"Duplicate normalized IDs in {side} CSV: {duplicate[:10]}")
    return result


def compare_frames(
    old: pd.DataFrame,
    new: pd.DataFrame,
    atol: float,
    rtol: float,
) -> pd.DataFrame:
    common_features = [
        column
        for column in GLOBAL_FEATURE_COLUMNS
        if column in old.columns and column in new.columns
    ]
    if not common_features:
        raise ValueError("The two CSVs have no common V4 global feature columns.")
    joined = old[["_comparison_id", *common_features]].merge(
        new[["_comparison_id", *common_features]],
        on="_comparison_id",
        how="inner",
        suffixes=("_old", "_v4"),
        validate="one_to_one",
    )
    if joined.empty:
        raise ValueError("The two CSVs have no matching normalized sample IDs.")

    rows: List[dict] = []
    for _, values in joined.iterrows():
        sample_id = values["_comparison_id"]
        for feature in common_features:
            old_value = values[f"{feature}_old"]
            new_value = values[f"{feature}_v4"]
            if feature in TEXT_COLUMNS:
                old_text = "" if pd.isna(old_value) else str(old_value)
                new_text = "" if pd.isna(new_value) else str(new_value)
                rows.append(
                    {
                        "sample_id": sample_id,
                        "feature": feature,
                        "value_type": "text",
                        "old_value": old_text,
                        "v4_value": new_text,
                        "abs_difference": np.nan,
                        "relative_difference": np.nan,
                        "match": old_text == new_text,
                    }
                )
                continue

            old_number = pd.to_numeric(pd.Series([old_value]), errors="coerce").iloc[0]
            new_number = pd.to_numeric(pd.Series([new_value]), errors="coerce").iloc[0]
            both_missing = pd.isna(old_number) and pd.isna(new_number)
            one_missing = pd.isna(old_number) != pd.isna(new_number)
            if both_missing:
                absolute = np.nan
                relative = np.nan
                matches = True
            elif one_missing:
                absolute = np.nan
                relative = np.nan
                matches = False
            else:
                absolute = abs(float(new_number) - float(old_number))
                scale = max(abs(float(old_number)), abs(float(new_number)), atol)
                relative = absolute / scale
                matches = bool(
                    np.isclose(old_number, new_number, atol=atol, rtol=rtol)
                )
            rows.append(
                {
                    "sample_id": sample_id,
                    "feature": feature,
                    "value_type": "numeric",
                    "old_value": old_value,
                    "v4_value": new_value,
                    "abs_difference": absolute,
                    "relative_difference": relative,
                    "match": matches,
                }
            )
    return pd.DataFrame(rows)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare common global columns in old-extractor and V4 CSVs."
    )
    parser.add_argument("--old-csv", required=True)
    parser.add_argument("--v4-csv", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--old-id-column", default=None)
    parser.add_argument("--v4-id-column", default=None)
    parser.add_argument("--atol", type=float, default=1e-9)
    parser.add_argument("--rtol", type=float, default=1e-7)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    old_raw = pd.read_csv(Path(args.old_csv).expanduser())
    new_raw = pd.read_csv(Path(args.v4_csv).expanduser())
    old_id = resolve_id_column(old_raw, args.old_id_column, "old")
    new_id = resolve_id_column(new_raw, args.v4_id_column, "V4")
    old = prepare(old_raw, old_id, "old")
    new = prepare(new_raw, new_id, "V4")
    comparison = compare_frames(old, new, args.atol, args.rtol)

    output_path = Path(args.output_csv).expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(output_path, index=False)
    mismatches = comparison[~comparison["match"]]
    print("Extractor compatibility comparison complete")
    print(f"  matched_samples: {comparison['sample_id'].nunique()}")
    print(f"  compared_features: {comparison['feature'].nunique()}")
    print(f"  mismatched_values: {len(mismatches)}")
    if not mismatches.empty:
        print("  mismatches_by_feature:")
        for feature, count in mismatches.groupby("feature").size().sort_values(ascending=False).items():
            print(f"    {feature}: {count}")
    print(f"  output_csv: {output_path}")


if __name__ == "__main__":
    main()
