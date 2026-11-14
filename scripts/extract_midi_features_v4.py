"""Batch CLI for dataset-agnostic global MIDI feature extraction V4."""

from __future__ import annotations

import argparse
import csv
import sys
import traceback
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features.global_midi_extractor_v4 import (
    GLOBAL_FEATURE_COLUMNS,
    GlobalMidiFeatureExtractorV4,
    empty_feature_values,
)


MIDI_SUFFIXES = {".mid", ".midi"}
BASE_COLUMNS = [
    "sample_id",
    "midi_path",
    "file_name",
    "extraction_status",
    "error_message",
    "duplicate_note_events_removed",
]
FAILED_COLUMNS = [
    "sample_id",
    "midi_path",
    "file_name",
    "error_type",
    "error_message",
    "traceback",
]


def find_midi_files(path_value: str | Path) -> List[Path]:
    path = Path(path_value).expanduser()
    if path.is_file():
        return [path] if path.suffix.lower() in MIDI_SUFFIXES else []
    if not path.exists():
        raise FileNotFoundError(f"Input path does not exist: {path}")
    if not path.is_dir():
        raise NotADirectoryError(f"Input is not a directory or MIDI file: {path}")
    return sorted(
        item
        for item in path.rglob("*")
        if item.is_file() and item.suffix.lower() in MIDI_SUFFIXES
    )


def make_sample_id(path: Path, input_path: Path, strategy: str) -> str:
    if strategy == "stem" or input_path.is_file():
        return path.stem
    relative = path.relative_to(input_path)
    return "__".join(relative.with_suffix("").parts)


def derive_failed_csv(output_csv: str | Path) -> Path:
    path = Path(output_csv).expanduser()
    return path.with_name(f"{path.stem}_failed{path.suffix or '.csv'}")


def write_csv(
    path_value: str | Path,
    rows: Sequence[Dict[str, object]],
    fieldnames: Sequence[str],
) -> None:
    path = Path(path_value).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Extract dataset-agnostic V4 global symbolic-piano features from "
            "one MIDI or a directory tree."
        )
    )
    parser.add_argument("--input-dir", required=True, help="MIDI file or directory.")
    parser.add_argument("--output-csv", required=True)
    parser.add_argument(
        "--failed-csv",
        default=None,
        help="Defaults to <output_csv_stem>_failed.csv.",
    )
    parser.add_argument(
        "--sample-id-strategy",
        choices=("stem", "relative"),
        default="stem",
        help=(
            "Use the filename stem, or a '__'-joined path relative to input-dir. "
            "Use relative when different subdirectories contain duplicate stems."
        ),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process only the first N sorted MIDI files for a manual smoke test.",
    )
    parser.add_argument("--progress-every", type=int, default=50)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    input_path = Path(args.input_dir).expanduser()
    midi_files = find_midi_files(input_path)
    if args.limit is not None:
        if args.limit <= 0:
            raise ValueError("--limit must be positive.")
        midi_files = midi_files[: args.limit]
    if not midi_files:
        raise FileNotFoundError(f"No .mid/.midi files found under: {input_path}")

    sample_ids = [
        make_sample_id(path, input_path, args.sample_id_strategy)
        for path in midi_files
    ]
    duplicate_ids = sorted(
        sample_id
        for sample_id, count in Counter(sample_ids).items()
        if count > 1
    )
    if duplicate_ids:
        raise ValueError(
            "Duplicate sample_id values under the selected strategy: "
            f"{duplicate_ids[:10]}. Re-run with --sample-id-strategy relative."
        )

    rows: List[Dict[str, object]] = []
    failures: List[Dict[str, object]] = []
    for index, (midi_path, sample_id) in enumerate(
        zip(midi_files, sample_ids), start=1
    ):
        try:
            extractor = GlobalMidiFeatureExtractorV4(midi_path)
            row = {
                "sample_id": sample_id,
                "midi_path": str(midi_path),
                "file_name": midi_path.name,
                "extraction_status": "ok",
                "error_message": "",
                "duplicate_note_events_removed": (
                    extractor.duplicate_note_events_removed
                ),
                **extractor.extract(),
            }
        except Exception as error:
            row = {
                "sample_id": sample_id,
                "midi_path": str(midi_path),
                "file_name": midi_path.name,
                "extraction_status": "error",
                "error_message": str(error),
                "duplicate_note_events_removed": 0,
                **empty_feature_values(),
            }
            failures.append(
                {
                    "sample_id": sample_id,
                    "midi_path": str(midi_path),
                    "file_name": midi_path.name,
                    "error_type": type(error).__name__,
                    "error_message": str(error),
                    "traceback": traceback.format_exc(),
                }
            )
        rows.append(row)
        if args.progress_every > 0 and (
            index % args.progress_every == 0 or index == len(midi_files)
        ):
            print(f"Processed {index}/{len(midi_files)} MIDI files", flush=True)

    output_columns = BASE_COLUMNS + GLOBAL_FEATURE_COLUMNS
    failed_path = (
        Path(args.failed_csv).expanduser()
        if args.failed_csv
        else derive_failed_csv(args.output_csv)
    )
    write_csv(args.output_csv, rows, output_columns)
    write_csv(failed_path, failures, FAILED_COLUMNS)

    counts = Counter(row["extraction_status"] for row in rows)
    print("V4 global feature extraction complete")
    print(f"  total: {len(rows)}")
    print(f"  ok: {counts['ok']}")
    print(f"  error: {counts['error']}")
    print(f"  output_csv: {Path(args.output_csv).expanduser()}")
    print(f"  failed_csv: {failed_path}")


if __name__ == "__main__":
    main()
