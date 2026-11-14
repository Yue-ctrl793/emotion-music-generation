#!/usr/bin/env python3
"""Prepare CP-WTC metadata and annotated 8-bar MIDI excerpts.

This script deliberately does not extract musical features or train a model.
It parses the official CP-WTC metadata, aligns annotations/timestamps/MIDI,
derives optional categorical emotion labels, creates a piece-grouped split,
and writes cropped MIDI excerpts plus audit tables.

Raw CP-WTC files are always treated as read-only.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import logging
import math
import os
import random
import re
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Optional, Sequence


LOGGER = logging.getLogger("prepare_cp_wtc")
MIDI_SUFFIXES = {".mid", ".midi"}
SOURCE_DATASET = "CP-WTC"
EXPECTED_PIECES = 48
EXPECTED_PERFORMANCES = 288


@dataclass(frozen=True)
class Pianist:
    pianist_id: str
    folder_name: str
    full_name: str


PIANISTS = (
    Pianist("GG", "Gould", "Glenn Gould"),
    Pianist("FG", "Gulda", "Friedrich Gulda"),
    Pianist("AH", "Hewitt", "Angela Hewitt"),
    Pianist("SR", "Richter", "Sviatoslav Richter"),
    Pianist("AS", "Schiff", "András Schiff"),
    Pianist("RT", "Tureck", "Rosalyn Tureck"),
)
PIANIST_BY_ID = {item.pianist_id: item for item in PIANISTS}
PIANIST_BY_FOLDER = {item.folder_name.casefold(): item for item in PIANISTS}

METADATA_ALIASES = {
    "pianist_id": ("pianist_id", "performer_id", "pianist_code"),
    "pianist_name": ("pianist_name", "performer", "pianist"),
    "piece_num": ("short_name", "piece_num", "piece_number", "piece", "work_id"),
    "robust_arousal": (
        "mean_A",
        "robust_mean_arousal",
        "robust_arousal",
        "mean_arousal",
        "arousal",
    ),
    "robust_valence": (
        "mean_V",
        "robust_mean_valence",
        "robust_valence",
        "mean_valence",
        "valence",
    ),
}

MANIFEST_COLUMNS = [
    "sample_id",
    "piece_num",
    "pianist_id",
    "pianist_name",
    "original_midi_path",
    "excerpt_midi_path",
    "excerpt_start_sec",
    "excerpt_end_sec",
    "excerpt_duration_sec",
    "timestamp_cutpoint_text",
    "timestamp_end_offset_sec",
    "robust_valence",
    "robust_arousal",
    "valence_label",
    "arousal_label",
    "valence_binary",
    "arousal_binary",
    "quadrant",
    "q_label_valid",
    "group_split",
    "external_eval_all",
    "source_dataset",
    "processing_status",
    "processing_warning",
    "excerpt_note_count",
    "excerpt_midi_duration_sec",
    "excerpt_min_velocity",
    "excerpt_max_velocity",
    "excerpt_is_empty",
    "notes_clipped_at_start",
    "notes_clipped_at_end",
    "original_midi_duration_sec",
]

UNMATCHED_ANNOTATION_COLUMNS = [
    "sample_id",
    "piece_num",
    "pianist_id",
    "missing_midi",
    "missing_timestamp",
    "reason",
]
UNMATCHED_MIDI_COLUMNS = [
    "original_midi_path",
    "piece_num",
    "pianist_id",
    "reason",
]
INVALID_TIMESTAMP_COLUMNS = [
    "sample_id",
    "piece_num",
    "pianist_id",
    "timestamp_text",
    "parsed_end_sec",
    "midi_duration_sec",
    "reason",
]
EMPTY_SHORT_COLUMNS = [
    "sample_id",
    "excerpt_midi_path",
    "excerpt_duration_sec",
    "excerpt_midi_duration_sec",
    "note_count",
    "is_empty",
    "reason",
]
PROCESSING_ERROR_COLUMNS = [
    "sample_id",
    "original_midi_path",
    "excerpt_midi_path",
    "error_type",
    "error_message",
]


def normalize_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).casefold())


def clean_column_name(value: str) -> str:
    result = re.sub(r"[^A-Za-z0-9]+", "_", str(value).strip()).strip("_")
    return result or "unnamed"


def resolve_column(
    fieldnames: Sequence[str],
    semantic_name: str,
    aliases: Sequence[str],
) -> str:
    normalized = {normalize_name(name): name for name in fieldnames}
    matches = [
        normalized[normalize_name(alias)]
        for alias in aliases
        if normalize_name(alias) in normalized
    ]
    matches = list(dict.fromkeys(matches))
    if len(matches) != 1:
        raise ValueError(
            f"Could not uniquely resolve {semantic_name!r}. "
            f"Aliases={list(aliases)}, matches={matches}, columns={list(fieldnames)}"
        )
    return matches[0]


def parse_piece_num(value: object, context: str) -> int:
    text = str(value).strip()
    try:
        number = int(float(text))
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid piece number {value!r} in {context}.") from error
    if not 1 <= number <= EXPECTED_PIECES:
        raise ValueError(f"Piece number {number} outside 1..48 in {context}.")
    return number


def parse_required_float(value: object, field: str, context: str) -> float:
    try:
        number = float(str(value).strip())
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid {field} value {value!r} in {context}.") from error
    if not math.isfinite(number):
        raise ValueError(f"Non-finite {field} value in {context}.")
    return number


def seconds_from_mmss(value: str) -> float:
    match = re.fullmatch(r"\s*(\d+):(\d{2})\s*", value)
    if match is None:
        raise ValueError(f"Invalid MM:SS timestamp: {value!r}")
    minutes, seconds = map(int, match.groups())
    if seconds >= 60:
        raise ValueError(f"Invalid MM:SS timestamp: {value!r}")
    return float(minutes * 60 + seconds)


def portable_path(path: Path) -> str:
    absolute = path.expanduser().resolve()
    try:
        return str(absolute.relative_to(Path.cwd().resolve()))
    except ValueError:
        return str(absolute)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_write_csv(
    path: Path,
    rows: Iterable[Mapping[str, object]],
    fieldnames: Sequence[str],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def atomic_write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def read_annotations(metadata_path: Path) -> tuple[list[dict[str, object]], dict[str, str]]:
    with metadata_path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        if not fieldnames:
            raise ValueError(f"Metadata CSV has no header: {metadata_path}")
        rows = list(reader)

    LOGGER.info("metadata_annotations.csv columns: %s", fieldnames)
    columns = {
        semantic: resolve_column(fieldnames, semantic, aliases)
        for semantic, aliases in METADATA_ALIASES.items()
    }
    LOGGER.info("Resolved robust arousal column: %s", columns["robust_arousal"])
    LOGGER.info("Resolved robust valence column: %s", columns["robust_valence"])
    LOGGER.info(
        "Resolved pianist fields: id=%s, name=%s",
        columns["pianist_id"],
        columns["pianist_name"],
    )
    LOGGER.info("Resolved piece-number field: %s", columns["piece_num"])

    annotations: list[dict[str, object]] = []
    seen: set[tuple[int, str]] = set()
    for row_number, raw in enumerate(rows, start=2):
        context = f"{metadata_path.name} row {row_number}"
        pianist_id = str(raw[columns["pianist_id"]]).strip().upper()
        if pianist_id not in PIANIST_BY_ID:
            raise ValueError(f"Unknown pianist_id {pianist_id!r} in {context}.")
        metadata_name = str(raw[columns["pianist_name"]]).strip()
        expected_surname = PIANIST_BY_ID[pianist_id].folder_name
        if normalize_name(expected_surname) not in normalize_name(metadata_name):
            raise ValueError(
                f"Pianist name/id mismatch in {context}: "
                f"{metadata_name!r} vs {pianist_id!r}."
            )
        piece_num = parse_piece_num(raw[columns["piece_num"]], context)
        key = (piece_num, pianist_id)
        if key in seen:
            raise ValueError(f"Duplicate annotation for piece/pianist {key}.")
        seen.add(key)
        arousal = parse_required_float(
            raw[columns["robust_arousal"]], "robust arousal", context
        )
        valence = parse_required_float(
            raw[columns["robust_valence"]], "robust valence", context
        )
        if not 0.0 <= arousal <= 100.0:
            raise ValueError(
                f"Arousal {arousal} outside CP-WTC range 0..100 in {context}."
            )
        if not -5.0 <= valence <= 5.0:
            raise ValueError(
                f"Valence {valence} outside CP-WTC range -5..5 in {context}."
            )
        metadata_fields = {
            f"metadata_{clean_column_name(name)}": value
            for name, value in raw.items()
        }
        annotations.append(
            {
                "piece_num": piece_num,
                "pianist_id": pianist_id,
                "robust_arousal": arousal,
                "robust_valence": valence,
                "metadata_fields": metadata_fields,
            }
        )

    LOGGER.info("Annotation rows: %d (expected %d)", len(annotations), EXPECTED_PERFORMANCES)
    if len(annotations) != EXPECTED_PERFORMANCES:
        LOGGER.warning("Annotation row count differs from the expected CP-WTC size.")
    return annotations, columns


def parse_timestamp_table(
    timestamp_path: Path,
) -> tuple[
    dict[tuple[int, str], dict[str, object]],
    list[dict[str, object]],
    list[str],
    list[str],
]:
    lines = timestamp_path.read_text(encoding="utf-8-sig").splitlines()
    expected_folders = {item.folder_name for item in PIANISTS}
    header_order: Optional[list[str]] = None
    for line in lines:
        words = re.findall(r"[A-Za-z]+", line)
        folders = [word for word in words if word in expected_folders]
        if set(folders) == expected_folders and len(folders) == len(PIANISTS):
            header_order = folders
            break
    if header_order is None:
        raise ValueError(
            f"Could not identify six-pianist header in {timestamp_path}."
        )
    LOGGER.info("Timestamp pianist column order: %s", header_order)

    timestamps: dict[tuple[int, str], dict[str, object]] = {}
    invalid: list[dict[str, object]] = []
    piece_descriptions: list[str] = []
    for line_number, line in enumerate(lines, start=1):
        piece_match = re.match(r"^\s*(\d{2})\s+", line)
        if piece_match is None:
            continue
        piece_num = int(piece_match.group(1))
        time_matches = list(re.finditer(r"\d+:\d{2}", line))
        if len(time_matches) != len(header_order):
            invalid.append(
                {
                    "sample_id": "",
                    "piece_num": piece_num,
                    "pianist_id": "",
                    "timestamp_text": line.strip(),
                    "parsed_end_sec": "",
                    "midi_duration_sec": "",
                    "reason": (
                        f"line {line_number}: expected six timestamps, "
                        f"found {len(time_matches)}"
                    ),
                }
            )
            continue
        description = line[piece_match.end() : time_matches[0].start()].strip()
        piece_descriptions.append(description)
        for folder, match in zip(header_order, time_matches):
            pianist = PIANIST_BY_FOLDER[folder.casefold()]
            key = (piece_num, pianist.pianist_id)
            if key in timestamps:
                raise ValueError(f"Duplicate timestamp for piece/pianist {key}.")
            timestamp_text = match.group(0)
            timestamps[key] = {
                "cutpoint_text": timestamp_text,
                "cutpoint_sec": seconds_from_mmss(timestamp_text),
                "piece_description": description,
            }

    LOGGER.info(
        "Timestamp rows: %d performance cells; format=piece description + six MM:SS cut points",
        len(timestamps),
    )
    if len(timestamps) != EXPECTED_PERFORMANCES:
        LOGGER.warning("Timestamp cell count differs from the expected CP-WTC size.")
    return timestamps, invalid, piece_descriptions, header_order


def discover_midis(
    midi_root: Path,
) -> tuple[dict[tuple[int, str], Path], list[dict[str, object]]]:
    midi_files = sorted(
        path
        for path in midi_root.rglob("*")
        if path.is_file() and path.suffix.casefold() in MIDI_SUFFIXES
    )
    LOGGER.info("MIDI files found recursively: %d", len(midi_files))
    LOGGER.info("Observed MIDI layout: <midi_root>/<pianist folder>/<piece number>.mid[i]")
    mapping: dict[tuple[int, str], Path] = {}
    unmatched: list[dict[str, object]] = []
    for path in midi_files:
        pianist = PIANIST_BY_FOLDER.get(path.parent.name.casefold())
        piece_match = re.fullmatch(r"(\d{1,2})", path.stem)
        if pianist is None or piece_match is None:
            unmatched.append(
                {
                    "original_midi_path": portable_path(path),
                    "piece_num": "",
                    "pianist_id": "",
                    "reason": "Unrecognized pianist folder or MIDI filename.",
                }
            )
            continue
        piece_num = int(piece_match.group(1))
        if not 1 <= piece_num <= EXPECTED_PIECES:
            unmatched.append(
                {
                    "original_midi_path": portable_path(path),
                    "piece_num": piece_num,
                    "pianist_id": pianist.pianist_id,
                    "reason": "Piece number outside 1..48.",
                }
            )
            continue
        key = (piece_num, pianist.pianist_id)
        if key in mapping:
            raise ValueError(
                f"Duplicate MIDI mapping for {key}: {mapping[key]} and {path}"
            )
        mapping[key] = path
    return mapping, unmatched


def classify_dimension(value: float, midpoint: float, tolerance: float) -> tuple[str, Optional[int]]:
    if abs(value - midpoint) <= tolerance:
        return "neutral", None
    if value > midpoint:
        return "high", 1
    return "low", 0


def derive_labels(
    valence: float,
    arousal: float,
    valence_midpoint: float,
    arousal_midpoint: float,
    tolerance: float,
) -> dict[str, object]:
    valence_label, valence_binary = classify_dimension(
        valence, valence_midpoint, tolerance
    )
    arousal_label, arousal_binary = classify_dimension(
        arousal, arousal_midpoint, tolerance
    )
    mapping = {
        ("high", "high"): "Q1",
        ("low", "high"): "Q2",
        ("low", "low"): "Q3",
        ("high", "low"): "Q4",
    }
    quadrant = mapping.get((valence_label, arousal_label), "")
    return {
        "valence_label": valence_label,
        "arousal_label": arousal_label,
        "valence_binary": valence_binary,
        "arousal_binary": arousal_binary,
        "quadrant": quadrant,
        "q_label_valid": bool(quadrant),
    }


def make_grouped_split(
    piece_numbers: Sequence[int],
    train_count: int,
    val_count: int,
    test_count: int,
    seed: int,
) -> dict[int, str]:
    groups = sorted(set(piece_numbers))
    if train_count + val_count + test_count != len(groups):
        raise ValueError(
            "Requested train/val/test piece counts do not equal the number of "
            f"metadata piece groups: {train_count}+{val_count}+{test_count} != {len(groups)}"
        )
    rng = random.Random(seed)
    rng.shuffle(groups)
    result: dict[int, str] = {}
    for piece in groups[:train_count]:
        result[piece] = "train"
    for piece in groups[train_count : train_count + val_count]:
        result[piece] = "val"
    for piece in groups[train_count + val_count :]:
        result[piece] = "test"
    return result


def _shift_event(event: object, start_tick: int) -> object:
    shifted = copy.deepcopy(event)
    shifted.time = int(event.time) - start_tick
    return shifted


def _crop_global_events(
    events: Sequence[object],
    start_tick: int,
    end_tick: int,
    carry_state: bool,
) -> list[object]:
    ordered = sorted(events, key=lambda event: int(event.time))
    result: list[object] = []
    if carry_state:
        previous = [event for event in ordered if int(event.time) < start_tick]
        if previous:
            carried = copy.deepcopy(previous[-1])
            carried.time = 0
            result.append(carried)
    result.extend(
        _shift_event(event, start_tick)
        for event in ordered
        if start_tick <= int(event.time) < end_tick
    )
    deduplicated: list[object] = []
    seen: set[tuple[int, str]] = set()
    for event in result:
        key = (int(event.time), repr(event))
        if key not in seen:
            deduplicated.append(event)
            seen.add(key)
    return deduplicated


def _crop_controller_events(
    events: Sequence[object],
    start_tick: int,
    end_tick: int,
) -> list[object]:
    by_number: dict[int, list[object]] = defaultdict(list)
    for event in events:
        by_number[int(event.number)].append(event)
    result: list[object] = []
    for number, controller_events in by_number.items():
        ordered = sorted(controller_events, key=lambda event: int(event.time))
        previous = [event for event in ordered if int(event.time) < start_tick]
        if previous:
            carried = copy.deepcopy(previous[-1])
            carried.time = 0
            result.append(carried)
        result.extend(
            _shift_event(event, start_tick)
            for event in ordered
            if start_tick <= int(event.time) < end_tick
        )
        if number == 64:
            active = [event for event in ordered if int(event.time) < end_tick]
            if active and int(active[-1].value) >= 64:
                released = copy.deepcopy(active[-1])
                released.time = end_tick - start_tick
                released.value = 0
                result.append(released)
    return sorted(result, key=lambda event: (int(event.time), int(event.number)))


def _crop_pitch_bends(
    events: Sequence[object],
    start_tick: int,
    end_tick: int,
) -> list[object]:
    ordered = sorted(events, key=lambda event: int(event.time))
    result: list[object] = []
    previous = [event for event in ordered if int(event.time) < start_tick]
    if previous:
        carried = copy.deepcopy(previous[-1])
        carried.time = 0
        result.append(carried)
    result.extend(
        _shift_event(event, start_tick)
        for event in ordered
        if start_tick <= int(event.time) < end_tick
    )
    active = [event for event in ordered if int(event.time) < end_tick]
    if active and int(active[-1].pitch) != 0:
        reset = copy.deepcopy(active[-1])
        reset.time = end_tick - start_tick
        reset.pitch = 0
        result.append(reset)
    return sorted(result, key=lambda event: int(event.time))


def crop_midi_excerpt(
    source_path: Path,
    destination_path: Path,
    start_sec: float,
    end_sec: float,
) -> dict[str, object]:
    """Crop by seconds while preserving MIDI ticks, notes and controller state."""
    try:
        import miditoolkit
        import pretty_midi
    except ImportError as error:
        raise RuntimeError(
            "MIDI cropping requires the project's existing pretty_midi and "
            "miditoolkit dependencies."
        ) from error

    timing = pretty_midi.PrettyMIDI(str(source_path))
    original_duration = float(timing.get_end_time())
    start_tick = int(round(float(timing.time_to_tick(start_sec))))
    end_tick = int(round(float(timing.time_to_tick(end_sec))))
    if end_tick <= start_tick:
        raise ValueError(
            f"Timestamp maps to an empty/non-increasing MIDI tick range: "
            f"{start_tick}..{end_tick}"
        )

    midi = miditoolkit.MidiFile(str(source_path))
    excerpt = copy.deepcopy(midi)
    clipped_start = 0
    clipped_end = 0
    velocities: list[int] = []
    total_notes = 0
    for instrument in excerpt.instruments:
        notes = []
        for note in instrument.notes:
            if int(note.end) <= start_tick or int(note.start) >= end_tick:
                continue
            cropped = copy.deepcopy(note)
            if int(note.start) < start_tick:
                clipped_start += 1
            if int(note.end) > end_tick:
                clipped_end += 1
            cropped.start = max(int(note.start), start_tick) - start_tick
            cropped.end = min(int(note.end), end_tick) - start_tick
            if cropped.end <= cropped.start:
                cropped.end = min(end_tick - start_tick, cropped.start + 1)
            if cropped.end > cropped.start:
                notes.append(cropped)
                velocities.append(int(cropped.velocity))
        instrument.notes = notes
        instrument.control_changes = _crop_controller_events(
            instrument.control_changes, start_tick, end_tick
        )
        instrument.pitch_bends = _crop_pitch_bends(
            instrument.pitch_bends, start_tick, end_tick
        )
        total_notes += len(notes)

    excerpt.tempo_changes = _crop_global_events(
        getattr(excerpt, "tempo_changes", []),
        start_tick,
        end_tick,
        carry_state=True,
    )
    excerpt.time_signature_changes = _crop_global_events(
        getattr(excerpt, "time_signature_changes", []),
        start_tick,
        end_tick,
        carry_state=True,
    )
    excerpt.key_signature_changes = _crop_global_events(
        getattr(excerpt, "key_signature_changes", []),
        start_tick,
        end_tick,
        carry_state=True,
    )
    excerpt.markers = _crop_global_events(
        getattr(excerpt, "markers", []),
        start_tick,
        end_tick,
        carry_state=False,
    )
    excerpt.lyrics = _crop_global_events(
        getattr(excerpt, "lyrics", []),
        start_tick,
        end_tick,
        carry_state=False,
    )
    excerpt.max_tick = end_tick - start_tick

    destination_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination_path.with_name(destination_path.stem + ".tmp.mid")
    excerpt.dump(str(temporary))
    os.replace(temporary, destination_path)

    written = pretty_midi.PrettyMIDI(str(destination_path))
    written_notes = [
        note for instrument in written.instruments for note in instrument.notes
    ]
    if len(written_notes) != total_notes:
        raise RuntimeError(
            f"Post-write note-count mismatch for {destination_path}: "
            f"{total_notes} != {len(written_notes)}"
        )
    return {
        "original_midi_duration_sec": original_duration,
        "excerpt_note_count": total_notes,
        "excerpt_midi_duration_sec": float(written.get_end_time()),
        "excerpt_min_velocity": min(velocities) if velocities else None,
        "excerpt_max_velocity": max(velocities) if velocities else None,
        "excerpt_is_empty": total_notes == 0,
        "notes_clipped_at_start": clipped_start,
        "notes_clipped_at_end": clipped_end,
    }


def inspect_existing_excerpt(path: Path) -> dict[str, object]:
    try:
        import pretty_midi
    except ImportError as error:
        raise RuntimeError("Inspecting MIDI requires pretty_midi.") from error
    midi = pretty_midi.PrettyMIDI(str(path))
    notes = [note for instrument in midi.instruments for note in instrument.notes]
    velocities = [int(note.velocity) for note in notes]
    return {
        "excerpt_note_count": len(notes),
        "excerpt_midi_duration_sec": float(midi.get_end_time()),
        "excerpt_min_velocity": min(velocities) if velocities else None,
        "excerpt_max_velocity": max(velocities) if velocities else None,
        "excerpt_is_empty": not notes,
        "notes_clipped_at_start": None,
        "notes_clipped_at_end": None,
    }


def build_label_distribution(rows: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for dimension, column in (
        ("quadrant", "quadrant"),
        ("valence", "valence_label"),
        ("arousal", "arousal_label"),
        ("q_label_valid", "q_label_valid"),
    ):
        counts = Counter(str(row.get(column, "") or "invalid") for row in rows)
        for category, count in sorted(counts.items()):
            output.append({"dimension": dimension, "category": category, "count": count})
    return output


def build_split_summary(rows: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    output = []
    for split in ("train", "val", "test"):
        selected = [row for row in rows if row["group_split"] == split]
        pieces = {int(row["piece_num"]) for row in selected}
        quadrant = Counter(str(row["quadrant"] or "invalid") for row in selected)
        valence = Counter(str(row["valence_label"]) for row in selected)
        arousal = Counter(str(row["arousal_label"]) for row in selected)
        continuous_v = [float(row["robust_valence"]) for row in selected]
        continuous_a = [float(row["robust_arousal"]) for row in selected]
        output.append(
            {
                "group_split": split,
                "piece_count": len(pieces),
                "performance_count": len(selected),
                "robust_valence_mean": statistics.fmean(continuous_v),
                "robust_valence_std": statistics.pstdev(continuous_v),
                "robust_valence_min": min(continuous_v),
                "robust_valence_max": max(continuous_v),
                "robust_arousal_mean": statistics.fmean(continuous_a),
                "robust_arousal_std": statistics.pstdev(continuous_a),
                "robust_arousal_min": min(continuous_a),
                "robust_arousal_max": max(continuous_a),
                **{f"{q}_count": quadrant[q] for q in ("Q1", "Q2", "Q3", "Q4")},
                "invalid_q_count": quadrant["invalid"],
                **{f"valence_{x}_count": valence[x] for x in ("low", "neutral", "high")},
                **{f"arousal_{x}_count": arousal[x] for x in ("low", "neutral", "high")},
            }
        )
    return output


def validate_no_piece_leakage(rows: Sequence[Mapping[str, object]]) -> None:
    piece_splits: dict[int, set[str]] = defaultdict(set)
    for row in rows:
        piece_splits[int(row["piece_num"])].add(str(row["group_split"]))
    leaked = {piece: values for piece, values in piece_splits.items() if len(values) != 1}
    if leaked:
        raise AssertionError(f"Piece leakage across splits: {leaked}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare CP-WTC metadata, 8-bar MIDI excerpts, labels, grouped "
            "splits and diagnostics. This does not extract features or train models."
        )
    )
    parser.add_argument(
        "--cp-wtc-root",
        type=Path,
        default=Path("CP-WTC"),
        help="Root containing symbolic/ and metadata/ (default: CP-WTC).",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("data/cp_wtc_processed"),
        help="Processed output directory (default: data/cp_wtc_processed).",
    )
    parser.add_argument(
        "--metadata-csv",
        type=Path,
        default=None,
        help="Override metadata_annotations.csv path.",
    )
    parser.add_argument(
        "--timestamps-file",
        type=Path,
        default=None,
        help="Override excerpt_timestamps.txt path.",
    )
    parser.add_argument(
        "--midi-root",
        type=Path,
        default=None,
        help="Override symbolic MIDI directory.",
    )
    parser.add_argument(
        "--timestamp-end-offset-sec",
        type=float,
        default=1.0,
        help=(
            "Seconds added to each displayed MM:SS cut point. Default 1.0 "
            "implements the dataset note 'include full last second'. The audio-only "
            "2-second fadeout is not added to MIDI."
        ),
    )
    parser.add_argument("--valence-midpoint", type=float, default=0.0)
    parser.add_argument("--arousal-midpoint", type=float, default=50.0)
    parser.add_argument(
        "--midpoint-tolerance",
        type=float,
        default=1e-9,
        help="Absolute tolerance used only for exact neutral/midpoint labels.",
    )
    parser.add_argument(
        "--near-valence-midpoint",
        type=float,
        default=0.25,
        help="Diagnostic window around valence midpoint.",
    )
    parser.add_argument(
        "--near-arousal-midpoint",
        type=float,
        default=2.5,
        help="Diagnostic window around arousal midpoint.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-pieces", type=int, default=34)
    parser.add_argument("--val-pieces", type=int, default=7)
    parser.add_argument("--test-pieces", type=int, default=7)
    parser.add_argument(
        "--timestamp-midi-tolerance-sec",
        type=float,
        default=0.25,
        help="Allowed timestamp overshoot beyond transcribed MIDI duration.",
    )
    parser.add_argument(
        "--short-excerpt-sec",
        type=float,
        default=5.0,
        help="Requested intervals shorter than this are reported for review.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Atomically replace prior processed outputs; never modifies raw CP-WTC.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Audit metadata/mappings/labels/split without reading or writing MIDI/output.",
    )
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default="INFO",
    )
    return parser


def validate_args(args: argparse.Namespace) -> None:
    if args.timestamp_end_offset_sec < 0:
        raise ValueError("--timestamp-end-offset-sec must be non-negative.")
    if args.midpoint_tolerance < 0:
        raise ValueError("--midpoint-tolerance must be non-negative.")
    for name in ("train_pieces", "val_pieces", "test_pieces"):
        if getattr(args, name) < 0:
            raise ValueError(f"--{name.replace('_', '-')} must be non-negative.")


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(levelname)s: %(message)s",
    )
    validate_args(args)

    cp_root = args.cp_wtc_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    metadata_path = (
        args.metadata_csv.expanduser().resolve()
        if args.metadata_csv
        else cp_root / "metadata" / "metadata_annotations.csv"
    )
    timestamp_path = (
        args.timestamps_file.expanduser().resolve()
        if args.timestamps_file
        else cp_root / "metadata" / "excerpt_timestamps.txt"
    )
    midi_root = (
        args.midi_root.expanduser().resolve()
        if args.midi_root
        else cp_root / "symbolic" / "midi"
    )
    for label, path in (
        ("CP-WTC root", cp_root),
        ("metadata CSV", metadata_path),
        ("timestamp file", timestamp_path),
        ("MIDI root", midi_root),
    ):
        if not path.exists():
            raise FileNotFoundError(f"{label} does not exist: {path}")
    if output_root == cp_root or cp_root in output_root.parents:
        raise ValueError("--output-root must be outside the raw CP-WTC directory.")

    LOGGER.info("CP-WTC root: %s", cp_root)
    LOGGER.info("Output root: %s", output_root)
    LOGGER.info(
        "Expected pianists: %s",
        ", ".join(f"{item.full_name} ({item.pianist_id})" for item in PIANISTS),
    )
    annotations, resolved_columns = read_annotations(metadata_path)
    timestamps, invalid_timestamps, descriptions, timestamp_pianist_order = (
        parse_timestamp_table(timestamp_path)
    )
    midi_mapping, unmatched_midi = discover_midis(midi_root)
    LOGGER.info(
        "Matching key: metadata (piece number, pianist_id) -> timestamp "
        "(piece row, detected pianist column) -> MIDI "
        "(parent folder, numeric filename)."
    )
    annotation_keys = {
        (int(row["piece_num"]), str(row["pianist_id"])) for row in annotations
    }
    for key, path in sorted(midi_mapping.items()):
        if key not in annotation_keys:
            unmatched_midi.append(
                {
                    "original_midi_path": portable_path(path),
                    "piece_num": key[0],
                    "pianist_id": key[1],
                    "reason": "MIDI has no annotation row.",
                }
            )

    split_map = make_grouped_split(
        [int(row["piece_num"]) for row in annotations],
        args.train_pieces,
        args.val_pieces,
        args.test_pieces,
        args.seed,
    )
    unmatched_annotations: list[dict[str, object]] = []
    rows: list[dict[str, object]] = []
    metadata_extra_columns: set[str] = set()
    for annotation in annotations:
        piece_num = int(annotation["piece_num"])
        pianist_id = str(annotation["pianist_id"])
        pianist = PIANIST_BY_ID[pianist_id]
        sample_id = f"CPWTC_{piece_num:02d}_{pianist_id}"
        key = (piece_num, pianist_id)
        source_midi = midi_mapping.get(key)
        timestamp = timestamps.get(key)
        missing_midi = source_midi is None
        missing_timestamp = timestamp is None
        if missing_midi or missing_timestamp:
            reasons = []
            if missing_midi:
                reasons.append("missing MIDI")
            if missing_timestamp:
                reasons.append("missing timestamp")
            unmatched_annotations.append(
                {
                    "sample_id": sample_id,
                    "piece_num": piece_num,
                    "pianist_id": pianist_id,
                    "missing_midi": missing_midi,
                    "missing_timestamp": missing_timestamp,
                    "reason": "; ".join(reasons),
                }
            )

        labels = derive_labels(
            float(annotation["robust_valence"]),
            float(annotation["robust_arousal"]),
            args.valence_midpoint,
            args.arousal_midpoint,
            args.midpoint_tolerance,
        )
        end_sec = (
            float(timestamp["cutpoint_sec"]) + args.timestamp_end_offset_sec
            if timestamp
            else None
        )
        excerpt_path = output_root / "midi_8bars" / f"{sample_id}.mid"
        row: dict[str, object] = {
            "sample_id": sample_id,
            "piece_num": piece_num,
            "pianist_id": pianist_id,
            "pianist_name": pianist.full_name,
            "original_midi_path": portable_path(source_midi) if source_midi else "",
            "excerpt_midi_path": portable_path(excerpt_path),
            "excerpt_start_sec": 0.0 if timestamp else None,
            "excerpt_end_sec": end_sec,
            "excerpt_duration_sec": end_sec,
            "timestamp_cutpoint_text": timestamp["cutpoint_text"] if timestamp else "",
            "timestamp_end_offset_sec": args.timestamp_end_offset_sec,
            "robust_valence": annotation["robust_valence"],
            "robust_arousal": annotation["robust_arousal"],
            **labels,
            "group_split": split_map[piece_num],
            "external_eval_all": True,
            "source_dataset": SOURCE_DATASET,
            "processing_status": "unmatched" if (missing_midi or missing_timestamp) else "pending",
            "processing_warning": "; ".join(
                ["missing MIDI" if missing_midi else "", "missing timestamp" if missing_timestamp else ""]
            ).strip("; "),
            "excerpt_note_count": None,
            "excerpt_midi_duration_sec": None,
            "excerpt_min_velocity": None,
            "excerpt_max_velocity": None,
            "excerpt_is_empty": None,
            "notes_clipped_at_start": None,
            "notes_clipped_at_end": None,
            "original_midi_duration_sec": None,
        }
        extras = annotation["metadata_fields"]
        assert isinstance(extras, dict)
        row.update(extras)
        metadata_extra_columns.update(extras)
        rows.append(row)

    validate_no_piece_leakage(rows)
    valences = [float(row["robust_valence"]) for row in rows]
    arousals = [float(row["robust_arousal"]) for row in rows]
    LOGGER.info("Valence range: %.6f .. %.6f", min(valences), max(valences))
    LOGGER.info("Arousal range: %.6f .. %.6f", min(arousals), max(arousals))
    LOGGER.info(
        "Near midpoint: valence=%d (±%.3f), arousal=%d (±%.3f)",
        sum(abs(value - args.valence_midpoint) <= args.near_valence_midpoint for value in valences),
        args.near_valence_midpoint,
        sum(abs(value - args.arousal_midpoint) <= args.near_arousal_midpoint for value in arousals),
        args.near_arousal_midpoint,
    )
    LOGGER.info("Quadrants: %s", Counter(str(row["quadrant"] or "invalid") for row in rows))
    LOGGER.info(
        "Valence labels: %s",
        Counter(str(row["valence_label"]) for row in rows),
    )
    LOGGER.info(
        "Arousal labels: %s",
        Counter(str(row["arousal_label"]) for row in rows),
    )
    LOGGER.info("Piece split: %s", Counter(split_map.values()))
    LOGGER.info(
        "Matching audit: annotations=%d, MIDI=%d, timestamps=%d, unmatched annotations=%d",
        len(rows),
        len(midi_mapping),
        len(timestamps),
        len(unmatched_annotations),
    )
    split_summary = build_split_summary(rows)
    for split_row in split_summary:
        LOGGER.info("Split summary: %s", split_row)

    if args.dry_run:
        LOGGER.info("DRY RUN: no directories, CSVs, or cropped MIDIs were written.")
        return

    try:
        import miditoolkit  # noqa: F401
        import pretty_midi  # noqa: F401
    except ImportError as error:
        raise RuntimeError(
            "Processing requires the existing project dependencies "
            "pretty_midi and miditoolkit. No output has been written."
        ) from error

    config = {
        "schema_version": 1,
        "source_dataset": SOURCE_DATASET,
        "cp_wtc_root": str(cp_root),
        "metadata_csv": str(metadata_path),
        "metadata_sha256": sha256(metadata_path),
        "timestamps_file": str(timestamp_path),
        "timestamps_sha256": sha256(timestamp_path),
        "midi_root": str(midi_root),
        "resolved_metadata_columns": resolved_columns,
        "timestamp_format": {
            "start_sec": 0.0,
            "pianist_order": timestamp_pianist_order,
            "end_offset_sec": args.timestamp_end_offset_sec,
            "audio_fadeout_applied_to_midi": False,
        },
        "labels": {
            "valence_midpoint": args.valence_midpoint,
            "arousal_midpoint": args.arousal_midpoint,
            "strict_midpoint_tolerance": args.midpoint_tolerance,
        },
        "split": {
            "seed": args.seed,
            "train_pieces": args.train_pieces,
            "val_pieces": args.val_pieces,
            "test_pieces": args.test_pieces,
            "piece_assignments": {str(key): value for key, value in sorted(split_map.items())},
        },
    }
    config_path = output_root / "preprocessing_config.json"
    if config_path.exists() and not args.overwrite:
        existing_config = json.loads(config_path.read_text(encoding="utf-8"))
        if existing_config != config:
            raise RuntimeError(
                "Existing processed data use a different configuration. "
                "Choose another --output-root or review and rerun with --overwrite."
            )
    elif output_root.exists() and any(output_root.iterdir()) and not args.overwrite:
        raise RuntimeError(
            "Output directory is non-empty but has no compatible preprocessing_config.json. "
            "Choose another directory or review and use --overwrite."
        )
    atomic_write_json(config_path, config)

    empty_or_short: list[dict[str, object]] = []
    processing_errors: list[dict[str, object]] = []
    for row in rows:
        if row["processing_status"] == "unmatched":
            continue
        source_path = Path(str(row["original_midi_path"]))
        if not source_path.is_absolute():
            source_path = Path.cwd() / source_path
        excerpt_path = Path(str(row["excerpt_midi_path"]))
        if not excerpt_path.is_absolute():
            excerpt_path = Path.cwd() / excerpt_path
        end_sec = float(row["excerpt_end_sec"])

        try:
            import pretty_midi

            source_duration = float(pretty_midi.PrettyMIDI(str(source_path)).get_end_time())
            row["original_midi_duration_sec"] = source_duration
            if end_sec > source_duration + args.timestamp_midi_tolerance_sec:
                reason = (
                    f"Timestamp end {end_sec:.3f}s exceeds MIDI duration "
                    f"{source_duration:.3f}s by more than tolerance."
                )
                row["processing_status"] = "invalid_timestamp"
                row["processing_warning"] = reason
                invalid_timestamps.append(
                    {
                        "sample_id": row["sample_id"],
                        "piece_num": row["piece_num"],
                        "pianist_id": row["pianist_id"],
                        "timestamp_text": row["timestamp_cutpoint_text"],
                        "parsed_end_sec": end_sec,
                        "midi_duration_sec": source_duration,
                        "reason": reason,
                    }
                )
                continue

            if excerpt_path.exists() and not args.overwrite:
                sanity = inspect_existing_excerpt(excerpt_path)
                status = "reused_existing"
            else:
                sanity = crop_midi_excerpt(source_path, excerpt_path, 0.0, end_sec)
                status = "ok"
            row.update(sanity)
            row["processing_status"] = status
            if row["original_midi_duration_sec"] is None:
                row["original_midi_duration_sec"] = source_duration
            reasons = []
            if bool(row["excerpt_is_empty"]):
                reasons.append("empty excerpt")
            if float(row["excerpt_duration_sec"]) < args.short_excerpt_sec:
                reasons.append(
                    f"requested duration below {args.short_excerpt_sec:.3f}s"
                )
            if reasons:
                empty_or_short.append(
                    {
                        "sample_id": row["sample_id"],
                        "excerpt_midi_path": row["excerpt_midi_path"],
                        "excerpt_duration_sec": row["excerpt_duration_sec"],
                        "excerpt_midi_duration_sec": row["excerpt_midi_duration_sec"],
                        "note_count": row["excerpt_note_count"],
                        "is_empty": row["excerpt_is_empty"],
                        "reason": "; ".join(reasons),
                    }
                )
                row["processing_warning"] = "; ".join(reasons)
        except Exception as error:
            row["processing_status"] = "error"
            row["processing_warning"] = str(error)
            processing_errors.append(
                {
                    "sample_id": row["sample_id"],
                    "original_midi_path": row["original_midi_path"],
                    "excerpt_midi_path": row["excerpt_midi_path"],
                    "error_type": type(error).__name__,
                    "error_message": str(error),
                }
            )
            LOGGER.exception("Failed to crop %s", row["sample_id"])

    validate_no_piece_leakage(rows)
    diagnostics_root = output_root / "diagnostics"
    manifest_fields = MANIFEST_COLUMNS + sorted(metadata_extra_columns)
    atomic_write_csv(output_root / "cp_wtc_manifest.csv", rows, manifest_fields)
    atomic_write_csv(
        diagnostics_root / "unmatched_annotations.csv",
        unmatched_annotations,
        UNMATCHED_ANNOTATION_COLUMNS,
    )
    atomic_write_csv(
        diagnostics_root / "unmatched_midi.csv",
        unmatched_midi,
        UNMATCHED_MIDI_COLUMNS,
    )
    atomic_write_csv(
        diagnostics_root / "invalid_timestamps.csv",
        invalid_timestamps,
        INVALID_TIMESTAMP_COLUMNS,
    )
    atomic_write_csv(
        diagnostics_root / "empty_or_short_excerpts.csv",
        empty_or_short,
        EMPTY_SHORT_COLUMNS,
    )
    atomic_write_csv(
        diagnostics_root / "processing_errors.csv",
        processing_errors,
        PROCESSING_ERROR_COLUMNS,
    )
    atomic_write_csv(
        diagnostics_root / "label_distribution.csv",
        build_label_distribution(rows),
        ["dimension", "category", "count"],
    )
    split_columns = list(split_summary[0]) if split_summary else ["group_split"]
    atomic_write_csv(
        diagnostics_root / "split_summary.csv",
        split_summary,
        split_columns,
    )

    status_counts = Counter(str(row["processing_status"]) for row in rows)
    LOGGER.info("Processing status: %s", status_counts)
    LOGGER.info("Manifest: %s", output_root / "cp_wtc_manifest.csv")
    LOGGER.info("MIDI excerpts: %s", output_root / "midi_8bars")
    LOGGER.info("Diagnostics: %s", diagnostics_root)
    LOGGER.info("Sanity check passed: no piece appears in multiple splits.")


if __name__ == "__main__":
    main()
