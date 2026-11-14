"""Dataset-agnostic global symbolic-piano feature extractor V4.

V4 migrates the global/core definitions from CompatibleFeatureExtractorV3
without adding or removing musical features. It deliberately has no knowledge
of datasets, emotion labels, functional tracks, generators, or train/test
splits.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pretty_midi

try:
    import music21 as m21
except ImportError:  # Keep non-tonal features available without music21.
    m21 = None


ONSET_ROUND_DIGITS = 3
SEGMENT_TIME_ROUND_DIGITS = 9

# Hall, Tamir, & Rohrmeier (2025), DCMLab/consonance, simple_type.
# Positive values contribute consonance; negative values contribute dissonance.
SIMPLE_TYPE_WEIGHTS = (
    -1.9015876909779474,
    -0.299102543610847,
    -0.028932965712551884,
    0.2573540145134221,
    0.6162669639189333,
    -0.5822948481506369,
    0.676379372110411,
    -0.3386279468563853,
    -0.14221773986822045,
    -0.7119604574442283,
    -0.8988249813772922,
    1.0092873128124524,
)

MAJOR_SCALE_INTERVALS = (0, 2, 4, 5, 7, 9, 11)
NATURAL_MINOR_SCALE_INTERVALS = (0, 2, 3, 5, 7, 8, 10)

GLOBAL_METADATA_COLUMNS = [
    "number_of_instruments",
    "duration_sec",
    "note_count",
    "key_source",
    "key_name",
    "midi_initial_key_signature",
    "midi_key_signature_change_count",
    "music21_estimated_key_name",
    "music21_key_correlation",
    "midi_music21_key_agreement",
]

# Canonical V4 numeric global feature schema. Metadata and the exact negative
# consonance alias are intentionally kept outside this model-ready list.
GLOBAL_MODEL_FEATURE_COLUMNS = [
    "estimated_tempo",
    "global_note_density_per_sec",
    "global_onset_density_per_sec",
    "global_mean_velocity",
    "global_velocity_std",
    "global_rhythm_irregularity",
    "global_mean_pitch",
    "global_pitch_range",
    "mode_binary",
    "estimated_mode_continuous",
    "global_scale_tone_ratio",
    "global_polyphony_mean_active",
    "global_register_spread_mean",
    "global_pairwise_consonance_mean",
    "global_pairwise_consonance_std",
    "global_pairwise_consonance_p10",
]

GLOBAL_DIAGNOSTIC_COLUMNS = ["global_pairwise_dissonance_mean"]
GLOBAL_FEATURE_COLUMNS = (
    GLOBAL_METADATA_COLUMNS + GLOBAL_MODEL_FEATURE_COLUMNS + GLOBAL_DIAGNOSTIC_COLUMNS
)


@dataclass(frozen=True)
class ParsedKey:
    tonic_pc: int
    mode: str
    key_name: str


@dataclass(frozen=True)
class ActiveSegment:
    start: float
    end: float
    pitches: Tuple[int, ...]
    active_note_count: int

    @property
    def duration(self) -> float:
        return self.end - self.start


def nan_value() -> float:
    return float("nan")


def empty_feature_values() -> Dict[str, object]:
    values: Dict[str, object] = {column: nan_value() for column in GLOBAL_FEATURE_COLUMNS}
    for column in (
        "key_source",
        "key_name",
        "midi_initial_key_signature",
        "music21_estimated_key_name",
    ):
        values[column] = ""
    return values


def _normalize_tempo(bpm: float) -> float:
    """Keep the V3/V1 octave-normalization convention for tempo."""
    if bpm > 220:
        return bpm / 2.0
    if bpm < 50:
        return bpm * 2.0
    return bpm


def _valid_notes(instrument: pretty_midi.Instrument) -> List[pretty_midi.Note]:
    if instrument.is_drum:
        return []
    return [note for note in instrument.notes if float(note.end) > float(note.start)]


def merge_performance_notes(
    instruments: Iterable[pretty_midi.Instrument],
) -> Tuple[List[pretty_midi.Note], int]:
    """Merge non-drum tracks and remove exact cross-track note duplicates.

    A duplicate has the same rounded onset, offset, MIDI pitch, and velocity in
    more than one instrument. Duplicate events within one instrument are left
    untouched because they may encode intentional unison voices. This is the
    only V4 preprocessing difference from V3 core, which concatenated tracks.
    """
    notes: List[pretty_midi.Note] = []
    first_instrument_by_event: Dict[Tuple[float, float, int, int], int] = {}
    duplicate_count = 0
    for instrument_index, instrument in enumerate(instruments):
        for note in _valid_notes(instrument):
            event_key = (
                round(float(note.start), SEGMENT_TIME_ROUND_DIGITS),
                round(float(note.end), SEGMENT_TIME_ROUND_DIGITS),
                int(note.pitch),
                int(note.velocity),
            )
            first_instrument = first_instrument_by_event.get(event_key)
            if first_instrument is not None and first_instrument != instrument_index:
                duplicate_count += 1
                continue
            first_instrument_by_event.setdefault(event_key, instrument_index)
            notes.append(note)
    notes.sort(key=lambda note: (note.start, note.pitch, note.end, note.velocity))
    return notes, duplicate_count


def build_active_segments(notes: Sequence[pretty_midi.Note]) -> List[ActiveSegment]:
    """Build exact note-boundary segments, matching the V3 definition."""
    deltas: Dict[float, Counter[int]] = defaultdict(Counter)
    for note in notes:
        start = round(float(note.start), SEGMENT_TIME_ROUND_DIGITS)
        end = round(float(note.end), SEGMENT_TIME_ROUND_DIGITS)
        if end <= start:
            continue
        deltas[start][int(note.pitch)] += 1
        deltas[end][int(note.pitch)] -= 1

    boundaries = sorted(deltas)
    if len(boundaries) < 2:
        return []

    active: Counter[int] = Counter()
    segments: List[ActiveSegment] = []
    previous = boundaries[0]
    for boundary in boundaries:
        if boundary > previous and active:
            pitches = tuple(sorted(active))
            segments.append(
                ActiveSegment(
                    start=previous,
                    end=boundary,
                    pitches=pitches,
                    active_note_count=int(sum(active.values())),
                )
            )
        for pitch, delta in deltas[boundary].items():
            active[pitch] += delta
            if active[pitch] <= 0:
                del active[pitch]
        previous = boundary
    return segments


def interval_consonance_weight(pitch_a: int, pitch_b: int) -> float:
    if int(pitch_a) == int(pitch_b):
        raise ValueError("The interval requires two distinct MIDI pitches.")
    interval = abs(int(pitch_a) - int(pitch_b)) % 12
    if interval == 0:
        interval = 12
    return float(SIMPLE_TYPE_WEIGHTS[interval - 1])


def sonority_consonance_score(pitches: Sequence[int]) -> float:
    distinct_pitches = sorted(set(int(pitch) for pitch in pitches))
    if len(distinct_pitches) < 2:
        return nan_value()
    scores = [
        interval_consonance_weight(pitch_a, pitch_b)
        for pitch_a, pitch_b in combinations(distinct_pitches, 2)
    ]
    return float(np.mean(scores))


def _weighted_mean(values: Sequence[float], weights: Sequence[float]) -> float:
    values_array = np.asarray(values, dtype=float)
    weights_array = np.asarray(weights, dtype=float)
    valid = np.isfinite(values_array) & np.isfinite(weights_array) & (weights_array > 0)
    if not np.any(valid):
        return nan_value()
    return float(np.average(values_array[valid], weights=weights_array[valid]))


def _weighted_std(values: Sequence[float], weights: Sequence[float]) -> float:
    mean = _weighted_mean(values, weights)
    if not np.isfinite(mean):
        return nan_value()
    values_array = np.asarray(values, dtype=float)
    weights_array = np.asarray(weights, dtype=float)
    valid = np.isfinite(values_array) & np.isfinite(weights_array) & (weights_array > 0)
    variance = np.average(
        np.square(values_array[valid] - mean),
        weights=weights_array[valid],
    )
    return float(np.sqrt(variance))


def _weighted_quantile(
    values: Sequence[float], weights: Sequence[float], quantile: float
) -> float:
    values_array = np.asarray(values, dtype=float)
    weights_array = np.asarray(weights, dtype=float)
    valid = np.isfinite(values_array) & np.isfinite(weights_array) & (weights_array > 0)
    if not np.any(valid):
        return nan_value()
    values_array = values_array[valid]
    weights_array = weights_array[valid]
    order = np.argsort(values_array)
    values_array = values_array[order]
    weights_array = weights_array[order]
    cumulative = np.cumsum(weights_array)
    target = float(np.clip(quantile, 0.0, 1.0)) * cumulative[-1]
    index = int(np.searchsorted(cumulative, target, side="left"))
    return float(values_array[min(index, len(values_array) - 1)])


def extract_pairwise_consonance(
    notes: Sequence[pretty_midi.Note],
) -> Dict[str, float]:
    scores: List[float] = []
    durations: List[float] = []
    for segment in build_active_segments(notes):
        score = sonority_consonance_score(segment.pitches)
        if np.isfinite(score) and segment.duration > 0:
            scores.append(score)
            durations.append(segment.duration)
    if not scores:
        return {"mean": nan_value(), "std": nan_value(), "p10": nan_value()}
    return {
        "mean": _weighted_mean(scores, durations),
        "std": _weighted_std(scores, durations),
        "p10": _weighted_quantile(scores, durations, 0.10),
    }


def _read_midi_key_signature(midi: pretty_midi.PrettyMIDI) -> Optional[ParsedKey]:
    if not midi.key_signature_changes:
        return None
    try:
        event = min(midi.key_signature_changes, key=lambda item: item.time)
        key_number = int(event.key_number)
        mode = "major" if key_number < 12 else "minor"
        tonic_pc = key_number % 12
        raw_name = pretty_midi.key_number_to_key_name(key_number)
        tonic_name = str(raw_name).rsplit(" ", maxsplit=1)[0]
        key_name = f"{tonic_name} {mode}"
        return ParsedKey(tonic_pc=tonic_pc, mode=mode, key_name=key_name)
    except Exception:
        return None


def _estimate_music21_key(
    midi_path: str | Path,
) -> Tuple[float, Optional[ParsedKey], float]:
    """Keep the V3 whole-piece music21 major-likeness definition."""
    if m21 is None:
        return nan_value(), None, nan_value()
    try:
        score = m21.converter.parse(str(midi_path))
        key = score.analyze("key")
        mode = str(key.mode)
        correlation = float(getattr(key, "correlationCoefficient", 0.0))
        correlation = max(0.0, min(1.0, correlation))
        if mode == "major":
            continuous = 0.5 + 0.5 * correlation
        elif mode == "minor":
            continuous = 0.5 - 0.5 * correlation
        else:
            return nan_value(), None, nan_value()
        parsed = ParsedKey(
            tonic_pc=int(key.tonic.pitchClass),
            mode=mode,
            key_name=f"{key.tonic.name} {mode}",
        )
        return float(continuous), parsed, float(correlation)
    except Exception:
        return nan_value(), None, nan_value()


def _scale_pitch_classes(parsed_key: ParsedKey) -> set[int]:
    intervals = (
        MAJOR_SCALE_INTERVALS
        if parsed_key.mode == "major"
        else NATURAL_MINOR_SCALE_INTERVALS
    )
    return {(parsed_key.tonic_pc + interval) % 12 for interval in intervals}


def _scale_tone_ratio(
    notes: Sequence[pretty_midi.Note], scale_pcs: Optional[set[int]]
) -> float:
    if not notes or scale_pcs is None:
        return nan_value()
    in_scale = sum(int(note.pitch) % 12 in scale_pcs for note in notes)
    return float(in_scale / len(notes))


def _note_end_seconds(notes: Sequence[pretty_midi.Note]) -> float:
    return max((float(note.end) for note in notes), default=0.0)


class GlobalMidiFeatureExtractorV4:
    """Extract one unified global representation from one MIDI performance."""

    def __init__(
        self,
        midi_path: str | Path,
        onset_round_digits: int = ONSET_ROUND_DIGITS,
    ):
        self.midi_path = Path(midi_path).expanduser()
        self.onset_round_digits = onset_round_digits
        self.pm = pretty_midi.PrettyMIDI(str(self.midi_path))
        self.instruments = [
            instrument
            for instrument in self.pm.instruments
            if not instrument.is_drum and _valid_notes(instrument)
        ]
        self.notes, self.duplicate_note_events_removed = merge_performance_notes(
            self.instruments
        )

    def _extract_key_features(self) -> Tuple[Dict[str, object], Optional[set[int]]]:
        """Use only information obtainable from the MIDI itself.

        Whole-piece music21 estimation remains the primary source, matching
        V3 core for ordinary MIDI. The embedded MIDI key signature is retained
        as metadata and used only when estimation is unavailable. No dataset
        sidecar annotation is read by V4.
        """
        continuous, estimated_key, correlation = _estimate_music21_key(self.midi_path)
        midi_key = _read_midi_key_signature(self.pm)
        features: Dict[str, object] = {
            "mode_binary": nan_value(),
            "estimated_mode_continuous": continuous,
            "key_source": "missing",
            "key_name": "",
            "midi_initial_key_signature": midi_key.key_name if midi_key else "",
            "midi_key_signature_change_count": len(self.pm.key_signature_changes),
            "music21_estimated_key_name": estimated_key.key_name if estimated_key else "",
            "music21_key_correlation": correlation,
            "midi_music21_key_agreement": nan_value(),
        }
        if midi_key is not None and estimated_key is not None:
            features["midi_music21_key_agreement"] = float(
                midi_key.tonic_pc == estimated_key.tonic_pc
                and midi_key.mode == estimated_key.mode
            )

        selected_key = estimated_key or midi_key
        if estimated_key is not None:
            features["key_source"] = "music21_estimation"
        elif midi_key is not None:
            features["key_source"] = "midi_key_signature_fallback"
        if selected_key is None:
            return features, None

        features["mode_binary"] = 1.0 if selected_key.mode == "major" else 0.0
        features["key_name"] = selected_key.key_name
        return features, _scale_pitch_classes(selected_key)

    def extract(self) -> Dict[str, object]:
        """Return V4 metadata, numeric global features, and diagnostics."""
        features = empty_feature_values()
        features.update(
            {
                "number_of_instruments": len(self.instruments),
                "duration_sec": _note_end_seconds(self.notes),
                "note_count": len(self.notes),
            }
        )
        duration = float(features["duration_sec"])
        if not self.notes or duration <= 0:
            return features

        tonal_features, scale_pcs = self._extract_key_features()
        features.update(tonal_features)
        features["global_scale_tone_ratio"] = _scale_tone_ratio(
            self.notes, scale_pcs
        )

        try:
            features["estimated_tempo"] = _normalize_tempo(
                float(self.pm.estimate_tempo())
            )
        except Exception:
            features["estimated_tempo"] = nan_value()

        starts = np.asarray([note.start for note in self.notes], dtype=float)
        velocities = np.asarray([note.velocity for note in self.notes], dtype=float)
        pitches = np.asarray([note.pitch for note in self.notes], dtype=float)
        rounded_onsets = sorted(
            set(np.round(starts, decimals=self.onset_round_digits))
        )

        features["global_note_density_per_sec"] = len(self.notes) / duration
        features["global_onset_density_per_sec"] = len(rounded_onsets) / duration
        features["global_mean_velocity"] = float(np.mean(velocities))
        features["global_velocity_std"] = float(np.std(velocities))
        if len(rounded_onsets) >= 3:
            iois = np.diff(np.asarray(rounded_onsets, dtype=float))
            mean_ioi = float(np.mean(iois))
            features["global_rhythm_irregularity"] = (
                float(np.std(iois) / mean_ioi) if mean_ioi > 0 else nan_value()
            )

        features["global_mean_pitch"] = float(np.mean(pitches))
        features["global_pitch_range"] = float(np.max(pitches) - np.min(pitches))

        active_segments = build_active_segments(self.notes)
        if active_segments:
            durations = [segment.duration for segment in active_segments]
            features["global_polyphony_mean_active"] = _weighted_mean(
                [segment.active_note_count for segment in active_segments], durations
            )
            features["global_register_spread_mean"] = _weighted_mean(
                [
                    float(max(segment.pitches) - min(segment.pitches))
                    if segment.pitches
                    else 0.0
                    for segment in active_segments
                ],
                durations,
            )

        consonance = extract_pairwise_consonance(self.notes)
        features["global_pairwise_consonance_mean"] = consonance["mean"]
        features["global_pairwise_consonance_std"] = consonance["std"]
        features["global_pairwise_consonance_p10"] = consonance["p10"]
        features["global_pairwise_dissonance_mean"] = (
            -consonance["mean"]
            if np.isfinite(consonance["mean"])
            else nan_value()
        )
        return features

    def to_dataframe(self, sample_id: Optional[str] = None) -> pd.DataFrame:
        """Return one successful extraction as a one-row DataFrame."""
        row = {
            "sample_id": sample_id or self.midi_path.stem,
            "midi_path": str(self.midi_path),
            "file_name": self.midi_path.name,
            "extraction_status": "ok",
            "error_message": "",
            "duplicate_note_events_removed": self.duplicate_note_events_removed,
            **self.extract(),
        }
        return pd.DataFrame([row])
