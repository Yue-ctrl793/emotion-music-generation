"""Numerical and schema checks for the canonical V4 global extractor."""

from __future__ import annotations

import unittest

import pretty_midi

from src.features.global_midi_extractor_v4 import (
    GLOBAL_METADATA_COLUMNS,
    GLOBAL_MODEL_FEATURE_COLUMNS,
    SIMPLE_TYPE_WEIGHTS,
    interval_consonance_weight,
    merge_performance_notes,
    sonority_consonance_score,
)


class GlobalMidiExtractorV4Tests(unittest.TestCase):
    def test_reference_intervals(self) -> None:
        expected = {
            (60, 61): -1.9015876909779474,
            (60, 65): 0.6162669639189333,
            (60, 66): -0.5822948481506369,
            (60, 67): 0.676379372110411,
            (60, 72): 1.0092873128124524,
        }
        for pitches, score in expected.items():
            with self.subTest(pitches=pitches):
                self.assertAlmostEqual(
                    interval_consonance_weight(*pitches), score, places=12
                )

    def test_major_triad_uses_pairwise_type_mean(self) -> None:
        expected = (
            SIMPLE_TYPE_WEIGHTS[3]
            + SIMPLE_TYPE_WEIGHTS[6]
            + SIMPLE_TYPE_WEIGHTS[2]
        ) / 3.0
        self.assertAlmostEqual(
            sonority_consonance_score([60, 64, 67]), expected, places=12
        )

    def test_model_schema_excludes_metadata_and_negative_alias(self) -> None:
        self.assertEqual(len(GLOBAL_MODEL_FEATURE_COLUMNS), 16)
        self.assertIn("note_count", GLOBAL_METADATA_COLUMNS)
        self.assertNotIn("note_count", GLOBAL_MODEL_FEATURE_COLUMNS)
        self.assertIn("global_pairwise_consonance_mean", GLOBAL_MODEL_FEATURE_COLUMNS)
        self.assertNotIn("global_pairwise_dissonance_mean", GLOBAL_MODEL_FEATURE_COLUMNS)

    def test_exact_cross_track_duplicates_are_removed(self) -> None:
        first = pretty_midi.Instrument(program=0, name="Piano 1")
        second = pretty_midi.Instrument(program=0, name="Piano 2")
        for instrument in (first, second):
            instrument.notes.append(pretty_midi.Note(80, 60, 0.0, 1.0))
        notes, duplicate_count = merge_performance_notes([first, second])
        self.assertEqual(len(notes), 1)
        self.assertEqual(duplicate_count, 1)


if __name__ == "__main__":
    unittest.main()
