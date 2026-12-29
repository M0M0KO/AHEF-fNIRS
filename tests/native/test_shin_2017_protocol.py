from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.data.build_shin_2017_event_cache import split_payload
from src.data.shin_2017 import (
    SHIN_SUBJECTS,
    ShinContinuousSession,
    ShinHemodynamicConfig,
    extract_shin_session_events,
    repair_nonpositive_intensity,
)
from src.evaluation.loso import load_loso_split


class Shin2017ProtocolTests(unittest.TestCase):
    def test_sparse_nonpositive_values_are_interpolated(self) -> None:
        intensity = np.asarray(
            [[2.0, 3.0], [0.0, 4.0], [4.0, -1.0], [6.0, 8.0]],
            dtype=float,
        )

        repaired, report = repair_nonpositive_intensity(intensity, maximum_fraction=0.30)

        self.assertTrue(np.all(repaired > 0.0))
        self.assertEqual(report["repaired_samples"], 2)
        self.assertAlmostEqual(repaired[1, 0], 3.0)
        self.assertAlmostEqual(repaired[2, 1], 6.0)

    def test_excess_nonpositive_values_reject_session(self) -> None:
        intensity = np.ones((100, 2), dtype=float)
        intensity[:2, 0] = 0.0

        with self.assertRaises(ValueError):
            repair_nonpositive_intensity(intensity, maximum_fraction=0.01)

    def test_event_extraction_has_expected_shapes_and_labels(self) -> None:
        rng = np.random.default_rng(12)
        fs = 10.0
        samples = 500
        channels = 6
        concentration = rng.normal(size=(samples, channels)).astype(np.float32)
        session = ShinContinuousSession(
            subject_id="sub-01",
            session_index=0,
            concentration=concentration,
            event_samples=np.asarray([100, 300]),
            labels=np.asarray([0, 1]),
            feature_names=[f"feature_{index}" for index in range(channels)],
            sampling_rate_hz=fs,
            record_id="data/raw/shin/subject 01/cnt.mat::session_0",
            qc={"nonpositive_repair": {"repaired_samples": 0}},
        )

        matrix = extract_shin_session_events(session, config=ShinHemodynamicConfig())

        self.assertEqual(matrix.X_statistics.shape, (2, 6 * channels))
        self.assertEqual(matrix.X_hrf.shape, (2, 8 * channels))
        np.testing.assert_array_equal(matrix.y, [0, 1])
        self.assertTrue(np.isfinite(matrix.X_statistics).all())
        self.assertTrue(np.isfinite(matrix.X_hrf).all())

    def test_generated_loso_has_zero_subject_overlap(self) -> None:
        records = {
            subject: [f"data/raw/shin/{subject}/session_{index}" for index in range(3)]
            for subject in SHIN_SUBJECTS
        }
        payload = split_payload(records)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "split.json"
            path.write_text(__import__("json").dumps(payload), encoding="utf-8")
            split = load_loso_split(path)

        self.assertEqual(split.n_folds, 29)
        self.assertTrue(all(fold.test_subject not in fold.train_subjects for fold in split.folds))
        self.assertTrue(all(len(fold.test_records) == 3 for fold in split.folds))
        self.assertTrue(all(len(fold.train_records) == 84 for fold in split.folds))


if __name__ == "__main__":
    unittest.main()
