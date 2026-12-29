from __future__ import annotations

import unittest

import numpy as np

from src.data.hemobasis_dataset import HemoBasisEventMatrix
from src.data.hemodynamic_events import event_statistic_features
from src.models.hemobasis_anchor import (
    fit_hemobasis_fixed_fusion_anchor,
    hemobasis_anchor_features,
    predict_hemobasis_fixed_fusion_anchor,
)


def _matrix(*, events: int = 20) -> HemoBasisEventMatrix:
    rng = np.random.default_rng(2024)
    raw = rng.normal(size=(events, 2, 3, 30)).astype(np.float32)
    basis = rng.normal(size=(events, 2, 3, 8)).astype(np.float32)
    labels = np.asarray([index % 2 for index in range(events)], dtype=np.int64)
    raw[labels == 1, 0, 0, 8:18] += 1.0
    basis[labels == 1, 0, 0, 1] += 1.0
    return HemoBasisEventMatrix(
        X_raw=raw,
        X_basis=basis,
        y=labels,
        metadata=[
            {
                "patient_id": "P01",
                "record_id": "record.mat",
                "event_key": f"event-{index}",
            }
            for index in range(events)
        ],
        channel_names=["ch01", "ch02", "ch03"],
        response_times_s=np.arange(30, dtype=np.float32) / 2.0,
        basis_block_names=[f"block-{index}" for index in range(8)],
        records_loaded=1,
    )


class HemoBasisAnchorTests(unittest.TestCase):
    def test_ahef_bridge_matches_event_statistics_and_block_major_basis_order(self) -> None:
        matrix = _matrix(events=4)
        features = hemobasis_anchor_features(matrix)
        response = matrix.X_raw[0].transpose(2, 0, 1).reshape(30, -1)
        expected_statistics, _ = event_statistic_features(
            response,
            feature_names=(
                "hbo_ch01",
                "hbo_ch02",
                "hbo_ch03",
                "hbr_ch01",
                "hbr_ch02",
                "hbr_ch03",
            ),
        )
        np.testing.assert_allclose(features.X_statistics[0], expected_statistics)
        np.testing.assert_allclose(
            features.X_hrf[0],
            matrix.X_basis[0].transpose(2, 0, 1).reshape(-1),
        )
        self.assertEqual(features.X_statistics.shape, (4, 36))
        self.assertEqual(features.X_hrf.shape, (4, 48))

    def test_ahef_anchor_fit_and_prediction_return_normalized_probabilities(self) -> None:
        matrix = _matrix()
        anchor, features = fit_hemobasis_fixed_fusion_anchor(
            matrix,
            labels=(0, 1),
            seed=2024,
        )
        prediction = predict_hemobasis_fixed_fusion_anchor(anchor, matrix)
        self.assertEqual(features.y.shape, (20,))
        self.assertEqual(
            set(prediction),
            {"event_lr", "classical_hemodynamic", "fixed_fusion"},
        )
        for probabilities in prediction.values():
            self.assertEqual(probabilities.shape, (20, 2))
            np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
