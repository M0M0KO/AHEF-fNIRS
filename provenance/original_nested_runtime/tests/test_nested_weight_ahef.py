from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.manuscript.create_nested_weight_ahef_plan import create_plan
from scripts.manuscript.run_nested_weight_ahef_loso import build_inner_splits
from src.data.hemobasis_dataset import verify_embedded_payload_hash
from src.evaluation.nested_fusion import (
    fuse_probability_views,
    select_subject_equal_fusion_weight,
)


ROOT = Path(__file__).resolve().parents[1]


class NestedWeightAhefTests(unittest.TestCase):
    def test_selector_prefers_informative_hemodynamic_view(self) -> None:
        y_true = np.asarray([0, 1, 0, 1], dtype=np.int64)
        event = np.asarray(
            [[0.1, 0.9], [0.9, 0.1], [0.2, 0.8], [0.8, 0.2]],
            dtype=np.float32,
        )
        hemodynamic = 1.0 - event
        predictions = [
            {
                "patient_id": patient,
                "y_true": y_true,
                "classes": (0, 1),
                "event_probabilities": event,
                "hemodynamic_probabilities": hemodynamic,
            }
            for patient in ("P01", "P02")
        ]
        selected = select_subject_equal_fusion_weight(
            predictions,
            weight_grid=(0.0, 0.25, 0.5, 0.75, 1.0),
        )
        self.assertEqual(selected["selected_hemodynamic_weight"], 1.0)

    def test_selector_uses_smaller_weight_for_an_exact_tie(self) -> None:
        y_true = np.asarray([0, 1], dtype=np.int64)
        probabilities = np.asarray([[0.8, 0.2], [0.2, 0.8]], dtype=np.float32)
        selected = select_subject_equal_fusion_weight(
            [
                {
                    "patient_id": "P01",
                    "y_true": y_true,
                    "classes": (0, 1),
                    "event_probabilities": probabilities,
                    "hemodynamic_probabilities": probabilities,
                }
            ],
            weight_grid=(0.0, 0.5, 1.0),
        )
        self.assertEqual(selected["selected_hemodynamic_weight"], 0.0)

    def test_fusion_normalizes_float_rounding(self) -> None:
        first = np.asarray([[0.2, 0.8]], dtype=np.float32)
        second = np.asarray([[0.7, 0.3]], dtype=np.float32)
        fused = fuse_probability_views(first, second, hemodynamic_weight=0.25)
        self.assertTrue(np.allclose(fused.sum(axis=1), 1.0))
        self.assertTrue(np.allclose(fused, [[0.325, 0.675]]))

    def test_inner_splits_exclude_outer_and_inner_targets(self) -> None:
        patient_ids = np.asarray(
            ["P01", "P01", "P02", "P02", "P03", "P03", "P04", "P04"]
        )
        splits = build_inner_splits(patient_ids, outer_target="P01")
        self.assertEqual([item[0] for item in splits], ["P02", "P03", "P04"])
        for inner_target, train, valid in splits:
            self.assertEqual(set(patient_ids[valid]), {inner_target})
            self.assertNotIn("P01", set(patient_ids[train]))
            self.assertNotIn(inner_target, set(patient_ids[train]))

    def test_protocol_hash_is_valid(self) -> None:
        path = ROOT / "docs/experiments/nested_weight_ahef_protocol_manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        observed = verify_embedded_payload_hash(manifest, field="protocol_sha256")
        self.assertEqual(observed, manifest["protocol_sha256"])
        self.assertEqual(manifest["selection"]["weight_grid"], [0.0, 0.25, 0.5, 0.75, 1.0])

    def test_server_plan_contains_all_35_outer_folds(self) -> None:
        manifest = json.loads(
            (ROOT / "docs/experiments/nested_weight_ahef_protocol_manifest.json").read_text()
        )
        protocol_sha256 = verify_embedded_payload_hash(manifest, field="protocol_sha256")
        with tempfile.TemporaryDirectory() as directory:
            result = create_plan(
                plan_dir=Path(directory) / "plan",
                manifest=manifest,
                protocol_sha256=protocol_sha256,
                parallel_jobs=8,
                cache_root="data/processed/v8_hemobasis",
                runs_root="outputs/nested_weight_ahef",
                logs_dir="outputs/logs_nested_weight_ahef",
                summary_dir="outputs/reports/nested_weight_ahef",
            )
            self.assertEqual(result, {"training_jobs": 35, "total_steps": 38})


if __name__ == "__main__":
    unittest.main()
