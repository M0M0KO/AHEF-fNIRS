"""Regression checks on the released arrays, without retaining person-level rows."""
import hashlib
import importlib.util
import json
from pathlib import Path
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "checks", ROOT / "scripts/descriptive_checks.py"
)
checks = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checks)


class DescriptiveChecks(unittest.TestCase):
    def test_public_tables(self):
        result = checks.build()
        self.assertEqual(len(result), 7)
        self.assertEqual(sum(map(len, result.values())), 578)
        tcn = result["TCN_signed_rank_summary.csv"]
        np.testing.assert_array_equal(tcn.wilcoxon_W, [14, 19])
        np.testing.assert_allclose(
            tcn.formal_eight_family_holm_p,
            [0.040283203125, 0.09033203125],
            atol=1e-12,
            rtol=0,
        )
        nitrc = result["NITRC_dual_decision_patient_differences.csv"]
        task = nitrc[nitrc.contrast == "ahef_minus_timing"]
        self.assertEqual(task.events.sum(), 10592)
        self.assertAlmostEqual(task.detection_auc_difference.mean(), 0.0271, places=4)
        self.assertAlmostEqual(task.hand_auc_difference.mean(), 0.0095, places=4)
        bins = result["FineMI_calibration_bins.csv"]
        counts = bins.groupby(["participant", "model"]).events.sum()
        self.assertEqual(len(counts), 36)
        self.assertTrue((counts == 320).all())
        empty = bins[bins.events == 0]
        self.assertTrue(empty.mean_confidence.isna().all())
        self.assertTrue((empty.ece_contribution == 0).all())

    def test_protocol_and_parent_digests(self):
        base = ROOT / "configs/provenance/original_nested_runtime/docs/experiments"
        for name in ("v8_hemobasis", "final_corrected_ahef", "nested_weight_ahef"):
            p = base / (name + "_protocol_manifest.json")
            payload = json.loads(p.read_text(encoding="utf8"))
            digest = payload.pop("protocol_sha256")
            content = json.dumps(
                payload, sort_keys=True, separators=(",", ":")
            ).encode()
            self.assertEqual(hashlib.sha256(content).hexdigest(), digest)
            if name == "v8_hemobasis":
                plots = payload["m0"]["manual_visual_qc"]["figures"]
                self.assertEqual(len(plots), 6)
                for item in plots:
                    self.assertTrue(item["path"].startswith("outputs/figures/"))
            if name == "nested_weight_ahef":
                parent = payload["parent_protocol"]
                source = base.parents[1] / parent["path"]
                self.assertEqual(
                    hashlib.sha256(source.read_bytes()).hexdigest(),
                    parent["file_sha256"],
                )
                self.assertEqual(
                    json.loads(source.read_text())["protocol_sha256"],
                    parent["protocol_sha256"],
                )


if __name__ == "__main__":
    unittest.main()
