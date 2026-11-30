from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from scripts.manuscript.create_multiscale_tcn_plan import create_plan
from scripts.manuscript.summarize_multiscale_tcn_baseline import patient_seed_mean
from src.data.hemobasis_dataset import verify_embedded_payload_hash


ROOT = Path(__file__).resolve().parents[1]


class MultiscaleTcnBaselineTests(unittest.TestCase):
    def test_plan_contains_only_three_seed_flat_tcn_jobs(self) -> None:
        closure = json.loads(
            (ROOT / "configs/multiscale_tcn_baseline_protocol.json").read_text()
        )
        closure_sha256 = verify_embedded_payload_hash(closure, field="protocol_sha256")
        runner = json.loads(
            (ROOT / closure["runner_protocol"]["path"]).read_text()
        )
        with tempfile.TemporaryDirectory() as directory:
            plan_dir = Path(directory) / "plan"
            report = create_plan(
                plan_dir=plan_dir,
                closure=closure,
                runner=runner,
                closure_sha256=closure_sha256,
                parallel_jobs=8,
                cache_root="data/processed/ahef_event_cache",
                runs_root="outputs/multiscale_tcn_patient_loso",
                logs_dir="outputs/logs_multiscale_tcn_patient_loso",
                summary_dir="outputs/reports/multiscale_tcn_patient_loso",
            )
            self.assertEqual(report["training_jobs"], 105)
            self.assertEqual(report["total_steps"], 108)
            audit = json.loads((plan_dir / "server_run_plan_audit.json").read_text())
            self.assertTrue(audit["passed"])
            self.assertTrue(audit["flat_only"])
            self.assertTrue(audit["factorized_forbidden"])
            rows = pd.read_csv(plan_dir / "server_run_plan.csv")
            training = rows[rows["phase"] == "training"]
            self.assertEqual(set(training["model_key"]), {"flat_multiscale_tcn"})
            self.assertEqual(set(training["seed"].astype(int)), {2024, 2025, 2026})

    def test_patient_summary_averages_seeds_before_cohort_inference(self) -> None:
        rows = []
        for patient, offset in (("P01", 0.0), ("P02", 0.1)):
            for seed, value in zip((2024, 2025, 2026), (0.4, 0.5, 0.6)):
                row = {
                    "dataset": "example",
                    "target_patient": patient,
                    "seed": seed,
                }
                for metric in (
                    "accuracy",
                    "balanced_accuracy",
                    "macro_f1",
                    "macro_auc",
                    "nll",
                    "brier",
                    "ece",
                    "conditional_laterality_bacc",
                ):
                    row[metric] = value + offset
                rows.append(row)
        result = patient_seed_mean(pd.DataFrame(rows)).set_index("target_patient")
        self.assertAlmostEqual(float(result.loc["P01", "balanced_accuracy"]), 0.5)
        self.assertAlmostEqual(float(result.loc["P02", "balanced_accuracy"]), 0.6)
        self.assertEqual(int(result.loc["P01", "seeds"]), 3)


if __name__ == "__main__":
    unittest.main()
