from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from scripts.manuscript.create_ahef_loso_plan import create_plan
from src.data.hemobasis_dataset import verify_embedded_payload_hash


ROOT = Path(__file__).resolve().parents[1]


class AhefLosoTests(unittest.TestCase):
    def test_protocol_and_plan_use_source_patient_identities(self) -> None:
        manifest = json.loads(
            (ROOT / "configs/ahef_loso_protocol.json").read_text()
        )
        protocol_sha256 = verify_embedded_payload_hash(manifest, field="protocol_sha256")
        with tempfile.TemporaryDirectory() as directory:
            plan_dir = Path(directory) / "plan"
            result = create_plan(
                plan_dir=plan_dir,
                manifest=manifest,
                protocol_sha256=protocol_sha256,
                parallel_jobs=8,
                cache_root="data/processed/ahef_event_cache",
                runs_root="outputs/ahef_patient_loso",
                logs_dir="outputs/logs_ahef_patient_loso",
                summary_dir="outputs/reports/ahef_patient_loso",
            )
            self.assertEqual(result, {"training_jobs": 35, "total_steps": 38})
            audit = json.loads((plan_dir / "server_run_plan_audit.json").read_text())
            self.assertTrue(audit["passed"])
            self.assertTrue(audit["source_patient_ids_present"])
            rows = pd.read_csv(plan_dir / "server_run_plan.csv")
            jobs = rows[rows["phase"] == "training"]
            self.assertEqual(jobs.shape[0], 35)
            hefmi = jobs[jobs["dataset"] == "hefmi_ich_patient"]
            self.assertEqual(hefmi.shape[0], 20)
            self.assertTrue(hefmi["target_patient"].str.match(r"HEFMI-P\d{2}").all())


if __name__ == "__main__":
    unittest.main()
