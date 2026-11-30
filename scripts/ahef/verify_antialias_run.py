#!/usr/bin/env python3
"""Verify retained NITRC anti-alias inputs, fits and participant predictions."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.manuscript.run_ahef_loso import metric_record
from src.data.hemobasis_dataset import verify_embedded_payload_hash


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    args = parser.parse_args()
    run = args.run_root.resolve()
    cache = json.loads((run / "cache_acceptance.json").read_text())
    protocol = json.loads((run / "event_protocol.json").read_text())
    digest = verify_embedded_payload_hash(protocol, field="protocol_sha256")
    assert digest == cache["protocol_sha256"]
    assert all(row["exact_array_equal"] for row in cache["baseline_arrays"].values())
    assert cache["event_ids_labels_order_grid_unchanged"]
    assert (cache["events"], cache["patients"], cache["records"]) == (10592, 15, 237)
    assert cache["filter"]["measured_passband_loss_db"] <= 0.1
    assert cache["filter"]["measured_stopband_attenuation_db"] >= 60
    paths = sorted((run / "core").glob("*/probabilities.npz"))
    assert len(paths) == 15
    rows, events, patients = 0, 0, set()
    for path in paths:
        result = json.loads(path.with_name("metrics.json").read_text())
        assert result["cache_sha256"] == cache["filtered_cache_sha256"]
        assert result["event_protocol"]["protocol_sha256"] == digest
        assert result["train_patients"] == 14 and result["seed"] == 2024
        with np.load(path, allow_pickle=False) as data:
            labels = tuple(data["classes"].tolist())
            patient = result["patient"]
            assert set(data["patient_ids"].tolist()) == {patient}
            assert patient not in patients
            patients.add(patient)
            events += len(data["y_true"])
            assert len(set(data["event_ids"].tolist())) == len(data["y_true"])
            for model, metrics in result["models"].items():
                values = metric_record(data["y_true"], data[model+"__probabilities"], labels=labels)
                for name in ("balanced_accuracy", "macro_auc", "nll", "brier", "ece"):
                    assert abs(values[name]-metrics[name]) < 2e-6, (patient, model, name)
                rows += 1
    assert rows == 105 and events == 10592
    sensitivity = sorted((run / "sensitivity/folds/nitrc_stroke_nirs").glob("*/result.json"))
    assert len(sensitivity) == 15
    maps = 0
    for path in sensitivity:
        result = json.loads(path.read_text())
        assert result["train_subject_count"] == 14
        assert result["test_subject"] in patients
        assert result["model_seeds"] == [2024, 2025, 2026]
        assert sorted(row["permutation_seed"] for row in result["permutation_robustness"]) == list(range(7000, 7050))
        maps += len(result["permutation_robustness"])
    assert maps == 750
    tcn = json.loads((run / "execution_tcn/status.json").read_text())
    files = {str(path.relative_to(run)).replace("\\", "/"): sha(path)
             for path in sorted(run.rglob("*")) if path.is_file() and path.name != "ANTIALIAS_ACCEPTANCE.json"}
    receipt = {
        "verified_utc": datetime.now(timezone.utc).isoformat(),
        "original_arrays_exact": True, "filtered_event_identity_preserved": True,
        "core_patient_folds": 15, "core_model_rows_rescored": rows,
        "events": events, "sensitivity_patient_folds": 15,
        "fold_mapping_evaluations": maps, "mapping_rosters": 50,
        "tcn_state_at_snapshot": tcn["state"], "tcn_completed_fits_at_snapshot": len(list((run/"tcn").glob("**/COMPLETED"))),
        "tcn_expected_fits": 45, "manuscript_edited": False,
        "retained_artifact_sha256": files,
    }
    (run / "ANTIALIAS_ACCEPTANCE.json").write_text(json.dumps(receipt, indent=2)+"\n")
    print(json.dumps({key: value for key, value in receipt.items() if key != "retained_artifact_sha256"}, indent=2))


if __name__ == "__main__":
    main()
