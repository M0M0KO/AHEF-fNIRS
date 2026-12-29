import numpy as np
import pandas as pd
import pytest

from scripts.ahef.summarize_antialias_tcn import (
    DATASET, MODEL, audit_paired_runs, audit_roster, patient_seed_mean, write_deliverables,
)
from scripts.manuscript.generate_manuscript_tables import METRICS


def roster():
    return pd.DataFrame([{"target_patient": f"Subject{i}", "seed": seed,
                          **{metric: (i+seed-2024)/100 for metric in METRICS}}
                         for i in range(1,16) for seed in (2024,2025,2026)])


def test_exact_roster_and_three_seed_patient_means():
    frame = roster()
    patients = [f"Subject{i}" for i in range(1,16)]
    audit_roster(frame, patients)
    means = patient_seed_mean(frame).set_index("target_patient")
    assert len(means) == 15
    np.testing.assert_allclose(means.loc["Subject1", list(METRICS)].to_numpy(float), 0.02)


def test_incomplete_or_duplicate_roster_rejected():
    frame = roster()
    patients = [f"Subject{i}" for i in range(1,16)]
    with pytest.raises(ValueError):
        audit_roster(frame.iloc[:-1], patients)
    with pytest.raises(ValueError):
        audit_roster(pd.concat([frame, frame.iloc[:1]]), patients)


def test_required_four_deliverables_and_paired_setting_guard(tmp_path):
    frame = roster()
    values = {"event_ids": np.array(["event1", "event2"]), "y": np.array([1, 2]),
              "probabilities": np.array([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1]]),
              "config": {name: [] for name in ("model_config", "training", "outer_train_patients",
                  "inner_train_patients", "inner_validation_patients", "event_counts", "event_hashes", "classes")}}
    configurations, core = {}, {}
    for row in frame.itertuples():
        key = (row.target_patient, row.seed)
        configurations[key] = values
        core[key[0]] = values
        folder = tmp_path / "tcn" / DATASET / MODEL / f"seed_{key[1]}" / f"test_{key[0]}"
        folder.mkdir(parents=True)
        np.savez(folder / "predictions.npz", probabilities=values["probabilities"])
    changes = audit_paired_runs(configurations, configurations, core)
    assert len(changes) == 45 and changes.changed_predictions.sum() == 0
    bad = {**values, "config": {**values["config"], "training": ["changed"]}}
    with pytest.raises(ValueError, match="scientific setting"):
        audit_paired_runs({("Subject1", 2024): values}, {("Subject1", 2024): bad}, core)
    means = patient_seed_mean(frame)
    cores = pd.DataFrame([{"variant": variant, "patient": patient, "model": model, "balanced_accuracy": 0.5}
        for variant in ("original", "antialias") for patient in means.target_patient
        for model in ("event_lr", "fixed_hemodynamic_fusion")])
    comparisons = pd.DataFrame([{"variant": variant, "comparison": comparison, "metric": "balanced_accuracy",
        "mean_gain": 0.0, "ci_low": -0.1, "ci_high": 0.1, "p_value": 1.0, "patient_tcn_family_holm_p": 1.0}
        for variant in ("original", "antialias") for comparison in ("fixed_vs_multiscale_tcn", "multiscale_tcn_vs_event_lr")])
    write_deliverables(tmp_path, tmp_path, frame, frame, configurations, configurations,
                       means, means, comparisons, cores, {"verified_utc": "unit-test"})
    assert len(pd.read_csv(tmp_path / "TCN_fold_manifest.csv")) == 45
    assert len(pd.read_csv(tmp_path / "TCN_patient_level_comparison.csv")) == 15
    assert (tmp_path / "TCN_antialias_summary.md").is_file()
    assert (tmp_path / "TCN_reproducibility_audit.md").is_file()
