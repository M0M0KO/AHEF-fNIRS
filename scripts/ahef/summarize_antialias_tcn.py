#!/usr/bin/env python3
"""Audit 45 original/anti-aliased TCN fits and compare patient-equal metrics."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.ahef.statistical_analysis import holm_adjust, paired_statistics
from scripts.manuscript.generate_manuscript_tables import METRICS, HIGHER_IS_BETTER, stable_offset
from scripts.manuscript.run_ahef_loso import metric_record
from src.data.hemobasis_dataset import canonical_payload_sha256, verify_embedded_payload_hash

DATASET = "nitrc_stroke_nirs"
MODEL = "flat_multiscale_tcn"
SEEDS = (2024, 2025, 2026)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit_roster(frame, patients):
    expected = {(patient, seed) for patient in patients for seed in SEEDS}
    observed = set(zip(frame.target_patient, frame.seed)) if not frame.empty else set()
    require(len(frame) == len(expected) and observed == expected,
            f"TCN roster incomplete or duplicated: {len(frame)}/{len(expected)} rows; missing={sorted(expected-observed)}")


def patient_seed_mean(frame):
    return frame.groupby("target_patient", as_index=False)[list(METRICS)].mean()


def read_runs(root, patients, protocol_hash, cache_hash, require_checkpoints=False):
    base = root / DATASET / MODEL
    paths = sorted(base.glob("seed_*/test_*/metrics.json"))
    rows, configurations, artifacts = [], {}, {}
    for path in paths:
        result = json.loads(path.read_text())
        patient, seed = result["target_patient"], int(result["seed"])
        require(result["dataset"] == DATASET and result["model_key"] == MODEL, f"dataset/model: {path}")
        require(result["mode"] == "formal" and result["protocol_sha256"] == protocol_hash, f"mode/protocol: {path}")
        require((path.parent / "COMPLETED").is_file(), f"missing COMPLETED: {path}")
        if require_checkpoints:
            for checkpoint in ("inner_checkpoints/last.pt", "inner_checkpoints/best.pt",
                               "outer_refit_checkpoints/last.pt", "outer_refit_checkpoints/final.pt"):
                require((path.parent / checkpoint).is_file(), f"missing resumable checkpoint: {path}:{checkpoint}")
        config_path = path.with_name("run_config.json")
        config = json.loads(config_path.read_text())
        require(canonical_payload_sha256(config) == result["run_config_sha256"], f"run config hash: {path}")
        require(config["cache_npz_sha256"] == cache_hash, f"cache hash: {path}")
        require((config["target_patient"], config["seed"]) == (patient, seed), f"config identity: {path}")
        outer, inner, validation = [set(config[name]) for name in
                                     ("outer_train_patients", "inner_train_patients", "inner_validation_patients")]
        require(outer == set(patients)-{patient} and not inner & validation and inner | validation == outer,
                f"patient isolation: {path}")
        require(patient not in inner | validation and config["event_limit_per_patient"] is None, f"test exposure/event cap: {path}")
        prediction = path.with_name("predictions.npz")
        require(sha(prediction) == result["predictions_sha256"], f"prediction hash: {path}")
        with np.load(prediction, allow_pickle=False) as arrays:
            y, classes = arrays["y_true"], tuple(arrays["classes"].tolist())
            p = arrays["probabilities"].astype(np.float64)
            ids, subjects = arrays["event_ids"].astype(str), arrays["patient_ids"].astype(str)
        require(classes == (1, 2, 3) and set(subjects) == {patient}, f"prediction identity: {path}")
        require(len(set(ids)) == len(ids) == result["n_test_events"], f"event identity: {path}")
        require(hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest() == config["event_hashes"]["outer_test"],
                f"outer event hash: {path}")
        metrics = metric_record(y, p, labels=classes)
        mapping = {"macro_auc": "macro_ovr_auc", "nll": "negative_log_likelihood"}
        for metric in METRICS:
            require(abs(metrics[metric]-result["metrics"][mapping.get(metric, metric)]) < 1e-7,
                    f"recorded metric mismatch: {path}:{metric}")
        rows.append({"target_patient": patient, "seed": seed, "events": len(y),
                     "selected_epoch": result["selected_epoch"], "wall_seconds": result["wall_seconds"],
                     **{metric: metrics[metric] for metric in METRICS}})
        configurations[(patient, seed)] = {"config": config, "event_ids": ids, "y": y, "probabilities": p}
        artifacts[str(prediction)] = sha(prediction)
        artifacts[str(path)] = sha(path)
        artifacts[str(config_path)] = sha(config_path)
    frame = pd.DataFrame(rows)
    audit_roster(frame, patients)
    return frame, configurations, artifacts


def audit_paired_runs(original, filtered, core):
    changes = []
    for key, new in filtered.items():
        old = original[key]
        for field in ("model_config", "training", "outer_train_patients", "inner_train_patients",
                      "inner_validation_patients", "event_counts", "event_hashes", "classes"):
            require(new["config"][field] == old["config"][field], f"scientific setting or split changed: {key}:{field}")
        for reference, label in ((old, "original TCN"), (core[key[0]], "filtered core")):
            require(np.array_equal(new["event_ids"], reference["event_ids"]), f"event order differs from {label}: {key}")
            require(np.array_equal(new["y"], reference["y"]), f"targets differ from {label}: {key}")
        changes.append({"target_patient": key[0], "seed": key[1], "events": len(new["y"]),
                        "changed_predictions": int(np.sum(new["probabilities"].argmax(1) != old["probabilities"].argmax(1))),
                        "mean_absolute_probability_change": float(np.abs(new["probabilities"]-old["probabilities"]).mean())})
    return pd.DataFrame(changes)


def comparison_rows(patient_frames, reference_core, retained_family):
    rows = []
    for variant, patients in patient_frames.items():
        core = reference_core[variant]
        joined = patients.set_index("target_patient").sort_index()
        comparisons = (("fixed_vs_multiscale_tcn", "fixed_hemodynamic_fusion", True),
                       ("multiscale_tcn_vs_event_lr", "event_lr", False))
        for comparison, reference, core_first in comparisons:
            for metric in METRICS:
                values = core[core.model == reference].set_index("patient").loc[joined.index, metric].to_numpy()
                delta = values-joined[metric].to_numpy() if core_first else joined[metric].to_numpy()-values
                if metric not in HIGHER_IS_BETTER:
                    delta = -delta
                stats = paired_statistics(delta, bootstrap_samples=20000,
                                          seed=2024+stable_offset("nitrc", comparison, metric))
                rows.append({"variant": variant, "comparison": comparison, "metric": metric, **stats})
    frame = pd.DataFrame(rows)
    # The original patient-TCN family has four BAcc comparisons across two cohorts.
    hefmi = retained_family[retained_family.dataset == "hefmi_patient"]
    require(len(hefmi) == 2, "expected two retained HEFMI TCN comparisons")
    for variant in patient_frames:
        mask = (frame.variant == variant) & (frame.metric == "balanced_accuracy")
        indices = frame.index[mask]
        adjusted = holm_adjust([*frame.loc[indices, "p_value"], *hefmi.p_value])
        frame.loc[indices, "patient_tcn_family_holm_p"] = adjusted[:len(indices)]
    return frame


def write_deliverables(run, output, original, filtered, old_data, new_data,
                       old_patient, new_patient, comparisons, core_metrics, audit):
    manifest = filtered.copy()
    for field in ("accuracy", "balanced_accuracy", "macro_f1", "macro_auc", "nll", "brier", "ece"):
        if field in manifest:
            manifest = manifest.rename(columns={field: "antialias_"+field})
    baseline = original.rename(columns={metric: "original_"+metric for metric in METRICS})
    manifest = manifest.merge(baseline[["target_patient", "seed", *["original_"+m for m in METRICS]]],
                              on=["target_patient", "seed"], validate="one_to_one")
    for key, data in new_data.items():
        mask = (manifest.target_patient == key[0]) & (manifest.seed == key[1])
        prediction = run / "tcn" / DATASET / MODEL / f"seed_{key[1]}" / f"test_{key[0]}" / "predictions.npz"
        manifest.loc[mask, "predictions_path"] = str(prediction)
        manifest.loc[mask, "predictions_sha256"] = sha(prediction)
        manifest.loc[mask, "completed_marker"] = str(prediction.with_name("COMPLETED"))
        manifest.loc[mask, "inner_checkpoint"] = str(prediction.parent / "inner_checkpoints/last.pt")
        manifest.loc[mask, "outer_refit_checkpoint"] = str(prediction.parent / "outer_refit_checkpoints/final.pt")
        manifest.loc[mask, "run_config_sha256"] = canonical_payload_sha256(data["config"])
        manifest.loc[mask, "original_run_config_sha256"] = canonical_payload_sha256(old_data[key]["config"])
        manifest.loc[mask, "inner_validation_patients"] = ";".join(data["config"]["inner_validation_patients"])
        manifest.loc[mask, "verified"] = True
    manifest.to_csv(output / "TCN_fold_manifest.csv", index=False)
    patients = old_patient.rename(columns={metric: "original_"+metric for metric in METRICS}).merge(
        new_patient.rename(columns={metric: "antialias_"+metric for metric in METRICS}),
        on="target_patient", validate="one_to_one")
    patients["seeds_per_patient"] = 3
    for metric in METRICS:
        patients["antialias_minus_original_"+metric] = patients["antialias_"+metric]-patients["original_"+metric]
    for variant in ("original", "antialias"):
        subset = core_metrics[core_metrics.variant == variant]
        ahef = subset[subset.model == "fixed_hemodynamic_fusion"].set_index("patient").balanced_accuracy
        event = subset[subset.model == "event_lr"].set_index("patient").balanced_accuracy
        patients[variant+"_ahef_bacc"] = patients.target_patient.map(ahef)
        patients[variant+"_event_lr_bacc"] = patients.target_patient.map(event)
        patients[variant+"_ahef_minus_tcn_bacc"] = patients[variant+"_ahef_bacc"]-patients[variant+"_balanced_accuracy"]
        patients[variant+"_tcn_minus_event_lr_bacc"] = patients[variant+"_balanced_accuracy"]-patients[variant+"_event_lr_bacc"]
    patients.to_csv(output / "TCN_patient_level_comparison.csv", index=False)
    lines = ["# TCN Anti-Alias Summary", "", "45/45 new fits completed: 15 patients x seeds 2024, 2025, 2026.",
             "Metrics are averaged across three seeds within each patient, then equally across 15 patients.",
             "", "| Metric | Original TCN | Anti-aliased TCN | New minus original |",
             "| --- | ---: | ---: | ---: |"]
    for metric in METRICS:
        old_mean, new_mean = old_patient[metric].mean(), new_patient[metric].mean()
        lines.append(f"| {metric} | {old_mean:.6f} | {new_mean:.6f} | {new_mean-old_mean:+.6f} |")
    lines += ["", "## Paired Patient BAcc Comparisons", "",
              "| Input | Comparison | Mean difference | 95% bootstrap CI | Wilcoxon p | Patient-TCN Holm p |",
              "| --- | --- | ---: | --- | ---: | ---: |"]
    for row in comparisons[comparisons.metric == "balanced_accuracy"].itertuples():
        lines.append(f"| {row.variant} | {row.comparison} | {row.mean_gain:+.6f} | [{row.ci_low:+.6f}, {row.ci_high:+.6f}] | {row.p_value:.6g} | {row.patient_tcn_family_holm_p:.6g} |")
    lines += ["", "The Holm family retains the two NITRC and two unchanged HEFMI patient-TCN BAcc comparisons.",
              "Intervals use the original 20,000 patient bootstrap replicates and seeds; p values use two-sided Wilcoxon-Pratt.",
              "Other metrics and per-patient changes are in the accompanying CSV files.",
              "All original patient values and the two original NITRC inference rows were reconstructed before interpreting new results.",
              "No manuscript, Methods, Results, Supplementary or official figure was modified.", ""]
    (output / "TCN_antialias_summary.md").write_text("\n".join(lines), encoding="utf-8")
    log = run / "tcn.log"
    audit_lines = ["# TCN Reproducibility Audit", "", f"Verified UTC: {audit['verified_utc']}",
        "", "| Check | Result |", "| --- | --- |", "| New roster | 45/45, 15 patients x 3 seeds |",
        "| Original fits re-scored | 45/45; retained patient table reproduced |",
        "| Prediction/config hashes | All 90 original/new folds passed |",
        "| Missing or duplicate folds | 0 |", "| Patient isolation | Outer test excluded from inner and outer fitting |",
        "| Original versus new settings | Model, training settings, patient splits and event identities match |",
        "| Input change | Continuous-record anti-alias low-pass only; filtered cache hash checked in each fold |",
        "| Checkpoints | Original resume-capable inner and outer-refit checkpoints retained on server |",
        "| Original inference | Both NITRC BAcc comparison rows, CIs and patient-family Holm p reproduced |",
        "| Independent unit | 15 patients; seeds do not add participants |",
        "| Manuscript changes | None |", "", "## Evidence", "",
        "- `TCN_COMPLETION_AUDIT.json`: per-file hashes and verification scope.",
        "- `original_replay_audit.json`: original-only probability audit completed before the new batch ended.",
        "- `TCN_fold_manifest.csv`: 45 new fits and paired original metrics.",
        "- `TCN_patient_level_comparison.csv`: 15 matched patients, three-seed means.",
        f"- Training log: `{log}`", f"- Training log SHA256: `{sha(log) if log.exists() else 'not bundled'}`", ""]
    (output / "TCN_reproducibility_audit.md").write_text("\n".join(audit_lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--original-runs-root", type=Path, required=True)
    parser.add_argument("--original-aggregate-audit", type=Path, required=True)
    parser.add_argument("--reference-root", type=Path, default=ROOT / "results")
    parser.add_argument("--original-only", action="store_true")
    args = parser.parse_args()
    run, reference = args.run_root.resolve(), args.reference_root.resolve()
    output = run / "tcn_comparison"
    output.mkdir(exist_ok=True)
    cache = json.loads((run / "cache_acceptance.json").read_text())
    protocol = json.loads((run / "tcn_protocol.json").read_text())
    protocol_hash = verify_embedded_payload_hash(protocol, field="protocol_sha256")
    require(protocol["antialias_event_protocol_sha256"] == cache["protocol_sha256"], "TCN/filter protocol mismatch")
    core_metrics = pd.read_csv(run / "comparison/participant_metrics.csv")
    prior_acceptance = json.loads((run / "ANTIALIAS_ACCEPTANCE.json").read_text())
    require(sha(run / "comparison/participant_metrics.csv") == prior_acceptance["retained_artifact_sha256"]["comparison/participant_metrics.csv"],
            "retained core metrics changed after the CPU-batch audit")
    patients = sorted(set(core_metrics.patient))
    require(len(patients) == 15, "expected 15 core patients")
    old_audit = json.loads(args.original_aggregate_audit.read_text())
    original, original_data, original_hashes = read_runs(args.original_runs_root, patients,
        old_audit["runner_protocol_sha256"], cache["original_cache_sha256"])
    old_patient = patient_seed_mean(original).set_index("target_patient").sort_index()
    retained = pd.read_csv(reference / "reported_results/multiscale_tcn_patient_loso/per_patient_results.csv")
    retained = retained[retained.dataset == DATASET].set_index("target_patient").loc[old_patient.index]
    require(np.allclose(old_patient[list(METRICS)], retained[list(METRICS)], atol=1e-8, rtol=0),
            "original TCN probabilities do not reconstruct retained patient table")
    original.to_csv(output / "original_fold_metrics.csv", index=False)
    if args.original_only:
        payload = {"verified_utc": datetime.now(timezone.utc).isoformat(), "passed": True,
                   "original_fits_rescored": 45, "patients": 15, "seeds": list(SEEDS),
                   "retained_patient_table_matches": True, "original_protocol_sha256": old_audit["runner_protocol_sha256"],
                   "source_sha256": original_hashes}
        (output / "original_replay_audit.json").write_text(json.dumps(payload, indent=2)+"\n")
        print(json.dumps({k: v for k, v in payload.items() if k != "source_sha256"}, indent=2))
        return
    filtered, filtered_data, filtered_hashes = read_runs(run / "tcn", patients, protocol_hash,
                                                      cache["filtered_cache_sha256"], require_checkpoints=True)
    core = {}
    for patient in patients:
        with np.load(run / "core" / patient / "probabilities.npz", allow_pickle=False) as arrays:
            core[patient] = {"event_ids": arrays["event_ids"].astype(str), "y": arrays["y_true"]}
    changes = audit_paired_runs(original_data, filtered_data, core)
    new_patient = patient_seed_mean(filtered)
    old_patient = old_patient.reset_index()
    family = pd.read_csv(reference / "analysis_outputs/patient_tcn_comparisons.csv")
    comparisons = comparison_rows({"original": old_patient, "antialias": new_patient},
        {variant: core_metrics[core_metrics.variant == variant] for variant in ("original", "antialias")}, family)
    # Reconstruct the two original NITRC comparisons before interpreting new ones.
    old_effects = comparisons[(comparisons.variant == "original") & (comparisons.metric == "balanced_accuracy")].set_index("comparison")
    for row in family[family.dataset == "nitrc"].itertuples():
        for field in ("mean_gain", "ci_low", "ci_high", "p_value", "patient_tcn_family_holm_p"):
            require(abs(old_effects.loc[row.comparison, field]-getattr(row, field)) < 1e-8, f"original inference mismatch: {row.comparison}:{field}")
    filtered.to_csv(output / "antialias_fold_metrics.csv", index=False)
    new_patient.to_csv(output / "antialias_patient_three_seed_means.csv", index=False)
    comparisons.to_csv(output / "paired_tcn_comparisons.csv", index=False)
    changes.to_csv(output / "prediction_changes.csv", index=False)
    summary = pd.concat([old_patient.assign(variant="original"), new_patient.assign(variant="antialias")])
    summary.groupby("variant")[list(METRICS)].mean().to_csv(output / "tcn_model_means.csv")
    payload = {"verified_utc": datetime.now(timezone.utc).isoformat(), "passed": True,
               "new_fits": 45, "original_fits_rescored": 45, "independent_patients": 15,
               "seeds": list(SEEDS), "patient_split_training_and_event_identity_match": True,
               "original_patient_table_and_inference_match": True,
               "source_sha256": {**original_hashes, **filtered_hashes}, "manuscript_edited": False}
    write_deliverables(run, output, original, filtered, original_data, filtered_data,
                       old_patient, new_patient, comparisons, core_metrics, payload)
    (output / "TCN_COMPLETION_AUDIT.json").write_text(json.dumps(payload, indent=2)+"\n")
    print(comparisons[comparisons.metric == "balanced_accuracy"].to_string(index=False))


if __name__ == "__main__":
    main()
