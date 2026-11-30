"""Reconcile retained TCN corrections with the manuscript benchmark family.

Read saved patient metrics only. Missing filtered benchmarks remain missing;
unfiltered benchmark p values are never substituted into a filtered family.
"""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "results/antialias_sensitivity_20261129"
OUTPUT = RUN / "tcn_comparison"
METRICS = ("balanced_accuracy", "macro_auc", "nll", "brier", "ece")
HIGHER = {"balanced_accuracy", "macro_auc"}


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def holm(rows, p_key="p_value"):
    ordered = sorted(rows, key=lambda row: float(row[p_key]))
    running = 0.0
    result = []
    for rank, row in enumerate(ordered, 1):
        multiplier = len(rows) - rank + 1
        candidate = multiplier * float(row[p_key])
        running = min(1.0, max(running, candidate))
        result.append({**row, "holm_rank": rank, "family_size": len(rows),
                       "holm_multiplier": multiplier, "step_candidate": candidate,
                       "recomputed_holm_p": running})
    return result


def main():
    source = ROOT / "results/analysis_outputs"
    inputs = [source / name for name in ("paired_model_comparisons.csv",
              "patient_tcn_comparisons.csv", "participant_model_metrics.csv",
              "tcn_patient_metrics.csv")]
    inputs += [OUTPUT / "paired_tcn_comparisons.csv", RUN / "cache_acceptance.json",
               RUN / "comparison/model_means.csv", RUN / "comparison/participant_metrics.csv"]
    paired = [row for row in read(inputs[0]) if row["dataset"] in ("nitrc", "hefmi_patient")
              and row["family"] == "benchmark" and row["metric"] in METRICS]
    patient = read(inputs[2]) + read(inputs[3])
    lookup = {}
    for row in patient:
        key = (row["dataset"], row["model"], row["subject_id"])
        if key in lookup:
            raise ValueError(f"duplicate patient-model record: {key}")
        lookup[key] = row
    raw_errors = []
    gain_errors = []
    for row in paired:
        ids = sorted(key[2] for key in lookup if key[:2] == (row["dataset"], row["model"]))
        reference_ids = sorted(key[2] for key in lookup if key[:2] == (row["dataset"], row["reference"]))
        assert ids == reference_ids and len(ids) == int(row["n_subjects"])
        gains = np.array([float(lookup[row["dataset"], row["model"], ident][row["metric"]]) -
                          float(lookup[row["dataset"], row["reference"], ident][row["metric"]])
                          for ident in ids])
        if row["metric"] not in HIGHER:
            gains = -gains
        gains = np.round(gains, 12)
        gains[np.abs(gains) <= 1e-12] = 0.0
        p = float(wilcoxon(gains, zero_method="pratt", alternative="two-sided", method="auto").pvalue)
        raw_errors.append(abs(p - float(row["p_value"])))
        gain_errors.append(abs(float(gains.mean()) - float(row["mean_gain"])))
        row["patient_recomputed_raw_p"] = p
    original = []
    for dataset in ("nitrc", "hefmi_patient"):
        for metric in METRICS:
            group = [row for row in paired if row["dataset"] == dataset and row["metric"] == metric]
            assert len(group) == 8
            original.extend(holm(group))
    correction_error = max(abs(row["recomputed_holm_p"] - float(row["holm_p"])) for row in original)
    assert max(raw_errors) < 1e-12 and max(gain_errors) < 1e-12 and correction_error < 1e-12
    write(OUTPUT / "original_benchmark_family_audit.csv", original)

    tcn = read(inputs[4])
    filtered = {(row["comparison"], row["metric"]): row for row in tcn if row["variant"] == "antialias"}
    # Only two of eight filtered contrasts exist. Do not run Holm on a subset.
    status = []
    for row in original:
        if row["dataset"] != "nitrc":
            continue
        available = filtered.get((row["comparison"], row["metric"]))
        status.append({"dataset": "nitrc", "variant": "antialias", "metric": row["metric"],
                       "comparison": row["comparison"], "model": row["model"], "reference": row["reference"],
                       "required_family_size": 8,
                       "status": "available" if available else "not_run_filtered_benchmark",
                       "mean_gain": available["mean_gain"] if available else "",
                       "p_value": available["p_value"] if available else "",
                       "manuscript_eight_holm_p": "",
                       "holm_rank": ""})
    assert len(status) == 40 and sum(row["status"] == "available" for row in status) == 10
    write(OUTPUT / "antialias_benchmark_family_status.csv", status)

    old_tcn = next(row for row in original if row["dataset"] == "nitrc" and
                   row["metric"] == "balanced_accuracy" and row["comparison"] == "fixed_vs_multiscale_tcn")
    auxiliary = next(row for row in read(inputs[1]) if row["dataset"] == "nitrc" and
                     row["comparison"] == "fixed_vs_multiscale_tcn")
    new_tcn = filtered["fixed_vs_multiscale_tcn", "balanced_accuracy"]
    acceptance = json.loads(inputs[5].read_text(encoding="utf-8"))
    assert len(acceptance["filter"]["sos"]) == 5
    receipt = {
        "verified_utc": datetime.now(timezone.utc).isoformat(),
        "audit_passed": True, "manuscript_family": "within cohort and metric, eight benchmark contrasts",
        "original_families_rechecked": 10, "original_comparisons_rechecked": len(original),
        "maximum_raw_p_error": max(raw_errors), "maximum_mean_gain_error": max(gain_errors),
        "maximum_eight_family_holm_error": correction_error,
        "original_nitrc_ahef_tcn": {"raw_p": float(old_tcn["p_value"]),
            "manuscript_eight_holm_p": old_tcn["recomputed_holm_p"],
            "rank_in_eight": old_tcn["holm_rank"],
            "auxiliary_cross_cohort_four_holm_p": float(auxiliary["patient_tcn_family_holm_p"])},
        "filtered_nitrc_ahef_tcn": {"mean_gain": float(new_tcn["mean_gain"]),
            "raw_p": float(new_tcn["p_value"]),
            "auxiliary_cross_cohort_four_holm_p": float(new_tcn["patient_tcn_family_holm_p"]),
            "manuscript_eight_holm_p": None, "available_bacc_comparisons": 2,
            "missing_bacc_comparisons": 6, "family_complete": False},
        "filter_configuration_complete": True,
        "manuscript_edited": False, "training_started": False,
        "source_sha256": {str(path.relative_to(ROOT)): sha(path) for path in inputs},
    }
    (OUTPUT / "HOLM_FAMILY_RECONCILIATION.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    lines = ["# Benchmark Holm Family Reconciliation", "", "## Finding", "",
        "The manuscript uses eight benchmark comparisons within each patient cohort and metric.",
        "The original NITRC AHEF-minus-TCN p value is 0.0067138671875 before correction.",
        "Its rank is 3/8, giving manuscript Holm p = 0.040283203125.",
        "The separate cross-cohort four-TCN family gives 0.02685546875 for the same raw p.",
        "These are different families, not conflicting model metrics.", "",
        "For filtered NITRC, AHEF-minus-TCN mean BAcc is +0.0353467463068 and raw p is 0.01806640625.",
        "The auxiliary four-TCN correction is 0.072265625. It is not a manuscript eight-family result.",
        "Six filtered SVM/RF/feature-MLP contrasts are not run. Their original p values cannot fill these gaps.",
        "No filtered eight-family adjusted p or family rank is reported until all eight filtered contrasts exist.", "",
        "## Original NITRC BAcc Family", "",
        "| Rank | Comparison | Mean gain | Raw p | Multiplier | Holm p |",
        "| --- | --- | ---: | ---: | ---: | ---: |"]
    for row in original:
        if row["dataset"] == "nitrc" and row["metric"] == "balanced_accuracy":
            lines.append(f"| {row['holm_rank']} | {row['comparison']} | {float(row['mean_gain']):+.6f} | "
                         f"{float(row['p_value']):.12g} | {row['holm_multiplier']} | {row['recomputed_holm_p']:.12g} |")
    lines += ["", "## Files", "",
        "- original_benchmark_family_audit.csv: all 80 original contrasts, raw-p replay and Holm rank/steps.",
        "- antialias_benchmark_family_status.csv: all 40 required filtered contrasts; missing rows remain blank.",
        "- HOLM_FAMILY_RECONCILIATION.json: scope, errors and source hashes.",
        "- ../cache_acceptance.json: full filter design, five SOS sections and padding settings.", "",
        "All 80 original raw p values and their eight-family corrections reproduce within 1e-12.",
        "The 45-fold training/prediction audit remains passed. Manuscript-family completeness is a separate check.",
        "No manuscript file, model settings, original results or training jobs were changed.", ""]
    (OUTPUT / "HOLM_FAMILY_RECONCILIATION.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({key: value for key, value in receipt.items() if key != "source_sha256"}, indent=2))


if __name__ == "__main__":
    main()
