#!/usr/bin/env python3
"""Compare anti-aliased core probabilities with retained original predictions."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.ahef.statistical_analysis import paired_statistics, holm_adjust
from scripts.manuscript.generate_manuscript_tables import COMPARISONS, METRICS, HIGHER_IS_BETTER, stable_offset
from scripts.manuscript.run_ahef_loso import metric_record
from scripts.ahef.compile_supplementary_analyses import (
    load_payloads, flatten, summarize_models, summarize_permutations,
)


def paired(values, comparison, metric):
    return paired_statistics(np.asarray(values), bootstrap_samples=20000,
                             seed=2024+stable_offset("nitrc", comparison, metric))


def collect(folder, variant):
    rows, decisions, predictions = [], [], {}
    paths = sorted(folder.glob("*/probabilities.npz"))
    if len(paths) != 15:
        raise ValueError(f"expected 15 completed core folds, found {len(paths)}: {folder}")
    for path in paths:
        data = np.load(path, allow_pickle=False)
        patient = str(data["patient_ids"][0])
        labels, y = tuple(data["classes"].tolist()), data["y_true"]
        for key in data.files:
            if not key.endswith("__probabilities"):
                continue
            model = key.removesuffix("__probabilities")
            p = data[key].astype(float)
            metrics = metric_record(y, p, labels=labels)
            rows.append({"variant": variant, "patient": patient, "model": model, **metrics})
            p = p / p.sum(axis=1, keepdims=True)
            mi = np.isin(y, [2, 3])
            right = p[mi, labels.index(3)]
            denom = p[mi, labels.index(2)]+right
            cond = np.divide(right, denom, out=np.full_like(right, 0.5), where=denom>1e-12)
            decisions.append({"variant": variant, "patient": patient, "model": model,
                              "task_detection_auc": roc_auc_score(mi, p[:, labels.index(2)]+p[:, labels.index(3)]),
                              "hand_discrimination_auc": roc_auc_score(y[mi]==3, cond)})
            predictions[(patient, model)] = (data["event_ids"].astype(str), y, p)
    return pd.DataFrame(rows), pd.DataFrame(decisions), predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--original-root", type=Path, required=True)
    parser.add_argument("--retained-analysis", type=Path, required=True)
    args = parser.parse_args()
    output = args.run_root / "comparison"
    output.mkdir(exist_ok=True)
    new, new_decisions, predictions = collect(args.run_root / "core", "antialias")
    old, old_decisions, original_predictions = collect(args.original_root, "original")
    shared = sorted(set(new.model) & set(old.model))
    old = old[old.model.isin(shared)]
    rows = []
    for frame, variant in ((old, "original"), (new, "antialias")):
        for family, comparison, model, reference in COMPARISONS:
            if family != "mechanism":
                continue
            for metric in METRICS:
                pair = frame.pivot(index="patient", columns="model", values=metric)
                delta = (pair[model]-pair[reference]).to_numpy()
                if metric not in HIGHER_IS_BETTER:
                    delta = -delta
                rows.append({"variant": variant, "family": family, "comparison": comparison,
                             "metric": metric, **paired(delta, comparison, metric)})
    effects = pd.DataFrame(rows)
    effects["holm_p"] = np.nan
    for _, indices in effects.groupby(["variant", "family", "metric"]).groups.items():
        effects.loc[indices, "holm_p"] = holm_adjust(effects.loc[indices, "p_value"].to_numpy())
    retained = pd.read_csv(args.retained_analysis / "primary_patient_comparisons.csv")
    hefmi_p = float(retained.loc[retained.dataset == "hefmi_patient", "p_value"].iloc[0])
    for variant in ("original", "antialias"):
        mask = ((effects.variant == variant) & (effects.comparison == "fixed_vs_event_lr")
                & (effects.metric == "balanced_accuracy"))
        p = float(effects.loc[mask, "p_value"].iloc[0])
        effects.loc[mask, "two_patient_family_holm_p"] = holm_adjust([p, hefmi_p])[0]
    effects.to_csv(output / "paired_effects.csv", index=False)
    pd.concat([old, new]).to_csv(output / "participant_metrics.csv", index=False)
    pd.concat([old_decisions[old_decisions.model.isin(shared)], new_decisions]).to_csv(output / "decision_auc.csv", index=False)
    decision_effects = []
    for frame, variant in ((old_decisions, "original"), (new_decisions, "antialias")):
        for endpoint in ("task_detection_auc", "hand_discrimination_auc"):
            pair = frame.pivot(index="patient", columns="model", values=endpoint)
            delta = pair.fixed_hemodynamic_fusion-pair.temporal_permutation_fusion
            decision_effects.append({"variant": variant, "endpoint": endpoint,
                                     "contrast": "fixed_vs_temporal_permutation_fusion",
                                     **paired(delta, "fixed_vs_temporal_permutation_fusion", endpoint)})
    pd.DataFrame(decision_effects).to_csv(output / "decision_auc_effects.csv", index=False)
    changed = []
    for (patient, model), (event_ids, y, p) in predictions.items():
        old_ids, old_y, old_p = original_predictions[(patient, model)]
        index = {key: i for i, key in enumerate(old_ids)}
        if set(index) != set(event_ids):
            raise ValueError("probability event IDs changed")
        order = [index[key] for key in event_ids]
        if not np.array_equal(y, old_y[order]):
            raise ValueError("probability labels changed")
        old_p = old_p[order]
        changed.append({"patient": patient, "model": model, "events": len(y),
                        "changed_predictions": int(np.sum(p.argmax(1) != old_p.argmax(1))),
                        "mean_absolute_probability_change": float(np.abs(p-old_p).mean())})
    pd.DataFrame(changed).to_csv(output / "prediction_changes.csv", index=False)
    summary = pd.concat([old, new]).groupby(["variant", "model"])[list(METRICS)].mean()
    summary.to_csv(output / "model_means.csv")
    sensitivity_root = args.run_root / "sensitivity"
    if sensitivity_root.exists():
        payloads = load_payloads(sensitivity_root)
        if len(payloads) != 15 or any(len(row["permutation_robustness"]) != 50 for row in payloads):
            raise ValueError("sensitivity compilation requires all 15 folds and 50 mappings each")
        core_bacc = new[new.model == "fixed_hemodynamic_fusion"].set_index("patient").balanced_accuracy
        if {row["test_subject"] for row in payloads} != set(core_bacc.index):
            raise ValueError("sensitivity and core patient sets differ")
        for payload in payloads:
            if sorted(row["permutation_seed"] for row in payload["permutation_robustness"]) != list(range(7000, 7050)):
                raise ValueError("permutation seed roster differs")
            seed_row = [row for row in payload["seed_robustness"] if row["seed"] == 2024 and row["model"] == "ahef"]
            if len(seed_row) != 1 or abs(seed_row[0]["balanced_accuracy"]-core_bacc[payload["test_subject"]]) > 1e-12:
                raise ValueError("independent core and sensitivity runners disagree on reference AHEF BAcc")
        for key, groups in (("seed_robustness", ["dataset", "seed", "model"]),
                            ("representation_ablations", ["dataset", "variant", "model"]),
                            ("class_balance_sensitivity", ["dataset", "model"])):
            flattened = flatten(payloads, key)
            pd.DataFrame(flattened).to_csv(output / (key+"_participant.csv"), index=False)
            summarize_models(flattened, groups).to_csv(output / (key+"_summary.csv"), index=False)
        mappings = flatten(payloads, "permutation_robustness")
        pd.DataFrame(mappings).to_csv(output / "permutation_robustness_participant.csv", index=False)
        summarize_permutations(mappings).to_csv(output / "permutation_distribution_summary.csv", index=False)
    print(effects[(effects.variant == "antialias") & (effects.metric == "balanced_accuracy")].to_string(index=False))
    print(pd.DataFrame(decision_effects).to_string(index=False))


if __name__ == "__main__":
    main()
