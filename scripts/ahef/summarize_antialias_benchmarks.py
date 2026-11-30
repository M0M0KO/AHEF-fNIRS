#!/usr/bin/env python3
"""Verify the missing fits and compute the manuscript's eight-contrast family."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.ahef.run_antialias_benchmarks import MODELS, model_settings, validate_saved
from scripts.ahef.run_antialias_sensitivity import file_hash, write_json
from scripts.ahef.statistical_analysis import holm_adjust, paired_statistics
from scripts.manuscript.generate_manuscript_tables import (
    COMPARISONS, TCN_COMPARISONS, METRICS, HIGHER_IS_BETTER, stable_offset,
)
from scripts.manuscript.run_ahef_loso import metric_record


def benchmark_statistics(frame):
    comparisons = [row for row in COMPARISONS if row[0] == "benchmark"] + list(TCN_COMPARISONS)
    assert len(comparisons) == 8
    rows = []
    for family, comparison, model, reference in comparisons:
        for metric in METRICS:
            pair = frame[frame.model.isin([model, reference])].pivot(index="patient", columns="model", values=metric)
            assert len(pair) == 15 and not pair.isna().any().any()
            delta = (pair[model]-pair[reference]).to_numpy()
            if metric not in HIGHER_IS_BETTER:
                delta = -delta
            stats = paired_statistics(delta, bootstrap_samples=20000,
                                      seed=2024+stable_offset("nitrc", comparison, metric))
            rows.append({"variant": "antialias", "dataset": "nitrc", "family": family,
                         "comparison": comparison, "model": model, "reference": reference,
                         "metric": metric, **stats})
    result = pd.DataFrame(rows)
    for _, indices in result.groupby("metric").groups.items():
        assert len(indices) == 8
        result.loc[indices, "holm_p"] = holm_adjust(result.loc[indices, "p_value"].to_numpy())
        result.loc[indices, "holm_rank"] = result.loc[indices, "p_value"].rank(method="first").astype(int)
        result.loc[indices, "family_size"] = 8
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    args = parser.parse_args()
    run = args.run_root.resolve()
    output = run / "benchmark_comparison"
    output.mkdir(exist_ok=True)
    acceptance = json.loads((run / "cache_acceptance.json").read_text())
    patients = sorted(path.name for path in (run / "core").iterdir() if (path / "COMPLETED").exists())
    assert len(patients) == 15
    rows, roster, hashes = [], [], {}
    identities = {}
    for patient in patients:
        path = run / "core" / patient / "probabilities.npz"
        hashes[str(path)] = file_hash(path)
        with np.load(path, allow_pickle=False) as data:
            ids, y, labels = data["event_ids"].astype(str), data["y_true"], tuple(data["classes"].tolist())
            identities[patient] = (ids, y, labels)
            assert set(data["patient_ids"].astype(str)) == {patient}
            for key in data.files:
                if key.endswith("__probabilities"):
                    metrics = metric_record(y, data[key].astype(float), labels=labels)
                    rows.append({"patient": patient, "model": key.removesuffix("__probabilities"), **metrics})
    for model in MODELS:
        folders = sorted((run / "benchmarks" / model).glob("*/COMPLETED"))
        assert len(folders) == 15 and sorted(path.parent.name for path in folders) == patients
        for marker in folders:
            folder = marker.parent
            config, result, metrics = validate_saved(folder)
            patient = folder.name
            assert config["model"] == model and config["patient"] == patient
            assert config["cache_sha256"] == acceptance["filtered_cache_sha256"]
            assert config["settings"] == json.loads(json.dumps(model_settings(model)))
            assert config["train_patients"] == sorted(set(patients)-{patient})
            assert config["test_patients"] == [patient] and config["joint_dimension"] == 816
            with np.load(folder / "probabilities.npz", allow_pickle=False) as data:
                ids, y, labels = identities[patient]
                assert np.array_equal(data["event_ids"].astype(str), ids)
                assert np.array_equal(data["y_true"], y) and tuple(data["classes"].tolist()) == labels
            rows.append({"patient": patient, "model": model, **metrics})
            roster.append({"patient": patient, "model": model, "seed": 2024, "events": config["test_events"],
                           "wall_seconds": result["wall_seconds"], "cache_sha256": config["cache_sha256"],
                           "run_config_sha256": result["run_config_sha256"],
                           "predictions_sha256": result["predictions_sha256"], "verified": True})
            for name in ("run_config.json", "metrics.json", "probabilities.npz"):
                hashes[str(folder / name)] = file_hash(folder / name)
    assert len(roster) == 45
    tcn_rows = []
    for patient in patients:
        ids, y, labels = identities[patient]
        for seed in (2024, 2025, 2026):
            folder = run / "tcn/nitrc_stroke_nirs/flat_multiscale_tcn" / f"seed_{seed}" / f"test_{patient}"
            assert (folder / "COMPLETED").is_file()
            path = folder / "predictions.npz"
            result = json.loads((folder / "metrics.json").read_text())
            assert file_hash(path) == result["predictions_sha256"]
            hashes[str(path)] = file_hash(path)
            with np.load(path, allow_pickle=False) as data:
                assert np.array_equal(data["event_ids"].astype(str), ids) and np.array_equal(data["y_true"], y)
                assert tuple(data["classes"].tolist()) == labels
                metrics = metric_record(y, data["probabilities"].astype(float), labels=labels)
            tcn_rows.append({"patient": patient, "seed": seed, **metrics})
    assert len(tcn_rows) == 45
    tcn = pd.DataFrame(tcn_rows).groupby("patient", as_index=False)[list(METRICS)].mean()
    tcn["model"] = "multiscale_tcn"
    frame = pd.concat([pd.DataFrame(rows), tcn], ignore_index=True)
    assert not frame.duplicated(["patient", "model"]).any()
    contrasts = benchmark_statistics(frame)
    old = pd.read_csv(ROOT / "results/analysis_outputs/paired_model_comparisons.csv")
    old = old[(old.dataset == "nitrc") & (old.family == "benchmark")].copy()
    for _, indices in old.groupby("metric").groups.items():
        assert len(indices) == 8
        assert np.allclose(holm_adjust(old.loc[indices, "p_value"]), old.loc[indices, "holm_p"], atol=1e-12, rtol=0)
    old["variant"] = "original"
    before_after = pd.concat([old, contrasts], ignore_index=True)
    pd.DataFrame(roster).to_csv(output / "benchmark_fold_manifest.csv", index=False)
    frame.to_csv(output / "participant_metrics.csv", index=False)
    means = frame.groupby("model")[list(METRICS)].mean()
    means.to_csv(output / "model_means.csv")
    before_after.to_csv(output / "paired_benchmark_comparisons.csv", index=False)
    audit = {"verified_utc": datetime.now(timezone.utc).isoformat(), "passed": True,
             "benchmark_fits": 45, "models": list(MODELS), "patients": 15, "seed": 2024,
             "filtered_cache_sha256": acceptance["filtered_cache_sha256"],
             "original_comparisons_rechecked": len(old), "filtered_comparisons": len(contrasts),
             "family": "eight benchmark contrasts within NITRC and each metric",
             "metrics": list(METRICS), "tcn_folds_reused_and_rescored": 45,
             "missing_folds": 0, "duplicate_folds": 0, "manuscript_edited": False,
             "source_sha256": hashes}
    write_json(output / "BENCHMARK_COMPLETION_AUDIT.json", audit)
    bacc = contrasts[contrasts.metric == "balanced_accuracy"].sort_values("p_value")
    lines = ["# NITRC Antialias Benchmark Results", "",
             "15 patients x three fixed-feature benchmarks = 45 verified fits (seed 2024).",
             "The existing 45 TCN fits are reused; three seed metrics are averaged within each patient.",
             "All eight benchmark BAcc contrasts belong to one within-cohort family.", "",
             "| Model | Filtered mean BAcc |", "| --- | ---: |"]
    for model in ("event_lr", "fixed_hemodynamic_fusion", *MODELS, "multiscale_tcn"):
        lines.append(f"| {model} | {means.loc[model, 'balanced_accuracy']:.6f} |")
    lines += ["", "| Comparison | Mean BAcc gain | Unadjusted 95% bootstrap CI | Raw p | Eight-family Holm p |",
              "| --- | ---: | --- | ---: | ---: |"]
    for row in bacc.itertuples():
        lines.append(f"| {row.comparison} | {row.mean_gain:+.6f} | [{row.ci_low:+.6f}, {row.ci_high:+.6f}] | "
                     f"{row.p_value:.9g} | {row.holm_p:.9g} |")
    lines += ["", "Intervals use 20,000 equal-patient bootstrap replicates; raw p uses two-sided Wilcoxon-Pratt.",
              "The five metric families each contain eight comparisons; original settings and seeds are retained.",
              "No manuscript, Word, LaTeX, PDF or official figure was changed.", ""]
    (output / "BENCHMARK_ANTIALIAS_SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")
    print(bacc[["comparison", "mean_gain", "p_value", "holm_p"]].to_string(index=False))
    print(json.dumps({key: value for key, value in audit.items() if key != "source_sha256"}, indent=2))


if __name__ == "__main__":
    main()
