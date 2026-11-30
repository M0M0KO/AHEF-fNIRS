"""Score released filtered predictions and rebuild the benchmark family."""
from pathlib import Path
import argparse
import json
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.manuscript.run_ahef_loso import metric_record
from scripts.ahef.summarize_antialias_benchmarks import benchmark_statistics
from scripts.ahef.run_antialias_benchmarks import MODELS, validate_saved

METRICS = ["balanced_accuracy", "macro_auc", "nll", "brier", "ece"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=ROOT/"results/antialias_sensitivity_20261129")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    run, output = args.run_root.resolve(), args.output_dir.resolve()
    if output.is_relative_to(ROOT/"results") or output == run:
        parser.error("Choose a separate generated-output directory")
    output.mkdir(parents=True, exist_ok=True)
    rows, identities, seeds = [], {}, []
    for path in sorted((run/"core").glob("*/probabilities.npz")):
        patient = path.parent.name
        with np.load(path, allow_pickle=False) as data:
            ids = data["event_ids"].astype(str)
            y, labels = data["y_true"], tuple(data["classes"].tolist())
            assert set(data["patient_ids"].astype(str)) == {patient}
            identities[patient] = (ids.copy(), y.copy(), labels)
            for name in data.files:
                if name.endswith("__probabilities"):
                    rows.append({"patient":patient,"model":name.removesuffix("__probabilities"),
                                 **metric_record(y,data[name].astype(float),labels=labels)})
    assert len(identities) == 15
    for model in MODELS:
        paths = sorted((run/"benchmarks"/model).glob("*/probabilities.npz"))
        assert len(paths) == 15
        for path in paths:
            config, result, metrics = validate_saved(path.parent)
            patient = path.parent.name
            with np.load(path,allow_pickle=False) as data:
                ids, y, labels = identities[patient]
                assert np.array_equal(ids,data["event_ids"].astype(str))
                assert np.array_equal(y,data["y_true"])
                assert tuple(data["classes"].tolist()) == labels
            rows.append({"patient":patient,"model":model,**metrics})
    paths = sorted((run/"tcn/nitrc_stroke_nirs/flat_multiscale_tcn").glob("seed_*/test_*/predictions.npz"))
    assert len(paths) == 45
    seen = set()
    for path in paths:
        patient = path.parent.name.removeprefix("test_")
        seed = int(path.parent.parent.name.removeprefix("seed_"))
        assert (patient,seed) not in seen
        seen.add((patient,seed))
        with np.load(path,allow_pickle=False) as data:
            ids, y, labels = identities[patient]
            assert set(data["patient_ids"].astype(str)) == {patient}
            assert np.array_equal(ids,data["event_ids"].astype(str))
            assert np.array_equal(y,data["y_true"])
            assert tuple(data["classes"].tolist()) == labels
            seeds.append({"patient":patient,"seed":seed,**metric_record(y,data["probabilities"].astype(float),labels=labels)})
    assert seen == {(p,s) for p in identities for s in (2024,2025,2026)}
    seed_frame = pd.DataFrame(seeds)
    for patient, group in seed_frame.groupby("patient",sort=True):
        rows.append({"patient":patient,"model":"multiscale_tcn",**group[METRICS].mean().to_dict()})
    frame = pd.DataFrame(rows)
    reference = pd.read_csv(run/"benchmark_comparison/participant_metrics.csv")
    actual = frame.set_index(["patient","model"])[METRICS].sort_index()
    expected = reference.set_index(["patient","model"])[METRICS].sort_index()
    assert actual.index.equals(expected.index)
    max_metric_error = float(np.max(np.abs(actual.to_numpy()-expected.to_numpy())))
    assert max_metric_error < 1e-10, max_metric_error
    comparisons = benchmark_statistics(frame)
    retained = pd.read_csv(run/"benchmark_comparison/paired_benchmark_comparisons.csv")
    retained = retained[retained["variant"] == "antialias"]
    keys = ["comparison","metric"]
    columns = ["mean_gain","p_value","holm_p"]
    left = comparisons.set_index(keys)[columns].sort_index()
    right = retained.set_index(keys)[columns].sort_index()
    assert left.index.equals(right.index)
    max_stat_error = float(np.max(np.abs(left.to_numpy()-right.to_numpy())))
    assert max_stat_error < 1e-10, max_stat_error
    frame.to_csv(output/"participant_metrics.csv",index=False)
    seed_frame.to_csv(output/"tcn_seed_metrics.csv",index=False)
    comparisons.to_csv(output/"benchmark_comparisons.csv",index=False)
    frame.groupby("model",sort=True)[METRICS].mean().reset_index().to_csv(output/"model_means.csv",index=False)
    report = {"patients":15,"core_prediction_files":15,"benchmark_prediction_files":45,"tcn_prediction_files":45,
              "participant_model_rows":len(frame),"benchmark_comparisons":len(comparisons),
              "max_metric_error":max_metric_error,"max_statistical_error":max_stat_error,"status":"PASS"}
    (output/"prediction_check.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
