"""Independently rescore the public model probabilities, without training."""
from collections import Counter
import csv
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluation.probability_metrics import metrics_from_probabilities

FIELDS = dict(accuracy="accuracy", balanced_accuracy="balanced_accuracy",
              macro_f1="macro_f1", macro_auc="macro_ovr_auc",
              nll="negative_log_likelihood", brier="brier", ece="ece")


def check():
    seen, counts, failures = set(), Counter(), Counter()
    with (ROOT / "results/analysis_outputs/all_model_metrics.csv").open() as stream:
        for row in csv.DictReader(stream):
            key = row["dataset"], row["subject_id"], row["model"]
            if key in seen:
                raise ValueError("Duplicate participant-model row within cohort")
            seen.add(key)
            if not row["probability_artifact"]:
                counts["summary only"] += 1
                continue
            path = (ROOT / row["probability_artifact"]).resolve()
            if ROOT / "results" not in path.parents:
                raise ValueError("Invalid prediction path")
            with np.load(path, allow_pickle=False) as data:
                values = metrics_from_probabilities(data["y_true"],
                    data[row["model"] + "__probabilities"], classes=data["labels" if "labels" in data else "classes"])
            counts["rescored"] += 1
            if values["n_samples"] != float(row["event_count"]):
                raise ValueError("Event denominator changed")
            for field, metric in FIELDS.items():
                if not row[field] and values[metric] is None:
                    continue
                delta = abs(float(row[field]) - float(values[metric]))
                if not np.isfinite(delta) or delta > 1e-7:
                    failures[field] += 1
    print(dict(counts), dict(failures))
    if failures or counts != {"rescored": 820, "summary only": 86}:
        raise ValueError("Unexpected score differences or coverage")


if __name__ == "__main__":
    check()
