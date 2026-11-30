"""Summarize an outer-training class-prior probability baseline."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.probability_metrics import metrics_from_probabilities


MODEL_KEYS = {
    "class_prior": None,
    "event_lr": "event_lr__probabilities",
    "ahef": "fixed_hemodynamic_fusion__probabilities",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--robustness-root",
        type=Path,
        default=Path("results/patient_sensitivity/folds"),
    )
    parser.add_argument(
        "--probability-root",
        type=Path,
        default=Path("results/reported_results/patient_ahef_loso_runs"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/analysis_outputs"),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    patient_rows: list[dict[str, Any]] = []
    for dataset in ("nitrc_stroke_nirs", "hefmi_ich_patient"):
        result_paths = sorted((args.robustness_root / dataset).rglob("result.json"))
        if not result_paths:
            raise FileNotFoundError(f"no robustness results found for {dataset}")
        for result_path in result_paths:
            payload = json.loads(result_path.read_text(encoding="utf-8"))
            participant = str(payload["test_subject"])
            probability_path = (
                args.probability_root
                / dataset
                / f"test_{participant}"
                / "probabilities.npz"
            )
            if not probability_path.is_file():
                raise FileNotFoundError(probability_path)
            with np.load(probability_path) as archive:
                y_true = np.asarray(archive["y_true"], dtype=np.int64)
                classes = np.asarray(archive["classes"], dtype=np.int64)
                priors = np.asarray(payload["training_priors"], dtype=np.float64)
                if priors.shape != classes.shape or not np.isclose(priors.sum(), 1.0):
                    raise ValueError(f"invalid training priors in {result_path}")
                if int(payload["test_event_count"]) != y_true.size:
                    raise ValueError(f"test-event count mismatch in {result_path}")
                for model, probability_key in MODEL_KEYS.items():
                    probabilities = (
                        np.tile(priors, (y_true.size, 1))
                        if probability_key is None
                        else np.asarray(archive[probability_key], dtype=np.float64)
                    )
                    metrics = metrics_from_probabilities(
                        y_true,
                        probabilities,
                        classes=classes,
                    )
                    patient_rows.append(
                        {
                            "dataset": dataset,
                            "participant": participant,
                            "model": model,
                            "test_events": int(y_true.size),
                            "training_priors": json.dumps(priors.tolist()),
                            "balanced_accuracy": metrics["balanced_accuracy"],
                            "macro_auc": metrics["macro_ovr_auc"],
                            "nll": metrics["negative_log_likelihood"],
                            "brier": metrics["brier"],
                            "ece": metrics["ece"],
                        }
                    )

    summary_rows = summarize(patient_rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "outer_training_prior_patient_metrics.csv", patient_rows)
    write_csv(args.output_dir / "outer_training_prior_summary.csv", summary_rows)
    write_markdown(args.output_dir / "outer_training_prior_summary.md", summary_rows)
    return 0


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for dataset in sorted({str(row["dataset"]) for row in rows}):
        dataset_rows = [row for row in rows if row["dataset"] == dataset]
        by_model = {
            model: [row for row in dataset_rows if row["model"] == model]
            for model in MODEL_KEYS
        }
        prior_nll = float(np.mean([row["nll"] for row in by_model["class_prior"]]))
        prior_brier = float(np.mean([row["brier"] for row in by_model["class_prior"]]))
        for model, model_rows in by_model.items():
            nll = float(np.mean([row["nll"] for row in model_rows]))
            brier = float(np.mean([row["brier"] for row in model_rows]))
            output.append(
                {
                    "dataset": dataset,
                    "model": model,
                    "participants": len(model_rows),
                    "nll_mean": nll,
                    "brier_mean": brier,
                    "nll_skill_vs_prior": 1.0 - nll / prior_nll,
                    "brier_skill_vs_prior": 1.0 - brier / prior_brier,
                }
            )
    return output


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path: Path, rows: list[dict[str, Any]]) -> None:
    lines = [
        "# Outer-training class-prior probability baseline",
        "",
        "Each outer fold outputs the class proportions observed in its training participants for every test event. Metrics are calculated within the held-out participant and then averaged equally across participants.",
        "",
        "| Dataset | Model | Participants | NLL | Brier | NLL skill vs prior | Brier skill vs prior |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            "| {dataset} | {model} | {participants} | {nll_mean:.4f} | {brier_mean:.4f} | {nll_skill_vs_prior:+.4f} | {brier_skill_vs_prior:+.4f} |".format(
                **row
            )
        )
    lines.extend(
        [
            "",
            "Skill is defined as 1 - model score / class-prior score; positive values indicate improvement over the outer-training prior.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
