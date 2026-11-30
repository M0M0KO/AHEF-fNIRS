#!/usr/bin/env python3
"""Aggregate AHEF folds and compute patient-level statistics."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.ahef.statistical_analysis import holm_adjust  # noqa: E402
from scripts.ahef.summarize_mechanism_controls import (  # noqa: E402
    METRICS,
    build_main_table,
    build_paired_contrasts,
)
from scripts.manuscript.run_ahef_loso import file_sha256, metric_record  # noqa: E402
from src.data.hemobasis_dataset import verify_embedded_payload_hash  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs-root", type=Path, default=PROJECT_ROOT / "outputs/ahef_patient_loso"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs/reports/ahef_patient_loso",
    )
    parser.add_argument(
        "--protocol-manifest",
        type=Path,
        default=PROJECT_ROOT / "configs/ahef_loso_protocol.json",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest = json.loads(args.protocol_manifest.resolve().read_text(encoding="utf-8"))
    protocol_sha256 = verify_embedded_payload_hash(manifest, field="protocol_sha256")
    frame, failures = collect_rows(
        args.runs_root.resolve(), manifest=manifest, protocol_sha256=protocol_sha256
    )
    completeness = completeness_audit(frame, manifest=manifest)
    failures.extend(completeness["failures"])
    main_table = build_main_table(frame)
    paired = build_paired_contrasts(
        frame,
        bootstrap_samples=int(manifest["analysis"]["bootstrap_replicates"]),
        seed=int(manifest["analysis"]["bootstrap_seed"]),
    )
    patient_primary = patient_primary_family(paired)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / "per_patient_model_metrics.csv", index=False)
    main_table.to_csv(output / "main_results_table.csv", index=False)
    paired.to_csv(output / "paired_contrasts.csv", index=False)
    patient_primary.to_csv(output / "primary_patient_comparisons.csv", index=False)
    payload = {
        "protocol": "ahef_patient_loso_aggregate_1",
        "protocol_sha256": protocol_sha256,
        "folds": int(frame[["dataset", "test_subject"]].drop_duplicates().shape[0]),
        "model_rows": int(frame.shape[0]),
        "completeness": completeness,
        "probability_validation_failures": sorted(set(str(value) for value in failures)),
        "passed": bool(not failures and completeness["passed"]),
    }
    (output / "aggregate_validation.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (output / "report.md").write_text(
        render_report(payload, main_table, patient_primary), encoding="utf-8"
    )
    print(
        f"AHEF aggregate: folds={payload['folds']} rows={payload['model_rows']} "
        f"failures={len(failures)}"
    )
    return 0 if payload["passed"] else 1


def collect_rows(
    runs_root: Path, *, manifest: dict[str, Any], protocol_sha256: str
) -> tuple[pd.DataFrame, list[str]]:
    rows = []
    failures = []
    model_order = list(manifest["models"])
    for metrics_path in sorted(runs_root.glob("*/test_*/metrics.json")):
        result = json.loads(metrics_path.read_text(encoding="utf-8"))
        key = (str(result.get("dataset")), str(result.get("target_patient")))
        if result.get("protocol_sha256") != protocol_sha256:
            failures.append(f"protocol_hash:{key}")
            continue
        if list(result.get("models", {})) != model_order:
            failures.append(f"model_contract:{key}")
            continue
        prediction_path = metrics_path.with_name("probabilities.npz")
        if not prediction_path.is_file() or file_sha256(prediction_path) != result["artifacts"]["probabilities_sha256"]:
            failures.append(f"prediction_hash:{key}")
            continue
        with np.load(prediction_path, allow_pickle=False) as arrays:
            y_true = arrays["y_true"].astype(np.int64)
            classes = tuple(int(value) for value in arrays["classes"].tolist())
            event_ids = arrays["event_ids"].astype(str)
            patient_ids = arrays["patient_ids"].astype(str)
            if len(set(event_ids.tolist())) != event_ids.size:
                failures.append(f"duplicate_events:{key}")
            if set(patient_ids.tolist()) != {key[1]}:
                failures.append(f"patient_identity:{key}")
            for model in model_order:
                probability = arrays[f"{model}__probabilities"].astype(np.float64)
                measured = metric_record(y_true, probability, labels=classes)
                recorded = result["models"][model]
                for metric in ("accuracy", "balanced_accuracy", "macro_f1", "macro_auc", "nll", "brier", "ece"):
                    if not np.isclose(float(measured[metric]), float(recorded[metric]), atol=1e-8):
                        failures.append(f"metric_mismatch:{key}:{model}:{metric}")
                rows.append(
                    {
                        "dataset": key[0],
                        "test_subject": key[1],
                        "model": model,
                        "event_count": int(y_true.size),
                        "class_count": len(classes),
                        **{metric: measured[metric] for metric in METRICS},
                        "predicted_class_count": measured["predicted_class_count"],
                        "top_predicted_fraction": measured["top_predicted_fraction"],
                        "collapsed": measured["collapsed"],
                        "result_json": metrics_path.as_posix(),
                        "probability_artifact": prediction_path.as_posix(),
                    }
                )
    return pd.DataFrame(rows), failures


def completeness_audit(frame: pd.DataFrame, *, manifest: dict[str, Any]) -> dict[str, Any]:
    identity_path = PROJECT_ROOT / manifest["source_contract"]["identity_reference"]["path"]
    identity = json.loads(identity_path.read_text(encoding="utf-8"))
    expected_folds = set()
    for dataset in manifest["source_contract"]["datasets"]:
        for patient in identity["datasets"]["identity_sources"][dataset]["patient_ids"]:
            expected_folds.add((dataset, str(patient)))
    observed_folds = set(
        frame[["dataset", "test_subject"]].drop_duplicates().itertuples(index=False, name=None)
    ) if not frame.empty else set()
    missing = sorted(expected_folds - observed_folds)
    unexpected = sorted(observed_folds - expected_folds)
    duplicates = int(frame.duplicated(["dataset", "test_subject", "model"]).sum()) if not frame.empty else 0
    expected_rows = len(expected_folds) * len(manifest["models"])
    failures = []
    if missing:
        failures.append(f"missing_folds:{len(missing)}")
    if unexpected:
        failures.append(f"unexpected_folds:{len(unexpected)}")
    if frame.shape[0] != expected_rows:
        failures.append(f"model_rows:{frame.shape[0]}!={expected_rows}")
    if duplicates:
        failures.append(f"duplicate_rows:{duplicates}")
    return {
        "expected_folds": len(expected_folds),
        "observed_folds": len(observed_folds),
        "expected_model_rows": expected_rows,
        "observed_model_rows": int(frame.shape[0]),
        "missing_folds": [list(value) for value in missing],
        "unexpected_folds": [list(value) for value in unexpected],
        "collapsed_model_rows": int(frame["collapsed"].sum()) if not frame.empty else 0,
        "failures": failures,
        "passed": not failures,
    }


def patient_primary_family(paired: pd.DataFrame) -> pd.DataFrame:
    selected = paired[
        (paired["family"] == "mechanism")
        & (paired["comparison"] == "fixed_vs_event_lr")
        & (paired["metric"] == "balanced_accuracy")
    ].copy()
    selected["patient_family_holm_p"] = holm_adjust(selected["p_value"].to_numpy(float))
    return selected.reset_index(drop=True)


def render_report(payload: dict[str, Any], main_table: pd.DataFrame, primary: pd.DataFrame) -> str:
    selected = main_table[main_table["model"].isin(["event_lr", "hemodynamic_branch", "fixed_hemodynamic_fusion"])]
    return "\n".join(
        [
            "# AHEF Patient-Level Result Summary",
            "",
            f"- Folds: `{payload['folds']}`",
            f"- Model rows: `{payload['model_rows']}`",
            f"- Completeness: `{payload['completeness']['passed']}`",
            f"- Probability validation failures: `{len(payload['probability_validation_failures'])}`",
            "- HEFMI patient identities follow the source session metadata.",
            "",
            "## Core model means",
            "",
            markdown_table(selected),
            "",
            "## Two-patient-cohort primary family",
            "",
            markdown_table(primary),
            "",
        ]
    )


def markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "No rows."
    columns = list(frame.columns)
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
    for row in frame.itertuples(index=False, name=None):
        values = [f"{float(value):.6f}" if isinstance(value, (float, np.floating)) else str(value) for value in row]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
