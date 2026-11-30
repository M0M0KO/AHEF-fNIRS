#!/usr/bin/env python3
"""Audit nested-weight AHEF folds and compute patient-level statistics."""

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

from scripts.manuscript.run_corrected_ahef_loso import file_sha256, metric_record  # noqa: E402
from scripts.v3.analyze_fixed_fusion_paper import holm_adjust  # noqa: E402
from scripts.v3.summarize_mechanism_controls import (  # noqa: E402
    HIGHER_IS_BETTER,
    METRICS,
    paired_statistics_safe,
)
from src.data.hemobasis_dataset import verify_embedded_payload_hash  # noqa: E402


COMPARISONS = (
    (
        "weight_selection",
        "nested_vs_fixed",
        "nested_weight_ahef",
        "fixed_hemodynamic_fusion",
    ),
    ("weight_selection", "nested_vs_event_lr", "nested_weight_ahef", "event_lr"),
    ("reference", "fixed_vs_event_lr", "fixed_hemodynamic_fusion", "event_lr"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs-root", type=Path, default=PROJECT_ROOT / "outputs/nested_weight_ahef"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs/reports/nested_weight_ahef",
    )
    parser.add_argument(
        "--protocol-manifest",
        type=Path,
        default=PROJECT_ROOT / "docs/experiments/nested_weight_ahef_protocol_manifest.json",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest = json.loads(args.protocol_manifest.resolve().read_text(encoding="utf-8"))
    protocol_sha256 = verify_embedded_payload_hash(manifest, field="protocol_sha256")
    frame, weights, failures = collect_rows(
        args.runs_root.resolve(), manifest=manifest, protocol_sha256=protocol_sha256
    )
    completeness = completeness_audit(frame, manifest=manifest)
    failures.extend(completeness["failures"])
    main_table = build_main_table(frame, model_order=list(manifest["models"]))
    paired = build_paired_contrasts(
        frame,
        bootstrap_samples=int(manifest["analysis"]["bootstrap_replicates"]),
        seed=int(manifest["analysis"]["bootstrap_seed"]),
    )
    weight_summary = summarize_weights(weights, manifest=manifest)

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / "per_patient_model_metrics.csv", index=False)
    weights.to_csv(output / "per_patient_selected_weights.csv", index=False)
    weight_summary.to_csv(output / "selected_weight_summary.csv", index=False)
    main_table.to_csv(output / "main_results_table.csv", index=False)
    paired.to_csv(output / "paired_contrasts.csv", index=False)
    payload = {
        "protocol": "nested_weight_ahef_training_only_aggregate_1",
        "protocol_sha256": protocol_sha256,
        "folds": int(frame[["dataset", "test_subject"]].drop_duplicates().shape[0]),
        "model_rows": int(frame.shape[0]),
        "completeness": completeness,
        "audit_failures": sorted(set(str(value) for value in failures)),
        "post_hoc_sensitivity": True,
        "outer_test_weight_tuning": False,
        "passed": bool(not failures and completeness["passed"]),
    }
    (output / "aggregate_audit.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (output / "report.md").write_text(
        render_report(payload, main_table, weight_summary, paired), encoding="utf-8"
    )
    print(
        f"Nested-weight AHEF aggregate: folds={payload['folds']} "
        f"rows={payload['model_rows']} failures={len(payload['audit_failures'])}"
    )
    return 0 if payload["passed"] else 1


def collect_rows(
    runs_root: Path,
    *,
    manifest: dict[str, Any],
    protocol_sha256: str,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    rows: list[dict[str, Any]] = []
    weights: list[dict[str, Any]] = []
    failures: list[str] = []
    model_order = list(manifest["models"])
    grid = set(float(value) for value in manifest["selection"]["weight_grid"])
    for metrics_path in sorted(runs_root.glob("*/test_*/metrics.json")):
        result = json.loads(metrics_path.read_text(encoding="utf-8"))
        key = (str(result.get("dataset")), str(result.get("target_patient")))
        if result.get("protocol_sha256") != protocol_sha256 or result.get("mode") != "formal":
            failures.append(f"protocol_or_mode:{key}")
            continue
        if list(result.get("models", {})) != model_order:
            failures.append(f"model_contract:{key}")
            continue

        prediction_path = metrics_path.with_name("probabilities.npz")
        selection_path = metrics_path.with_name("weight_selection.json")
        if (
            not prediction_path.is_file()
            or file_sha256(prediction_path) != result["artifacts"]["probabilities_sha256"]
        ):
            failures.append(f"prediction_hash:{key}")
            continue
        if (
            not selection_path.is_file()
            or file_sha256(selection_path) != result["artifacts"]["weight_selection_sha256"]
        ):
            failures.append(f"selection_hash:{key}")
            continue

        selection = json.loads(selection_path.read_text(encoding="utf-8"))
        selected_weight = float(selection["selected_hemodynamic_weight"])
        expected_inner = int(manifest["source_contract"]["datasets"][key[0]]["patients"]) - 1
        inner_targets = [str(row["inner_target"]) for row in selection["inner_split_audit"]]
        if (
            selected_weight not in grid
            or not selection.get("leakage_audit_passed", False)
            or selection.get("outer_target") != key[1]
            or len(inner_targets) != expected_inner
            or key[1] in inner_targets
            or len(inner_targets) != len(set(inner_targets))
        ):
            failures.append(f"selection_contract:{key}")

        with np.load(prediction_path, allow_pickle=False) as arrays:
            y_true = arrays["y_true"].astype(np.int64)
            classes = tuple(int(value) for value in arrays["classes"].tolist())
            event_ids = arrays["event_ids"].astype(str)
            patient_ids = arrays["patient_ids"].astype(str)
            stored_weight = float(arrays["selected_hemodynamic_weight"].reshape(-1)[0])
            if not np.isclose(stored_weight, selected_weight, atol=1e-8):
                failures.append(f"stored_weight:{key}")
            if len(set(event_ids.tolist())) != event_ids.size:
                failures.append(f"duplicate_events:{key}")
            if set(patient_ids.tolist()) != {key[1]}:
                failures.append(f"patient_identity:{key}")
            for model in model_order:
                probabilities = arrays[f"{model}__probabilities"].astype(np.float64)
                measured = metric_record(y_true, probabilities, labels=classes)
                recorded = result["models"][model]
                for metric in (
                    "accuracy",
                    "balanced_accuracy",
                    "macro_f1",
                    "macro_auc",
                    "nll",
                    "brier",
                    "ece",
                ):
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
                        "accuracy": measured["accuracy"],
                        "macro_f1": measured["macro_f1"],
                        "collapsed": measured["collapsed"],
                        "result_json": metrics_path.as_posix(),
                        "probability_artifact": prediction_path.as_posix(),
                    }
                )

        selected_candidate = next(
            row
            for row in selection["candidates"]
            if np.isclose(float(row["hemodynamic_weight"]), selected_weight)
        )
        weights.append(
            {
                "dataset": key[0],
                "test_subject": key[1],
                "selected_hemodynamic_weight": selected_weight,
                "inner_patient_count": int(selection["inner_patient_count"]),
                "inner_selected_bacc": float(
                    selected_candidate["patient_equal_balanced_accuracy"]
                ),
                "inner_selected_nll": float(
                    selected_candidate["patient_equal_negative_log_likelihood"]
                ),
                "selection_artifact": selection_path.as_posix(),
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(weights), failures


def completeness_audit(frame: pd.DataFrame, *, manifest: dict[str, Any]) -> dict[str, Any]:
    identity_path = PROJECT_ROOT / manifest["source_contract"]["identity_reference"]["path"]
    identity = json.loads(identity_path.read_text(encoding="utf-8"))
    expected = {
        (dataset, str(patient))
        for dataset in manifest["source_contract"]["datasets"]
        for patient in identity["datasets"]["identity_sources"][dataset]["patient_ids"]
    }
    observed = (
        set(frame[["dataset", "test_subject"]].drop_duplicates().itertuples(index=False, name=None))
        if not frame.empty
        else set()
    )
    expected_rows = len(expected) * len(manifest["models"])
    failures = []
    if expected - observed:
        failures.append(f"missing_folds:{len(expected - observed)}")
    if observed - expected:
        failures.append(f"unexpected_folds:{len(observed - expected)}")
    if frame.shape[0] != expected_rows:
        failures.append(f"model_rows:{frame.shape[0]}!={expected_rows}")
    if not frame.empty and frame.duplicated(["dataset", "test_subject", "model"]).any():
        failures.append("duplicate_model_rows")
    return {
        "expected_folds": len(expected),
        "observed_folds": len(observed),
        "expected_model_rows": expected_rows,
        "observed_model_rows": int(frame.shape[0]),
        "missing_folds": [list(value) for value in sorted(expected - observed)],
        "unexpected_folds": [list(value) for value in sorted(observed - expected)],
        "failures": failures,
        "passed": not failures,
    }


def build_main_table(frame: pd.DataFrame, *, model_order: list[str]) -> pd.DataFrame:
    rows = []
    for (dataset, model), group in frame.groupby(["dataset", "model"], sort=False):
        row = {
            "dataset": dataset,
            "model": model,
            "n_subjects": int(group.shape[0]),
            "collapsed_folds": int(group["collapsed"].sum()),
        }
        for metric in ("accuracy", "balanced_accuracy", "macro_f1", *METRICS[1:]):
            values = group[metric].to_numpy(dtype=float)
            row[f"{metric}_mean"] = float(np.mean(values))
            row[f"{metric}_std"] = float(np.std(values, ddof=1)) if values.size > 1 else 0.0
        rows.append(row)
    result = pd.DataFrame(rows)
    order = {model: index for index, model in enumerate(model_order)}
    result["_model_order"] = result["model"].map(order)
    return (
        result.sort_values(["dataset", "_model_order"])
        .drop(columns="_model_order")
        .reset_index(drop=True)
    )


def build_paired_contrasts(
    frame: pd.DataFrame,
    *,
    bootstrap_samples: int,
    seed: int,
) -> pd.DataFrame:
    rows = []
    for dataset, dataset_frame in frame.groupby("dataset", sort=True):
        pivot = dataset_frame.pivot(index="test_subject", columns="model", values=list(METRICS))
        for family, comparison, model, reference in COMPARISONS:
            for metric in METRICS:
                model_values = pivot[(metric, model)].to_numpy(dtype=float)
                reference_values = pivot[(metric, reference)].to_numpy(dtype=float)
                gains = (
                    model_values - reference_values
                    if metric in HIGHER_IS_BETTER
                    else reference_values - model_values
                )
                stats = paired_statistics_safe(
                    gains,
                    bootstrap_samples=bootstrap_samples,
                    seed=seed + _stable_offset(dataset, comparison, metric),
                )
                rows.append(
                    {
                        "dataset": dataset,
                        "family": family,
                        "comparison": comparison,
                        "model": model,
                        "reference": reference,
                        "metric": metric,
                        "positive_means": "model_improves",
                        **stats,
                    }
                )
    result = pd.DataFrame(rows)
    result["within_dataset_holm_p"] = np.nan
    for _, indices in result.groupby(["dataset", "family", "metric"]).groups.items():
        index = list(indices)
        result.loc[index, "within_dataset_holm_p"] = holm_adjust(
            result.loc[index, "p_value"].to_numpy(dtype=float)
        )
    result["patient_cohort_holm_p"] = np.nan
    for _, indices in result.groupby(["family", "comparison", "metric"]).groups.items():
        index = list(indices)
        result.loc[index, "patient_cohort_holm_p"] = holm_adjust(
            result.loc[index, "p_value"].to_numpy(dtype=float)
        )
    return result.sort_values(["dataset", "family", "metric", "comparison"]).reset_index(drop=True)


def summarize_weights(weights: pd.DataFrame, *, manifest: dict[str, Any]) -> pd.DataFrame:
    rows = []
    grid = [float(value) for value in manifest["selection"]["weight_grid"]]
    for dataset, group in weights.groupby("dataset", sort=True):
        values = group["selected_hemodynamic_weight"].to_numpy(dtype=float)
        row = {
            "dataset": dataset,
            "n_subjects": int(values.size),
            "mean_weight": float(np.mean(values)),
            "median_weight": float(np.median(values)),
            "nonzero_weight_folds": int(np.sum(values > 0.0)),
        }
        for weight in grid:
            row[f"weight_{weight:g}_count"] = int(np.sum(np.isclose(values, weight)))
        rows.append(row)
    return pd.DataFrame(rows)


def render_report(
    payload: dict[str, Any],
    main_table: pd.DataFrame,
    weight_summary: pd.DataFrame,
    paired: pd.DataFrame,
) -> str:
    selected = paired[
        (paired["family"] == "weight_selection")
        & (paired["metric"].isin(["balanced_accuracy", "nll"]))
    ]
    return "\n".join(
        [
            "# Nested-Weight AHEF Audit",
            "",
            f"- Folds: `{payload['folds']}`",
            f"- Model rows: `{payload['model_rows']}`",
            f"- Completeness: `{payload['completeness']['passed']}`",
            f"- Audit failures: `{len(payload['audit_failures'])}`",
            "- Outer-test weight tuning: `false`",
            "- Analysis status: `post-hoc reviewer sensitivity`",
            "",
            "## Model means",
            "",
            markdown_table(main_table),
            "",
            "## Selected weights",
            "",
            markdown_table(weight_summary),
            "",
            "## Primary sensitivity contrasts",
            "",
            markdown_table(selected),
            "",
        ]
    )


def markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "No rows."
    columns = list(frame.columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for values in frame.itertuples(index=False, name=None):
        formatted = [
            f"{float(value):.6f}" if isinstance(value, (float, np.floating)) else str(value)
            for value in values
        ]
        lines.append("| " + " | ".join(formatted) + " |")
    return "\n".join(lines)


def _stable_offset(*values: str) -> int:
    text = "|".join(values).encode("utf-8")
    return int.from_bytes(text[:4].ljust(4, b"\0"), "little")


if __name__ == "__main__":
    raise SystemExit(main())
