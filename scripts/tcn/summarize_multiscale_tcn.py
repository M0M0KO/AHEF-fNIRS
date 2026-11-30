#!/usr/bin/env python3
"""Aggregate multiscale TCN folds and validate probability outputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.hemobasis_dataset import verify_embedded_payload_hash  # noqa: E402
from src.evaluation.factorized_laterality import conditional_laterality_metrics  # noqa: E402
from src.evaluation.probability_metrics import metrics_from_probabilities  # noqa: E402
from src.models.factorized_laterality_tcn import FACTORIZED_LATERALITY_MODELS  # noqa: E402


COMPARISONS = (
    (
        "factorization",
        "factorized_laterality_tcn_no_contrastive",
        "flat_multiscale_tcn",
    ),
    (
        "contrastive_increment",
        "factorized_laterality_tcn",
        "factorized_laterality_tcn_no_contrastive",
    ),
    ("full_model", "factorized_laterality_tcn", "flat_multiscale_tcn"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs-root",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "multiscale_tcn",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "reports" / "multiscale_tcn",
    )
    parser.add_argument(
        "--protocol-manifest",
        type=Path,
        default=PROJECT_ROOT / "configs/multiscale_tcn_protocol.json",
    )
    parser.add_argument("--expected-seeds", type=int, nargs="+", default=[2024])
    parser.add_argument("--mode", choices=("formal", "smoke"), default="formal")
    parser.add_argument("--bootstrap-replicates", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=2024)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest = json.loads(args.protocol_manifest.resolve().read_text(encoding="utf-8"))
    protocol_sha256 = verify_embedded_payload_hash(manifest, field="protocol_sha256")
    expected_seeds = tuple(sorted(set(int(value) for value in args.expected_seeds)))
    if not expected_seeds:
        raise ValueError("expected-seeds cannot be empty")
    rows, validation_failures = collect_rows(
        args.runs_root.resolve(),
        manifest=manifest,
        protocol_sha256=protocol_sha256,
        expected_seeds=expected_seeds,
        mode=args.mode,
    )
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise FileNotFoundError(f"no multiscale TCN metrics below {args.runs_root.resolve()}")
    duplicates = frame.duplicated(
        ["dataset", "target_patient", "model_key", "seed"], keep=False
    )
    if duplicates.any():
        validation_failures.append(
            "duplicate_result_keys:" + str(int(duplicates.sum()))
        )
    completeness = completeness_audit(
        frame,
        manifest=manifest,
        expected_seeds=expected_seeds,
        mode=args.mode,
    )
    if not completeness["passed"]:
        validation_failures.extend(str(value) for value in completeness["failures"])
    summary = summarize(frame)
    comparisons = paired_comparisons(
        frame,
        replicates=args.bootstrap_replicates,
        seed=args.seed,
    )
    primary_seed_summary = summarize_primary_seed(summary, comparisons, completeness, expected_seeds)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_dir / "per_fold_results.csv", index=False)
    summary.to_csv(output_dir / "main_results.csv", index=False)
    comparisons.to_csv(output_dir / "paired_comparisons.csv", index=False)
    payload = {
        "protocol": "multiscale_tcn_aggregate_1",
        "protocol_sha256": protocol_sha256,
        "runs_root": args.runs_root.resolve().as_posix(),
        "mode": args.mode,
        "expected_seeds": list(expected_seeds),
        "rows": int(frame.shape[0]),
        "completeness": completeness,
        "probability_validation_failures": validation_failures,
        "primary_seed_summary": primary_seed_summary,
        "passed": bool(not validation_failures and completeness["passed"]),
    }
    (output_dir / "aggregate_validation.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (output_dir / "report.md").write_text(
        render_report(payload, summary, comparisons), encoding="utf-8"
    )
    print(
        f"multiscale TCN aggregate: rows={frame.shape[0]} complete={completeness['passed']} "
        f"validation_failures={len(validation_failures)} primary_seed={primary_seed_summary['status']}"
    )
    print(f"Wrote: {output_dir / 'report.md'}")
    return 0 if payload["passed"] else 1


def collect_rows(
    runs_root: Path,
    *,
    manifest: dict[str, Any],
    protocol_sha256: str,
    expected_seeds: tuple[int, ...],
    mode: str,
) -> tuple[list[dict[str, Any]], list[str]]:
    rows: list[dict[str, Any]] = []
    failures: list[str] = []
    for metrics_path in sorted(runs_root.glob("*/*/seed_*/test_*/metrics.json")):
        result = json.loads(metrics_path.read_text(encoding="utf-8"))
        if int(result.get("seed", -1)) not in expected_seeds or result.get("mode") != mode:
            continue
        key = (
            str(result.get("dataset")),
            str(result.get("target_patient")),
            str(result.get("model_key")),
            int(result.get("seed")),
        )
        if result.get("protocol_sha256") != protocol_sha256:
            failures.append(f"protocol_hash:{key}")
            continue
        prediction_path = metrics_path.with_name("predictions.npz")
        if not prediction_path.is_file():
            failures.append(f"missing_predictions:{key}")
            continue
        observed_hash = _file_sha256(prediction_path)
        if observed_hash != result.get("predictions_sha256"):
            failures.append(f"prediction_hash:{key}")
            continue
        with np.load(prediction_path, allow_pickle=False) as arrays:
            targets = arrays["y_true"].astype(np.int64)
            classes = arrays["classes"].astype(np.int64)
            probabilities = arrays["probabilities"].astype(np.float64)
            event_ids = arrays["event_ids"].astype(str)
            patient_ids = arrays["patient_ids"].astype(str)
        if len(set(event_ids.tolist())) != event_ids.size:
            failures.append(f"duplicate_events:{key}")
        if set(patient_ids.tolist()) != {key[1]}:
            failures.append(f"test_patient_identity:{key}")
        recomputed = metrics_from_probabilities(targets, probabilities, classes=classes)
        recorded = result["metrics"]
        for metric in (
            "accuracy",
            "balanced_accuracy",
            "macro_f1",
            "macro_ovr_auc",
            "negative_log_likelihood",
            "brier",
            "ece",
        ):
            if not np.isclose(float(recomputed[metric]), float(recorded[metric]), atol=1e-8):
                failures.append(f"metric_mismatch:{key}:{metric}")
        conditional_bacc = None
        if key[0] == "nitrc_stroke_nirs":
            roles = manifest["labels"][key[0]]["roles"]
            conditional = conditional_laterality_metrics(
                targets,
                probabilities,
                classes=classes,
                left_label=int(roles["left"]),
                right_label=int(roles["right"]),
            )
            conditional_bacc = float(conditional["balanced_accuracy"])
            expected_conditional = recorded.get("conditional_laterality")
            if expected_conditional is None or not np.isclose(
                conditional_bacc,
                float(expected_conditional["balanced_accuracy"]),
                atol=1e-8,
            ):
                failures.append(f"conditional_metric_mismatch:{key}")
        else:
            conditional_bacc = float(recomputed["balanced_accuracy"])
        rows.append(
            {
                "dataset": key[0],
                "target_patient": key[1],
                "model_key": key[2],
                "seed": key[3],
                "events": int(targets.size),
                "accuracy": float(recomputed["accuracy"]),
                "balanced_accuracy": float(recomputed["balanced_accuracy"]),
                "macro_f1": float(recomputed["macro_f1"]),
                "macro_auc": float(recomputed["macro_ovr_auc"]),
                "nll": float(recomputed["negative_log_likelihood"]),
                "brier": float(recomputed["brier"]),
                "ece": float(recomputed["ece"]),
                "conditional_laterality_bacc": conditional_bacc,
                "collapsed": bool(recomputed["collapsed"]),
                "selected_epoch": int(result["selected_epoch"]),
                "metrics_path": metrics_path.as_posix(),
                "predictions_path": prediction_path.as_posix(),
            }
        )
    return rows, failures


def completeness_audit(
    frame: pd.DataFrame,
    *,
    manifest: dict[str, Any],
    expected_seeds: tuple[int, ...],
    mode: str,
) -> dict[str, Any]:
    if mode == "smoke":
        return {
            "mode": mode,
            "expected_rows": None,
            "observed_rows": int(frame.shape[0]),
            "failures": [],
            "passed": True,
        }
    failures = []
    expected_keys = set()
    identity_path = PROJECT_ROOT / manifest["datasets"]["identity_reference"]["path"]
    identity = json.loads(identity_path.read_text(encoding="utf-8"))
    for dataset in (manifest["datasets"]["primary"], manifest["datasets"]["clinical_directional_replication"]):
        patients = identity["datasets"]["identity_sources"][dataset]["patient_ids"]
        for patient in patients:
            for model in FACTORIZED_LATERALITY_MODELS:
                for seed in expected_seeds:
                    expected_keys.add((dataset, str(patient), model, seed))
    observed_keys = set(
        zip(frame["dataset"], frame["target_patient"], frame["model_key"], frame["seed"])
    )
    missing = sorted(expected_keys - observed_keys)
    unexpected = sorted(observed_keys - expected_keys)
    if missing:
        failures.append(f"missing_rows:{len(missing)}")
    if unexpected:
        failures.append(f"unexpected_rows:{len(unexpected)}")
    return {
        "mode": mode,
        "expected_rows": len(expected_keys),
        "observed_rows": len(observed_keys),
        "missing_rows": [list(value) for value in missing],
        "unexpected_rows": [list(value) for value in unexpected],
        "failures": failures,
        "passed": not failures,
    }


def summarize(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    metrics = (
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "macro_auc",
        "nll",
        "brier",
        "ece",
        "conditional_laterality_bacc",
    )
    per_patient = (
        frame.groupby(["dataset", "target_patient", "model_key"], as_index=False)[list(metrics)]
        .mean()
    )
    for (dataset, model), group in per_patient.groupby(["dataset", "model_key"]):
        row: dict[str, Any] = {
            "dataset": dataset,
            "model_key": model,
            "patients": int(group.shape[0]),
            "collapsed_folds": int(
                frame[(frame["dataset"] == dataset) & (frame["model_key"] == model)][
                    "collapsed"
                ].sum()
            ),
        }
        for metric in metrics:
            row[f"{metric}_mean"] = float(group[metric].mean())
            row[f"{metric}_std"] = float(group[metric].std(ddof=1))
        rows.append(row)
    return pd.DataFrame(rows)


def paired_comparisons(
    frame: pd.DataFrame,
    *,
    replicates: int,
    seed: int,
) -> pd.DataFrame:
    metrics = ("balanced_accuracy", "conditional_laterality_bacc", "macro_f1")
    patient_frame = (
        frame.groupby(["dataset", "target_patient", "model_key"], as_index=False)[list(metrics)]
        .mean()
    )
    generator = np.random.default_rng(seed)
    rows = []
    for dataset, dataset_frame in patient_frame.groupby("dataset"):
        for metric in metrics:
            pivot = dataset_frame.pivot(index="target_patient", columns="model_key", values=metric)
            for comparison, candidate, baseline in COMPARISONS:
                if candidate not in pivot or baseline not in pivot:
                    continue
                differences = (pivot[candidate] - pivot[baseline]).dropna().to_numpy(float)
                if differences.size < 2:
                    continue
                indices = generator.integers(0, differences.size, size=(replicates, differences.size))
                bootstrap = differences[indices].mean(axis=1)
                wilcoxon_p = (
                    1.0
                    if np.all(np.abs(differences) <= 1e-12)
                    else float(
                        wilcoxon(
                            differences,
                            zero_method="pratt",
                            alternative="two-sided",
                        ).pvalue
                    )
                )
                rows.append(
                    {
                        "dataset": dataset,
                        "metric": metric,
                        "comparison": comparison,
                        "candidate": candidate,
                        "baseline": baseline,
                        "patients": int(differences.size),
                        "mean_difference": float(differences.mean()),
                        "ci_low": float(np.quantile(bootstrap, 0.025)),
                        "ci_high": float(np.quantile(bootstrap, 0.975)),
                        "wins": int(np.sum(differences > 1e-12)),
                        "ties": int(np.sum(np.abs(differences) <= 1e-12)),
                        "losses": int(np.sum(differences < -1e-12)),
                        "wilcoxon_p": wilcoxon_p,
                    }
                )
    result = pd.DataFrame(rows)
    if not result.empty:
        result["holm_p"] = holm_adjust(result["wilcoxon_p"].to_numpy(float))
    return result


def summarize_primary_seed(
    summary: pd.DataFrame,
    comparisons: pd.DataFrame,
    completeness: dict[str, Any],
    seeds: tuple[int, ...],
) -> dict[str, Any]:
    if not completeness["passed"] or seeds != (2024,):
        return {
            "status": "NOT_APPLICABLE",
            "advance_to_confirmation": False,
            "reason": "decision requires complete seed-2024 screening",
        }
    if comparisons.empty:
        return {
            "status": "NOT_APPLICABLE",
            "advance_to_confirmation": False,
            "reason": "paired patient comparisons are unavailable",
        }
    selected = comparisons[
        (comparisons["dataset"] == "nitrc_stroke_nirs")
        & (comparisons["comparison"] == "full_model")
    ]
    overall = selected[selected["metric"] == "balanced_accuracy"]
    conditional = selected[selected["metric"] == "conditional_laterality_bacc"]
    full_summary = summary[
        (summary["dataset"] == "nitrc_stroke_nirs")
        & (summary["model_key"] == "factorized_laterality_tcn")
    ]
    if overall.shape[0] != 1 or conditional.shape[0] != 1 or full_summary.shape[0] != 1:
        return {
            "status": "INCOMPLETE_COMPARISON",
            "advance_to_confirmation": False,
        }
    checks = {
        "overall_bacc_positive": float(overall.iloc[0]["mean_difference"]) > 0.0,
        "conditional_bacc_nonnegative": float(conditional.iloc[0]["mean_difference"]) >= 0.0,
        "no_collapse": int(full_summary.iloc[0]["collapsed_folds"]) == 0,
    }
    advance = all(checks.values())
    return {
        "status": "PRIMARY_SEED_CRITERIA_MET" if advance else "PRIMARY_SEED_CRITERIA_NOT_MET",
        "advance_to_confirmation": advance,
        "checks": checks,
        "interpretation": "This decision applies to multiscale TCN, not to the AHEF manuscript.",
    }


def holm_adjust(p_values: np.ndarray) -> np.ndarray:
    values = np.asarray(p_values, dtype=np.float64)
    order = np.argsort(values)
    adjusted = np.empty_like(values)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, float((values.size - rank) * values[index]))
        adjusted[index] = min(running, 1.0)
    return adjusted


def render_report(
    payload: dict[str, Any],
    summary: pd.DataFrame,
    comparisons: pd.DataFrame,
) -> str:
    return "\n".join(
        [
            "# multiscale TCN Factorized Laterality Report",
            "",
            f"- Mode: `{payload['mode']}`",
            f"- Rows: `{payload['rows']}`",
            f"- Completeness passed: `{payload['completeness']['passed']}`",
            f"- Probability validation failures: `{len(payload['probability_validation_failures'])}`",
            f"- Primary-seed summary: `{payload['primary_seed_summary']['status']}`",
            "",
            "## Patient-equal results",
            "",
            markdown_table(summary),
            "",
            "## Paired comparisons",
            "",
            markdown_table(comparisons),
            "",
        ]
    )


def markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "No rows."
    columns = [str(value) for value in frame.columns]
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in frame.itertuples(index=False, name=None):
        values = [f"{float(value):.6f}" if isinstance(value, (float, np.floating)) else str(value) for value in row]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
