#!/usr/bin/env python3
"""Aggregate V3.5 mechanism controls with subject-level paired statistics."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.v3.analyze_fixed_fusion_paper import holm_adjust, paired_statistics  # noqa: E402
from scripts.v3.run_mechanism_controls import MODEL_ORDER, json_ready  # noqa: E402


METRICS = ("balanced_accuracy", "macro_auc", "nll", "brier", "ece")
HIGHER_IS_BETTER = {"balanced_accuracy", "macro_auc"}
COMPARISONS = (
    (
        "mechanism",
        "fixed_vs_event_lr",
        "fixed_hemodynamic_fusion",
        "event_lr",
    ),
    (
        "mechanism",
        "hemodynamic_branch_vs_event_lr",
        "hemodynamic_branch",
        "event_lr",
    ),
    (
        "mechanism",
        "fixed_vs_temporal_permutation_fusion",
        "fixed_hemodynamic_fusion",
        "temporal_permutation_fusion",
    ),
    (
        "mechanism",
        "fixed_vs_statistic_sgd_fusion",
        "fixed_hemodynamic_fusion",
        "statistic_sgd_fusion",
    ),
    ("benchmark", "joint_linear_svm_vs_event_lr", "joint_linear_svm", "event_lr"),
    ("benchmark", "joint_random_forest_vs_event_lr", "joint_random_forest", "event_lr"),
    ("benchmark", "joint_feature_mlp_vs_event_lr", "joint_feature_mlp", "event_lr"),
    (
        "benchmark",
        "fixed_vs_joint_linear_svm",
        "fixed_hemodynamic_fusion",
        "joint_linear_svm",
    ),
    (
        "benchmark",
        "fixed_vs_joint_random_forest",
        "fixed_hemodynamic_fusion",
        "joint_random_forest",
    ),
    (
        "benchmark",
        "fixed_vs_joint_feature_mlp",
        "fixed_hemodynamic_fusion",
        "joint_feature_mlp",
    ),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "reports" / "v3_5_mechanism_controls",
    )
    parser.add_argument("--task-file", type=Path)
    parser.add_argument("--bootstrap-samples", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    subject_metrics, payloads = load_fold_results(output_dir)
    expected = load_expected_tasks(args.task_file)
    completeness = audit_completeness(subject_metrics, payloads, expected)
    main_table = build_main_table(subject_metrics)
    paired = build_paired_contrasts(
        subject_metrics,
        bootstrap_samples=min(args.bootstrap_samples, 500) if args.smoke else args.bootstrap_samples,
        seed=args.seed,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    subject_metrics.to_csv(output_dir / "per_subject_model_metrics.csv", index=False)
    main_table.to_csv(output_dir / "main_results_table.csv", index=False)
    paired.to_csv(output_dir / "paired_contrasts.csv", index=False)
    (output_dir / "completeness_audit.json").write_text(
        json.dumps(json_ready(completeness), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    summary = {
        "protocol": "v3_5_post_hoc_mechanism_controls",
        "smoke": bool(args.smoke),
        "completeness": completeness,
        "datasets": sorted(subject_metrics["dataset"].unique().tolist()),
        "subjects": int(subject_metrics[["dataset", "test_subject"]].drop_duplicates().shape[0]),
        "models": list(MODEL_ORDER),
        "bootstrap_samples": min(args.bootstrap_samples, 500) if args.smoke else args.bootstrap_samples,
        "seed": args.seed,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(json_ready(summary), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    write_markdown(output_dir / "summary.md", summary, main_table, paired)
    print(
        "V3.5 summary: "
        f"subjects={summary['subjects']} models={len(MODEL_ORDER)} "
        f"complete={completeness['passed']}"
    )
    print(f"Wrote: {output_dir / 'summary.md'}")
    return 0 if completeness["passed"] else 1


def load_fold_results(output_dir: Path) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    paths = sorted((output_dir / "folds").glob("*/*/result.json"))
    if not paths:
        raise FileNotFoundError(f"no V3.5 fold results under {output_dir / 'folds'}")
    rows = []
    payloads = []
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("protocol") != "v3_5_post_hoc_mechanism_controls":
            raise ValueError(f"unexpected protocol in {path}")
        models = payload.get("models", {})
        if set(models) != set(MODEL_ORDER):
            raise ValueError(f"incomplete model set in {path}")
        payloads.append(payload)
        for model in MODEL_ORDER:
            metrics = models[model]
            rows.append(
                {
                    "dataset": str(payload["dataset"]),
                    "test_subject": str(payload["test_subject"]),
                    "model": model,
                    "event_count": int(payload["test_event_count"]),
                    "class_count": int(payload["class_count"]),
                    **{metric: metrics[metric] for metric in METRICS},
                    "predicted_class_count": int(metrics["predicted_class_count"]),
                    "top_predicted_fraction": float(metrics["top_predicted_fraction"]),
                    "collapsed": bool(metrics["collapsed"]),
                    "result_json": path.resolve().as_posix(),
                    "probability_artifact": str(payload["artifacts"]["probabilities"]),
                }
            )
    frame = pd.DataFrame(rows).sort_values(["dataset", "test_subject", "model"]).reset_index(drop=True)
    if frame.duplicated(["dataset", "test_subject", "model"]).any():
        raise ValueError("duplicate V3.5 dataset/subject/model rows")
    return frame, payloads


def load_expected_tasks(path: Path | None) -> set[tuple[str, str]] | None:
    if path is None:
        return None
    source = path.resolve()
    if not source.is_file():
        raise FileNotFoundError(f"missing V3.5 task file: {source}")
    tasks = set()
    for line in source.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        dataset, subject = line.split("\t", maxsplit=1)
        tasks.add((dataset, subject))
    return tasks


def audit_completeness(
    frame: pd.DataFrame,
    payloads: list[dict[str, Any]],
    expected: set[tuple[str, str]] | None,
) -> dict[str, Any]:
    observed = set(
        map(
            tuple,
            frame[["dataset", "test_subject"]].drop_duplicates().itertuples(index=False, name=None),
        )
    )
    missing = sorted(expected - observed) if expected is not None else []
    unexpected = sorted(observed - expected) if expected is not None else []
    expected_rows = len(observed) * len(MODEL_ORDER)
    finite = np.isfinite(frame[list(METRICS)].to_numpy(dtype=float))
    failures = []
    if frame.shape[0] != expected_rows:
        failures.append(f"model rows {frame.shape[0]} != {expected_rows}")
    if missing:
        failures.append(f"missing folds: {missing[:5]}")
    if unexpected:
        failures.append(f"unexpected folds: {unexpected[:5]}")
    if not finite.all():
        failures.append("non-finite metric values")
    if any(not item.get("frozen_primary_audit", {}).get("passed", False) for item in payloads):
        failures.append("one or more frozen V3.4 audits failed")
    return {
        "passed": not failures,
        "observed_folds": len(observed),
        "expected_folds": len(expected) if expected is not None else None,
        "model_rows": int(frame.shape[0]),
        "collapsed_rows": int(frame["collapsed"].sum()),
        "missing_folds": missing,
        "unexpected_folds": unexpected,
        "failures": failures,
    }


def build_main_table(frame: pd.DataFrame) -> pd.DataFrame:
    grouped = frame.groupby(["dataset", "model"], sort=False)
    rows = []
    for (dataset, model), group in grouped:
        row = {
            "dataset": dataset,
            "model": model,
            "n_subjects": int(group.shape[0]),
            "collapsed_folds": int(group["collapsed"].sum()),
        }
        for metric in METRICS:
            values = group[metric].to_numpy(dtype=float)
            row[f"{metric}_mean"] = float(np.mean(values))
            row[f"{metric}_std"] = float(np.std(values, ddof=1)) if values.size > 1 else 0.0
        rows.append(row)
    order = {name: index for index, name in enumerate(MODEL_ORDER)}
    result = pd.DataFrame(rows)
    result["_model_order"] = result["model"].map(order)
    return result.sort_values(["dataset", "_model_order"]).drop(columns="_model_order").reset_index(drop=True)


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
    result["holm_p"] = np.nan
    for _, indices in result.groupby(["dataset", "family", "metric"]).groups.items():
        index_list = list(indices)
        result.loc[index_list, "holm_p"] = holm_adjust(
            result.loc[index_list, "p_value"].to_numpy(dtype=float)
        )
    return result.sort_values(["dataset", "family", "metric", "comparison"]).reset_index(drop=True)


def paired_statistics_safe(
    gains: np.ndarray,
    *,
    bootstrap_samples: int,
    seed: int,
) -> dict[str, Any]:
    values = np.asarray(gains, dtype=np.float64)
    if values.size >= 1 and np.all(np.abs(values) <= 1e-12):
        return {
            "n_subjects": int(values.size),
            "mean_gain": 0.0,
            "median_gain": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "wins": 0,
            "ties": int(values.size),
            "losses": 0,
            "p_value": 1.0,
        }
    if values.size >= 2:
        return paired_statistics(values, bootstrap_samples=bootstrap_samples, seed=seed)
    value = float(values[0])
    return {
        "n_subjects": 1,
        "mean_gain": value,
        "median_gain": value,
        "ci_low": value,
        "ci_high": value,
        "wins": int(value > 1e-12),
        "ties": int(abs(value) <= 1e-12),
        "losses": int(value < -1e-12),
        "p_value": 1.0,
    }


def write_markdown(
    path: Path,
    summary: dict[str, Any],
    main_table: pd.DataFrame,
    paired: pd.DataFrame,
) -> None:
    lines = [
        "# V3.5 Mechanism Controls Summary",
        "",
        f"- Smoke: `{str(summary['smoke']).lower()}`",
        f"- Subject folds: `{summary['subjects']}`",
        f"- Models per fold: `{len(MODEL_ORDER)}`",
        f"- Completeness: `{'PASS' if summary['completeness']['passed'] else 'FAIL'}`",
        f"- Collapsed model-fold rows: `{summary['completeness']['collapsed_rows']}`",
        "",
        "## Model Means",
        "",
        "| Dataset | Model | N | BAcc | AUC | NLL | Brier | ECE | Collapse |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in main_table.itertuples(index=False):
        lines.append(
            f"| {row.dataset} | `{row.model}` | {row.n_subjects} | "
            f"{row.balanced_accuracy_mean:.4f} | {row.macro_auc_mean:.4f} | "
            f"{row.nll_mean:.4f} | {row.brier_mean:.4f} | {row.ece_mean:.4f} | "
            f"{row.collapsed_folds} |"
        )
    lines.extend(
        [
            "",
            "## Mechanism BAcc Contrasts",
            "",
            "| Dataset | Comparison | Mean gain | 95% CI | W/T/L | p | Holm p |",
            "| --- | --- | ---: | --- | --- | ---: | ---: |",
        ]
    )
    selected = paired[
        (paired["family"] == "mechanism") & (paired["metric"] == "balanced_accuracy")
    ]
    for row in selected.itertuples(index=False):
        lines.append(
            f"| {row.dataset} | `{row.comparison}` | {row.mean_gain:+.4f} | "
            f"[{row.ci_low:+.4f}, {row.ci_high:+.4f}] | "
            f"{row.wins}/{row.ties}/{row.losses} | {row.p_value:.5g} | {row.holm_p:.5g} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation Boundary",
            "",
            "- These are post-hoc mechanism controls, not an independent confirmation cohort.",
            "- Positive gains always mean the named model improved over its reference.",
            "- V3.4 primary results, the fixed 0.5 weight, and the failed Subject Gate remain unchanged.",
            "- MIND and SEFMID remain unopened.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def _stable_offset(*parts: str) -> int:
    value = "|".join(parts).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(value, digest_size=4).digest(), "little")


if __name__ == "__main__":
    raise SystemExit(main())
