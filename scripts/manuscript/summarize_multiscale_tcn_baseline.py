#!/usr/bin/env python3
"""Validate and summarize the reported three-seed multiscale TCN baseline."""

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

from scripts.tcn.summarize_multiscale_tcn import collect_rows  # noqa: E402
from src.data.hemobasis_dataset import verify_embedded_payload_hash  # noqa: E402


METRICS = (
    "accuracy",
    "balanced_accuracy",
    "macro_f1",
    "macro_auc",
    "nll",
    "brier",
    "ece",
    "conditional_laterality_bacc",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs-root",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "multiscale_tcn_patient_loso",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "reports" / "multiscale_tcn_patient_loso",
    )
    parser.add_argument(
        "--closure-manifest",
        type=Path,
        default=PROJECT_ROOT / "configs/multiscale_tcn_baseline_protocol.json",
    )
    parser.add_argument("--mode", choices=("formal", "smoke"), default="formal")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    closure = json.loads(args.closure_manifest.resolve().read_text(encoding="utf-8"))
    closure_sha256 = verify_embedded_payload_hash(closure, field="protocol_sha256")
    runner_path = PROJECT_ROOT / str(closure["runner_protocol"]["path"])
    runner = json.loads(runner_path.read_text(encoding="utf-8"))
    runner_sha256 = verify_embedded_payload_hash(runner, field="protocol_sha256")
    if runner_sha256 != str(closure["runner_protocol"]["protocol_sha256"]):
        raise ValueError("closure and runner protocol hashes differ")
    seeds = tuple(int(value) for value in closure["training"]["seeds"])
    rows, failures = collect_rows(
        args.runs_root.resolve(),
        manifest=runner,
        protocol_sha256=runner_sha256,
        expected_seeds=seeds,
        mode=args.mode,
    )
    frame = pd.DataFrame(rows)
    model_key = str(closure["model"]["model_key"])
    if frame.empty:
        raise FileNotFoundError(f"no flat TCN metrics below {args.runs_root.resolve()}")
    unexpected_models = sorted(set(frame["model_key"]) - {model_key})
    if unexpected_models:
        failures.append(f"unexpected_models:{unexpected_models}")
    frame = frame[frame["model_key"] == model_key].copy()
    duplicates = frame.duplicated(["dataset", "target_patient", "seed"], keep=False)
    if duplicates.any():
        failures.append(f"duplicate_result_keys:{int(duplicates.sum())}")
    completeness = completeness_audit(frame, closure=closure, mode=args.mode)
    failures.extend(str(value) for value in completeness["failures"])

    per_patient = patient_seed_mean(frame)
    per_seed = seed_summary(frame)
    cohort = cohort_summary(
        per_patient,
        replicates=int(closure["analysis"]["bootstrap_replicates"]),
        seed=int(closure["analysis"]["bootstrap_seed"]),
    )
    seed_stability = seed_stability_summary(per_seed)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_dir / "per_run_results.csv", index=False)
    per_patient.to_csv(output_dir / "per_patient_results.csv", index=False)
    per_seed.to_csv(output_dir / "per_seed_results.csv", index=False)
    cohort.to_csv(output_dir / "patient_equal_summary.csv", index=False)
    seed_stability.to_csv(output_dir / "seed_stability.csv", index=False)

    payload = {
        "protocol": "ahef_multiscale_tcn_baseline_aggregate_1",
        "closure_protocol_sha256": closure_sha256,
        "runner_protocol_sha256": runner_sha256,
        "runs_root": args.runs_root.resolve().as_posix(),
        "mode": args.mode,
        "model_key": model_key,
        "expected_seeds": list(seeds),
        "rows": int(frame.shape[0]),
        "completeness": completeness,
        "probability_validation_failures": sorted(set(failures)),
        "passed": bool(not failures and completeness["passed"]),
    }
    (output_dir / "aggregate_validation.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (output_dir / "report.md").write_text(
        render_report(payload, cohort, per_seed, seed_stability), encoding="utf-8"
    )
    print(
        f"Flat TCN aggregate: rows={frame.shape[0]} complete={completeness['passed']} "
        f"validation_failures={len(failures)}"
    )
    print(f"Wrote: {output_dir / 'report.md'}")
    return 0 if payload["passed"] else 1


def completeness_audit(
    frame: pd.DataFrame, *, closure: dict[str, Any], mode: str
) -> dict[str, Any]:
    if mode == "smoke":
        return {
            "mode": mode,
            "expected_rows": None,
            "observed_rows": int(frame.shape[0]),
            "failures": [],
            "passed": True,
        }
    expected = set()
    identity_path = PROJECT_ROOT / "configs" / "patient_identity_manifest.json"
    identity = json.loads(identity_path.read_text(encoding="utf-8"))
    seeds = tuple(int(value) for value in closure["training"]["seeds"])
    datasets = (
        str(closure["datasets"]["primary"]),
        str(closure["datasets"]["clinical_directional_replication"]),
    )
    for dataset in datasets:
        patients = identity["datasets"]["identity_sources"][dataset]["patient_ids"]
        for patient in patients:
            for seed in seeds:
                expected.add((dataset, str(patient), seed))
    observed = set(zip(frame["dataset"], frame["target_patient"], frame["seed"]))
    missing = sorted(expected - observed)
    unexpected = sorted(observed - expected)
    failures = []
    if missing:
        failures.append(f"missing_rows:{len(missing)}")
    if unexpected:
        failures.append(f"unexpected_rows:{len(unexpected)}")
    collapsed = int(frame["collapsed"].sum())
    return {
        "mode": mode,
        "expected_rows": len(expected),
        "observed_rows": len(observed),
        "missing_rows": [list(value) for value in missing],
        "unexpected_rows": [list(value) for value in unexpected],
        "collapsed_rows": collapsed,
        "failures": failures,
        "passed": not failures,
    }


def patient_seed_mean(frame: pd.DataFrame) -> pd.DataFrame:
    means = frame.groupby(["dataset", "target_patient"], as_index=False)[list(METRICS)].mean()
    seed_std = frame.groupby(["dataset", "target_patient"], as_index=False)[list(METRICS)].std(ddof=1)
    seed_std = seed_std.rename(columns={metric: f"{metric}_seed_std" for metric in METRICS})
    result = means.merge(seed_std, on=["dataset", "target_patient"], validate="one_to_one")
    result["seeds"] = frame.groupby(["dataset", "target_patient"])["seed"].nunique().to_numpy()
    return result


def seed_summary(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (dataset, seed), group in frame.groupby(["dataset", "seed"]):
        row: dict[str, Any] = {
            "dataset": dataset,
            "seed": int(seed),
            "patients": int(group.shape[0]),
            "collapsed_folds": int(group["collapsed"].sum()),
        }
        for metric in METRICS:
            row[f"{metric}_mean"] = float(group[metric].mean())
            row[f"{metric}_std"] = float(group[metric].std(ddof=1))
        rows.append(row)
    return pd.DataFrame(rows)


def cohort_summary(per_patient: pd.DataFrame, *, replicates: int, seed: int) -> pd.DataFrame:
    generator = np.random.default_rng(seed)
    rows = []
    for dataset, group in per_patient.groupby("dataset"):
        for metric in METRICS:
            values = group[metric].to_numpy(float)
            indices = generator.integers(0, values.size, size=(replicates, values.size))
            bootstrap = values[indices].mean(axis=1)
            rows.append(
                {
                    "dataset": dataset,
                    "metric": metric,
                    "patients": int(values.size),
                    "mean": float(values.mean()),
                    "std": float(values.std(ddof=1)),
                    "ci_low": float(np.quantile(bootstrap, 0.025)),
                    "ci_high": float(np.quantile(bootstrap, 0.975)),
                }
            )
    return pd.DataFrame(rows)


def seed_stability_summary(per_seed: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for dataset, group in per_seed.groupby("dataset"):
        for metric in METRICS:
            values = group[f"{metric}_mean"].to_numpy(float)
            rows.append(
                {
                    "dataset": dataset,
                    "metric": metric,
                    "seed_mean": float(values.mean()),
                    "seed_std": float(values.std(ddof=1)),
                    "seed_range": float(values.max() - values.min()),
                }
            )
    return pd.DataFrame(rows)


def render_report(
    payload: dict[str, Any],
    cohort: pd.DataFrame,
    per_seed: pd.DataFrame,
    seed_stability: pd.DataFrame,
) -> str:
    primary = cohort[cohort["metric"] == "balanced_accuracy"]
    stability = seed_stability[seed_stability["metric"] == "balanced_accuracy"]
    return "\n".join(
        [
            "# Multiscale TCN Baseline Summary",
            "",
            f"- Rows: `{payload['rows']}`",
            f"- Completeness passed: `{payload['completeness']['passed']}`",
            f"- Probability validation failures: `{len(payload['probability_validation_failures'])}`",
            "",
            "## Patient-equal three-seed balanced accuracy",
            "",
            markdown_table(primary),
            "",
            "## Per-seed results",
            "",
            markdown_table(per_seed),
            "",
            "## Balanced-accuracy seed stability",
            "",
            markdown_table(stability),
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
        values = [
            f"{float(value):.6f}" if isinstance(value, (float, np.floating)) else str(value)
            for value in row
        ]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
