#!/usr/bin/env python3
"""Generate manuscript tables from the reported LOSO results."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.ahef.statistical_analysis import holm_adjust, paired_statistics  # noqa: E402


METRICS = ("balanced_accuracy", "macro_auc", "nll", "brier", "ece")
DISPLAY_METRICS = ("accuracy", "balanced_accuracy", "macro_f1", *METRICS[1:])
HIGHER_IS_BETTER = {"balanced_accuracy", "macro_auc"}
PATIENT_DATASETS = ("nitrc", "hefmi_patient")
PROTOCOL_MATCHED_HEALTHY_DATASET = "hefmi_healthy"
ADDITIONAL_HEALTHY_DATASETS = ("fine_mi", "shin_2017")
HEALTHY_SENSITIVITY_DATASETS = (
    PROTOCOL_MATCHED_HEALTHY_DATASET,
    *ADDITIONAL_HEALTHY_DATASETS,
)
DATASETS = PATIENT_DATASETS + HEALTHY_SENSITIVITY_DATASETS
FULL_MODEL_DATASETS = PATIENT_DATASETS + ADDITIONAL_HEALTHY_DATASETS
DATASET_MAP = {
    "nitrc_stroke_nirs": "nitrc",
    "hefmi_ich_patient": "hefmi_patient",
}
EXPECTED_SUBJECTS = {
    "nitrc": 15,
    "hefmi_patient": 20,
    "hefmi_healthy": 17,
    "fine_mi": 18,
    "shin_2017": 29,
}
CORE_MODELS = (
    "event_lr",
    "hemodynamic_branch",
    "fixed_hemodynamic_fusion",
    "temporal_permutation_branch",
    "temporal_permutation_fusion",
    "statistic_sgd_branch",
    "statistic_sgd_fusion",
    "joint_linear_svm",
    "joint_random_forest",
    "joint_feature_mlp",
)
PROTOCOL_MATCHED_HEALTHY_MODELS = (
    "event_lr",
    "hemodynamic_branch",
    "fixed_hemodynamic_fusion",
)
RELIABILITY_DATASETS = FULL_MODEL_DATASETS
TCN_MODEL = "multiscale_tcn"
COMPARISONS = (
    ("mechanism", "fixed_vs_event_lr", "fixed_hemodynamic_fusion", "event_lr"),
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
    (
        "benchmark",
        "joint_random_forest_vs_event_lr",
        "joint_random_forest",
        "event_lr",
    ),
    (
        "benchmark",
        "joint_feature_mlp_vs_event_lr",
        "joint_feature_mlp",
        "event_lr",
    ),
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
TCN_COMPARISONS = (
    ("benchmark", "multiscale_tcn_vs_event_lr", TCN_MODEL, "event_lr"),
    (
        "benchmark",
        "fixed_vs_multiscale_tcn",
        "fixed_hemodynamic_fusion",
        TCN_MODEL,
    ),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ahef-dir",
        type=Path,
        default=PROJECT_ROOT / "results/reported_results/patient_ahef_loso",
    )
    parser.add_argument(
        "--tcn-dir",
        type=Path,
        default=PROJECT_ROOT / "results/reported_results/multiscale_tcn_patient_loso",
    )
    parser.add_argument(
        "--all-cohort-table",
        dest="all_cohort_table",
        type=Path,
        default=PROJECT_ROOT
        / "results/reported_results/all_cohort_participant_metrics.csv",
    )
    parser.add_argument(
        "--ahef-artifact-dir",
        type=Path,
        default=PROJECT_ROOT / "results/reported_results/patient_ahef_loso_runs",
    )
    parser.add_argument(
        "--all-cohort-artifact-dir",
        dest="all_cohort_artifact_dir",
        type=Path,
        default=PROJECT_ROOT / "results/reported_results/all_cohort_loso_runs",
    )
    parser.add_argument(
        "--hefmi-healthy-results",
        type=Path,
        default=PROJECT_ROOT / "results/healthy_cohort_sensitivity/folds/hefmi_ich_healthy",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "results/analysis_outputs",
    )
    parser.add_argument("--bootstrap-samples", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=2024)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    ahef_dir = args.ahef_dir.resolve()
    tcn_dir = args.tcn_dir.resolve()
    all_cohort_path = args.all_cohort_table.resolve()
    hefmi_healthy_paths = tuple(
        sorted(args.hefmi_healthy_results.resolve().glob("*/result.json"))
    )
    source_paths = (
        ahef_dir / "per_patient_model_metrics.csv",
        ahef_dir / "aggregate_validation.json",
        tcn_dir / "per_patient_results.csv",
        tcn_dir / "aggregate_validation.json",
        all_cohort_path,
        *hefmi_healthy_paths,
    )
    missing = [path.as_posix() for path in source_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing manuscript evidence sources: {missing}")

    ahef_summary = json.loads(source_paths[1].read_text(encoding="utf-8"))
    tcn_validation = json.loads(source_paths[3].read_text(encoding="utf-8"))
    if not ahef_summary.get("passed"):
        raise ValueError("AHEF aggregate checks did not pass")
    if not tcn_validation.get("passed"):
        raise ValueError("TCN aggregate validation did not pass")

    ahef = pd.read_csv(source_paths[0])
    tcn = pd.read_csv(source_paths[2])
    all_cohorts = pd.read_csv(all_cohort_path)
    ahef = relocate_artifact_paths(
        ahef,
        artifact_root=args.ahef_artifact_dir.resolve(),
        marker="patient_ahef_loso",
    )
    all_cohorts = relocate_artifact_paths(
        all_cohorts,
        artifact_root=args.all_cohort_artifact_dir.resolve(),
        marker="folds",
    )
    hefmi_healthy = build_protocol_matched_healthy_table(hefmi_healthy_paths)
    core, tcn_rows = assemble_subject_tables(ahef, all_cohorts, hefmi_healthy, tcn)
    subject_table = pd.concat([core, tcn_rows], ignore_index=True)
    failures = validate_subject_table(core, tcn_rows)

    main_table = build_main_table(subject_table)
    paired = build_paired_contrasts(
        core,
        tcn_rows,
        bootstrap_samples=args.bootstrap_samples,
        seed=args.seed,
    )
    primary = patient_primary_family(paired)
    tcn_family = patient_tcn_family(paired)
    inventory = build_inventory(core)
    bootstrap = build_model_bootstrap(
        subject_table,
        replicates=args.bootstrap_samples,
        seed=args.seed,
    )
    reliability = build_reliability_bins(core)

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    core.to_csv(output / "participant_model_metrics.csv", index=False)
    tcn_rows.to_csv(output / "tcn_patient_metrics.csv", index=False)
    subject_table.to_csv(output / "all_model_metrics.csv", index=False)
    main_table.to_csv(output / "cohort_model_summary.csv", index=False)
    paired.to_csv(output / "paired_model_comparisons.csv", index=False)
    primary.to_csv(output / "primary_patient_comparisons.csv", index=False)
    tcn_family.to_csv(output / "patient_tcn_comparisons.csv", index=False)
    inventory.to_csv(output / "cohort_inventory.csv", index=False)
    bootstrap.to_csv(output / "model_bootstrap_intervals.csv", index=False)
    reliability.to_csv(output / "reliability_curve_data.csv", index=False)

    provenance = [source_record(path) for path in source_paths]
    payload = {
        "protocol": "ahef_manuscript_analysis",
        "datasets": list(DATASETS),
        "patient_datasets": list(PATIENT_DATASETS),
        "healthy_sensitivity_datasets": list(HEALTHY_SENSITIVITY_DATASETS),
        "cohorts": len(DATASETS),
        "subjects": int(sum(EXPECTED_SUBJECTS.values())),
        "patients": int(sum(EXPECTED_SUBJECTS[name] for name in PATIENT_DATASETS)),
        "healthy_participants": int(
            sum(EXPECTED_SUBJECTS[name] for name in HEALTHY_SENSITIVITY_DATASETS)
        ),
        "core_subject_model_rows": int(core.shape[0]),
        "tcn_patient_rows": int(tcn_rows.shape[0]),
        "all_model_rows": int(subject_table.shape[0]),
        "cohort_inventory_complete": set(inventory["dataset"]) == set(DATASETS),
        "protocol_matched_healthy_source": "identity-corrected participant-level sensitivity results",
        "reliability_datasets": list(RELIABILITY_DATASETS),
        "tcn_seed_aggregation": "patient-level arithmetic mean across seeds 2024, 2025, 2026",
        "probability_level_comparisons": "core models only; TCN comparisons use validated participant-level metrics",
        "source_files": provenance,
        "failures": failures,
        "passed": not failures,
    }
    (output / "analysis_validation.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (output / "analysis_summary.md").write_text(
        render_report(payload, inventory, main_table, primary, tcn_family),
        encoding="utf-8",
    )
    print(
        f"Manuscript evidence: cohorts={payload['cohorts']} subjects={payload['subjects']} "
        f"rows={payload['all_model_rows']} failures={len(failures)}"
    )
    return 0 if payload["passed"] else 1


def assemble_subject_tables(
    ahef: pd.DataFrame,
    all_cohorts: pd.DataFrame,
    hefmi_healthy: pd.DataFrame,
    tcn: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    ahef = ahef.copy()
    ahef = ensure_classification_metrics(ahef)
    ahef_source_datasets = ahef["dataset"].copy()
    ahef["dataset"] = ahef["dataset"].map(DATASET_MAP)
    if ahef["dataset"].isna().any():
        unexpected = sorted(
            set(ahef_source_datasets.loc[ahef["dataset"].isna()].astype(str))
        )
        raise ValueError(f"unexpected AHEF datasets: {unexpected}")
    ahef = ahef.rename(columns={"test_subject": "subject_id"})

    healthy = all_cohorts[
        all_cohorts["dataset"].isin(ADDITIONAL_HEALTHY_DATASETS)
    ].copy()
    healthy = ensure_classification_metrics(healthy)
    healthy = healthy.rename(columns={"test_subject": "subject_id"})
    core_columns = [
        "dataset",
        "subject_id",
        "model",
        "event_count",
        *DISPLAY_METRICS,
        "collapsed",
        "result_json",
        "probability_artifact",
    ]
    core = pd.concat(
        [ahef[core_columns], hefmi_healthy[core_columns], healthy[core_columns]],
        ignore_index=True,
    )
    core["subject_id"] = core["subject_id"].astype(str)
    core["evidence_source"] = np.where(
        core["dataset"].isin(PATIENT_DATASETS),
        "patient_loso",
        "healthy_sensitivity",
    )

    tcn = tcn.copy()
    tcn["dataset"] = tcn["dataset"].map(DATASET_MAP)
    if tcn["dataset"].isna().any():
        raise ValueError("flat TCN table contains an unexpected dataset")
    tcn = tcn.rename(columns={"target_patient": "subject_id"})
    tcn["subject_id"] = tcn["subject_id"].astype(str)
    tcn["model"] = TCN_MODEL
    tcn["event_count"] = np.nan
    tcn["collapsed"] = False
    tcn["evidence_source"] = "three_seed_flat_tcn_patient_mean"
    tcn["result_json"] = ""
    tcn["probability_artifact"] = ""
    tcn_rows = tcn[[*core_columns, "evidence_source"]].copy()
    return core.sort_values(["dataset", "subject_id", "model"]).reset_index(drop=True), tcn_rows.sort_values(
        ["dataset", "subject_id"]
    ).reset_index(drop=True)


def build_protocol_matched_healthy_table(paths: tuple[Path, ...]) -> pd.DataFrame:
    if len(paths) != EXPECTED_SUBJECTS[PROTOCOL_MATCHED_HEALTHY_DATASET]:
        raise ValueError(
            "HEFMI healthy result count differs from the expected 17 participants"
        )
    model_map = {
        "event_lr": "event_lr",
        "hemodynamic_branch": "hemodynamic_branch",
        "ahef": "fixed_hemodynamic_fusion",
    }
    rows: list[dict[str, Any]] = []
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("dataset") != "hefmi_ich_healthy":
            raise ValueError(f"unexpected HEFMI healthy dataset in {path}")
        event_count = int(payload["test_event_count"])
        if event_count % 2:
            raise ValueError(f"HEFMI healthy event count is not balanced: {path}")
        primary_seed = [
            row
            for row in payload["seed_robustness"]
            if int(row["seed"]) == 2024 and str(row["model"]) in model_map
        ]
        if len(primary_seed) != len(model_map):
            raise ValueError(f"missing HEFMI healthy primary-seed models in {path}")
        for result in primary_seed:
            accuracy, macro_f1_value = balanced_binary_classification_metrics(
                event_count=event_count,
                balanced_accuracy=float(result["balanced_accuracy"]),
                predicted_counts=result["predicted_counts"],
            )
            rows.append(
                {
                    "dataset": PROTOCOL_MATCHED_HEALTHY_DATASET,
                    "subject_id": str(payload["test_subject"]),
                    "model": model_map[str(result["model"])],
                    "event_count": event_count,
                    "accuracy": accuracy,
                    "balanced_accuracy": float(result["balanced_accuracy"]),
                    "macro_f1": macro_f1_value,
                    "macro_auc": float(result["macro_auc"]),
                    "nll": float(result["nll"]),
                    "brier": float(result["brier"]),
                    "ece": float(result["ece"]),
                    "collapsed": bool(result["collapsed"]),
                    "result_json": portable_artifact_path(path),
                    "probability_artifact": "",
                }
            )
    return pd.DataFrame(rows)


def balanced_binary_classification_metrics(
    *,
    event_count: int,
    balanced_accuracy: float,
    predicted_counts: dict[str, int],
) -> tuple[float, float]:
    """Recover accuracy and macro F1 for the balanced binary HEFMI design."""

    class_size = event_count / 2.0
    predicted_zero = float(predicted_counts.get("0", 0))
    predicted_one = float(predicted_counts.get("1", 0))
    if not np.isclose(predicted_zero + predicted_one, event_count):
        raise ValueError("HEFMI healthy predicted counts do not match event count")
    correct = float(balanced_accuracy) * event_count
    true_positive_zero = (correct + predicted_zero - class_size) / 2.0
    true_positive_one = correct - true_positive_zero
    false_positive_zero = class_size - true_positive_one
    false_negative_zero = class_size - true_positive_zero
    false_positive_one = false_negative_zero
    false_negative_one = false_positive_zero
    f1_zero = 2.0 * true_positive_zero / (
        2.0 * true_positive_zero + false_positive_zero + false_negative_zero
    )
    f1_one = 2.0 * true_positive_one / (
        2.0 * true_positive_one + false_positive_one + false_negative_one
    )
    return float(correct / event_count), float((f1_zero + f1_one) / 2.0)


def validate_subject_table(core: pd.DataFrame, tcn_rows: pd.DataFrame) -> list[str]:
    failures: list[str] = []
    if set(core["dataset"]) != set(DATASETS):
        failures.append(f"core_datasets:{sorted(set(core['dataset']))}")
    if core.duplicated(["dataset", "subject_id", "model"]).any():
        failures.append("duplicate_core_keys")
    if tcn_rows.duplicated(["dataset", "subject_id", "model"]).any():
        failures.append("duplicate_tcn_keys")
    if set(tcn_rows["dataset"]) != set(PATIENT_DATASETS):
        failures.append(f"tcn_datasets:{sorted(set(tcn_rows['dataset']))}")
    for dataset, expected in EXPECTED_SUBJECTS.items():
        observed = core.loc[core["dataset"] == dataset, "subject_id"].nunique()
        if observed != expected:
            failures.append(f"subjects:{dataset}:{observed}!={expected}")
        expected_models = (
            PROTOCOL_MATCHED_HEALTHY_MODELS
            if dataset == PROTOCOL_MATCHED_HEALTHY_DATASET
            else CORE_MODELS
        )
        observed_models = set(core.loc[core["dataset"] == dataset, "model"])
        if observed_models != set(expected_models):
            failures.append(f"models:{dataset}:{sorted(observed_models)}")
        model_rows = core.loc[core["dataset"] == dataset].shape[0]
        if model_rows != expected * len(expected_models):
            failures.append(
                f"core_rows:{dataset}:{model_rows}!={expected * len(expected_models)}"
            )
    expected_core_rows = (
        sum(EXPECTED_SUBJECTS[name] for name in FULL_MODEL_DATASETS) * len(CORE_MODELS)
        + EXPECTED_SUBJECTS[PROTOCOL_MATCHED_HEALTHY_DATASET]
        * len(PROTOCOL_MATCHED_HEALTHY_MODELS)
    )
    if core.shape[0] != expected_core_rows:
        failures.append(f"core_total:{core.shape[0]}!={expected_core_rows}")
    if tcn_rows.shape[0] != sum(EXPECTED_SUBJECTS[name] for name in PATIENT_DATASETS):
        failures.append(f"tcn_total:{tcn_rows.shape[0]}!=35")
    invalid_patient_id = core["dataset"].isin(PATIENT_DATASETS) & core["subject_id"].str.match(
        r"^sub-\d+$", na=False
    )
    if invalid_patient_id.any():
        failures.append(f"unexpected_patient_ids:{int(invalid_patient_id.sum())}")
    if core[list(DISPLAY_METRICS)].isna().any().any() or tcn_rows[list(DISPLAY_METRICS)].isna().any().any():
        failures.append("missing_metrics")
    return failures


def build_main_table(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (dataset, model), group in frame.groupby(["dataset", "model"], sort=False):
        row: dict[str, Any] = {
            "dataset": dataset,
            "model": model,
            "n_subjects": int(group["subject_id"].nunique()),
            "collapsed_folds": int(group["collapsed"].fillna(False).sum()),
        }
        for metric in DISPLAY_METRICS:
            values = group[metric].to_numpy(float)
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_std"] = float(values.std(ddof=1)) if values.size > 1 else 0.0
        rows.append(row)
    order = {name: index for index, name in enumerate((*CORE_MODELS, TCN_MODEL))}
    result = pd.DataFrame(rows)
    result["_dataset"] = result["dataset"].map({name: index for index, name in enumerate(DATASETS)})
    result["_model"] = result["model"].map(order)
    return result.sort_values(["_dataset", "_model"]).drop(columns=["_dataset", "_model"]).reset_index(drop=True)


def build_paired_contrasts(
    core: pd.DataFrame,
    tcn_rows: pd.DataFrame,
    *,
    bootstrap_samples: int,
    seed: int,
) -> pd.DataFrame:
    combined = pd.concat([core, tcn_rows], ignore_index=True)
    rows: list[dict[str, Any]] = []
    for dataset in DATASETS:
        dataset_frame = combined[combined["dataset"] == dataset]
        available = set(dataset_frame["model"])
        comparisons = [
            comparison
            for comparison in COMPARISONS
            if comparison[2] in available and comparison[3] in available
        ]
        if dataset in PATIENT_DATASETS:
            comparisons.extend(TCN_COMPARISONS)
        for family, comparison, model, reference in comparisons:
            for metric in METRICS:
                pair = dataset_frame[dataset_frame["model"].isin([model, reference])].pivot(
                    index="subject_id", columns="model", values=metric
                )
                if pair.isna().any().any():
                    raise ValueError(f"unpaired metric values for {dataset}:{comparison}:{metric}")
                gain = pair[model].to_numpy(float) - pair[reference].to_numpy(float)
                if metric not in HIGHER_IS_BETTER:
                    gain = -gain
                stats = paired_statistics(
                    gain,
                    bootstrap_samples=bootstrap_samples,
                    seed=seed + stable_offset(dataset, comparison, metric),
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
        selected = list(indices)
        result.loc[selected, "holm_p"] = holm_adjust(
            result.loc[selected, "p_value"].to_numpy(float)
        )
    return result.sort_values(["dataset", "family", "metric", "comparison"]).reset_index(drop=True)


def patient_primary_family(paired: pd.DataFrame) -> pd.DataFrame:
    selected = paired[
        paired["dataset"].isin(PATIENT_DATASETS)
        & (paired["comparison"] == "fixed_vs_event_lr")
        & (paired["metric"] == "balanced_accuracy")
    ].copy()
    selected["patient_family_holm_p"] = holm_adjust(selected["p_value"].to_numpy(float))
    return selected.reset_index(drop=True)


def patient_tcn_family(paired: pd.DataFrame) -> pd.DataFrame:
    selected = paired[
        paired["dataset"].isin(PATIENT_DATASETS)
        & paired["comparison"].isin([value[1] for value in TCN_COMPARISONS])
        & (paired["metric"] == "balanced_accuracy")
    ].copy()
    selected["patient_tcn_family_holm_p"] = holm_adjust(selected["p_value"].to_numpy(float))
    return selected.reset_index(drop=True)


def build_inventory(core: pd.DataFrame) -> pd.DataFrame:
    event_lr = core[core["model"] == "event_lr"]
    rows = []
    for dataset in DATASETS:
        group = event_lr[event_lr["dataset"] == dataset]
        rows.append(
            {
                "dataset": dataset,
                "role": "patient" if dataset in PATIENT_DATASETS else "healthy_sensitivity",
                "subjects": int(group["subject_id"].nunique()),
                "events": int(group["event_count"].sum()),
            }
        )
    return pd.DataFrame(rows)


def build_model_bootstrap(
    frame: pd.DataFrame,
    *,
    replicates: int,
    seed: int,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (dataset, model), group in frame.groupby(["dataset", "model"], sort=False):
        values = group["balanced_accuracy"].to_numpy(float)
        generator = np.random.default_rng(seed + stable_offset(dataset, model, "bacc"))
        draws = generator.integers(0, values.size, size=(replicates, values.size))
        means = values[draws].mean(axis=1)
        rows.append(
            {
                "dataset": dataset,
                "model": model,
                "n_subjects": int(values.size),
                "mean": float(values.mean()),
                "std": float(values.std(ddof=1)),
                "ci_low": float(np.quantile(means, 0.025)),
                "ci_high": float(np.quantile(means, 0.975)),
            }
        )
    return pd.DataFrame(rows)


def build_reliability_bins(core: pd.DataFrame, *, bins: int = 10) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    artifacts = core[
        core["model"].eq("event_lr")
    ][["dataset", "subject_id", "probability_artifact"]]
    for dataset in RELIABILITY_DATASETS:
        dataset_artifacts = artifacts[artifacts["dataset"] == dataset]
        for model in ("event_lr", "fixed_hemodynamic_fusion"):
            bin_weight = np.zeros(bins, dtype=np.float64)
            confidence_sum = np.zeros(bins, dtype=np.float64)
            correct_sum = np.zeros(bins, dtype=np.float64)
            for item in dataset_artifacts.itertuples(index=False):
                path = resolve_artifact_path(item.probability_artifact)
                if not path.is_file():
                    raise FileNotFoundError(f"missing probability artifact for reliability: {path}")
                with np.load(path, allow_pickle=False) as arrays:
                    y_true = arrays["y_true"].astype(np.int64)
                    probability = arrays[f"{model}__probabilities"].astype(np.float64)
                    label_key = "classes" if "classes" in arrays.files else "labels"
                    labels = arrays[label_key].astype(np.int64)
                predicted_index = probability.argmax(axis=1)
                confidence = probability[np.arange(probability.shape[0]), predicted_index]
                predicted = labels[predicted_index]
                correct = (predicted == y_true).astype(np.float64)
                indices = np.minimum((confidence * bins).astype(int), bins - 1)
                subject_weight = 1.0 / float(y_true.size)
                for index in range(bins):
                    mask = indices == index
                    weight = float(mask.sum()) * subject_weight
                    if weight <= 0.0:
                        continue
                    bin_weight[index] += weight
                    confidence_sum[index] += float(confidence[mask].sum()) * subject_weight
                    correct_sum[index] += float(correct[mask].sum()) * subject_weight
            for index in range(bins):
                weight = float(bin_weight[index])
                rows.append(
                    {
                        "dataset": dataset,
                        "model": model,
                        "bin": index,
                        "lower": index / bins,
                        "upper": (index + 1) / bins,
                        "subject_equal_weight": weight,
                        "confidence": confidence_sum[index] / weight if weight else np.nan,
                        "accuracy": correct_sum[index] / weight if weight else np.nan,
                    }
                )
    return pd.DataFrame(rows)


def ensure_classification_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    if "accuracy" not in result:
        result["accuracy"] = np.nan
    if "macro_f1" not in result:
        result["macro_f1"] = np.nan
    missing = result["accuracy"].isna() | result["macro_f1"].isna()
    if not missing.any():
        return result
    for artifact_path, indices in result.loc[missing].groupby("probability_artifact").groups.items():
        path = resolve_artifact_path(artifact_path)
        if not path.is_file():
            raise FileNotFoundError(f"missing probability artifact for metric recovery: {path}")
        with np.load(path, allow_pickle=False) as arrays:
            y_true = arrays["y_true"].astype(np.int64)
            label_key = "classes" if "classes" in arrays.files else "labels"
            labels = arrays[label_key].astype(np.int64)
            for index in indices:
                model = str(result.at[index, "model"])
                probability = arrays[f"{model}__probabilities"].astype(np.float64)
                predicted = labels[probability.argmax(axis=1)]
                result.at[index, "accuracy"] = float(np.mean(predicted == y_true))
                result.at[index, "macro_f1"] = macro_f1(y_true, predicted, labels)
    return result


def relocate_artifact_paths(
    frame: pd.DataFrame,
    *,
    artifact_root: Path,
    marker: str,
) -> pd.DataFrame:
    """Map archived absolute paths to the reported in-package artifact tree."""

    result = frame.copy()
    for column in ("result_json", "probability_artifact"):
        if column not in result:
            continue
        result[column] = result[column].map(
            lambda value: relocate_artifact_path(
                value,
                artifact_root=artifact_root,
                marker=marker,
            )
        )
    return result


def relocate_artifact_path(value: Any, *, artifact_root: Path, marker: str) -> Any:
    if pd.isna(value) or not str(value).strip():
        return value
    original = Path(str(value))
    if original.is_file():
        return portable_artifact_path(original)
    parts = list(original.parts)
    if marker not in parts:
        return value
    suffix = parts[parts.index(marker) + 1 :]
    candidate = artifact_root.joinpath(*suffix)
    if not candidate.is_file():
        return value
    return portable_artifact_path(candidate)


def portable_artifact_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return resolved.as_posix()


def resolve_artifact_path(value: Any) -> Path:
    path = Path(str(value))
    return path if path.is_absolute() else PROJECT_ROOT / path


def macro_f1(y_true: np.ndarray, predicted: np.ndarray, labels: np.ndarray) -> float:
    scores = []
    for label in labels:
        true_positive = int(np.sum((y_true == label) & (predicted == label)))
        false_positive = int(np.sum((y_true != label) & (predicted == label)))
        false_negative = int(np.sum((y_true == label) & (predicted != label)))
        denominator = 2 * true_positive + false_positive + false_negative
        scores.append(0.0 if denominator == 0 else 2 * true_positive / denominator)
    return float(np.mean(scores))


def stable_offset(*parts: str) -> int:
    digest = hashlib.sha256("|".join(parts).encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big")


def source_record(path: Path) -> dict[str, Any]:
    return {
        "path": portable_artifact_path(path),
        "bytes": path.stat().st_size,
    }


def render_report(
    payload: dict[str, Any],
    inventory: pd.DataFrame,
    main_table: pd.DataFrame,
    primary: pd.DataFrame,
    tcn_family: pd.DataFrame,
) -> str:
    selected = main_table[
        main_table["model"].isin(
            ["event_lr", "hemodynamic_branch", "fixed_hemodynamic_fusion", TCN_MODEL]
        )
    ]
    return "\n".join(
        [
            "# Manuscript Evidence Summary",
            "",
            f"- Cohorts: `{payload['cohorts']}`",
            f"- Participants: `{payload['subjects']}` (`{payload['patients']}` patients; "
            f"`{payload['healthy_participants']}` healthy participants)",
            f"- Core subject-model rows: `{payload['core_subject_model_rows']}`",
            f"- Three-seed TCN patient rows: `{payload['tcn_patient_rows']}`",
            "- HEFMI patient identities follow the source session metadata.",
            "- HEFMI healthy cohort included: `true`",
            f"- Validation passed: `{payload['passed']}`",
            "",
            "## Cohorts",
            "",
            markdown_table(inventory),
            "",
            "## Core model means",
            "",
            markdown_table(selected),
            "",
            "## Patient primary family",
            "",
            markdown_table(primary),
            "",
            "## Three-seed TCN patient comparisons",
            "",
            markdown_table(tcn_family),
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
    for row in frame.itertuples(index=False, name=None):
        values = [format_value(value) for value in row]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def format_value(value: Any) -> str:
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.6f}"
    return str(value)


if __name__ == "__main__":
    raise SystemExit(main())
