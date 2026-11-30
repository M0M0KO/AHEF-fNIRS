#!/usr/bin/env python3
"""Run one frozen V3.5 outer-fold mechanism-control benchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from threadpoolctl import threadpool_limits

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.v3.analyze_fixed_fusion_paper import (  # noqa: E402
    macro_auc,
    multiclass_brier,
    multiclass_nll,
    probability_matrix,
    top_label_ece,
)
from src.data.hemodynamic_events import load_hemodynamic_event_cache  # noqa: E402
from src.data.preprocessing_qc import PreprocessConfig, TrainOnlyPreprocessor  # noqa: E402
from src.models.mechanism_controls import (  # noqa: E402
    FeatureMlpConfig,
    JointEventFeatureTransform,
    fit_predict_feature_mlp,
    fit_predict_group_calibrated_linear_svm,
    fit_predict_random_forest,
    fit_predict_sgd_log_loss,
    fuse_probabilities,
    permute_temporal_families,
)
from src.models.reliability_gated_hemodynamics import StabilizedHemodynamicContrast  # noqa: E402


DATASETS = {
    "nitrc": "nitrc_stroke_nirs_hrf_events.npz",
    "hefmi_patient": "hefmi_ich_patient_hrf_events.npz",
    "hefmi_healthy": "hefmi_ich_healthy_hrf_events.npz",
    "fine_mi": "fine_mi_hrf_events.npz",
    "shin_2017": "shin_2017_hrf_events.npz",
}
MODEL_ORDER = (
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--test-subject")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument(
        "--cache-root",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "hrf_event_cache",
    )
    parser.add_argument(
        "--v3-4-report-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "reports" / "v3_4_subject_risk_development",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "reports" / "v3_5_mechanism_controls",
    )
    parser.add_argument("--write-task-file", type=Path)
    parser.add_argument("--smoke-subjects", type=int, default=None)
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--rf-trees", type=int, default=300)
    parser.add_argument("--mlp-epochs", type=int, default=100)
    parser.add_argument("--mlp-batch-size", type=int, default=256)
    parser.add_argument("--mlp-device", default="auto")
    parser.add_argument("--ece-bins", type=int, default=10)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.write_task_file is not None:
        write_task_file(args)
        return 0
    if not args.dataset or not args.test_subject:
        raise SystemExit("--dataset and --test-subject are required for a fold run")
    with threadpool_limits(limits=1):
        result_path = run_fold(args)
    print(f"Wrote V3.5 fold result: {result_path}")
    return 0


def write_task_file(args: argparse.Namespace) -> None:
    if args.smoke_subjects is not None and args.smoke_subjects < 1:
        raise SystemExit("--smoke-subjects must be positive")
    rows = []
    for dataset in args.datasets:
        cache = load_hemodynamic_event_cache(args.cache_root / DATASETS[dataset])
        subjects = sorted({str(item["subject"]) for item in cache.matrix.metadata})
        if args.smoke_subjects is not None:
            subjects = subjects[: args.smoke_subjects]
        rows.extend((dataset, subject) for subject in subjects)
    path = args.write_task_file.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(f"{dataset}\t{subject}\n" for dataset, subject in rows),
        encoding="utf-8",
    )
    print(f"Wrote V3.5 task file: {path} ({len(rows)} folds)")


def run_fold(args: argparse.Namespace) -> Path:
    fold_started = time.perf_counter()
    timings: dict[str, float] = {}
    dataset = str(args.dataset)
    test_subject = str(args.test_subject)
    safe_subject = test_subject.replace("/", "_").replace("\\", "_")
    fold_dir = args.output_dir.resolve() / "folds" / dataset / safe_subject
    result_path = fold_dir / "result.json"
    prediction_path = fold_dir / "probabilities.npz"
    if result_path.is_file() and prediction_path.is_file() and not args.force:
        validate_existing_result(result_path, prediction_path)
        print(f"SKIP complete V3.5 fold: {dataset}:{test_subject}")
        return result_path

    cache_path = (args.cache_root / DATASETS[dataset]).resolve()
    cache = load_hemodynamic_event_cache(cache_path)
    matrix = cache.matrix
    subjects = np.asarray([str(item["subject"]) for item in matrix.metadata])
    if test_subject not in set(subjects.tolist()):
        raise KeyError(f"unknown test subject {test_subject!r} for {dataset}")
    train_indices = np.flatnonzero(subjects != test_subject)
    test_indices = np.flatnonzero(subjects == test_subject)
    if np.intersect1d(subjects[train_indices], subjects[test_indices]).size:
        raise RuntimeError("outer subject overlap in V3.5")

    started = time.perf_counter()
    frozen = load_frozen_fold(
        dataset=dataset,
        test_subject=test_subject,
        report_dir=args.v3_4_report_dir.resolve(),
        matrix_y=matrix.y,
        matrix_subjects=subjects,
        test_indices=test_indices,
    )
    timings["load_and_audit_frozen_seconds"] = time.perf_counter() - started
    labels = frozen["labels"]
    y_test = frozen["y_true"]
    event_lr = frozen["event_lr"]
    hemodynamic = frozen["hemodynamic"]
    fixed = frozen["fixed"]

    started = time.perf_counter()
    statistics_preprocessor = TrainOnlyPreprocessor(
        PreprocessConfig(scaling="standard", clip_quantile=0.001)
    )
    statistic_train = statistics_preprocessor.fit_transform(matrix.X_statistics[train_indices])
    statistic_test = statistics_preprocessor.transform(matrix.X_statistics[test_indices])
    statistic_sgd, statistic_sgd_report = fit_predict_sgd_log_loss(
        statistic_train,
        matrix.y[train_indices],
        statistic_test,
        labels=labels,
        seed=args.seed,
    )
    timings["statistic_sgd_seconds"] = time.perf_counter() - started

    started = time.perf_counter()
    permuted_train = permute_temporal_families(
        matrix.X_hrf[train_indices],
        [matrix.metadata[int(index)] for index in train_indices],
        seed=args.seed,
        row_indices=train_indices,
    )
    permuted_test = permute_temporal_families(
        matrix.X_hrf[test_indices],
        [matrix.metadata[int(index)] for index in test_indices],
        seed=args.seed,
        row_indices=test_indices,
    )
    permutation_encoder = StabilizedHemodynamicContrast()
    permutation_train = permutation_encoder.fit_transform(permuted_train)
    permutation_test = permutation_encoder.transform(permuted_test)
    permutation_preprocessor = TrainOnlyPreprocessor(
        PreprocessConfig(scaling="standard", clip_quantile=0.001)
    )
    permutation_train = permutation_preprocessor.fit_transform(permutation_train)
    permutation_test = permutation_preprocessor.transform(permutation_test)
    temporal_permutation, temporal_report = fit_predict_sgd_log_loss(
        permutation_train,
        matrix.y[train_indices],
        permutation_test,
        labels=labels,
        seed=args.seed,
    )
    timings["temporal_permutation_seconds"] = time.perf_counter() - started

    started = time.perf_counter()
    joint_transform = JointEventFeatureTransform()
    joint_train = joint_transform.fit_transform(
        matrix.X_statistics[train_indices],
        matrix.X_hrf[train_indices],
    )
    joint_test = joint_transform.transform(
        matrix.X_statistics[test_indices],
        matrix.X_hrf[test_indices],
    )
    timings["joint_transform_seconds"] = time.perf_counter() - started
    train_groups = subjects[train_indices]
    started = time.perf_counter()
    joint_svm, svm_report = fit_predict_group_calibrated_linear_svm(
        joint_train,
        matrix.y[train_indices],
        train_groups,
        joint_test,
        labels=labels,
        seed=args.seed,
    )
    timings["joint_linear_svm_seconds"] = time.perf_counter() - started
    rf_trees = min(args.rf_trees, 30) if args.smoke else args.rf_trees
    started = time.perf_counter()
    joint_rf, rf_report = fit_predict_random_forest(
        joint_train,
        matrix.y[train_indices],
        joint_test,
        labels=labels,
        seed=args.seed,
        trees=rf_trees,
    )
    timings["joint_random_forest_seconds"] = time.perf_counter() - started
    mlp_epochs = min(args.mlp_epochs, 5) if args.smoke else args.mlp_epochs
    mlp_config = FeatureMlpConfig(
        epochs=mlp_epochs,
        batch_size=args.mlp_batch_size,
        amp=True,
    )
    started = time.perf_counter()
    joint_mlp, mlp_report = fit_predict_feature_mlp(
        joint_train,
        matrix.y[train_indices],
        joint_test,
        labels=labels,
        seed=args.seed,
        device=args.mlp_device,
        config=mlp_config,
    )
    timings["joint_feature_mlp_seconds"] = time.perf_counter() - started

    models = {
        "event_lr": event_lr,
        "hemodynamic_branch": hemodynamic,
        "fixed_hemodynamic_fusion": fixed,
        "temporal_permutation_branch": temporal_permutation,
        "temporal_permutation_fusion": fuse_probabilities(event_lr, temporal_permutation),
        "statistic_sgd_branch": statistic_sgd,
        "statistic_sgd_fusion": fuse_probabilities(event_lr, statistic_sgd),
        "joint_linear_svm": joint_svm,
        "joint_random_forest": joint_rf,
        "joint_feature_mlp": joint_mlp,
    }
    if tuple(models) != MODEL_ORDER:
        raise RuntimeError("V3.5 model order changed unexpectedly")
    metrics = {
        model: score_probabilities(
            y_test,
            probabilities,
            labels,
            ece_bins=args.ece_bins,
        )
        for model, probabilities in models.items()
    }

    fold_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        prediction_path,
        y_true=y_test.astype(np.int64),
        labels=np.asarray(labels, dtype=np.int64),
        source_indices=test_indices.astype(np.int64),
        **{f"{model}__probabilities": values.astype(np.float32) for model, values in models.items()},
    )
    payload = {
        "protocol": "v3_5_post_hoc_mechanism_controls",
        "smoke": bool(args.smoke),
        "dataset": dataset,
        "test_subject": test_subject,
        "seed": int(args.seed),
        "train_subject_count": int(np.unique(subjects[train_indices]).size),
        "test_event_count": int(test_indices.size),
        "class_count": int(len(labels)),
        "models": metrics,
        "training_reports": {
            "statistic_sgd": statistic_sgd_report,
            "temporal_permutation": {
                **temporal_report,
                "permutation": "event-wise within HRF/FIR families",
                "encoder": permutation_encoder.report(),
                "preprocessor": permutation_preprocessor.report(),
            },
            "joint_transform": joint_transform.report(),
            "joint_linear_svm": svm_report,
            "joint_random_forest": rf_report,
            "joint_feature_mlp": mlp_report,
        },
        "timings": {
            **timings,
            "total_seconds": time.perf_counter() - fold_started,
        },
        "frozen_primary_audit": frozen["audit"],
        "artifacts": {
            "probabilities": prediction_path.resolve().as_posix(),
            "probabilities_sha256": file_sha256(prediction_path),
            "cache": cache_path.as_posix(),
            "cache_sha256": file_sha256(cache_path),
            "cache_sidecar_sha256": file_sha256(cache_path.with_suffix(".json")),
            "frozen_probability_sha256": frozen["artifact_sha256"],
            "frozen_score_table_sha256": frozen["score_table_sha256"],
        },
    }
    atomic_json_write(result_path, payload)
    return result_path


def load_frozen_fold(
    *,
    dataset: str,
    test_subject: str,
    report_dir: Path,
    matrix_y: np.ndarray,
    matrix_subjects: np.ndarray,
    test_indices: np.ndarray,
) -> dict[str, Any]:
    score_path = report_dir / f"{dataset}_outer_branch_scores.csv"
    if not score_path.is_file():
        raise FileNotFoundError(f"missing V3.4 branch score table: {score_path}")
    score_frame = pd.read_csv(score_path)
    selected = score_frame[score_frame["test_subject"].astype(str) == test_subject]
    if selected.shape[0] != 1:
        raise RuntimeError(f"expected one V3.4 score row for {dataset}:{test_subject}")
    score_row = selected.iloc[0]
    artifact_name = Path(str(score_row["probability_artifact"])).name
    artifact = report_dir / "outer_probabilities" / dataset / artifact_name
    if not artifact.is_file():
        raise FileNotFoundError(f"missing V3.4 probability artifact: {artifact}")
    with np.load(artifact, allow_pickle=False) as arrays:
        y_true = arrays["y_true"].astype(np.int64)
        labels = arrays["labels"].astype(np.int64)
        raw_baseline = arrays["baseline_probabilities"].astype(np.float32)
        raw_hemodynamic = arrays["hemodynamic_probabilities"].astype(np.float32)
        raw_fixed = arrays["fixed_fusion_probabilities"].astype(np.float32)
        baseline = probability_matrix(raw_baseline)
        hemodynamic = probability_matrix(raw_hemodynamic)
        fixed = probability_matrix(raw_fixed)
        source_indices = arrays["source_indices"].astype(np.int64)
    if not np.array_equal(source_indices, test_indices):
        raise RuntimeError(f"{dataset}:{test_subject} V3.4 source indices do not match current cache")
    if not np.array_equal(matrix_y[source_indices], y_true):
        raise RuntimeError(f"{dataset}:{test_subject} V3.4 targets do not match current cache")
    if set(matrix_subjects[source_indices].tolist()) != {test_subject}:
        raise RuntimeError(f"{dataset}:{test_subject} V3.4 artifact contains another subject")
    expected_fixed = fuse_probabilities(baseline, hemodynamic)
    if not np.allclose(expected_fixed, fixed, atol=2e-7):
        raise RuntimeError(f"{dataset}:{test_subject} frozen fixed fusion is not the 0.5 average")

    checks = {
        "event_lr_bacc": (
            score_probabilities(y_true, baseline, labels, ece_bins=10)["balanced_accuracy"],
            float(score_row["baseline_bacc"]),
        ),
        "hemodynamic_bacc": (
            score_probabilities(y_true, hemodynamic, labels, ece_bins=10)["balanced_accuracy"],
            float(score_row["hemodynamic_bacc"]),
        ),
        "fixed_bacc": (
            score_probabilities(y_true, fixed, labels, ece_bins=10)["balanced_accuracy"],
            float(score_row["fixed_fusion_bacc"]),
        ),
        "event_lr_auc": (
            macro_auc(y_true, baseline, labels),
            float(score_row["baseline_auc"]),
        ),
        "hemodynamic_auc": (
            macro_auc(y_true, hemodynamic, labels),
            float(score_row["hemodynamic_auc"]),
        ),
        "fixed_auc": (
            macro_auc(y_true, fixed, labels),
            float(score_row["fixed_fusion_auc"]),
        ),
        "event_lr_nll": (
            multiclass_nll(y_true, raw_baseline, labels),
            float(score_row["baseline_log_loss"]),
        ),
        "hemodynamic_nll": (
            multiclass_nll(y_true, raw_hemodynamic, labels),
            float(score_row["hemodynamic_log_loss"]),
        ),
        "fixed_nll": (
            multiclass_nll(y_true, raw_fixed, labels),
            float(score_row["fixed_fusion_log_loss"]),
        ),
    }
    for name, (measured, expected) in checks.items():
        if np.isfinite(expected) and not np.isclose(measured, expected, atol=2e-6):
            raise RuntimeError(
                f"{dataset}:{test_subject}:{name} mismatch {measured} != {expected}"
            )
    return {
        "y_true": y_true,
        "labels": labels.tolist(),
        "event_lr": baseline,
        "hemodynamic": hemodynamic,
        "fixed": fixed,
        "artifact_sha256": file_sha256(artifact),
        "score_table_sha256": file_sha256(score_path),
        "audit": {
            "passed": True,
            "source_indices_match": True,
            "target_match": True,
            "fixed_average_match": True,
            "frozen_nll_dtype": "float32",
            "v3_5_comparison_dtype": "float64",
            "metric_checks": sorted(checks),
        },
    }


def score_probabilities(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    labels: list[int] | np.ndarray,
    *,
    ece_bins: int,
) -> dict[str, Any]:
    classes = np.asarray(labels, dtype=np.int64)
    scores = probability_matrix(probabilities)
    predictions = classes[np.argmax(scores, axis=1)]
    values, counts = np.unique(predictions, return_counts=True)
    top_fraction = float(np.max(counts) / predictions.size)
    return {
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predictions)),
        "macro_auc": macro_auc(y_true, scores, classes),
        "nll": multiclass_nll(y_true, scores, classes),
        "brier": multiclass_brier(y_true, scores, classes),
        "ece": top_label_ece(y_true, scores, classes, bins=ece_bins),
        "predicted_counts": {
            str(int(label)): int(count) for label, count in zip(values, counts)
        },
        "predicted_class_count": int(values.size),
        "top_predicted_fraction": top_fraction,
        "collapsed": bool(values.size < classes.size or top_fraction >= 0.9),
    }


def validate_existing_result(result_path: Path, prediction_path: Path) -> None:
    payload = json.loads(result_path.read_text(encoding="utf-8"))
    if payload.get("protocol") != "v3_5_post_hoc_mechanism_controls":
        raise RuntimeError(f"unexpected existing result protocol: {result_path}")
    if set(payload.get("models", {})) != set(MODEL_ORDER):
        raise RuntimeError(f"incomplete existing V3.5 model set: {result_path}")
    with np.load(prediction_path, allow_pickle=False) as arrays:
        expected = {f"{model}__probabilities" for model in MODEL_ORDER}
        if not expected.issubset(arrays.files):
            raise RuntimeError(f"incomplete existing V3.5 probabilities: {prediction_path}")


def atomic_json_write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f"{path.suffix}.tmp")
    temporary.write_text(
        json.dumps(json_ready(payload), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


if __name__ == "__main__":
    raise SystemExit(main())
