#!/usr/bin/env python3
"""Run one AHEF and matched-control leave-one-patient-out fold."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path
from typing import Any

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from threadpoolctl import threadpool_limits


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.hemobasis_dataset import load_hemobasis_event_cache, verify_embedded_payload_hash  # noqa: E402
from src.data.preprocessing_qc import PreprocessConfig, TrainOnlyPreprocessor  # noqa: E402
from src.evaluation.probability_metrics import metrics_from_probabilities  # noqa: E402
from src.models.hemobasis_anchor import hemobasis_anchor_features  # noqa: E402
from src.models.fixed_fusion_anchor import fit_fixed_fusion_anchor  # noqa: E402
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
from src.models.hemodynamic_stabilization import StabilizedHemodynamicContrast  # noqa: E402


DATASETS = ("nitrc_stroke_nirs", "hefmi_ich_patient")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--target-patient", required=True)
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--mode", choices=("formal", "smoke"), default="formal")
    parser.add_argument(
        "--cache-root", type=Path, default=PROJECT_ROOT / "data/processed/ahef_event_cache"
    )
    parser.add_argument(
        "--protocol-manifest",
        type=Path,
        default=PROJECT_ROOT / "configs/ahef_loso_protocol.json",
    )
    parser.add_argument(
        "--output-root", type=Path, default=PROJECT_ROOT / "outputs/ahef_patient_loso"
    )
    parser.add_argument("--mlp-device", default="auto")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest = json.loads(args.protocol_manifest.resolve().read_text(encoding="utf-8"))
    protocol_sha256 = verify_embedded_payload_hash(manifest, field="protocol_sha256")
    if args.mode == "formal" and args.seed != int(manifest["training"]["seed"]):
        raise ValueError("the manuscript AHEF protocol accepts only the specified seed")
    spec = manifest["source_contract"]["datasets"][args.dataset]
    cache_path = args.cache_root.resolve() / str(spec["cache"])
    cache = load_hemobasis_event_cache(cache_path, verify_hashes=True)
    validate_cache(cache, dataset=args.dataset, spec=spec, manifest=manifest)
    with threadpool_limits(limits=1):
        result = run_fold(
            args,
            cache=cache,
            manifest=manifest,
            protocol_sha256=protocol_sha256,
            cache_path=cache_path,
        )
    print(
        f"AHEF {args.dataset} {args.target_patient}: "
        f"event={result['models']['event_lr']['balanced_accuracy']:.4f} "
        f"fusion={result['models']['fixed_hemodynamic_fusion']['balanced_accuracy']:.4f}"
    )
    return 0


def validate_cache(cache: Any, *, dataset: str, spec: dict[str, Any], manifest: dict[str, Any]) -> None:
    if cache.dataset != dataset:
        raise ValueError("cache dataset differs from requested dataset")
    event_reference = manifest["source_contract"]["event_cache_protocol"]
    event_path = PROJECT_ROOT / event_reference["path"]
    event_manifest = json.loads(event_path.read_text(encoding="utf-8"))
    event_sha256 = verify_embedded_payload_hash(event_manifest, field="protocol_sha256")
    if event_sha256 != event_reference["protocol_sha256"]:
        raise ValueError("event cache protocol reference changed")
    if cache.protocol.get("protocol_sha256") != event_sha256:
        raise ValueError("cache protocol differs from the manuscript event protocol")
    patients = sorted({str(row["patient_id"]) for row in cache.matrix.metadata})
    if len(patients) != int(spec["patients"]):
        raise ValueError("patient count changed")
    if cache.matrix.events_loaded != int(spec["events"]):
        raise ValueError("event count changed")
    if sorted(np.unique(cache.matrix.y).astype(int).tolist()) != list(spec["labels"]):
        raise ValueError("cache labels changed")
    identity_path = PROJECT_ROOT / manifest["source_contract"]["identity_reference"]["path"]
    verify_file(identity_path, manifest["source_contract"]["identity_reference"]["sha256"])
    identity = json.loads(identity_path.read_text(encoding="utf-8"))
    expected = sorted(identity["datasets"]["identity_sources"][dataset]["patient_ids"])
    if patients != expected:
        raise ValueError("cache patients differ from the patient identity reference")


def run_fold(
    args: argparse.Namespace,
    *,
    cache: Any,
    manifest: dict[str, Any],
    protocol_sha256: str,
    cache_path: Path,
) -> dict[str, Any]:
    target = str(args.target_patient)
    patients = np.asarray([str(row["patient_id"]) for row in cache.matrix.metadata])
    if target not in set(patients.tolist()):
        raise KeyError(f"unknown target patient {target}")
    run_dir = args.output_root.resolve() / args.dataset / f"test_{target}"
    if args.force and run_dir.exists():
        shutil.rmtree(run_dir)
    if args.resume and (run_dir / "COMPLETED").is_file():
        return json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    if run_dir.exists() and any(run_dir.iterdir()) and not args.resume:
        raise FileExistsError(f"run directory exists: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "FAILED").unlink(missing_ok=True)
    try:
        result = _run_fold_impl(
            args,
            cache=cache,
            manifest=manifest,
            protocol_sha256=protocol_sha256,
            cache_path=cache_path,
        )
    except Exception:
        (run_dir / "FAILED").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    write_json(run_dir / "metrics.json", result)
    (run_dir / "COMPLETED").write_text("ok\n", encoding="ascii")
    return result


def _run_fold_impl(
    args: argparse.Namespace,
    *,
    cache: Any,
    manifest: dict[str, Any],
    protocol_sha256: str,
    cache_path: Path,
) -> dict[str, Any]:
    started = time.perf_counter()
    matrix = cache.matrix
    features = hemobasis_anchor_features(matrix)
    patient_ids = np.asarray([str(row["patient_id"]) for row in matrix.metadata])
    event_ids = np.asarray([str(row["event_key"]) for row in matrix.metadata])
    test = np.flatnonzero(patient_ids == args.target_patient)
    train = np.flatnonzero(patient_ids != args.target_patient)
    if not test.size or not train.size or set(patient_ids[test]) & set(patient_ids[train]):
        raise RuntimeError("invalid outer patient split")
    labels = tuple(int(value) for value in sorted(np.unique(matrix.y).tolist()))

    anchor = fit_fixed_fusion_anchor(
        features.X_statistics[train],
        features.X_hrf[train],
        matrix.y[train],
        labels=labels,
        seed=args.seed,
    )
    anchor_predictions = anchor.predict(
        features.X_statistics[test], features.X_hrf[test]
    )
    event_lr = anchor_predictions["event_lr"]
    hemodynamic = anchor_predictions["classical_hemodynamic"]
    fixed = anchor_predictions["fixed_fusion"]

    preprocess = TrainOnlyPreprocessor(PreprocessConfig(scaling="standard", clip_quantile=0.001))
    statistics_train = preprocess.fit_transform(features.X_statistics[train])
    statistics_test = preprocess.transform(features.X_statistics[test])
    statistic_sgd, statistic_report = fit_predict_sgd_log_loss(
        statistics_train, matrix.y[train], statistics_test, labels=labels, seed=args.seed
    )

    permutation_metadata = [permutation_identity(row) for row in matrix.metadata]
    permuted_train = permute_temporal_families(
        features.X_hrf[train],
        [permutation_metadata[int(index)] for index in train],
        seed=args.seed,
        row_indices=train,
    )
    permuted_test = permute_temporal_families(
        features.X_hrf[test],
        [permutation_metadata[int(index)] for index in test],
        seed=args.seed,
        row_indices=test,
    )
    permutation_encoder = StabilizedHemodynamicContrast()
    permutation_train = permutation_encoder.fit_transform(permuted_train)
    permutation_test = permutation_encoder.transform(permuted_test)
    permutation_preprocess = TrainOnlyPreprocessor(
        PreprocessConfig(scaling="standard", clip_quantile=0.001)
    )
    permutation_train = permutation_preprocess.fit_transform(permutation_train)
    permutation_test = permutation_preprocess.transform(permutation_test)
    temporal_permutation, temporal_report = fit_predict_sgd_log_loss(
        permutation_train,
        matrix.y[train],
        permutation_test,
        labels=labels,
        seed=args.seed,
    )

    joint_transform = JointEventFeatureTransform()
    joint_train = joint_transform.fit_transform(
        features.X_statistics[train], features.X_hrf[train]
    )
    joint_test = joint_transform.transform(
        features.X_statistics[test], features.X_hrf[test]
    )
    svm, svm_report = fit_predict_group_calibrated_linear_svm(
        joint_train,
        matrix.y[train],
        patient_ids[train],
        joint_test,
        labels=labels,
        seed=args.seed,
    )
    trees = 30 if args.mode == "smoke" else int(manifest["training"]["random_forest_trees"])
    random_forest, rf_report = fit_predict_random_forest(
        joint_train,
        matrix.y[train],
        joint_test,
        labels=labels,
        seed=args.seed,
        trees=trees,
    )
    mlp_epochs = 3 if args.mode == "smoke" else int(manifest["training"]["feature_mlp_epochs"])
    mlp, mlp_report = fit_predict_feature_mlp(
        joint_train,
        matrix.y[train],
        joint_test,
        labels=labels,
        seed=args.seed,
        device=args.mlp_device,
        config=FeatureMlpConfig(
            epochs=mlp_epochs,
            batch_size=int(manifest["training"]["feature_mlp_batch_size"]),
            amp=True,
        ),
    )
    models = {
        "event_lr": event_lr,
        "hemodynamic_branch": hemodynamic,
        "fixed_hemodynamic_fusion": fixed,
        "temporal_permutation_branch": temporal_permutation,
        "temporal_permutation_fusion": fuse_probabilities(event_lr, temporal_permutation),
        "statistic_sgd_branch": statistic_sgd,
        "statistic_sgd_fusion": fuse_probabilities(event_lr, statistic_sgd),
        "joint_linear_svm": svm,
        "joint_random_forest": random_forest,
        "joint_feature_mlp": mlp,
    }
    if list(models) != list(manifest["models"]):
        raise RuntimeError("model order differs from the manuscript protocol")
    y_true = matrix.y[test].astype(np.int64)
    metrics = {
        model: metric_record(y_true, probability, labels=labels)
        for model, probability in models.items()
    }
    run_dir = args.output_root.resolve() / args.dataset / f"test_{args.target_patient}"
    prediction_path = run_dir / "probabilities.npz"
    np.savez_compressed(
        prediction_path,
        y_true=y_true,
        classes=np.asarray(labels, dtype=np.int64),
        event_ids=event_ids[test],
        patient_ids=patient_ids[test],
        **{f"{model}__probabilities": value.astype(np.float32) for model, value in models.items()},
    )
    return {
        "protocol": manifest["protocol_id"],
        "protocol_sha256": protocol_sha256,
        "dataset": args.dataset,
        "target_patient": str(args.target_patient),
        "seed": int(args.seed),
        "mode": args.mode,
        "train_patient_count": int(np.unique(patient_ids[train]).size),
        "test_event_count": int(test.size),
        "classes": list(labels),
        "models": metrics,
        "training_reports": {
            "anchor": anchor.report(),
            "statistic_sgd": statistic_report,
            "temporal_permutation": temporal_report,
            "joint_transform": joint_transform.report(),
            "joint_linear_svm": svm_report,
            "joint_random_forest": rf_report,
            "joint_feature_mlp": mlp_report,
        },
        "artifacts": {
            "cache": cache_path.as_posix(),
            "cache_sha256": file_sha256(cache_path),
            "cache_sidecar_sha256": file_sha256(cache_path.with_suffix(".json")),
            "probabilities": prediction_path.as_posix(),
            "probabilities_sha256": file_sha256(prediction_path),
        },
        "wall_seconds": time.perf_counter() - started,
    }


def metric_record(y_true: np.ndarray, probabilities: np.ndarray, *, labels: tuple[int, ...]) -> dict[str, Any]:
    values = metrics_from_probabilities(y_true, probabilities, classes=labels)
    return {
        "accuracy": float(values["accuracy"]),
        "balanced_accuracy": float(values["balanced_accuracy"]),
        "macro_f1": float(values["macro_f1"]),
        "macro_auc": float(values["macro_ovr_auc"]),
        "nll": float(values["negative_log_likelihood"]),
        "brier": float(values["brier"]),
        "ece": float(values["ece"]),
        "predicted_class_count": int(values["predicted_class_count"]),
        "top_predicted_fraction": float(values["top_predicted_fraction"]),
        "collapsed": bool(values["collapsed"]),
    }


def permutation_identity(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "record": str(row.get("record_id", "")),
        "subject": str(row.get("patient_id", "")),
        "session": str(row.get("session_id", "")),
        "event_onset": row.get("event_onset"),
        "trial_index": row.get("trial_index"),
        "start": row.get("event_start"),
        "end": row.get("event_end"),
    }


def verify_file(path: Path, expected: str) -> None:
    observed = file_sha256(path)
    if observed != str(expected):
        raise ValueError(f"file hash mismatch for {path}: {observed} != {expected}")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


if __name__ == "__main__":
    raise SystemExit(main())
