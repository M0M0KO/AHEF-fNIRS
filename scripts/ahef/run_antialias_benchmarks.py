#!/usr/bin/env python3
"""Fit only the three missing benchmarks on the existing filtered cache."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
from threadpoolctl import threadpool_limits
from src.data.hemobasis_dataset import load_hemobasis_event_cache
from src.models.hemobasis_anchor import hemobasis_anchor_features
from src.models.mechanism_controls import (
    FeatureMlpConfig, JointEventFeatureTransform, fit_predict_feature_mlp,
    fit_predict_group_calibrated_linear_svm, fit_predict_random_forest,
)
from scripts.manuscript.run_ahef_loso import metric_record
from scripts.ahef.run_antialias_sensitivity import write_json, file_hash

MODELS = ("joint_linear_svm", "joint_random_forest", "joint_feature_mlp")
MODEL_SOURCE_SHA256 = "69e685faeffdcc0632944c9da9c01f0ef9a48eecc385023a1f7b3efab588d3ae"


def model_settings(model):
    if model == "joint_linear_svm":
        return {"seed": 2024, "C": 1.0, "penalty": "l2", "loss": "squared_hinge",
                "class_weight": "balanced", "dual": False, "max_iter": 10000, "tol": 1e-4,
                "calibration": "sigmoid", "group_folds": 3, "ensemble": True}
    if model == "joint_random_forest":
        return {"seed": 2024, "trees": 300, "class_weight": "balanced_subsample",
                "min_samples_leaf": 2, "max_features": "sqrt", "n_jobs": 1}
    if model == "joint_feature_mlp":
        return {"seed": 2024, "device": "cuda", **asdict(FeatureMlpConfig())}
    raise ValueError(model)


def id_hash(values):
    return hashlib.sha256("\n".join(str(value) for value in values).encode()).hexdigest()


def validate_saved(folder, expected=None):
    config_path = folder / "run_config.json"
    result = json.loads((folder / "metrics.json").read_text())
    config = json.loads(config_path.read_text())
    if expected is not None and config != expected:
        raise ValueError(f"resume configuration mismatch: {folder}")
    assert result["run_config_sha256"] == file_hash(config_path)
    prediction = folder / "probabilities.npz"
    assert result["predictions_sha256"] == file_hash(prediction)
    with np.load(prediction, allow_pickle=False) as data:
        assert set(data["patient_ids"].astype(str)) == {config["patient"]}
        assert id_hash(data["event_ids"].astype(str)) == config["test_event_order_sha256"]
        metrics = metric_record(data["y_true"], data["probabilities"], labels=tuple(data["classes"].tolist()))
    for metric, value in metrics.items():
        if isinstance(value, (float, int)) and isinstance(result["metrics"].get(metric), (float, int)):
            assert abs(value - result["metrics"][metric]) < 1e-7, (folder, metric)
    return config, result, metrics


def fit_fold(task):
    cache_path, output_root, model, patient, cache_sha256 = task
    cache_path, output_root = Path(cache_path), Path(output_root)
    folder = output_root / "benchmarks" / model / patient
    folder.mkdir(parents=True, exist_ok=True)
    started = time.time()
    assert file_hash(ROOT / "src/models/mechanism_controls.py") == MODEL_SOURCE_SHA256
    cache = load_hemobasis_event_cache(cache_path)
    matrix = cache.matrix
    subjects = np.asarray([row["patient_id"] for row in matrix.metadata]).astype(str)
    assert patient in set(subjects)
    train, test = np.flatnonzero(subjects != patient), np.flatnonzero(subjects == patient)
    labels = tuple(sorted(np.unique(matrix.y).tolist()))
    ids = np.asarray([row["event_key"] for row in matrix.metadata]).astype(str)
    channels = len(matrix.channel_names)
    config = {"protocol": "ahef_filtered_benchmarks_v1", "patient": patient, "model": model,
              "cache_sha256": cache_sha256, "event_protocol_sha256": cache.protocol["protocol_sha256"],
              "train_patients": sorted(set(subjects[train])), "test_patients": [patient],
              "train_events": len(train), "test_events": len(test), "classes": list(labels),
              "train_event_order_sha256": id_hash(ids[train]), "test_event_order_sha256": id_hash(ids[test]),
              "statistics_dimension": 12*channels, "hemodynamic_dimension": 16*(channels+2),
              "joint_dimension": 28*channels+32, "settings": model_settings(model),
              "model_source_sha256": MODEL_SOURCE_SHA256}
    config = json.loads(json.dumps(config))
    assert len(config["train_patients"]) == 14 and patient not in config["train_patients"]
    if (folder / "COMPLETED").exists():
        validate_saved(folder, config)
        return {"model": model, "patient": patient, "state": "reused_verified"}
    write_json(folder / "run_config.json", config)
    with threadpool_limits(limits=1):
        features = hemobasis_anchor_features(matrix)
        transform = JointEventFeatureTransform()
        x_train = transform.fit_transform(features.X_statistics[train], features.X_hrf[train])
        x_test = transform.transform(features.X_statistics[test], features.X_hrf[test])
        assert x_train.shape == (len(train), config["joint_dimension"])
        assert x_test.shape == (len(test), config["joint_dimension"])
        if model == "joint_linear_svm":
            probabilities, report = fit_predict_group_calibrated_linear_svm(
                x_train, matrix.y[train], subjects[train], x_test, labels=labels, seed=2024)
        elif model == "joint_random_forest":
            probabilities, report = fit_predict_random_forest(
                x_train, matrix.y[train], x_test, labels=labels, seed=2024, trees=300)
        else:
            probabilities, report = fit_predict_feature_mlp(
                x_train, matrix.y[train], x_test, labels=labels, seed=2024,
                device="cuda", config=FeatureMlpConfig())
            assert report["device"].startswith("cuda") and report["amp_bfloat16"]
        probabilities = probabilities.astype(np.float32)
        metrics = metric_record(matrix.y[test], probabilities, labels=labels)
    prediction = folder / "probabilities.npz"
    with prediction.with_suffix(".partial").open("wb") as stream:
        np.savez_compressed(stream, y_true=matrix.y[test], classes=np.array(labels),
                            patient_ids=subjects[test], event_ids=ids[test], probabilities=probabilities)
    prediction.with_suffix(".partial").replace(prediction)
    write_json(folder / "metrics.json", {"model": model, "patient": patient, "metrics": metrics,
        "training_report": report, "transform_report": transform.report(),
        "run_config_sha256": file_hash(folder / "run_config.json"),
        "predictions_sha256": file_hash(prediction), "wall_seconds": time.time()-started,
        "packages": {name: importlib.metadata.version(name) for name in
                     ("numpy", "scipy", "scikit-learn", "torch")}})
    validate_saved(folder, config)
    (folder / "COMPLETED").write_text("ok\n")
    return {"model": model, "patient": patient, "state": "run_verified",
            "wall_seconds": time.time()-started}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lane", choices=("cpu", "mlp"), required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    cache_path = args.cache_root / "nitrc_stroke_nirs.npz"
    expected = json.loads((args.run_root / "cache_acceptance.json").read_text())["filtered_cache_sha256"]
    assert file_hash(cache_path) == expected
    cache = load_hemobasis_event_cache(cache_path)
    patients = sorted({row["patient_id"] for row in cache.matrix.metadata})
    assert len(patients) == 15 and cache.matrix.events_loaded == 10592
    models = MODELS[:2] if args.lane == "cpu" else MODELS[2:]
    tasks = [(str(cache_path), str(args.run_root), model, patient, expected)
             for model in models for patient in patients]
    if args.lane == "cpu":
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(fit_fold, task) for task in tasks]
            for count, future in enumerate(as_completed(futures), 1):
                result = future.result()
                write_json(args.run_root / f"benchmark_{args.lane}_progress.json",
                           {"completed": count, "total": len(tasks), "last": result, "updated_unix": time.time()})
                print(json.dumps({"completed": count, "total": len(tasks), **result}), flush=True)
    else:
        for count, task in enumerate(tasks, 1):
            result = fit_fold(task)
            write_json(args.run_root / "benchmark_mlp_progress.json",
                       {"completed": count, "total": len(tasks), "last": result, "updated_unix": time.time()})
            print(json.dumps({"completed": count, "total": len(tasks), **result}), flush=True)


if __name__ == "__main__":
    main()
