#!/usr/bin/env python3
"""Isolated NITRC anti-alias cache and fixed-procedure sensitivity batch."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
from threadpoolctl import threadpool_limits
from src.data.antialias import FILTER_SPEC, antialias_recording, filter_report
from src.data.hemobasis_dataset import (
    SessionForwardSplit, build_hemobasis_cache_matrix, save_hemobasis_event_cache,
    canonical_payload_sha256, load_hemobasis_event_cache,
    HemoBasisEventCache, HemoBasisEventMatrix, _array_sha256,
)
from scripts.ahef.run_sensitivity_analyses import load_analysis_cache
from scripts.manuscript.run_ahef_loso import metric_record, permutation_identity
from src.models.hemobasis_anchor import hemobasis_anchor_features
from src.models.fixed_fusion_anchor import fit_fixed_fusion_anchor
from src.models.mechanism_controls import fit_predict_sgd_log_loss, fuse_probabilities, permute_temporal_families
from src.models.hemodynamic_stabilization import StabilizedHemodynamicContrast
from src.data.preprocessing_qc import PreprocessConfig, TrainOnlyPreprocessor

DATASET = "nitrc_stroke_nirs"


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def file_hash(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def seal(value):
    value = dict(value)
    value.pop("protocol_sha256", None)
    value["protocol_sha256"] = canonical_payload_sha256(value)
    return value


def load_original(path):
    payload = json.loads(path.with_suffix(".json").read_text())
    if payload.get("cache_format") != "v8_hemobasis_event_cache_1":
        return load_analysis_cache(path)
    with np.load(path, allow_pickle=False) as arrays:
        values = {name: arrays[name] for name in ("X_raw", "X_basis", "y", "record_index")}
        for name, value in values.items():
            if _array_sha256(value) != payload["array_sha256"][name]:
                raise ValueError(f"legacy array hash differs: {name}")
        records = arrays["records"].tolist()
        matrix = HemoBasisEventMatrix(
            X_raw=values["X_raw"], X_basis=values["X_basis"], y=values["y"],
            metadata=payload["metadata"], channel_names=arrays["channel_names"].tolist(),
            response_times_s=arrays["response_times_s"],
            basis_block_names=arrays["basis_block_names"].tolist(), records_loaded=len(records))
    return HemoBasisEventCache(path=path, dataset=payload["dataset"], matrix=matrix,
                               records=records, record_index=values["record_index"], protocol=payload["protocol"])


def make_protocols(output):
    original = json.loads((ROOT / "configs/ahef_event_cache_protocol.json").read_text())
    event = seal({**original, "protocol_id": "ahef_nitrc_antialias_20261129_v1",
                  "status": "FIXED_BEFORE_OUTCOME_INSPECTION",
                  "parent_protocol_sha256": original["protocol_sha256"],
                  "antialias": FILTER_SPEC,
                  "split_sha256": SessionForwardSplit.load(ROOT / "data/splits/nitrc_patient_identity.json").split_sha256})
    write_json(output / "event_protocol.json", event)
    tcn = json.loads((ROOT / "configs/multiscale_tcn_protocol.json").read_text())
    identity = tcn["datasets"]["identity_reference"]
    previous_identity_hash = identity["sha256"]
    identity["sha256"] = file_hash(ROOT / identity["path"])
    tcn = seal({**tcn, "protocol_id": "multiscale_tcn_antialias_20261129_v1",
                "status": "ANTIALIAS_INPUT_SENSITIVITY",
                "parent_protocol_sha256": tcn["protocol_sha256"],
                "antialias_event_protocol_sha256": event["protocol_sha256"],
                "parent_identity_reference_sha256": previous_identity_hash,
                "identity_reference_note": "Reference the current portable identity file; patient/event membership checked against original cache arrays."})
    write_json(output / "tcn_protocol.json", tcn)
    return event


def build_cache(args):
    output, cache_root = args.output_root.resolve(), args.cache_root.resolve()
    protocol = make_protocols(output)
    if (cache_root / f"{DATASET}.npz").exists():
        raise FileExistsError("filtered cache already exists; preserve it and use another run ID")
    split = SessionForwardSplit.load(ROOT / "data/splits/nitrc_patient_identity.json")
    print("Rebuilding original cache for exact-array comparison", flush=True)
    baseline, records, indices = build_hemobasis_cache_matrix(split, raw_root=args.raw_root)
    original = load_original(args.original_cache)
    # Compare by immutable event identity; legacy cache ordering is also recorded.
    original_ids = [row["event_key"] for row in original.matrix.metadata]
    baseline_ids = [row["event_key"] for row in baseline.metadata]
    if len(set(original_ids)) != len(original_ids) or set(original_ids) != set(baseline_ids):
        raise ValueError("rebuilt original event identities differ")
    position = {key: index for index, key in enumerate(baseline_ids)}
    reorder = np.array([position[key] for key in original_ids])
    audit = {}
    for name in ("X_raw", "X_basis", "y"):
        current, retained = getattr(baseline, name)[reorder], getattr(original.matrix, name)
        equal = bool(np.array_equal(current, retained))
        audit[name] = {"exact_array_equal": equal,
                       "max_absolute_difference": float(np.max(np.abs(current-retained)))}
        if not equal:
            write_json(output / "baseline_array_audit.json", audit)
            raise ValueError(f"original cache mismatch: {name}")
    write_json(output / "baseline_array_audit.json", audit)
    print("Original arrays match exactly; filtering continuous recordings", flush=True)
    filtered, filtered_records, filtered_indices = build_hemobasis_cache_matrix(
        split, raw_root=args.raw_root, nitrc_recording_transform=antialias_recording)
    if (filtered.metadata != baseline.metadata or not np.array_equal(filtered.y, baseline.y)
            or records != filtered_records or not np.array_equal(indices, filtered_indices)
            or not np.array_equal(filtered.response_times_s, baseline.response_times_s)):
        raise ValueError("anti-alias changed event identity, labels, order or grid")
    # Preserve original row order, including deterministic temporal-mapping inputs.
    filtered = replace(filtered, X_raw=filtered.X_raw[reorder], X_basis=filtered.X_basis[reorder],
                       y=filtered.y[reorder], metadata=original.matrix.metadata)
    path = cache_root / f"{DATASET}.npz"
    save_hemobasis_event_cache(path, matrix=filtered, records=original.records,
                              record_index=original.record_index, dataset=DATASET, protocol=protocol)
    report = filter_report(15.625)
    assert report["measured_passband_loss_db"] <= 0.1
    assert report["measured_stopband_attenuation_db"] >= 60
    write_json(output / "cache_acceptance.json", {
        "baseline_arrays": audit, "filter": report, "events": filtered.events_loaded,
        "patients": len(split.patients), "records": filtered.records_loaded,
        "event_ids_labels_order_grid_unchanged": True,
        "original_cache_sha256": file_hash(args.original_cache),
        "filtered_cache_sha256": file_hash(path), "protocol_sha256": protocol["protocol_sha256"],
        "created_unix": time.time(),
    })
    print(json.dumps({"cache": str(path), "events": filtered.events_loaded}), flush=True)


def core_fold(task):
    cache_path, output, patient = task
    output = Path(output) / patient
    if (output / "COMPLETED").exists():
        return patient
    output.mkdir(parents=True, exist_ok=True)
    started = time.time()
    cache = load_hemobasis_event_cache(Path(cache_path))
    matrix = cache.matrix
    features = hemobasis_anchor_features(matrix)
    subjects = np.array([row["patient_id"] for row in matrix.metadata])
    train, test = np.flatnonzero(subjects != patient), np.flatnonzero(subjects == patient)
    labels = tuple(sorted(np.unique(matrix.y).tolist()))
    with threadpool_limits(limits=1):
        anchor = fit_fixed_fusion_anchor(features.X_statistics[train], features.X_hrf[train],
                                        matrix.y[train], labels=labels, seed=2024)
        predictions = anchor.predict(features.X_statistics[test], features.X_hrf[test])
        event = predictions["event_lr"]
        scaler = TrainOnlyPreprocessor(PreprocessConfig(scaling="standard", clip_quantile=0.001))
        stat_train = scaler.fit_transform(features.X_statistics[train])
        stat_test = scaler.transform(features.X_statistics[test])
        stat, stat_report = fit_predict_sgd_log_loss(stat_train, matrix.y[train], stat_test, labels=labels, seed=2024)
        ids = [permutation_identity(row) for row in matrix.metadata]
        shuffled = [permute_temporal_families(features.X_hrf[ix], [ids[i] for i in ix],
                                             seed=2024, row_indices=ix) for ix in (train, test)]
        encoder = StabilizedHemodynamicContrast()
        encoded_train, encoded_test = encoder.fit_transform(shuffled[0]), encoder.transform(shuffled[1])
        scaler_h = TrainOnlyPreprocessor(PreprocessConfig(scaling="standard", clip_quantile=0.001))
        perm, perm_report = fit_predict_sgd_log_loss(scaler_h.fit_transform(encoded_train), matrix.y[train],
                                                    scaler_h.transform(encoded_test), labels=labels, seed=2024)
        models = {"event_lr": event, "hemodynamic_branch": predictions["classical_hemodynamic"],
                  "fixed_hemodynamic_fusion": predictions["fixed_fusion"],
                  "temporal_permutation_branch": perm, "temporal_permutation_fusion": fuse_probabilities(event, perm),
                  "statistic_sgd_branch": stat, "statistic_sgd_fusion": fuse_probabilities(event, stat)}
    np.savez_compressed(output / "probabilities.npz", y_true=matrix.y[test], classes=labels,
                        patient_ids=subjects[test], event_ids=np.array([matrix.metadata[i]["event_key"] for i in test]),
                        **{name + "__probabilities": value.astype(np.float32) for name, value in models.items()})
    write_json(output / "metrics.json", {
        "patient": patient, "train_patients": 14, "events": len(test), "seed": 2024,
        "cache_sha256": file_hash(cache_path), "event_protocol": cache.protocol,
        "models": {name: metric_record(matrix.y[test], value, labels=labels) for name, value in models.items()},
        "training_reports": {"anchor": anchor.report(), "statistic_sgd": stat_report, "permutation": perm_report},
        "wall_seconds": time.time()-started,
    })
    (output / "COMPLETED").write_text("ok\n")
    return patient


def sensitivity_fold(task):
    cache_root, output, patient = task
    command = [sys.executable, "-B", str(ROOT / "scripts/ahef/run_sensitivity_analyses.py"),
               "--dataset", DATASET, "--test-subject", patient, "--cache-root", cache_root,
               "--output-dir", output]
    subprocess.run(command, check=True)
    return patient


def run_folds(args):
    cache_path = args.cache_root.resolve() / f"{DATASET}.npz"
    cache = load_hemobasis_event_cache(cache_path)
    patients = sorted({row["patient_id"] for row in cache.matrix.metadata})
    if args.stage == "core":
        tasks = [(str(cache_path), str(args.output_root.resolve() / "core"), patient) for patient in patients]
        worker = core_fold
    else:
        tasks = [(str(args.cache_root.resolve()), str(args.output_root.resolve() / "sensitivity"), patient) for patient in patients]
        worker = sensitivity_fold
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(worker, task) for task in tasks]
        for count, future in enumerate(as_completed(futures), 1):
            patient = future.result()
            write_json(args.output_root / f"{args.stage}_progress.json",
                       {"completed": count, "total": len(patients), "last_patient": patient, "updated_unix": time.time()})
            print(f"{args.stage}: {count}/{len(patients)} {patient}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("build", "core", "sensitivity"), required=True)
    parser.add_argument("--raw-root", type=Path)
    parser.add_argument("--original-cache", type=Path)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.stage == "build":
        build_cache(args)
    else:
        run_folds(args)


if __name__ == "__main__":
    main()
