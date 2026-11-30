#!/usr/bin/env python3
"""Run one outer-fold AHEF sensitivity analysis."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Sequence

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from sklearn.linear_model import LogisticRegression, SGDClassifier
from threadpoolctl import threadpool_limits

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.ahef.run_mechanism_controls import score_probabilities  # noqa: E402
from src.data.hemobasis_dataset import (  # noqa: E402
    HemoBasisEventCache,
    HemoBasisEventMatrix,
    _array_sha256,
    load_hemobasis_event_cache,
)
from src.data.preprocessing_qc import PreprocessConfig, TrainOnlyPreprocessor  # noqa: E402
from src.models.hemobasis_anchor import hemobasis_anchor_features  # noqa: E402
from src.models.baselines import align_score_columns, predict_score_matrix  # noqa: E402
from src.models.mechanism_controls import fuse_probabilities, permute_temporal_families  # noqa: E402
from src.models.hemodynamic_stabilization import StabilizedHemodynamicContrast  # noqa: E402


DATASETS = {
    "nitrc_stroke_nirs": "nitrc_stroke_nirs.npz",
    "hefmi_ich_patient": "hefmi_ich_patient.npz",
    "hefmi_ich_healthy": "hefmi_ich_healthy.npz",
}
PATIENT_DATASETS = ("nitrc_stroke_nirs", "hefmi_ich_patient")
PERMUTATION_DATASETS = (*PATIENT_DATASETS, "hefmi_ich_healthy")
MODEL_SEEDS = (2024, 2025, 2026)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--test-subject")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(PATIENT_DATASETS))
    parser.add_argument(
        "--cache-root",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "ahef_event_cache",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "temp" / "sensitivity_analysis",
    )
    parser.add_argument("--write-task-file", type=Path)
    parser.add_argument("--model-seeds", nargs="+", type=int, default=list(MODEL_SEEDS))
    parser.add_argument("--permutation-repeats", type=int, default=50)
    parser.add_argument("--permutation-seed-start", type=int, default=7000)
    parser.add_argument("--skip-permutation", action="store_true")
    parser.add_argument("--ece-bins", type=int, default=10)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.write_task_file is not None:
        write_task_file(args)
        return 0
    if not args.dataset or not args.test_subject:
        raise SystemExit("--dataset and --test-subject are required for a fold run")
    if args.permutation_repeats < 1:
        raise SystemExit("--permutation-repeats must be positive")
    with threadpool_limits(limits=1):
        path = run_fold(args)
    print(f"Wrote sensitivity-analysis result: {path}")
    return 0


def write_task_file(args: argparse.Namespace) -> None:
    rows: list[tuple[str, str]] = []
    for dataset in args.datasets:
        cache = load_analysis_cache(args.cache_root / DATASETS[dataset])
        subjects = sorted({str(item["patient_id"]) for item in cache.matrix.metadata})
        rows.extend((dataset, subject) for subject in subjects)
    path = args.write_task_file.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{d}\t{s}\n" for d, s in rows), encoding="utf-8")
    print(f"Wrote sensitivity-analysis task file: {path} ({len(rows)} folds)")


def run_fold(args: argparse.Namespace) -> Path:
    dataset = str(args.dataset)
    test_subject = str(args.test_subject)
    safe_subject = test_subject.replace("/", "_").replace("\\", "_")
    result_path = args.output_dir.resolve() / "folds" / dataset / safe_subject / "result.json"
    if result_path.is_file() and not args.force:
        payload = json.loads(result_path.read_text(encoding="utf-8"))
        if payload.get("protocol") != "ahef_sensitivity_analysis_1":
            raise RuntimeError(f"unexpected existing protocol: {result_path}")
        print(f"SKIP complete sensitivity fold: {dataset}:{test_subject}")
        return result_path

    cache = load_analysis_cache(args.cache_root / DATASETS[dataset])
    matrix = cache.matrix
    features = hemobasis_anchor_features(matrix)
    subjects = np.asarray([str(item["patient_id"]) for item in matrix.metadata])
    train_indices = np.flatnonzero(subjects != test_subject)
    test_indices = np.flatnonzero(subjects == test_subject)
    if not test_indices.size:
        raise KeyError(f"unknown test subject {test_subject!r} for {dataset}")
    labels = tuple(int(value) for value in sorted(np.unique(matrix.y).tolist()))
    y_train = matrix.y[train_indices]
    y_test = matrix.y[test_indices]

    event_weighted = fit_event_probabilities(
        features.X_statistics[train_indices], y_train, features.X_statistics[test_indices],
        labels=labels, class_weight="balanced", seed=2024,
    )

    seed_rows: list[dict[str, Any]] = []
    aligned_by_seed: dict[int, np.ndarray] = {}
    for seed in args.model_seeds:
        hemo = fit_hemodynamic_probabilities(
            features.X_hrf[train_indices], y_train, features.X_hrf[test_indices],
            labels=labels, class_weight="balanced", seed=seed,
        )
        aligned_by_seed[int(seed)] = hemo
        for model, probabilities in (
            ("event_lr", event_weighted),
            ("hemodynamic_branch", hemo),
            ("ahef", fuse_probabilities(event_weighted, hemo)),
        ):
            seed_rows.append(metric_row(model=model, seed=seed, y=y_test, probabilities=probabilities, labels=labels, bins=args.ece_bins))

    reference_hemo = aligned_by_seed[2024] if 2024 in aligned_by_seed else aligned_by_seed[int(args.model_seeds[0])]
    reference_ahef = fuse_probabilities(event_weighted, reference_hemo)

    ablation_rows: list[dict[str, Any]] = []
    for variant in ("full", "hrf_only", "fir_only", "hbo_only", "hbr_only", "no_stabilization"):
        train_view, test_view, n_blocks, n_modalities, stabilize = representation_view(
            features.X_hrf[train_indices], features.X_hrf[test_indices], variant
        )
        hemo = fit_hemodynamic_probabilities(
            train_view, y_train, test_view, labels=labels, class_weight="balanced", seed=2024,
            n_blocks=n_blocks, n_modalities=n_modalities, stabilize=stabilize,
        )
        for model, probabilities in (
            ("hemodynamic_branch", hemo),
            ("ahef", fuse_probabilities(event_weighted, hemo)),
        ):
            ablation_rows.append(metric_row(model=model, variant=variant, y=y_test, probabilities=probabilities, labels=labels, bins=args.ece_bins))

    event_unweighted = fit_event_probabilities(
        features.X_statistics[train_indices], y_train, features.X_statistics[test_indices],
        labels=labels, class_weight=None, seed=2024,
    )
    hemo_unweighted = fit_hemodynamic_probabilities(
        features.X_hrf[train_indices], y_train, features.X_hrf[test_indices],
        labels=labels, class_weight=None, seed=2024,
    )
    priors = empirical_priors(y_train, labels)
    balance_probabilities = {
        "weighted_event_lr": event_weighted,
        "weighted_hemodynamic": reference_hemo,
        "weighted_ahef": reference_ahef,
        "unweighted_event_lr": event_unweighted,
        "unweighted_hemodynamic": hemo_unweighted,
        "unweighted_ahef": fuse_probabilities(event_unweighted, hemo_unweighted),
        "prior_corrected_event_lr": prior_correct(event_weighted, priors),
        "prior_corrected_hemodynamic": prior_correct(reference_hemo, priors),
        "prior_corrected_ahef": prior_correct(reference_ahef, priors),
    }
    balance_rows = [
        metric_row(model=model, y=y_test, probabilities=probabilities, labels=labels, bins=args.ece_bins)
        for model, probabilities in balance_probabilities.items()
    ]

    permutation_rows: list[dict[str, Any]] = []
    run_permutation = dataset in PERMUTATION_DATASETS and not args.skip_permutation
    if run_permutation:
        train_metadata = [permutation_identity(matrix.metadata[int(index)]) for index in train_indices]
        test_metadata = [permutation_identity(matrix.metadata[int(index)]) for index in test_indices]
        for permutation_seed in range(
            int(args.permutation_seed_start),
            int(args.permutation_seed_start) + int(args.permutation_repeats),
        ):
            permuted_train = permute_temporal_families(
                features.X_hrf[train_indices], train_metadata, seed=permutation_seed, row_indices=train_indices
            )
            permuted_test = permute_temporal_families(
                features.X_hrf[test_indices], test_metadata, seed=permutation_seed, row_indices=test_indices
            )
            permuted_hemo = fit_hemodynamic_probabilities(
                permuted_train, y_train, permuted_test,
                labels=labels, class_weight="balanced", seed=2024,
            )
            permuted_fusion = fuse_probabilities(event_weighted, permuted_hemo)
            row = metric_row(
                model="timing_permuted_ahef", permutation_seed=permutation_seed,
                y=y_test, probabilities=permuted_fusion, labels=labels, bins=args.ece_bins,
            )
            row["aligned_bacc"] = score_probabilities(y_test, reference_ahef, labels, ece_bins=args.ece_bins)["balanced_accuracy"]
            row["aligned_minus_permuted_bacc"] = row["aligned_bacc"] - row["balanced_accuracy"]
            permutation_rows.append(row)

    payload = {
        "protocol": "ahef_sensitivity_analysis_1",
        "dataset": dataset,
        "test_subject": test_subject,
        "train_subject_count": int(np.unique(subjects[train_indices]).size),
        "test_event_count": int(test_indices.size),
        "labels": list(labels),
        "cache": str((args.cache_root / DATASETS[dataset]).resolve()),
        "model_seeds": [int(seed) for seed in args.model_seeds],
        "permutation": {
            "kind": "event-wise deterministic non-identity permutation within HRF and FIR families",
            "classifier_seed": 2024,
            "seed_start": int(args.permutation_seed_start),
            "repeats": int(args.permutation_repeats) if run_permutation else 0,
        },
        "training_priors": priors.tolist(),
        "seed_robustness": seed_rows,
        "representation_ablations": ablation_rows,
        "class_balance_sensitivity": balance_rows,
        "permutation_robustness": permutation_rows,
    }
    result_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = result_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(result_path)
    return result_path


def load_analysis_cache(path: Path) -> HemoBasisEventCache:
    """Load the manuscript event cache, including the compatible legacy format."""

    source = Path(path).resolve()
    try:
        return load_hemobasis_event_cache(source, verify_hashes=True)
    except ValueError as exc:
        payload = json.loads(source.with_suffix(".json").read_text(encoding="utf-8"))
        if payload.get("cache_format") != "ahef_event_cache_1":
            raise exc
    arrays = np.load(source, allow_pickle=False)
    values = {
        "X_raw": arrays["X_raw"].astype(np.float32),
        "X_basis": arrays["X_basis"].astype(np.float32),
        "y": arrays["y"].astype(np.int64),
        "record_index": arrays["record_index"].astype(np.int32),
    }
    expected = payload.get("array_sha256", {})
    for name, array in values.items():
        if _array_sha256(array) != expected.get(name):
            raise ValueError(f"event-cache array validation failed: {name}")
    matrix = HemoBasisEventMatrix(
        X_raw=values["X_raw"],
        X_basis=values["X_basis"],
        y=values["y"],
        metadata=list(payload["metadata"]),
        channel_names=[str(item) for item in arrays["channel_names"].tolist()],
        response_times_s=arrays["response_times_s"].astype(np.float32),
        basis_block_names=[str(item) for item in arrays["basis_block_names"].tolist()],
        records_loaded=len(arrays["records"]),
    )
    return HemoBasisEventCache(
        path=source,
        dataset=str(payload["dataset"]),
        matrix=matrix,
        records=[str(item) for item in arrays["records"].tolist()],
        record_index=values["record_index"],
        protocol=dict(payload.get("protocol", {})),
    )


def representation_view(
    X_train: np.ndarray,
    X_test: np.ndarray,
    variant: str,
) -> tuple[np.ndarray, np.ndarray, int, int, bool]:
    train = np.asarray(X_train, dtype=np.float32)
    test = np.asarray(X_test, dtype=np.float32)
    channels = train.shape[1] // 16
    train_tensor = train.reshape(train.shape[0], 8, 2, channels)
    test_tensor = test.reshape(test.shape[0], 8, 2, channels)
    blocks = list(range(8))
    modalities = [0, 1]
    stabilize = variant != "no_stabilization"
    if variant == "hrf_only":
        blocks = [0, 1, 2]
    elif variant == "fir_only":
        blocks = [3, 4, 5, 6, 7]
    elif variant == "hbo_only":
        modalities = [0]
    elif variant == "hbr_only":
        modalities = [1]
    elif variant not in {"full", "no_stabilization"}:
        raise ValueError(f"unknown representation variant: {variant}")
    selected_train = train_tensor[:, blocks][:, :, modalities].reshape(train.shape[0], -1)
    selected_test = test_tensor[:, blocks][:, :, modalities].reshape(test.shape[0], -1)
    return selected_train, selected_test, len(blocks), len(modalities), stabilize


def permutation_identity(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "record": str(row.get("record_id", "")),
        "subject": str(row.get("patient_id", "")),
        "session": str(row.get("session_id", "")),
        "event_onset": row.get("event_onset"),
        "trial_index": row.get("trial_index", row.get("within_session_trial_order")),
        "start": row.get("event_start"),
        "end": row.get("event_end"),
    }


def fit_event_probabilities(
    X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, *,
    labels: Sequence[int], class_weight: str | None, seed: int,
) -> np.ndarray:
    processor = TrainOnlyPreprocessor(PreprocessConfig(scaling="standard", clip_quantile=0.001))
    train = processor.fit_transform(X_train)
    test = processor.transform(X_test)
    model = LogisticRegression(class_weight=class_weight, max_iter=1000, solver="lbfgs", random_state=seed)
    model.fit(train, y_train)
    return aligned_probabilities(model, test, labels)


def fit_hemodynamic_probabilities(
    X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, *,
    labels: Sequence[int], class_weight: str | None, seed: int,
    n_blocks: int = 8, n_modalities: int = 2, stabilize: bool = True,
) -> np.ndarray:
    if stabilize:
        encoder = StabilizedHemodynamicContrast(n_blocks=n_blocks, n_modalities=n_modalities)
        train = encoder.fit_transform(X_train)
        test = encoder.transform(X_test)
    else:
        train = np.asarray(X_train, dtype=np.float32)
        test = np.asarray(X_test, dtype=np.float32)
    processor = TrainOnlyPreprocessor(PreprocessConfig(scaling="standard", clip_quantile=0.001))
    train = processor.fit_transform(train)
    test = processor.transform(test)
    model = SGDClassifier(
        loss="log_loss", alpha=0.01, class_weight=class_weight, average=True,
        max_iter=1000, tol=1e-3, random_state=seed,
    )
    model.fit(train, y_train)
    return aligned_probabilities(model, test, labels)


def aligned_probabilities(model: Any, X: np.ndarray, labels: Sequence[int]) -> np.ndarray:
    scores, score_labels = predict_score_matrix(model, X)
    aligned = align_score_columns(scores, score_labels, labels)
    if aligned is None:
        raise RuntimeError(f"{type(model).__name__} did not return class probabilities")
    values = np.asarray(aligned, dtype=np.float64)
    values /= values.sum(axis=1, keepdims=True).clip(min=1e-12)
    return values.astype(np.float32)


def empirical_priors(y: np.ndarray, labels: Sequence[int]) -> np.ndarray:
    targets = np.asarray(y)
    counts = np.asarray([(targets == label).sum() for label in labels], dtype=np.float64)
    return counts / counts.sum()


def prior_correct(probabilities: np.ndarray, priors: np.ndarray) -> np.ndarray:
    values = np.asarray(probabilities, dtype=np.float64) * np.asarray(priors, dtype=np.float64)[None, :]
    values /= values.sum(axis=1, keepdims=True).clip(min=1e-12)
    return values.astype(np.float32)


def metric_row(*, model: str, y: np.ndarray, probabilities: np.ndarray, labels: Sequence[int], bins: int, **fields: Any) -> dict[str, Any]:
    return {
        "model": model,
        **fields,
        **score_probabilities(y, probabilities, labels, ece_bins=bins),
    }


if __name__ == "__main__":
    raise SystemExit(main())
