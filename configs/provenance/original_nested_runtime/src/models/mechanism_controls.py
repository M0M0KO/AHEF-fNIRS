"""Matched mechanism controls and same-protocol baselines for V3.5."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import LinearSVC

from src.data.preprocessing_qc import PreprocessConfig, TrainOnlyPreprocessor
from src.models.baselines import align_score_columns, predict_score_matrix
from src.models.reliability_gated_hemodynamics import StabilizedHemodynamicContrast


@dataclass(frozen=True)
class FeatureMlpConfig:
    hidden_sizes: tuple[int, int] = (128, 64)
    epochs: int = 100
    batch_size: int = 256
    learning_rate: float = 1e-3
    weight_decay: float = 1e-3
    dropout: float = 0.2
    amp: bool = True

    def __post_init__(self) -> None:
        if len(self.hidden_sizes) != 2 or any(size < 1 for size in self.hidden_sizes):
            raise ValueError("hidden_sizes must contain two positive values")
        if self.epochs < 1 or self.batch_size < 1:
            raise ValueError("epochs and batch_size must be positive")
        if self.learning_rate <= 0.0 or self.weight_decay < 0.0:
            raise ValueError("learning_rate must be positive and weight_decay non-negative")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must lie in [0, 1)")


class JointEventFeatureTransform:
    """Fit separate train-only transforms before joining statistics and HRF/FIR."""

    def __init__(self) -> None:
        config = PreprocessConfig(scaling="standard", clip_quantile=0.001)
        self.statistics = TrainOnlyPreprocessor(config)
        self.hemodynamic_encoder = StabilizedHemodynamicContrast()
        self.hemodynamic = TrainOnlyPreprocessor(config)

    def fit_transform(
        self,
        X_statistics: np.ndarray,
        X_hrf: np.ndarray,
    ) -> np.ndarray:
        statistics = self.statistics.fit_transform(X_statistics)
        encoded = self.hemodynamic_encoder.fit_transform(X_hrf)
        hemodynamic = self.hemodynamic.fit_transform(encoded)
        return np.concatenate([statistics, hemodynamic], axis=1).astype(np.float32)

    def transform(
        self,
        X_statistics: np.ndarray,
        X_hrf: np.ndarray,
    ) -> np.ndarray:
        statistics = self.statistics.transform(X_statistics)
        encoded = self.hemodynamic_encoder.transform(X_hrf)
        hemodynamic = self.hemodynamic.transform(encoded)
        return np.concatenate([statistics, hemodynamic], axis=1).astype(np.float32)

    def report(self) -> dict[str, Any]:
        return {
            "statistics": self.statistics.report(),
            "hemodynamic_encoder": self.hemodynamic_encoder.report(),
            "hemodynamic": self.hemodynamic.report(),
        }


def permute_temporal_families(
    X_hrf: np.ndarray,
    metadata: Sequence[dict[str, Any]],
    *,
    seed: int,
    row_indices: Sequence[int] | np.ndarray | None = None,
    hrf_blocks: int = 3,
    fir_blocks: int = 5,
    modalities: int = 2,
) -> np.ndarray:
    """Destroy common temporal registration while preserving event values.

    HRF delays and FIR intervals are permuted only within their own basis
    families. Each event receives an independent deterministic permutation
    derived from the frozen seed and label-free event identity.
    """

    matrix = np.asarray(X_hrf, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[0] != len(metadata):
        raise ValueError("X_hrf and metadata must contain the same number of events")
    if hrf_blocks < 1 or fir_blocks < 1 or modalities < 1:
        raise ValueError("block and modality counts must be positive")
    total_blocks = hrf_blocks + fir_blocks
    divisor = total_blocks * modalities
    if matrix.shape[1] % divisor:
        raise ValueError("HRF feature count is incompatible with temporal block layout")
    indices = (
        np.arange(matrix.shape[0], dtype=np.int64)
        if row_indices is None
        else np.asarray(row_indices, dtype=np.int64)
    )
    if indices.shape != (matrix.shape[0],):
        raise ValueError("row_indices must contain one stable index per event")

    channels = matrix.shape[1] // divisor
    source = matrix.reshape(matrix.shape[0], total_blocks, modalities, channels)
    result = np.empty_like(source)
    for row, (item, stable_index) in enumerate(zip(metadata, indices.tolist())):
        rng = np.random.default_rng(_event_seed(item, stable_index=stable_index, seed=seed))
        hrf_order = _non_identity_permutation(rng, hrf_blocks)
        fir_order = _non_identity_permutation(rng, fir_blocks) + hrf_blocks
        result[row, :hrf_blocks] = source[row, hrf_order]
        result[row, hrf_blocks:] = source[row, fir_order]
    return result.reshape(matrix.shape).astype(np.float32)


def fit_predict_sgd_log_loss(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    *,
    labels: Sequence[int],
    seed: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fit the same low-capacity SGD classifier used by the hemodynamic branch."""

    from sklearn.linear_model import SGDClassifier

    model = SGDClassifier(
        loss="log_loss",
        alpha=0.01,
        class_weight="balanced",
        average=True,
        max_iter=1000,
        tol=1e-3,
        random_state=seed,
    )
    model.fit(X_train, y_train)
    probabilities = _aligned_probabilities(model, X_test, labels)
    return probabilities, {
        "model": "SGDClassifier",
        "loss": "log_loss",
        "alpha": 0.01,
        "average": True,
        "iterations": int(getattr(model, "n_iter_", 0)),
    }


def fit_predict_group_calibrated_linear_svm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    train_groups: Sequence[str],
    X_test: np.ndarray,
    *,
    labels: Sequence[int],
    seed: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fit a linear SVM with subject-grouped sigmoid calibration."""

    groups = np.asarray(train_groups)
    if groups.shape != np.asarray(y_train).shape:
        raise ValueError("train_groups must align with y_train")
    unique_groups = np.unique(groups)
    if unique_groups.size < 3:
        raise ValueError("at least three training subjects are required for grouped calibration")
    splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
    splits = list(splitter.split(X_train, y_train, groups))
    expected_labels = set(int(label) for label in labels)
    for train_index, validation_index in splits:
        if set(np.unique(y_train[train_index]).astype(int).tolist()) != expected_labels:
            raise ValueError("SVM calibration training split is missing a class")
        if set(np.unique(y_train[validation_index]).astype(int).tolist()) != expected_labels:
            raise ValueError("SVM calibration validation split is missing a class")
        if np.intersect1d(groups[train_index], groups[validation_index]).size:
            raise RuntimeError("subject overlap in SVM calibration split")
    base = LinearSVC(
        class_weight="balanced",
        dual=False,
        max_iter=10_000,
        random_state=seed,
    )
    model = CalibratedClassifierCV(
        base,
        method="sigmoid",
        cv=splits,
        n_jobs=1,
        ensemble=True,
    )
    model.fit(X_train, y_train)
    probabilities = _aligned_probabilities(model, X_test, labels)
    return probabilities, {
        "model": "CalibratedClassifierCV(LinearSVC)",
        "calibration": "sigmoid",
        "calibration_split": "3-fold StratifiedGroupKFold",
        "training_subjects": int(unique_groups.size),
    }


def fit_predict_random_forest(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    *,
    labels: Sequence[int],
    seed: int,
    trees: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    model = RandomForestClassifier(
        n_estimators=trees,
        class_weight="balanced_subsample",
        min_samples_leaf=2,
        max_features="sqrt",
        n_jobs=1,
        random_state=seed,
    )
    model.fit(X_train, y_train)
    probabilities = _aligned_probabilities(model, X_test, labels)
    return probabilities, {
        "model": "RandomForestClassifier",
        "trees": int(trees),
        "min_samples_leaf": 2,
        "max_features": "sqrt",
    }


def fit_predict_feature_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    *,
    labels: Sequence[int],
    seed: int,
    device: str,
    config: FeatureMlpConfig,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Train a fixed-budget MLP without outer-test checkpoint selection."""

    torch = _require_torch()
    nn = torch.nn
    resolved_device = _resolve_device(torch, device)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    classes = [int(label) for label in labels]
    label_to_index = {label: index for index, label in enumerate(classes)}
    encoded = np.asarray([label_to_index[int(value)] for value in y_train], dtype=np.int64)
    counts = np.bincount(encoded, minlength=len(classes)).astype(np.float32)
    class_weights = counts.sum() / np.maximum(counts, 1.0)
    class_weights /= class_weights.mean()

    hidden_one, hidden_two = config.hidden_sizes
    model = nn.Sequential(
        nn.Linear(X_train.shape[1], hidden_one),
        nn.LayerNorm(hidden_one),
        nn.ReLU(),
        nn.Dropout(config.dropout),
        nn.Linear(hidden_one, hidden_two),
        nn.LayerNorm(hidden_two),
        nn.ReLU(),
        nn.Dropout(config.dropout),
        nn.Linear(hidden_two, len(classes)),
    ).to(resolved_device)

    X_tensor = torch.as_tensor(np.asarray(X_train, dtype=np.float32))
    y_tensor = torch.as_tensor(encoded, dtype=torch.long)
    dataset = torch.utils.data.TensorDataset(X_tensor, y_tensor)
    generator = torch.Generator()
    generator.manual_seed(seed)
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=min(config.batch_size, max(1, len(dataset))),
        shuffle=True,
        generator=generator,
        num_workers=0,
        pin_memory=resolved_device.startswith("cuda"),
    )
    criterion = nn.CrossEntropyLoss(
        weight=torch.as_tensor(class_weights, dtype=torch.float32, device=resolved_device)
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    use_amp = bool(config.amp and resolved_device.startswith("cuda"))
    final_loss = float("nan")
    for _ in range(config.epochs):
        model.train()
        total_loss = 0.0
        total_items = 0
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(resolved_device, non_blocking=use_amp)
            y_batch = y_batch.to(resolved_device, non_blocking=use_amp)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
                enabled=use_amp,
            ):
                logits = model(X_batch)
                loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach().cpu()) * int(y_batch.shape[0])
            total_items += int(y_batch.shape[0])
        final_loss = total_loss / max(total_items, 1)

    model.eval()
    test_tensor = torch.as_tensor(np.asarray(X_test, dtype=np.float32))
    probability_parts = []
    with torch.no_grad():
        for start in range(0, test_tensor.shape[0], config.batch_size):
            batch = test_tensor[start : start + config.batch_size].to(
                resolved_device,
                non_blocking=use_amp,
            )
            with torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
                enabled=use_amp,
            ):
                logits = model(batch)
            probability_parts.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
    probabilities = np.concatenate(probability_parts, axis=0).astype(np.float32)
    return probabilities, {
        "model": "feature_mlp",
        "hidden_sizes": list(config.hidden_sizes),
        "epochs": config.epochs,
        "batch_size": config.batch_size,
        "learning_rate": config.learning_rate,
        "weight_decay": config.weight_decay,
        "dropout": config.dropout,
        "device": resolved_device,
        "amp_bfloat16": use_amp,
        "final_train_loss": final_loss,
    }


def fuse_probabilities(
    first: np.ndarray,
    second: np.ndarray,
    *,
    second_weight: float = 0.5,
) -> np.ndarray:
    first_matrix = _probability_matrix(first)
    second_matrix = _probability_matrix(second)
    if first_matrix.shape != second_matrix.shape:
        raise ValueError("probability matrices must have identical shapes")
    if not 0.0 <= second_weight <= 1.0:
        raise ValueError("second_weight must lie in [0, 1]")
    return (
        (1.0 - second_weight) * first_matrix + second_weight * second_matrix
    ).astype(np.float32)


def _event_seed(item: dict[str, Any], *, stable_index: int, seed: int) -> int:
    identity = {
        "record": str(item.get("record", "")),
        "subject": str(item.get("subject", "")),
        "session": str(item.get("session", "")),
        "event_onset": item.get("event_onset"),
        "trial_index": item.get("trial_index"),
        "start": item.get("start"),
        "end": item.get("end"),
        "stable_index": int(stable_index),
        "seed": int(seed),
    }
    payload = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little")


def _non_identity_permutation(
    rng: np.random.Generator,
    size: int,
) -> np.ndarray:
    order = rng.permutation(size)
    if size > 1 and np.array_equal(order, np.arange(size)):
        order = np.roll(order, 1)
    return order


def _aligned_probabilities(
    model: Any,
    X_test: np.ndarray,
    labels: Sequence[int],
) -> np.ndarray:
    scores, score_labels = predict_score_matrix(model, X_test)
    probabilities = align_score_columns(scores, score_labels, labels)
    if probabilities is None:
        raise RuntimeError(f"{type(model).__name__} did not return class probabilities")
    return _probability_matrix(probabilities)


def _probability_matrix(value: np.ndarray) -> np.ndarray:
    matrix = np.asarray(value, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[0] < 1 or matrix.shape[1] < 2:
        raise ValueError("probabilities must be a non-empty events x classes matrix")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("probabilities contain non-finite values")
    if np.any(matrix < 0.0) or np.any(matrix > 1.0):
        raise ValueError("probabilities lie outside [0, 1]")
    totals = matrix.sum(axis=1, keepdims=True)
    if np.any(totals <= 0.0):
        raise ValueError("probability rows must have positive mass")
    normalized = matrix / totals
    if not np.allclose(normalized.sum(axis=1), 1.0, atol=1e-5):
        raise ValueError("probability normalization failed")
    return normalized.astype(np.float32)


def _resolve_device(torch: Any, device: str) -> str:
    requested = str(device).strip().lower()
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested for feature MLP but is unavailable")
    return requested


def _require_torch() -> Any:
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError("PyTorch is required for the V3.5 feature MLP baseline") from exc
    return torch
