"""Baseline models and fNIRS window feature extraction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from src.data.label_protocol import load_nitrc_recording
from src.data.windowing import WindowLabel, WindowSpec, generate_window_labels
from src.evaluation.loso import resolve_record_path


BASELINE_MODEL_NAMES = ("dummy", "logistic_regression", "linear_svm", "random_forest")


@dataclass(frozen=True)
class WindowFeatureMatrix:
    X: np.ndarray
    y: np.ndarray
    metadata: list[dict[str, Any]]
    feature_names: list[str]
    records_loaded: int
    windows_loaded: int

    def summary(self) -> dict[str, Any]:
        values, counts = np.unique(self.y, return_counts=True) if self.y.size else ([], [])
        return {
            "records_loaded": int(self.records_loaded),
            "windows_loaded": int(self.windows_loaded),
            "shape": list(self.X.shape),
            "class_counts": {str(int(label)): int(count) for label, count in zip(values, counts)},
        }


def make_sklearn_baseline(
    name: str,
    *,
    random_state: int = 2026,
    smoke: bool = False,
    n_jobs: int | None = None,
) -> Any:
    """Create a baseline estimator with conservative defaults."""

    if name == "dummy":
        return DummyClassifier(strategy="most_frequent")
    if name == "logistic_regression":
        return LogisticRegression(
            class_weight="balanced",
            max_iter=300 if smoke else 1000,
            solver="lbfgs",
        )
    if name == "linear_svm":
        base = LinearSVC(
            class_weight="balanced",
            dual=False,
            max_iter=2000 if smoke else 10000,
            random_state=random_state,
        )
        return CalibratedClassifierCV(base, method="sigmoid", cv=3)
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=30 if smoke else 300,
            class_weight="balanced_subsample",
            n_jobs=n_jobs,
            random_state=random_state,
            min_samples_leaf=2,
        )
    raise ValueError(f"unsupported baseline model: {name}")


def predict_score_matrix(model: Any, X: np.ndarray) -> tuple[np.ndarray | None, list[int] | None]:
    """Return probability or decision scores with the estimator class order."""

    classes = [int(label) for label in getattr(model, "classes_", [])]
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(X), dtype=np.float32), classes
    if hasattr(model, "decision_function"):
        scores = np.asarray(model.decision_function(X), dtype=np.float32)
        if scores.ndim == 1 and len(classes) == 2:
            scores = np.column_stack([-scores, scores])
        return scores, classes
    return None, classes or None


def align_score_columns(
    scores: np.ndarray | None,
    score_labels: Sequence[int] | None,
    labels: Sequence[int],
) -> np.ndarray | None:
    """Align estimator score columns to a target label order."""

    if scores is None or score_labels is None:
        return None
    target = [int(label) for label in labels]
    source = [int(label) for label in score_labels]
    if scores.ndim != 2:
        return None
    aligned = np.zeros((scores.shape[0], len(target)), dtype=np.float32)
    for target_idx, label in enumerate(target):
        if label in source:
            aligned[:, target_idx] = scores[:, source.index(label)]
    return aligned


def make_feature_names(n_channels: int) -> list[str]:
    names: list[str] = []
    stats = ("mean", "std", "min", "max", "ptp", "slope")
    for modality in ("hbo", "hbr"):
        for stat in stats:
            for channel in range(n_channels):
                names.append(f"{modality}_ch{channel + 1:02d}_{stat}")
    return names


def _window_stats(segment: np.ndarray) -> np.ndarray:
    mean = segment.mean(axis=0)
    std = segment.std(axis=0)
    minimum = segment.min(axis=0)
    maximum = segment.max(axis=0)
    ptp = maximum - minimum
    slope = (segment[-1] - segment[0]) / max(segment.shape[0] - 1, 1)
    return np.concatenate([mean, std, minimum, maximum, ptp, slope], axis=0)


def _window_stats_batch(segments: np.ndarray) -> np.ndarray:
    """Vectorized version of `_window_stats` for cached windows."""

    mean = segments.mean(axis=1)
    std = segments.std(axis=1)
    minimum = segments.min(axis=1)
    maximum = segments.max(axis=1)
    ptp = maximum - minimum
    slope = (segments[:, -1, :] - segments[:, 0, :]) / max(segments.shape[1] - 1, 1)
    return np.concatenate([mean, std, minimum, maximum, ptp, slope], axis=1)


def cached_nitrc_sequence_to_features(
    X: np.ndarray,
    *,
    feature_names: Sequence[str] | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Convert cached HbO/HbR windows to the traditional baseline feature layout."""

    if X.ndim != 3:
        raise ValueError(f"expected cached NITRC sequence tensor with 3 dims, got shape={X.shape}")
    if X.shape[2] % 2:
        raise ValueError(f"expected even HbO/HbR feature dimension, got shape={X.shape}")
    n_channels = X.shape[2] // 2
    hbo = X[:, :, :n_channels]
    hbr = X[:, :, n_channels:]
    names = make_feature_names(n_channels)
    if feature_names is not None and len(feature_names) != X.shape[2]:
        raise ValueError("cached feature_names length does not match sequence feature dimension")
    return np.concatenate([_window_stats_batch(hbo), _window_stats_batch(hbr)], axis=1).astype(np.float32), names


def cached_sequence_to_stat_features(
    X: np.ndarray,
    *,
    feature_names: Sequence[str],
) -> tuple[np.ndarray, list[str]]:
    """Convert any cached time x feature tensor to stats ordered like HEFMI baselines."""

    if X.ndim != 3:
        raise ValueError(f"expected cached sequence tensor with 3 dims, got shape={X.shape}")
    names = [str(name) for name in feature_names]
    if len(names) != X.shape[2]:
        raise ValueError("feature_names length does not match sequence feature dimension")
    stats = ("mean", "std", "min", "max", "ptp", "slope")
    X_features = _window_stats_batch(X).astype(np.float32)
    return X_features, [f"{feature}_{stat}" for stat in stats for feature in names]


def extract_window_features(recording_path: Path, spec: WindowSpec) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], list[str]]:
    """Extract compact statistics from accepted HbO/HbR windows in one recording."""

    recording = load_nitrc_recording(recording_path)
    windows = generate_window_labels(recording.labels, spec)
    if not windows:
        return (
            np.empty((0, recording.channels * 12), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
            [],
            make_feature_names(recording.channels),
        )

    rows = []
    labels = []
    metadata = []
    for window in windows:
        hbo = recording.hbo[window.start : window.end]
        hbr = recording.hbr[window.start : window.end]
        rows.append(np.concatenate([_window_stats(hbo), _window_stats(hbr)], axis=0))
        labels.append(window.label)
        metadata.append(_window_metadata(recording_path, recording.subject_id, recording.session_id, window))

    return (
        np.asarray(rows, dtype=np.float32),
        np.asarray(labels, dtype=np.int64),
        metadata,
        make_feature_names(recording.channels),
    )


def build_nitrc_feature_matrix(
    record_paths: Sequence[str | Path],
    *,
    spec: WindowSpec,
    project_root: Path,
    raw_root: Path | None = None,
    max_records: int | None = None,
    max_windows_per_record: int | None = None,
    random_state: int = 2026,
) -> WindowFeatureMatrix:
    """Load NITRC records and return a compact window feature matrix."""

    rng = np.random.default_rng(random_state)
    selected_records = list(record_paths)
    if max_records is not None:
        selected_records = selected_records[:max_records]

    X_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    metadata: list[dict[str, Any]] = []
    feature_names: list[str] | None = None
    for record in selected_records:
        path = resolve_record_path(record, project_root=project_root, raw_root=raw_root)
        X_record, y_record, meta_record, names = extract_window_features(path, spec)
        if feature_names is None:
            feature_names = names
        if max_windows_per_record is not None and y_record.shape[0] > max_windows_per_record:
            indices = stratified_sample_indices(y_record, max_windows_per_record, rng)
            X_record = X_record[indices]
            y_record = y_record[indices]
            meta_record = [meta_record[int(index)] for index in indices]
        X_parts.append(X_record)
        y_parts.append(y_record)
        metadata.extend(meta_record)

    if not X_parts:
        names = feature_names or []
        return WindowFeatureMatrix(
            X=np.empty((0, len(names)), dtype=np.float32),
            y=np.empty((0,), dtype=np.int64),
            metadata=[],
            feature_names=names,
            records_loaded=0,
            windows_loaded=0,
        )

    X = np.vstack(X_parts).astype(np.float32)
    y = np.concatenate(y_parts).astype(np.int64)
    return WindowFeatureMatrix(
        X=X,
        y=y,
        metadata=metadata,
        feature_names=feature_names or [],
        records_loaded=len(selected_records),
        windows_loaded=int(y.shape[0]),
    )


def stratified_sample_indices(y: np.ndarray, max_items: int, rng: np.random.Generator) -> np.ndarray:
    """Deterministically sample up to max_items while preserving class coverage."""

    y = np.asarray(y)
    if max_items <= 0:
        raise ValueError("max_items must be positive")
    if y.shape[0] <= max_items:
        return np.arange(y.shape[0])

    classes, counts = np.unique(y, return_counts=True)
    raw_alloc = counts / counts.sum() * max_items
    alloc = np.floor(raw_alloc).astype(int)
    alloc = np.maximum(alloc, 1)
    while alloc.sum() > max_items:
        idx = int(np.argmax(alloc))
        if alloc[idx] > 1:
            alloc[idx] -= 1
        else:
            break
    while alloc.sum() < max_items:
        idx = int(np.argmax(counts - alloc))
        alloc[idx] += 1

    selected: list[int] = []
    for label, n_items in zip(classes, alloc):
        candidates = np.flatnonzero(y == label)
        chosen = rng.choice(candidates, size=min(int(n_items), candidates.shape[0]), replace=False)
        selected.extend(int(index) for index in chosen)
    return np.asarray(sorted(selected), dtype=int)


def _window_metadata(path: Path, subject: str, session: str, window: WindowLabel) -> dict[str, Any]:
    return {
        "record": path.as_posix(),
        "subject": subject,
        "session": session,
        "start": int(window.start),
        "end": int(window.end),
        "label": int(window.label),
        "center_label": int(window.center_label),
        "majority_label": int(window.majority_label),
        "majority_ratio": float(window.majority_ratio),
    }
