"""Reusable V3.5 event-statistic and classical HRF/FIR fusion anchor."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from sklearn.linear_model import SGDClassifier

from src.data.preprocessing_qc import PreprocessConfig, TrainOnlyPreprocessor
from src.models.baselines import align_score_columns, make_sklearn_baseline, predict_score_matrix
from src.models.mechanism_controls import fuse_probabilities
from src.models.reliability_gated_hemodynamics import StabilizedHemodynamicContrast


@dataclass
class FixedFusionAnchor:
    """Fold-local fitted components of the frozen 0.5 probability fusion."""

    labels: tuple[int, ...]
    statistics_preprocessor: TrainOnlyPreprocessor
    event_model: Any
    hemodynamic_encoder: StabilizedHemodynamicContrast
    hemodynamic_preprocessor: TrainOnlyPreprocessor
    hemodynamic_model: Any

    def predict(self, X_statistics: np.ndarray, X_hrf: np.ndarray) -> dict[str, np.ndarray]:
        statistics = self.statistics_preprocessor.transform(X_statistics)
        event = _aligned_probabilities(self.event_model, statistics, self.labels)
        hemodynamic_raw = self.hemodynamic_encoder.transform(X_hrf)
        hemodynamic_features = self.hemodynamic_preprocessor.transform(hemodynamic_raw)
        hemodynamic = _aligned_probabilities(
            self.hemodynamic_model, hemodynamic_features, self.labels
        )
        return {
            "event_lr": event,
            "classical_hemodynamic": hemodynamic,
            "fixed_fusion": fuse_probabilities(event, hemodynamic, second_weight=0.5),
        }

    def report(self) -> dict[str, Any]:
        return {
            "labels": list(self.labels),
            "event_model": type(self.event_model).__name__,
            "hemodynamic_model": type(self.hemodynamic_model).__name__,
            "event_preprocessing": self.statistics_preprocessor.report(),
            "hemodynamic_encoder": self.hemodynamic_encoder.report(),
            "hemodynamic_preprocessing": self.hemodynamic_preprocessor.report(),
            "fusion_weight": 0.5,
        }


def fit_fixed_fusion_anchor(
    X_statistics: np.ndarray,
    X_hrf: np.ndarray,
    y: np.ndarray,
    *,
    labels: Sequence[int],
    seed: int,
) -> FixedFusionAnchor:
    """Fit the exact low-capacity branches used by the V3.5 fixed fusion."""

    targets = np.asarray(y, dtype=np.int64)
    label_order = tuple(int(label) for label in labels)
    if set(np.unique(targets).astype(int).tolist()) != set(label_order):
        raise ValueError("anchor training data must contain every configured label")
    preprocessing = PreprocessConfig(scaling="standard", clip_quantile=0.001)
    statistics_preprocessor = TrainOnlyPreprocessor(preprocessing)
    statistics = statistics_preprocessor.fit_transform(X_statistics)
    event_model = make_sklearn_baseline(
        "logistic_regression", random_state=seed, smoke=False
    )
    event_model.fit(statistics, targets)

    hemodynamic_encoder = StabilizedHemodynamicContrast()
    hemodynamic_raw = hemodynamic_encoder.fit_transform(X_hrf)
    hemodynamic_preprocessor = TrainOnlyPreprocessor(preprocessing)
    hemodynamic_features = hemodynamic_preprocessor.fit_transform(hemodynamic_raw)
    hemodynamic_model = SGDClassifier(
        loss="log_loss",
        alpha=0.01,
        class_weight="balanced",
        average=True,
        max_iter=1000,
        tol=1e-3,
        random_state=seed,
    )
    hemodynamic_model.fit(hemodynamic_features, targets)
    return FixedFusionAnchor(
        labels=label_order,
        statistics_preprocessor=statistics_preprocessor,
        event_model=event_model,
        hemodynamic_encoder=hemodynamic_encoder,
        hemodynamic_preprocessor=hemodynamic_preprocessor,
        hemodynamic_model=hemodynamic_model,
    )


def _aligned_probabilities(model: Any, X: np.ndarray, labels: Sequence[int]) -> np.ndarray:
    scores, score_labels = predict_score_matrix(model, X)
    aligned = align_score_columns(scores, score_labels, labels)
    if aligned is None:
        raise RuntimeError(f"{type(model).__name__} did not return class probabilities")
    matrix = np.asarray(aligned, dtype=np.float32)
    matrix /= matrix.sum(axis=1, keepdims=True).clip(min=1e-12)
    return matrix

