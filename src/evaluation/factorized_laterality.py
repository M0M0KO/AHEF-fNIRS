"""Metrics and probability composition for activation-laterality models."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from src.evaluation.probability_metrics import metrics_from_probabilities


def conditional_laterality_probabilities(
    probabilities: np.ndarray,
    *,
    classes: Sequence[int],
    left_label: int,
    right_label: int,
    epsilon: float = 1e-12,
) -> np.ndarray:
    """Renormalize left/right columns without using the true event label."""

    scores = _probability_matrix(probabilities, columns=len(classes))
    labels = tuple(int(value) for value in classes)
    if len(labels) != len(set(labels)):
        raise ValueError("classes must be unique")
    if left_label == right_label or left_label not in labels or right_label not in labels:
        raise ValueError("left_label and right_label must be distinct configured classes")
    if epsilon <= 0.0:
        raise ValueError("epsilon must be positive")
    selected = scores[:, [labels.index(int(left_label)), labels.index(int(right_label))]]
    denominator = selected.sum(axis=1, keepdims=True)
    normalized = np.divide(
        selected,
        denominator,
        out=np.full_like(selected, 0.5, dtype=np.float64),
        where=denominator > epsilon,
    )
    normalized /= normalized.sum(axis=1, keepdims=True)
    return normalized.astype(np.float64, copy=False)


def conditional_laterality_metrics(
    y_true: Sequence[int],
    probabilities: np.ndarray,
    *,
    classes: Sequence[int],
    left_label: int,
    right_label: int,
    ece_bins: int = 10,
) -> dict[str, Any]:
    """Evaluate left versus right only on events whose true class is MI."""

    targets = np.asarray(y_true, dtype=np.int64).reshape(-1)
    scores = _probability_matrix(probabilities, columns=len(classes))
    if scores.shape[0] != targets.shape[0]:
        raise ValueError("probabilities and y_true must contain the same number of events")
    selected = np.isin(targets, [int(left_label), int(right_label)])
    if not np.any(selected):
        raise ValueError("no left/right events are available for conditional evaluation")
    observed = set(np.unique(targets[selected]).astype(int).tolist())
    expected = {int(left_label), int(right_label)}
    if observed != expected:
        raise ValueError(f"conditional evaluation requires both classes: {observed} != {expected}")
    conditional = conditional_laterality_probabilities(
        scores[selected],
        classes=classes,
        left_label=left_label,
        right_label=right_label,
    )
    metrics = metrics_from_probabilities(
        targets[selected],
        conditional,
        classes=(int(left_label), int(right_label)),
        ece_bins=ece_bins,
    )
    return {
        **metrics,
        "scope": "true_mi_events_only",
        "probability_rule": "renormalize_left_right_columns_without_true_label_at_inference",
        "left_label": int(left_label),
        "right_label": int(right_label),
        "selected_event_count": int(selected.sum()),
        "excluded_event_count": int((~selected).sum()),
    }


def compose_factorized_probabilities(
    activation_probabilities: np.ndarray,
    laterality_probabilities: np.ndarray,
) -> np.ndarray:
    """Compose [rest, MI] and [left|MI, right|MI] into three classes."""

    activation = _probability_matrix(activation_probabilities, columns=2)
    laterality = _probability_matrix(laterality_probabilities, columns=2)
    if activation.shape[0] != laterality.shape[0]:
        raise ValueError("activation and laterality event counts differ")
    result = np.column_stack(
        [
            activation[:, 0],
            activation[:, 1] * laterality[:, 0],
            activation[:, 1] * laterality[:, 1],
        ]
    )
    result /= result.sum(axis=1, keepdims=True)
    return result.astype(np.float64, copy=False)


def _probability_matrix(value: np.ndarray, *, columns: int) -> np.ndarray:
    matrix = np.asarray(value, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != columns or matrix.shape[0] < 1:
        raise ValueError(f"probabilities must have shape events x {columns}")
    if not np.isfinite(matrix).all():
        raise ValueError("probabilities contain non-finite values")
    if np.any(matrix < -1e-8) or np.any(matrix > 1.0 + 1e-8):
        raise ValueError("probabilities contain values outside [0, 1]")
    if not np.allclose(matrix.sum(axis=1), 1.0, atol=1e-6, rtol=0.0):
        raise ValueError("probability rows must sum to one")
    return matrix
