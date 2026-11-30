"""Classification and calibration metrics computed from class probabilities."""

from __future__ import annotations

from collections import Counter
from typing import Any, Sequence

import numpy as np

from src.evaluation.metrics import classification_metrics


def metrics_from_probabilities(
    y_true: Sequence[int],
    probabilities: np.ndarray,
    *,
    classes: Sequence[int],
    ece_bins: int = 10,
    collapse_threshold: float = 0.90,
) -> dict[str, Any]:
    """Compute discrimination, calibration, and prediction-collapse metrics."""

    targets = np.asarray(y_true, dtype=np.int64).reshape(-1)
    scores = np.asarray(probabilities, dtype=np.float64)
    labels = tuple(int(value) for value in classes)
    if not labels or len(labels) != len(set(labels)):
        raise ValueError("classes must be a non-empty unique sequence")
    if scores.ndim != 2 or scores.shape != (targets.shape[0], len(labels)):
        raise ValueError("probability matrix does not match targets and configured classes")
    if targets.size == 0:
        raise ValueError("cannot compute metrics for an empty target array")
    if set(int(value) for value in np.unique(targets)) - set(labels):
        raise ValueError("targets contain labels outside configured classes")
    if not np.isfinite(scores).all():
        raise ValueError("probabilities contain non-finite values")
    if np.any(scores < -1e-8) or np.any(scores > 1.0 + 1e-8):
        raise ValueError("probabilities must lie in [0, 1]")
    if not np.allclose(scores.sum(axis=1), 1.0, atol=1e-6, rtol=0.0):
        raise ValueError("probability rows must sum to one")
    if ece_bins < 1:
        raise ValueError("ece_bins must be positive")
    if not 0.0 < collapse_threshold <= 1.0:
        raise ValueError("collapse_threshold must lie in (0, 1]")

    encoded = np.asarray([labels.index(int(value)) for value in targets], dtype=np.int64)
    predicted_indices = scores.argmax(axis=1)
    predictions = np.asarray([labels[index] for index in predicted_indices], dtype=np.int64)
    base = classification_metrics(
        targets,
        predictions,
        y_score=scores,
        labels=labels,
    )
    clipped = np.clip(scores[np.arange(targets.size), encoded], np.finfo(float).eps, 1.0)
    negative_log_likelihood = float(-np.log(clipped).mean())
    one_hot = np.eye(len(labels), dtype=np.float64)[encoded]
    brier = float(np.square(scores - one_hot).sum(axis=1).mean())
    confidence = scores.max(axis=1)
    correct = predictions == targets
    bin_index = np.minimum((confidence * ece_bins).astype(np.int64), ece_bins - 1)
    ece = 0.0
    reliability_bins: list[dict[str, Any]] = []
    for index in range(ece_bins):
        selected = bin_index == index
        count = int(selected.sum())
        if count:
            mean_confidence = float(confidence[selected].mean())
            accuracy = float(correct[selected].mean())
            ece += (count / targets.size) * abs(accuracy - mean_confidence)
        else:
            mean_confidence = None
            accuracy = None
        reliability_bins.append(
            {
                "bin": index,
                "lower": index / ece_bins,
                "upper": (index + 1) / ece_bins,
                "count": count,
                "mean_confidence": mean_confidence,
                "accuracy": accuracy,
            }
        )

    counts = Counter(int(value) for value in predictions.tolist())
    predicted_counts = {str(label): int(counts.get(label, 0)) for label in labels}
    predicted_class_count = int(sum(value > 0 for value in predicted_counts.values()))
    top_fraction = float(max(predicted_counts.values()) / targets.size)
    collapsed = bool(
        predicted_class_count < len(labels) or top_fraction >= collapse_threshold
    )
    return {
        **base,
        "negative_log_likelihood": negative_log_likelihood,
        "brier": brier,
        "ece": float(ece),
        "ece_bins": int(ece_bins),
        "reliability_bins": reliability_bins,
        "predicted_counts": predicted_counts,
        "predicted_class_count": predicted_class_count,
        "top_predicted_fraction": top_fraction,
        "collapse_threshold": float(collapse_threshold),
        "collapsed": collapsed,
    }
