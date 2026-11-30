"""Training-only selection for subject-equal probability fusion."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from src.evaluation.hemobasis_gate import metrics_from_probabilities


def fuse_probability_views(
    event_probabilities: np.ndarray,
    hemodynamic_probabilities: np.ndarray,
    *,
    hemodynamic_weight: float,
) -> np.ndarray:
    """Fuse aligned probability matrices with one scalar hemodynamic weight."""

    event = np.asarray(event_probabilities, dtype=np.float64)
    hemodynamic = np.asarray(hemodynamic_probabilities, dtype=np.float64)
    weight = float(hemodynamic_weight)
    if event.ndim != 2 or event.shape != hemodynamic.shape:
        raise ValueError("event and hemodynamic probabilities must be equal 2D matrices")
    if not 0.0 <= weight <= 1.0:
        raise ValueError("hemodynamic_weight must lie in [0, 1]")
    fused = (1.0 - weight) * event + weight * hemodynamic
    row_sums = fused.sum(axis=1, keepdims=True)
    if np.any(row_sums <= 0.0) or not np.isfinite(fused).all():
        raise ValueError("fused probabilities must be finite with positive row sums")
    return (fused / row_sums).astype(np.float32)


def select_subject_equal_fusion_weight(
    patient_predictions: Sequence[Mapping[str, Any]],
    *,
    weight_grid: Sequence[float],
    ece_bins: int = 10,
) -> dict[str, Any]:
    """Choose a weight by patient-equal BAcc, then NLL, then smaller weight."""

    if not patient_predictions:
        raise ValueError("nested fusion selection requires inner-patient predictions")
    weights = tuple(sorted(set(float(value) for value in weight_grid)))
    if not weights or any(value < 0.0 or value > 1.0 for value in weights):
        raise ValueError("weight_grid must contain values in [0, 1]")
    if 0.0 not in weights or 0.5 not in weights or 1.0 not in weights:
        raise ValueError("weight_grid must include 0.0, 0.5, and 1.0")

    patient_ids = [str(item["patient_id"]) for item in patient_predictions]
    if len(patient_ids) != len(set(patient_ids)):
        raise ValueError("inner-patient predictions contain duplicate patient IDs")

    candidates: list[dict[str, Any]] = []
    for weight in weights:
        patient_rows = []
        for item in patient_predictions:
            fused = fuse_probability_views(
                item["event_probabilities"],
                item["hemodynamic_probabilities"],
                hemodynamic_weight=weight,
            )
            metrics = metrics_from_probabilities(
                item["y_true"],
                fused,
                classes=item["classes"],
                ece_bins=ece_bins,
            )
            patient_rows.append(
                {
                    "patient_id": str(item["patient_id"]),
                    "balanced_accuracy": float(metrics["balanced_accuracy"]),
                    "negative_log_likelihood": float(metrics["negative_log_likelihood"]),
                }
            )
        candidates.append(
            {
                "hemodynamic_weight": float(weight),
                "patient_equal_balanced_accuracy": float(
                    np.mean([row["balanced_accuracy"] for row in patient_rows])
                ),
                "patient_equal_negative_log_likelihood": float(
                    np.mean([row["negative_log_likelihood"] for row in patient_rows])
                ),
                "patients": patient_rows,
            }
        )

    tolerance = 1e-12
    best = candidates[0]
    for candidate in candidates[1:]:
        bacc_gain = (
            candidate["patient_equal_balanced_accuracy"]
            - best["patient_equal_balanced_accuracy"]
        )
        nll_gain = (
            best["patient_equal_negative_log_likelihood"]
            - candidate["patient_equal_negative_log_likelihood"]
        )
        if bacc_gain > tolerance:
            best = candidate
        elif abs(bacc_gain) <= tolerance and nll_gain > tolerance:
            best = candidate
        elif (
            abs(bacc_gain) <= tolerance
            and abs(nll_gain) <= tolerance
            and candidate["hemodynamic_weight"] < best["hemodynamic_weight"]
        ):
            best = candidate

    return {
        "selection_scope": "outer-training patients via inner leave-one-patient-out",
        "selection_order": "patient-equal BAcc, lower NLL, smaller hemodynamic weight",
        "selected_hemodynamic_weight": float(best["hemodynamic_weight"]),
        "inner_patient_count": len(patient_predictions),
        "candidates": candidates,
    }
