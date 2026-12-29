"""Classification metrics with explicit handling of undefined AUC."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)


def _json_number(value: Any) -> float | int | None:
    if value is None:
        return None
    if isinstance(value, (np.floating, float)):
        if not np.isfinite(value):
            return None
        return float(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    return value


def _safe_auc(
    y_true: np.ndarray,
    y_score: np.ndarray | None,
    labels: list[int],
) -> tuple[float | None, str | None]:
    if y_score is None:
        return None, "score_matrix_not_available"
    observed = np.unique(y_true)
    if observed.size < 2:
        return None, "test_fold_single_class"
    if y_score.ndim != 2:
        return None, "score_matrix_not_2d"
    if y_score.shape[1] != len(labels):
        return None, f"score_columns_{y_score.shape[1]}_do_not_match_labels_{len(labels)}"
    try:
        if len(labels) == 2:
            positive_label = labels[1]
            y_binary = (y_true == positive_label).astype(int)
            return float(roc_auc_score(y_binary, y_score[:, 1])), None
        return float(
            roc_auc_score(
                y_true,
                y_score,
                labels=labels,
                multi_class="ovr",
                average="macro",
            )
        ), None
    except ValueError as exc:
        return None, str(exc)


def classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    *,
    y_score: np.ndarray | None = None,
    labels: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Return JSON-safe classification metrics for one fold/model."""

    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)
    if y_true_arr.shape[0] != y_pred_arr.shape[0]:
        raise ValueError("y_true and y_pred length mismatch")
    if labels is None:
        labels_list = sorted(set(y_true_arr.tolist()) | set(y_pred_arr.tolist()))
    else:
        labels_list = [int(label) for label in labels]

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true_arr,
        y_pred_arr,
        labels=labels_list,
        zero_division=0,
    )
    auc, auc_reason = _safe_auc(y_true_arr, y_score, labels_list)

    per_class = {}
    for idx, label in enumerate(labels_list):
        per_class[str(label)] = {
            "precision": _json_number(precision[idx]),
            "recall": _json_number(recall[idx]),
            "f1": _json_number(f1[idx]),
            "support": int(support[idx]),
        }

    return {
        "n_samples": int(y_true_arr.shape[0]),
        "labels": labels_list,
        "observed_true_labels": sorted(int(value) for value in np.unique(y_true_arr)),
        "accuracy": _json_number(accuracy_score(y_true_arr, y_pred_arr)),
        "balanced_accuracy": _json_number(balanced_accuracy_score(y_true_arr, y_pred_arr)),
        "macro_f1": _json_number(f1_score(y_true_arr, y_pred_arr, labels=labels_list, average="macro", zero_division=0)),
        "weighted_f1": _json_number(
            f1_score(y_true_arr, y_pred_arr, labels=labels_list, average="weighted", zero_division=0)
        ),
        "macro_ovr_auc": _json_number(auc),
        "macro_ovr_auc_null_reason": auc_reason,
        "confusion_matrix": confusion_matrix(y_true_arr, y_pred_arr, labels=labels_list).astype(int).tolist(),
        "per_class": per_class,
    }
