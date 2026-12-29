"""Result IO helpers shared by LOSO training and aggregation scripts."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Sequence

import numpy as np


TRUE_VALUES = {"true", "1", "yes", "y"}
FALSE_VALUES = {"false", "0", "no", "n"}


def parse_bool(value: Any, *, default: bool | None = None, field: str = "value") -> bool:
    """Parse booleans from JSON/CSV values without treating ``"False"`` as truthy."""

    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if value is None:
        if default is None:
            raise ValueError(f"{field} is missing")
        return bool(default)
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        if int(value) in {0, 1}:
            return bool(value)
    if isinstance(value, (float, np.floating)):
        if np.isnan(value):
            if default is None:
                raise ValueError(f"{field} is NaN")
            return bool(default)
        if float(value) in {0.0, 1.0}:
            return bool(int(value))

    text = str(value).strip().lower()
    if text in TRUE_VALUES:
        return True
    if text in FALSE_VALUES:
        return False
    if text == "" and default is not None:
        return bool(default)
    raise ValueError(f"{field} has invalid boolean value: {value!r}")


def write_predictions_csv(
    path: str | Path,
    *,
    y_true: Sequence[int],
    y_pred: Sequence[int],
    y_score: np.ndarray | None,
    labels: Sequence[int],
    metadata: Sequence[dict[str, Any]] | None = None,
) -> None:
    """Write per-window predictions and class scores for later result aggregation."""

    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)
    if y_true_arr.shape[0] != y_pred_arr.shape[0]:
        raise ValueError("y_true and y_pred length mismatch")
    score_arr = None if y_score is None else np.asarray(y_score, dtype=float)
    if score_arr is not None and score_arr.shape != (y_true_arr.shape[0], len(labels)):
        raise ValueError("y_score must have shape n_samples x n_labels")

    meta = list(metadata or [{} for _ in range(y_true_arr.shape[0])])
    if len(meta) != y_true_arr.shape[0]:
        raise ValueError("metadata length must match predictions")

    label_list = [int(label) for label in labels]
    fieldnames = [
        "row_index",
        "record",
        "subject",
        "session",
        "start",
        "end",
        "center_label",
        "majority_label",
        "majority_ratio",
        "y_true",
        "y_pred",
        "correct",
    ] + [f"score_label_{label}" for label in label_list]

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row_index, (truth, pred, item) in enumerate(zip(y_true_arr, y_pred_arr, meta)):
            row: dict[str, Any] = {
                "row_index": row_index,
                "record": item.get("record", ""),
                "subject": item.get("subject", ""),
                "session": item.get("session", ""),
                "start": item.get("start", ""),
                "end": item.get("end", ""),
                "center_label": item.get("center_label", ""),
                "majority_label": item.get("majority_label", ""),
                "majority_ratio": item.get("majority_ratio", ""),
                "y_true": int(truth),
                "y_pred": int(pred),
                "correct": int(truth == pred),
            }
            if score_arr is not None:
                for label_index, label in enumerate(label_list):
                    row[f"score_label_{label}"] = float(score_arr[row_index, label_index])
            else:
                for label in label_list:
                    row[f"score_label_{label}"] = ""
            writer.writerow(row)
