"""Window generation and label auditing utilities."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from typing import Iterable, Literal

import numpy as np


WindowStrategy = Literal["center_label", "pure_segment"]


@dataclass(frozen=True)
class WindowSpec:
    window_size_samples: int
    stride_samples: int
    strategy: WindowStrategy
    pure_threshold: float = 1.0
    valid_labels: tuple[int, ...] = (0, 1, 2, 3)

    def __post_init__(self) -> None:
        if self.window_size_samples <= 0:
            raise ValueError("window_size_samples must be positive")
        if self.stride_samples <= 0:
            raise ValueError("stride_samples must be positive")
        if self.strategy not in {"center_label", "pure_segment"}:
            raise ValueError(f"unsupported window strategy: {self.strategy}")
        if not 0 < self.pure_threshold <= 1:
            raise ValueError("pure_threshold must be in (0, 1]")

    def to_dict(self) -> dict[str, object]:
        payload = asdict(self)
        payload["valid_labels"] = list(self.valid_labels)
        return payload


@dataclass(frozen=True)
class WindowLabel:
    start: int
    end: int
    label: int
    center_label: int
    majority_label: int
    majority_ratio: float

    def to_dict(self) -> dict[str, int | float]:
        return asdict(self)


def iter_window_bounds(n_samples: int, window_size: int, stride: int) -> Iterable[tuple[int, int]]:
    if n_samples < window_size:
        return
    for start in range(0, n_samples - window_size + 1, stride):
        yield start, start + window_size


def label_window(labels: np.ndarray, start: int, end: int, spec: WindowSpec) -> WindowLabel | None:
    """Assign one label to a window or return None when the window is rejected."""

    window_labels = np.asarray(labels[start:end]).astype(int)
    if window_labels.size != spec.window_size_samples:
        return None

    valid = np.isin(window_labels, np.asarray(spec.valid_labels, dtype=int))
    if not np.all(valid):
        return None

    center_label = int(window_labels[spec.window_size_samples // 2])
    values, counts = np.unique(window_labels, return_counts=True)
    max_index = int(np.argmax(counts))
    majority_label = int(values[max_index])
    majority_count = int(counts[max_index])
    majority_ratio = float(majority_count / window_labels.size)

    if spec.strategy == "center_label":
        assigned = center_label
    elif spec.strategy == "pure_segment":
        if majority_ratio < spec.pure_threshold:
            return None
        assigned = majority_label
    else:  # pragma: no cover - guarded by WindowSpec validation
        raise ValueError(f"unsupported strategy: {spec.strategy}")

    return WindowLabel(
        start=start,
        end=end,
        label=assigned,
        center_label=center_label,
        majority_label=majority_label,
        majority_ratio=majority_ratio,
    )


def generate_window_labels(labels: np.ndarray, spec: WindowSpec) -> list[WindowLabel]:
    """Generate accepted window labels for a 1D per-sample label vector."""

    labels = np.asarray(labels).squeeze()
    if labels.ndim != 1:
        raise ValueError("labels must be 1D")
    windows: list[WindowLabel] = []
    for start, end in iter_window_bounds(labels.shape[0], spec.window_size_samples, spec.stride_samples):
        window = label_window(labels, start, end, spec)
        if window is not None:
            windows.append(window)
    return windows


def summarize_window_labels(windows: list[WindowLabel], expected_total: int | None = None) -> dict[str, object]:
    """Summarize generated windows for audit reports."""

    counts = Counter(str(window.label) for window in windows)
    total = len(windows)
    discarded = None if expected_total is None else int(expected_total - total)
    single_class = len(counts) <= 1 and total > 0
    return {
        "windows": total,
        "discarded_windows": discarded,
        "class_counts": dict(sorted(counts.items(), key=lambda item: int(item[0]))),
        "single_class": single_class,
    }


def expected_window_count(n_samples: int, spec: WindowSpec) -> int:
    if n_samples < spec.window_size_samples:
        return 0
    return int((n_samples - spec.window_size_samples) // spec.stride_samples + 1)
