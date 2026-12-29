"""Label protocol utilities for raw fNIRS datasets.

The protocol layer keeps label handling explicit and auditable. It does not
infer class semantics beyond what the source data provides.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

try:
    from scipy.io import loadmat
except ImportError:  # pragma: no cover - reported at runtime
    loadmat = None


NITRC_CONCENTRATION_GLOB = "MATLAB_Concentrations/*_concentrations.mat"


@dataclass(frozen=True)
class LabelProtocol:
    """A source-label protocol definition."""

    dataset: str
    label_field: str
    valid_labels: tuple[int, ...]
    label_names: dict[int, str]
    classification_labels: tuple[int, ...] = ()
    invalid_labels: tuple[int, ...] = ()
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["label_names"] = {str(key): value for key, value in self.label_names.items()}
        return payload


@dataclass(frozen=True)
class NitrcRecording:
    """A single NITRC concentration recording with aligned labels."""

    path: Path
    subject_id: str
    session_id: str
    hbo: np.ndarray
    hbr: np.ndarray
    labels: np.ndarray
    sampling_rate_hz: float
    label_field: str
    task_names: tuple[str, ...] = ()

    @property
    def samples(self) -> int:
        return int(self.hbo.shape[0])

    @property
    def channels(self) -> int:
        return int(self.hbo.shape[1])


NITRC_TASKS_LABELS_PROTOCOL = LabelProtocol(
    dataset="nitrc_stroke_nirs",
    label_field="Tasks_labels",
    valid_labels=(0, 1, 2, 3),
    classification_labels=(1, 2, 3),
    label_names={
        0: "not_used_for_classification_prepare_or_transition",
        1: "rest",
        2: "left_hand_motor_imagery",
        3: "right_hand_motor_imagery",
    },
    notes=(
        "NITRC concentration files provide per-sample Tasks_labels and a Tasks array with "
        "['Rest', 'Left imaging', 'Right imaging']. The Scientific Data 2024 data article states "
        "that frames labeled 0 were not used for classification. Classification labels are 1, 2, and 3."
    ),
)


NITRC_LEFT_RIGHT_MI_PROTOCOL = LabelProtocol(
    dataset="nitrc_stroke_nirs",
    label_field="Tasks_labels",
    valid_labels=(0, 1, 2, 3),
    classification_labels=(2, 3),
    label_names={
        0: "not_used_for_classification_prepare_or_transition",
        1: "rest_excluded_from_binary_protocol",
        2: "left_hand_motor_imagery",
        3: "right_hand_motor_imagery",
    },
    invalid_labels=(0, 1),
    notes=(
        "Secondary harmonized protocol for comparison with public left/right MI datasets. "
        "It preserves source labels 2 and 3 and excludes rest; it does not relabel or infer trials."
    ),
)


def nitrc_protocol_for_task(task: str) -> LabelProtocol:
    if task == "rest_left_mi_right_mi":
        return NITRC_TASKS_LABELS_PROTOCOL
    if task == "left_vs_right_motor_imagery":
        return NITRC_LEFT_RIGHT_MI_PROTOCOL
    raise ValueError(f"unsupported NITRC task: {task}")


def filter_items_for_protocol(
    X: np.ndarray,
    y: np.ndarray,
    metadata: list[dict[str, Any]],
    protocol: LabelProtocol,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Filter already labeled items without changing their source labels."""

    labels = np.asarray(y)
    indices = np.flatnonzero(np.isin(labels, np.asarray(protocol.classification_labels)))
    return X[indices], labels[indices], [metadata[int(index)] for index in indices]


def subject_from_nitrc_name(stem: str) -> str:
    match = re.search(r"Subject\d+", stem, flags=re.IGNORECASE)
    if not match:
        raise ValueError(f"cannot parse NITRC subject from: {stem}")
    return match.group(0)


def session_from_nitrc_name(stem: str) -> str:
    match = re.search(r"day\d+_session\d+", stem, flags=re.IGNORECASE)
    if match:
        return match.group(0)
    match = re.search(r"session\d+", stem, flags=re.IGNORECASE)
    if match:
        return match.group(0)
    raise ValueError(f"cannot parse NITRC session from: {stem}")


def find_nitrc_concentration_files(raw_root: Path) -> list[Path]:
    """Find NITRC concentration files in the current or legacy raw layout."""

    raw_root = raw_root.resolve()
    files: list[Path] = []
    for name in ("nitrc_stroke_nirs", "nitrc"):
        dataset_root = raw_root / name
        if dataset_root.exists():
            files.extend(sorted(dataset_root.glob(NITRC_CONCENTRATION_GLOB)))
    return sorted(set(files))


def _require_array(mat: dict[str, Any], field: str, path: Path) -> np.ndarray:
    value = mat.get(field)
    if not isinstance(value, np.ndarray):
        raise ValueError(f"{path.name} missing array field {field}")
    return value


def _safe_float_scalar(value: Any, field: str, path: Path) -> float:
    arr = np.asarray(value).squeeze()
    if arr.size != 1:
        raise ValueError(f"{path.name} field {field} is not scalar")
    return float(arr)


def _task_names(mat: dict[str, Any]) -> tuple[str, ...]:
    tasks = mat.get("Tasks")
    if tasks is None:
        return ()
    values = np.asarray(tasks).squeeze()
    if values.ndim == 0:
        values = np.asarray([values.item()])
    names: list[str] = []
    for value in values.tolist():
        if isinstance(value, np.ndarray):
            value = value.squeeze().tolist()
        names.append(str(value))
    return tuple(names)


def load_nitrc_recording(path: Path) -> NitrcRecording:
    """Load HbO, HbR, Tasks_labels, and Frequency from one NITRC file."""

    if loadmat is None:
        raise RuntimeError("scipy is required to load NITRC MATLAB files")

    mat = loadmat(path)
    hbo = np.asarray(_require_array(mat, "HbO", path), dtype=np.float32)
    hbr = np.asarray(_require_array(mat, "HbR", path), dtype=np.float32)
    labels = np.asarray(_require_array(mat, "Tasks_labels", path)).squeeze().astype(np.int64)
    frequency = _safe_float_scalar(mat.get("Frequency"), "Frequency", path)
    task_names = _task_names(mat)

    if hbo.ndim != 2 or hbr.ndim != 2:
        raise ValueError(f"{path.name} HbO/HbR must be 2D")
    if hbo.shape != hbr.shape:
        raise ValueError(f"{path.name} HbO/HbR shape mismatch: {hbo.shape} vs {hbr.shape}")
    if labels.ndim != 1:
        raise ValueError(f"{path.name} Tasks_labels must be 1D after squeeze")
    if labels.shape[0] != hbo.shape[0]:
        raise ValueError(f"{path.name} label/sample mismatch: {labels.shape[0]} vs {hbo.shape[0]}")

    return NitrcRecording(
        path=path,
        subject_id=subject_from_nitrc_name(path.stem),
        session_id=session_from_nitrc_name(path.stem),
        hbo=hbo,
        hbr=hbr,
        labels=labels,
        sampling_rate_hz=frequency,
        label_field="Tasks_labels",
        task_names=task_names,
    )


def label_counts(labels: np.ndarray) -> dict[str, int]:
    values, counts = np.unique(np.asarray(labels).astype(int), return_counts=True)
    return {str(int(value)): int(count) for value, count in zip(values, counts)}


def validate_labels(labels: np.ndarray, protocol: LabelProtocol) -> dict[str, Any]:
    """Return label validity information without mutating labels."""

    observed = set(int(value) for value in np.unique(labels))
    valid = set(protocol.valid_labels)
    invalid = sorted(observed - valid)
    missing = sorted(valid - observed)
    return {
        "observed_labels": sorted(observed),
        "missing_valid_labels": missing,
        "unexpected_labels": invalid,
        "is_valid": not invalid,
    }
