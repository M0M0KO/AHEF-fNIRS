"""HEFMI-ICH fNIRS epoch loading and subject split utilities."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

try:
    from scipy.io import loadmat
except ImportError:  # pragma: no cover - reported at runtime
    loadmat = None

from src.data.external_protocols import (
    HEFMI_EPOCH_LABEL_PROTOCOL,
    HEFMIEpochSubjectRecord,
    build_hefmi_epoch_subject_manifest,
)
from src.data.label_protocol import LabelProtocol


HEFMI_FNIRS_EPOCH_PROTOCOL = LabelProtocol(
    dataset="hefmi_ich_fnirs_epoch",
    label_field="epo.oxy.y",
    valid_labels=(0, 1),
    classification_labels=(0, 1),
    label_names={0: "left_motor_imagery", 1: "right_motor_imagery"},
    notes=(
        "HEFMI-ICH bundled epoch-generation code sets y=0 for left MI and y=1 for right MI. "
        "The fNIRS epoch files contain oxy/doxy/toxy branches; local audit found doxy and toxy "
        "identical in readable files, so downstream papers must describe the exact signal fields used."
    ),
)


@dataclass(frozen=True)
class HefmiFnirsEpoch:
    """One HEFMI fNIRS epoch file, shaped time x channels x trials."""

    path: Path
    subject_id: str
    clinical_group: str
    session_order: int
    run_label: str
    oxy: np.ndarray
    doxy: np.ndarray
    toxy: np.ndarray
    labels: np.ndarray
    sampling_rate_hz: float
    label_field: str = "epo.oxy.y"

    @property
    def samples(self) -> int:
        return int(self.oxy.shape[0])

    @property
    def channels(self) -> int:
        return int(self.oxy.shape[1])

    @property
    def trials(self) -> int:
        return int(self.oxy.shape[2])

    def to_sequences(self, signals: Sequence[str] = ("oxy", "doxy")) -> tuple[np.ndarray, list[str]]:
        """Return trials x time x features sequence tensor."""

        parts: list[np.ndarray] = []
        feature_names: list[str] = []
        for signal in signals:
            if signal not in {"oxy", "doxy", "toxy"}:
                raise ValueError(f"unsupported HEFMI signal field: {signal}")
            arr = getattr(self, signal)
            parts.append(np.moveaxis(arr, 2, 0))
            feature_names.extend(f"{signal}_ch{channel + 1:02d}" for channel in range(self.channels))
        return np.concatenate(parts, axis=2).astype(np.float32), feature_names

    def summary(self) -> dict[str, Any]:
        values, counts = np.unique(self.labels, return_counts=True)
        return {
            "path": self.path.as_posix(),
            "subject_id": self.subject_id,
            "clinical_group": self.clinical_group,
            "session_order": int(self.session_order),
            "run_label": self.run_label,
            "samples": self.samples,
            "channels": self.channels,
            "trials": self.trials,
            "sampling_rate_hz": float(self.sampling_rate_hz),
            "label_counts": {str(int(value)): int(count) for value, count in zip(values, counts)},
            "doxy_toxy_mean_abs_diff": float(np.nanmean(np.abs(self.doxy - self.toxy))),
        }


@dataclass(frozen=True)
class HefmiSequenceMatrix:
    X: np.ndarray
    y: np.ndarray
    metadata: list[dict[str, Any]]
    feature_names: list[str]
    records_loaded: int
    trials_loaded: int

    def summary(self) -> dict[str, Any]:
        values, counts = np.unique(self.y, return_counts=True) if self.y.size else ([], [])
        return {
            "records_loaded": int(self.records_loaded),
            "trials_loaded": int(self.trials_loaded),
            "shape": list(self.X.shape),
            "class_counts": {str(int(label)): int(count) for label, count in zip(values, counts)},
        }


@dataclass(frozen=True)
class HefmiFeatureMatrix:
    X: np.ndarray
    y: np.ndarray
    metadata: list[dict[str, Any]]
    feature_names: list[str]
    records_loaded: int
    trials_loaded: int

    def summary(self) -> dict[str, Any]:
        values, counts = np.unique(self.y, return_counts=True) if self.y.size else ([], [])
        return {
            "records_loaded": int(self.records_loaded),
            "trials_loaded": int(self.trials_loaded),
            "shape": list(self.X.shape),
            "class_counts": {str(int(label)): int(count) for label, count in zip(values, counts)},
        }


def hefmi_dataset_dir(raw_root: Path) -> Path:
    return raw_root.resolve() / "hefmi_ich"


def hefmi_files_dir(raw_root: Path) -> Path:
    return hefmi_dataset_dir(raw_root) / "files"


def hefmi_figshare_json(raw_root: Path) -> Path:
    return hefmi_dataset_dir(raw_root) / "_source" / "figshare_article.json"


def find_hefmi_fnirs_epoch_manifest(raw_root: Path) -> tuple[list[HEFMIEpochSubjectRecord], list[dict[str, str]]]:
    """Build the fNIRS epoch manifest from raw Figshare metadata."""

    records, failures = build_hefmi_epoch_subject_manifest(hefmi_figshare_json(raw_root), hefmi_files_dir(raw_root))
    fnirs_records = [record for record in records if record.modality == "fnirs"]
    fnirs_files = {record.local_file_name for record in fnirs_records}
    fnirs_failures = [failure for failure in failures if failure.get("file_name") in fnirs_files]
    return fnirs_records, fnirs_failures


def _as_float_array(value: Any, *, field: str, path: Path) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"{path.name} field {field} must be 3D time x channels x trials")
    return arr


def _as_labels(value: Any, *, field: str, path: Path) -> np.ndarray:
    labels = np.asarray(value).reshape(-1).astype(np.int64)
    if labels.ndim != 1 or labels.size == 0:
        raise ValueError(f"{path.name} field {field} must be a non-empty 1D label vector")
    return labels


def _scalar_float(value: Any, *, field: str, path: Path) -> float:
    arr = np.asarray(value).squeeze()
    if arr.size != 1:
        raise ValueError(f"{path.name} field {field} must be scalar")
    return float(arr)


def load_hefmi_fnirs_epoch(path: Path, *, manifest_record: HEFMIEpochSubjectRecord | None = None) -> HefmiFnirsEpoch:
    """Load one HEFMI fNIRS epoch file with explicit label checks."""

    if loadmat is None:
        raise RuntimeError("scipy is required to load HEFMI MATLAB files")

    mat = loadmat(path, squeeze_me=True, struct_as_record=False)
    epo = mat.get("epo")
    if epo is None:
        raise ValueError(f"{path.name} missing epo struct")
    oxy_struct = getattr(epo, "oxy", None)
    doxy_struct = getattr(epo, "doxy", None)
    toxy_struct = getattr(epo, "toxy", None)
    if oxy_struct is None or doxy_struct is None or toxy_struct is None:
        raise ValueError(f"{path.name} missing one of epo.oxy/epo.doxy/epo.toxy")

    oxy = _as_float_array(getattr(oxy_struct, "X", None), field="epo.oxy.X", path=path)
    doxy = _as_float_array(getattr(doxy_struct, "X", None), field="epo.doxy.X", path=path)
    toxy = _as_float_array(getattr(toxy_struct, "X", None), field="epo.toxy.X", path=path)
    labels = _as_labels(getattr(oxy_struct, "y", None), field="epo.oxy.y", path=path)
    doxy_labels = _as_labels(getattr(doxy_struct, "y", None), field="epo.doxy.y", path=path)
    toxy_labels = _as_labels(getattr(toxy_struct, "y", None), field="epo.toxy.y", path=path)

    if oxy.shape != doxy.shape or oxy.shape != toxy.shape:
        raise ValueError(f"{path.name} oxy/doxy/toxy shape mismatch")
    if labels.size != oxy.shape[2]:
        raise ValueError(f"{path.name} label/trial mismatch: {labels.size} vs {oxy.shape[2]}")
    if not np.array_equal(labels, doxy_labels) or not np.array_equal(labels, toxy_labels):
        raise ValueError(f"{path.name} oxy/doxy/toxy labels differ")
    observed = set(int(value) for value in np.unique(labels))
    allowed = set(HEFMI_EPOCH_LABEL_PROTOCOL)
    if observed - allowed:
        raise ValueError(f"{path.name} unexpected HEFMI labels: {sorted(observed - allowed)}")

    fs = _scalar_float(getattr(oxy_struct, "fs", None), field="epo.oxy.fs", path=path)
    subject_id = manifest_record.subject_id if manifest_record is not None else "unknown"
    clinical_group = manifest_record.clinical_group if manifest_record is not None else "unknown"
    session_order = manifest_record.session_order if manifest_record is not None else 0
    run_label = manifest_record.run_label if manifest_record is not None else path.stem
    return HefmiFnirsEpoch(
        path=path,
        subject_id=subject_id,
        clinical_group=clinical_group,
        session_order=session_order,
        run_label=run_label,
        oxy=oxy,
        doxy=doxy,
        toxy=toxy,
        labels=labels,
        sampling_rate_hz=fs,
    )


def relative_to_project(path: Path, project_root: Path) -> str:
    try:
        return path.resolve().relative_to(project_root.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def build_hefmi_loso_split(
    manifest: Sequence[HEFMIEpochSubjectRecord],
    *,
    project_root: Path,
    raw_root: Path,
    clinical_groups: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Build a subject-level LOSO split for HEFMI fNIRS epoch files."""

    allowed_groups = set(str(group) for group in clinical_groups) if clinical_groups is not None else None
    selected = [
        record
        for record in manifest
        if record.modality == "fnirs" and record.subject_id != "sub-00" and record.labels_match_protocol
        and (allowed_groups is None or record.clinical_group in allowed_groups)
    ]
    subject_to_records: dict[str, list[str]] = defaultdict(list)
    subject_group: dict[str, str] = {}
    files_dir = hefmi_files_dir(raw_root)
    for record in selected:
        path = files_dir / record.local_file_name
        if record.samples is None or not path.exists():
            continue
        subject_to_records[record.subject_id].append(relative_to_project(path, project_root))
        subject_group[record.subject_id] = record.clinical_group

    subjects = sorted(subject_to_records)
    folds = []
    for subject in subjects:
        train_subjects = [item for item in subjects if item != subject]
        folds.append(
            {
                "fold_id": f"test_{subject}",
                "test_subject": subject,
                "test_group": subject_group.get(subject),
                "train_subjects": train_subjects,
                "train_groups": {group: sum(1 for item in train_subjects if subject_group.get(item) == group) for group in sorted(set(subject_group.values()))},
                "test_records": sorted(subject_to_records[subject]),
                "train_records": sorted(path for train_subject in train_subjects for path in subject_to_records[train_subject]),
            }
        )
    if allowed_groups == {"ich_patient"}:
        dataset = "hefmi_ich_fnirs_epoch_patient"
        cohort = "ich_patient"
    elif allowed_groups == {"healthy"}:
        dataset = "hefmi_ich_fnirs_epoch_healthy"
        cohort = "healthy"
    else:
        dataset = "hefmi_ich_fnirs_epoch_pooled"
        cohort = "pooled"
    return {
        "dataset": dataset,
        "cohort": cohort,
        "split_type": "subject_level_loso",
        "source_rule": "Figshare file-id order with 1_epo.mat subject boundary; subjects 1-17 healthy, 18-37 ICH patient",
        "subjects": subjects,
        "subject_groups": {subject: subject_group.get(subject) for subject in subjects},
        "n_subjects": len(subjects),
        "n_folds": len(folds),
        "folds": folds,
    }


def build_hefmi_sequence_matrix(
    record_paths: Sequence[str | Path],
    *,
    project_root: Path,
    raw_root: Path,
    manifest_by_file: dict[str, HEFMIEpochSubjectRecord],
    signals: Sequence[str] = ("oxy", "doxy"),
    max_records: int | None = None,
) -> HefmiSequenceMatrix:
    """Load HEFMI epoch files as trial-level sequence tensors."""

    selected = list(record_paths)
    if max_records is not None:
        selected = selected[:max_records]

    X_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    metadata: list[dict[str, Any]] = []
    feature_names: list[str] | None = None
    files_dir = hefmi_files_dir(raw_root)
    for record_path in selected:
        path = Path(record_path)
        if not path.is_absolute():
            parts = path.parts
            project_candidate = project_root / path
            if project_candidate.exists():
                path = project_candidate
            elif len(parts) >= 2 and parts[0] == "data" and parts[1] == "raw":
                path = raw_root.joinpath(*parts[2:])
            else:
                path = project_candidate
        if not path.exists():
            path = files_dir / Path(record_path).name
        manifest_record = manifest_by_file.get(path.name)
        epoch = load_hefmi_fnirs_epoch(path, manifest_record=manifest_record)
        X_record, names = epoch.to_sequences(signals=signals)
        if feature_names is None:
            feature_names = names
        X_parts.append(X_record)
        y_parts.append(epoch.labels.astype(np.int64))
        metadata.extend(_trial_metadata(epoch, trial_index) for trial_index in range(epoch.trials))

    if not X_parts:
        return HefmiSequenceMatrix(
            X=np.empty((0, 0, 0), dtype=np.float32),
            y=np.empty((0,), dtype=np.int64),
            metadata=[],
            feature_names=[],
            records_loaded=0,
            trials_loaded=0,
        )
    X = np.vstack(X_parts).astype(np.float32)
    y = np.concatenate(y_parts).astype(np.int64)
    return HefmiSequenceMatrix(
        X=X,
        y=y,
        metadata=metadata,
        feature_names=feature_names or [],
        records_loaded=len(selected),
        trials_loaded=int(y.shape[0]),
    )


def make_hefmi_feature_names(feature_names: Sequence[str]) -> list[str]:
    stats = ("mean", "std", "min", "max", "ptp", "slope")
    return [f"{feature}_{stat}" for stat in stats for feature in feature_names]


def _trial_stats(sequence: np.ndarray) -> np.ndarray:
    mean = sequence.mean(axis=0)
    std = sequence.std(axis=0)
    minimum = sequence.min(axis=0)
    maximum = sequence.max(axis=0)
    ptp = maximum - minimum
    slope = (sequence[-1] - sequence[0]) / max(sequence.shape[0] - 1, 1)
    return np.concatenate([mean, std, minimum, maximum, ptp, slope], axis=0)


def extract_hefmi_trial_features(
    record_path: str | Path,
    *,
    project_root: Path,
    raw_root: Path,
    manifest_by_file: dict[str, HEFMIEpochSubjectRecord],
    signals: Sequence[str] = ("oxy", "doxy"),
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], list[str]]:
    matrix = build_hefmi_sequence_matrix(
        [record_path],
        project_root=project_root,
        raw_root=raw_root,
        manifest_by_file=manifest_by_file,
        signals=signals,
    )
    if matrix.X.shape[0] == 0:
        return (
            np.empty((0, 0), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
            [],
            make_hefmi_feature_names(matrix.feature_names),
        )
    rows = np.asarray([_trial_stats(trial) for trial in matrix.X], dtype=np.float32)
    return rows, matrix.y, matrix.metadata, make_hefmi_feature_names(matrix.feature_names)


def build_hefmi_feature_matrix(
    record_paths: Sequence[str | Path],
    *,
    project_root: Path,
    raw_root: Path,
    manifest_by_file: dict[str, HEFMIEpochSubjectRecord],
    signals: Sequence[str] = ("oxy", "doxy"),
    max_records: int | None = None,
) -> HefmiFeatureMatrix:
    """Load HEFMI epoch files and return trial-level feature statistics."""

    selected = list(record_paths)
    if max_records is not None:
        selected = selected[:max_records]

    X_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    metadata: list[dict[str, Any]] = []
    feature_names: list[str] | None = None
    for record in selected:
        X_record, y_record, meta_record, names = extract_hefmi_trial_features(
            record,
            project_root=project_root,
            raw_root=raw_root,
            manifest_by_file=manifest_by_file,
            signals=signals,
        )
        if feature_names is None:
            feature_names = names
        X_parts.append(X_record)
        y_parts.append(y_record)
        metadata.extend(meta_record)

    if not X_parts:
        names = feature_names or []
        return HefmiFeatureMatrix(
            X=np.empty((0, len(names)), dtype=np.float32),
            y=np.empty((0,), dtype=np.int64),
            metadata=[],
            feature_names=names,
            records_loaded=0,
            trials_loaded=0,
        )

    X = np.vstack(X_parts).astype(np.float32)
    y = np.concatenate(y_parts).astype(np.int64)
    return HefmiFeatureMatrix(
        X=X,
        y=y,
        metadata=metadata,
        feature_names=feature_names or [],
        records_loaded=len(selected),
        trials_loaded=int(y.shape[0]),
    )


def summarize_hefmi_epochs(records: Iterable[HefmiFnirsEpoch]) -> dict[str, Any]:
    records = list(records)
    label_counts: Counter[str] = Counter()
    subjects: dict[str, Counter[str]] = defaultdict(Counter)
    groups: Counter[str] = Counter()
    shapes: Counter[str] = Counter()
    doxy_toxy_equal = 0
    max_doxy_toxy_diff = 0.0
    for record in records:
        groups[record.clinical_group] += 1
        shapes[f"{record.samples}x{record.channels}x{record.trials}"] += 1
        diff = float(np.nanmean(np.abs(record.doxy - record.toxy)))
        max_doxy_toxy_diff = max(max_doxy_toxy_diff, diff)
        if diff <= 1e-12:
            doxy_toxy_equal += 1
        for value, count in zip(*np.unique(record.labels, return_counts=True)):
            label_counts[str(int(value))] += int(count)
            subjects[record.subject_id][str(int(value))] += int(count)
    return {
        "records": len(records),
        "subjects": len(subjects),
        "record_groups": dict(sorted(groups.items())),
        "shape_counts": dict(sorted(shapes.items())),
        "label_counts": dict(sorted(label_counts.items(), key=lambda item: int(item[0]))),
        "subject_label_counts": {
            subject: dict(sorted(counter.items(), key=lambda item: int(item[0]))) for subject, counter in sorted(subjects.items())
        },
        "doxy_toxy_equal_records": doxy_toxy_equal,
        "max_doxy_toxy_mean_abs_diff": max_doxy_toxy_diff,
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _trial_metadata(epoch: HefmiFnirsEpoch, trial_index: int) -> dict[str, Any]:
    return {
        "record": epoch.path.as_posix(),
        "subject": epoch.subject_id,
        "clinical_group": epoch.clinical_group,
        "session": f"session_order_{epoch.session_order}",
        "run_label": epoch.run_label,
        "trial": int(trial_index),
        "label": int(epoch.labels[trial_index]),
    }


def record_manifest_by_file(manifest: Sequence[HEFMIEpochSubjectRecord]) -> dict[str, HEFMIEpochSubjectRecord]:
    return {record.local_file_name: record for record in manifest}


def label_counts(labels: np.ndarray) -> dict[str, int]:
    values, counts = np.unique(np.asarray(labels).astype(int), return_counts=True)
    return {str(int(value)): int(count) for value, count in zip(values, counts)}


def asdict_list(records: Iterable[Any]) -> list[dict[str, Any]]:
    return [asdict(record) for record in records]
