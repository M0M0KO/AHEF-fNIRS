"""Event-aligned, fixed-rate fNIRS sequences for the V4 HA-RSTGT route."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from src.data.external_protocols import HEFMIEpochSubjectRecord
from src.data.hefmi import HefmiFnirsEpoch, load_hefmi_fnirs_epoch
from src.data.hemodynamic_events import HemodynamicEventConfig
from src.data.label_protocol import NitrcRecording, load_nitrc_recording
from src.data.sequence_cache import cache_record_key
from src.evaluation.loso import resolve_record_path


CACHE_FORMAT = "v4_event_sequence_1"


@dataclass(frozen=True)
class EventSequenceConfig:
    """Frozen V4 event timing and common sampling grid."""

    target_sampling_rate_hz: float = 2.0
    event: HemodynamicEventConfig = field(default_factory=HemodynamicEventConfig)

    def __post_init__(self) -> None:
        if self.target_sampling_rate_hz <= 0:
            raise ValueError("target_sampling_rate_hz must be positive")
        samples = (self.event.response_end_s - self.event.response_start_s) * self.target_sampling_rate_hz
        if not math.isclose(samples, round(samples), rel_tol=0.0, abs_tol=1e-9):
            raise ValueError("response duration must contain an integer number of target samples")

    @property
    def response_times_s(self) -> np.ndarray:
        count = int(
            round(
                (self.event.response_end_s - self.event.response_start_s)
                * self.target_sampling_rate_hz
            )
        )
        return (
            self.event.response_start_s
            + np.arange(count, dtype=np.float32) / float(self.target_sampling_rate_hz)
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_sampling_rate_hz": float(self.target_sampling_rate_hz),
            "event": self.event.to_dict(),
        }


@dataclass(frozen=True)
class EventSequenceMatrix:
    """Fixed-rate event sequences and auditable sample metadata."""

    X: np.ndarray
    y: np.ndarray
    metadata: list[dict[str, Any]]
    feature_names: list[str]
    response_times_s: np.ndarray
    records_loaded: int

    @property
    def events_loaded(self) -> int:
        return int(self.y.shape[0])

    def summary(self) -> dict[str, Any]:
        values, counts = np.unique(self.y, return_counts=True) if self.y.size else ([], [])
        return {
            "records_loaded": int(self.records_loaded),
            "events_loaded": self.events_loaded,
            "shape": list(self.X.shape),
            "feature_count": len(self.feature_names),
            "response_times_s": self.response_times_s.astype(float).tolist(),
            "class_counts": {str(int(label)): int(count) for label, count in zip(values, counts)},
        }


def resample_event_response(
    response: np.ndarray,
    *,
    source_sampling_rate_hz: float,
    config: EventSequenceConfig | None = None,
) -> np.ndarray:
    """Resample one baseline-corrected response onto the frozen V4 time grid."""

    cfg = config or EventSequenceConfig()
    signal = np.asarray(response, dtype=np.float32)
    if signal.ndim != 2 or signal.shape[0] < 2 or signal.shape[1] < 1:
        raise ValueError("response must be time x features with at least two samples")
    if source_sampling_rate_hz <= 0:
        raise ValueError("source_sampling_rate_hz must be positive")
    if not np.all(np.isfinite(signal)):
        raise ValueError("response contains non-finite values")
    source_times = (
        cfg.event.response_start_s
        + np.arange(signal.shape[0], dtype=np.float64) / float(source_sampling_rate_hz)
    )
    target_times = cfg.response_times_s.astype(np.float64)
    if target_times[-1] > source_times[-1] + 1e-9:
        raise ValueError(
            f"source response ends at {source_times[-1]:.6g}s before target {target_times[-1]:.6g}s"
        )
    columns = [np.interp(target_times, source_times, signal[:, index]) for index in range(signal.shape[1])]
    return np.stack(columns, axis=1).astype(np.float32)


def extract_nitrc_record_event_sequences(
    recording: NitrcRecording,
    *,
    record_id: str | None = None,
    config: EventSequenceConfig | None = None,
    labels: Sequence[int] = (1, 2, 3),
) -> EventSequenceMatrix:
    """Extract NITRC events with a label-0 pre-task baseline."""

    cfg = config or EventSequenceConfig()
    event_cfg = cfg.event
    fs = float(recording.sampling_rate_hz)
    allowed = {int(label) for label in labels}
    signal = np.concatenate([recording.hbo, recording.hbr], axis=1).astype(np.float32)
    feature_names = [f"hbo_ch{index + 1:02d}" for index in range(recording.channels)] + [
        f"hbr_ch{index + 1:02d}" for index in range(recording.channels)
    ]
    starts = np.flatnonzero(np.r_[True, recording.labels[1:] != recording.labels[:-1]])
    rows: list[np.ndarray] = []
    y: list[int] = []
    metadata: list[dict[str, Any]] = []

    for onset in starts.tolist():
        label = int(recording.labels[onset])
        if label not in allowed:
            continue
        baseline_start = onset + int(round(event_cfg.baseline_start_s * fs))
        baseline_end = onset + int(round(event_cfg.baseline_end_s * fs))
        response_start = onset + int(round(event_cfg.response_start_s * fs))
        response_end = onset + int(round(event_cfg.response_end_s * fs))
        if baseline_start < 0 or response_end > signal.shape[0]:
            continue
        baseline_labels = recording.labels[baseline_start:baseline_end]
        baseline_mask = baseline_labels == event_cfg.nitrc_baseline_label
        if int(baseline_mask.sum()) < int(math.ceil(event_cfg.nitrc_min_baseline_s * fs)):
            continue
        baseline = np.median(signal[baseline_start:baseline_end][baseline_mask], axis=0)
        response = signal[response_start:response_end] - baseline[None, :]
        rows.append(resample_event_response(response, source_sampling_rate_hz=fs, config=cfg))
        y.append(label)
        metadata.append(
            {
                "record": str(record_id or recording.path.as_posix()),
                "subject": recording.subject_id,
                "session": recording.session_id,
                "event_onset": int(onset),
                "start": int(response_start),
                "end": int(response_end),
                "source_start": int(response_start),
                "source_end": int(response_end),
                "source_sampling_rate_hz": fs,
                "baseline_samples": int(baseline_mask.sum()),
                "label": label,
            }
        )
    return _event_sequence_matrix(
        rows,
        y,
        metadata,
        feature_names,
        cfg.response_times_s,
        records_loaded=1,
    )


def extract_hefmi_epoch_event_sequences(
    epoch: HefmiFnirsEpoch,
    *,
    record_id: str | None = None,
    signals: Sequence[str] = ("oxy", "doxy"),
    config: EventSequenceConfig | None = None,
) -> EventSequenceMatrix:
    """Extract the common HEFMI task response and resample every trial."""

    cfg = config or EventSequenceConfig()
    event_cfg = cfg.event
    sequences, feature_names = epoch.to_sequences(signals=signals)
    fs = float(epoch.sampling_rate_hz)
    baseline_start = int(round((event_cfg.hefmi_task_onset_s + event_cfg.baseline_start_s) * fs))
    baseline_end = int(round((event_cfg.hefmi_task_onset_s + event_cfg.baseline_end_s) * fs))
    response_start = int(round((event_cfg.hefmi_task_onset_s + event_cfg.response_start_s) * fs))
    response_end = int(round((event_cfg.hefmi_task_onset_s + event_cfg.response_end_s) * fs))
    if baseline_start < 0 or response_end > sequences.shape[1]:
        raise ValueError(
            f"HEFMI epoch has {sequences.shape[1]} samples, insufficient for configured interval at fs={fs}"
        )

    rows: list[np.ndarray] = []
    metadata: list[dict[str, Any]] = []
    for trial_index, sequence in enumerate(sequences):
        baseline = np.median(sequence[baseline_start:baseline_end], axis=0)
        response = sequence[response_start:response_end] - baseline[None, :]
        rows.append(resample_event_response(response, source_sampling_rate_hz=fs, config=cfg))
        metadata.append(
            {
                "record": str(record_id or epoch.path.as_posix()),
                "subject": epoch.subject_id,
                "session": epoch.run_label,
                "trial_index": int(trial_index),
                "event_onset": int(round(event_cfg.hefmi_task_onset_s * fs)),
                "start": int(response_start),
                "end": int(response_end),
                "source_start": int(response_start),
                "source_end": int(response_end),
                "source_sampling_rate_hz": fs,
                "baseline_samples": int(baseline_end - baseline_start),
                "label": int(epoch.labels[trial_index]),
            }
        )
    return _event_sequence_matrix(
        rows,
        epoch.labels.astype(int).tolist(),
        metadata,
        feature_names,
        cfg.response_times_s,
        records_loaded=1,
    )


def build_nitrc_event_sequence_matrix(
    record_paths: Sequence[str | Path],
    *,
    project_root: Path,
    raw_root: Path,
    config: EventSequenceConfig | None = None,
    max_records: int | None = None,
) -> EventSequenceMatrix:
    matrices = []
    for record in list(record_paths)[:max_records]:
        path = resolve_record_path(record, project_root=project_root, raw_root=raw_root)
        matrices.append(
            extract_nitrc_record_event_sequences(
                load_nitrc_recording(path),
                record_id=str(record),
                config=config,
            )
        )
    return concatenate_event_sequence_matrices(matrices)


def build_hefmi_event_sequence_matrix(
    record_paths: Sequence[str | Path],
    *,
    project_root: Path,
    raw_root: Path,
    manifest_by_file: dict[str, HEFMIEpochSubjectRecord],
    signals: Sequence[str] = ("oxy", "doxy"),
    config: EventSequenceConfig | None = None,
    max_records: int | None = None,
) -> EventSequenceMatrix:
    matrices = []
    files_dir = raw_root.resolve() / "hefmi_ich" / "files"
    for record in list(record_paths)[:max_records]:
        path = _resolve_hefmi_record(record, project_root=project_root, raw_root=raw_root, files_dir=files_dir)
        epoch = load_hefmi_fnirs_epoch(path, manifest_record=manifest_by_file.get(path.name))
        matrices.append(
            extract_hefmi_epoch_event_sequences(
                epoch,
                record_id=str(record),
                signals=signals,
                config=config,
            )
        )
    return concatenate_event_sequence_matrices(matrices)


def concatenate_event_sequence_matrices(
    matrices: Sequence[EventSequenceMatrix],
) -> EventSequenceMatrix:
    available = [matrix for matrix in matrices if matrix.events_loaded]
    if not available:
        return EventSequenceMatrix(
            X=np.empty((0, 0, 0), dtype=np.float32),
            y=np.empty((0,), dtype=np.int64),
            metadata=[],
            feature_names=[],
            response_times_s=np.empty((0,), dtype=np.float32),
            records_loaded=len(matrices),
        )
    names = available[0].feature_names
    times = available[0].response_times_s
    for matrix in available[1:]:
        if matrix.feature_names != names:
            raise ValueError("event sequence feature layouts differ across records")
        if not np.array_equal(matrix.response_times_s, times):
            raise ValueError("event sequence time grids differ across records")
    return EventSequenceMatrix(
        X=np.concatenate([matrix.X for matrix in available], axis=0).astype(np.float32),
        y=np.concatenate([matrix.y for matrix in available]).astype(np.int64),
        metadata=[item for matrix in available for item in matrix.metadata],
        feature_names=list(names),
        response_times_s=times.astype(np.float32, copy=True),
        records_loaded=sum(matrix.records_loaded for matrix in matrices),
    )


class EventSequenceCache:
    """Machine-independent record-indexed V4 event cache."""

    def __init__(
        self,
        *,
        path: Path,
        matrix: EventSequenceMatrix,
        records: list[str],
        record_index: np.ndarray,
        protocol: dict[str, Any],
    ) -> None:
        self.path = Path(path)
        self.matrix = matrix
        self.records = [str(record) for record in records]
        self.record_index = np.asarray(record_index, dtype=np.int32)
        self.protocol = dict(protocol)
        if self.record_index.shape != (matrix.events_loaded,):
            raise ValueError("record_index must contain one entry per cached event")
        if self.record_index.size and (
            self.record_index.min() < 0 or self.record_index.max() >= len(self.records)
        ):
            raise ValueError("record_index contains an out-of-range record id")
        self._indices = {
            record: np.flatnonzero(self.record_index == index)
            for index, record in enumerate(self.records)
        }
        self._aliases: dict[str, np.ndarray] = {}
        alias_sources: dict[str, str] = {}
        for record, rows in self._indices.items():
            alias = cache_record_key(record)
            previous = alias_sources.get(alias)
            if previous is not None and previous != record:
                raise ValueError(f"ambiguous event-cache alias {alias!r}: {previous!r} and {record!r}")
            self._aliases[alias] = rows
            alias_sources[alias] = record

    def select_records(
        self,
        records: Sequence[str | Path],
        *,
        max_records: int | None = None,
    ) -> EventSequenceMatrix:
        selected = [str(record) for record in records][:max_records]
        rows = []
        missing = []
        for record in selected:
            indices = self._indices.get(record)
            if indices is None:
                indices = self._aliases.get(cache_record_key(record))
            if indices is None:
                missing.append(record)
            else:
                rows.append(indices)
        if missing:
            raise KeyError(f"{self.path} cache missing {len(missing)} records; first={missing[0]}")
        indices = np.concatenate(rows) if rows else np.empty((0,), dtype=int)
        return EventSequenceMatrix(
            X=self.matrix.X[indices],
            y=self.matrix.y[indices],
            metadata=[self.matrix.metadata[int(index)] for index in indices],
            feature_names=list(self.matrix.feature_names),
            response_times_s=self.matrix.response_times_s.astype(np.float32, copy=True),
            records_loaded=len(selected),
        )


def save_event_sequence_cache(
    path: Path,
    *,
    matrix: EventSequenceMatrix,
    records: Sequence[str],
    record_index: np.ndarray,
    dataset: str,
    protocol: dict[str, Any],
) -> None:
    index = np.asarray(record_index, dtype=np.int32)
    if index.shape != (matrix.events_loaded,):
        raise ValueError("record_index must contain one entry per event")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        X=matrix.X,
        y=matrix.y,
        record_index=index,
        records=np.asarray([str(record) for record in records]),
        feature_names=np.asarray(matrix.feature_names),
        response_times_s=matrix.response_times_s,
    )
    sidecar = {
        "cache_format": CACHE_FORMAT,
        "dataset": dataset,
        "protocol": protocol,
        "metadata": matrix.metadata,
        "records": [str(record) for record in records],
        "summary": matrix.summary(),
    }
    path.with_suffix(".json").write_text(
        json.dumps(sidecar, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def load_event_sequence_cache(path: Path) -> EventSequenceCache:
    source = path.resolve()
    payload = json.loads(source.with_suffix(".json").read_text(encoding="utf-8"))
    if payload.get("cache_format") != CACHE_FORMAT:
        raise ValueError(f"unsupported V4 event cache format: {payload.get('cache_format')!r}")
    arrays = np.load(source, allow_pickle=False)
    matrix = EventSequenceMatrix(
        X=arrays["X"].astype(np.float32),
        y=arrays["y"].astype(np.int64),
        metadata=list(payload["metadata"]),
        feature_names=[str(item) for item in arrays["feature_names"].tolist()],
        response_times_s=arrays["response_times_s"].astype(np.float32),
        records_loaded=len(arrays["records"]),
    )
    return EventSequenceCache(
        path=source,
        matrix=matrix,
        records=[str(item) for item in arrays["records"].tolist()],
        record_index=arrays["record_index"],
        protocol=dict(payload.get("protocol", {})),
    )


def _event_sequence_matrix(
    rows: Sequence[np.ndarray],
    labels: Sequence[int],
    metadata: list[dict[str, Any]],
    feature_names: list[str],
    response_times_s: np.ndarray,
    *,
    records_loaded: int,
) -> EventSequenceMatrix:
    X = (
        np.asarray(rows, dtype=np.float32)
        if rows
        else np.empty((0, response_times_s.size, len(feature_names)), dtype=np.float32)
    )
    return EventSequenceMatrix(
        X=X,
        y=np.asarray(labels, dtype=np.int64),
        metadata=metadata,
        feature_names=list(feature_names),
        response_times_s=response_times_s.astype(np.float32, copy=True),
        records_loaded=records_loaded,
    )


def _resolve_hefmi_record(
    record: str | Path,
    *,
    project_root: Path,
    raw_root: Path,
    files_dir: Path,
) -> Path:
    path = Path(record)
    candidates = [path] if path.is_absolute() else [project_root / path]
    parts = path.parts
    if len(parts) >= 2 and parts[0] == "data" and parts[1] == "raw":
        candidates.append(raw_root.joinpath(*parts[2:]))
    candidates.append(files_dir / path.name)
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    raise FileNotFoundError(f"cannot resolve HEFMI record: {record}")
