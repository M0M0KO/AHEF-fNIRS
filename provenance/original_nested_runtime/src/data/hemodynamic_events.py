"""Event-aligned hemodynamic features for the V3.1 linear anchor screen."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from src.data.hefmi import HefmiFnirsEpoch, load_hefmi_fnirs_epoch
from src.data.external_protocols import HEFMIEpochSubjectRecord
from src.data.label_protocol import NitrcRecording, load_nitrc_recording
from src.data.sequence_cache import cache_record_key
from src.evaluation.loso import resolve_record_path


@dataclass(frozen=True)
class HemodynamicEventConfig:
    """Frozen event timing and fixed-basis settings used by V3.1."""

    baseline_start_s: float = -2.0
    baseline_end_s: float = 0.0
    response_start_s: float = 0.0
    response_end_s: float = 15.0
    hefmi_task_onset_s: float = 12.0
    hrf_delays_s: tuple[float, ...] = (0.0, 2.0, 4.0)
    fir_edges_s: tuple[float, ...] = (0.0, 3.0, 6.0, 9.0, 12.0, 15.0)
    nitrc_baseline_label: int = 0
    nitrc_min_baseline_s: float = 0.75

    def __post_init__(self) -> None:
        if not self.baseline_start_s < self.baseline_end_s <= self.response_start_s:
            raise ValueError("baseline interval must end no later than the response interval")
        if not self.response_start_s < self.response_end_s:
            raise ValueError("response interval must be ordered")
        if any(delay < 0 for delay in self.hrf_delays_s):
            raise ValueError("HRF delays must be non-negative")
        if len(self.fir_edges_s) < 2 or any(b <= a for a, b in zip(self.fir_edges_s, self.fir_edges_s[1:])):
            raise ValueError("FIR edges must be strictly increasing")
        if self.fir_edges_s[0] < self.response_start_s or self.fir_edges_s[-1] > self.response_end_s:
            raise ValueError("FIR bins must lie inside the response interval")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class HemodynamicEventMatrix:
    """Paired conventional and fixed-HRF features for identical events."""

    X_statistics: np.ndarray
    X_hrf: np.ndarray
    y: np.ndarray
    metadata: list[dict[str, Any]]
    statistic_feature_names: list[str]
    hrf_feature_names: list[str]
    records_loaded: int

    @property
    def events_loaded(self) -> int:
        return int(self.y.shape[0])

    def summary(self) -> dict[str, Any]:
        values, counts = np.unique(self.y, return_counts=True) if self.y.size else ([], [])
        return {
            "records_loaded": int(self.records_loaded),
            "events_loaded": self.events_loaded,
            "statistics_shape": list(self.X_statistics.shape),
            "hrf_shape": list(self.X_hrf.shape),
            "class_counts": {str(int(label)): int(count) for label, count in zip(values, counts)},
        }


def canonical_hrf(times_s: np.ndarray, *, delay_s: float = 0.0) -> np.ndarray:
    """Return a fixed double-gamma HRF shifted by a non-negative delay."""

    times = np.asarray(times_s, dtype=np.float64) - float(delay_s)
    positive = np.maximum(times, 0.0)
    peak = _gamma_pdf(positive, shape=6.0, scale=1.0)
    undershoot = _gamma_pdf(positive, shape=16.0, scale=1.0) / 6.0
    values = peak - undershoot
    values[times < 0] = 0.0
    return values.astype(np.float32)


def fixed_hrf_features(
    response: np.ndarray,
    *,
    sampling_rate_hz: float,
    feature_names: Sequence[str],
    config: HemodynamicEventConfig,
) -> tuple[np.ndarray, list[str]]:
    """Project one baseline-corrected response onto fixed HRF and FIR bases."""

    signal = _as_sequence(response)
    names = _validate_feature_names(feature_names, signal.shape[1])
    times = config.response_start_s + np.arange(signal.shape[0], dtype=np.float64) / float(sampling_rate_hz)
    values: list[np.ndarray] = []
    output_names: list[str] = []

    for delay in config.hrf_delays_s:
        basis = canonical_hrf(times, delay_s=delay).astype(np.float64)
        denominator = float(np.dot(basis, basis))
        if denominator <= 1e-12:
            coefficients = np.zeros(signal.shape[1], dtype=np.float64)
        else:
            coefficients = basis @ signal / denominator
        values.append(coefficients.astype(np.float32))
        output_names.extend(f"{name}_hrf_delay_{_number_token(delay)}s" for name in names)

    for start_s, end_s in zip(config.fir_edges_s, config.fir_edges_s[1:]):
        mask = (times >= start_s) & (times < end_s)
        if not np.any(mask):
            raise ValueError(f"FIR bin [{start_s}, {end_s}) has no samples")
        values.append(signal[mask].mean(axis=0).astype(np.float32))
        output_names.extend(
            f"{name}_fir_{_number_token(start_s)}_{_number_token(end_s)}s" for name in names
        )
    return np.concatenate(values).astype(np.float32), output_names


def event_statistic_features(
    response: np.ndarray,
    *,
    feature_names: Sequence[str],
) -> tuple[np.ndarray, list[str]]:
    """Return the conventional statistic comparator on the same event response."""

    signal = _as_sequence(response)
    names = _validate_feature_names(feature_names, signal.shape[1])
    minimum = signal.min(axis=0)
    maximum = signal.max(axis=0)
    values = (
        signal.mean(axis=0),
        signal.std(axis=0),
        minimum,
        maximum,
        maximum - minimum,
        (signal[-1] - signal[0]) / max(signal.shape[0] - 1, 1),
    )
    stats = ("mean", "std", "min", "max", "ptp", "slope")
    return (
        np.concatenate(values).astype(np.float32),
        [f"{name}_{stat}" for stat in stats for name in names],
    )


def extract_nitrc_record_events(
    recording: NitrcRecording,
    *,
    record_id: str | None = None,
    config: HemodynamicEventConfig | None = None,
    labels: Sequence[int] = (1, 2, 3),
) -> HemodynamicEventMatrix:
    """Extract task-onset events using only label-0 samples for baseline correction."""

    cfg = config or HemodynamicEventConfig()
    fs = float(recording.sampling_rate_hz)
    allowed = {int(label) for label in labels}
    signal = np.concatenate([recording.hbo, recording.hbr], axis=1).astype(np.float32)
    feature_names = [f"hbo_ch{index + 1:02d}" for index in range(recording.channels)] + [
        f"hbr_ch{index + 1:02d}" for index in range(recording.channels)
    ]
    starts = np.flatnonzero(np.r_[True, recording.labels[1:] != recording.labels[:-1]])
    statistics_rows: list[np.ndarray] = []
    hrf_rows: list[np.ndarray] = []
    y: list[int] = []
    metadata: list[dict[str, Any]] = []
    statistic_names: list[str] = []
    hrf_names: list[str] = []

    for onset in starts.tolist():
        label = int(recording.labels[onset])
        if label not in allowed:
            continue
        baseline_start = onset + int(round(cfg.baseline_start_s * fs))
        baseline_end = onset + int(round(cfg.baseline_end_s * fs))
        response_start = onset + int(round(cfg.response_start_s * fs))
        response_end = onset + int(round(cfg.response_end_s * fs))
        if baseline_start < 0 or response_end > signal.shape[0]:
            continue
        baseline_labels = recording.labels[baseline_start:baseline_end]
        baseline_mask = baseline_labels == cfg.nitrc_baseline_label
        if int(baseline_mask.sum()) < int(math.ceil(cfg.nitrc_min_baseline_s * fs)):
            continue
        baseline = np.median(signal[baseline_start:baseline_end][baseline_mask], axis=0)
        response = signal[response_start:response_end] - baseline[None, :]
        stats, statistic_names = event_statistic_features(response, feature_names=feature_names)
        hrf, hrf_names = fixed_hrf_features(
            response,
            sampling_rate_hz=fs,
            feature_names=feature_names,
            config=cfg,
        )
        statistics_rows.append(stats)
        hrf_rows.append(hrf)
        y.append(label)
        metadata.append(
            {
                "record": str(record_id or recording.path.as_posix()),
                "subject": recording.subject_id,
                "session": recording.session_id,
                "start": int(response_start),
                "end": int(response_end),
                "event_onset": int(onset),
                "baseline_samples": int(baseline_mask.sum()),
                "sampling_rate_hz": fs,
                "label": label,
            }
        )
    return _event_matrix(
        statistics_rows,
        hrf_rows,
        y,
        metadata,
        statistic_names,
        hrf_names,
        records_loaded=1,
    )


def extract_hefmi_epoch_events(
    epoch: HefmiFnirsEpoch,
    *,
    record_id: str | None = None,
    signals: Sequence[str] = ("oxy", "doxy"),
    config: HemodynamicEventConfig | None = None,
) -> HemodynamicEventMatrix:
    """Extract the common -2 to 15 s task-onset interval from HEFMI trials."""

    cfg = config or HemodynamicEventConfig()
    sequences, feature_names = epoch.to_sequences(signals=signals)
    fs = float(epoch.sampling_rate_hz)
    baseline_start = int(round((cfg.hefmi_task_onset_s + cfg.baseline_start_s) * fs))
    baseline_end = int(round((cfg.hefmi_task_onset_s + cfg.baseline_end_s) * fs))
    response_start = int(round((cfg.hefmi_task_onset_s + cfg.response_start_s) * fs))
    response_end = int(round((cfg.hefmi_task_onset_s + cfg.response_end_s) * fs))
    if baseline_start < 0 or response_end > sequences.shape[1]:
        raise ValueError(
            f"HEFMI epoch has {sequences.shape[1]} samples, insufficient for configured interval at fs={fs}"
        )
    statistics_rows: list[np.ndarray] = []
    hrf_rows: list[np.ndarray] = []
    metadata: list[dict[str, Any]] = []
    statistic_names: list[str] = []
    hrf_names: list[str] = []
    for trial_index, sequence in enumerate(sequences):
        baseline = np.median(sequence[baseline_start:baseline_end], axis=0)
        response = sequence[response_start:response_end] - baseline[None, :]
        stats, statistic_names = event_statistic_features(response, feature_names=feature_names)
        hrf, hrf_names = fixed_hrf_features(
            response,
            sampling_rate_hz=fs,
            feature_names=feature_names,
            config=cfg,
        )
        statistics_rows.append(stats)
        hrf_rows.append(hrf)
        metadata.append(
            {
                "record": str(record_id or epoch.path.as_posix()),
                "subject": epoch.subject_id,
                "session": epoch.run_label,
                "start": int(response_start),
                "end": int(response_end),
                "event_onset": int(round(cfg.hefmi_task_onset_s * fs)),
                "trial_index": int(trial_index),
                "baseline_samples": int(baseline_end - baseline_start),
                "sampling_rate_hz": fs,
                "label": int(epoch.labels[trial_index]),
            }
        )
    return _event_matrix(
        statistics_rows,
        hrf_rows,
        epoch.labels.astype(int).tolist(),
        metadata,
        statistic_names,
        hrf_names,
        records_loaded=1,
    )


def build_nitrc_event_matrix(
    record_paths: Sequence[str | Path],
    *,
    project_root: Path,
    raw_root: Path,
    config: HemodynamicEventConfig | None = None,
    max_records: int | None = None,
) -> HemodynamicEventMatrix:
    selected = list(record_paths)[:max_records]
    matrices = []
    for record in selected:
        path = resolve_record_path(record, project_root=project_root, raw_root=raw_root)
        matrices.append(extract_nitrc_record_events(load_nitrc_recording(path), record_id=str(record), config=config))
    return concatenate_event_matrices(matrices)


def build_hefmi_event_matrix(
    record_paths: Sequence[str | Path],
    *,
    project_root: Path,
    raw_root: Path,
    manifest_by_file: dict[str, Any],
    signals: Sequence[str] = ("oxy", "doxy"),
    config: HemodynamicEventConfig | None = None,
    max_records: int | None = None,
) -> HemodynamicEventMatrix:
    selected = list(record_paths)[:max_records]
    matrices = []
    files_dir = raw_root.resolve() / "hefmi_ich" / "files"
    for record in selected:
        path = _resolve_hefmi_record(record, project_root=project_root, raw_root=raw_root, files_dir=files_dir)
        epoch = load_hefmi_fnirs_epoch(path, manifest_record=manifest_by_file.get(path.name))
        matrices.append(extract_hefmi_epoch_events(epoch, record_id=str(record), signals=signals, config=config))
    return concatenate_event_matrices(matrices)


def hefmi_manifest_from_loso_split(split: Any) -> dict[str, HEFMIEpochSubjectRecord]:
    """Build the loader metadata map from an already audited LOSO manifest.

    This avoids rescanning every large epoch file when a smoke run only needs a
    few records. Signal shapes, labels, and sampling rates remain validated by
    ``load_hefmi_fnirs_epoch`` when each selected file is loaded.
    """

    record_subject: dict[str, str] = {}
    for fold in split.folds:
        for record in fold.test_records:
            name = Path(record).name
            previous = record_subject.get(name)
            if previous is not None and previous != fold.test_subject:
                raise ValueError(f"HEFMI record {name} maps to multiple subjects")
            record_subject[name] = str(fold.test_subject)
    manifest: dict[str, HEFMIEpochSubjectRecord] = {}
    subject_counts: dict[str, int] = {}
    for file_id, name in enumerate(sorted(record_subject), start=1):
        subject = record_subject[name]
        subject_counts[subject] = subject_counts.get(subject, 0) + 1
        session_order = subject_counts[subject]
        manifest[name] = HEFMIEpochSubjectRecord(
            file_id=file_id,
            figshare_name=name,
            local_file_name=name,
            modality="fnirs",
            subject_id=subject,
            clinical_group="ich_patient" if "patient" in split.dataset else "unknown",
            session_order=session_order,
            run_label=f"session_{session_order}",
            samples=None,
            channels=None,
            trials=None,
            sampling_rate_hz=None,
            label_counts="",
            labels_match_protocol=True,
            notes="subject mapping from frozen LOSO split; file contents validated on load",
        )
    return manifest


def concatenate_event_matrices(matrices: Sequence[HemodynamicEventMatrix]) -> HemodynamicEventMatrix:
    available = [matrix for matrix in matrices if matrix.events_loaded]
    if not available:
        return HemodynamicEventMatrix(
            X_statistics=np.empty((0, 0), dtype=np.float32),
            X_hrf=np.empty((0, 0), dtype=np.float32),
            y=np.empty((0,), dtype=np.int64),
            metadata=[],
            statistic_feature_names=[],
            hrf_feature_names=[],
            records_loaded=len(matrices),
        )
    statistic_names = available[0].statistic_feature_names
    hrf_names = available[0].hrf_feature_names
    for matrix in available[1:]:
        if matrix.statistic_feature_names != statistic_names or matrix.hrf_feature_names != hrf_names:
            raise ValueError("event feature layouts differ across records")
    return HemodynamicEventMatrix(
        X_statistics=np.vstack([matrix.X_statistics for matrix in available]).astype(np.float32),
        X_hrf=np.vstack([matrix.X_hrf for matrix in available]).astype(np.float32),
        y=np.concatenate([matrix.y for matrix in available]).astype(np.int64),
        metadata=[item for matrix in available for item in matrix.metadata],
        statistic_feature_names=list(statistic_names),
        hrf_feature_names=list(hrf_names),
        records_loaded=sum(matrix.records_loaded for matrix in matrices),
    )


class HemodynamicEventCache:
    """Machine-independent record-indexed cache for paired event features."""

    def __init__(
        self,
        *,
        path: Path,
        matrix: HemodynamicEventMatrix,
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
        if self.record_index.size and (self.record_index.min() < 0 or self.record_index.max() >= len(self.records)):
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
    ) -> HemodynamicEventMatrix:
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
        return HemodynamicEventMatrix(
            X_statistics=self.matrix.X_statistics[indices],
            X_hrf=self.matrix.X_hrf[indices],
            y=self.matrix.y[indices],
            metadata=[self.matrix.metadata[int(index)] for index in indices],
            statistic_feature_names=list(self.matrix.statistic_feature_names),
            hrf_feature_names=list(self.matrix.hrf_feature_names),
            records_loaded=len(selected),
        )


def save_hemodynamic_event_cache(
    path: Path,
    *,
    matrix: HemodynamicEventMatrix,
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
        X_statistics=matrix.X_statistics,
        X_hrf=matrix.X_hrf,
        y=matrix.y,
        record_index=index,
        records=np.asarray([str(record) for record in records]),
        statistic_feature_names=np.asarray(matrix.statistic_feature_names),
        hrf_feature_names=np.asarray(matrix.hrf_feature_names),
    )
    sidecar = {
        "dataset": dataset,
        "protocol": protocol,
        "metadata": matrix.metadata,
        "records": [str(record) for record in records],
        "summary": matrix.summary(),
    }
    path.with_suffix(".json").write_text(json.dumps(sidecar, indent=2, ensure_ascii=False), encoding="utf-8")


def load_hemodynamic_event_cache(path: Path) -> HemodynamicEventCache:
    source = path.resolve()
    payload = json.loads(source.with_suffix(".json").read_text(encoding="utf-8"))
    arrays = np.load(source, allow_pickle=False)
    matrix = HemodynamicEventMatrix(
        X_statistics=arrays["X_statistics"].astype(np.float32),
        X_hrf=arrays["X_hrf"].astype(np.float32),
        y=arrays["y"].astype(np.int64),
        metadata=list(payload["metadata"]),
        statistic_feature_names=[str(item) for item in arrays["statistic_feature_names"].tolist()],
        hrf_feature_names=[str(item) for item in arrays["hrf_feature_names"].tolist()],
        records_loaded=len(arrays["records"]),
    )
    return HemodynamicEventCache(
        path=source,
        matrix=matrix,
        records=[str(item) for item in arrays["records"].tolist()],
        record_index=arrays["record_index"],
        protocol=dict(payload.get("protocol", {})),
    )


def _gamma_pdf(times: np.ndarray, *, shape: float, scale: float) -> np.ndarray:
    values = np.zeros_like(times, dtype=np.float64)
    positive = times > 0
    x = times[positive]
    values[positive] = x ** (shape - 1.0) * np.exp(-x / scale) / (math.gamma(shape) * scale**shape)
    return values


def _as_sequence(value: np.ndarray) -> np.ndarray:
    sequence = np.asarray(value, dtype=np.float64)
    if sequence.ndim != 2 or sequence.shape[0] < 2 or sequence.shape[1] < 1:
        raise ValueError("response must be time x features with at least two samples")
    if not np.all(np.isfinite(sequence)):
        raise ValueError("response contains non-finite values")
    return sequence


def _validate_feature_names(feature_names: Sequence[str], count: int) -> list[str]:
    names = [str(name) for name in feature_names]
    if len(names) != count:
        raise ValueError("feature_names length does not match response features")
    return names


def _number_token(value: float) -> str:
    return f"{float(value):g}".replace(".", "p")


def _event_matrix(
    statistic_rows: Sequence[np.ndarray],
    hrf_rows: Sequence[np.ndarray],
    labels: Sequence[int],
    metadata: list[dict[str, Any]],
    statistic_names: list[str],
    hrf_names: list[str],
    *,
    records_loaded: int,
) -> HemodynamicEventMatrix:
    statistics = (
        np.asarray(statistic_rows, dtype=np.float32)
        if statistic_rows
        else np.empty((0, len(statistic_names)), dtype=np.float32)
    )
    hrf = (
        np.asarray(hrf_rows, dtype=np.float32)
        if hrf_rows
        else np.empty((0, len(hrf_names)), dtype=np.float32)
    )
    return HemodynamicEventMatrix(
        X_statistics=statistics,
        X_hrf=hrf,
        y=np.asarray(labels, dtype=np.int64),
        metadata=metadata,
        statistic_feature_names=list(statistic_names),
        hrf_feature_names=list(hrf_names),
        records_loaded=records_loaded,
    )


def _resolve_hefmi_record(record: str | Path, *, project_root: Path, raw_root: Path, files_dir: Path) -> Path:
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
