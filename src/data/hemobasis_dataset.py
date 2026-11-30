"""Leakage-controlled event objects for AHEF and the multiscale TCN."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np

from src.data.event_sequences import (
    EventSequenceConfig,
    extract_nitrc_record_event_sequences,
    resample_event_response,
)
from src.data.hefmi import HefmiFnirsEpoch, load_hefmi_fnirs_epoch
from src.data.hemodynamic_events import HemodynamicEventConfig, fixed_hrf_features
from src.data.label_protocol import load_nitrc_recording
from src.data.session_forward import canonical_record_name


HEMOBASIS_CACHE_FORMAT = "ahef_event_cache_1"
FITTABLE_ROLES = {"population_source", "source_inner_train"}


def canonical_payload_sha256(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def verify_embedded_payload_hash(payload: dict[str, Any], *, field: str) -> str:
    if field not in payload:
        raise ValueError(f"payload missing embedded hash field {field!r}")
    expected = str(payload[field])
    body = dict(payload)
    body.pop(field)
    observed = canonical_payload_sha256(body)
    if observed != expected:
        raise ValueError(f"payload hash mismatch for {field}: expected={expected} observed={observed}")
    return observed


def event_reference_key(dataset: str, item: dict[str, Any]) -> tuple[Any, ...]:
    """Return a machine-independent event identity shared by split and cache."""

    record = canonical_record_name(item.get("record_id", item.get("record", "")))
    if not record:
        raise ValueError("event reference is missing record_id/record")
    if dataset == "nitrc_stroke_nirs":
        return (
            record,
            int(item.get("within_session_trial_order", item.get("trial_index"))),
            int(item["label"]),
        )
    if dataset in {"hefmi_ich_patient", "hefmi_ich_healthy"}:
        return (
            record,
            int(item.get("within_session_trial_order", item.get("trial_index"))),
            int(item["label"]),
        )
    raise ValueError(f"unsupported HemoBasis dataset: {dataset}")


def event_key_text(key: Sequence[Any]) -> str:
    return "|".join(str(value) for value in key)


def _array_sha256(array: np.ndarray) -> str:
    values = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(values.dtype).encode("ascii"))
    digest.update(json.dumps(list(values.shape), separators=(",", ":")).encode("ascii"))
    digest.update(values.view(np.uint8))
    return digest.hexdigest()


@dataclass(frozen=True)
class SessionForwardSplit:
    """Hash-verified patient and event manifest."""

    path: Path
    payload: dict[str, Any]
    split_sha256: str

    @classmethod
    def load(cls, path: Path) -> "SessionForwardSplit":
        source = Path(path).resolve()
        payload = json.loads(source.read_text(encoding="utf-8"))
        observed = verify_embedded_payload_hash(payload, field="split_sha256")
        if payload.get("protocol") != "ahef_patient_event_manifest":
            raise ValueError(f"unsupported patient event manifest in {source}")
        return cls(path=source, payload=payload, split_sha256=observed)

    @property
    def dataset(self) -> str:
        return str(self.payload["dataset"])

    @property
    def patients(self) -> tuple[str, ...]:
        return tuple(str(item["patient_id"]) for item in self.payload["patients"])

    def patient(self, patient_id: str) -> dict[str, Any]:
        matches = [item for item in self.payload["patients"] if item["patient_id"] == patient_id]
        if len(matches) != 1:
            raise KeyError(f"expected one split entry for {patient_id}, found {len(matches)}")
        return matches[0]

    def all_event_references(self, patient_id: str) -> list[dict[str, Any]]:
        patient = self.patient(patient_id)
        return list(patient.get("events", []))

    def unique_records(self, patient_ids: Sequence[str] | None = None) -> list[str]:
        selected = set(patient_ids or self.patients)
        records = {
            canonical_record_name(row["record_id"])
            for patient_id in selected
            for row in self.all_event_references(patient_id)
        }
        return sorted(records)


@dataclass(frozen=True)
class HemoBasisEventMatrix:
    """Raw response and fixed-basis tensors for identical events."""

    X_raw: np.ndarray
    X_basis: np.ndarray
    y: np.ndarray
    metadata: list[dict[str, Any]]
    channel_names: list[str]
    response_times_s: np.ndarray
    basis_block_names: list[str]
    records_loaded: int

    def __post_init__(self) -> None:
        raw = np.asarray(self.X_raw)
        basis = np.asarray(self.X_basis)
        labels = np.asarray(self.y)
        if raw.ndim != 4 or raw.shape[1] != 2:
            raise ValueError("X_raw must be events x 2 chromophores x channels x time")
        if basis.ndim != 4 or basis.shape[1] != 2:
            raise ValueError("X_basis must be events x 2 chromophores x channels x basis blocks")
        if raw.shape[:3] != basis.shape[:3]:
            raise ValueError("raw and basis event/chromophore/channel dimensions differ")
        if labels.shape != (raw.shape[0],) or len(self.metadata) != raw.shape[0]:
            raise ValueError("labels and metadata must contain one item per event")
        if len(self.channel_names) != raw.shape[2]:
            raise ValueError("channel_names do not match the channel dimension")
        if self.response_times_s.shape != (raw.shape[3],):
            raise ValueError("response_times_s do not match the time dimension")
        if len(self.basis_block_names) != basis.shape[3]:
            raise ValueError("basis_block_names do not match the basis dimension")
        if not np.all(np.isfinite(raw)) or not np.all(np.isfinite(basis)):
            raise ValueError("HemoBasis tensors contain non-finite values")

    @property
    def events_loaded(self) -> int:
        return int(self.y.shape[0])

    @property
    def channels(self) -> int:
        return int(self.X_raw.shape[2])

    @property
    def basis_blocks(self) -> int:
        return int(self.X_basis.shape[3])

    def subset(self, indices: Sequence[int]) -> "HemoBasisEventMatrix":
        rows = np.asarray(indices, dtype=np.int64)
        return HemoBasisEventMatrix(
            X_raw=self.X_raw[rows].astype(np.float32, copy=False),
            X_basis=self.X_basis[rows].astype(np.float32, copy=False),
            y=self.y[rows].astype(np.int64, copy=False),
            metadata=[self.metadata[int(index)] for index in rows],
            channel_names=list(self.channel_names),
            response_times_s=self.response_times_s.astype(np.float32, copy=True),
            basis_block_names=list(self.basis_block_names),
            records_loaded=len({self.metadata[int(index)]["record_id"] for index in rows}),
        )

    def summary(self) -> dict[str, Any]:
        values, counts = np.unique(self.y, return_counts=True) if self.y.size else ([], [])
        return {
            "records_loaded": int(self.records_loaded),
            "events_loaded": self.events_loaded,
            "raw_shape": list(self.X_raw.shape),
            "basis_shape": list(self.X_basis.shape),
            "class_counts": {str(int(value)): int(count) for value, count in zip(values, counts)},
        }


@dataclass(frozen=True)
class HemoBasisEventView:
    role: str
    matrix: HemoBasisEventMatrix

    @property
    def event_keys(self) -> tuple[str, ...]:
        return tuple(str(item["event_key"]) for item in self.matrix.metadata)

    @property
    def patient_ids(self) -> tuple[str, ...]:
        return tuple(sorted({str(item["patient_id"]) for item in self.matrix.metadata}))

    @property
    def session_keys(self) -> tuple[tuple[str, int], ...]:
        return tuple(
            sorted(
                {
                    (str(item["patient_id"]), int(item["session_order"]))
                    for item in self.matrix.metadata
                }
            )
        )


@dataclass(frozen=True)
class SessionForwardPatientFold:
    dataset: str
    target_patient: str
    target_role: str
    split_sha256: str
    population_source: HemoBasisEventView
    calibration: HemoBasisEventView
    discarded: HemoBasisEventView
    future: HemoBasisEventView

    def audit(self) -> dict[str, Any]:
        role_views = {
            "population_source": self.population_source,
            "calibration": self.calibration,
            "discarded": self.discarded,
            "future": self.future,
        }
        failures: list[str] = []
        source_patients = set(self.population_source.patient_ids)
        if self.target_patient in source_patients:
            failures.append("target_patient_present_in_population_source")
        target_roles = (self.calibration, self.discarded, self.future)
        for view in target_roles:
            if set(view.patient_ids) != {self.target_patient}:
                failures.append(f"{view.role}_contains_non_target_patient")

        for left_name, left in role_views.items():
            for right_name, right in role_views.items():
                if left_name >= right_name:
                    continue
                overlap = set(left.event_keys) & set(right.event_keys)
                if overlap:
                    failures.append(f"event_overlap:{left_name}:{right_name}:{len(overlap)}")

        calibration_sessions = set(self.calibration.session_keys) | set(self.discarded.session_keys)
        future_sessions = set(self.future.session_keys)
        if calibration_sessions & future_sessions:
            failures.append("target_calibration_future_session_overlap")
        if self.calibration.session_keys and self.future.session_keys:
            boundary = max(order for _, order in self.calibration.session_keys)
            if min(order for _, order in self.future.session_keys) <= boundary:
                failures.append("future_session_not_strictly_later")

        return {
            "dataset": self.dataset,
            "target_patient": self.target_patient,
            "target_role": self.target_role,
            "split_sha256": self.split_sha256,
            "counts": {
                name: view.matrix.events_loaded for name, view in role_views.items()
            },
            "source_patients": len(source_patients),
            "failures": failures,
            "passed": not failures,
        }


class HemoBasisEventCache:
    """Canonical event-key cache with no machine-specific path identity."""

    def __init__(
        self,
        *,
        path: Path,
        dataset: str,
        matrix: HemoBasisEventMatrix,
        records: Sequence[str],
        record_index: np.ndarray,
        protocol: dict[str, Any],
    ) -> None:
        self.path = Path(path)
        self.dataset = str(dataset)
        self.matrix = matrix
        self.records = [canonical_record_name(record) for record in records]
        self.record_index = np.asarray(record_index, dtype=np.int32)
        self.protocol = dict(protocol)
        if self.record_index.shape != (matrix.events_loaded,):
            raise ValueError("record_index must contain one item per event")
        if any("/" in record or "\\" in record for record in self.records):
            raise ValueError("AHEF cache records must be canonical file names")
        if self.record_index.size and (
            self.record_index.min() < 0 or self.record_index.max() >= len(self.records)
        ):
            raise ValueError("record_index contains an out-of-range record")
        self._event_to_row: dict[tuple[Any, ...], int] = {}
        for row_index, item in enumerate(matrix.metadata):
            key = event_reference_key(self.dataset, item)
            if key in self._event_to_row:
                raise ValueError(f"duplicate AHEF event key: {event_key_text(key)}")
            self._event_to_row[key] = row_index

    def select_references(
        self,
        references: Sequence[dict[str, Any]],
        *,
        role: str,
    ) -> HemoBasisEventView:
        rows: list[int] = []
        missing: list[str] = []
        for reference in references:
            key = event_reference_key(self.dataset, reference)
            index = self._event_to_row.get(key)
            if index is None:
                missing.append(event_key_text(key))
            else:
                rows.append(index)
        if missing:
            raise KeyError(
                f"{self.path} missing {len(missing)} specified event references; first={missing[0]}"
            )
        if len(rows) != len(set(rows)):
            raise ValueError(f"{role} contains duplicate event references")
        return HemoBasisEventView(role=role, matrix=self.matrix.subset(rows))


@dataclass(frozen=True)
class HemoBasisStandardizer:
    """Outer-source-only raw and basis standardization parameters."""

    raw_mean: np.ndarray
    raw_scale: np.ndarray
    basis_mean: np.ndarray
    basis_scale: np.ndarray
    fitted_role: str
    fitted_event_hash: str

    @classmethod
    def fit(cls, view: HemoBasisEventView, *, epsilon: float = 1e-6) -> "HemoBasisStandardizer":
        if view.role not in FITTABLE_ROLES:
            raise ValueError(f"normalization fit is forbidden for role {view.role!r}")
        if view.matrix.events_loaded == 0:
            raise ValueError("cannot fit normalization on an empty source view")
        raw = view.matrix.X_raw.astype(np.float64)
        basis = view.matrix.X_basis.astype(np.float64)
        raw_mean = raw.mean(axis=(0, 3), keepdims=True)
        raw_scale = raw.std(axis=(0, 3), keepdims=True)
        basis_mean = basis.mean(axis=0, keepdims=True)
        basis_scale = basis.std(axis=0, keepdims=True)
        raw_scale = np.where(raw_scale < epsilon, 1.0, raw_scale)
        basis_scale = np.where(basis_scale < epsilon, 1.0, basis_scale)
        event_hash = hashlib.sha256("\n".join(sorted(view.event_keys)).encode("utf-8")).hexdigest()
        return cls(
            raw_mean=raw_mean.astype(np.float32),
            raw_scale=raw_scale.astype(np.float32),
            basis_mean=basis_mean.astype(np.float32),
            basis_scale=basis_scale.astype(np.float32),
            fitted_role=view.role,
            fitted_event_hash=event_hash,
        )

    def transform(self, view: HemoBasisEventView) -> HemoBasisEventView:
        matrix = view.matrix
        transformed = HemoBasisEventMatrix(
            X_raw=((matrix.X_raw - self.raw_mean) / self.raw_scale).astype(np.float32),
            X_basis=((matrix.X_basis - self.basis_mean) / self.basis_scale).astype(np.float32),
            y=matrix.y.astype(np.int64, copy=True),
            metadata=list(matrix.metadata),
            channel_names=list(matrix.channel_names),
            response_times_s=matrix.response_times_s.astype(np.float32, copy=True),
            basis_block_names=list(matrix.basis_block_names),
            records_loaded=matrix.records_loaded,
        )
        return HemoBasisEventView(role=view.role, matrix=transformed)


def basis_block_names(config: HemodynamicEventConfig) -> list[str]:
    names = [f"hrf_delay_{_number_token(value)}s" for value in config.hrf_delays_s]
    names.extend(
        f"fir_{_number_token(start)}_{_number_token(end)}s"
        for start, end in zip(config.fir_edges_s, config.fir_edges_s[1:])
    )
    return names


def basis_targets_from_responses(
    responses: np.ndarray,
    *,
    sampling_rate_hz: float,
    channels: int,
    config: HemodynamicEventConfig | None = None,
) -> np.ndarray:
    """Apply the fixed label-free HRF/FIR operator to event responses."""

    cfg = config or HemodynamicEventConfig()
    values = np.asarray(responses, dtype=np.float32)
    if values.ndim != 3 or values.shape[2] != 2 * channels:
        raise ValueError("responses must be events x time x (2 * channels)")
    names = [f"hbo_ch{index + 1:02d}" for index in range(channels)] + [
        f"hbr_ch{index + 1:02d}" for index in range(channels)
    ]
    rows: list[np.ndarray] = []
    expected_blocks = len(cfg.hrf_delays_s) + len(cfg.fir_edges_s) - 1
    for response in values:
        coefficients, _ = fixed_hrf_features(
            response,
            sampling_rate_hz=sampling_rate_hz,
            feature_names=names,
            config=cfg,
        )
        rows.append(coefficients.reshape(expected_blocks, 2, channels).transpose(1, 2, 0))
    return np.asarray(rows, dtype=np.float32)


def extract_nitrc_hemobasis_record(
    path: Path,
    *,
    patient_id: str,
    session_order: int,
    session_id: str,
    config: EventSequenceConfig | None = None,
    recording_transform: Callable | None = None,
) -> HemoBasisEventMatrix:
    cfg = config or EventSequenceConfig()
    record_id = canonical_record_name(path)
    recording = load_nitrc_recording(path)
    if recording_transform is not None:
        recording = recording_transform(recording)
    sequences = extract_nitrc_record_event_sequences(
        recording,
        record_id=record_id,
        config=cfg,
    )
    channels = len(sequences.feature_names) // 2
    responses = sequences.X.astype(np.float32)
    raw = responses.transpose(0, 2, 1).reshape(-1, 2, channels, responses.shape[1])
    basis = basis_targets_from_responses(
        responses,
        sampling_rate_hz=cfg.target_sampling_rate_hz,
        channels=channels,
        config=cfg.event,
    )
    metadata: list[dict[str, Any]] = []
    for trial_order, item in enumerate(sequences.metadata):
        row = {
            "dataset": "nitrc_stroke_nirs",
            "patient_id": patient_id,
            "record_id": record_id,
            "session_id": session_id,
            "session_order": int(session_order),
            "within_session_trial_order": int(trial_order),
            "event_onset": int(item["event_onset"]),
            "event_start": int(item["start"]),
            "event_end": int(item["end"]),
            "label": int(item["label"]),
            "chromophore_semantics": "HbO,HbR",
        }
        row["event_key"] = event_key_text(event_reference_key("nitrc_stroke_nirs", row))
        metadata.append(row)
    return HemoBasisEventMatrix(
        X_raw=raw.astype(np.float32),
        X_basis=basis,
        y=sequences.y.astype(np.int64),
        metadata=metadata,
        channel_names=[f"ch{index + 1:02d}" for index in range(channels)],
        response_times_s=cfg.response_times_s.astype(np.float32),
        basis_block_names=basis_block_names(cfg.event),
        records_loaded=1,
    )


def corrected_hefmi_responses(
    epoch: HefmiFnirsEpoch,
    *,
    chromophore_mode: str = "reconstructed_hbr",
    config: EventSequenceConfig | None = None,
) -> np.ndarray:
    """Return baseline-corrected 2 Hz HbO/HbR responses from deposited HbO/HbT."""

    cfg = config or EventSequenceConfig()
    event = cfg.event
    fs = float(epoch.sampling_rate_hz)
    hbo = np.moveaxis(epoch.oxy, 2, 0).astype(np.float32)
    if chromophore_mode == "reconstructed_hbr":
        hbr = np.moveaxis(epoch.doxy - epoch.oxy, 2, 0).astype(np.float32)
    elif chromophore_mode == "released_doxy_as_hbr":
        hbr = np.moveaxis(epoch.doxy, 2, 0).astype(np.float32)
    else:
        raise ValueError(f"unsupported HEFMI chromophore mode: {chromophore_mode}")
    signals = np.concatenate([hbo, hbr], axis=2)
    baseline_start = int(round((event.hefmi_task_onset_s + event.baseline_start_s) * fs))
    baseline_end = int(round((event.hefmi_task_onset_s + event.baseline_end_s) * fs))
    response_start = int(round((event.hefmi_task_onset_s + event.response_start_s) * fs))
    response_end = int(round((event.hefmi_task_onset_s + event.response_end_s) * fs))
    if baseline_start < 0 or response_end > signals.shape[1]:
        raise ValueError("HEFMI epoch does not cover the specified baseline/response interval")
    rows = []
    for trial in signals:
        baseline = np.median(trial[baseline_start:baseline_end], axis=0)
        response = trial[response_start:response_end] - baseline[None, :]
        rows.append(
            resample_event_response(
                response,
                source_sampling_rate_hz=fs,
                config=cfg,
            )
        )
    return np.asarray(rows, dtype=np.float32)


def extract_hefmi_hemobasis_record(
    path: Path,
    *,
    patient_id: str,
    session_order: int,
    session_id: str,
    dataset: str = "hefmi_ich_patient",
    chromophore_mode: str = "reconstructed_hbr",
    config: EventSequenceConfig | None = None,
) -> HemoBasisEventMatrix:
    if dataset not in {"hefmi_ich_patient", "hefmi_ich_healthy"}:
        raise ValueError(f"unsupported HEFMI cohort: {dataset}")
    cfg = config or EventSequenceConfig()
    epoch = load_hefmi_fnirs_epoch(path)
    record_id = canonical_record_name(path)
    responses = corrected_hefmi_responses(
        epoch,
        chromophore_mode=chromophore_mode,
        config=cfg,
    )
    channels = int(epoch.channels)
    raw = responses.transpose(0, 2, 1).reshape(-1, 2, channels, responses.shape[1])
    basis = basis_targets_from_responses(
        responses,
        sampling_rate_hz=cfg.target_sampling_rate_hz,
        channels=channels,
        config=cfg.event,
    )
    metadata: list[dict[str, Any]] = []
    for trial_order, label in enumerate(epoch.labels.tolist()):
        row = {
            "dataset": dataset,
            "patient_id": patient_id,
            "record_id": record_id,
            "session_id": session_id,
            "session_order": int(session_order),
            "within_session_trial_order": int(trial_order),
            "trial_index": int(trial_order),
            "event_onset": int(round(cfg.event.hefmi_task_onset_s * epoch.sampling_rate_hz)),
            "event_start": int(
                round(
                    (cfg.event.hefmi_task_onset_s + cfg.event.response_start_s)
                    * epoch.sampling_rate_hz
                )
            ),
            "event_end": int(
                round(
                    (cfg.event.hefmi_task_onset_s + cfg.event.response_end_s)
                    * epoch.sampling_rate_hz
                )
            ),
            "label": int(label),
            "chromophore_semantics": (
                "HbO,HbR=deposited_HbT-HbO"
                if chromophore_mode == "reconstructed_hbr"
                else "HbO,released_doxy_used_as_HbR_for_sensitivity_only"
            ),
        }
        row["event_key"] = event_key_text(event_reference_key(dataset, row))
        metadata.append(row)
    return HemoBasisEventMatrix(
        X_raw=raw.astype(np.float32),
        X_basis=basis,
        y=epoch.labels.astype(np.int64),
        metadata=metadata,
        channel_names=[f"ch{index + 1:02d}" for index in range(channels)],
        response_times_s=cfg.response_times_s.astype(np.float32),
        basis_block_names=basis_block_names(cfg.event),
        records_loaded=1,
    )


def concatenate_hemobasis_matrices(
    matrices: Sequence[HemoBasisEventMatrix],
) -> HemoBasisEventMatrix:
    available = [matrix for matrix in matrices if matrix.events_loaded]
    if not available:
        raise ValueError("cannot concatenate an empty HemoBasis matrix list")
    reference = available[0]
    for matrix in available[1:]:
        if matrix.channel_names != reference.channel_names:
            raise ValueError("HemoBasis channel layouts differ across records")
        if matrix.basis_block_names != reference.basis_block_names:
            raise ValueError("HemoBasis basis layouts differ across records")
        if not np.array_equal(matrix.response_times_s, reference.response_times_s):
            raise ValueError("HemoBasis time grids differ across records")
    return HemoBasisEventMatrix(
        X_raw=np.concatenate([matrix.X_raw for matrix in available], axis=0).astype(np.float32),
        X_basis=np.concatenate([matrix.X_basis for matrix in available], axis=0).astype(np.float32),
        y=np.concatenate([matrix.y for matrix in available]).astype(np.int64),
        metadata=[item for matrix in available for item in matrix.metadata],
        channel_names=list(reference.channel_names),
        response_times_s=reference.response_times_s.astype(np.float32, copy=True),
        basis_block_names=list(reference.basis_block_names),
        records_loaded=sum(matrix.records_loaded for matrix in matrices),
    )


def build_hemobasis_cache_matrix(
    split: SessionForwardSplit,
    *,
    raw_root: Path,
    patient_ids: Sequence[str] | None = None,
    max_records: int | None = None,
    config: EventSequenceConfig | None = None,
    nitrc_recording_transform: Callable | None = None,
) -> tuple[HemoBasisEventMatrix, list[str], np.ndarray]:
    """Build an AHEF matrix and verify every extracted event key."""

    cfg = config or EventSequenceConfig()
    selected_patients = list(patient_ids or split.patients)
    records: list[tuple[str, str, int, str, list[dict[str, Any]]]] = []
    for patient_id in selected_patients:
        refs = split.all_event_references(patient_id)
        by_record: dict[str, list[dict[str, Any]]] = {}
        for row in refs:
            by_record.setdefault(canonical_record_name(row["record_id"]), []).append(row)
        for record_id, record_refs in by_record.items():
            first = record_refs[0]
            records.append(
                (
                    patient_id,
                    record_id,
                    int(first["session_order"]),
                    str(first["session_id"]),
                    record_refs,
                )
            )
    records.sort(key=lambda item: (item[0], item[2], item[1]))
    if max_records is not None:
        records = records[: int(max_records)]

    matrices: list[HemoBasisEventMatrix] = []
    canonical_records: list[str] = []
    record_indices: list[np.ndarray] = []
    raw_root = Path(raw_root).resolve()
    for record_index, (patient_id, record_id, session_order, session_id, refs) in enumerate(records):
        if split.dataset == "nitrc_stroke_nirs":
            path = raw_root / "nitrc_stroke_nirs" / "MATLAB_Concentrations" / record_id
            matrix = extract_nitrc_hemobasis_record(
                path,
                patient_id=patient_id,
                session_order=session_order,
                session_id=session_id,
                config=cfg,
                recording_transform=nitrc_recording_transform,
            )
        elif split.dataset == "hefmi_ich_patient":
            path = raw_root / "hefmi_ich" / "files" / record_id
            matrix = extract_hefmi_hemobasis_record(
                path,
                patient_id=patient_id,
                session_order=session_order,
                session_id=session_id,
                config=cfg,
            )
        else:
            raise ValueError(f"unsupported AHEF dataset: {split.dataset}")
        expected = {event_reference_key(split.dataset, row) for row in refs}
        observed = {event_reference_key(split.dataset, row) for row in matrix.metadata}
        if observed != expected:
            missing = sorted(event_key_text(key) for key in expected - observed)
            extra = sorted(event_key_text(key) for key in observed - expected)
            raise ValueError(
                f"{split.dataset}/{patient_id}/{record_id} event mapping mismatch; "
                f"missing={missing[:1]} extra={extra[:1]}"
            )
        matrices.append(matrix)
        canonical_records.append(record_id)
        record_indices.append(np.full(matrix.events_loaded, record_index, dtype=np.int32))
    combined = concatenate_hemobasis_matrices(matrices)
    indices = np.concatenate(record_indices).astype(np.int32)
    return combined, canonical_records, indices


def save_hemobasis_event_cache(
    path: Path,
    *,
    matrix: HemoBasisEventMatrix,
    records: Sequence[str],
    record_index: np.ndarray,
    dataset: str,
    protocol: dict[str, Any],
) -> None:
    source = Path(path)
    canonical_records = [canonical_record_name(record) for record in records]
    if len(canonical_records) != len(set(canonical_records)):
        raise ValueError("AHEF cache record names are not unique")
    index = np.asarray(record_index, dtype=np.int32)
    if index.shape != (matrix.events_loaded,):
        raise ValueError("record_index must contain one item per event")
    source.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        source,
        X_raw=matrix.X_raw.astype(np.float32),
        X_basis=matrix.X_basis.astype(np.float32),
        y=matrix.y.astype(np.int64),
        record_index=index,
        records=np.asarray(canonical_records),
        channel_names=np.asarray(matrix.channel_names),
        response_times_s=matrix.response_times_s.astype(np.float32),
        basis_block_names=np.asarray(matrix.basis_block_names),
    )
    sidecar = {
        "cache_format": HEMOBASIS_CACHE_FORMAT,
        "dataset": str(dataset),
        "npz": source.name,
        "records": canonical_records,
        "metadata": matrix.metadata,
        "protocol": protocol,
        "summary": matrix.summary(),
        "array_sha256": {
            "X_raw": _array_sha256(matrix.X_raw.astype(np.float32)),
            "X_basis": _array_sha256(matrix.X_basis.astype(np.float32)),
            "y": _array_sha256(matrix.y.astype(np.int64)),
            "record_index": _array_sha256(index),
        },
    }
    source.with_suffix(".json").write_text(
        json.dumps(sidecar, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def load_hemobasis_event_cache(path: Path, *, verify_hashes: bool = True) -> HemoBasisEventCache:
    source = Path(path).resolve()
    payload = json.loads(source.with_suffix(".json").read_text(encoding="utf-8"))
    if payload.get("cache_format") != HEMOBASIS_CACHE_FORMAT:
        raise ValueError(f"unsupported HemoBasis cache format: {payload.get('cache_format')!r}")
    arrays = np.load(source, allow_pickle=False)
    values = {
        "X_raw": arrays["X_raw"].astype(np.float32),
        "X_basis": arrays["X_basis"].astype(np.float32),
        "y": arrays["y"].astype(np.int64),
        "record_index": arrays["record_index"].astype(np.int32),
    }
    if verify_hashes:
        expected = payload.get("array_sha256", {})
        for name, array in values.items():
            observed = _array_sha256(array)
            if observed != expected.get(name):
                raise ValueError(f"AHEF cache array hash mismatch: {name}")
    matrix = HemoBasisEventMatrix(
        X_raw=values["X_raw"],
        X_basis=values["X_basis"],
        y=values["y"],
        metadata=list(payload["metadata"]),
        channel_names=[str(item) for item in arrays["channel_names"].tolist()],
        response_times_s=arrays["response_times_s"].astype(np.float32),
        basis_block_names=[str(item) for item in arrays["basis_block_names"].tolist()],
        records_loaded=len(arrays["records"]),
    )
    return HemoBasisEventCache(
        path=source,
        dataset=str(payload["dataset"]),
        matrix=matrix,
        records=[str(item) for item in arrays["records"].tolist()],
        record_index=values["record_index"],
        protocol=dict(payload.get("protocol", {})),
    )


def build_session_forward_fold(
    split: SessionForwardSplit,
    cache: HemoBasisEventCache,
    *,
    target_patient: str,
) -> SessionForwardPatientFold:
    if cache.dataset != split.dataset:
        raise ValueError(f"cache/split dataset mismatch: {cache.dataset} vs {split.dataset}")
    target = split.patient(target_patient)
    if not bool(target["eligible"]):
        raise ValueError(f"{target_patient} is not eligible as a session-forward target")
    source_refs = [
        row
        for patient_id in split.patients
        if patient_id != target_patient
        for row in split.all_event_references(patient_id)
    ]
    fold = SessionForwardPatientFold(
        dataset=split.dataset,
        target_patient=target_patient,
        target_role=str(target["target_role"]),
        split_sha256=split.split_sha256,
        population_source=cache.select_references(source_refs, role="population_source"),
        calibration=cache.select_references(target["calibration_events"], role="calibration"),
        discarded=cache.select_references(
            target["discarded_calibration_period_events"], role="discarded"
        ),
        future=cache.select_references(target["future_events"], role="future"),
    )
    audit = fold.audit()
    if not audit["passed"]:
        raise ValueError(f"invalid session-forward fold: {audit['failures']}")
    return fold


def source_inner_group_split(
    source: HemoBasisEventView,
    *,
    validation_fraction: float = 0.2,
    seed: int = 2024,
) -> tuple[HemoBasisEventView, HemoBasisEventView, dict[str, Any]]:
    """Hold out complete source patients, preserving all of their sessions."""

    if source.role != "population_source":
        raise ValueError("source inner split requires a population_source view")
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must lie strictly between zero and one")
    patients = sorted(source.patient_ids)
    if len(patients) < 2:
        raise ValueError("source inner split requires at least two patients")
    rng = np.random.default_rng(seed)
    shuffled = np.asarray(patients, dtype=object)
    rng.shuffle(shuffled)
    validation_count = max(1, min(len(patients) - 1, int(round(len(patients) * validation_fraction))))
    validation_patients = set(str(item) for item in shuffled[:validation_count])
    train_rows = [
        index
        for index, item in enumerate(source.matrix.metadata)
        if str(item["patient_id"]) not in validation_patients
    ]
    validation_rows = [
        index
        for index, item in enumerate(source.matrix.metadata)
        if str(item["patient_id"]) in validation_patients
    ]
    train = HemoBasisEventView("source_inner_train", source.matrix.subset(train_rows))
    validation = HemoBasisEventView("source_inner_validation", source.matrix.subset(validation_rows))
    patient_overlap = set(train.patient_ids) & set(validation.patient_ids)
    session_overlap = set(train.session_keys) & set(validation.session_keys)
    audit = {
        "seed": int(seed),
        "validation_fraction": float(validation_fraction),
        "train_patients": list(train.patient_ids),
        "validation_patients": list(validation.patient_ids),
        "patient_overlap": sorted(patient_overlap),
        "session_overlap": sorted(session_overlap),
        "passed": not patient_overlap and not session_overlap,
    }
    if not audit["passed"]:
        raise ValueError("source inner split leaks a patient or session group")
    return train, validation, audit


def _number_token(value: float) -> str:
    number = float(value)
    return str(int(number)) if number.is_integer() else str(number).replace(".", "p")
