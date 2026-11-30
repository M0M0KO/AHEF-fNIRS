"""Artifact and channel-quality audit helpers for fNIRS experiments."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from src.data.hefmi import (
    find_hefmi_fnirs_epoch_manifest,
    hefmi_files_dir,
    load_hefmi_fnirs_epoch,
    record_manifest_by_file,
)
from src.data.label_protocol import find_nitrc_concentration_files, load_nitrc_recording


@dataclass(frozen=True)
class ArtifactQCThresholds:
    """Conservative thresholds for objective channel QC flags."""

    finite_fraction_min: float = 0.999
    std_min: float = 1e-8
    robust_range_min: float = 1e-8
    flat_fraction_max: float = 0.999
    modified_z_threshold: float = 8.0
    record_hard_exclude_fraction: float = 0.25
    record_review_fraction: float = 0.25
    eps: float = 1e-12

    def __post_init__(self) -> None:
        if not 0 <= self.finite_fraction_min <= 1:
            raise ValueError("finite_fraction_min must be in [0, 1]")
        if self.std_min < 0 or self.robust_range_min < 0:
            raise ValueError("std_min and robust_range_min must be non-negative")
        if not 0 <= self.flat_fraction_max <= 1:
            raise ValueError("flat_fraction_max must be in [0, 1]")
        if self.modified_z_threshold <= 0:
            raise ValueError("modified_z_threshold must be positive")
        if not 0 <= self.record_hard_exclude_fraction <= 1:
            raise ValueError("record_hard_exclude_fraction must be in [0, 1]")
        if not 0 <= self.record_review_fraction <= 1:
            raise ValueError("record_review_fraction must be in [0, 1]")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def audit_nitrc_artifacts(raw_root: Path, *, thresholds: ArtifactQCThresholds, max_records: int | None = None) -> list[dict[str, Any]]:
    """Audit NITRC concentration recordings at signal-channel level."""

    rows: list[dict[str, Any]] = []
    files = find_nitrc_concentration_files(raw_root)
    if max_records is not None:
        files = files[:max_records]
    for path in files:
        recording = load_nitrc_recording(path)
        signal_map = {"hbo": recording.hbo, "hbr": recording.hbr}
        metadata = {
            "dataset": "nitrc_stroke_nirs",
            "record_path": path.as_posix(),
            "file_name": path.name,
            "subject_id": recording.subject_id,
            "session_id": recording.session_id,
            "clinical_group": "",
            "run_label": "",
            "samples": recording.samples,
            "channels": recording.channels,
        }
        rows.extend(_audit_signal_matrix(metadata, signal_map, thresholds=thresholds))
    return finalize_channel_rows(rows, thresholds=thresholds)


def audit_hefmi_artifacts(
    raw_root: Path,
    *,
    thresholds: ArtifactQCThresholds,
    signals: Sequence[str] = ("oxy", "doxy"),
    max_records: int | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Audit HEFMI fNIRS epoch files at signal-channel level."""

    manifest, failures = find_hefmi_fnirs_epoch_manifest(raw_root)
    manifest_by_file = record_manifest_by_file(manifest)
    selected = [record for record in manifest if record.labels_match_protocol]
    if max_records is not None:
        selected = selected[:max_records]
    files_dir = hefmi_files_dir(raw_root)

    rows: list[dict[str, Any]] = []
    for record in selected:
        path = files_dir / record.local_file_name
        epoch = load_hefmi_fnirs_epoch(path, manifest_record=manifest_by_file.get(path.name))
        signal_map = {signal: getattr(epoch, signal) for signal in signals}
        metadata = {
            "dataset": "hefmi_ich_fnirs_epoch",
            "record_path": path.as_posix(),
            "file_name": path.name,
            "subject_id": epoch.subject_id,
            "session_id": f"session_order_{epoch.session_order}",
            "clinical_group": epoch.clinical_group,
            "run_label": epoch.run_label,
            "samples": epoch.samples,
            "channels": epoch.channels,
            "trials": epoch.trials,
        }
        rows.extend(_audit_signal_matrix(metadata, signal_map, thresholds=thresholds))
    return finalize_channel_rows(rows, thresholds=thresholds), failures


def _audit_signal_matrix(
    metadata: dict[str, Any],
    signal_map: dict[str, np.ndarray],
    *,
    thresholds: ArtifactQCThresholds,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for signal, values in signal_map.items():
        arr = np.asarray(values, dtype=np.float32)
        if arr.ndim == 2:
            channel_count = arr.shape[1]
            channel_values = [arr[:, channel] for channel in range(channel_count)]
        elif arr.ndim == 3:
            channel_count = arr.shape[1]
            channel_values = [arr[:, channel, :].reshape(-1) for channel in range(channel_count)]
        else:
            raise ValueError(f"{metadata['file_name']} signal {signal} must be 2D or 3D")
        for channel_index, vector in enumerate(channel_values, start=1):
            row = {
                **metadata,
                "signal": signal,
                "channel": int(channel_index),
                **channel_statistics(vector, thresholds=thresholds),
            }
            row.update(_hard_flags(row, thresholds=thresholds))
            rows.append(row)
    return rows


def channel_statistics(values: np.ndarray, *, thresholds: ArtifactQCThresholds) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float32).reshape(-1)
    finite_mask = np.isfinite(arr)
    finite = arr[finite_mask]
    if finite.size:
        q01, q25, q50, q75, q99 = np.quantile(finite, [0.01, 0.25, 0.5, 0.75, 0.99])
        diffs = np.diff(finite)
        abs_diffs = np.abs(diffs)
        robust_range = float(q99 - q01)
        flat_eps = max(float(thresholds.eps), robust_range * 1e-9)
        flat_fraction = float(np.mean(abs_diffs <= flat_eps)) if abs_diffs.size else 1.0
        derivative_p99_abs = float(np.quantile(abs_diffs, 0.99)) if abs_diffs.size else 0.0
        mad = float(np.median(np.abs(finite - q50)))
        return {
            "observations": int(arr.size),
            "finite_fraction": float(finite_mask.mean()) if arr.size else 1.0,
            "nan_count": int(np.isnan(arr).sum()),
            "posinf_count": int(np.isposinf(arr).sum()),
            "neginf_count": int(np.isneginf(arr).sum()),
            "mean": float(np.mean(finite)),
            "std": float(np.std(finite)),
            "median": float(q50),
            "mad": mad,
            "iqr": float(q75 - q25),
            "robust_range_p01_p99": robust_range,
            "derivative_p99_abs": derivative_p99_abs,
            "flat_fraction": flat_fraction,
        }
    return {
        "observations": int(arr.size),
        "finite_fraction": 0.0 if arr.size else 1.0,
        "nan_count": int(np.isnan(arr).sum()),
        "posinf_count": int(np.isposinf(arr).sum()),
        "neginf_count": int(np.isneginf(arr).sum()),
        "mean": None,
        "std": None,
        "median": None,
        "mad": None,
        "iqr": None,
        "robust_range_p01_p99": None,
        "derivative_p99_abs": None,
        "flat_fraction": None,
    }


def _hard_flags(row: dict[str, Any], *, thresholds: ArtifactQCThresholds) -> dict[str, Any]:
    flags: list[str] = []
    finite_fraction = _float_or_none(row.get("finite_fraction"))
    std = _float_or_none(row.get("std"))
    robust_range = _float_or_none(row.get("robust_range_p01_p99"))
    flat_fraction = _float_or_none(row.get("flat_fraction"))
    if finite_fraction is not None and finite_fraction < thresholds.finite_fraction_min:
        flags.append("nonfinite_values")
    if std is None or std <= thresholds.std_min:
        flags.append("near_constant_std")
    if robust_range is None or robust_range <= thresholds.robust_range_min:
        flags.append("near_constant_robust_range")
    if flat_fraction is not None and flat_fraction >= thresholds.flat_fraction_max:
        flags.append("near_flat_timeseries")
    hard_exclude = bool(flags)
    return {
        "modified_z_robust_range": None,
        "modified_z_derivative": None,
        "hard_exclude_channel": hard_exclude,
        "review_channel": hard_exclude,
        "flags": ";".join(flags),
        "recommended_action": "exclude_channel" if hard_exclude else "keep",
    }


def finalize_channel_rows(rows: list[dict[str, Any]], *, thresholds: ArtifactQCThresholds) -> list[dict[str, Any]]:
    """Add relative within-record outlier flags after raw channel stats exist."""

    grouped: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        grouped[(str(row["dataset"]), str(row["record_path"]), str(row["signal"]))].append(index)

    for indices in grouped.values():
        range_values = [_float_or_nan(rows[index].get("robust_range_p01_p99")) for index in indices]
        derivative_values = [_float_or_nan(rows[index].get("derivative_p99_abs")) for index in indices]
        range_z = modified_z_scores(np.asarray(range_values, dtype=np.float64))
        derivative_z = modified_z_scores(np.asarray(derivative_values, dtype=np.float64))
        for local, index in enumerate(indices):
            row = rows[index]
            flags = [item for item in str(row.get("flags", "")).split(";") if item]
            row["modified_z_robust_range"] = _json_float(range_z[local])
            row["modified_z_derivative"] = _json_float(derivative_z[local])
            if np.isfinite(range_z[local]) and range_z[local] > thresholds.modified_z_threshold:
                flags.append("record_relative_high_amplitude")
            if np.isfinite(derivative_z[local]) and derivative_z[local] > thresholds.modified_z_threshold:
                flags.append("record_relative_high_derivative")
            hard = bool(row.get("hard_exclude_channel"))
            review = hard or any(flag.startswith("record_relative") for flag in flags)
            row["review_channel"] = bool(review)
            row["flags"] = ";".join(flags)
            if hard:
                row["recommended_action"] = "exclude_channel"
            elif review:
                row["recommended_action"] = "review_channel"
            else:
                row["recommended_action"] = "keep"
    return rows


def modified_z_scores(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    output = np.full(arr.shape, np.nan, dtype=np.float64)
    if finite.size < 3:
        return output
    median = float(np.median(finite))
    mad = float(np.median(np.abs(finite - median)))
    if mad <= 1e-12:
        return output
    output[np.isfinite(arr)] = 0.6745 * (arr[np.isfinite(arr)] - median) / mad
    return output


def summarize_artifact_qc(rows: Iterable[dict[str, Any]], *, thresholds: ArtifactQCThresholds) -> dict[str, Any]:
    rows = list(rows)
    dataset_counts: dict[str, Counter[str]] = defaultdict(Counter)
    signal_counts: dict[str, Counter[str]] = defaultdict(Counter)
    record_rows: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        dataset = str(row["dataset"])
        action = str(row["recommended_action"])
        dataset_counts[dataset][action] += 1
        signal_counts[f"{dataset}:{row['signal']}"][action] += 1
        record_rows[(dataset, str(row["record_path"]))].append(row)

    record_summaries = []
    for (dataset, record_path), record_items in sorted(record_rows.items()):
        actions = Counter(str(item["recommended_action"]) for item in record_items)
        hard_fraction = actions["exclude_channel"] / max(len(record_items), 1)
        review_fraction = (actions["exclude_channel"] + actions["review_channel"]) / max(len(record_items), 1)
        if hard_fraction >= thresholds.record_hard_exclude_fraction:
            record_action = "exclude_record"
        elif review_fraction >= thresholds.record_review_fraction:
            record_action = "review_record"
        else:
            record_action = "keep"
        first = record_items[0]
        record_summaries.append(
            {
                "dataset": dataset,
                "record_path": record_path,
                "file_name": first["file_name"],
                "subject_id": first["subject_id"],
                "session_id": first["session_id"],
                "clinical_group": first.get("clinical_group", ""),
                "run_label": first.get("run_label", ""),
                "channel_signal_rows": int(len(record_items)),
                "hard_exclude_channel_rows": int(actions["exclude_channel"]),
                "review_channel_rows": int(actions["review_channel"]),
                "keep_channel_rows": int(actions["keep"]),
                "hard_exclude_fraction": float(hard_fraction),
                "review_fraction": float(review_fraction),
                "recommended_action": record_action,
            }
        )

    return {
        "thresholds": thresholds.to_dict(),
        "channel_signal_rows": len(rows),
        "datasets": {
            dataset: dict(sorted(counter.items())) for dataset, counter in sorted(dataset_counts.items())
        },
        "signals": {
            signal: dict(sorted(counter.items())) for signal, counter in sorted(signal_counts.items())
        },
        "records": {
            "total": len(record_summaries),
            "action_counts": dict(sorted(Counter(item["recommended_action"] for item in record_summaries).items())),
        },
    }


def summarize_records(rows: Iterable[dict[str, Any]], *, thresholds: ArtifactQCThresholds) -> list[dict[str, Any]]:
    summary = summarize_artifact_qc(rows, thresholds=thresholds)
    _ = summary
    record_rows: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        record_rows[(str(row["dataset"]), str(row["record_path"]))].append(row)
    records = []
    for (dataset, record_path), record_items in sorted(record_rows.items()):
        actions = Counter(str(item["recommended_action"]) for item in record_items)
        hard_fraction = actions["exclude_channel"] / max(len(record_items), 1)
        review_fraction = (actions["exclude_channel"] + actions["review_channel"]) / max(len(record_items), 1)
        if hard_fraction >= thresholds.record_hard_exclude_fraction:
            record_action = "exclude_record"
        elif review_fraction >= thresholds.record_review_fraction:
            record_action = "review_record"
        else:
            record_action = "keep"
        first = record_items[0]
        records.append(
            {
                "dataset": dataset,
                "record_path": record_path,
                "file_name": first["file_name"],
                "subject_id": first["subject_id"],
                "session_id": first["session_id"],
                "clinical_group": first.get("clinical_group", ""),
                "run_label": first.get("run_label", ""),
                "channel_signal_rows": int(len(record_items)),
                "hard_exclude_channel_rows": int(actions["exclude_channel"]),
                "review_channel_rows": int(actions["review_channel"]),
                "keep_channel_rows": int(actions["keep"]),
                "hard_exclude_fraction": float(hard_fraction),
                "review_fraction": float(review_fraction),
                "recommended_action": record_action,
            }
        )
    return records


def write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(result):
        return None
    return result


def _float_or_nan(value: Any) -> float:
    result = _float_or_none(value)
    return float("nan") if result is None else result


def _json_float(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if np.isfinite(result) else None
