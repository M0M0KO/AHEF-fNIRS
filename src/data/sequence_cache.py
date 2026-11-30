"""Sequence tensor cache utilities for GPU-oriented server runs."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True)
class CachedSequenceMatrix:
    """A selected subset of a sequence cache shaped items x time x features."""

    X: np.ndarray
    y: np.ndarray
    metadata: list[dict[str, Any]]
    feature_names: list[str]
    records_loaded: int
    items_loaded: int

    @property
    def windows_loaded(self) -> int:
        return self.items_loaded

    @property
    def trials_loaded(self) -> int:
        return self.items_loaded

    def summary(self) -> dict[str, Any]:
        values, counts = np.unique(self.y, return_counts=True) if self.y.size else ([], [])
        return {
            "records_loaded": int(self.records_loaded),
            "items_loaded": int(self.items_loaded),
            "windows_loaded": int(self.items_loaded),
            "trials_loaded": int(self.items_loaded),
            "shape": list(self.X.shape),
            "class_counts": {str(int(label)): int(count) for label, count in zip(values, counts)},
        }


class SequenceCache:
    """In-memory view of a prebuilt `.npz` sequence cache."""

    def __init__(
        self,
        *,
        path: Path,
        X: np.ndarray,
        y: np.ndarray,
        record_index: np.ndarray,
        records: list[str],
        metadata: list[dict[str, Any]],
        feature_names: list[str],
        dataset: str,
        protocol: dict[str, Any],
    ) -> None:
        self.path = path
        self.X = np.asarray(X, dtype=np.float32)
        self.y = np.asarray(y, dtype=np.int64)
        self.record_index = np.asarray(record_index, dtype=np.int32)
        self.records = [str(record) for record in records]
        self.metadata = metadata
        self.feature_names = [str(item) for item in feature_names]
        self.dataset = str(dataset)
        self.protocol = dict(protocol)
        self._record_to_indices = self._build_record_index()
        self._record_alias_to_indices = self._build_record_alias_index()

    def _build_record_index(self) -> dict[str, np.ndarray]:
        mapping: dict[str, list[int]] = {record: [] for record in self.records}
        for row_index, record_id in enumerate(self.record_index.tolist()):
            mapping.setdefault(self.records[int(record_id)], []).append(int(row_index))
        return {record: np.asarray(indices, dtype=np.int64) for record, indices in mapping.items()}

    def _build_record_alias_index(self) -> dict[str, np.ndarray]:
        aliases: dict[str, np.ndarray] = {}
        sources: dict[str, str] = {}
        for record, indices in self._record_to_indices.items():
            alias = cache_record_key(record)
            previous = sources.get(alias)
            if previous is not None and previous != record:
                raise ValueError(
                    f"ambiguous cache record alias {alias!r}: {previous!r} and {record!r}"
                )
            aliases[alias] = indices
            sources[alias] = record
        return aliases

    def select_records(
        self,
        record_paths: Sequence[str | Path],
        *,
        max_records: int | None = None,
        max_items_per_record: int | None = None,
        random_state: int = 2026,
    ) -> CachedSequenceMatrix:
        """Select cache rows for the requested split records."""

        selected_records = [str(record) for record in record_paths]
        if max_records is not None:
            selected_records = selected_records[:max_records]

        rng = np.random.default_rng(random_state)
        row_parts: list[np.ndarray] = []
        used_records: list[str] = []
        missing: list[str] = []
        for record in selected_records:
            rows = self._record_to_indices.get(record)
            if rows is None:
                rows = self._record_alias_to_indices.get(cache_record_key(record))
            if rows is None:
                missing.append(record)
                continue
            if max_items_per_record is not None and rows.size > max_items_per_record:
                sampled = _stratified_sample_indices(self.y[rows], max_items_per_record, rng)
                rows = rows[sampled]
            row_parts.append(rows)
            used_records.append(record)
        if missing:
            raise KeyError(f"{self.path} cache missing {len(missing)} requested records; first={missing[0]}")
        if not row_parts:
            return CachedSequenceMatrix(
                X=np.empty((0, 0, 0), dtype=np.float32),
                y=np.empty((0,), dtype=np.int64),
                metadata=[],
                feature_names=list(self.feature_names),
                records_loaded=0,
                items_loaded=0,
            )
        indices = np.concatenate(row_parts).astype(np.int64)
        return CachedSequenceMatrix(
            X=self.X[indices],
            y=self.y[indices],
            metadata=[self.metadata[int(index)] for index in indices],
            feature_names=list(self.feature_names),
            records_loaded=len(used_records),
            items_loaded=int(indices.size),
        )

    def summary(self) -> dict[str, Any]:
        values, counts = np.unique(self.y, return_counts=True) if self.y.size else ([], [])
        return {
            "path": self.path.as_posix(),
            "dataset": self.dataset,
            "protocol": self.protocol,
            "records": len(self.records),
            "items": int(self.y.shape[0]),
            "shape": list(self.X.shape),
            "class_counts": {str(int(label)): int(count) for label, count in zip(values, counts)},
            "feature_count": len(self.feature_names),
        }


def nitrc_cache_path(cache_root: Path, *, strategy: str, window_size: int, stride: int, pure_threshold: float) -> Path:
    threshold = int(round(float(pure_threshold) * 100))
    name = f"nitrc_stroke_nirs_{strategy}_w{window_size}_s{stride}_p{threshold:03d}.npz"
    return cache_root / name


def hefmi_cache_path(cache_root: Path, *, signals: Sequence[str]) -> Path:
    signal_part = "_".join(str(signal) for signal in signals)
    return cache_root / f"hefmi_ich_fnirs_epoch_{signal_part}.npz"


def cache_record_key(record: str | Path) -> str:
    """Return a machine-independent dataset-relative cache record key."""

    normalized = str(record).replace("\\", "/")
    parts = [part for part in normalized.split("/") if part not in {"", "."}]
    lowered = [part.lower() for part in parts]
    for marker in ("nitrc_stroke_nirs", "hefmi_ich", "shin_2017_experiment_a", "fine_mi_fjmi"):
        if marker in lowered:
            index = lowered.index(marker)
            return "/".join(parts[index:])
    return "/".join(parts)


def save_sequence_cache(
    path: Path,
    *,
    X: np.ndarray,
    y: np.ndarray,
    record_index: np.ndarray,
    records: Sequence[str],
    metadata: list[dict[str, Any]],
    feature_names: Sequence[str],
    dataset: str,
    protocol: dict[str, Any],
) -> None:
    """Write an uncompressed NPZ tensor cache plus JSON sidecar."""

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        X=np.asarray(X, dtype=np.float32),
        y=np.asarray(y, dtype=np.int64),
        record_index=np.asarray(record_index, dtype=np.int32),
        records=np.asarray([str(record) for record in records]),
        feature_names=np.asarray([str(name) for name in feature_names]),
    )
    sidecar = {
        "dataset": str(dataset),
        "protocol": protocol,
        "npz": path.name,
        "shape": list(np.asarray(X).shape),
        "records": [str(record) for record in records],
        "feature_names": [str(name) for name in feature_names],
        "metadata": metadata,
    }
    path.with_suffix(".json").write_text(json.dumps(sidecar, indent=2, ensure_ascii=False), encoding="utf-8")


def load_sequence_cache(path: Path) -> SequenceCache:
    """Load an NPZ cache and its JSON sidecar."""

    source = path.resolve()
    sidecar_path = source.with_suffix(".json")
    if not source.exists():
        raise FileNotFoundError(f"missing sequence cache: {source}")
    if not sidecar_path.exists():
        raise FileNotFoundError(f"missing sequence cache sidecar: {sidecar_path}")
    payload = json.loads(sidecar_path.read_text(encoding="utf-8"))
    arrays = np.load(source, allow_pickle=False)
    return SequenceCache(
        path=source,
        X=arrays["X"],
        y=arrays["y"],
        record_index=arrays["record_index"],
        records=[str(item) for item in arrays["records"].tolist()],
        metadata=list(payload["metadata"]),
        feature_names=[str(item) for item in arrays["feature_names"].tolist()],
        dataset=str(payload["dataset"]),
        protocol=dict(payload.get("protocol", {})),
    )


def _stratified_sample_indices(y: np.ndarray, max_items: int, rng: np.random.Generator) -> np.ndarray:
    labels = np.asarray(y, dtype=np.int64)
    if labels.shape[0] <= max_items:
        return np.arange(labels.shape[0], dtype=np.int64)
    values, counts = np.unique(labels, return_counts=True)
    allocations = np.floor(counts / counts.sum() * max_items).astype(int)
    allocations = np.maximum(allocations, 1)
    while allocations.sum() > max_items:
        idx = int(np.argmax(allocations))
        allocations[idx] -= 1
    while allocations.sum() < max_items:
        idx = int(np.argmax(counts - allocations))
        allocations[idx] += 1

    selected: list[np.ndarray] = []
    for value, take in zip(values, allocations):
        candidates = np.flatnonzero(labels == value)
        take = min(int(take), int(candidates.size))
        selected.append(rng.choice(candidates, size=take, replace=False))
    indices = np.concatenate(selected).astype(np.int64)
    rng.shuffle(indices)
    return indices
