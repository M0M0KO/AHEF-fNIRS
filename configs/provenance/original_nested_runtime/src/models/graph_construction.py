"""Graph construction utilities for fNIRS channel graphs."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from src.evaluation.loso import resolve_record_path

try:
    import h5py
except ImportError:  # pragma: no cover - reported when SNIRF graph extraction is requested
    h5py = None


@dataclass(frozen=True)
class StaticGraphResult:
    """A static channel graph and its provenance."""

    adjacency: np.ndarray
    source: str
    n_channels: int
    k: int
    coordinates: np.ndarray | None = None
    source_file: str | None = None
    fallback_used: bool = False
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["adjacency"] = summarize_adjacency(self.adjacency)
        payload["coordinates_shape"] = list(self.coordinates.shape) if self.coordinates is not None else None
        payload.pop("coordinates", None)
        return payload


def build_static_channel_graph(
    record_paths: Sequence[str | Path],
    *,
    project_root: Path,
    raw_root: Path | None,
    n_channels: int,
    source: str = "auto",
    k: int = 4,
) -> StaticGraphResult:
    """Build a static graph from SNIRF probe geometry or an explicit index fallback."""

    if source not in {"auto", "snirf_probe", "channel_index_knn"}:
        raise ValueError("source must be auto, snirf_probe, or channel_index_knn")
    if k <= 0:
        raise ValueError("k must be positive")

    errors: list[str] = []
    if source in {"auto", "snirf_probe"}:
        for record in record_paths:
            concentration_path = resolve_record_path(record, project_root=project_root, raw_root=raw_root)
            snirf_path = concentration_to_snirf_path(concentration_path)
            if not snirf_path.exists():
                errors.append(f"{snirf_path} not found")
                continue
            try:
                coordinates = extract_channel_midpoints_from_snirf(snirf_path, n_channels=n_channels)
                adjacency = knn_adjacency_from_coordinates(coordinates, k=k)
                return StaticGraphResult(
                    adjacency=adjacency,
                    source="snirf_probe_midpoint_knn",
                    n_channels=n_channels,
                    k=k,
                    coordinates=coordinates,
                    source_file=str(snirf_path),
                    notes="Channel nodes use source-detector midpoint coordinates from SNIRF probe metadata.",
                )
            except Exception as exc:  # pragma: no cover - data-dependent diagnostics
                errors.append(f"{snirf_path}: {exc}")

    if source == "snirf_probe":
        raise RuntimeError("Unable to build SNIRF probe graph: " + "; ".join(errors[:5]))

    adjacency = channel_index_knn_adjacency(n_channels=n_channels, k=k)
    return StaticGraphResult(
        adjacency=adjacency,
        source="channel_index_knn",
        n_channels=n_channels,
        k=k,
        fallback_used=source == "auto",
        notes=(
            "Fallback graph based on channel index distance, not anatomical probe geometry. "
            "Do not describe this as an optode-distance graph in the paper."
        ),
    )


def concentration_to_snirf_path(concentration_path: Path) -> Path:
    """Map a NITRC concentration MAT file to the corresponding raw SNIRF path."""

    stem = concentration_path.name.replace("_concentrations.mat", "_raw.snirf")
    dataset_root = concentration_path.parent.parent
    return dataset_root / "snirf_Raw" / stem


def extract_channel_midpoints_from_snirf(snirf_path: Path, *, n_channels: int) -> np.ndarray:
    """Extract one coordinate per source-detector channel from SNIRF metadata."""

    if h5py is None:
        raise RuntimeError("h5py is required to read SNIRF probe metadata")
    if n_channels <= 0:
        raise ValueError("n_channels must be positive")

    with h5py.File(snirf_path, "r") as handle:
        probe = handle["nirs"]["probe"]
        source_pos = np.asarray(probe["sourcePos3D"], dtype=np.float32)
        detector_pos = np.asarray(probe["detectorPos3D"], dtype=np.float32)
        data_group = handle["nirs"]["data1"]
        measurement_names = sorted(
            [name for name in data_group.keys() if name.startswith("measurementList")],
            key=_measurement_list_sort_key,
        )

        coordinates: list[np.ndarray] = []
        seen_pairs: set[tuple[int, int]] = set()
        for name in measurement_names:
            group = data_group[name]
            source_idx = int(np.asarray(group["sourceIndex"]).squeeze()) - 1
            detector_idx = int(np.asarray(group["detectorIndex"]).squeeze()) - 1
            pair = (source_idx, detector_idx)
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            if source_idx < 0 or source_idx >= source_pos.shape[0]:
                raise ValueError(f"{name} sourceIndex out of range")
            if detector_idx < 0 or detector_idx >= detector_pos.shape[0]:
                raise ValueError(f"{name} detectorIndex out of range")
            coordinates.append((source_pos[source_idx] + detector_pos[detector_idx]) / 2.0)
            if len(coordinates) == n_channels:
                break

    if len(coordinates) != n_channels:
        raise ValueError(f"expected {n_channels} unique channels, found {len(coordinates)}")
    return np.vstack(coordinates).astype(np.float32)


def knn_adjacency_from_coordinates(coordinates: np.ndarray, *, k: int) -> np.ndarray:
    """Build a symmetric weighted kNN adjacency from channel coordinates."""

    coords = np.asarray(coordinates, dtype=np.float32)
    if coords.ndim != 2:
        raise ValueError("coordinates must be 2D")
    n_channels = coords.shape[0]
    if n_channels <= 1:
        raise ValueError("at least two coordinates are required")
    distances = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    positive = distances[distances > 0]
    scale = float(np.median(positive)) if positive.size else 1.0
    scale = max(scale, 1e-6)
    weights = np.exp(-distances / scale).astype(np.float32)
    np.fill_diagonal(weights, 0.0)
    return _symmetrized_topk(weights, k=k)


def channel_index_knn_adjacency(*, n_channels: int, k: int) -> np.ndarray:
    """Build an explicit non-anatomical kNN fallback based on channel order."""

    if n_channels <= 1:
        raise ValueError("n_channels must be greater than one")
    positions = np.arange(n_channels, dtype=np.float32)[:, None]
    distances = np.abs(positions - positions.T)
    weights = np.exp(-distances / max(float(k), 1.0)).astype(np.float32)
    np.fill_diagonal(weights, 0.0)
    return _symmetrized_topk(weights, k=k)


def estimate_dynamic_graph_stats(
    X: np.ndarray,
    *,
    n_channels: int,
    top_k: int,
    max_windows: int = 64,
    random_state: int = 2026,
) -> dict[str, Any]:
    """Summarize train-fold per-window channel correlations without using test data."""

    arr = np.asarray(X, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] != n_channels * 2:
        raise ValueError("X must be windows x time x (2*n_channels)")
    if arr.shape[0] == 0:
        return {"windows_used": 0, "edge_count": 0}

    rng = np.random.default_rng(random_state)
    indices = np.arange(arr.shape[0])
    if arr.shape[0] > max_windows:
        indices = rng.choice(indices, size=max_windows, replace=False)

    edge_values: list[np.ndarray] = []
    for index in indices:
        hbo = arr[index, :, :n_channels]
        hbr = arr[index, :, n_channels:]
        signal = 0.5 * (hbo - hbr)
        adjacency = correlation_topk_adjacency(signal, top_k=top_k)
        values = adjacency[np.triu_indices(n_channels, k=1)]
        edge_values.append(values[values > 0])

    non_empty = [values for values in edge_values if values.size]
    if not non_empty:
        return {"windows_used": int(len(indices)), "edge_count": 0}
    all_edges = np.concatenate(non_empty)
    return {
        "windows_used": int(len(indices)),
        "edge_count": int(all_edges.size),
        "edge_weight_mean": float(np.mean(all_edges)),
        "edge_weight_std": float(np.std(all_edges)),
        "edge_weight_min": float(np.min(all_edges)),
        "edge_weight_max": float(np.max(all_edges)),
        "top_k": int(top_k),
        "method": "per_window_abs_pearson_on_0.5*(HbO-HbR)",
    }


def correlation_topk_adjacency(signal: np.ndarray, *, top_k: int) -> np.ndarray:
    """Return absolute Pearson channel adjacency for one window."""

    arr = np.asarray(signal, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError("signal must be time x channels")
    centered = arr - arr.mean(axis=0, keepdims=True)
    denom = np.sqrt(np.sum(centered**2, axis=0, keepdims=True))
    denom = np.maximum(denom, 1e-6)
    normalized = centered / denom
    adjacency = np.abs(normalized.T @ normalized).astype(np.float32)
    np.fill_diagonal(adjacency, 0.0)
    return _symmetrized_topk(adjacency, k=top_k)


def summarize_adjacency(adjacency: np.ndarray) -> dict[str, Any]:
    arr = np.asarray(adjacency, dtype=np.float32)
    off_diag = arr[~np.eye(arr.shape[0], dtype=bool)]
    nonzero = off_diag[off_diag > 0]
    return {
        "shape": list(arr.shape),
        "nonzero_offdiag_edges": int(nonzero.size),
        "density_offdiag": float(nonzero.size / max(off_diag.size, 1)),
        "weight_mean": float(nonzero.mean()) if nonzero.size else 0.0,
        "weight_std": float(nonzero.std()) if nonzero.size else 0.0,
        "weight_min": float(nonzero.min()) if nonzero.size else 0.0,
        "weight_max": float(nonzero.max()) if nonzero.size else 0.0,
    }


def _symmetrized_topk(weights: np.ndarray, *, k: int) -> np.ndarray:
    arr = np.asarray(weights, dtype=np.float32).copy()
    n_channels = arr.shape[0]
    if arr.shape != (n_channels, n_channels):
        raise ValueError("weights must be square")
    if k < n_channels - 1:
        mask = np.zeros_like(arr, dtype=bool)
        for row in range(n_channels):
            candidates = np.argsort(arr[row])[::-1][:k]
            mask[row, candidates] = True
        arr = np.where(mask, arr, 0.0)
    arr = np.maximum(arr, arr.T)
    np.fill_diagonal(arr, 0.0)
    return arr.astype(np.float32)


def _measurement_list_sort_key(name: str) -> int:
    match = re.search(r"measurementList(\d+)$", name)
    return int(match.group(1)) if match else 10**9

