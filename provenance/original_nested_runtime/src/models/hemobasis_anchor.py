"""V8 tensor bridge for the frozen V3.5 FixedFusionAnchor."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from src.data.hemobasis_dataset import HemoBasisEventMatrix
from src.data.hemodynamic_events import event_statistic_features
from src.models.fixed_fusion_anchor import FixedFusionAnchor, fit_fixed_fusion_anchor


@dataclass(frozen=True)
class HemoBasisAnchorFeatures:
    """Conventional and fixed-basis features for exactly aligned V8 events."""

    X_statistics: np.ndarray
    X_hrf: np.ndarray
    y: np.ndarray
    statistic_feature_names: tuple[str, ...]
    hrf_feature_names: tuple[str, ...]

    def __post_init__(self) -> None:
        statistics = np.asarray(self.X_statistics)
        hrf = np.asarray(self.X_hrf)
        targets = np.asarray(self.y)
        if statistics.ndim != 2 or hrf.ndim != 2:
            raise ValueError("anchor feature matrices must be two-dimensional")
        if statistics.shape[0] != hrf.shape[0] or targets.shape != (statistics.shape[0],):
            raise ValueError("anchor features and labels are not event-aligned")
        if len(self.statistic_feature_names) != statistics.shape[1]:
            raise ValueError("statistic feature names do not match the matrix")
        if len(self.hrf_feature_names) != hrf.shape[1]:
            raise ValueError("HRF/FIR feature names do not match the matrix")
        if not np.isfinite(statistics).all() or not np.isfinite(hrf).all():
            raise ValueError("anchor features contain non-finite values")


def hemobasis_anchor_features(matrix: HemoBasisEventMatrix) -> HemoBasisAnchorFeatures:
    """Map unstandardized V8 event tensors to the exact V3.5 anchor views."""

    raw = np.asarray(matrix.X_raw, dtype=np.float32)
    basis = np.asarray(matrix.X_basis, dtype=np.float32)
    if basis.shape[-1] != len(matrix.basis_block_names):
        raise ValueError("basis block metadata does not match the V8 tensor")
    chromophore_names = ("hbo", "hbr")
    signal_names = tuple(
        f"{chromophore}_{channel}"
        for chromophore in chromophore_names
        for channel in matrix.channel_names
    )
    responses = raw.transpose(0, 3, 1, 2).reshape(raw.shape[0], raw.shape[3], -1)
    statistic_rows: list[np.ndarray] = []
    statistic_names: list[str] = []
    for response in responses:
        values, names = event_statistic_features(response, feature_names=signal_names)
        statistic_rows.append(values)
        if not statistic_names:
            statistic_names = names
        elif names != statistic_names:
            raise RuntimeError("event statistic feature order changed across V8 events")
    statistics = np.stack(statistic_rows).astype(np.float32, copy=False)
    hrf = basis.transpose(0, 3, 1, 2).reshape(basis.shape[0], -1).astype(
        np.float32,
        copy=False,
    )
    hrf_names = tuple(
        f"{signal}_{block}"
        for block in matrix.basis_block_names
        for signal in signal_names
    )
    return HemoBasisAnchorFeatures(
        X_statistics=statistics,
        X_hrf=hrf,
        y=np.asarray(matrix.y, dtype=np.int64),
        statistic_feature_names=tuple(statistic_names),
        hrf_feature_names=hrf_names,
    )


def fit_hemobasis_fixed_fusion_anchor(
    matrix: HemoBasisEventMatrix,
    *,
    labels: Sequence[int],
    seed: int,
) -> tuple[FixedFusionAnchor, HemoBasisAnchorFeatures]:
    """Fit the frozen anchor on an explicitly authorized unstandardized V8 view."""

    features = hemobasis_anchor_features(matrix)
    anchor = fit_fixed_fusion_anchor(
        features.X_statistics,
        features.X_hrf,
        features.y,
        labels=labels,
        seed=seed,
    )
    return anchor, features


def predict_hemobasis_fixed_fusion_anchor(
    anchor: FixedFusionAnchor,
    matrix: HemoBasisEventMatrix,
) -> dict[str, np.ndarray]:
    """Predict the V3.5 branches for an event-aligned V8 view."""

    features = hemobasis_anchor_features(matrix)
    return anchor.predict(features.X_statistics, features.X_hrf)
