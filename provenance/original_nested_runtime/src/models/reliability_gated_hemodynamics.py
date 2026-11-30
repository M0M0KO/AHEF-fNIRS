"""Low-capacity hemodynamic view and subject-held-out reliability evidence."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class ReliabilityGateConfig:
    """Configuration for a train-only subject-held-out view-selection Gate."""

    minimum_mean_delta: float = 0.01
    minimum_win_fraction: float = 0.0
    fusion_weight: float = 0.5

    def __post_init__(self) -> None:
        if not -1.0 <= self.minimum_mean_delta <= 1.0:
            raise ValueError("minimum_mean_delta must lie in [-1, 1]")
        if not 0.0 <= self.minimum_win_fraction <= 1.0:
            raise ValueError("minimum_win_fraction must lie in [0, 1]")
        if not 0.0 <= self.fusion_weight <= 1.0:
            raise ValueError("fusion_weight must lie in [0, 1]")

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class ReliabilityEvidence:
    """Subject-equal inner-LOSO evidence used to select one frozen view."""

    n_subjects: int
    mean_delta: float
    median_delta: float
    win_fraction: float
    wins: int
    accepted: bool

    def to_dict(self) -> dict[str, int | float | bool]:
        return asdict(self)


class StabilizedHemodynamicContrast:
    """Encode spatial HRF contrast using scales estimated on training events only.

    The fixed HRF/FIR matrix is interpreted as
    ``event x temporal_block x modality x channel``. Each block and modality is
    spatially centered. Its event-specific RMS is stabilized by the median RMS
    fitted on training events, avoiding a unit-dependent numerical constant.
    Global mean and log-scale terms retain information removed by centering.
    """

    def __init__(self, *, n_blocks: int = 8, n_modalities: int = 2, eps: float = 1e-12) -> None:
        if n_blocks < 1 or n_modalities < 1:
            raise ValueError("n_blocks and n_modalities must be positive")
        if eps <= 0:
            raise ValueError("eps must be positive")
        self.n_blocks = int(n_blocks)
        self.n_modalities = int(n_modalities)
        self.eps = float(eps)
        self.n_channels_: int | None = None
        self.train_median_rms_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "StabilizedHemodynamicContrast":
        tensor = self._reshape(X)
        centered = tensor - tensor.mean(axis=-1, keepdims=True)
        rms = np.sqrt(np.mean(np.square(centered, dtype=np.float64), axis=-1))
        train_median = np.median(rms, axis=0)
        self.train_median_rms_ = np.maximum(train_median, self.eps).astype(np.float64)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.train_median_rms_ is None or self.n_channels_ is None:
            raise RuntimeError("encoder must be fit before transform")
        tensor = self._reshape(X)
        spatial_mean = tensor.mean(axis=-1)
        centered = tensor - spatial_mean[..., None]
        rms = np.sqrt(np.mean(np.square(centered, dtype=np.float64), axis=-1))
        denominator = np.sqrt(np.square(rms) + np.square(self.train_median_rms_))
        contrast = centered / np.maximum(denominator[..., None], self.eps)
        log_scale = np.log(np.maximum(rms + self.train_median_rms_, self.eps))
        return np.concatenate(
            [
                contrast.reshape(contrast.shape[0], -1),
                spatial_mean.reshape(spatial_mean.shape[0], -1),
                log_scale.reshape(log_scale.shape[0], -1),
            ],
            axis=1,
        ).astype(np.float32)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    @property
    def output_features_(self) -> int:
        if self.n_channels_ is None:
            raise RuntimeError("encoder must be fit before reading output_features_")
        return self.n_blocks * self.n_modalities * (self.n_channels_ + 2)

    def report(self) -> dict[str, object]:
        if self.train_median_rms_ is None or self.n_channels_ is None:
            raise RuntimeError("encoder must be fit before report")
        return {
            "n_blocks": self.n_blocks,
            "n_modalities": self.n_modalities,
            "n_channels": self.n_channels_,
            "output_features": self.output_features_,
            "scale_fit_scope": "training_events_only",
            "train_median_rms": self.train_median_rms_.tolist(),
        }

    def _reshape(self, X: np.ndarray) -> np.ndarray:
        matrix = np.asarray(X, dtype=np.float64)
        if matrix.ndim != 2:
            raise ValueError("X must be a 2D HRF feature matrix")
        divisor = self.n_blocks * self.n_modalities
        if matrix.shape[1] % divisor:
            raise ValueError(
                f"feature count {matrix.shape[1]} is not divisible by "
                f"n_blocks*n_modalities={divisor}"
            )
        n_channels = matrix.shape[1] // divisor
        if self.n_channels_ is None:
            self.n_channels_ = int(n_channels)
        elif n_channels != self.n_channels_:
            raise ValueError(f"expected {self.n_channels_} channels, got {n_channels}")
        return matrix.reshape(matrix.shape[0], self.n_blocks, self.n_modalities, n_channels)


def evaluate_reliability_gate(
    inner_subject_deltas: np.ndarray | list[float],
    config: ReliabilityGateConfig | None = None,
) -> ReliabilityEvidence:
    """Evaluate a hard Gate from one paired delta per held-out inner subject."""

    cfg = config or ReliabilityGateConfig()
    deltas = np.asarray(inner_subject_deltas, dtype=np.float64)
    if deltas.ndim != 1 or deltas.size < 2 or not np.all(np.isfinite(deltas)):
        raise ValueError("inner_subject_deltas must contain at least two finite values")
    mean_delta = float(np.mean(deltas))
    median_delta = float(np.median(deltas))
    wins = int(np.sum(deltas > 0.0))
    win_fraction = float(wins / deltas.size)
    accepted = bool(
        mean_delta >= cfg.minimum_mean_delta
        and win_fraction >= cfg.minimum_win_fraction
    )
    return ReliabilityEvidence(
        n_subjects=int(deltas.size),
        mean_delta=mean_delta,
        median_delta=median_delta,
        win_fraction=win_fraction,
        wins=wins,
        accepted=accepted,
    )


def reliability_gated_fusion(
    baseline_probabilities: np.ndarray,
    hemodynamic_probabilities: np.ndarray,
    *,
    accepted: bool,
    fusion_weight: float = 0.5,
) -> np.ndarray:
    """Fuse calibrated class probabilities or exactly return the baseline.

    ``accepted`` must be computed without the outer-test samples. The rejected
    path intentionally returns a copy of the baseline matrix without numerical
    renormalization, which makes the fail-closed behavior directly auditable.
    """

    baseline = _probability_matrix(baseline_probabilities, name="baseline_probabilities")
    hemodynamic = _probability_matrix(
        hemodynamic_probabilities,
        name="hemodynamic_probabilities",
    )
    if baseline.shape != hemodynamic.shape:
        raise ValueError("probability matrices must have identical shapes")
    if not 0.0 <= fusion_weight <= 1.0:
        raise ValueError("fusion_weight must lie in [0, 1]")
    if not accepted:
        return baseline.copy()
    return ((1.0 - fusion_weight) * baseline + fusion_weight * hemodynamic).astype(np.float32)


def _probability_matrix(value: np.ndarray, *, name: str) -> np.ndarray:
    matrix = np.asarray(value, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[0] < 1 or matrix.shape[1] < 2:
        raise ValueError(f"{name} must be a non-empty samples x classes matrix")
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{name} contains non-finite values")
    if np.any(matrix < 0.0) or np.any(matrix > 1.0):
        raise ValueError(f"{name} contains values outside [0, 1]")
    row_sums = matrix.sum(axis=1)
    if not np.allclose(row_sums, 1.0, atol=1e-5):
        raise ValueError(f"{name} rows must sum to one")
    return matrix
