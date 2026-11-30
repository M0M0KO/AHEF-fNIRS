"""Training-fold stabilization for the AHEF hemodynamic representation."""

from __future__ import annotations

import numpy as np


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
