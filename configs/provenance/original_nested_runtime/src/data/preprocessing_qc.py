"""Train-only preprocessing and numeric QC for window feature matrices."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np


ScalingMode = Literal["none", "standard", "robust"]


@dataclass(frozen=True)
class PreprocessConfig:
    scaling: ScalingMode = "standard"
    clip_quantile: float | None = 0.001
    eps: float = 1e-6

    def __post_init__(self) -> None:
        if self.scaling not in {"none", "standard", "robust"}:
            raise ValueError(f"unsupported scaling: {self.scaling}")
        if self.clip_quantile is not None and not 0 <= self.clip_quantile < 0.5:
            raise ValueError("clip_quantile must be None or in [0, 0.5)")

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def numeric_qc(X: np.ndarray) -> dict[str, int | float]:
    """Return basic array quality statistics."""

    arr = np.asarray(X)
    if arr.ndim != 2:
        raise ValueError("X must be a 2D feature matrix")
    finite_mask = np.isfinite(arr)
    finite_fraction = float(finite_mask.mean()) if arr.size else 1.0
    finite = np.where(finite_mask, arr, np.nan)
    with np.errstate(invalid="ignore"):
        feature_std = np.nanstd(finite, axis=0) if arr.shape[0] else np.array([])
    return {
        "rows": int(arr.shape[0]),
        "features": int(arr.shape[1]),
        "nan_count": int(np.isnan(arr).sum()),
        "posinf_count": int(np.isposinf(arr).sum()),
        "neginf_count": int(np.isneginf(arr).sum()),
        "finite_fraction": finite_fraction,
        "constant_feature_count": int(np.sum(feature_std <= 1e-12)) if feature_std.size else 0,
    }


class TrainOnlyPreprocessor:
    """Clip and scale feature matrices using train-fold statistics only."""

    def __init__(self, config: PreprocessConfig | None = None) -> None:
        self.config = config or PreprocessConfig()
        self.lower_: np.ndarray | None = None
        self.upper_: np.ndarray | None = None
        self.center_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.train_qc_before_: dict[str, int | float] | None = None
        self.train_qc_after_: dict[str, int | float] | None = None

    def fit(self, X: np.ndarray) -> "TrainOnlyPreprocessor":
        arr = self._as_float_matrix(X)
        self.train_qc_before_ = numeric_qc(arr)
        finite = np.where(np.isfinite(arr), arr, np.nan)

        if self.config.clip_quantile is None or self.config.clip_quantile == 0:
            self.lower_ = None
            self.upper_ = None
        else:
            q = self.config.clip_quantile
            self.lower_ = np.nanquantile(finite, q, axis=0)
            self.upper_ = np.nanquantile(finite, 1.0 - q, axis=0)

        clipped = self._clip_and_clean(arr)
        if self.config.scaling == "none":
            self.center_ = np.zeros(clipped.shape[1], dtype=np.float32)
            self.scale_ = np.ones(clipped.shape[1], dtype=np.float32)
        elif self.config.scaling == "standard":
            self.center_ = clipped.mean(axis=0)
            self.scale_ = clipped.std(axis=0)
        elif self.config.scaling == "robust":
            self.center_ = np.median(clipped, axis=0)
            q75 = np.quantile(clipped, 0.75, axis=0)
            q25 = np.quantile(clipped, 0.25, axis=0)
            self.scale_ = q75 - q25
        else:  # pragma: no cover - guarded by config validation
            raise ValueError(f"unsupported scaling: {self.config.scaling}")

        self.scale_ = np.where(np.abs(self.scale_) < self.config.eps, 1.0, self.scale_).astype(np.float32)
        self.center_ = self.center_.astype(np.float32)
        self.train_qc_after_ = numeric_qc(self.transform(arr))
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.center_ is None or self.scale_ is None:
            raise RuntimeError("preprocessor must be fit before transform")
        arr = self._clip_and_clean(self._as_float_matrix(X))
        return ((arr - self.center_) / self.scale_).astype(np.float32)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    def report(self) -> dict[str, object]:
        return {
            "config": self.config.to_dict(),
            "train_qc_before": self.train_qc_before_,
            "train_qc_after": self.train_qc_after_,
        }

    def _clip_and_clean(self, X: np.ndarray) -> np.ndarray:
        arr = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=True)
        if self.lower_ is not None and self.upper_ is not None:
            lower = np.nan_to_num(self.lower_, nan=0.0, posinf=0.0, neginf=0.0)
            upper = np.nan_to_num(self.upper_, nan=0.0, posinf=0.0, neginf=0.0)
            arr = np.clip(arr, lower, upper)
        return arr

    @staticmethod
    def _as_float_matrix(X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError("X must be a 2D feature matrix")
        return arr


def sequence_numeric_qc(X: np.ndarray) -> dict[str, int | float]:
    """Return basic QC for 3D sequence tensors shaped windows x time x features."""

    arr = np.asarray(X)
    if arr.ndim != 3:
        raise ValueError("X must be a 3D sequence tensor")
    finite_mask = np.isfinite(arr)
    finite_fraction = float(finite_mask.mean()) if arr.size else 1.0
    finite = np.where(finite_mask, arr, np.nan)
    with np.errstate(invalid="ignore"):
        feature_std = np.nanstd(finite, axis=(0, 1)) if arr.shape[0] else np.array([])
    return {
        "windows": int(arr.shape[0]),
        "time_steps": int(arr.shape[1]),
        "features": int(arr.shape[2]),
        "nan_count": int(np.isnan(arr).sum()),
        "posinf_count": int(np.isposinf(arr).sum()),
        "neginf_count": int(np.isneginf(arr).sum()),
        "finite_fraction": finite_fraction,
        "constant_feature_count": int(np.sum(feature_std <= 1e-12)) if feature_std.size else 0,
    }


class TrainOnlySequencePreprocessor:
    """Clip and scale raw window sequences using train-fold statistics only."""

    def __init__(self, config: PreprocessConfig | None = None) -> None:
        self.config = config or PreprocessConfig()
        self.lower_: np.ndarray | None = None
        self.upper_: np.ndarray | None = None
        self.center_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.train_qc_before_: dict[str, int | float] | None = None
        self.train_qc_after_: dict[str, int | float] | None = None

    def fit(self, X: np.ndarray) -> "TrainOnlySequencePreprocessor":
        arr = self._as_float_sequence(X)
        self.train_qc_before_ = sequence_numeric_qc(arr)
        finite = np.where(np.isfinite(arr), arr, np.nan)

        if self.config.clip_quantile is None or self.config.clip_quantile == 0:
            self.lower_ = None
            self.upper_ = None
        else:
            q = self.config.clip_quantile
            self.lower_ = np.nanquantile(finite, q, axis=(0, 1))
            self.upper_ = np.nanquantile(finite, 1.0 - q, axis=(0, 1))

        clipped = self._clip_and_clean(arr)
        if self.config.scaling == "none":
            self.center_ = np.zeros(clipped.shape[2], dtype=np.float32)
            self.scale_ = np.ones(clipped.shape[2], dtype=np.float32)
        elif self.config.scaling == "standard":
            self.center_ = clipped.mean(axis=(0, 1))
            self.scale_ = clipped.std(axis=(0, 1))
        elif self.config.scaling == "robust":
            self.center_ = np.median(clipped, axis=(0, 1))
            q75 = np.quantile(clipped, 0.75, axis=(0, 1))
            q25 = np.quantile(clipped, 0.25, axis=(0, 1))
            self.scale_ = q75 - q25
        else:  # pragma: no cover - guarded by config validation
            raise ValueError(f"unsupported scaling: {self.config.scaling}")

        self.scale_ = np.where(np.abs(self.scale_) < self.config.eps, 1.0, self.scale_).astype(np.float32)
        self.center_ = self.center_.astype(np.float32)
        self.train_qc_after_ = sequence_numeric_qc(self.transform(arr))
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.center_ is None or self.scale_ is None:
            raise RuntimeError("preprocessor must be fit before transform")
        arr = self._clip_and_clean(self._as_float_sequence(X))
        return ((arr - self.center_[None, None, :]) / self.scale_[None, None, :]).astype(np.float32)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    def report(self) -> dict[str, object]:
        return {
            "config": self.config.to_dict(),
            "train_qc_before": self.train_qc_before_,
            "train_qc_after": self.train_qc_after_,
        }

    def _clip_and_clean(self, X: np.ndarray) -> np.ndarray:
        arr = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=True)
        if self.lower_ is not None and self.upper_ is not None:
            lower = np.nan_to_num(self.lower_, nan=0.0, posinf=0.0, neginf=0.0)
            upper = np.nan_to_num(self.upper_, nan=0.0, posinf=0.0, neginf=0.0)
            arr = np.clip(arr, lower[None, None, :], upper[None, None, :])
        return arr

    @staticmethod
    def _as_float_sequence(X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float32)
        if arr.ndim != 3:
            raise ValueError("X must be a 3D sequence tensor")
        return arr
