"""Training primitives for the multiscale TCN basis-supervised temporal network."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn

from src.models.hemodynamic_basis_tcn import (
    BASIS_SUPERVISED_TCN_MODELS,
    HemodynamicBasisSupervisedTCN,
)


HRF_BLOCKS = (0, 1, 2)
FIR_BLOCKS = (3, 4, 5, 6, 7)


@dataclass(frozen=True)
class BasisSupervisedLoss:
    total: torch.Tensor
    classification: torch.Tensor
    basis_reconstruction: torch.Tensor | None
    lambda_basis: float

    def detached_metrics(self) -> dict[str, float | None]:
        return {
            "total": float(self.total.detach().cpu()),
            "classification": float(self.classification.detach().cpu()),
            "basis_reconstruction": (
                float(self.basis_reconstruction.detach().cpu())
                if self.basis_reconstruction is not None
                else None
            ),
            "lambda_basis": float(self.lambda_basis),
        }


@dataclass(frozen=True)
class EventArrayStandardizer:
    raw_mean: np.ndarray
    raw_scale: np.ndarray
    basis_mean: np.ndarray
    basis_scale: np.ndarray

    @classmethod
    def fit(
        cls,
        raw: np.ndarray,
        basis: np.ndarray,
        *,
        epsilon: float = 1e-6,
    ) -> "EventArrayStandardizer":
        raw_values = _validated_raw_array(raw).astype(np.float64)
        basis_values = _validated_basis_array(basis, events=raw_values.shape[0]).astype(np.float64)
        if raw_values.shape[0] == 0:
            raise ValueError("cannot fit standardization on zero events")
        raw_mean = raw_values.mean(axis=(0, 3), keepdims=True)
        raw_scale = raw_values.std(axis=(0, 3), keepdims=True)
        basis_mean = basis_values.mean(axis=0, keepdims=True)
        basis_scale = basis_values.std(axis=0, keepdims=True)
        return cls(
            raw_mean=raw_mean.astype(np.float32),
            raw_scale=np.where(raw_scale < epsilon, 1.0, raw_scale).astype(np.float32),
            basis_mean=basis_mean.astype(np.float32),
            basis_scale=np.where(basis_scale < epsilon, 1.0, basis_scale).astype(np.float32),
        )

    def transform_raw(self, raw: np.ndarray) -> np.ndarray:
        values = _validated_raw_array(raw)
        return ((values - self.raw_mean) / self.raw_scale).astype(np.float32)

    def transform_basis(self, basis: np.ndarray) -> np.ndarray:
        values = _validated_basis_array(basis)
        return ((values - self.basis_mean) / self.basis_scale).astype(np.float32)

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw_mean_shape": list(self.raw_mean.shape),
            "raw_scale_shape": list(self.raw_scale.shape),
            "basis_mean_shape": list(self.basis_mean.shape),
            "basis_scale_shape": list(self.basis_scale.shape),
            "fit_scope": "outer_train_patients_only",
        }


def family_preserving_block_orders(event_ids: Sequence[str], *, seed: int) -> np.ndarray:
    """Create deterministic per-event, non-identity HRF/FIR block orders."""

    identifiers = [str(value) for value in event_ids]
    if not identifiers or any(not value for value in identifiers):
        raise ValueError("event_ids must be non-empty strings")
    orders = np.empty((len(identifiers), 8), dtype=np.int64)
    for index, event_id in enumerate(identifiers):
        hrf = _stable_non_identity_permutation(HRF_BLOCKS, event_id=event_id, seed=seed)
        fir = _stable_non_identity_permutation(FIR_BLOCKS, event_id=event_id, seed=seed)
        orders[index] = np.asarray((*hrf, *fir), dtype=np.int64)
    return orders


def time_permute_basis_targets(
    basis: np.ndarray,
    event_ids: Sequence[str],
    *,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Permute basis time blocks without changing events, values, or labels."""

    values = _validated_basis_array(basis)
    if values.shape[-1] != 8:
        raise ValueError("time-permuted control requires exactly eight basis blocks")
    if len(event_ids) != values.shape[0]:
        raise ValueError("event_ids must contain one identifier per basis event")
    orders = family_preserving_block_orders(event_ids, seed=seed)
    gather = np.broadcast_to(
        orders[:, None, None, :],
        values.shape,
    )
    permuted = np.take_along_axis(values, gather, axis=-1)
    return permuted.astype(np.float32, copy=False), orders


def compute_basis_supervised_loss(
    model: HemodynamicBasisSupervisedTCN,
    output: dict[str, Any],
    labels: torch.Tensor,
    basis_targets: torch.Tensor,
    *,
    class_weights: torch.Tensor | None = None,
) -> BasisSupervisedLoss:
    if model.config.model_key not in BASIS_SUPERVISED_TCN_MODELS:
        raise ValueError(f"unsupported model key: {model.config.model_key}")
    logits = output.get("logits")
    if not isinstance(logits, torch.Tensor):
        raise ValueError("model output is missing logits")
    targets = labels.reshape(-1).to(device=logits.device, dtype=torch.long)
    if targets.shape[0] != logits.shape[0]:
        raise ValueError("labels must contain one target per logit row")
    criterion = nn.CrossEntropyLoss(
        weight=class_weights.to(device=logits.device, dtype=logits.dtype)
        if class_weights is not None
        else None
    )
    classification = criterion(logits, targets)
    basis_loss: torch.Tensor | None = None
    total = classification
    weight = model.config.basis_loss_weight
    if weight > 0.0:
        reconstruction = output.get("basis_reconstruction")
        if not isinstance(reconstruction, torch.Tensor):
            raise ValueError("basis-supervised output is missing basis_reconstruction")
        expected = basis_targets.to(device=reconstruction.device, dtype=reconstruction.dtype)
        if expected.shape != reconstruction.shape:
            raise ValueError(
                "basis target shape differs from reconstruction: "
                f"{tuple(expected.shape)} vs {tuple(reconstruction.shape)}"
            )
        basis_loss = torch.mean(torch.square(reconstruction - expected))
        total = classification + float(weight) * basis_loss
    return BasisSupervisedLoss(
        total=total,
        classification=classification,
        basis_reconstruction=basis_loss,
        lambda_basis=float(weight),
    )


def balanced_class_weights(labels: np.ndarray, *, n_classes: int) -> np.ndarray:
    targets = np.asarray(labels, dtype=np.int64).reshape(-1)
    counts = np.bincount(targets, minlength=n_classes).astype(np.float64)
    if counts.shape[0] != n_classes or np.any(counts <= 0):
        raise ValueError("training labels must contain every encoded class")
    weights = targets.size / (n_classes * counts)
    return weights.astype(np.float32)


def _stable_non_identity_permutation(
    family: tuple[int, ...],
    *,
    event_id: str,
    seed: int,
) -> tuple[int, ...]:
    payload = f"tcn|{seed}|{event_id}|{','.join(str(value) for value in family)}".encode("utf-8")
    derived_seed = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big", signed=False)
    generator = np.random.default_rng(derived_seed)
    original = np.asarray(family, dtype=np.int64)
    permuted = generator.permutation(original)
    if np.array_equal(permuted, original):
        permuted = np.roll(permuted, 1)
    return tuple(int(value) for value in permuted.tolist())


def _validated_raw_array(raw: np.ndarray) -> np.ndarray:
    values = np.asarray(raw, dtype=np.float32)
    if values.ndim != 4 or values.shape[1] != 2:
        raise ValueError("raw must be events x 2 x channels x time")
    if not np.isfinite(values).all():
        raise ValueError("raw contains non-finite values")
    return values


def _validated_basis_array(basis: np.ndarray, *, events: int | None = None) -> np.ndarray:
    values = np.asarray(basis, dtype=np.float32)
    if values.ndim != 4 or values.shape[1] != 2:
        raise ValueError("basis must be events x 2 x channels x blocks")
    if events is not None and values.shape[0] != events:
        raise ValueError("raw and basis event counts differ")
    if not np.isfinite(values).all():
        raise ValueError("basis contains non-finite values")
    return values
