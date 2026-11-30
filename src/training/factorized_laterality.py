"""Losses and preprocessing for activation-laterality factorized learning."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import nn

from src.models.factorized_laterality_tcn import FactorizedLateralityTCN
from src.training.basis_supervised_tcn import balanced_class_weights


@dataclass(frozen=True)
class RawEventStandardizer:
    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, raw: np.ndarray, *, epsilon: float = 1e-6) -> "RawEventStandardizer":
        values = _validated_raw(raw).astype(np.float64)
        if values.shape[0] < 1:
            raise ValueError("cannot fit standardization on zero events")
        mean = values.mean(axis=(0, 3), keepdims=True)
        scale = values.std(axis=(0, 3), keepdims=True)
        return cls(
            mean=mean.astype(np.float32),
            scale=np.where(scale < epsilon, 1.0, scale).astype(np.float32),
        )

    def transform(self, raw: np.ndarray) -> np.ndarray:
        values = _validated_raw(raw)
        if values.shape[1:3] != self.mean.shape[1:3]:
            raise ValueError("raw chromophore/channel dimensions differ from fitted standardizer")
        return ((values - self.mean) / self.scale).astype(np.float32)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mean_shape": list(self.mean.shape),
            "scale_shape": list(self.scale.shape),
            "fit_scope": "active_source_training_partition_only",
        }


@dataclass(frozen=True)
class FactorizedClassWeights:
    flat: torch.Tensor
    activation: torch.Tensor | None
    laterality: torch.Tensor

    def to(self, device: torch.device, dtype: torch.dtype) -> "FactorizedClassWeights":
        return FactorizedClassWeights(
            flat=self.flat.to(device=device, dtype=dtype),
            activation=(
                self.activation.to(device=device, dtype=dtype)
                if self.activation is not None
                else None
            ),
            laterality=self.laterality.to(device=device, dtype=dtype),
        )


@dataclass(frozen=True)
class FactorizedLoss:
    total: torch.Tensor
    flat_classification: torch.Tensor | None
    activation: torch.Tensor | None
    laterality: torch.Tensor | None
    contrastive: torch.Tensor | None
    lambda_contrastive: float
    mi_items: int

    def detached_metrics(self) -> dict[str, float | int | None]:
        return {
            "total": float(self.total.detach().cpu()),
            "flat_classification": _detached(self.flat_classification),
            "activation": _detached(self.activation),
            "laterality": _detached(self.laterality),
            "contrastive": _detached(self.contrastive),
            "lambda_contrastive": float(self.lambda_contrastive),
            "mi_items": int(self.mi_items),
        }


def build_factorized_class_weights(
    labels: np.ndarray,
    *,
    n_classes: int,
    task_mode: str,
) -> FactorizedClassWeights:
    targets = np.asarray(labels, dtype=np.int64).reshape(-1)
    flat = torch.from_numpy(balanced_class_weights(targets, n_classes=n_classes))
    if task_mode == "activation_and_laterality":
        if n_classes != 3 or set(np.unique(targets).tolist()) != {0, 1, 2}:
            raise ValueError("activation_and_laterality requires encoded labels {0,1,2}")
        activation_targets = (targets > 0).astype(np.int64)
        laterality_targets = targets[targets > 0] - 1
        activation = torch.from_numpy(
            balanced_class_weights(activation_targets, n_classes=2)
        )
    elif task_mode == "laterality_only":
        if n_classes != 2 or set(np.unique(targets).tolist()) != {0, 1}:
            raise ValueError("laterality_only requires encoded labels {0,1}")
        laterality_targets = targets
        activation = None
    else:
        raise ValueError(f"unsupported task_mode: {task_mode}")
    laterality = torch.from_numpy(
        balanced_class_weights(laterality_targets, n_classes=2)
    )
    return FactorizedClassWeights(flat=flat, activation=activation, laterality=laterality)


def compute_factorized_laterality_loss(
    model: FactorizedLateralityTCN,
    output: dict[str, Any],
    labels: torch.Tensor,
    *,
    class_weights: FactorizedClassWeights,
) -> FactorizedLoss:
    flat_logits = _required_tensor(output, "flat_logits")
    targets = labels.reshape(-1).to(device=flat_logits.device, dtype=torch.long)
    if targets.shape[0] != flat_logits.shape[0]:
        raise ValueError("labels must contain one target per model row")
    weights = class_weights.to(flat_logits.device, flat_logits.dtype)

    if not model.config.uses_factorized_head:
        flat = nn.functional.cross_entropy(flat_logits, targets, weight=weights.flat)
        return FactorizedLoss(
            total=flat,
            flat_classification=flat,
            activation=None,
            laterality=None,
            contrastive=None,
            lambda_contrastive=0.0,
            mi_items=int(torch.sum(targets > 0).item()),
        )

    activation_loss: torch.Tensor | None = None
    activation_logits = _required_tensor(output, "activation_logits")
    laterality_logits = _required_tensor(output, "laterality_logits")
    projection = _required_tensor(output, "contrastive_embedding")
    if model.config.task_mode == "activation_and_laterality":
        if weights.activation is None:
            raise ValueError("activation weights are required for the NITRC task")
        activation_targets = (targets > 0).to(dtype=torch.long)
        activation_loss = nn.functional.cross_entropy(
            activation_logits,
            activation_targets,
            weight=weights.activation,
        )
        mi_mask = targets > 0
        laterality_targets = targets[mi_mask] - 1
    else:
        mi_mask = torch.ones_like(targets, dtype=torch.bool)
        laterality_targets = targets
    laterality_loss: torch.Tensor | None = None
    if torch.any(mi_mask):
        laterality_loss = nn.functional.cross_entropy(
            laterality_logits[mi_mask],
            laterality_targets,
            weight=weights.laterality,
        )
    if activation_loss is None and laterality_loss is None:
        raise ValueError("factorized batch contains no active loss items")
    classification = (
        laterality_loss
        if activation_loss is None
        else activation_loss
        if laterality_loss is None
        else activation_loss + laterality_loss
    )
    contrastive_weight = model.config.active_contrastive_weight
    contrastive_loss: torch.Tensor | None = None
    total = classification
    if contrastive_weight > 0.0 and torch.any(mi_mask):
        contrastive_loss = supervised_contrastive_loss(
            projection[mi_mask],
            laterality_targets,
            temperature=model.config.contrastive_temperature,
        )
        total = total + float(contrastive_weight) * contrastive_loss
    return FactorizedLoss(
        total=total,
        flat_classification=None,
        activation=activation_loss,
        laterality=laterality_loss,
        contrastive=contrastive_loss,
        lambda_contrastive=float(contrastive_weight),
        mi_items=int(mi_mask.sum().item()),
    )


def supervised_contrastive_loss(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    *,
    temperature: float,
) -> torch.Tensor:
    """Supervised contrastive loss with a zero-gradient-safe no-pair path."""

    if embeddings.ndim != 2 or embeddings.shape[0] != labels.numel():
        raise ValueError("embeddings and labels must contain the same batch rows")
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    if embeddings.shape[0] < 2:
        return embeddings.sum() * 0.0
    features = nn.functional.normalize(embeddings, dim=1)
    targets = labels.reshape(-1).to(device=features.device)
    logits = features @ features.transpose(0, 1) / float(temperature)
    identity = torch.eye(logits.shape[0], device=logits.device, dtype=torch.bool)
    positive = targets[:, None].eq(targets[None, :]) & ~identity
    valid = positive.sum(dim=1) > 0
    if not torch.any(valid):
        return embeddings.sum() * 0.0
    masked_logits = logits.masked_fill(identity, -torch.inf)
    log_probability = masked_logits - torch.logsumexp(masked_logits, dim=1, keepdim=True)
    positive_log_probability = torch.where(positive, log_probability, torch.zeros_like(log_probability))
    mean_positive = positive_log_probability.sum(dim=1) / positive.sum(dim=1).clamp_min(1)
    return -mean_positive[valid].mean()


def _validated_raw(raw: np.ndarray) -> np.ndarray:
    values = np.asarray(raw, dtype=np.float32)
    if values.ndim != 4 or values.shape[1] != 2:
        raise ValueError("raw must be events x 2 x channels x time")
    if not np.isfinite(values).all():
        raise ValueError("raw contains non-finite values")
    return values


def _required_tensor(output: dict[str, Any], key: str) -> torch.Tensor:
    value = output.get(key)
    if not isinstance(value, torch.Tensor):
        raise ValueError(f"model output is missing {key}")
    return value


def _detached(value: torch.Tensor | None) -> float | None:
    return float(value.detach().cpu()) if value is not None else None
