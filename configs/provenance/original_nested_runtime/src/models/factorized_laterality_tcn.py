"""Dual-chromophore TCN with explicit motor-activation and laterality heads."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from src.models.hemodynamic_basis_tcn import (
    ChromophoreTemporalStem,
    MultiScaleTemporalResidualBlock,
)


FACTORIZED_LATERALITY_MODELS = (
    "flat_multiscale_tcn",
    "factorized_laterality_tcn_no_contrastive",
    "factorized_laterality_tcn",
)
TASK_MODES = ("activation_and_laterality", "laterality_only")


@dataclass(frozen=True)
class FactorizedLateralityTCNConfig:
    n_channels: int
    n_classes: int
    task_mode: str
    time_steps: int = 30
    stem_dim: int = 32
    hidden_dim: int = 64
    temporal_blocks: int = 2
    kernel_sizes: tuple[int, ...] = (3, 7, 15)
    dilations: tuple[int, ...] = (1, 2)
    projection_dim: int = 32
    dropout: float = 0.1
    model_key: str = "factorized_laterality_tcn"
    lambda_contrastive: float = 0.1
    contrastive_temperature: float = 0.1
    maximum_total_parameters: int = 500_000

    def __post_init__(self) -> None:
        if self.n_channels < 1 or self.time_steps < 2:
            raise ValueError("n_channels and time_steps must be positive")
        if self.task_mode not in TASK_MODES:
            raise ValueError(f"task_mode must be one of {TASK_MODES}")
        expected_classes = 3 if self.task_mode == "activation_and_laterality" else 2
        if self.n_classes != expected_classes:
            raise ValueError(
                f"{self.task_mode} requires {expected_classes} classes, got {self.n_classes}"
            )
        if self.stem_dim < 1 or self.hidden_dim < 4 or self.projection_dim < 2:
            raise ValueError("model dimensions are too small")
        if self.temporal_blocks < 1 or len(self.dilations) != self.temporal_blocks:
            raise ValueError("dilations must contain one value per temporal block")
        if not self.kernel_sizes or any(value < 1 or value % 2 == 0 for value in self.kernel_sizes):
            raise ValueError("kernel_sizes must contain positive odd values")
        if any(value < 1 for value in self.dilations):
            raise ValueError("dilations must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must lie in [0, 1)")
        if self.model_key not in FACTORIZED_LATERALITY_MODELS:
            raise ValueError(f"unsupported model_key: {self.model_key}")
        if self.lambda_contrastive < 0.0 or self.contrastive_temperature <= 0.0:
            raise ValueError("contrastive settings must be non-negative with positive temperature")
        if self.maximum_total_parameters < 1:
            raise ValueError("maximum_total_parameters must be positive")

    @property
    def uses_factorized_head(self) -> bool:
        return self.model_key != "flat_multiscale_tcn"

    @property
    def uses_contrastive_loss(self) -> bool:
        return self.model_key == "factorized_laterality_tcn"

    @property
    def active_contrastive_weight(self) -> float:
        return float(self.lambda_contrastive if self.uses_contrastive_loss else 0.0)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["kernel_sizes"] = list(self.kernel_sizes)
        payload["dilations"] = list(self.dilations)
        payload["uses_factorized_head"] = self.uses_factorized_head
        payload["uses_contrastive_loss"] = self.uses_contrastive_loss
        payload["active_contrastive_weight"] = self.active_contrastive_weight
        return payload


class FactorizedLateralityTCN(nn.Module):
    """Shared temporal encoder with flat and factorized output contracts."""

    def __init__(self, config: FactorizedLateralityTCNConfig) -> None:
        super().__init__()
        self.config = config
        self.hbo_stem = ChromophoreTemporalStem(config.n_channels, config.stem_dim)
        self.hbr_stem = ChromophoreTemporalStem(config.n_channels, config.stem_dim)
        self.chromophore_fusion = nn.Sequential(
            nn.Conv1d(2 * config.stem_dim, config.hidden_dim, kernel_size=1),
            nn.GELU(),
        )
        self.temporal_blocks = nn.ModuleList(
            [
                MultiScaleTemporalResidualBlock(
                    config.hidden_dim,
                    kernel_sizes=config.kernel_sizes,
                    dilation=dilation,
                    dropout=config.dropout,
                )
                for dilation in config.dilations
            ]
        )
        self.event_normalization = nn.LayerNorm(config.hidden_dim)
        self.flat_classification_head = nn.Linear(config.hidden_dim, config.n_classes)
        self.activation_head = nn.Linear(config.hidden_dim, 2)
        self.laterality_head = nn.Linear(config.hidden_dim, 2)
        self.contrastive_projection = nn.Sequential(
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.GELU(),
            nn.Linear(config.hidden_dim, config.projection_dim),
        )
        audit = self.audit()
        if audit["total_parameters"] > config.maximum_total_parameters:
            raise ValueError(
                "model exceeds parameter ceiling: "
                f"{audit['total_parameters']} > {config.maximum_total_parameters}"
            )
        if audit["forbidden_parameter_names"]:
            raise ValueError(
                "model contains forbidden parameters: "
                f"{audit['forbidden_parameter_names']}"
            )

    def encode(self, raw: torch.Tensor) -> torch.Tensor:
        self._validate_raw(raw)
        hbo = self.hbo_stem(raw[:, 0])
        hbr = self.hbr_stem(raw[:, 1])
        hidden = self.chromophore_fusion(torch.cat([hbo, hbr], dim=1))
        for block in self.temporal_blocks:
            hidden = block(hidden)
        return self.event_normalization(hidden.mean(dim=-1))

    def forward(self, raw: torch.Tensor) -> dict[str, Any]:
        embedding = self.encode(raw)
        flat_logits = self.flat_classification_head(embedding)
        activation_logits = self.activation_head(embedding)
        laterality_logits = self.laterality_head(embedding)
        projection = F.normalize(self.contrastive_projection(embedding), dim=1)
        if self.config.uses_factorized_head:
            probabilities = self._factorized_probabilities(
                activation_logits=activation_logits,
                laterality_logits=laterality_logits,
            )
        else:
            probabilities = torch.softmax(flat_logits, dim=1)
        return {
            "probabilities": probabilities,
            "flat_logits": flat_logits,
            "activation_logits": activation_logits,
            "laterality_logits": laterality_logits,
            "event_embedding": embedding,
            "contrastive_embedding": projection,
            "model_key": self.config.model_key,
            "task_mode": self.config.task_mode,
        }

    def audit(self) -> dict[str, Any]:
        named = list(self.named_parameters())
        forbidden_tokens = ("gate", "adapter", "patient_embedding", "target_calibration")
        forbidden = [
            name for name, _ in named if any(token in name.lower() for token in forbidden_tokens)
        ]
        return {
            "model_key": self.config.model_key,
            "total_parameters": int(sum(parameter.numel() for _, parameter in named)),
            "trainable_parameters": int(
                sum(parameter.numel() for _, parameter in named if parameter.requires_grad)
            ),
            "forbidden_parameter_names": forbidden,
            "config": self.config.to_dict(),
        }

    def _factorized_probabilities(
        self,
        *,
        activation_logits: torch.Tensor,
        laterality_logits: torch.Tensor,
    ) -> torch.Tensor:
        laterality = torch.softmax(laterality_logits, dim=1)
        if self.config.task_mode == "laterality_only":
            return laterality
        activation = torch.softmax(activation_logits, dim=1)
        return torch.stack(
            [
                activation[:, 0],
                activation[:, 1] * laterality[:, 0],
                activation[:, 1] * laterality[:, 1],
            ],
            dim=1,
        )

    def _validate_raw(self, raw: torch.Tensor) -> None:
        expected = (2, self.config.n_channels, self.config.time_steps)
        if raw.ndim != 4 or tuple(raw.shape[1:]) != expected:
            raise ValueError(
                "raw must be batch x 2 x n_channels x time_steps; "
                f"expected trailing shape={expected} observed={tuple(raw.shape)}"
            )
        if not torch.is_floating_point(raw):
            raise ValueError("raw input must be floating point")


def build_factorized_laterality_tcn(
    config: FactorizedLateralityTCNConfig,
) -> FactorizedLateralityTCN:
    return FactorizedLateralityTCN(config)
