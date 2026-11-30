"""Low-capacity dual-chromophore TCN with optional HRF/FIR supervision."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import nn


BASIS_SUPERVISED_TCN_MODELS = (
    "ordinary_multiscale_tcn",
    "basis_supervised_tcn",
    "time_permuted_basis_supervision",
)


@dataclass(frozen=True)
class BasisSupervisedTCNConfig:
    n_channels: int
    n_classes: int
    time_steps: int = 30
    basis_blocks: int = 8
    stem_dim: int = 32
    hidden_dim: int = 64
    temporal_blocks: int = 2
    kernel_sizes: tuple[int, ...] = (3, 7, 15)
    dilations: tuple[int, ...] = (1, 2)
    dropout: float = 0.1
    model_key: str = "basis_supervised_tcn"
    lambda_basis: float = 0.2
    maximum_total_parameters: int = 500_000

    def __post_init__(self) -> None:
        if self.n_channels < 1:
            raise ValueError("n_channels must be positive")
        if self.n_classes < 2:
            raise ValueError("n_classes must exceed one")
        if self.time_steps < 2 or self.basis_blocks < 1:
            raise ValueError("time_steps and basis_blocks must be positive")
        if self.stem_dim < 1 or self.hidden_dim < 4:
            raise ValueError("stem_dim and hidden_dim are too small")
        if self.temporal_blocks < 1 or len(self.dilations) != self.temporal_blocks:
            raise ValueError("dilations must contain one value per temporal block")
        if not self.kernel_sizes or any(value < 1 or value % 2 == 0 for value in self.kernel_sizes):
            raise ValueError("kernel_sizes must contain positive odd values")
        if any(value < 1 for value in self.dilations):
            raise ValueError("dilations must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must lie in [0, 1)")
        if self.model_key not in BASIS_SUPERVISED_TCN_MODELS:
            raise ValueError(f"unsupported model_key: {self.model_key}")
        if self.lambda_basis < 0.0:
            raise ValueError("lambda_basis cannot be negative")
        if self.maximum_total_parameters < 1:
            raise ValueError("maximum_total_parameters must be positive")

    @property
    def uses_basis_supervision(self) -> bool:
        return self.model_key != "ordinary_multiscale_tcn"

    @property
    def basis_loss_weight(self) -> float:
        return float(self.lambda_basis if self.uses_basis_supervision else 0.0)

    @property
    def uses_time_permuted_targets(self) -> bool:
        return self.model_key == "time_permuted_basis_supervision"

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["kernel_sizes"] = list(self.kernel_sizes)
        payload["dilations"] = list(self.dilations)
        payload["uses_basis_supervision"] = self.uses_basis_supervision
        payload["basis_loss_weight"] = self.basis_loss_weight
        payload["uses_time_permuted_targets"] = self.uses_time_permuted_targets
        return payload


class ChromophoreTemporalStem(nn.Module):
    """Keep HbO and HbR separate while filtering and mixing channels."""

    def __init__(self, n_channels: int, stem_dim: int) -> None:
        super().__init__()
        self.depthwise = nn.Conv1d(
            n_channels,
            n_channels,
            kernel_size=3,
            padding=1,
            groups=n_channels,
            bias=False,
        )
        self.pointwise = nn.Conv1d(n_channels, stem_dim, kernel_size=1)
        self.normalization = nn.LayerNorm(stem_dim)
        self.activation = nn.GELU()

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        hidden = self.pointwise(self.depthwise(values))
        hidden = self.normalization(hidden.transpose(1, 2)).transpose(1, 2)
        return self.activation(hidden)


class MultiScaleTemporalResidualBlock(nn.Module):
    """Adapter-free multiscale depthwise temporal residual block."""

    def __init__(
        self,
        hidden_dim: int,
        *,
        kernel_sizes: tuple[int, ...],
        dilation: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.pre_normalization = nn.LayerNorm(hidden_dim)
        self.branches = nn.ModuleList(
            [
                nn.Conv1d(
                    hidden_dim,
                    hidden_dim,
                    kernel_size=kernel,
                    dilation=dilation,
                    padding=dilation * (kernel - 1) // 2,
                    groups=hidden_dim,
                    bias=False,
                )
                for kernel in kernel_sizes
            ]
        )
        self.pointwise = nn.Conv1d(hidden_dim * len(kernel_sizes), hidden_dim, kernel_size=1)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        normalized = self.pre_normalization(hidden.transpose(1, 2)).transpose(1, 2)
        multiscale = torch.cat([branch(normalized) for branch in self.branches], dim=1)
        temporal = self.dropout(self.activation(self.pointwise(multiscale)))
        return hidden + temporal


class HemodynamicBasisSupervisedTCN(nn.Module):
    """Parameter-matched backbone used by all three multiscale TCN mechanism models."""

    def __init__(self, config: BasisSupervisedTCNConfig) -> None:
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
        self.classification_head = nn.Linear(config.hidden_dim, config.n_classes)
        self.basis_reconstruction_head = nn.Linear(
            config.hidden_dim,
            2 * config.n_channels * config.basis_blocks,
        )
        audit = self.audit()
        if audit["total_parameters"] > config.maximum_total_parameters:
            raise ValueError(
                "model exceeds parameter ceiling: "
                f"{audit['total_parameters']} > {config.maximum_total_parameters}"
            )
        if audit["forbidden_parameter_names"]:
            raise ValueError(
                "model contains forbidden AHEF adaptation parameters: "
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
        logits = self.classification_head(embedding)
        basis = self.basis_reconstruction_head(embedding).reshape(
            raw.shape[0],
            2,
            self.config.n_channels,
            self.config.basis_blocks,
        )
        return {
            "logits": logits,
            "probabilities": torch.softmax(logits, dim=1),
            "event_embedding": embedding,
            "basis_reconstruction": basis,
            "model_key": self.config.model_key,
            "basis_supervision_enabled": self.config.uses_basis_supervision,
            "basis_loss_weight": self.config.basis_loss_weight,
        }

    def audit(self) -> dict[str, Any]:
        named = list(self.named_parameters())
        forbidden_tokens = ("gate", "adapter", "patient_embedding")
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

    def _validate_raw(self, raw: torch.Tensor) -> None:
        expected = (2, self.config.n_channels, self.config.time_steps)
        if raw.ndim != 4 or tuple(raw.shape[1:]) != expected:
            raise ValueError(
                "raw must be batch x 2 x n_channels x time_steps; "
                f"expected trailing shape={expected} observed={tuple(raw.shape)}"
            )
        if not torch.is_floating_point(raw):
            raise ValueError("raw input must be floating point")


def build_basis_supervised_tcn(config: BasisSupervisedTCNConfig) -> HemodynamicBasisSupervisedTCN:
    return HemodynamicBasisSupervisedTCN(config)
