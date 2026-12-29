"""Simple spatio-temporal Transformer baseline for raw fNIRS windows.

This module is intentionally conservative: it models each HbO/HbR window as a
time sequence with projected channel features, but it does not claim graph
reasoning. Full graph/HbO-HbR innovation belongs in M5.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from src.models.deep_baselines import require_torch


@dataclass(frozen=True)
class SimpleSTGTConfig:
    """Configuration for the M4 SimpleSTGT baseline."""

    n_features: int
    n_classes: int
    d_model: int = 64
    n_heads: int = 4
    num_layers: int = 2
    dim_feedforward: int = 128
    dropout: float = 0.1
    conv_kernel_size: int = 7
    max_time_steps: int = 512
    pooling: str = "attention"

    def __post_init__(self) -> None:
        if self.n_features <= 0:
            raise ValueError("n_features must be positive")
        if self.n_classes <= 1:
            raise ValueError("n_classes must be greater than one")
        if self.d_model <= 0:
            raise ValueError("d_model must be positive")
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if self.num_layers <= 0:
            raise ValueError("num_layers must be positive")
        if self.conv_kernel_size <= 0 or self.conv_kernel_size % 2 == 0:
            raise ValueError("conv_kernel_size must be a positive odd integer")
        if self.max_time_steps <= 0:
            raise ValueError("max_time_steps must be positive")
        if self.pooling not in {"attention", "mean"}:
            raise ValueError("pooling must be 'attention' or 'mean'")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_simple_stgt(config: SimpleSTGTConfig) -> Any:
    """Build the SimpleSTGT torch module lazily."""

    torch = require_torch()
    nn = torch.nn

    class SimpleSTGT(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = config
            self.input_norm = nn.LayerNorm(config.n_features)
            self.input_projection = nn.Linear(config.n_features, config.d_model)
            self.temporal_conv = nn.Conv1d(
                config.d_model,
                config.d_model,
                kernel_size=config.conv_kernel_size,
                padding=config.conv_kernel_size // 2,
            )
            self.temporal_norm = nn.LayerNorm(config.d_model)
            self.activation = nn.GELU()
            self.dropout = nn.Dropout(config.dropout)
            self.position_embedding = nn.Parameter(torch.zeros(1, config.max_time_steps, config.d_model))

            encoder_layer = nn.TransformerEncoderLayer(
                d_model=config.d_model,
                nhead=config.n_heads,
                dim_feedforward=config.dim_feedforward,
                dropout=config.dropout,
                activation="gelu",
                batch_first=True,
                norm_first=False,
            )
            self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=config.num_layers)
            if config.pooling == "attention":
                self.pool_score = nn.Linear(config.d_model, 1)
            else:
                self.pool_score = None
            self.head = nn.Sequential(
                nn.LayerNorm(config.d_model),
                nn.Dropout(config.dropout),
                nn.Linear(config.d_model, config.n_classes),
            )
            self.reset_parameters()

        def reset_parameters(self) -> None:
            nn.init.trunc_normal_(self.position_embedding, std=0.02)

        def forward(self, x: Any) -> Any:
            if x.ndim != 3:
                raise ValueError("SimpleSTGT expects input shaped batch x time x features")
            if x.shape[1] > config.max_time_steps:
                raise ValueError(
                    f"sequence length {x.shape[1]} exceeds max_time_steps={config.max_time_steps}"
                )

            z = self.input_projection(self.input_norm(x))
            residual = z
            z = self.temporal_conv(z.transpose(1, 2)).transpose(1, 2)
            z = self.temporal_norm(self.activation(z) + residual)
            z = self.dropout(z + self.position_embedding[:, : z.shape[1], :])
            z = self.encoder(z)

            if self.pool_score is None:
                pooled = z.mean(dim=1)
            else:
                weights = torch.softmax(self.pool_score(z).squeeze(-1), dim=1)
                pooled = torch.sum(z * weights.unsqueeze(-1), dim=1)
            return self.head(pooled)

    return SimpleSTGT()
