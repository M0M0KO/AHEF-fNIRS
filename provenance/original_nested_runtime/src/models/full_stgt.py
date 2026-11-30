"""Hemodynamic-aware dual-graph temporal Transformer for fNIRS windows."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

from src.models.deep_baselines import require_torch


GraphMode = Literal["none", "static", "dynamic", "static_dynamic"]
FusionMode = Literal["dual_gated", "concat"]
TemporalMode = Literal["hemodynamic", "ordinary"]


@dataclass(frozen=True)
class FullSTGTConfig:
    """Configuration for the M5 Full STGT candidate model."""

    n_channels: int
    n_classes: int
    d_model: int = 64
    n_heads: int = 4
    num_layers: int = 1
    dim_feedforward: int = 128
    dropout: float = 0.1
    graph_mode: GraphMode = "static_dynamic"
    fusion_mode: FusionMode = "dual_gated"
    temporal_mode: TemporalMode = "hemodynamic"
    temporal_kernels: tuple[int, ...] = (3, 7, 15)
    delay_samples: tuple[int, ...] = (0, 16, 32)
    dynamic_top_k: int = 6
    temporal_tokens: int = 12
    use_transformer: bool = True

    def __post_init__(self) -> None:
        if self.n_channels <= 1:
            raise ValueError("n_channels must be greater than one")
        if self.n_classes <= 1:
            raise ValueError("n_classes must be greater than one")
        if self.d_model <= 0:
            raise ValueError("d_model must be positive")
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if self.graph_mode not in {"none", "static", "dynamic", "static_dynamic"}:
            raise ValueError(f"unsupported graph_mode: {self.graph_mode}")
        if self.fusion_mode not in {"dual_gated", "concat"}:
            raise ValueError(f"unsupported fusion_mode: {self.fusion_mode}")
        if self.temporal_mode not in {"hemodynamic", "ordinary"}:
            raise ValueError(f"unsupported temporal_mode: {self.temporal_mode}")
        if self.dynamic_top_k <= 0:
            raise ValueError("dynamic_top_k must be positive")
        if self.temporal_tokens <= 1:
            raise ValueError("temporal_tokens must be greater than one")
        if not self.temporal_kernels:
            raise ValueError("temporal_kernels cannot be empty")
        if any(kernel <= 0 or kernel % 2 == 0 for kernel in self.temporal_kernels):
            raise ValueError("temporal_kernels must be positive odd integers")
        if not self.delay_samples:
            raise ValueError("delay_samples cannot be empty")
        if any(delay < 0 for delay in self.delay_samples):
            raise ValueError("delay_samples must be non-negative")

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["temporal_kernels"] = list(self.temporal_kernels)
        payload["delay_samples"] = list(self.delay_samples)
        return payload


def build_full_stgt(config: FullSTGTConfig, *, static_adjacency: Any | None = None) -> Any:
    """Build the Full STGT torch module lazily."""

    torch = require_torch()
    nn = torch.nn

    if config.graph_mode in {"static", "static_dynamic"} and static_adjacency is None:
        raise ValueError(f"graph_mode={config.graph_mode} requires static_adjacency")

    class DelayedTemporalEncoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            delays = config.delay_samples if config.temporal_mode == "hemodynamic" else (0,)
            kernels = config.temporal_kernels if config.temporal_mode == "hemodynamic" else (7,)
            self.delays = tuple(int(delay) for delay in delays)
            self.convs = nn.ModuleList(
                [
                    nn.Conv1d(
                        in_channels=len(self.delays),
                        out_channels=config.d_model,
                        kernel_size=kernel,
                        padding=kernel // 2,
                    )
                    for kernel in kernels
                ]
            )
            self.norm = nn.LayerNorm(config.d_model)
            self.dropout = nn.Dropout(config.dropout)

        def forward(self, x: Any) -> Any:
            batch, time_steps, channels = x.shape
            delayed = torch.stack([_shift_time(x, delay) for delay in self.delays], dim=2)
            delayed = delayed.permute(0, 3, 2, 1).reshape(batch * channels, len(self.delays), time_steps)
            encoded = 0
            for conv in self.convs:
                encoded = encoded + torch.nn.functional.gelu(conv(delayed))
            encoded = encoded / len(self.convs)
            token_count = min(config.temporal_tokens, time_steps)
            encoded = torch.nn.functional.adaptive_avg_pool1d(encoded, token_count)
            encoded = encoded.reshape(batch, channels, config.d_model, token_count)
            encoded = encoded.permute(0, 3, 1, 2)
            return self.dropout(self.norm(encoded))

    class DenseGraphBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.input_norm = nn.LayerNorm(config.d_model)
            self.linear = nn.Linear(config.d_model, config.d_model)
            self.output_norm = nn.LayerNorm(config.d_model)
            self.dropout = nn.Dropout(config.dropout)

        def forward(self, x: Any, adjacency: Any) -> Any:
            if x.ndim != 4:
                raise ValueError("DenseGraphBlock expects batch x time_tokens x channels x features")
            batch, tokens, channels, features = x.shape
            flat = x.reshape(batch * tokens, channels, features)
            norm_adj = _normalize_adjacency(adjacency, x.device, x.dtype)
            if norm_adj.ndim == 2:
                aggregated = torch.einsum("ij,bjd->bid", norm_adj, self.input_norm(flat))
            else:
                expanded_adj = norm_adj[:, None, :, :].expand(-1, tokens, -1, -1)
                expanded_adj = expanded_adj.reshape(batch * tokens, channels, channels)
                aggregated = torch.einsum("bij,bjd->bid", expanded_adj, self.input_norm(flat))
            updated = torch.nn.functional.gelu(self.linear(aggregated))
            output = self.output_norm(flat + self.dropout(updated))
            return output.reshape(batch, tokens, channels, features)

    class FullSTGT(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = config
            self.hbo_encoder = DelayedTemporalEncoder()
            self.hbr_encoder = DelayedTemporalEncoder()
            if config.fusion_mode == "dual_gated":
                self.fusion_gate = nn.Sequential(
                    nn.Linear(config.d_model * 2, config.d_model),
                    nn.GELU(),
                    nn.Linear(config.d_model, config.d_model),
                    nn.Sigmoid(),
                )
                self.concat_projection = None
            else:
                self.fusion_gate = None
                self.concat_projection = nn.Sequential(
                    nn.Linear(config.d_model * 2, config.d_model),
                    nn.GELU(),
                    nn.LayerNorm(config.d_model),
                )

            self.graph_block = DenseGraphBlock()
            if static_adjacency is not None:
                static_tensor = torch.as_tensor(static_adjacency, dtype=torch.float32)
                if static_tensor.shape != (config.n_channels, config.n_channels):
                    raise ValueError(
                        f"static_adjacency shape {tuple(static_tensor.shape)} does not match "
                        f"({config.n_channels}, {config.n_channels})"
                    )
                self.register_buffer("static_adjacency", static_tensor)
            else:
                self.static_adjacency = None

            self.channel_position = nn.Parameter(torch.zeros(1, 1, config.n_channels, config.d_model))
            self.temporal_position = nn.Parameter(torch.zeros(1, config.temporal_tokens, config.d_model))
            if config.use_transformer:
                encoder_layer = nn.TransformerEncoderLayer(
                    d_model=config.d_model,
                    nhead=config.n_heads,
                    dim_feedforward=config.dim_feedforward,
                    dropout=config.dropout,
                    activation="gelu",
                    batch_first=True,
                    norm_first=False,
                )
                self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=config.num_layers)
            else:
                self.transformer = nn.Identity()
            self.node_pool = nn.Linear(config.d_model, 1)
            self.time_pool = nn.Linear(config.d_model, 1)
            self.head = nn.Sequential(
                nn.LayerNorm(config.d_model),
                nn.Dropout(config.dropout),
                nn.Linear(config.d_model, config.n_classes),
            )
            self.edge_mask = None
            self.last_diagnostics: dict[str, Any] = {}
            nn.init.trunc_normal_(self.channel_position, std=0.02)
            nn.init.trunc_normal_(self.temporal_position, std=0.02)

        def set_edge_mask(self, edge_mask: Any) -> None:
            mask = torch.as_tensor(edge_mask, dtype=torch.float32)
            if mask.shape != (config.n_channels, config.n_channels):
                raise ValueError(
                    f"edge_mask shape {tuple(mask.shape)} does not match "
                    f"({config.n_channels}, {config.n_channels})"
                )
            self.edge_mask = mask

        def clear_edge_mask(self) -> None:
            self.edge_mask = None

        def forward(self, x: Any) -> Any:
            if x.ndim != 3:
                raise ValueError("FullSTGT expects input shaped batch x time x features")
            expected_features = config.n_channels * 2
            if x.shape[2] != expected_features:
                raise ValueError(f"expected {expected_features} features, got {x.shape[2]}")

            hbo = x[:, :, : config.n_channels]
            hbr = x[:, :, config.n_channels :]
            hbo_nodes = self.hbo_encoder(hbo)
            hbr_nodes = self.hbr_encoder(hbr)
            nodes, fusion_diag = self._fuse(hbo_nodes, hbr_nodes)

            adjacency = self._graph_adjacency(hbo, hbr)
            if adjacency is not None:
                adjacency = self._apply_edge_mask(adjacency)
                nodes = self.graph_block(nodes, adjacency)

            nodes = nodes + self.channel_position
            channel_weights = torch.softmax(self.node_pool(nodes).squeeze(-1), dim=2)
            temporal_tokens = torch.sum(nodes * channel_weights.unsqueeze(-1), dim=2)
            temporal_tokens = temporal_tokens + self.temporal_position[:, : temporal_tokens.shape[1], :]
            temporal_tokens = self.transformer(temporal_tokens)
            time_weights = torch.softmax(self.time_pool(temporal_tokens).squeeze(-1), dim=1)
            pooled = torch.sum(temporal_tokens * time_weights.unsqueeze(-1), dim=1)
            logits = self.head(pooled)

            diagnostics = {
                **fusion_diag,
                "node_attention_mean": channel_weights.detach().mean(dim=(0, 1)),
                "time_attention_mean": time_weights.detach().mean(dim=0),
            }
            if adjacency is not None:
                diagnostics["graph_edge_mean"] = adjacency.detach().mean()
                diagnostics["graph_edge_nonzero_fraction"] = (adjacency.detach() > 0).float().mean()
            self.last_diagnostics = diagnostics
            return logits

        def _fuse(self, hbo_nodes: Any, hbr_nodes: Any) -> tuple[Any, dict[str, Any]]:
            combined = torch.cat([hbo_nodes, hbr_nodes], dim=-1)
            if self.fusion_gate is not None:
                gate = self.fusion_gate(combined)
                fused = gate * hbo_nodes + (1.0 - gate) * hbr_nodes
                return fused, {
                    "fusion_gate_mean": gate.detach().mean(),
                    "fusion_gate_hbo_fraction": (gate.detach() > 0.5).float().mean(),
                }
            fused = self.concat_projection(combined)
            return fused, {}

        def _graph_adjacency(self, hbo: Any, hbr: Any) -> Any | None:
            if config.graph_mode == "none":
                return None
            static_adj = self.static_adjacency if config.graph_mode in {"static", "static_dynamic"} else None
            dynamic_adj = (
                _dynamic_adjacency(hbo, hbr, top_k=config.dynamic_top_k)
                if config.graph_mode in {"dynamic", "static_dynamic"}
                else None
            )
            if static_adj is not None and dynamic_adj is not None:
                return 0.5 * static_adj.unsqueeze(0) + 0.5 * dynamic_adj
            if dynamic_adj is not None:
                return dynamic_adj
            return static_adj

        def _apply_edge_mask(self, adjacency: Any) -> Any:
            if self.edge_mask is None:
                return adjacency
            mask = self.edge_mask.to(device=adjacency.device, dtype=adjacency.dtype).clamp(0.0, 1.0)
            if adjacency.ndim == 3:
                return adjacency * mask.unsqueeze(0)
            return adjacency * mask

    return FullSTGT()


def _shift_time(x: Any, delay: int) -> Any:
    if delay == 0:
        return x
    if delay >= x.shape[1]:
        return x[:, :1, :].expand(-1, x.shape[1], -1)
    pad = x[:, :1, :].expand(-1, delay, -1)
    return torch_cat([pad, x[:, :-delay, :]], dim=1)


def _dynamic_adjacency(hbo: Any, hbr: Any, *, top_k: int) -> Any:
    torch = require_torch()
    signal = 0.5 * (hbo - hbr)
    centered = signal - signal.mean(dim=1, keepdim=True)
    norm = torch.sqrt(torch.sum(centered * centered, dim=1, keepdim=True)).clamp_min(1e-6)
    normalized = centered / norm
    adjacency = torch.abs(torch.einsum("btc,btd->bcd", normalized, normalized))
    eye = torch.eye(adjacency.shape[-1], device=adjacency.device, dtype=adjacency.dtype).unsqueeze(0)
    adjacency = adjacency * (1.0 - eye)
    if top_k < adjacency.shape[-1] - 1:
        values, indices = torch.topk(adjacency, k=top_k, dim=-1)
        mask = torch.zeros_like(adjacency)
        mask.scatter_(-1, indices, values)
        adjacency = torch.maximum(mask, mask.transpose(1, 2))
    else:
        adjacency = torch.maximum(adjacency, adjacency.transpose(1, 2))
    return adjacency


def _normalize_adjacency(adjacency: Any, device: Any, dtype: Any) -> Any:
    torch = require_torch()
    adj = torch.as_tensor(adjacency, device=device, dtype=dtype).clamp_min(0.0)
    n_nodes = adj.shape[-1]
    eye = torch.eye(n_nodes, device=device, dtype=dtype)
    if adj.ndim == 3:
        adj = adj + eye.unsqueeze(0)
    else:
        adj = adj + eye
    degree = adj.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    return adj / degree


def torch_cat(items: list[Any], *, dim: int) -> Any:
    torch = require_torch()
    return torch.cat(items, dim=dim)
