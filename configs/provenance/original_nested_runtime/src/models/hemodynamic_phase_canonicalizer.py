"""HRF-guided phase canonicalization for source-only cross-patient decoding."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import numpy as np
import torch
from torch import nn

from src.data.hemodynamic_events import canonical_hrf
from src.models.hemodynamic_basis_tcn import (
    ChromophoreTemporalStem,
    MultiScaleTemporalResidualBlock,
)


PHASE_CANONICALIZATION_MODELS = (
    "ordinary_encoder",
    "phase_canonicalization_only",
    "generic_cross_patient_alignment_without_hrf",
    "time_permuted_hrf_canonicalization",
    "full_phase_canonicalized_cross_patient_encoder",
)


@dataclass(frozen=True)
class PhaseCanonicalizationConfig:
    n_channels: int
    n_classes: int
    time_steps: int = 30
    sampling_rate_hz: float = 2.0
    hrf_delays_s: tuple[float, ...] = (0.0, 2.0, 4.0)
    reference_delay_s: float = 2.0
    fir_edges_s: tuple[float, ...] = (0.0, 3.0, 6.0, 9.0, 12.0, 15.0)
    lag_temperature: float = 0.10
    shift_bounds_samples: tuple[float, float] = (-4.0, 4.0)
    low_amplitude_l2_threshold: float = 1e-12
    stem_dim: int = 32
    hidden_dim: int = 64
    token_projection_dim: int = 32
    temporal_blocks: int = 2
    kernel_sizes: tuple[int, ...] = (3, 7, 15)
    dilations: tuple[int, ...] = (1, 2)
    dropout: float = 0.1
    model_key: str = "full_phase_canonicalized_cross_patient_encoder"
    consistency_temperature: float = 0.20
    consistency_weight: float = 0.10
    time_permutation_seed: int = 2024
    maximum_total_parameters: int = 500_000

    def __post_init__(self) -> None:
        if self.n_channels < 1 or self.n_classes < 2:
            raise ValueError("n_channels must be positive and n_classes must exceed one")
        if self.time_steps < 3 or self.sampling_rate_hz <= 0.0:
            raise ValueError("time_steps and sampling_rate_hz must be positive")
        if len(self.hrf_delays_s) != 3 or tuple(sorted(self.hrf_delays_s)) != self.hrf_delays_s:
            raise ValueError("hrf_delays_s must contain three ordered delays")
        if self.reference_delay_s not in self.hrf_delays_s:
            raise ValueError("reference_delay_s must be one frozen HRF delay")
        if len(self.fir_edges_s) != 6:
            raise ValueError("fir_edges_s must define five frozen blocks")
        if any(right <= left for left, right in zip(self.fir_edges_s, self.fir_edges_s[1:])):
            raise ValueError("fir_edges_s must be strictly increasing")
        duration_s = self.time_steps / self.sampling_rate_hz
        if self.fir_edges_s[0] != 0.0 or self.fir_edges_s[-1] > duration_s:
            raise ValueError("FIR edges must lie inside the event response interval")
        if self.lag_temperature <= 0.0 or self.consistency_temperature <= 0.0:
            raise ValueError("temperatures must be positive")
        if self.shift_bounds_samples[0] >= self.shift_bounds_samples[1]:
            raise ValueError("shift bounds must be ordered")
        if self.low_amplitude_l2_threshold <= 0.0:
            raise ValueError("low-amplitude threshold must be positive")
        if self.stem_dim < 1 or self.hidden_dim < 4 or self.token_projection_dim < 2:
            raise ValueError("model dimensions are too small")
        if self.temporal_blocks < 1 or len(self.dilations) != self.temporal_blocks:
            raise ValueError("dilations must contain one value per temporal block")
        if not self.kernel_sizes or any(value < 1 or value % 2 == 0 for value in self.kernel_sizes):
            raise ValueError("kernel sizes must be positive odd values")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must lie in [0, 1)")
        if self.model_key not in PHASE_CANONICALIZATION_MODELS:
            raise ValueError(f"unsupported model_key: {self.model_key}")
        if self.consistency_weight < 0.0:
            raise ValueError("consistency_weight cannot be negative")

    @property
    def uses_phase_canonicalization(self) -> bool:
        return self.model_key in {
            "phase_canonicalization_only",
            "time_permuted_hrf_canonicalization",
            "full_phase_canonicalized_cross_patient_encoder",
        }

    @property
    def uses_cross_patient_consistency(self) -> bool:
        return self.model_key in {
            "generic_cross_patient_alignment_without_hrf",
            "time_permuted_hrf_canonicalization",
            "full_phase_canonicalized_cross_patient_encoder",
        }

    @property
    def uses_time_permuted_hrf(self) -> bool:
        return self.model_key == "time_permuted_hrf_canonicalization"

    @property
    def consistency_loss_weight(self) -> float:
        return float(self.consistency_weight if self.uses_cross_patient_consistency else 0.0)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        for field in ("hrf_delays_s", "fir_edges_s", "kernel_sizes", "dilations"):
            payload[field] = list(payload[field])
        payload["shift_bounds_samples"] = list(self.shift_bounds_samples)
        payload["uses_phase_canonicalization"] = self.uses_phase_canonicalization
        payload["uses_cross_patient_consistency"] = self.uses_cross_patient_consistency
        payload["uses_time_permuted_hrf"] = self.uses_time_permuted_hrf
        payload["consistency_loss_weight"] = self.consistency_loss_weight
        return payload


def fixed_hrf_template_bank(
    *,
    time_steps: int,
    sampling_rate_hz: float,
    delays_s: tuple[float, ...],
) -> torch.Tensor:
    """Return centered unit-norm double-gamma templates."""

    times = np.arange(time_steps, dtype=np.float64) / float(sampling_rate_hz)
    rows = []
    for delay in delays_s:
        template = canonical_hrf(times, delay_s=float(delay)).astype(np.float64)
        template -= template.mean()
        norm = float(np.linalg.norm(template))
        if norm <= 1e-12:
            raise ValueError(f"degenerate HRF template for delay={delay}")
        rows.append((template / norm).astype(np.float32))
    return torch.from_numpy(np.stack(rows))


def fixed_fir_weight_bank(
    *,
    time_steps: int,
    sampling_rate_hz: float,
    edges_s: tuple[float, ...],
) -> torch.Tensor:
    """Return five mean-pooling rows aligned to the frozen FIR intervals."""

    times = np.arange(time_steps, dtype=np.float64) / float(sampling_rate_hz)
    rows = []
    for left, right in zip(edges_s, edges_s[1:]):
        mask = (times >= float(left)) & (times < float(right))
        if not np.any(mask):
            raise ValueError(f"FIR interval [{left}, {right}) has no model samples")
        row = mask.astype(np.float32)
        row /= float(row.sum())
        rows.append(row)
    return torch.from_numpy(np.stack(rows))


def deterministic_nonidentity_time_permutation(time_steps: int, *, seed: int) -> torch.Tensor:
    if time_steps < 2:
        raise ValueError("time_steps must exceed one")
    rng = np.random.default_rng(seed)
    reference = np.arange(time_steps, dtype=np.int64)
    permutation = rng.permutation(time_steps)
    if np.array_equal(permutation, reference):
        permutation = np.roll(permutation, 1)
    return torch.from_numpy(permutation.astype(np.int64))


def piecewise_linear_shift(tokens: torch.Tensor, shifts_samples: torch.Tensor) -> torch.Tensor:
    """Shift `batch x hidden x time` tokens with differentiable linear weights."""

    if tokens.ndim != 3:
        raise ValueError("tokens must be batch x hidden x time")
    if shifts_samples.shape != (tokens.shape[0],):
        raise ValueError("shifts_samples must contain one value per batch item")
    batch, hidden, time_steps = tokens.shape
    positions = torch.arange(time_steps, device=tokens.device, dtype=shifts_samples.dtype)
    source = positions.unsqueeze(0) - shifts_samples.unsqueeze(1)
    lower = torch.floor(source)
    upper = lower + 1.0
    upper_weight = source - lower
    lower_weight = 1.0 - upper_weight

    lower_valid = (lower >= 0.0) & (lower <= float(time_steps - 1))
    upper_valid = (upper >= 0.0) & (upper <= float(time_steps - 1))
    lower_index = lower.clamp(0.0, float(time_steps - 1)).long()
    upper_index = upper.clamp(0.0, float(time_steps - 1)).long()
    lower_values = tokens.gather(2, lower_index[:, None, :].expand(batch, hidden, time_steps))
    upper_values = tokens.gather(2, upper_index[:, None, :].expand(batch, hidden, time_steps))
    lower_term = lower_values * (lower_weight * lower_valid).to(tokens.dtype)[:, None, :]
    upper_term = upper_values * (upper_weight * upper_valid).to(tokens.dtype)[:, None, :]
    return lower_term + upper_term


class FixedHRFPhaseCanonicalizer(nn.Module):
    """Estimate a bounded HRF lag without trainable patient-specific parameters."""

    def __init__(self, config: PhaseCanonicalizationConfig) -> None:
        super().__init__()
        self.config = config
        templates = fixed_hrf_template_bank(
            time_steps=config.time_steps,
            sampling_rate_hz=config.sampling_rate_hz,
            delays_s=config.hrf_delays_s,
        )
        permutation = deterministic_nonidentity_time_permutation(
            config.time_steps,
            seed=config.time_permutation_seed,
        )
        self.register_buffer("hrf_templates", templates)
        self.register_buffer("permuted_hrf_templates", templates[:, permutation])
        self.register_buffer("time_permutation", permutation)
        self.register_buffer(
            "lag_samples",
            torch.tensor(config.hrf_delays_s, dtype=torch.float32) * config.sampling_rate_hz,
        )
        self.reference_index = config.hrf_delays_s.index(config.reference_delay_s)

    def forward(self, raw: torch.Tensor, *, use_permuted_templates: bool = False) -> dict[str, torch.Tensor]:
        if raw.ndim != 4 or raw.shape[1] != 2 or raw.shape[-1] != self.config.time_steps:
            raise ValueError("raw must be batch x 2 x channels x configured time_steps")
        if not torch.is_floating_point(raw) or not torch.isfinite(raw).all():
            raise ValueError("raw must contain finite floating-point values")
        working = raw.float()
        hbo_response = working[:, 0].mean(dim=1)
        inverted_hbr_response = -working[:, 1].mean(dim=1)
        combined = 0.5 * (hbo_response + inverted_hbr_response)
        normalized, amplitude = self._normalize_response(combined)
        normalized_hbo, _ = self._normalize_response(hbo_response)
        normalized_hbr, _ = self._normalize_response(inverted_hbr_response)
        templates = self.permuted_hrf_templates if use_permuted_templates else self.hrf_templates
        similarities = normalized @ templates.transpose(0, 1)
        probabilities = torch.softmax(similarities / self.config.lag_temperature, dim=1)
        low_amplitude = amplitude <= self.config.low_amplitude_l2_threshold
        fallback = torch.zeros_like(probabilities)
        fallback[:, self.reference_index] = 1.0
        probabilities = torch.where(low_amplitude[:, None], fallback, probabilities)
        lag_samples = self.lag_samples.to(probabilities)
        expected_lag = probabilities @ lag_samples
        reference = float(self.config.reference_delay_s * self.config.sampling_rate_hz)
        shifts = (reference - expected_lag).clamp(*self.config.shift_bounds_samples)
        shifts = torch.where(low_amplitude, torch.zeros_like(shifts), shifts)
        return {
            "lag_similarities": similarities,
            "lag_probabilities": probabilities,
            "expected_lag_samples": expected_lag,
            "applied_shift_samples": shifts,
            "low_amplitude_mask": low_amplitude,
            "response_l2_amplitude": amplitude,
            "hbo_lag_similarities": normalized_hbo @ templates.transpose(0, 1),
            "hbr_lag_similarities": normalized_hbr @ templates.transpose(0, 1),
        }

    def shift(self, temporal_tokens: torch.Tensor, shifts_samples: torch.Tensor) -> torch.Tensor:
        bounded = shifts_samples.clamp(*self.config.shift_bounds_samples)
        return piecewise_linear_shift(temporal_tokens, bounded)

    @staticmethod
    def _normalize_response(response: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        centered = response - response.mean(dim=1, keepdim=True)
        amplitude = torch.linalg.vector_norm(centered, dim=1)
        normalized = centered / amplitude.clamp_min(1e-12)[:, None]
        return normalized, amplitude


class HemodynamicPhaseCanonicalizedEncoder(nn.Module):
    """Parameter-matched V10 encoder shared by all mechanism controls."""

    def __init__(self, config: PhaseCanonicalizationConfig) -> None:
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
        self.phase_canonicalizer = FixedHRFPhaseCanonicalizer(config)
        hrf_pool = self.phase_canonicalizer.hrf_templates.clone()
        hrf_pool /= hrf_pool.abs().sum(dim=1, keepdim=True).clamp_min(1e-12)
        fir_pool = fixed_fir_weight_bank(
            time_steps=config.time_steps,
            sampling_rate_hz=config.sampling_rate_hz,
            edges_s=config.fir_edges_s,
        )
        self.register_buffer("physiology_pooling_bank", torch.cat([hrf_pool, fir_pool], dim=0))
        self.token_projection = nn.Sequential(
            nn.Linear(config.hidden_dim, config.token_projection_dim),
            nn.LayerNorm(config.token_projection_dim),
            nn.GELU(),
        )
        self.attention_query = nn.Parameter(torch.zeros(config.token_projection_dim))
        self.event_normalization = nn.LayerNorm(config.token_projection_dim)
        self.classification_head = nn.Linear(config.token_projection_dim, config.n_classes)
        audit = self.audit()
        if audit["total_parameters"] > config.maximum_total_parameters:
            raise ValueError(
                "model exceeds parameter ceiling: "
                f"{audit['total_parameters']} > {config.maximum_total_parameters}"
            )
        if audit["forbidden_parameter_names"]:
            raise ValueError(f"model contains forbidden parameters: {audit['forbidden_parameter_names']}")

    def encode_temporal(self, raw: torch.Tensor) -> torch.Tensor:
        self._validate_raw(raw)
        hbo = self.hbo_stem(raw[:, 0])
        hbr = self.hbr_stem(raw[:, 1])
        hidden = self.chromophore_fusion(torch.cat([hbo, hbr], dim=1))
        for block in self.temporal_blocks:
            hidden = block(hidden)
        return hidden

    def forward(self, raw: torch.Tensor) -> dict[str, Any]:
        temporal_before = self.encode_temporal(raw)
        phase = self.phase_canonicalizer(
            raw,
            use_permuted_templates=self.config.uses_time_permuted_hrf,
        )
        if self.config.uses_phase_canonicalization:
            applied_shift = phase["applied_shift_samples"]
        else:
            applied_shift = torch.zeros_like(phase["applied_shift_samples"])
        temporal_after = self.phase_canonicalizer.shift(temporal_before, applied_shift)
        physiology_tokens = torch.einsum(
            "bht,kt->bkh",
            temporal_after,
            self.physiology_pooling_bank.to(temporal_after),
        )
        projected_tokens = self.token_projection(physiology_tokens)
        attention_logits = torch.einsum("bkd,d->bk", projected_tokens, self.attention_query)
        attention_logits = attention_logits / math.sqrt(float(self.config.token_projection_dim))
        attention = torch.softmax(attention_logits, dim=1)
        embedding = self.event_normalization(
            torch.einsum("bk,bkd->bd", attention, projected_tokens)
        )
        logits = self.classification_head(embedding)
        return {
            "logits": logits,
            "probabilities": torch.softmax(logits, dim=1),
            "event_embedding": embedding,
            "temporal_tokens_before": temporal_before,
            "temporal_tokens_after": temporal_after,
            "physiology_tokens": projected_tokens,
            "physiology_attention": attention,
            "model_key": self.config.model_key,
            "phase_canonicalization_enabled": self.config.uses_phase_canonicalization,
            "cross_patient_consistency_enabled": self.config.uses_cross_patient_consistency,
            "consistency_loss_weight": self.config.consistency_loss_weight,
            **phase,
            "applied_shift_samples": applied_shift,
        }

    def audit(self) -> dict[str, Any]:
        named = list(self.named_parameters())
        forbidden_tokens = ("gate", "adapter", "patient_embedding", "basis_reconstruction")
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
            "forward_contract": ["raw"],
            "phase_templates_trainable": False,
            "physiology_token_count": int(self.physiology_pooling_bank.shape[0]),
            "config": self.config.to_dict(),
        }

    def _validate_raw(self, raw: torch.Tensor) -> None:
        expected = (2, self.config.n_channels, self.config.time_steps)
        if raw.ndim != 4 or tuple(raw.shape[1:]) != expected:
            raise ValueError(
                "raw must be batch x 2 x n_channels x time_steps; "
                f"expected trailing shape={expected} observed={tuple(raw.shape)}"
            )
        if not torch.is_floating_point(raw) or not torch.isfinite(raw).all():
            raise ValueError("raw must contain finite floating-point values")


def build_phase_canonicalized_encoder(
    config: PhaseCanonicalizationConfig,
) -> HemodynamicPhaseCanonicalizedEncoder:
    return HemodynamicPhaseCanonicalizedEncoder(config)
