"""V8 HemoBasis: basis-supervised, patient-conditioned temporal adaptation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Sequence

import torch
from torch import nn


HEMOBASIS_ABLATIONS = (
    "full_hemobasis",
    "no_basis_supervision",
    "unconditioned_adapter",
    "time_permuted_basis_conditioning",
    "no_patient_adapter",
    "full_finetuning",
    "deep_only",
    "simple_concatenation",
)


@dataclass(frozen=True)
class HemoBasisConfig:
    n_channels: int
    n_classes: int
    time_steps: int = 30
    basis_blocks: int = 8
    stem_dim: int = 32
    hidden_dim: int = 64
    temporal_blocks: int = 2
    kernel_sizes: tuple[int, ...] = (3, 7, 15)
    dilations: tuple[int, ...] = (1, 2)
    basis_hidden_dim: int = 32
    basis_event_dim: int = 32
    patient_dim: int = 32
    adapter_rank: int = 4
    gate_max: float = 0.5
    dropout: float = 0.1
    ablation: str = "full_hemobasis"
    maximum_total_parameters: int = 1_000_000
    maximum_target_trainable_parameters: int = 100_000

    def __post_init__(self) -> None:
        if self.n_channels < 1 or self.n_classes < 2:
            raise ValueError("n_channels must be positive and n_classes must exceed one")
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
        if self.adapter_rank < 1 or self.adapter_rank > self.hidden_dim:
            raise ValueError("adapter_rank must lie between one and hidden_dim")
        if not 0.0 <= self.gate_max <= 1.0:
            raise ValueError("gate_max must lie in [0, 1]")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must lie in [0, 1)")
        if self.ablation not in HEMOBASIS_ABLATIONS:
            raise ValueError(f"unsupported HemoBasis ablation: {self.ablation}")

    @property
    def uses_adapter(self) -> bool:
        return self.ablation not in {
            "no_patient_adapter",
            "full_finetuning",
            "simple_concatenation",
        }

    @property
    def uses_conditioned_adapter(self) -> bool:
        return self.uses_adapter and self.ablation != "unconditioned_adapter"

    @property
    def uses_basis_supervision(self) -> bool:
        return self.ablation != "no_basis_supervision"

    @property
    def uses_simple_concatenation(self) -> bool:
        return self.ablation == "simple_concatenation"

    @property
    def requires_permuted_conditioning(self) -> bool:
        return self.ablation == "time_permuted_basis_conditioning"

    @property
    def uses_anchor_safe_fusion(self) -> bool:
        return self.ablation != "deep_only"

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["kernel_sizes"] = list(self.kernel_sizes)
        payload["dilations"] = list(self.dilations)
        return payload


class ChromophoreStem(nn.Module):
    """Depthwise temporal filtering followed by pointwise channel mixing."""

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
        self.norm = nn.LayerNorm(stem_dim)
        self.activation = nn.GELU()

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        hidden = self.pointwise(self.depthwise(values))
        hidden = self.norm(hidden.transpose(1, 2)).transpose(1, 2)
        return self.activation(hidden)


class BasisEncoder(nn.Module):
    """Shared channelwise HRF/FIR encoder and class-equal patient aggregator."""

    def __init__(self, config: HemoBasisConfig) -> None:
        super().__init__()
        self.config = config
        self.channel_encoder = nn.Sequential(
            nn.Linear(config.basis_blocks, config.basis_hidden_dim),
            nn.GELU(),
            nn.LayerNorm(config.basis_hidden_dim),
            nn.Linear(config.basis_hidden_dim, config.basis_event_dim),
            nn.GELU(),
        )
        self.event_projection = nn.Sequential(
            nn.Linear(2 * config.basis_event_dim, config.basis_event_dim),
            nn.GELU(),
            nn.LayerNorm(config.basis_event_dim),
        )
        self.patient_projection = nn.Sequential(
            nn.Linear(2 * config.basis_event_dim, config.patient_dim),
            nn.GELU(),
            nn.LayerNorm(config.patient_dim),
        )

    def encode_events(
        self,
        basis: torch.Tensor,
        *,
        block_order: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if basis.ndim != 4 or basis.shape[1:] != (
            2,
            self.config.n_channels,
            self.config.basis_blocks,
        ):
            raise ValueError(
                "basis must be batch x 2 x n_channels x basis_blocks; "
                f"got {tuple(basis.shape)}"
            )
        if block_order is not None:
            order = _validated_block_order(
                block_order,
                blocks=self.config.basis_blocks,
                device=basis.device,
                batch=basis.shape[0],
            )
            if order.ndim == 1:
                basis = basis.index_select(-1, order)
            else:
                gather = order[:, None, None, :].expand(
                    -1,
                    basis.shape[1],
                    basis.shape[2],
                    -1,
                )
                basis = torch.gather(basis, dim=-1, index=gather)
        channel_tokens = self.channel_encoder(basis)
        chromophore_tokens = channel_tokens.mean(dim=2)
        return self.event_projection(chromophore_tokens.flatten(start_dim=1))

    def aggregate_class_equal(
        self,
        event_tokens: torch.Tensor,
        labels: torch.Tensor,
        *,
        classes: Sequence[int] | None = None,
    ) -> torch.Tensor:
        if event_tokens.ndim != 2 or event_tokens.shape[1] != self.config.basis_event_dim:
            raise ValueError("event_tokens have the wrong shape")
        targets = labels.reshape(-1).to(device=event_tokens.device)
        if targets.shape[0] != event_tokens.shape[0]:
            raise ValueError("labels must contain one item per basis event")
        class_values = (
            [int(value) for value in classes]
            if classes is not None
            else [int(value) for value in torch.unique(targets, sorted=True).tolist()]
        )
        if not class_values or len(class_values) != len(set(class_values)):
            raise ValueError("classes must be a non-empty unique sequence")
        means: list[torch.Tensor] = []
        variances: list[torch.Tensor] = []
        for value in class_values:
            selected = event_tokens[targets == int(value)]
            if selected.shape[0] == 0:
                raise ValueError(f"calibration basis is missing class {value}")
            mean = selected.mean(dim=0)
            means.append(mean)
            variances.append((selected - mean).square().mean(dim=0))
        equal_mean = torch.stack(means, dim=0).mean(dim=0)
        equal_variance = torch.stack(variances, dim=0).mean(dim=0)
        return self.patient_projection(torch.cat([equal_mean, equal_variance], dim=0))

    def forward(
        self,
        calibration_basis: torch.Tensor,
        calibration_labels: torch.Tensor,
        *,
        classes: Sequence[int] | None = None,
        block_order: torch.Tensor | None = None,
    ) -> torch.Tensor:
        tokens = self.encode_events(calibration_basis, block_order=block_order)
        return self.aggregate_class_equal(tokens, calibration_labels, classes=classes)


class LowRankPatientAdapter(nn.Module):
    """Bounded patient-level low-rank residual with a zero-initialized output."""

    def __init__(self, config: HemoBasisConfig) -> None:
        super().__init__()
        self.hidden_dim = config.hidden_dim
        self.rank = config.adapter_rank
        self.gate_max = float(config.gate_max)
        self.norm = nn.LayerNorm(config.hidden_dim)
        self.down = nn.Linear(config.hidden_dim, config.adapter_rank, bias=False)
        self.up = nn.Linear(config.adapter_rank, config.hidden_dim, bias=False)
        self.gate_projection = nn.Linear(config.patient_dim, 1)
        self.unconditioned_gate_logit = nn.Parameter(torch.zeros(()))
        nn.init.kaiming_uniform_(self.down.weight, a=5**0.5)
        nn.init.zeros_(self.up.weight)

    def gate(
        self,
        patient_basis: torch.Tensor | None,
        *,
        conditioned: bool,
        reference: torch.Tensor,
    ) -> torch.Tensor:
        if conditioned:
            if patient_basis is None:
                raise ValueError("conditioned adapter requires one patient basis vector")
            patient = _one_patient_basis(patient_basis, device=reference.device, dtype=reference.dtype)
            logits = self.gate_projection(patient)
        else:
            logits = self.unconditioned_gate_logit.reshape(1, 1).to(
                device=reference.device,
                dtype=reference.dtype,
            )
        return self.gate_max * torch.sigmoid(logits)

    def forward(
        self,
        hidden: torch.Tensor,
        patient_basis: torch.Tensor | None,
        *,
        conditioned: bool,
        enabled: bool,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if not enabled:
            zero = hidden.new_zeros((1, 1))
            return hidden, {
                "gate": zero,
                "residual_rms": hidden.new_zeros(()),
                "residual_ratio": hidden.new_zeros(()),
                "residual_energy_ratio": hidden.new_zeros(()),
            }
        normalized = self.norm(hidden.transpose(1, 2))
        residual = self.up(self.down(normalized)).transpose(1, 2)
        gate = self.gate(patient_basis, conditioned=conditioned, reference=hidden)
        gated = gate.reshape(1, 1, 1) * residual
        output = hidden + gated
        hidden_energy = hidden.square().mean().clamp_min(1e-12)
        residual_energy = gated.square().mean()
        energy_ratio = residual_energy / hidden_energy
        residual_rms = torch.where(
            residual_energy > 0.0,
            residual_energy.clamp_min(1e-24).sqrt(),
            residual_energy.new_zeros(()),
        )
        residual_ratio = torch.where(
            energy_ratio > 0.0,
            energy_ratio.clamp_min(1e-24).sqrt(),
            energy_ratio.new_zeros(()),
        )
        return output, {
            "gate": gate.reshape(1),
            "residual_rms": residual_rms,
            "residual_ratio": residual_ratio,
            "residual_energy_ratio": energy_ratio,
        }


class MultiScaleTemporalBlock(nn.Module):
    def __init__(self, config: HemoBasisConfig, *, dilation: int) -> None:
        super().__init__()
        self.pre_norm = nn.LayerNorm(config.hidden_dim)
        self.branches = nn.ModuleList(
            [
                nn.Conv1d(
                    config.hidden_dim,
                    config.hidden_dim,
                    kernel_size=kernel,
                    dilation=dilation,
                    padding=dilation * (kernel - 1) // 2,
                    groups=config.hidden_dim,
                    bias=False,
                )
                for kernel in config.kernel_sizes
            ]
        )
        self.pointwise = nn.Conv1d(
            config.hidden_dim * len(config.kernel_sizes),
            config.hidden_dim,
            kernel_size=1,
        )
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(config.dropout)
        self.adapter = LowRankPatientAdapter(config)

    def forward(
        self,
        hidden: torch.Tensor,
        patient_basis: torch.Tensor | None,
        *,
        adapter_enabled: bool,
        conditioned: bool,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        normalized = self.pre_norm(hidden.transpose(1, 2)).transpose(1, 2)
        multiscale = torch.cat([branch(normalized) for branch in self.branches], dim=1)
        temporal = self.dropout(self.activation(self.pointwise(multiscale)))
        hidden = hidden + temporal
        return self.adapter(
            hidden,
            patient_basis,
            conditioned=conditioned,
            enabled=adapter_enabled,
        )


class HemoBasis(nn.Module):
    """Low-capacity dual-chromophore TCN with patient-level basis adaptation."""

    def __init__(self, config: HemoBasisConfig) -> None:
        super().__init__()
        self.config = config
        self.hbo_stem = ChromophoreStem(config.n_channels, config.stem_dim)
        self.hbr_stem = ChromophoreStem(config.n_channels, config.stem_dim)
        self.stem_fusion = nn.Conv1d(2 * config.stem_dim, config.hidden_dim, kernel_size=1)
        self.temporal_blocks = nn.ModuleList(
            [MultiScaleTemporalBlock(config, dilation=value) for value in config.dilations]
        )
        self.output_norm = nn.LayerNorm(config.hidden_dim)
        self.basis_encoder = BasisEncoder(config)
        self.concatenation_projection = nn.Sequential(
            nn.Linear(config.hidden_dim + config.patient_dim, config.hidden_dim),
            nn.GELU(),
            nn.LayerNorm(config.hidden_dim),
        )
        self.classification_head = nn.Linear(config.hidden_dim, config.n_classes)
        self.basis_reconstruction_decoder = nn.Linear(
            config.hidden_dim,
            2 * config.n_channels * config.basis_blocks,
        )

        audit = parameter_audit(self)
        if audit["total_parameters"] > config.maximum_total_parameters:
            raise ValueError(
                f"HemoBasis exceeds frozen parameter ceiling: {audit['total_parameters']} > "
                f"{config.maximum_total_parameters}"
            )

    def patient_basis(
        self,
        calibration_basis: torch.Tensor,
        calibration_labels: torch.Tensor,
        *,
        classes: Sequence[int] | None = None,
        block_order: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.config.requires_permuted_conditioning and block_order is None:
            raise ValueError("time-permuted conditioning requires an explicit frozen block order")
        if self.config.requires_permuted_conditioning:
            _validate_time_permuted_control(
                block_order,
                blocks=self.config.basis_blocks,
                device=calibration_basis.device,
            )
        return self.basis_encoder(
            calibration_basis,
            calibration_labels,
            classes=classes,
            block_order=block_order,
        )

    def encode_raw(
        self,
        X_raw: torch.Tensor,
        *,
        patient_basis: torch.Tensor | None = None,
        disable_adapters: bool = False,
    ) -> tuple[torch.Tensor, list[dict[str, torch.Tensor]]]:
        if X_raw.ndim != 4 or X_raw.shape[1:] != (
            2,
            self.config.n_channels,
            self.config.time_steps,
        ):
            raise ValueError(
                "X_raw must be batch x 2 x n_channels x time_steps; "
                f"got {tuple(X_raw.shape)}"
            )
        needs_patient = self.config.uses_conditioned_adapter or self.config.uses_simple_concatenation
        if needs_patient:
            patient_basis = _one_patient_basis(
                patient_basis,
                device=X_raw.device,
                dtype=X_raw.dtype,
            )
        hbo = self.hbo_stem(X_raw[:, 0])
        hbr = self.hbr_stem(X_raw[:, 1])
        hidden = self.stem_fusion(torch.cat([hbo, hbr], dim=1))
        diagnostics: list[dict[str, torch.Tensor]] = []
        for block in self.temporal_blocks:
            hidden, item = block(
                hidden,
                patient_basis,
                adapter_enabled=self.config.uses_adapter and not disable_adapters,
                conditioned=self.config.uses_conditioned_adapter,
            )
            diagnostics.append(item)
        event_embedding = self.output_norm(hidden.mean(dim=2))
        if self.config.uses_simple_concatenation:
            patient = patient_basis.expand(event_embedding.shape[0], -1)
            event_embedding = self.concatenation_projection(
                torch.cat([event_embedding, patient], dim=1)
            )
        return event_embedding, diagnostics

    def forward(
        self,
        X_raw: torch.Tensor,
        *,
        patient_basis: torch.Tensor | None = None,
        calibration_basis: torch.Tensor | None = None,
        calibration_labels: torch.Tensor | None = None,
        classes: Sequence[int] | None = None,
        block_order: torch.Tensor | None = None,
        disable_adapters: bool = False,
    ) -> dict[str, Any]:
        if patient_basis is not None and calibration_basis is not None:
            raise ValueError("provide patient_basis or calibration_basis, not both")
        if calibration_basis is not None:
            if calibration_labels is None:
                raise ValueError("calibration_labels are required with calibration_basis")
            patient_basis = self.patient_basis(
                calibration_basis,
                calibration_labels,
                classes=classes,
                block_order=block_order,
            )
        embedding, diagnostics = self.encode_raw(
            X_raw,
            patient_basis=patient_basis,
            disable_adapters=disable_adapters,
        )
        logits = self.classification_head(embedding)
        reconstruction = self.basis_reconstruction_decoder(embedding).reshape(
            X_raw.shape[0],
            2,
            self.config.n_channels,
            self.config.basis_blocks,
        )
        gates = torch.cat([item["gate"] for item in diagnostics])
        residual_ratios = torch.stack([item["residual_ratio"] for item in diagnostics])
        residual_energy_ratios = torch.stack(
            [item["residual_energy_ratio"] for item in diagnostics]
        )
        return {
            "logits": logits,
            "probabilities": torch.softmax(logits, dim=1),
            "basis_reconstruction": reconstruction,
            "event_embedding": embedding,
            "patient_basis": patient_basis,
            "gates": gates,
            "adapter_residual_ratios": residual_ratios,
            "adapter_residual_energy_ratios": residual_energy_ratios,
            "basis_supervision_enabled": self.config.uses_basis_supervision,
            "anchor_safe_fusion_enabled": self.config.uses_anchor_safe_fusion,
            "ablation": self.config.ablation,
        }

    def audit(self) -> dict[str, Any]:
        result = parameter_audit(self)
        result.update(
            {
                "config": self.config.to_dict(),
                "adapter_up_weight_norms": [
                    float(block.adapter.up.weight.detach().norm().cpu())
                    for block in self.temporal_blocks
                ],
                "basis_to_gate_weight_norms": [
                    float(block.adapter.gate_projection.weight.detach().norm().cpu())
                    for block in self.temporal_blocks
                ],
            }
        )
        return result


def configure_target_calibration_trainable(model: HemoBasis) -> dict[str, Any]:
    """Apply the frozen target-calibration parameter whitelist."""

    for parameter in model.parameters():
        parameter.requires_grad = False
    if model.config.ablation == "full_finetuning":
        for module in (
            model.hbo_stem,
            model.hbr_stem,
            model.stem_fusion,
            model.output_norm,
            model.classification_head,
            model.basis_reconstruction_decoder,
        ):
            for parameter in module.parameters():
                parameter.requires_grad = True
        for block in model.temporal_blocks:
            for module in (block.pre_norm, block.branches, block.pointwise):
                for parameter in module.parameters():
                    parameter.requires_grad = True
    else:
        for parameter in model.classification_head.parameters():
            parameter.requires_grad = True
        if model.config.uses_adapter:
            for block in model.temporal_blocks:
                for parameter in block.adapter.down.parameters():
                    parameter.requires_grad = True
                for parameter in block.adapter.up.parameters():
                    parameter.requires_grad = True
                if model.config.uses_conditioned_adapter:
                    for parameter in block.adapter.gate_projection.parameters():
                        parameter.requires_grad = True
                else:
                    block.adapter.unconditioned_gate_logit.requires_grad = True
    audit = parameter_audit(model)
    if (
        model.config.ablation != "full_finetuning"
        and audit["trainable_parameters"] > model.config.maximum_target_trainable_parameters
    ):
        raise ValueError(
            "target-calibration trainable parameter ceiling exceeded: "
            f"{audit['trainable_parameters']}"
        )
    audit["target_trainable_names"] = [
        name for name, parameter in model.named_parameters() if parameter.requires_grad
    ]
    return audit


def parameter_audit(model: nn.Module) -> dict[str, Any]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return {
        "total_parameters": int(total),
        "trainable_parameters": int(trainable),
        "trainable_fraction": float(trainable / max(total, 1)),
    }


def anchor_safe_fusion(
    anchor_probabilities: torch.Tensor,
    deep_probabilities: torch.Tensor,
    *,
    deep_weight: float,
) -> torch.Tensor:
    """Fuse fixed anchor/deep probabilities with one fold-level scalar weight."""

    if not 0.0 <= float(deep_weight) <= 1.0:
        raise ValueError("deep_weight must lie in [0, 1]")
    if anchor_probabilities.shape != deep_probabilities.shape or anchor_probabilities.ndim != 2:
        raise ValueError("anchor and deep probabilities must have identical 2D shapes")
    if not torch.isfinite(anchor_probabilities).all() or not torch.isfinite(deep_probabilities).all():
        raise ValueError("probability tensors contain non-finite values")
    if (anchor_probabilities < 0).any() or (deep_probabilities < 0).any():
        raise ValueError("probabilities must be non-negative")
    if (anchor_probabilities.sum(dim=1) <= 0).any() or (deep_probabilities.sum(dim=1) <= 0).any():
        raise ValueError("every probability row must have positive mass")
    anchor = anchor_probabilities / anchor_probabilities.sum(dim=1, keepdim=True).clamp_min(1e-12)
    deep = deep_probabilities / deep_probabilities.sum(dim=1, keepdim=True).clamp_min(1e-12)
    fused = (1.0 - float(deep_weight)) * anchor + float(deep_weight) * deep
    return fused / fused.sum(dim=1, keepdim=True).clamp_min(1e-12)


def _one_patient_basis(
    patient_basis: torch.Tensor | None,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    if patient_basis is None:
        raise ValueError("one calibration-derived patient basis vector is required")
    patient = patient_basis.to(device=device, dtype=dtype)
    if patient.ndim == 1:
        patient = patient.unsqueeze(0)
    if patient.ndim != 2 or patient.shape[0] != 1:
        raise ValueError("patient_basis must describe exactly one patient, not one vector per event")
    return patient


def _validated_block_order(
    order: torch.Tensor,
    *,
    blocks: int,
    device: torch.device,
    batch: int | None = None,
) -> torch.Tensor:
    values = torch.as_tensor(order, dtype=torch.long, device=device)
    if values.ndim == 1:
        if values.shape != (blocks,):
            raise ValueError(f"basis block order must contain {blocks} values")
        rows = values.unsqueeze(0)
    elif values.ndim == 2:
        if values.shape[1] != blocks or (batch is not None and values.shape[0] != batch):
            raise ValueError("per-event basis block orders must be batch x basis_blocks")
        rows = values
    else:
        raise ValueError("basis block order must be one-dimensional or per-event two-dimensional")
    expected = torch.arange(blocks, device=device).expand(rows.shape[0], -1)
    if not torch.equal(torch.sort(rows, dim=1).values, expected):
        raise ValueError("every basis block order row must be a permutation")
    return values


def _validate_time_permuted_control(
    order: torch.Tensor | None,
    *,
    blocks: int,
    device: torch.device,
) -> torch.Tensor:
    if order is None:
        raise ValueError("time-permuted conditioning requires an explicit frozen block order")
    values = _validated_block_order(order, blocks=blocks, device=device)
    rows = values.unsqueeze(0) if values.ndim == 1 else values
    identity = torch.arange(blocks, device=device)
    if any(torch.equal(row, identity) for row in rows):
        raise ValueError("every time-permuted conditioning order must be non-identity")
    if blocks == 8:
        if any(
            not torch.equal(torch.sort(row[:3]).values, identity[:3])
            or not torch.equal(torch.sort(row[3:]).values, identity[3:])
            for row in rows
        ):
            raise ValueError("time-permuted control must permute within HRF and FIR families")
    return values
