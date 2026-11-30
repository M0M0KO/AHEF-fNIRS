"""Subject-balanced and tail-risk objectives for cross-patient training."""

from __future__ import annotations

import math
from typing import Any

from src.models.deep_baselines import require_torch


SUBJECT_RISK_OBJECTIVES = ("window_weighted", "subject_balanced", "subject_cvar")


def subject_risk_loss(
    logits: Any,
    targets: Any,
    group_ids: Any,
    *,
    objective: str,
    tail_fraction: float = 0.3,
    tail_weight: float = 0.5,
) -> tuple[Any, dict[str, Any]]:
    """Estimate class-balanced subject risk and an optional CVaR tail in one batch.

    The training loader balances observed subject-class cells. This function then
    gives every class within an observed subject equal weight before aggregating
    subjects, so raw recording/window counts do not directly set gradient weight.
    """

    torch = require_torch()
    if objective not in {"subject_balanced", "subject_cvar"}:
        raise ValueError(f"unsupported subject risk objective: {objective}")
    if not 0 < tail_fraction <= 1:
        raise ValueError("tail_fraction must be in (0, 1]")
    if not 0 <= tail_weight <= 1:
        raise ValueError("tail_weight must be in [0, 1]")
    if targets.ndim != 1 or group_ids.ndim != 1:
        raise ValueError("targets and group_ids must be one-dimensional")
    if targets.shape[0] != group_ids.shape[0] or logits.shape[0] != targets.shape[0]:
        raise ValueError("logits, targets, and group_ids must have equal batch size")

    per_sample_loss = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
    unique_groups = torch.unique(group_ids, sorted=True)
    if unique_groups.numel() == 0:
        raise ValueError("subject risk objective requires at least one group")

    group_losses = []
    for group_id in unique_groups:
        group_mask = group_ids == group_id
        group_targets = targets[group_mask]
        group_sample_losses = per_sample_loss[group_mask]
        class_losses = []
        for class_id in torch.unique(group_targets, sorted=True):
            class_losses.append(group_sample_losses[group_targets == class_id].mean())
        group_losses.append(torch.stack(class_losses).mean())
    group_loss_tensor = torch.stack(group_losses)
    subject_balanced = group_loss_tensor.mean()

    tail_count = max(1, int(math.ceil(float(tail_fraction) * int(unique_groups.numel()))))
    tail_values, tail_indices = torch.topk(group_loss_tensor, k=tail_count, largest=True, sorted=True)
    tail_loss = tail_values.mean()
    if objective == "subject_cvar":
        total_loss = (1.0 - float(tail_weight)) * subject_balanced + float(tail_weight) * tail_loss
    else:
        total_loss = subject_balanced

    details = {
        "per_sample_loss": per_sample_loss,
        "group_ids": unique_groups,
        "group_losses": group_loss_tensor,
        "subject_balanced_loss": subject_balanced,
        "tail_loss": tail_loss,
        "tail_group_ids": unique_groups[tail_indices],
        "tail_count": tail_count,
    }
    return total_loss, details
