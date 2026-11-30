"""Reusable torch trainer for fold-level fNIRS classification experiments."""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from src.models.deep_baselines import require_torch
from src.training.subject_risk import SUBJECT_RISK_OBJECTIVES, subject_risk_loss


@dataclass(frozen=True)
class TrainConfig:
    """Training configuration that is safe for LOSO experiments."""

    epochs: int
    batch_size: int
    lr: float
    weight_decay: float
    device: str
    random_state: int
    amp: bool = False
    amp_dtype: str = "float16"
    tf32: bool = False
    grad_accum_steps: int = 1
    num_workers: int = 0
    pin_memory: bool = False
    monitor_metric: str = "balanced_accuracy"
    balanced_sampler: bool = False
    group_balanced_sampler: bool = False
    risk_objective: str = "window_weighted"
    tail_fraction: float = 0.3
    tail_weight: float = 0.5
    checkpoint_policy: str = "best"
    val_fraction: float = 0.15
    patience: int | None = None
    min_epochs: int = 1
    min_delta: float = 0.0
    checkpoint_dir: Path | None = None
    resume: bool = False

    def __post_init__(self) -> None:
        if self.epochs <= 0:
            raise ValueError("epochs must be positive")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.grad_accum_steps <= 0:
            raise ValueError("grad_accum_steps must be positive")
        if self.num_workers < 0:
            raise ValueError("num_workers cannot be negative")
        if self.amp_dtype not in {"float16", "bfloat16"}:
            raise ValueError("amp_dtype must be float16 or bfloat16")
        if self.monitor_metric not in {"accuracy", "balanced_accuracy", "macro_f1", "loss"}:
            raise ValueError("monitor_metric must be accuracy, balanced_accuracy, macro_f1, or loss")
        if self.balanced_sampler and self.group_balanced_sampler:
            raise ValueError("balanced_sampler and group_balanced_sampler are mutually exclusive")
        if self.risk_objective not in SUBJECT_RISK_OBJECTIVES:
            raise ValueError(f"risk_objective must be one of {SUBJECT_RISK_OBJECTIVES}")
        if not 0 < self.tail_fraction <= 1:
            raise ValueError("tail_fraction must be in (0, 1]")
        if not 0 <= self.tail_weight <= 1:
            raise ValueError("tail_weight must be in [0, 1]")
        if self.checkpoint_policy not in {"best", "last"}:
            raise ValueError("checkpoint_policy must be best or last")
        if not 0 <= self.val_fraction < 0.5:
            raise ValueError("val_fraction must be in [0, 0.5)")
        if self.patience is not None and self.patience <= 0:
            raise ValueError("patience must be positive when provided")
        if self.min_epochs <= 0:
            raise ValueError("min_epochs must be positive")
        if self.min_epochs > self.epochs:
            raise ValueError("min_epochs cannot exceed epochs")

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["checkpoint_dir"] = str(self.checkpoint_dir) if self.checkpoint_dir is not None else None
        return payload


@dataclass(frozen=True)
class ValidationSplit:
    """Precomputed inner train/validation indices with an auditable strategy."""

    train_indices: np.ndarray
    validation_indices: np.ndarray
    strategy: str
    train_group_count: int | None = None
    validation_group_count: int | None = None

    @property
    def validation_used(self) -> bool:
        return bool(self.validation_indices.size)

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "train_size": int(self.train_indices.size),
            "validation_size": int(self.validation_indices.size),
            "train_group_count": self.train_group_count,
            "validation_group_count": self.validation_group_count,
        }


def make_validation_split(
    y: np.ndarray,
    *,
    val_fraction: float,
    random_state: int,
    groups: Sequence[str] | None = None,
) -> ValidationSplit:
    """Create a deterministic inner split, preferring disjoint groups when supplied."""

    labels = np.asarray(y)
    indices = np.arange(labels.shape[0])
    if val_fraction <= 0 or labels.shape[0] < 10:
        return ValidationSplit(indices, np.empty((0,), dtype=int), "disabled")

    if groups is not None:
        group_array = np.asarray(groups).astype(str)
        if group_array.shape[0] != labels.shape[0]:
            raise ValueError("validation groups must have one value per training item")
        unique_groups = np.unique(group_array)
        if unique_groups.size >= 2:
            splitter = GroupShuffleSplit(n_splits=64, test_size=val_fraction, random_state=random_state)
            candidates: list[tuple[tuple[int, float], np.ndarray, np.ndarray]] = []
            all_labels = set(np.unique(labels).tolist())
            for train_idx, val_idx in splitter.split(indices, labels, groups=group_array):
                train_labels = set(np.unique(labels[train_idx]).tolist())
                val_labels = set(np.unique(labels[val_idx]).tolist())
                missing = len(all_labels - train_labels) + len(all_labels - val_labels)
                fraction_error = abs((val_idx.size / labels.size) - val_fraction)
                candidates.append(((missing, fraction_error), train_idx, val_idx))
            score, train_idx, val_idx = min(candidates, key=lambda item: item[0])
            if score[0] > 0:
                raise ValueError("group-aware validation could not preserve every class in both partitions")
            train_groups = set(group_array[train_idx].tolist())
            val_groups = set(group_array[val_idx].tolist())
            if train_groups & val_groups:
                raise RuntimeError("group-aware validation split contains overlapping groups")
            return ValidationSplit(
                np.asarray(train_idx, dtype=int),
                np.asarray(val_idx, dtype=int),
                "group_shuffle",
                train_group_count=len(train_groups),
                validation_group_count=len(val_groups),
            )
        return ValidationSplit(
            indices,
            np.empty((0,), dtype=int),
            "disabled_insufficient_groups",
            train_group_count=int(unique_groups.size),
            validation_group_count=0,
        )

    train_idx, val_idx, used = _train_val_indices(
        labels,
        val_fraction=val_fraction,
        random_state=random_state,
    )
    strategy = "window_stratified_fallback" if used else "disabled"
    return ValidationSplit(train_idx, val_idx, strategy)


def set_torch_seed(seed: int) -> None:
    """Set Python, NumPy and torch random seeds."""

    torch = require_torch()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_torch_classifier(
    model: Any,
    X_train: np.ndarray,
    y_train: np.ndarray,
    *,
    labels: Sequence[int],
    config: TrainConfig,
    validation_split: ValidationSplit | None = None,
    groups: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Train a torch classifier with train-only validation and checkpoints."""

    torch = require_torch()
    set_torch_seed(config.random_state)
    _configure_cuda_math(torch, device=config.device, tf32=config.tf32)
    labels_list = [int(label) for label in labels]
    label_to_index = {label: idx for idx, label in enumerate(labels_list)}
    y_encoded = np.asarray([label_to_index[int(label)] for label in y_train], dtype=np.int64)
    group_encoded, group_names = _encode_groups(groups, expected_size=y_encoded.shape[0])
    if config.risk_objective != "window_weighted" and group_encoded is None:
        raise ValueError(f"{config.risk_objective} requires one training group per item")
    if config.group_balanced_sampler and group_encoded is None:
        raise ValueError("group_balanced_sampler requires one training group per item")

    split = validation_split or make_validation_split(
        y_encoded,
        val_fraction=config.val_fraction,
        random_state=config.random_state,
    )
    train_idx = np.asarray(split.train_indices, dtype=int)
    val_idx = np.asarray(split.validation_indices, dtype=int)
    validation_used = split.validation_used
    outer_train_group_count = len(group_names)
    optimization_group_count = (
        int(np.unique(group_encoded[train_idx]).size) if group_encoded is not None else 0
    )
    validation_group_count = (
        int(np.unique(group_encoded[val_idx]).size)
        if group_encoded is not None and validation_used
        else 0
    )

    model = model.to(config.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    amp_enabled = bool(config.amp and str(config.device).startswith("cuda"))
    amp_dtype = _resolve_amp_dtype(torch, config.amp_dtype)
    scaler = _make_grad_scaler(torch, enabled=bool(amp_enabled and config.amp_dtype == "float16"))
    if config.risk_objective != "window_weighted":
        criterion = None
        class_balance_strategy = config.risk_objective
    elif config.balanced_sampler:
        criterion = torch.nn.CrossEntropyLoss()
        class_balance_strategy = "balanced_sampler"
    else:
        criterion = _weighted_cross_entropy(y_encoded[train_idx], len(labels_list), device=config.device)
        class_balance_strategy = "weighted_loss"

    start_epoch = 1
    best_epoch = 0
    best_metric = -float("inf")
    best_checkpoint_path: Path | None = None
    last_checkpoint_path: Path | None = None
    history: list[dict[str, Any]] = []

    if config.checkpoint_dir is not None:
        config.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        best_checkpoint_path = config.checkpoint_dir / "best.pt"
        last_checkpoint_path = config.checkpoint_dir / "last.pt"
        (config.checkpoint_dir / "train_config.json").write_text(
            json.dumps(config.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        if config.resume and last_checkpoint_path.exists():
            checkpoint = _load_checkpoint(last_checkpoint_path, map_location=config.device)
            model.load_state_dict(checkpoint["model_state"])
            optimizer.load_state_dict(checkpoint["optimizer_state"])
            if "scaler_state" in checkpoint:
                scaler.load_state_dict(checkpoint["scaler_state"])
            start_epoch = int(checkpoint.get("epoch", 0)) + 1
            best_epoch = int(checkpoint.get("best_epoch", 0))
            best_metric = float(checkpoint.get("best_metric", -float("inf")))
            history = list(checkpoint.get("history", []))

    train_loader = _make_loader(
        X_train,
        y_encoded,
        train_idx,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
        seed=config.random_state,
        balanced_sampler=config.balanced_sampler,
        group_encoded=group_encoded,
        group_balanced_sampler=config.group_balanced_sampler,
    )
    val_loader = (
        _make_loader(
            X_train,
            y_encoded,
            val_idx,
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=config.num_workers,
            pin_memory=config.pin_memory,
            seed=config.random_state,
            balanced_sampler=False,
            group_encoded=group_encoded,
            group_balanced_sampler=False,
        )
        if validation_used
        else None
    )

    bad_epochs = 0
    for epoch in range(start_epoch, config.epochs + 1):
        epoch_started = time.monotonic()
        if str(config.device).startswith("cuda"):
            torch.cuda.reset_peak_memory_stats(config.device)
        train_stats = _train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scaler,
            device=config.device,
            amp_enabled=amp_enabled,
            amp_dtype=amp_dtype,
            grad_accum_steps=config.grad_accum_steps,
            risk_objective=config.risk_objective,
            tail_fraction=config.tail_fraction,
            tail_weight=config.tail_weight,
            group_names=group_names,
        )
        val_stats = (
            _evaluate(
                model,
                val_loader,
                criterion,
                device=config.device,
                amp_enabled=amp_enabled,
                amp_dtype=amp_dtype,
                risk_objective=config.risk_objective,
                tail_fraction=config.tail_fraction,
                tail_weight=config.tail_weight,
                group_names=group_names,
            )
            if val_loader is not None
            else None
        )
        source_stats = val_stats if val_stats is not None else train_stats
        monitor_value = _monitor_value(source_stats, config.monitor_metric)
        checkpoint_eligible = epoch >= config.min_epochs
        improved = checkpoint_eligible and monitor_value > best_metric + config.min_delta
        if improved:
            best_metric = float(monitor_value)
            best_epoch = int(epoch)
            bad_epochs = 0
        elif epoch >= config.min_epochs:
            bad_epochs += 1
        else:
            bad_epochs = 0

        epoch_seconds = time.monotonic() - epoch_started
        gpu_peak_memory_mb = (
            float(torch.cuda.max_memory_allocated(config.device) / (1024**2))
            if str(config.device).startswith("cuda")
            else None
        )
        record = {
            "epoch": int(epoch),
            "epoch_seconds": float(epoch_seconds),
            "gpu_peak_memory_mb": gpu_peak_memory_mb,
            "train_loss": train_stats["loss"],
            "train_accuracy": train_stats["accuracy"],
            "train_balanced_accuracy": train_stats["balanced_accuracy"],
            "train_macro_f1": train_stats["macro_f1"],
            "val_loss": None if val_stats is None else val_stats["loss"],
            "val_accuracy": None if val_stats is None else val_stats["accuracy"],
            "val_balanced_accuracy": None if val_stats is None else val_stats["balanced_accuracy"],
            "val_macro_f1": None if val_stats is None else val_stats["macro_f1"],
            "monitor_metric_name": config.monitor_metric,
            "monitor_metric": float(monitor_value),
            "checkpoint_eligible": bool(checkpoint_eligible),
            "best_so_far": bool(improved),
            "train_predicted_class_counts": train_stats["predicted_class_counts"],
            "val_predicted_class_counts": None if val_stats is None else val_stats["predicted_class_counts"],
            "risk_objective": config.risk_objective,
            "train_subject_balanced_loss": train_stats.get("subject_balanced_loss"),
            "train_tail_loss": train_stats.get("tail_loss"),
            "train_subject_losses": train_stats.get("subject_losses"),
            "train_tail_subjects": train_stats.get("tail_subjects"),
            "val_subject_balanced_loss": None if val_stats is None else val_stats.get("subject_balanced_loss"),
            "val_tail_loss": None if val_stats is None else val_stats.get("tail_loss"),
            "val_subject_losses": None if val_stats is None else val_stats.get("subject_losses"),
            "val_tail_subjects": None if val_stats is None else val_stats.get("tail_subjects"),
        }
        history.append(record)
        print(_format_epoch_record(record, total_epochs=config.epochs), flush=True)

        if last_checkpoint_path is not None:
            _save_checkpoint(
                last_checkpoint_path,
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                epoch=epoch,
                best_epoch=best_epoch,
                best_metric=best_metric,
                history=history,
                labels=labels_list,
            )
        if improved and best_checkpoint_path is not None:
            _save_checkpoint(
                best_checkpoint_path,
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                epoch=epoch,
                best_epoch=best_epoch,
                best_metric=best_metric,
                history=history,
                labels=labels_list,
            )

        if (
            config.patience is not None
            and validation_used
            and epoch >= config.min_epochs
            and bad_epochs >= config.patience
        ):
            break

    if config.checkpoint_policy == "last" and last_checkpoint_path is not None and last_checkpoint_path.exists():
        checkpoint = _load_checkpoint(last_checkpoint_path, map_location=config.device)
        model.load_state_dict(checkpoint["model_state"])
    elif best_checkpoint_path is not None and best_checkpoint_path.exists():
        checkpoint = _load_checkpoint(best_checkpoint_path, map_location=config.device)
        model.load_state_dict(checkpoint["model_state"])

    return {
        "model": model,
        "history": history,
        "label_to_index": label_to_index,
        "labels": labels_list,
        "validation_used": validation_used,
        "train_size": int(train_idx.shape[0]),
        "validation_size": int(val_idx.shape[0]),
        "best_epoch": int(best_epoch),
        "best_metric": float(best_metric),
        "checkpoint_dir": str(config.checkpoint_dir) if config.checkpoint_dir is not None else None,
        "best_checkpoint": str(best_checkpoint_path) if best_checkpoint_path is not None else None,
        "last_checkpoint": str(last_checkpoint_path) if last_checkpoint_path is not None else None,
        "monitor_metric_name": config.monitor_metric,
        "checkpoint_policy": config.checkpoint_policy,
        "balanced_sampler": bool(config.balanced_sampler),
        "group_balanced_sampler": bool(config.group_balanced_sampler),
        "class_balance_strategy": class_balance_strategy,
        "risk_objective": config.risk_objective,
        "tail_fraction": float(config.tail_fraction),
        "tail_weight": float(config.tail_weight),
        "training_group_count": optimization_group_count,
        "optimization_group_count": optimization_group_count,
        "validation_group_count": validation_group_count,
        "outer_train_group_count": outer_train_group_count,
        "validation_split": split.to_dict(),
        "amp_enabled": amp_enabled,
        "amp_dtype": config.amp_dtype if amp_enabled else None,
        "tf32": bool(config.tf32 and str(config.device).startswith("cuda")),
    }


def predict_torch_classifier(
    model: Any,
    X: np.ndarray,
    *,
    labels: Sequence[int],
    batch_size: int,
    device: str,
    num_workers: int = 0,
    pin_memory: bool = False,
    amp: bool = False,
    amp_dtype: str = "float16",
) -> tuple[np.ndarray, np.ndarray]:
    """Predict labels and probability scores for a trained torch classifier."""

    torch = require_torch()
    model.eval()
    amp_enabled = bool(amp and str(device).startswith("cuda"))
    autocast_dtype = _resolve_amp_dtype(torch, amp_dtype)
    probabilities = []
    dataset = torch.utils.data.TensorDataset(torch.as_tensor(X, dtype=torch.float32))
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=bool(num_workers > 0),
    )
    with torch.no_grad():
        for (X_batch,) in loader:
            with _autocast(torch, enabled=amp_enabled, dtype=autocast_dtype):
                logits = model(X_batch.to(device, non_blocking=True))
            probabilities.append(torch.softmax(logits.float(), dim=1).detach().cpu().numpy())
    y_score = np.vstack(probabilities).astype(np.float32)
    label_array = np.asarray([int(label) for label in labels], dtype=np.int64)
    y_pred = label_array[y_score.argmax(axis=1)]
    return y_pred, y_score


def _train_val_indices(
    y_encoded: np.ndarray,
    *,
    val_fraction: float,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray, bool]:
    indices = np.arange(y_encoded.shape[0])
    if val_fraction <= 0 or y_encoded.shape[0] < 10:
        return indices, np.empty((0,), dtype=int), False
    values, counts = np.unique(y_encoded, return_counts=True)
    if values.size < 2 or np.any(counts < 2):
        return indices, np.empty((0,), dtype=int), False
    val_size = max(int(round(y_encoded.shape[0] * val_fraction)), values.size)
    if val_size >= y_encoded.shape[0]:
        return indices, np.empty((0,), dtype=int), False
    train_idx, val_idx = train_test_split(
        indices,
        test_size=val_size,
        random_state=random_state,
        stratify=y_encoded,
    )
    return np.asarray(train_idx, dtype=int), np.asarray(val_idx, dtype=int), True


def _make_loader(
    X: np.ndarray,
    y_encoded: np.ndarray,
    indices: np.ndarray,
    *,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    pin_memory: bool,
    seed: int,
    balanced_sampler: bool,
    group_encoded: np.ndarray | None = None,
    group_balanced_sampler: bool = False,
) -> Any:
    torch = require_torch()
    X_tensor = torch.as_tensor(X[indices], dtype=torch.float32)
    y_tensor = torch.as_tensor(y_encoded[indices], dtype=torch.long)
    if group_encoded is not None:
        group_tensor = torch.as_tensor(group_encoded[indices], dtype=torch.long)
        dataset = torch.utils.data.TensorDataset(X_tensor, y_tensor, group_tensor)
    else:
        dataset = torch.utils.data.TensorDataset(X_tensor, y_tensor)
    generator = torch.Generator()
    generator.manual_seed(seed)
    sampler = None
    if balanced_sampler and shuffle:
        sampler = _balanced_sampler(torch, y_encoded[indices], generator=generator)
    elif group_balanced_sampler and shuffle:
        if group_encoded is None:
            raise ValueError("group_balanced_sampler requires group ids")
        sampler = _group_balanced_sampler(
            torch,
            group_encoded[indices],
            y_encoded[indices],
            generator=generator,
        )
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=bool(shuffle and sampler is None),
        sampler=sampler,
        generator=generator if shuffle and sampler is None else None,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=bool(num_workers > 0),
    )


def _balanced_sampler(torch: Any, y_encoded: np.ndarray, *, generator: Any) -> Any:
    labels = np.asarray(y_encoded, dtype=np.int64)
    counts = np.bincount(labels).astype(np.float32)
    weights = np.zeros_like(labels, dtype=np.float32)
    for label, count in enumerate(counts):
        if count > 0:
            weights[labels == label] = 1.0 / count
    return torch.utils.data.WeightedRandomSampler(
        weights=torch.as_tensor(weights, dtype=torch.double),
        num_samples=int(labels.shape[0]),
        replacement=True,
        generator=generator,
    )


def _group_balanced_sampler(
    torch: Any,
    group_encoded: np.ndarray,
    y_encoded: np.ndarray,
    *,
    generator: Any,
) -> Any:
    weights = _group_class_sample_weights(group_encoded, y_encoded)
    return torch.utils.data.WeightedRandomSampler(
        weights=torch.as_tensor(weights, dtype=torch.double),
        num_samples=int(weights.shape[0]),
        replacement=True,
        generator=generator,
    )


def _group_class_sample_weights(group_encoded: np.ndarray, y_encoded: np.ndarray) -> np.ndarray:
    groups = np.asarray(group_encoded, dtype=np.int64)
    labels = np.asarray(y_encoded, dtype=np.int64)
    if groups.shape != labels.shape:
        raise ValueError("group and class ids must have equal shape")
    weights = np.zeros(groups.shape[0], dtype=np.float64)
    cells = np.stack([groups, labels], axis=1)
    _, inverse, counts = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    weights[:] = 1.0 / counts[inverse]
    return weights


def _weighted_cross_entropy(y_encoded: np.ndarray, n_classes: int, *, device: str) -> Any:
    torch = require_torch()
    counts = np.bincount(y_encoded, minlength=n_classes).astype(np.float32)
    weights = np.zeros(n_classes, dtype=np.float32)
    present = counts > 0
    if np.any(present):
        weights[present] = counts[present].sum() / counts[present]
        weights[present] = weights[present] / np.maximum(weights[present].mean(), 1e-6)
    weights[~present] = 0.0
    return torch.nn.CrossEntropyLoss(weight=torch.as_tensor(weights, dtype=torch.float32, device=device))


def _train_one_epoch(
    model: Any,
    loader: Any,
    criterion: Any,
    optimizer: Any,
    scaler: Any,
    *,
    device: str,
    amp_enabled: bool,
    amp_dtype: Any,
    grad_accum_steps: int,
    risk_objective: str,
    tail_fraction: float,
    tail_weight: float,
    group_names: list[str],
) -> dict[str, float]:
    torch = require_torch()
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total_loss = 0.0
    total_items = 0
    correct = 0
    y_true_parts = []
    y_pred_parts = []
    group_parts = []
    loss_parts = []
    for step, batch in enumerate(loader, start=1):
        X_batch, y_batch, group_batch = _unpack_batch(batch)
        X_batch = X_batch.to(device, non_blocking=True)
        y_batch = y_batch.to(device, non_blocking=True)
        if group_batch is not None:
            group_batch = group_batch.to(device, non_blocking=True)
        with _autocast(torch, enabled=amp_enabled, dtype=amp_dtype):
            logits = model(X_batch)
            loss, loss_details = _compute_training_loss(
                logits,
                y_batch,
                group_batch,
                criterion=criterion,
                risk_objective=risk_objective,
                tail_fraction=tail_fraction,
                tail_weight=tail_weight,
            )
            scaled_loss = loss / grad_accum_steps
        scaler.scale(scaled_loss).backward()
        if step % grad_accum_steps == 0 or step == len(loader):
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
        total_loss += float(loss.detach().cpu()) * int(y_batch.numel())
        total_items += int(y_batch.numel())
        pred = logits.argmax(dim=1)
        correct += int((pred == y_batch).sum().detach().cpu())
        y_true_parts.append(y_batch.detach().cpu().numpy())
        y_pred_parts.append(pred.detach().cpu().numpy())
        if group_batch is not None:
            group_parts.append(group_batch.detach().cpu().numpy())
            loss_parts.append(loss_details["per_sample_loss"].detach().float().cpu().numpy())
    stats = {
        "loss": total_loss / max(total_items, 1),
        "accuracy": correct / max(total_items, 1),
        **_epoch_classification_stats(y_true_parts, y_pred_parts),
    }
    stats.update(
        _subject_epoch_loss_diagnostics(
            y_true_parts=y_true_parts,
            group_parts=group_parts,
            loss_parts=loss_parts,
            group_names=group_names,
            tail_fraction=tail_fraction,
        )
    )
    return stats


def _evaluate(
    model: Any,
    loader: Any,
    criterion: Any,
    *,
    device: str,
    amp_enabled: bool,
    amp_dtype: Any,
    risk_objective: str,
    tail_fraction: float,
    tail_weight: float,
    group_names: list[str],
) -> dict[str, float]:
    torch = require_torch()
    model.eval()
    total_loss = 0.0
    total_items = 0
    correct = 0
    y_true_parts = []
    y_pred_parts = []
    group_parts = []
    loss_parts = []
    with torch.no_grad():
        for batch in loader:
            X_batch, y_batch, group_batch = _unpack_batch(batch)
            X_batch = X_batch.to(device, non_blocking=True)
            y_batch = y_batch.to(device, non_blocking=True)
            if group_batch is not None:
                group_batch = group_batch.to(device, non_blocking=True)
            with _autocast(torch, enabled=amp_enabled, dtype=amp_dtype):
                logits = model(X_batch)
                loss, loss_details = _compute_training_loss(
                    logits,
                    y_batch,
                    group_batch,
                    criterion=criterion,
                    risk_objective=risk_objective,
                    tail_fraction=tail_fraction,
                    tail_weight=tail_weight,
                )
            total_loss += float(loss.detach().cpu()) * int(y_batch.numel())
            total_items += int(y_batch.numel())
            pred = logits.argmax(dim=1)
            correct += int((pred == y_batch).sum().detach().cpu())
            y_true_parts.append(y_batch.detach().cpu().numpy())
            y_pred_parts.append(pred.detach().cpu().numpy())
            if group_batch is not None:
                group_parts.append(group_batch.detach().cpu().numpy())
                loss_parts.append(loss_details["per_sample_loss"].detach().float().cpu().numpy())
    stats = {
        "loss": total_loss / max(total_items, 1),
        "accuracy": correct / max(total_items, 1),
        **_epoch_classification_stats(y_true_parts, y_pred_parts),
    }
    stats.update(
        _subject_epoch_loss_diagnostics(
            y_true_parts=y_true_parts,
            group_parts=group_parts,
            loss_parts=loss_parts,
            group_names=group_names,
            tail_fraction=tail_fraction,
        )
    )
    return stats


def _encode_groups(groups: Sequence[str] | None, *, expected_size: int) -> tuple[np.ndarray | None, list[str]]:
    if groups is None:
        return None, []
    values = np.asarray([str(group) for group in groups])
    if values.shape[0] != expected_size:
        raise ValueError("groups must have one value per training item")
    names = sorted(np.unique(values).tolist())
    name_to_index = {name: index for index, name in enumerate(names)}
    encoded = np.asarray([name_to_index[str(value)] for value in values], dtype=np.int64)
    return encoded, names


def _unpack_batch(batch: Any) -> tuple[Any, Any, Any | None]:
    if len(batch) == 2:
        return batch[0], batch[1], None
    if len(batch) == 3:
        return batch[0], batch[1], batch[2]
    raise ValueError(f"unexpected training batch length: {len(batch)}")


def _compute_training_loss(
    logits: Any,
    targets: Any,
    group_ids: Any | None,
    *,
    criterion: Any,
    risk_objective: str,
    tail_fraction: float,
    tail_weight: float,
) -> tuple[Any, dict[str, Any]]:
    torch = require_torch()
    if risk_objective == "window_weighted":
        if criterion is None:
            raise RuntimeError("window_weighted objective requires a criterion")
        loss = criterion(logits, targets)
        sample_weight = getattr(criterion, "weight", None)
        per_sample_loss = torch.nn.functional.cross_entropy(
            logits, targets, weight=sample_weight, reduction="none"
        )
        return loss, {"per_sample_loss": per_sample_loss}
    if group_ids is None:
        raise ValueError(f"{risk_objective} requires group ids in every batch")
    return subject_risk_loss(
        logits,
        targets,
        group_ids,
        objective=risk_objective,
        tail_fraction=tail_fraction,
        tail_weight=tail_weight,
    )


def _subject_epoch_loss_diagnostics(
    *,
    y_true_parts: list[np.ndarray],
    group_parts: list[np.ndarray],
    loss_parts: list[np.ndarray],
    group_names: list[str],
    tail_fraction: float,
) -> dict[str, Any]:
    if not group_parts or not loss_parts:
        return {}
    y_true = np.concatenate(y_true_parts).astype(np.int64)
    group_ids = np.concatenate(group_parts).astype(np.int64)
    losses = np.concatenate(loss_parts).astype(float)
    subject_losses: dict[str, float] = {}
    for group_id in sorted(np.unique(group_ids).tolist()):
        group_mask = group_ids == group_id
        class_means = [
            float(np.mean(losses[group_mask & (y_true == class_id)]))
            for class_id in sorted(np.unique(y_true[group_mask]).tolist())
        ]
        name = group_names[int(group_id)] if int(group_id) < len(group_names) else str(int(group_id))
        subject_losses[name] = float(np.mean(class_means))
    ordered = sorted(subject_losses.items(), key=lambda item: item[1], reverse=True)
    tail_count = max(1, int(np.ceil(len(ordered) * float(tail_fraction))))
    values = np.asarray(list(subject_losses.values()), dtype=float)
    return {
        "subject_balanced_loss": float(np.mean(values)),
        "tail_loss": float(np.mean([value for _, value in ordered[:tail_count]])),
        "subject_losses": subject_losses,
        "tail_subjects": [name for name, _ in ordered[:tail_count]],
    }


def _epoch_classification_stats(y_true_parts: list[np.ndarray], y_pred_parts: list[np.ndarray]) -> dict[str, Any]:
    if not y_true_parts:
        return {"balanced_accuracy": 0.0, "macro_f1": 0.0, "predicted_class_counts": {}}
    y_true = np.concatenate(y_true_parts).astype(np.int64)
    y_pred = np.concatenate(y_pred_parts).astype(np.int64)
    labels = sorted(set(y_true.tolist()) | set(y_pred.tolist()))
    recalls = []
    f1_scores = []
    predicted_counts = {}
    for label in labels:
        true_mask = y_true == label
        pred_mask = y_pred == label
        tp = int(np.sum(true_mask & pred_mask))
        fp = int(np.sum(~true_mask & pred_mask))
        fn = int(np.sum(true_mask & ~pred_mask))
        support = int(np.sum(true_mask))
        predicted_counts[str(int(label))] = int(np.sum(pred_mask))
        recalls.append(tp / support if support else 0.0)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1_scores.append(2.0 * precision * recall / (precision + recall) if (precision + recall) else 0.0)
    return {
        "balanced_accuracy": float(np.mean(recalls)) if recalls else 0.0,
        "macro_f1": float(np.mean(f1_scores)) if f1_scores else 0.0,
        "predicted_class_counts": predicted_counts,
    }


def _monitor_value(stats: dict[str, Any], metric: str) -> float:
    value = float(stats["loss"]) if metric == "loss" else float(stats[metric])
    return -value if metric == "loss" else value


def _format_epoch_record(record: dict[str, Any], *, total_epochs: int) -> str:
    def metric(name: str) -> str:
        value = record.get(name)
        return "n/a" if value is None else f"{float(value):.4f}"

    return (
        f"epoch={record['epoch']}/{total_epochs} "
        f"train(loss={metric('train_loss')} acc={metric('train_accuracy')} "
        f"bacc={metric('train_balanced_accuracy')} f1={metric('train_macro_f1')} "
        f"pred={record['train_predicted_class_counts']}) "
        f"val(loss={metric('val_loss')} acc={metric('val_accuracy')} "
        f"bacc={metric('val_balanced_accuracy')} f1={metric('val_macro_f1')} "
        f"pred={record['val_predicted_class_counts']}) "
        f"monitor={record['monitor_metric_name']}:{record['monitor_metric']:.4f} "
        f"best={record['best_so_far']} seconds={record['epoch_seconds']:.2f} "
        f"gpu_peak_mb={metric('gpu_peak_memory_mb')}"
    )


def _save_checkpoint(
    path: Path,
    *,
    model: Any,
    optimizer: Any,
    scaler: Any,
    epoch: int,
    best_epoch: int,
    best_metric: float,
    history: list[dict[str, Any]],
    labels: list[int],
) -> None:
    torch = require_torch()
    torch.save(
        {
            "epoch": int(epoch),
            "best_epoch": int(best_epoch),
            "best_metric": float(best_metric),
            "history": history,
            "labels": labels,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scaler_state": scaler.state_dict(),
        },
        path,
    )


def _make_grad_scaler(torch: Any, *, enabled: bool) -> Any:
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        try:
            return torch.amp.GradScaler("cuda", enabled=enabled)
        except TypeError:  # pragma: no cover - older torch compatibility
            return torch.amp.GradScaler(enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def _resolve_amp_dtype(torch: Any, amp_dtype: str) -> Any:
    return torch.bfloat16 if amp_dtype == "bfloat16" else torch.float16


def _configure_cuda_math(torch: Any, *, device: str, tf32: bool) -> None:
    if not str(device).startswith("cuda"):
        return
    torch.backends.cuda.matmul.allow_tf32 = bool(tf32)
    torch.backends.cudnn.allow_tf32 = bool(tf32)
    if tf32 and hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")


def _autocast(torch: Any, *, enabled: bool, dtype: Any) -> Any:
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        try:
            return torch.amp.autocast("cuda", enabled=enabled, dtype=dtype)
        except TypeError:  # pragma: no cover - older torch compatibility
            return torch.cuda.amp.autocast(enabled=enabled, dtype=dtype)
    return torch.cuda.amp.autocast(enabled=enabled, dtype=dtype)


def _load_checkpoint(path: Path, *, map_location: str) -> dict[str, Any]:
    torch = require_torch()
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:  # pragma: no cover - older torch compatibility
        return torch.load(path, map_location=map_location)
