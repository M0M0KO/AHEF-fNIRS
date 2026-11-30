"""Leakage-controlled trainer for multiscale TCN activation-laterality TCN models."""

from __future__ import annotations

import hashlib
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, f1_score
from torch.utils.data import DataLoader, TensorDataset

from src.evaluation.factorized_laterality import conditional_laterality_metrics
from src.evaluation.probability_metrics import metrics_from_probabilities
from src.models.factorized_laterality_tcn import FactorizedLateralityTCN
from src.training.factorized_laterality import (
    FactorizedClassWeights,
    build_factorized_class_weights,
    compute_factorized_laterality_loss,
)


@dataclass(frozen=True)
class FactorizedTrainingConfig:
    epochs: int = 80
    min_epochs: int = 20
    patience: int = 12
    batch_size: int = 128
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    gradient_clip_norm: float = 1.0
    seed: int = 2024
    device: str = "cpu"
    amp: bool = False
    amp_dtype: str = "bfloat16"
    tf32: bool = False
    num_workers: int = 0
    pin_memory: bool = False
    min_delta: float = 0.0
    checkpoint_dir: Path | None = None
    resume: bool = False

    def __post_init__(self) -> None:
        if self.epochs < 1:
            raise ValueError("epochs must be positive")
        if self.min_epochs < 1 or self.min_epochs > self.epochs:
            raise ValueError("min_epochs must lie in [1, epochs]")
        if self.patience < 1 or self.batch_size < 1:
            raise ValueError("patience and batch_size must be positive")
        if self.learning_rate <= 0.0 or self.weight_decay < 0.0:
            raise ValueError("learning_rate must be positive and weight_decay non-negative")
        if self.gradient_clip_norm <= 0.0:
            raise ValueError("gradient_clip_norm must be positive")
        if self.amp_dtype not in {"float16", "bfloat16"}:
            raise ValueError("amp_dtype must be float16 or bfloat16")
        if self.num_workers < 0 or self.min_delta < 0.0:
            raise ValueError("num_workers and min_delta cannot be negative")

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["checkpoint_dir"] = (
            self.checkpoint_dir.as_posix() if self.checkpoint_dir is not None else None
        )
        return payload


@dataclass(frozen=True)
class FactorizedArrays:
    raw: np.ndarray
    labels: np.ndarray
    patient_ids: np.ndarray | None = None
    event_ids: np.ndarray | None = None

    def __post_init__(self) -> None:
        raw = np.asarray(self.raw)
        labels = np.asarray(self.labels)
        if raw.ndim != 4 or raw.shape[1] != 2:
            raise ValueError("raw must be events x 2 x channels x time")
        if labels.shape != (raw.shape[0],) or raw.shape[0] < 1:
            raise ValueError("labels must contain one item per non-empty raw event")
        if self.patient_ids is not None and np.asarray(self.patient_ids).shape != labels.shape:
            raise ValueError("patient_ids must contain one item per event")
        if self.event_ids is not None and np.asarray(self.event_ids).shape != labels.shape:
            raise ValueError("event_ids must contain one item per event")
        if not np.isfinite(raw).all():
            raise ValueError("raw contains non-finite values")
        if self.event_ids is not None:
            identifiers = np.asarray(self.event_ids).astype(str)
            if len(set(identifiers.tolist())) != identifiers.size:
                raise ValueError("event_ids must be unique within one array")

    @property
    def events(self) -> int:
        return int(np.asarray(self.labels).size)


def resolve_torch_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return device


def train_with_patient_validation(
    model: FactorizedLateralityTCN,
    train: FactorizedArrays,
    validation: FactorizedArrays,
    *,
    config: FactorizedTrainingConfig,
    run_contract_sha256: str,
) -> dict[str, Any]:
    """Select the epoch using source-inner patients only."""

    if not run_contract_sha256:
        raise ValueError("run_contract_sha256 is required")
    device = resolve_torch_device(config.device)
    _set_seed(config.seed, tf32=config.tf32)
    model = model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    weights = build_factorized_class_weights(
        train.labels,
        n_classes=model.config.n_classes,
        task_mode=model.config.task_mode,
    )
    scaler = _make_scaler(device=device, amp=config.amp, amp_dtype=config.amp_dtype)
    paths = _checkpoint_paths(config.checkpoint_dir)
    start_epoch = 1
    best_epoch = 0
    best_metric = -float("inf")
    stale_epochs = 0
    history: list[dict[str, Any]] = []
    if config.resume and paths is not None and paths["last"].is_file():
        checkpoint = _load_checkpoint(paths["last"], device=device)
        _validate_checkpoint(checkpoint, model=model, run_contract_sha256=run_contract_sha256)
        if checkpoint.get("mode") != "inner_selection":
            raise ValueError("resume checkpoint is not an inner-selection checkpoint")
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        if checkpoint.get("scaler_state"):
            scaler.load_state_dict(checkpoint["scaler_state"])
        _restore_rng_state(checkpoint.get("rng_state"))
        start_epoch = int(checkpoint["epoch"]) + 1
        best_epoch = int(checkpoint["best_epoch"])
        best_metric = float(checkpoint["best_metric"])
        stale_epochs = int(checkpoint["stale_epochs"])
        history = list(checkpoint["history"])

    stopped_early = False
    for epoch in range(start_epoch, config.epochs + 1):
        started = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        train_metrics = _train_epoch(
            model,
            train,
            optimizer=optimizer,
            scaler=scaler,
            class_weights=weights,
            config=config,
            device=device,
            epoch=epoch,
        )
        validation_metrics = evaluate_factorized_tcn(
            model,
            validation,
            batch_size=config.batch_size,
            device=device,
            amp=config.amp,
            amp_dtype=config.amp_dtype,
            class_weights=weights,
        )
        monitor = float(validation_metrics["selection_metric"])
        eligible = epoch >= config.min_epochs
        improved = eligible and monitor > best_metric + config.min_delta
        if improved:
            best_epoch = epoch
            best_metric = monitor
            stale_epochs = 0
        elif eligible:
            stale_epochs += 1
        else:
            stale_epochs = 0
        row = {
            "epoch": epoch,
            "train": train_metrics,
            "validation": validation_metrics,
            "monitor": monitor,
            "monitor_name": validation_metrics["selection_metric_name"],
            "selection_eligible": eligible,
            "best": improved,
            "seconds": time.perf_counter() - started,
            "gpu_peak_mb": (
                float(torch.cuda.max_memory_allocated(device) / (1024**2))
                if device.type == "cuda"
                else None
            ),
        }
        history.append(row)
        if paths is not None:
            state = _checkpoint_state(
                mode="inner_selection",
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                epoch=epoch,
                best_epoch=best_epoch,
                best_metric=best_metric,
                stale_epochs=stale_epochs,
                history=history,
                config=config,
                run_contract_sha256=run_contract_sha256,
            )
            _save_checkpoint(paths["last"], state)
            if improved:
                _save_checkpoint(paths["best"], state)
            _write_history(paths["history"], history)
        print(_epoch_line("inner", row), flush=True)
        if epoch >= config.min_epochs and stale_epochs >= config.patience:
            stopped_early = True
            break

    if best_epoch < 1:
        raise RuntimeError("inner selection did not produce a best epoch")
    if paths is not None and paths["best"].is_file():
        model.load_state_dict(_load_checkpoint(paths["best"], device=device)["model_state"])
    return {
        "mode": "inner_selection",
        "best_epoch": best_epoch,
        "best_metric": best_metric,
        "epochs_completed": len(history),
        "stopped_early": stopped_early,
        "history": history,
        "selection_scope": "source_inner_patients_only",
        "run_contract_sha256": run_contract_sha256,
        "checkpoint_paths": _paths_to_strings(paths),
    }


def refit_for_selected_epochs(
    model: FactorizedLateralityTCN,
    train: FactorizedArrays,
    *,
    selected_epochs: int,
    config: FactorizedTrainingConfig,
    run_contract_sha256: str,
) -> dict[str, Any]:
    """Restart and refit all outer-train patients for the selected epoch count."""

    if selected_epochs < 1 or selected_epochs > config.epochs:
        raise ValueError("selected_epochs must lie in [1, configured epochs]")
    device = resolve_torch_device(config.device)
    _set_seed(config.seed, tf32=config.tf32)
    model = model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    weights = build_factorized_class_weights(
        train.labels,
        n_classes=model.config.n_classes,
        task_mode=model.config.task_mode,
    )
    scaler = _make_scaler(device=device, amp=config.amp, amp_dtype=config.amp_dtype)
    paths = _checkpoint_paths(config.checkpoint_dir)
    start_epoch = 1
    history: list[dict[str, Any]] = []
    if config.resume and paths is not None and paths["last"].is_file():
        checkpoint = _load_checkpoint(paths["last"], device=device)
        _validate_checkpoint(checkpoint, model=model, run_contract_sha256=run_contract_sha256)
        if checkpoint.get("mode") != "outer_refit":
            raise ValueError("resume checkpoint is not an outer-refit checkpoint")
        if int(checkpoint.get("selected_epochs", -1)) != selected_epochs:
            raise ValueError("resume selected epoch count differs")
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        if checkpoint.get("scaler_state"):
            scaler.load_state_dict(checkpoint["scaler_state"])
        _restore_rng_state(checkpoint.get("rng_state"))
        start_epoch = int(checkpoint["epoch"]) + 1
        history = list(checkpoint["history"])

    for epoch in range(start_epoch, selected_epochs + 1):
        started = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        train_metrics = _train_epoch(
            model,
            train,
            optimizer=optimizer,
            scaler=scaler,
            class_weights=weights,
            config=config,
            device=device,
            epoch=epoch,
        )
        row = {
            "epoch": epoch,
            "train": train_metrics,
            "monitor": None,
            "monitor_name": None,
            "best": False,
            "seconds": time.perf_counter() - started,
            "gpu_peak_mb": (
                float(torch.cuda.max_memory_allocated(device) / (1024**2))
                if device.type == "cuda"
                else None
            ),
        }
        history.append(row)
        if paths is not None:
            state = _checkpoint_state(
                mode="outer_refit",
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                epoch=epoch,
                best_epoch=selected_epochs,
                best_metric=float("nan"),
                stale_epochs=0,
                history=history,
                config=config,
                run_contract_sha256=run_contract_sha256,
            )
            state["selected_epochs"] = selected_epochs
            _save_checkpoint(paths["last"], state)
            if epoch == selected_epochs:
                _save_checkpoint(paths["final"], state)
            _write_history(paths["history"], history)
        print(_epoch_line("refit", row), flush=True)
    if len(history) != selected_epochs:
        raise RuntimeError(
            f"outer refit expected {selected_epochs} epochs, observed {len(history)}"
        )
    return {
        "mode": "outer_refit",
        "selected_epochs": selected_epochs,
        "epochs_completed": len(history),
        "history": history,
        "selection_scope": "all_outer_train_patients_fixed_inner_selected_epoch",
        "run_contract_sha256": run_contract_sha256,
        "checkpoint_paths": _paths_to_strings(paths),
    }


def evaluate_factorized_tcn(
    model: FactorizedLateralityTCN,
    arrays: FactorizedArrays,
    *,
    batch_size: int,
    device: torch.device | str,
    amp: bool,
    amp_dtype: str,
    class_weights: FactorizedClassWeights | None = None,
) -> dict[str, Any]:
    return predict_factorized_tcn(
        model,
        arrays,
        batch_size=batch_size,
        device=device,
        amp=amp,
        amp_dtype=amp_dtype,
        include_loss=True,
        class_weights=class_weights,
    )["metrics"]


def predict_factorized_tcn(
    model: FactorizedLateralityTCN,
    arrays: FactorizedArrays,
    *,
    batch_size: int,
    device: torch.device | str,
    amp: bool,
    amp_dtype: str,
    include_loss: bool = False,
    class_weights: FactorizedClassWeights | None = None,
) -> dict[str, Any]:
    resolved = torch.device(device)
    model = model.to(resolved).eval()
    loader = _make_loader(arrays, batch_size=batch_size, shuffle=False, seed=0)
    probability_rows: list[np.ndarray] = []
    target_rows: list[np.ndarray] = []
    embedding_rows: list[np.ndarray] = []
    losses: list[tuple[int, dict[str, float | int | None]]] = []
    with torch.no_grad():
        for raw, targets in loader:
            raw = raw.to(resolved, non_blocking=True)
            targets = targets.to(resolved, non_blocking=True)
            with _autocast_context(resolved, enabled=amp, amp_dtype=amp_dtype):
                output = model(raw)
                if include_loss:
                    if class_weights is None:
                        raise ValueError("class_weights are required when include_loss=True")
                    loss = compute_factorized_laterality_loss(
                        model, output, targets, class_weights=class_weights
                    )
                    losses.append((int(targets.shape[0]), loss.detached_metrics()))
            probability_rows.append(output["probabilities"].float().cpu().numpy())
            target_rows.append(targets.cpu().numpy())
            embedding_rows.append(output["event_embedding"].float().cpu().numpy())
    probabilities = np.concatenate(probability_rows).astype(np.float32)
    targets = np.concatenate(target_rows).astype(np.int64)
    embeddings = np.concatenate(embedding_rows).astype(np.float32)
    metrics = _prediction_metrics(
        targets,
        probabilities,
        patient_ids=arrays.patient_ids,
        task_mode=model.config.task_mode,
    )
    if losses:
        metrics["loss"] = _weighted_loss_metrics(losses)
    return {
        "probabilities": probabilities,
        "labels": targets,
        "event_embeddings": embeddings,
        "metrics": metrics,
    }


def _train_epoch(
    model: FactorizedLateralityTCN,
    arrays: FactorizedArrays,
    *,
    optimizer: torch.optim.Optimizer,
    scaler: Any,
    class_weights: FactorizedClassWeights,
    config: FactorizedTrainingConfig,
    device: torch.device,
    epoch: int,
) -> dict[str, Any]:
    model.train()
    loader = _make_loader(
        arrays,
        batch_size=config.batch_size,
        shuffle=True,
        seed=config.seed + epoch,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
    )
    losses: list[tuple[int, dict[str, float | int | None]]] = []
    probabilities: list[np.ndarray] = []
    targets_all: list[np.ndarray] = []
    for raw, targets in loader:
        raw = raw.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with _autocast_context(device, enabled=config.amp, amp_dtype=config.amp_dtype):
            output = model(raw)
            loss = compute_factorized_laterality_loss(
                model, output, targets, class_weights=class_weights
            )
        scaler.scale(loss.total).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip_norm)
        scaler.step(optimizer)
        scaler.update()
        losses.append((int(targets.shape[0]), loss.detached_metrics()))
        probabilities.append(output["probabilities"].detach().float().cpu().numpy())
        targets_all.append(targets.detach().cpu().numpy())
    scores = np.concatenate(probabilities)
    targets_array = np.concatenate(targets_all)
    metrics = _prediction_metrics(
        targets_array,
        scores,
        patient_ids=None,
        task_mode=model.config.task_mode,
    )
    return {**metrics, "loss": _weighted_loss_metrics(losses)}


def _prediction_metrics(
    targets: np.ndarray,
    probabilities: np.ndarray,
    *,
    patient_ids: np.ndarray | None,
    task_mode: str,
) -> dict[str, Any]:
    classes = tuple(range(probabilities.shape[1]))
    metrics = metrics_from_probabilities(targets, probabilities, classes=classes)
    predicted = probabilities.argmax(axis=1)
    metrics["patient_equal_balanced_accuracy"] = _patient_equal_bacc(
        targets, predicted, patient_ids
    )
    if task_mode == "activation_and_laterality":
        conditional = conditional_laterality_metrics(
            targets,
            probabilities,
            classes=classes,
            left_label=1,
            right_label=2,
        )
        metrics["conditional_laterality"] = conditional
        metrics["patient_equal_conditional_laterality_bacc"] = _patient_equal_conditional_bacc(
            targets,
            probabilities,
            patient_ids,
        )
        metrics["selection_metric"] = float(
            0.5
            * (
                metrics["patient_equal_balanced_accuracy"]
                + metrics["patient_equal_conditional_laterality_bacc"]
            )
        )
        metrics["selection_metric_name"] = (
            "mean_patient_equal_overall_and_mi_only_laterality_bacc"
        )
    else:
        metrics["conditional_laterality"] = None
        metrics["patient_equal_conditional_laterality_bacc"] = metrics[
            "patient_equal_balanced_accuracy"
        ]
        metrics["selection_metric"] = metrics["patient_equal_balanced_accuracy"]
        metrics["selection_metric_name"] = "patient_equal_laterality_bacc"
    return metrics


def _patient_equal_bacc(
    labels: np.ndarray,
    predicted: np.ndarray,
    patient_ids: np.ndarray | None,
) -> float:
    if patient_ids is None:
        return float(balanced_accuracy_score(labels, predicted))
    groups = np.asarray(patient_ids).astype(str)
    return float(
        np.mean(
            [
                balanced_accuracy_score(labels[groups == patient], predicted[groups == patient])
                for patient in np.unique(groups)
            ]
        )
    )


def _patient_equal_conditional_bacc(
    labels: np.ndarray,
    probabilities: np.ndarray,
    patient_ids: np.ndarray | None,
) -> float:
    if patient_ids is None:
        return float(
            conditional_laterality_metrics(
                labels,
                probabilities,
                classes=(0, 1, 2),
                left_label=1,
                right_label=2,
            )["balanced_accuracy"]
        )
    groups = np.asarray(patient_ids).astype(str)
    values = []
    for patient in np.unique(groups):
        selected = groups == patient
        values.append(
            conditional_laterality_metrics(
                labels[selected],
                probabilities[selected],
                classes=(0, 1, 2),
                left_label=1,
                right_label=2,
            )["balanced_accuracy"]
        )
    return float(np.mean(values))


def _make_loader(
    arrays: FactorizedArrays,
    *,
    batch_size: int,
    shuffle: bool,
    seed: int,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> DataLoader:
    dataset = TensorDataset(
        torch.from_numpy(np.asarray(arrays.raw, dtype=np.float32)),
        torch.from_numpy(np.asarray(arrays.labels, dtype=np.int64)),
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=torch.Generator().manual_seed(seed),
        persistent_workers=bool(num_workers > 0),
    )


def _weighted_loss_metrics(
    rows: list[tuple[int, dict[str, float | int | None]]],
) -> dict[str, float | None]:
    total_items = sum(count for count, _ in rows)
    result: dict[str, float | None] = {}
    fields = (
        "total",
        "flat_classification",
        "activation",
        "laterality",
        "contrastive",
        "lambda_contrastive",
    )
    for field in fields:
        values = [(count, metrics[field]) for count, metrics in rows if metrics[field] is not None]
        result[field] = (
            float(sum(count * float(value) for count, value in values) / total_items)
            if values
            else None
        )
    result["mi_items"] = float(sum(int(metrics["mi_items"]) for _, metrics in rows))
    return result


def _set_seed(seed: int, *, tf32: bool) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = bool(tf32)
        torch.backends.cudnn.allow_tf32 = bool(tf32)


def _make_scaler(*, device: torch.device, amp: bool, amp_dtype: str) -> Any:
    enabled = bool(amp and device.type == "cuda" and amp_dtype == "float16")
    return torch.amp.GradScaler("cuda", enabled=enabled)


def _autocast_context(device: torch.device, *, enabled: bool, amp_dtype: str) -> Any:
    active = bool(enabled and device.type == "cuda")
    dtype = torch.bfloat16 if amp_dtype == "bfloat16" else torch.float16
    return torch.amp.autocast(device_type=device.type, enabled=active, dtype=dtype)


def _checkpoint_paths(directory: Path | None) -> dict[str, Path] | None:
    if directory is None:
        return None
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    return {
        "best": root / "best.pt",
        "last": root / "last.pt",
        "final": root / "final.pt",
        "history": root / "history.jsonl",
    }


def _checkpoint_state(
    *,
    mode: str,
    model: FactorizedLateralityTCN,
    optimizer: torch.optim.Optimizer,
    scaler: Any,
    epoch: int,
    best_epoch: int,
    best_metric: float,
    stale_epochs: int,
    history: list[dict[str, Any]],
    config: FactorizedTrainingConfig,
    run_contract_sha256: str,
) -> dict[str, Any]:
    return {
        "mode": mode,
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scaler_state": scaler.state_dict(),
        "best_epoch": best_epoch,
        "best_metric": best_metric,
        "stale_epochs": stale_epochs,
        "history": history,
        "training_config": config.to_dict(),
        "model_config": model.config.to_dict(),
        "run_contract_sha256": run_contract_sha256,
        "rng_state": _rng_state(),
    }


def _validate_checkpoint(
    checkpoint: dict[str, Any],
    *,
    model: FactorizedLateralityTCN,
    run_contract_sha256: str,
) -> None:
    if checkpoint.get("model_config") != model.config.to_dict():
        raise ValueError("resume checkpoint model config differs")
    if checkpoint.get("run_contract_sha256") != run_contract_sha256:
        raise ValueError("resume checkpoint run contract differs")


def _save_checkpoint(path: Path, state: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def _load_checkpoint(path: Path, *, device: torch.device) -> dict[str, Any]:
    return torch.load(path, map_location=device, weights_only=False)


def _write_history(path: Path, history: list[dict[str, Any]]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in history),
        encoding="utf-8",
    )
    temporary.replace(path)


def _rng_state() -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def _restore_rng_state(state: dict[str, Any] | None) -> None:
    if not state:
        return
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and state.get("cuda") is not None:
        torch.cuda.set_rng_state_all(state["cuda"])


def _epoch_line(mode: str, row: dict[str, Any]) -> str:
    train = row["train"]
    validation = row.get("validation")
    validation_text = (
        f" val_joint_bacc={validation['selection_metric']:.4f}"
        if validation is not None
        else ""
    )
    return (
        f"{mode} epoch={row['epoch']} loss={train['loss']['total']:.4f} "
        f"bacc={train['balanced_accuracy']:.4f} f1={train['macro_f1']:.4f}"
        f"{validation_text} best={row['best']} seconds={row['seconds']:.2f}"
    )


def _paths_to_strings(paths: dict[str, Path] | None) -> dict[str, str] | None:
    return {name: path.as_posix() for name, path in paths.items()} if paths else None


def stable_json_sha256(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
