"""Lightweight CNN/LSTM baselines for raw fNIRS window sequences."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from src.data.label_protocol import load_nitrc_recording
from src.data.windowing import WindowLabel, WindowSpec, generate_window_labels
from src.evaluation.loso import resolve_record_path
from src.models.baselines import stratified_sample_indices


DEEP_BASELINE_MODEL_NAMES = ("cnn", "lstm")


@dataclass(frozen=True)
class SequenceWindowMatrix:
    X: np.ndarray
    y: np.ndarray
    metadata: list[dict[str, Any]]
    records_loaded: int
    windows_loaded: int
    feature_names: list[str]

    def summary(self) -> dict[str, Any]:
        values, counts = np.unique(self.y, return_counts=True) if self.y.size else ([], [])
        return {
            "records_loaded": int(self.records_loaded),
            "windows_loaded": int(self.windows_loaded),
            "shape": list(self.X.shape),
            "class_counts": {str(int(label)): int(count) for label, count in zip(values, counts)},
        }


def require_torch() -> Any:
    """Import torch lazily so traditional baselines do not require it."""

    try:
        import torch
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise RuntimeError(
            "PyTorch is required for CNN/LSTM baselines. Install it per docs/experiments/server_runbook.md."
        ) from exc
    return torch


def set_torch_seed(seed: int) -> None:
    torch = require_torch()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_sequence_feature_names(n_channels: int) -> list[str]:
    return [f"hbo_ch{idx + 1:02d}" for idx in range(n_channels)] + [
        f"hbr_ch{idx + 1:02d}" for idx in range(n_channels)
    ]


def extract_window_sequences(recording_path: Path, spec: WindowSpec) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], list[str]]:
    """Extract raw HbO/HbR windows shaped windows x time x features."""

    recording = load_nitrc_recording(recording_path)
    windows = generate_window_labels(recording.labels, spec)
    feature_names = make_sequence_feature_names(recording.channels)
    if not windows:
        return (
            np.empty((0, spec.window_size_samples, recording.channels * 2), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
            [],
            feature_names,
        )

    rows = []
    labels = []
    metadata = []
    for window in windows:
        hbo = recording.hbo[window.start : window.end]
        hbr = recording.hbr[window.start : window.end]
        rows.append(np.concatenate([hbo, hbr], axis=1))
        labels.append(window.label)
        metadata.append(_window_metadata(recording_path, recording.subject_id, recording.session_id, window))

    return (
        np.asarray(rows, dtype=np.float32),
        np.asarray(labels, dtype=np.int64),
        metadata,
        feature_names,
    )


def build_nitrc_sequence_matrix(
    record_paths: Sequence[str | Path],
    *,
    spec: WindowSpec,
    project_root: Path,
    raw_root: Path | None = None,
    max_records: int | None = None,
    max_windows_per_record: int | None = None,
    random_state: int = 2026,
) -> SequenceWindowMatrix:
    """Load NITRC records as raw sequence windows."""

    rng = np.random.default_rng(random_state)
    selected_records = list(record_paths)
    if max_records is not None:
        selected_records = selected_records[:max_records]

    X_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    metadata: list[dict[str, Any]] = []
    feature_names: list[str] | None = None
    for record in selected_records:
        path = resolve_record_path(record, project_root=project_root, raw_root=raw_root)
        X_record, y_record, meta_record, names = extract_window_sequences(path, spec)
        if feature_names is None:
            feature_names = names
        if max_windows_per_record is not None and y_record.shape[0] > max_windows_per_record:
            indices = stratified_sample_indices(y_record, max_windows_per_record, rng)
            X_record = X_record[indices]
            y_record = y_record[indices]
            meta_record = [meta_record[int(index)] for index in indices]
        X_parts.append(X_record)
        y_parts.append(y_record)
        metadata.extend(meta_record)

    if not X_parts:
        names = feature_names or []
        return SequenceWindowMatrix(
            X=np.empty((0, spec.window_size_samples, len(names)), dtype=np.float32),
            y=np.empty((0,), dtype=np.int64),
            metadata=[],
            records_loaded=0,
            windows_loaded=0,
            feature_names=names,
        )

    X = np.vstack(X_parts).astype(np.float32)
    y = np.concatenate(y_parts).astype(np.int64)
    return SequenceWindowMatrix(
        X=X,
        y=y,
        metadata=metadata,
        records_loaded=len(selected_records),
        windows_loaded=int(y.shape[0]),
        feature_names=feature_names or [],
    )


def build_torch_model(model_name: str, *, n_features: int, n_classes: int, hidden_size: int = 64) -> Any:
    """Create a small deep baseline model."""

    torch = require_torch()
    nn = torch.nn

    class CnnBaseline(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv1d(n_features, 32, kernel_size=7, padding=3),
                nn.BatchNorm1d(32),
                nn.ReLU(),
                nn.MaxPool1d(kernel_size=2),
                nn.Conv1d(32, 64, kernel_size=5, padding=2),
                nn.BatchNorm1d(64),
                nn.ReLU(),
                nn.AdaptiveAvgPool1d(1),
            )
            self.head = nn.Linear(64, n_classes)

        def forward(self, x: Any) -> Any:
            x = x.transpose(1, 2)
            x = self.net(x).squeeze(-1)
            return self.head(x)

    class LstmBaseline(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lstm = nn.LSTM(
                input_size=n_features,
                hidden_size=hidden_size,
                num_layers=1,
                batch_first=True,
                bidirectional=True,
            )
            self.head = nn.Linear(hidden_size * 2, n_classes)

        def forward(self, x: Any) -> Any:
            _, (hidden, _) = self.lstm(x)
            features = torch.cat([hidden[-2], hidden[-1]], dim=1)
            return self.head(features)

    if model_name == "cnn":
        return CnnBaseline()
    if model_name == "lstm":
        return LstmBaseline()
    raise ValueError(f"unsupported deep baseline model: {model_name}")


def train_torch_classifier(
    model: Any,
    X_train: np.ndarray,
    y_train: np.ndarray,
    *,
    labels: Sequence[int],
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    device: str,
    random_state: int,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> dict[str, Any]:
    """Train for a fixed number of epochs without looking at the test fold."""

    torch = require_torch()
    set_torch_seed(random_state)
    label_to_index = {int(label): idx for idx, label in enumerate(labels)}
    y_encoded = np.asarray([label_to_index[int(label)] for label in y_train], dtype=np.int64)

    model = model.to(device)
    X_tensor = torch.as_tensor(X_train, dtype=torch.float32)
    y_tensor = torch.as_tensor(y_encoded, dtype=torch.long)
    dataset = torch.utils.data.TensorDataset(X_tensor, y_tensor)
    generator = torch.Generator()
    generator.manual_seed(random_state)
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=bool(num_workers > 0),
    )

    counts = np.bincount(y_encoded, minlength=len(labels)).astype(np.float32)
    weights = counts.sum() / np.maximum(counts, 1.0)
    weights = weights / weights.mean()
    criterion = torch.nn.CrossEntropyLoss(weight=torch.as_tensor(weights, dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total_items = 0
        correct = 0
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach().cpu()) * int(y_batch.numel())
            total_items += int(y_batch.numel())
            correct += int((logits.argmax(dim=1) == y_batch).sum().detach().cpu())
        history.append(
            {
                "epoch": epoch,
                "train_loss": total_loss / max(total_items, 1),
                "train_accuracy": correct / max(total_items, 1),
            }
        )
    return {"model": model, "history": history, "label_to_index": label_to_index}


def predict_torch_classifier(
    model: Any,
    X: np.ndarray,
    *,
    labels: Sequence[int],
    batch_size: int,
    device: str,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict labels and probabilities for a trained torch classifier."""

    torch = require_torch()
    model.eval()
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
            logits = model(X_batch.to(device))
            probabilities.append(torch.softmax(logits.float(), dim=1).detach().cpu().numpy())
    y_score = np.vstack(probabilities).astype(np.float32)
    label_array = np.asarray([int(label) for label in labels], dtype=np.int64)
    y_pred = label_array[y_score.argmax(axis=1)]
    return y_pred, y_score


def _window_metadata(path: Path, subject: str, session: str, window: WindowLabel) -> dict[str, Any]:
    return {
        "record": path.as_posix(),
        "subject": subject,
        "session": session,
        "start": int(window.start),
        "end": int(window.end),
        "label": int(window.label),
        "center_label": int(window.center_label),
        "majority_label": int(window.majority_label),
        "majority_ratio": float(window.majority_ratio),
    }
