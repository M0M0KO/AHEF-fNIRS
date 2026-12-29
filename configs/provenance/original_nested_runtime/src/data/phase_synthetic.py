"""Known-lag synthetic fNIRS events for the V10 mechanism gate."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.data.hemodynamic_events import canonical_hrf


@dataclass(frozen=True)
class KnownLagSyntheticEvents:
    raw: np.ndarray
    labels: np.ndarray
    patient_ids: np.ndarray
    event_ids: np.ndarray
    true_lag_seconds: np.ndarray
    sampling_rate_hz: float

    def __post_init__(self) -> None:
        raw = np.asarray(self.raw)
        events = raw.shape[0] if raw.ndim == 4 else -1
        if raw.ndim != 4 or raw.shape[1] != 2:
            raise ValueError("raw must be events x 2 x channels x time")
        for values in (self.labels, self.patient_ids, self.event_ids, self.true_lag_seconds):
            if np.asarray(values).shape != (events,):
                raise ValueError("synthetic metadata must contain one value per event")
        if not np.isfinite(raw).all() or not np.isfinite(self.true_lag_seconds).all():
            raise ValueError("synthetic events contain non-finite values")

    @property
    def n_channels(self) -> int:
        return int(self.raw.shape[2])

    @property
    def time_steps(self) -> int:
        return int(self.raw.shape[3])


def make_known_lag_synthetic_events(
    *,
    seed: int = 2024,
    n_patients: int = 9,
    n_classes: int = 3,
    events_per_patient_class: int = 6,
    n_channels: int = 9,
    time_steps: int = 30,
    sampling_rate_hz: float = 2.0,
    lag_seconds: tuple[float, ...] = (0.0, 2.0, 4.0),
    noise_std: float = 0.025,
) -> KnownLagSyntheticEvents:
    """Create spatially class-coded responses with patient-specific HRF delay."""

    if n_patients < 4 or n_classes < 2:
        raise ValueError("synthetic gate requires at least four patients and two classes")
    if events_per_patient_class < 2 or n_channels < n_classes:
        raise ValueError("synthetic gate requires repeated events and at least one channel per class")
    if len(lag_seconds) != 3:
        raise ValueError("known-lag gate expects the frozen three-delay bank")
    rng = np.random.default_rng(seed)
    times = np.arange(time_steps, dtype=np.float64) / float(sampling_rate_hz)
    raw_rows: list[np.ndarray] = []
    labels: list[int] = []
    patients: list[str] = []
    event_ids: list[str] = []
    lags: list[float] = []

    channel_grid = np.linspace(-1.0, 1.0, n_channels, dtype=np.float64)
    for patient_index in range(n_patients):
        patient_id = f"SYN-P{patient_index + 1:02d}"
        lag = float(lag_seconds[patient_index % len(lag_seconds)])
        hrf = canonical_hrf(times, delay_s=lag).astype(np.float64)
        hrf /= max(float(np.max(np.abs(hrf))), 1e-12)
        patient_scale = 0.80 + 0.08 * (patient_index % 5)
        patient_drift = 0.025 * np.sin(
            2.0 * np.pi * (times / max(times[-1], 1.0) + patient_index / n_patients)
        )
        for label in range(n_classes):
            spatial = np.full(n_channels, 0.20, dtype=np.float64)
            spatial[np.arange(n_channels) % n_classes == label] = 1.0
            spatial += 0.04 * channel_grid * (label + 1)
            for repeat in range(events_per_patient_class):
                amplitude = patient_scale * (0.92 + 0.16 * rng.random())
                hbo = amplitude * spatial[:, None] * hrf[None, :]
                hbr = -0.45 * amplitude * spatial[:, None] * hrf[None, :]
                common = patient_drift[None, :] * (1.0 + 0.05 * channel_grid[:, None])
                hbo = hbo + common + rng.normal(0.0, noise_std, hbo.shape)
                hbr = hbr + 0.6 * common + rng.normal(0.0, noise_std, hbr.shape)
                raw_rows.append(np.stack([hbo, hbr]).astype(np.float32))
                labels.append(label)
                patients.append(patient_id)
                event_ids.append(f"{patient_id}-C{label}-E{repeat:02d}")
                lags.append(lag)
    return KnownLagSyntheticEvents(
        raw=np.stack(raw_rows).astype(np.float32),
        labels=np.asarray(labels, dtype=np.int64),
        patient_ids=np.asarray(patients, dtype=str),
        event_ids=np.asarray(event_ids, dtype=str),
        true_lag_seconds=np.asarray(lags, dtype=np.float32),
        sampling_rate_hz=float(sampling_rate_hz),
    )


def make_bimodal_synthetic_event(
    *,
    n_channels: int = 4,
    time_steps: int = 30,
    sampling_rate_hz: float = 2.0,
    delays_s: tuple[float, float] = (0.0, 4.0),
) -> np.ndarray:
    """Return one finite ambiguous response for bounded-soft-lag testing."""

    times = np.arange(time_steps, dtype=np.float64) / float(sampling_rate_hz)
    response = sum(canonical_hrf(times, delay_s=delay).astype(np.float64) for delay in delays_s)
    response /= max(float(np.max(np.abs(response))), 1e-12)
    spatial = np.linspace(0.8, 1.2, n_channels, dtype=np.float64)
    hbo = spatial[:, None] * response[None, :]
    hbr = -0.45 * hbo
    return np.stack([hbo, hbr])[None].astype(np.float32)
