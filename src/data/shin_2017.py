"""Audited fNIRS preprocessing and event protocol for Shin et al. 2017A."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.io import loadmat

from src.data.hemodynamic_events import (
    HemodynamicEventConfig,
    HemodynamicEventMatrix,
    event_statistic_features,
    fixed_hrf_features,
)


SHIN_MI_SESSION_INDICES = (0, 2, 4)
SHIN_CLASS_NAMES = ("LMI", "RMI")
SHIN_SUBJECTS = tuple(f"sub-{index:02d}" for index in range(1, 30))


@dataclass(frozen=True)
class ShinHemodynamicConfig:
    """Fixed raw-intensity repair, MBLL, filtering, and event settings."""

    wavelengths_nm: tuple[float, float] = (760.0, 850.0)
    partial_pathlength_factor: float = 6.0
    reference_channel_distance_m: float = 0.03
    maximum_nonpositive_fraction: float = 0.005
    low_frequency_hz: float = 0.01
    high_frequency_hz: float = 0.1
    filter_order: int = 6
    concentration_scale: float = 1e6
    event: HemodynamicEventConfig = HemodynamicEventConfig()

    def __post_init__(self) -> None:
        if len(self.wavelengths_nm) != 2 or any(value <= 0 for value in self.wavelengths_nm):
            raise ValueError("Shin preprocessing requires two positive wavelengths")
        if self.partial_pathlength_factor <= 0 or self.reference_channel_distance_m <= 0:
            raise ValueError("Shin MBLL pathlength settings must be positive")
        if not 0.0 <= self.maximum_nonpositive_fraction < 0.1:
            raise ValueError("maximum_nonpositive_fraction must lie in [0, 0.1)")
        if not 0.0 < self.low_frequency_hz < self.high_frequency_hz:
            raise ValueError("Shin filter band is invalid")
        if self.filter_order <= 0 or self.concentration_scale <= 0:
            raise ValueError("Shin filter order and concentration scale must be positive")

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["event"] = self.event.to_dict()
        return payload


@dataclass(frozen=True)
class ShinContinuousSession:
    subject_id: str
    session_index: int
    concentration: np.ndarray
    event_samples: np.ndarray
    labels: np.ndarray
    feature_names: list[str]
    sampling_rate_hz: float
    record_id: str
    qc: dict[str, Any]


def repair_nonpositive_intensity(
    intensity: np.ndarray,
    *,
    maximum_fraction: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Interpolate sparse nonpositive samples or reject the entire session."""

    matrix = np.asarray(intensity, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] < 2 or matrix.shape[1] < 2:
        raise ValueError("Shin intensity must be a non-empty time x wavelength matrix")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("Shin intensity contains non-finite values")
    repaired = matrix.copy()
    column_reports = []
    for column in range(repaired.shape[1]):
        bad = repaired[:, column] <= 0.0
        if not np.any(bad):
            continue
        fraction = float(np.mean(bad))
        if fraction > maximum_fraction:
            raise ValueError(
                f"Shin intensity column {column} has nonpositive fraction {fraction:.6f}, "
                f"above {maximum_fraction:.6f}"
            )
        good = ~bad
        if int(good.sum()) < 2:
            raise ValueError(f"Shin intensity column {column} has insufficient positive samples")
        repaired[bad, column] = np.interp(
            np.flatnonzero(bad),
            np.flatnonzero(good),
            repaired[good, column],
        )
        column_reports.append(
            {
                "column": int(column),
                "repaired_samples": int(bad.sum()),
                "fraction": fraction,
            }
        )
    if np.any(repaired <= 0.0) or not np.all(np.isfinite(repaired)):
        raise RuntimeError("Shin nonpositive repair did not yield finite positive intensity")
    return repaired, {
        "repaired_columns": len(column_reports),
        "repaired_samples": int(sum(item["repaired_samples"] for item in column_reports)),
        "maximum_repaired_fraction": float(
            max((item["fraction"] for item in column_reports), default=0.0)
        ),
        "columns": column_reports,
    }


def load_shin_subject_sessions(
    subject_dir: Path,
    *,
    config: ShinHemodynamicConfig | None = None,
    record_prefix: str | None = None,
) -> list[ShinContinuousSession]:
    """Load the three MI sessions for one subject and convert intensity to HbO/HbR."""

    cfg = config or ShinHemodynamicConfig()
    required = [subject_dir / name for name in ("cnt.mat", "mrk.mat", "mnt.mat")]
    missing = [path.name for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"{subject_dir}: missing {missing}")
    recordings = list(
        np.atleast_1d(
            loadmat(subject_dir / "cnt.mat", squeeze_me=True, struct_as_record=False)["cnt"]
        ).flat
    )
    markers = list(
        np.atleast_1d(
            loadmat(subject_dir / "mrk.mat", squeeze_me=True, struct_as_record=False)["mrk"]
        ).flat
    )
    montage = loadmat(subject_dir / "mnt.mat", squeeze_me=True, struct_as_record=False)["mnt"]
    if len(recordings) != 6 or len(markers) != 6:
        raise ValueError(f"{subject_dir.name} does not contain six synchronized sessions")
    subject_number = int(subject_dir.name.split()[-1])
    subject_id = f"sub-{subject_number:02d}"
    if subject_id not in SHIN_SUBJECTS:
        raise ValueError(f"unexpected Shin subject id: {subject_id}")
    prefix = record_prefix or subject_dir.resolve().as_posix()
    sessions = []
    for session_index in SHIN_MI_SESSION_INDICES:
        recording = recordings[session_index]
        marker = markers[session_index]
        if str(recording.title) != "MI":
            raise ValueError(f"{subject_id} session {session_index} is not MI")
        class_names = tuple(str(value) for value in np.atleast_1d(marker.className).flat)
        if class_names != SHIN_CLASS_NAMES:
            raise ValueError(f"{subject_id} session {session_index} classes are {class_names}")
        fs = float(recording.fs)
        if not np.isclose(fs, 10.0, atol=1e-12):
            raise ValueError(f"{subject_id} session {session_index} sampling rate is {fs}")
        intensity, repair = repair_nonpositive_intensity(
            np.asarray(recording.x, dtype=np.float64),
            maximum_fraction=cfg.maximum_nonpositive_fraction,
        )
        concentration, feature_names, geometry = intensity_to_haemoglobin(
            intensity,
            recording=recording,
            montage=montage,
            config=cfg,
        )
        marker_y = np.asarray(marker.y)
        if marker_y.shape != (2, 20):
            raise ValueError(f"{subject_id} session {session_index} marker shape is {marker_y.shape}")
        labels = np.argmax(marker_y, axis=0).astype(np.int64)
        event_samples = np.rint(np.asarray(marker.time, dtype=float) * fs / 1000.0).astype(np.int64)
        record_id = f"{prefix}/cnt.mat::session_{session_index}"
        sessions.append(
            ShinContinuousSession(
                subject_id=subject_id,
                session_index=session_index,
                concentration=concentration,
                event_samples=event_samples,
                labels=labels,
                feature_names=feature_names,
                sampling_rate_hz=fs,
                record_id=record_id,
                qc={"nonpositive_repair": repair, "geometry": geometry},
            )
        )
    return sessions


def intensity_to_haemoglobin(
    intensity: np.ndarray,
    *,
    recording: Any,
    montage: Any,
    config: ShinHemodynamicConfig,
) -> tuple[np.ndarray, list[str], dict[str, Any]]:
    """Use MNE optical density and MBLL with audited source-detector geometry."""

    try:
        import mne
        from mne.preprocessing.nirs import source_detector_distances
    except ImportError as exc:
        raise RuntimeError("mne is required for Shin 2017 MBLL conversion") from exc

    matrix = np.asarray(intensity, dtype=np.float64)
    channel_labels = [str(value) for value in np.atleast_1d(montage.clab).flat]
    sd = np.asarray(montage.sd, dtype=int) - 1
    sources = np.asarray(montage.source.pos_3d, dtype=float).T
    detectors = np.asarray(montage.detector.pos_3d, dtype=float).T
    if matrix.shape[1] != 2 * len(channel_labels) or sd.shape != (len(channel_labels), 2):
        raise ValueError("Shin intensity and montage channel layouts differ")
    used_sources = sources[sd[:, 0]]
    used_detectors = detectors[sd[:, 1]]
    if not np.all(np.isfinite(used_sources)) or not np.all(np.isfinite(used_detectors)):
        raise ValueError("Shin montage contains non-finite coordinates for a used optode")
    first_distance = float(np.linalg.norm(used_sources[0] - used_detectors[0]))
    if first_distance <= 0:
        raise ValueError("Shin first source-detector pair has zero distance")
    coordinate_scale = config.reference_channel_distance_m / first_distance
    sources = sources * coordinate_scale
    detectors = detectors * coordinate_scale

    names = []
    columns = []
    locations = []
    for channel_index, (source_index, detector_index) in enumerate(sd):
        for wavelength_index, wavelength in enumerate(config.wavelengths_nm):
            names.append(f"S{source_index + 1}_D{detector_index + 1} {int(wavelength)}")
            columns.append(channel_index + wavelength_index * len(channel_labels))
            location = np.full(12, np.nan, dtype=float)
            location[3:6] = sources[source_index]
            location[6:9] = detectors[detector_index]
            location[9] = wavelength
            locations.append(location)

    info = mne.create_info(
        names,
        float(recording.fs),
        ch_types=["fnirs_cw_amplitude"] * len(names),
    )
    for channel, location in zip(info["chs"], locations):
        channel["loc"] = location
    raw = mne.io.RawArray(matrix[:, columns].T, info, verbose="ERROR")
    distances = source_detector_distances(raw.info)
    if np.any(distances <= 0.0) or np.any(distances > 0.1):
        raise ValueError("Shin source-detector distances are outside (0, 0.1] meters")
    optical_density = mne.preprocessing.nirs.optical_density(raw, verbose="ERROR")
    haemoglobin = mne.preprocessing.nirs.beer_lambert_law(
        optical_density,
        ppf=config.partial_pathlength_factor,
    )
    haemoglobin.filter(
        config.low_frequency_hz,
        config.high_frequency_hz,
        method="iir",
        iir_params={"output": "sos", "order": config.filter_order, "ftype": "butter"},
        verbose="ERROR",
    )
    hbo_picks = mne.pick_types(haemoglobin.info, fnirs="hbo")
    hbr_picks = mne.pick_types(haemoglobin.info, fnirs="hbr")
    if len(hbo_picks) != 36 or len(hbr_picks) != 36:
        raise ValueError(f"Shin MBLL produced HbO/HbR channels {len(hbo_picks)}/{len(hbr_picks)}")
    concentration = np.concatenate(
        [
            haemoglobin.get_data(picks=hbo_picks).T,
            haemoglobin.get_data(picks=hbr_picks).T,
        ],
        axis=1,
    ).astype(np.float32)
    concentration *= float(config.concentration_scale)
    if not np.all(np.isfinite(concentration)):
        raise ValueError("Shin MBLL concentration contains non-finite values")
    feature_names = [f"hbo_{name}" for name in channel_labels] + [
        f"hbr_{name}" for name in channel_labels
    ]
    return concentration, feature_names, {
        "reference_channel_distance_m": config.reference_channel_distance_m,
        "source_detector_distance_min_m": float(np.min(distances)),
        "source_detector_distance_median_m": float(np.median(distances)),
        "source_detector_distance_max_m": float(np.max(distances)),
        "partial_pathlength_factor": config.partial_pathlength_factor,
        "concentration_unit": "micromolar",
    }


def extract_shin_session_events(
    session: ShinContinuousSession,
    *,
    config: ShinHemodynamicConfig | None = None,
) -> HemodynamicEventMatrix:
    """Extract baseline-corrected [0, 15) s events from one converted session."""

    cfg = config or ShinHemodynamicConfig()
    fs = float(session.sampling_rate_hz)
    statistics_rows = []
    hrf_rows = []
    metadata = []
    statistic_names: list[str] = []
    hrf_names: list[str] = []
    baseline_offset_start = int(round(cfg.event.baseline_start_s * fs))
    baseline_offset_end = int(round(cfg.event.baseline_end_s * fs))
    response_offset_start = int(round(cfg.event.response_start_s * fs))
    response_offset_end = int(round(cfg.event.response_end_s * fs))
    for trial_index, (onset, label) in enumerate(zip(session.event_samples, session.labels)):
        baseline_start = int(onset + baseline_offset_start)
        baseline_end = int(onset + baseline_offset_end)
        response_start = int(onset + response_offset_start)
        response_end = int(onset + response_offset_end)
        if baseline_start < 0 or response_end > session.concentration.shape[0]:
            raise ValueError(
                f"{session.record_id} trial {trial_index} lacks the specified baseline/response interval"
            )
        baseline = np.median(session.concentration[baseline_start:baseline_end], axis=0)
        response = session.concentration[response_start:response_end] - baseline[None, :]
        statistics, statistic_names = event_statistic_features(
            response,
            feature_names=session.feature_names,
        )
        hrf, hrf_names = fixed_hrf_features(
            response,
            sampling_rate_hz=fs,
            feature_names=session.feature_names,
            config=cfg.event,
        )
        statistics_rows.append(statistics)
        hrf_rows.append(hrf)
        metadata.append(
            {
                "record": session.record_id,
                "subject": session.subject_id,
                "session": f"session_{session.session_index}",
                "session_index": session.session_index,
                "trial_index": trial_index,
                "event_onset": int(onset),
                "start": response_start,
                "end": response_end,
                "baseline_samples": baseline_end - baseline_start,
                "sampling_rate_hz": fs,
                "label": int(label),
                "class_name": SHIN_CLASS_NAMES[int(label)],
                "nonpositive_samples_repaired": int(
                    session.qc["nonpositive_repair"]["repaired_samples"]
                ),
            }
        )
    return HemodynamicEventMatrix(
        X_statistics=np.asarray(statistics_rows, dtype=np.float32),
        X_hrf=np.asarray(hrf_rows, dtype=np.float32),
        y=session.labels.astype(np.int64),
        metadata=metadata,
        statistic_feature_names=statistic_names,
        hrf_feature_names=hrf_names,
        records_loaded=1,
    )
