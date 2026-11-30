"""Data inventory, loading, labeling, and windowing utilities."""

from src.data.label_protocol import (
    NITRC_TASKS_LABELS_PROTOCOL,
    NitrcRecording,
    find_nitrc_concentration_files,
    load_nitrc_recording,
)
from src.data.hefmi import (
    HEFMI_FNIRS_EPOCH_PROTOCOL,
    HefmiFnirsEpoch,
    find_hefmi_fnirs_epoch_manifest,
    load_hefmi_fnirs_epoch,
)
from src.data.artifact_qc import ArtifactQCThresholds, audit_hefmi_artifacts, audit_nitrc_artifacts
from src.data.preprocessing_qc import (
    PreprocessConfig,
    TrainOnlyPreprocessor,
    TrainOnlySequencePreprocessor,
    numeric_qc,
    sequence_numeric_qc,
)
from src.data.windowing import WindowLabel, WindowSpec, generate_window_labels
from src.data.session_forward import (
    CalibrationPartition,
    SessionForwardEvent,
    audit_session_cache_blocks,
    build_calibration_partition,
    parse_nitrc_record_identity,
)
from src.data.hemobasis_dataset import (
    FrozenSessionForwardSplit,
    HemoBasisEventCache,
    HemoBasisEventMatrix,
    HemoBasisEventView,
    HemoBasisStandardizer,
    SessionForwardPatientFold,
    build_session_forward_fold,
    load_hemobasis_event_cache,
)
from src.data.phase_synthetic import (
    KnownLagSyntheticEvents,
    make_bimodal_synthetic_event,
    make_known_lag_synthetic_events,
)

__all__ = [
    "NITRC_TASKS_LABELS_PROTOCOL",
    "HEFMI_FNIRS_EPOCH_PROTOCOL",
    "ArtifactQCThresholds",
    "CalibrationPartition",
    "HefmiFnirsEpoch",
    "FrozenSessionForwardSplit",
    "HemoBasisEventCache",
    "HemoBasisEventMatrix",
    "HemoBasisEventView",
    "HemoBasisStandardizer",
    "KnownLagSyntheticEvents",
    "NitrcRecording",
    "PreprocessConfig",
    "SessionForwardEvent",
    "SessionForwardPatientFold",
    "TrainOnlyPreprocessor",
    "TrainOnlySequencePreprocessor",
    "WindowLabel",
    "WindowSpec",
    "audit_hefmi_artifacts",
    "audit_nitrc_artifacts",
    "audit_session_cache_blocks",
    "build_calibration_partition",
    "build_session_forward_fold",
    "find_hefmi_fnirs_epoch_manifest",
    "find_nitrc_concentration_files",
    "generate_window_labels",
    "load_hefmi_fnirs_epoch",
    "load_hemobasis_event_cache",
    "make_bimodal_synthetic_event",
    "make_known_lag_synthetic_events",
    "load_nitrc_recording",
    "numeric_qc",
    "parse_nitrc_record_identity",
    "sequence_numeric_qc",
]
