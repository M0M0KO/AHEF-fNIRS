"""Strict event protocol for the public FineMI EEG-fNIRS dataset."""

from __future__ import annotations

import itertools
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np


FINE_MI_SUBJECTS = tuple(range(1, 19))
FINE_MI_LABELS = tuple(range(1, 9))
FINE_MI_SAMPLING_RATE_HZ = 7.8125
FINE_MI_TRIALS_PER_BLOCK = 40
FINE_MI_TRIALS_PER_SUBJECT = 320
FINE_MI_TASKS = {
    1: "hand_flexion_extension",
    2: "wrist_flexion_extension",
    3: "wrist_adduction_abduction",
    4: "elbow_pronation_supination",
    5: "elbow_flexion_extension",
    6: "shoulder_pronation_supination",
    7: "shoulder_adduction_abduction",
    8: "shoulder_flexion_extension",
}


@dataclass(frozen=True)
class FineMIHemodynamicConfig:
    """Author-aligned preprocessing and event-window settings."""

    baseline_start_s: float = -2.0
    baseline_end_s: float = 0.0
    response_start_s: float = 0.0
    response_end_s: float = 15.0
    low_frequency_hz: float = 0.01
    high_frequency_hz: float = 0.1
    filter_order: int = 6
    partial_pathlength_factor: float = 0.1
    concentration_scale: float = 1e6

    def __post_init__(self) -> None:
        if not self.baseline_start_s < self.baseline_end_s <= self.response_start_s:
            raise ValueError("FineMI baseline must end no later than the response")
        if not self.response_start_s < self.response_end_s:
            raise ValueError("FineMI response interval is invalid")
        if not 0 < self.low_frequency_hz < self.high_frequency_hz:
            raise ValueError("FineMI filter band is invalid")
        if self.filter_order <= 0 or self.partial_pathlength_factor <= 0 or self.concentration_scale <= 0:
            raise ValueError("FineMI preprocessing constants must be positive")


@dataclass(frozen=True)
class FineMISequenceMatrix:
    X: np.ndarray
    y: np.ndarray
    metadata: list[dict[str, Any]]
    feature_names: list[str]
    sampling_rate_hz: float

    def summary(self) -> dict[str, Any]:
        labels, counts = np.unique(self.y, return_counts=True)
        return {
            "shape": list(self.X.shape),
            "sampling_rate_hz": float(self.sampling_rate_hz),
            "feature_count": len(self.feature_names),
            "finite": bool(np.isfinite(self.X).all()),
            "class_counts": {str(int(label)): int(count) for label, count in zip(labels, counts)},
        }


@dataclass(frozen=True)
class FineMIEvent:
    """One task event after alignment to the official synchronized labels."""

    subject: int
    block: int
    trial_in_block: int
    physical_block: str
    event_file: str
    sample_index: int
    raw_event_index: int
    raw_label: int
    label: int

    @property
    def label_corrected(self) -> bool:
        return self.raw_label != self.label

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["label_corrected"] = self.label_corrected
        payload["task"] = FINE_MI_TASKS[self.label]
        return payload


@dataclass(frozen=True)
class FineMIBlockAudit:
    subject: int
    physical_block: str
    logical_blocks: tuple[int, ...]
    raw_events: int
    selected_events: int
    dropped_prefix: int
    dropped_suffix: int
    label_corrections: int
    selected_start_index: int
    max_within_block_gap_s: float
    min_within_block_gap_s: float

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["logical_blocks"] = list(self.logical_blocks)
        return payload


@dataclass(frozen=True)
class FineMIProtocol:
    events: tuple[FineMIEvent, ...]
    blocks: tuple[FineMIBlockAudit, ...]

    def subject_events(self, subject: int) -> tuple[FineMIEvent, ...]:
        return tuple(event for event in self.events if event.subject == int(subject))

    def summary(self) -> dict[str, Any]:
        labels, counts = np.unique([event.label for event in self.events], return_counts=True)
        raw_labels, raw_counts = np.unique([event.raw_label for event in self.events], return_counts=True)
        subjects = sorted({event.subject for event in self.events})
        return {
            "dataset": "fine_mi_fjmi",
            "subjects": subjects,
            "subject_count": len(subjects),
            "physical_block_count": len(self.blocks),
            "event_count": len(self.events),
            "expected_event_count": len(subjects) * FINE_MI_TRIALS_PER_SUBJECT,
            "label_counts": {str(int(label)): int(count) for label, count in zip(labels, counts)},
            "selected_raw_label_counts": {
                str(int(label)): int(count) for label, count in zip(raw_labels, raw_counts)
            },
            "dropped_raw_events": int(
                sum(block.dropped_prefix + block.dropped_suffix for block in self.blocks)
            ),
            "corrected_labels": int(sum(event.label_corrected for event in self.events)),
            "blocks_with_dropped_events": int(
                sum((block.dropped_prefix + block.dropped_suffix) > 0 for block in self.blocks)
            ),
            "blocks_with_label_corrections": int(sum(block.label_corrections > 0 for block in self.blocks)),
        }


def load_official_label_vectors(path: Path) -> dict[int, np.ndarray]:
    """Load label vectors extracted from the official synchronized MAT files."""

    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("dataset_key") != "fine_mi_fjmi":
        raise ValueError(f"unexpected FineMI label manifest: {path}")
    records = payload.get("subjects")
    if not isinstance(records, list):
        raise ValueError(f"FineMI label manifest has no subject records: {path}")
    vectors: dict[int, np.ndarray] = {}
    for record in records:
        subject = int(record["subject"])
        labels = np.asarray(record["labels"], dtype=np.int64)
        _validate_official_labels(labels, subject=subject)
        if subject in vectors:
            raise ValueError(f"duplicate FineMI subject label vector: {subject}")
        vectors[subject] = labels
    if set(vectors) != set(FINE_MI_SUBJECTS):
        missing = sorted(set(FINE_MI_SUBJECTS) - set(vectors))
        extra = sorted(set(vectors) - set(FINE_MI_SUBJECTS))
        raise ValueError(f"FineMI label subjects mismatch: missing={missing}, extra={extra}")
    return vectors


def read_nirx_events(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read a NIRx event file and decode its eight binary trigger columns."""

    values = np.loadtxt(path, dtype=np.int64, ndmin=2)
    if values.ndim != 2 or values.shape[1] != 9:
        raise ValueError(f"{path} must contain sample index plus eight trigger bits")
    samples = values[:, 0]
    bits = values[:, 1:]
    if np.any((bits != 0) & (bits != 1)):
        raise ValueError(f"{path} contains non-binary trigger values")
    labels = bits @ (1 << np.arange(8, dtype=np.int64))
    unexpected = sorted(set(labels.tolist()) - set(FINE_MI_LABELS))
    if unexpected:
        raise ValueError(f"{path} contains unexpected decoded labels: {unexpected}")
    if np.any(np.diff(samples) <= 0):
        raise ValueError(f"{path} event sample indices are not strictly increasing")
    return samples, labels


def extract_baseline_corrected_windows(
    signal: np.ndarray,
    event_samples: Sequence[int],
    *,
    sampling_rate_hz: float,
    config: FineMIHemodynamicConfig | None = None,
) -> np.ndarray:
    """Extract fixed event responses from a time-by-feature concentration array."""

    cfg = config or FineMIHemodynamicConfig()
    values = np.asarray(signal, dtype=np.float32)
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] == 0:
        raise ValueError("FineMI concentration signal must be non-empty time x features")
    if not np.isfinite(values).all():
        raise ValueError("FineMI concentration signal contains non-finite values")
    fs = float(sampling_rate_hz)
    if fs <= 0:
        raise ValueError("FineMI sampling rate must be positive")
    baseline_start_offset = int(round(cfg.baseline_start_s * fs))
    baseline_end_offset = int(round(cfg.baseline_end_s * fs))
    response_start_offset = int(round(cfg.response_start_s * fs))
    response_end_offset = int(round(cfg.response_end_s * fs))
    windows = []
    for event_sample in event_samples:
        onset = int(event_sample)
        baseline_start = onset + baseline_start_offset
        baseline_end = onset + baseline_end_offset
        response_start = onset + response_start_offset
        response_end = onset + response_end_offset
        if baseline_start < 0 or response_end > values.shape[0]:
            raise ValueError(
                f"FineMI event {onset} does not contain the complete baseline/response interval"
            )
        baseline = np.median(values[baseline_start:baseline_end], axis=0)
        windows.append(values[response_start:response_end] - baseline[None, :])
    if not windows:
        return np.empty((0, response_end_offset - response_start_offset, values.shape[1]), dtype=np.float32)
    return np.stack(windows).astype(np.float32)


def load_fine_mi_block_sequences(
    block_dir: Path,
    events: Sequence[FineMIEvent],
    *,
    config: FineMIHemodynamicConfig | None = None,
) -> FineMISequenceMatrix:
    """Load one NIRx recording as baseline-corrected HbO/HbR event sequences."""

    try:
        import mne
    except ImportError as exc:  # pragma: no cover - dependency is checked by readiness scripts
        raise RuntimeError("mne is required to load FineMI NIRx recordings") from exc

    cfg = config or FineMIHemodynamicConfig()
    selected = list(events)
    if not selected:
        raise ValueError("FineMI block loader requires at least one aligned event")
    expected_event_file = (block_dir / "NIRS.evt").resolve()
    if any(Path(event.event_file).resolve() != expected_event_file for event in selected):
        raise ValueError(f"FineMI events do not all belong to {block_dir}")

    mne.set_log_level("ERROR")
    raw = mne.io.read_raw_nirx(block_dir, preload=True, verbose="ERROR")
    fs = float(raw.info["sfreq"])
    if not np.isclose(fs, FINE_MI_SAMPLING_RATE_HZ, atol=1e-9):
        raise ValueError(f"FineMI block sampling rate is {fs}, expected {FINE_MI_SAMPLING_RATE_HZ}")
    optical_density = mne.preprocessing.nirs.optical_density(raw, verbose="ERROR")
    haemoglobin = mne.preprocessing.nirs.beer_lambert_law(
        optical_density,
        ppf=cfg.partial_pathlength_factor,
    )
    haemoglobin.filter(
        cfg.low_frequency_hz,
        cfg.high_frequency_hz,
        method="iir",
        iir_params={"output": "sos", "order": cfg.filter_order, "ftype": "butter"},
        verbose="ERROR",
    )
    hbo_picks = mne.pick_types(haemoglobin.info, fnirs="hbo")
    hbr_picks = mne.pick_types(haemoglobin.info, fnirs="hbr")
    if len(hbo_picks) != 24 or len(hbr_picks) != 24:
        raise ValueError(f"FineMI block has HbO/HbR channels {len(hbo_picks)}/{len(hbr_picks)}, expected 24/24")
    hbo_names = [haemoglobin.ch_names[index].removesuffix(" hbo") for index in hbo_picks]
    hbr_names = [haemoglobin.ch_names[index].removesuffix(" hbr") for index in hbr_picks]
    if hbo_names != hbr_names:
        raise ValueError("FineMI HbO/HbR channel order differs")
    concentration = np.concatenate(
        [haemoglobin.get_data(picks=hbo_picks).T, haemoglobin.get_data(picks=hbr_picks).T],
        axis=1,
    ).astype(np.float32)
    concentration *= float(cfg.concentration_scale)
    X = extract_baseline_corrected_windows(
        concentration,
        [event.sample_index for event in selected],
        sampling_rate_hz=fs,
        config=cfg,
    )
    feature_names = [f"hbo_{name}" for name in hbo_names] + [f"hbr_{name}" for name in hbr_names]
    metadata = [
        {
            **event.to_dict(),
            "record": block_dir.resolve().as_posix(),
            "sampling_rate_hz": fs,
            "baseline_start_s": cfg.baseline_start_s,
            "baseline_end_s": cfg.baseline_end_s,
            "response_start_s": cfg.response_start_s,
            "response_end_s": cfg.response_end_s,
            "concentration_unit": "micromolar",
        }
        for event in selected
    ]
    return FineMISequenceMatrix(
        X=X,
        y=np.asarray([event.label for event in selected], dtype=np.int64),
        metadata=metadata,
        feature_names=feature_names,
        sampling_rate_hz=fs,
    )


def build_fine_mi_protocol(
    raw_dir: Path,
    official_labels_path: Path,
    corrections_path: Path | None = None,
) -> FineMIProtocol:
    """Align raw NIRx triggers to the immutable synchronized label vectors.

    FineMI contains interrupted acquisitions in which a physical NIRx directory
    has extra triggers. Timing and the balanced block design select the valid
    contiguous span. The official MAT labels are pair-concatenated rather than
    block ordered, so their four preserved pairwise sequences are used only to
    detect and localize residual trigger-label errors.
    """

    raw_dir = raw_dir.resolve()
    official = load_official_label_vectors(official_labels_path)
    corrections = load_synchronized_trigger_corrections(
        corrections_path or raw_dir / "_source" / "synchronized_trigger_corrections.json"
    )
    all_events: list[FineMIEvent] = []
    all_blocks: list[FineMIBlockAudit] = []

    for subject in FINE_MI_SUBJECTS:
        subject_dir = raw_dir / f"subject{subject}" / "fNIRS"
        specifications = _physical_block_specifications(subject)
        pending_events: list[dict[str, Any]] = []
        pending_blocks: list[dict[str, Any]] = []
        for physical_block, logical_blocks in specifications:
            event_path = subject_dir / physical_block / "NIRS.evt"
            if not event_path.is_file():
                raise FileNotFoundError(event_path)
            samples, raw_labels = read_nirx_events(event_path)
            expected_count = len(logical_blocks) * FINE_MI_TRIALS_PER_BLOCK
            if subject == 1 and physical_block == "block1-4":
                # This correction is explicit in the authors' public loader.
                selected_start = 0
            else:
                selected_start = _select_contiguous_event_span(
                    samples,
                    raw_labels,
                    expected_count=expected_count,
                    logical_block_count=len(logical_blocks),
                )
            selected_samples = samples[selected_start : selected_start + expected_count]
            selected_raw_labels = raw_labels[selected_start : selected_start + expected_count]
            if selected_samples.size != expected_count:
                raise ValueError(
                    f"subject{subject}/{physical_block} has insufficient events for {expected_count} trials"
                )

            event_start = len(pending_events)
            for offset, (sample, raw_label) in enumerate(zip(selected_samples, selected_raw_labels)):
                logical_offset, trial_in_block = divmod(offset, FINE_MI_TRIALS_PER_BLOCK)
                pending_events.append(
                    {
                        "subject": subject,
                        "block": logical_blocks[logical_offset],
                        "trial_in_block": trial_in_block + 1,
                        "physical_block": physical_block,
                        "event_file": event_path.as_posix(),
                        "sample_index": int(sample),
                        "raw_event_index": selected_start + offset,
                        "raw_label": int(raw_label),
                    }
                )
            gaps = _within_logical_block_gaps(selected_samples, len(logical_blocks))
            pending_blocks.append(
                {
                    "subject": subject,
                    "physical_block": physical_block,
                    "logical_blocks": logical_blocks,
                    "raw_events": int(raw_labels.size),
                    "selected_events": expected_count,
                    "dropped_prefix": selected_start,
                    "dropped_suffix": int(raw_labels.size - selected_start - expected_count),
                    "selected_start_index": selected_start,
                    "max_within_block_gap_s": float(gaps.max() / FINE_MI_SAMPLING_RATE_HZ),
                    "min_within_block_gap_s": float(gaps.min() / FINE_MI_SAMPLING_RATE_HZ),
                    "event_start": event_start,
                    "event_end": len(pending_events),
                }
            )

        raw_subject_labels = np.asarray([event["raw_label"] for event in pending_events], dtype=np.int64)
        evidence_corrected = raw_subject_labels.copy()
        for event_index, event in enumerate(pending_events):
            key = (subject, int(event["block"]), int(event["trial_in_block"]))
            correction = corrections.get(key)
            if correction is None:
                continue
            if int(event["raw_label"]) != correction["raw_label"]:
                raise ValueError(
                    f"FineMI correction {key} expected raw label {correction['raw_label']}, "
                    f"found {event['raw_label']}"
                )
            evidence_corrected[event_index] = correction["label"]
        corrected_labels = align_pairwise_official_labels(evidence_corrected, official[subject])
        subject_events = [
            FineMIEvent(**event, label=int(label)) for event, label in zip(pending_events, corrected_labels)
        ]
        for block in pending_blocks:
            start = int(block.pop("event_start"))
            end = int(block.pop("event_end"))
            block["label_corrections"] = int(
                np.sum(raw_subject_labels[start:end] != corrected_labels[start:end])
            )
            all_blocks.append(FineMIBlockAudit(**block))
        _validate_subject_events(subject_events, subject=subject)
        all_events.extend(subject_events)

    protocol = FineMIProtocol(events=tuple(all_events), blocks=tuple(all_blocks))
    summary = protocol.summary()
    if summary["event_count"] != len(FINE_MI_SUBJECTS) * FINE_MI_TRIALS_PER_SUBJECT:
        raise AssertionError("FineMI event protocol did not produce the expected trial count")
    return protocol


def load_synchronized_trigger_corrections(path: Path) -> dict[tuple[int, int, int], dict[str, Any]]:
    """Load sparse corrections independently verified against synchronized EEG triggers."""

    if not path.is_file():
        raise FileNotFoundError(
            f"FineMI synchronized trigger correction manifest is required: {path}"
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("dataset_key") != "fine_mi_fjmi" or payload.get("passed") is not True:
        raise ValueError(f"FineMI synchronized trigger correction manifest did not pass: {path}")
    corrections: dict[tuple[int, int, int], dict[str, Any]] = {}
    for record in payload.get("corrections", []):
        key = (int(record["subject"]), int(record["block"]), int(record["trial_in_block"]))
        if key in corrections:
            raise ValueError(f"duplicate FineMI synchronized trigger correction: {key}")
        raw_label = int(record["raw_label"])
        label = int(record["label"])
        if raw_label not in FINE_MI_LABELS or label not in FINE_MI_LABELS or raw_label == label:
            raise ValueError(f"invalid FineMI synchronized trigger correction: {record}")
        corrections[key] = {"raw_label": raw_label, "label": label, "evidence": record.get("evidence")}
    return corrections


def _physical_block_specifications(subject: int) -> tuple[tuple[str, tuple[int, ...]], ...]:
    if subject == 1:
        return (("block1-4", (1, 2, 3, 4)),) + tuple(
            (f"block{block}", (block,)) for block in range(5, 9)
        )
    return tuple((f"block{block}", (block,)) for block in range(1, 9))


def _select_contiguous_event_span(
    samples: np.ndarray,
    raw_labels: np.ndarray,
    *,
    expected_count: int,
    logical_block_count: int,
) -> int:
    if raw_labels.size < expected_count:
        raise ValueError(f"raw event count {raw_labels.size} is below expected {expected_count}")
    if raw_labels.size == expected_count:
        return 0
    candidates = []
    expected_per_label = 5 * logical_block_count
    for start in range(raw_labels.size - expected_count + 1):
        observed = raw_labels[start : start + expected_count]
        selected_samples = samples[start : start + expected_count]
        gaps = _within_logical_block_gaps(selected_samples, logical_block_count)
        gaps_s = gaps / FINE_MI_SAMPLING_RATE_HZ
        bad_gaps = int(np.sum((gaps_s < 10.0) | (gaps_s > 30.0)))
        counts = np.bincount(observed, minlength=9)[1:9]
        imbalance = int(np.abs(counts - expected_per_label).sum())
        gap_deviation = float(np.median(np.abs(gaps_s - np.median(gaps_s))))
        candidates.append(((bad_gaps, imbalance, gap_deviation), start))
    best_score = min(score for score, _ in candidates)
    best_starts = [start for score, start in candidates if score == best_score]
    if len(best_starts) != 1:
        raise ValueError(f"ambiguous FineMI valid event span: starts={best_starts}, score={best_score}")
    return best_starts[0]


def pairwise_label_signature(labels: np.ndarray) -> np.ndarray:
    """Return labels in the pair-concatenated order used by official MAT files."""

    values = np.asarray(labels, dtype=np.int64)
    return np.concatenate(
        [values[np.isin(values, pair)] for pair in ((1, 2), (3, 4), (5, 6), (7, 8))]
    )


def align_pairwise_official_labels(raw_labels: np.ndarray, official_labels: np.ndarray) -> np.ndarray:
    """Recover sparse raw-trigger errors from preserved official pair sequences."""

    raw = np.asarray(raw_labels, dtype=np.int64)
    official = np.asarray(official_labels, dtype=np.int64)
    if raw.shape != (FINE_MI_TRIALS_PER_SUBJECT,):
        raise ValueError(f"FineMI selected raw labels have shape {raw.shape}; expected (320,)")
    if np.array_equal(pairwise_label_signature(raw), official):
        return raw.copy()

    counts = np.bincount(raw, minlength=9)[1:9]
    excess = counts - 40
    over = {label: int(excess[label - 1]) for label in FINE_MI_LABELS if excess[label - 1] > 0}
    missing = [
        label
        for label in FINE_MI_LABELS
        for _ in range(max(0, -int(excess[label - 1])))
    ]
    correction_count = sum(over.values())
    if correction_count != len(missing) or correction_count == 0 or correction_count > 4:
        raise ValueError(
            f"FineMI pairwise labels cannot be reconciled from class counts: over={over}, missing={missing}"
        )

    position_groups = [
        list(itertools.combinations(np.flatnonzero(raw == label).tolist(), amount))
        for label, amount in sorted(over.items())
    ]
    solutions: list[np.ndarray] = []
    for selected_groups in itertools.product(*position_groups):
        positions = tuple(position for group in selected_groups for position in group)
        for replacements in sorted(set(itertools.permutations(missing))):
            candidate = raw.copy()
            candidate[list(positions)] = replacements
            if np.array_equal(pairwise_label_signature(candidate), official):
                solutions.append(candidate)
    if len(solutions) != 1:
        raise ValueError(f"FineMI pairwise label correction is not unique: solutions={len(solutions)}")
    return solutions[0]


def _within_logical_block_gaps(samples: np.ndarray, logical_block_count: int) -> np.ndarray:
    chunks = np.split(samples, logical_block_count)
    gaps = np.concatenate([np.diff(chunk) for chunk in chunks])
    if gaps.size == 0 or np.any(gaps <= 0):
        raise ValueError("FineMI selected events have invalid within-block timing")
    return gaps


def _validate_official_labels(labels: np.ndarray, *, subject: int) -> None:
    if labels.shape != (FINE_MI_TRIALS_PER_SUBJECT,):
        raise ValueError(
            f"FineMI subject {subject} has {labels.size} official labels; expected {FINE_MI_TRIALS_PER_SUBJECT}"
        )
    values, counts = np.unique(labels, return_counts=True)
    if values.tolist() != list(FINE_MI_LABELS) or counts.tolist() != [40] * len(FINE_MI_LABELS):
        raise ValueError(f"FineMI subject {subject} official labels are not balanced 8 x 40")
    for pair_index, pair in enumerate(((1, 2), (3, 4), (5, 6), (7, 8))):
        pair_labels = labels[pair_index * 80 : (pair_index + 1) * 80]
        values, pair_counts = np.unique(pair_labels, return_counts=True)
        if values.tolist() != list(pair) or pair_counts.tolist() != [40, 40]:
            raise ValueError(
                f"FineMI subject {subject} official pair segment {pair_index + 1} "
                f"is not {pair[0]}/{pair[1]} x 40"
            )


def _validate_subject_events(events: Sequence[FineMIEvent], *, subject: int) -> None:
    if len(events) != FINE_MI_TRIALS_PER_SUBJECT:
        raise ValueError(f"FineMI subject {subject} produced {len(events)} aligned events")
    for block in range(1, 9):
        selected = [event for event in events if event.block == block]
        if len(selected) != FINE_MI_TRIALS_PER_BLOCK:
            raise ValueError(f"FineMI subject {subject} block {block} produced {len(selected)} events")
        if [event.trial_in_block for event in selected] != list(range(1, 41)):
            raise ValueError(f"FineMI subject {subject} block {block} trial order is invalid")
        values, counts = np.unique([event.label for event in selected], return_counts=True)
        if values.tolist() != list(FINE_MI_LABELS) or counts.tolist() != [5] * len(FINE_MI_LABELS):
            raise ValueError(f"FineMI subject {subject} block {block} is not balanced 8 x 5 after alignment")
