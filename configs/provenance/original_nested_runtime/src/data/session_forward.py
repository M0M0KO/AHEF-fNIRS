"""Session-forward protocol primitives for patient-calibrated experiments.

This module is intentionally model-free.  It defines the auditable event
identity and deterministic calibration/future partition used by HemoBasis.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence


SESSION_ORDER_SOURCES = {
    "embedded_metadata",
    "documented_day_session_fields",
    "dataset_protocol_mapping",
    "unresolved",
}

_NITRC_RECORD_PATTERN = re.compile(
    r"^(?P<subject>Subject\d+)_day(?P<day>\d+)_session(?P<session>\d+)_concentrations$",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class SessionForwardEvent:
    """One event with a verified patient/session position and cache identity."""

    dataset: str
    patient_id: str
    record_id: str
    session_id: str
    session_order: int
    session_order_source: str
    acquisition_day: int | None
    within_session_trial_order: int
    label: int
    raw_signal_path: str
    event_cache_source: str
    event_cache_index: int
    event_onset: int
    event_start: int
    event_end: int
    acquisition_datetime: str = ""
    source_run_label: str = ""

    def __post_init__(self) -> None:
        if self.session_order < 1:
            raise ValueError("session_order must be one-based")
        if self.within_session_trial_order < 0:
            raise ValueError("within_session_trial_order must be non-negative")
        if self.event_cache_index < 0:
            raise ValueError("event_cache_index must be non-negative")
        if self.session_order_source not in SESSION_ORDER_SOURCES:
            raise ValueError(f"unsupported session_order_source: {self.session_order_source}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CalibrationPartition:
    """Deterministic calibration-prefix and strictly later-session partition."""

    dataset: str
    patient_id: str
    calibration_trials_per_class: int
    labels: tuple[int, ...]
    boundary_session_order: int | None
    calibration_sessions: tuple[int, ...]
    future_sessions: tuple[int, ...]
    calibration_counts: dict[int, int]
    discarded_counts: dict[int, int]
    future_counts: dict[int, int]
    roles: tuple[str, ...]
    eligible: bool
    failure_reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        for field in ("calibration_counts", "discarded_counts", "future_counts"):
            payload[field] = {str(key): int(value) for key, value in payload[field].items()}
        return payload


def parse_nitrc_record_identity(path: str | Path) -> tuple[str, int, int]:
    """Parse the documented NITRC subject/day/session filename fields."""

    stem = Path(path).stem
    match = _NITRC_RECORD_PATTERN.fullmatch(stem)
    if match is None:
        raise ValueError(f"cannot parse NITRC day/session identity from: {path}")
    subject_index = int(re.search(r"\d+", match.group("subject")).group())
    return f"Subject{subject_index}", int(match.group("day")), int(match.group("session"))


def canonical_record_name(path: str | Path) -> str:
    """Return a path-root-invariant record key for public dataset files."""

    return Path(str(path).replace("\\", "/")).name


def nitrc_cache_event_key(item: dict[str, Any]) -> tuple[str, int, int, int, int]:
    return (
        canonical_record_name(item["record"]),
        int(item["event_onset"]),
        int(item["start"]),
        int(item["end"]),
        int(item["label"]),
    )


def hefmi_cache_event_key(item: dict[str, Any]) -> tuple[str, int, int]:
    return (
        canonical_record_name(item["record"]),
        int(item["trial_index"]),
        int(item["label"]),
    )


def build_unique_cache_index(
    metadata: Sequence[dict[str, Any]],
    *,
    key_builder: Any,
) -> dict[tuple[Any, ...], int]:
    """Build an event-key to cache-row map and reject ambiguous identities."""

    index: dict[tuple[Any, ...], int] = {}
    for row_index, item in enumerate(metadata):
        key = key_builder(item)
        if key in index:
            raise ValueError(f"duplicate event cache key: {key}")
        index[key] = int(row_index)
    return index


def validate_session_events(events: Sequence[SessionForwardEvent]) -> None:
    """Validate ordering invariants before constructing a calibration prefix."""

    if not events:
        raise ValueError("session-forward event list is empty")
    dataset = events[0].dataset
    patient = events[0].patient_id
    if any(item.dataset != dataset or item.patient_id != patient for item in events):
        raise ValueError("all events in one partition must belong to one dataset and patient")
    if any(item.session_order_source == "unresolved" for item in events):
        raise ValueError(f"{dataset}/{patient} contains unresolved session order")

    by_session: dict[int, list[SessionForwardEvent]] = defaultdict(list)
    session_ids: dict[int, str] = {}
    for item in events:
        previous_id = session_ids.setdefault(item.session_order, item.session_id)
        if previous_id != item.session_id:
            raise ValueError(
                f"{dataset}/{patient} session order {item.session_order} maps to multiple session ids"
            )
        by_session[item.session_order].append(item)

    expected_orders = list(range(1, max(by_session) + 1))
    if sorted(by_session) != expected_orders:
        raise ValueError(f"{dataset}/{patient} session orders are not contiguous from one")

    for session_order, session_events in by_session.items():
        observed = sorted(item.within_session_trial_order for item in session_events)
        expected = list(range(len(session_events)))
        if observed != expected:
            raise ValueError(
                f"{dataset}/{patient}/session-{session_order} trial order is not contiguous from zero"
            )
        cache_indices = [item.event_cache_index for item in session_events]
        if len(cache_indices) != len(set(cache_indices)):
            raise ValueError(f"{dataset}/{patient}/session-{session_order} repeats cache indices")


def sorted_session_events(events: Iterable[SessionForwardEvent]) -> list[SessionForwardEvent]:
    return sorted(
        events,
        key=lambda item: (
            item.session_order,
            item.within_session_trial_order,
            item.event_cache_index,
        ),
    )


def build_calibration_partition(
    events: Sequence[SessionForwardEvent],
    *,
    labels: Sequence[int],
    calibration_trials_per_class: int,
    min_future_trials_per_class: int = 5,
) -> CalibrationPartition:
    """Partition events using a fixed labeled prefix and strictly later sessions.

    Exactly ``K`` events per class are selected from the earliest sessions.
    Other events at or before the boundary session are discarded.  Test events
    come only from sessions after that boundary.
    """

    if calibration_trials_per_class < 0:
        raise ValueError("calibration_trials_per_class must be non-negative")
    if min_future_trials_per_class < 0:
        raise ValueError("min_future_trials_per_class must be non-negative")
    ordered = sorted_session_events(events)
    validate_session_events(ordered)
    required_labels = tuple(int(label) for label in labels)
    if not required_labels or len(required_labels) != len(set(required_labels)):
        raise ValueError("labels must be a non-empty unique sequence")
    unknown_labels = sorted({item.label for item in ordered} - set(required_labels))
    if unknown_labels:
        raise ValueError(f"events contain labels outside the protocol: {unknown_labels}")

    dataset = ordered[0].dataset
    patient = ordered[0].patient_id
    sessions = sorted({item.session_order for item in ordered})
    boundary: int | None = None

    if calibration_trials_per_class > 0:
        cumulative = Counter()
        for session_order in sessions:
            cumulative.update(item.label for item in ordered if item.session_order == session_order)
            if all(cumulative[label] >= calibration_trials_per_class for label in required_labels):
                boundary = session_order
                break

    selected = Counter({label: 0 for label in required_labels})
    discarded = Counter({label: 0 for label in required_labels})
    future = Counter({label: 0 for label in required_labels})
    roles: list[str] = []

    if calibration_trials_per_class == 0:
        for item in ordered:
            future[item.label] += 1
            roles.append("future")
        calibration_sessions: tuple[int, ...] = ()
        future_sessions = tuple(sessions)
    elif boundary is None:
        roles = ["unavailable"] * len(ordered)
        calibration_sessions = ()
        future_sessions = ()
    else:
        calibration_sessions = tuple(order for order in sessions if order <= boundary)
        future_sessions = tuple(order for order in sessions if order > boundary)
        for item in ordered:
            if item.session_order <= boundary:
                if selected[item.label] < calibration_trials_per_class:
                    selected[item.label] += 1
                    roles.append("calibration")
                else:
                    discarded[item.label] += 1
                    roles.append("discarded_calibration_period")
            else:
                future[item.label] += 1
                roles.append("future")

    reasons: list[str] = []
    if calibration_trials_per_class > 0 and boundary is None:
        reasons.append("insufficient_calibration_trials")
    if not future_sessions:
        reasons.append("no_strictly_later_session")
    missing_future = [label for label in required_labels if future[label] == 0]
    if missing_future:
        reasons.append("missing_future_classes:" + ",".join(str(label) for label in missing_future))
    below_minimum = [
        label for label in required_labels if future[label] < min_future_trials_per_class
    ]
    if below_minimum:
        reasons.append(
            "future_trials_below_minimum:" + ",".join(str(label) for label in below_minimum)
        )
    if calibration_trials_per_class > 0:
        incomplete_calibration = [
            label for label in required_labels if selected[label] != calibration_trials_per_class
        ]
        if incomplete_calibration:
            reasons.append(
                "calibration_trials_incomplete:"
                + ",".join(str(label) for label in incomplete_calibration)
            )

    return CalibrationPartition(
        dataset=dataset,
        patient_id=patient,
        calibration_trials_per_class=int(calibration_trials_per_class),
        labels=required_labels,
        boundary_session_order=boundary,
        calibration_sessions=calibration_sessions,
        future_sessions=future_sessions,
        calibration_counts={label: int(selected[label]) for label in required_labels},
        discarded_counts={label: int(discarded[label]) for label in required_labels},
        future_counts={label: int(future[label]) for label in required_labels},
        roles=tuple(roles),
        eligible=not reasons,
        failure_reasons=tuple(reasons),
    )


def attach_partition_roles(
    events: Sequence[SessionForwardEvent],
    partition: CalibrationPartition,
) -> list[tuple[SessionForwardEvent, str]]:
    """Pair sorted events with the role generated for the same partition."""

    ordered = sorted_session_events(events)
    if len(ordered) != len(partition.roles):
        raise ValueError("partition role count does not match event count")
    return list(zip(ordered, partition.roles))


def audit_session_cache_blocks(events: Sequence[SessionForwardEvent]) -> dict[str, Any]:
    """Confirm each session is backed by one complete contiguous cache block."""

    grouped: dict[tuple[str, str, int], list[SessionForwardEvent]] = defaultdict(list)
    for event in events:
        grouped[(event.dataset, event.patient_id, event.session_order)].append(event)
    failures: list[dict[str, Any]] = []
    for key, session_events in sorted(grouped.items()):
        sources = sorted({event.event_cache_source for event in session_events})
        indices = sorted(event.event_cache_index for event in session_events)
        contiguous = indices == list(range(indices[0], indices[0] + len(indices)))
        if len(sources) != 1 or not contiguous:
            failures.append(
                {
                    "dataset": key[0],
                    "patient_id": key[1],
                    "session_order": key[2],
                    "sources": sources,
                    "event_count": len(indices),
                    "cache_index_min": indices[0],
                    "cache_index_max": indices[-1],
                }
            )
    return {
        "sessions_checked": len(grouped),
        "failures": failures,
        "passed": not failures,
    }
