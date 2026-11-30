"""Protocol audit helpers for external clinical fNIRS datasets.

These helpers intentionally stop at event/label provenance. They do not create
model-ready folds because external datasets need their own leakage controls.
"""

from __future__ import annotations

import csv
import io
import json
import re
import zipfile
from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
from pathlib import Path
from typing import Any, Iterable

import numpy as np

try:
    from scipy.io import loadmat
except ImportError:  # pragma: no cover - reported at runtime
    loadmat = None

try:
    import h5py
except ImportError:  # pragma: no cover - reported at runtime
    h5py = None


HEFMI_MARKER_PROTOCOL = {
    9: "left_mi_onset",
    10: "left_rest_or_offset",
    11: "right_mi_onset",
    12: "right_rest_or_offset",
    30: "eyes_closed",
    31: "eyes_open",
}
HEFMI_EPOCH_LABEL_PROTOCOL = {0: "left_mi", 1: "right_mi"}
POSTSTROKE_EVENT_PROTOCOL = {1: "flash_l", 2: "flash_r"}
HEFMI_EPOCH_MODALITY_SIZE_THRESHOLD = 40_000_000
HEFMI_PATIENT_TERMS = (
    "\u51fa\u8840",  # hemorrhage
    "\u57fa\u5e95\u8282",  # basal ganglia
    "\u4e18\u8111",  # thalamus
    "\u8111\u5ba4",  # ventricle
    "\u8111\u5e72",  # brainstem
    "\u6897\u6b7b",  # infarction
    "mL",
    "ml",
    "ML",
)

POSTSTROKE_STEM_RE = re.compile(
    r"(?P<paretic_side>[LR])_(?P<subject>\d+)_session(?P<session>\d+)_(?P<target_hand>left|right)(?P<run>\d+)",
    flags=re.IGNORECASE,
)


@dataclass
class HEFMIStimulusRecord:
    file_name: str
    samples: int | None
    channels: int | None
    duration_sec: float | None
    sampling_rate_hz: float | None
    run_id: str | None
    stimulus_counts: str
    mi_onsets_left: int
    mi_onsets_right: int
    rest_or_offset_left: int
    rest_or_offset_right: int
    eyes_closed: int
    eyes_open: int
    protocol_ready: bool
    notes: str


@dataclass
class HEFMIEpochRecord:
    file_name: str
    modality: str
    samples: int | None
    channels: int | None
    trials: int | None
    sampling_rate_hz: float | None
    label_counts: str
    labels_match_protocol: bool
    notes: str


@dataclass
class HEFMIEpochSubjectRecord:
    file_id: int
    figshare_name: str
    local_file_name: str
    modality: str
    subject_id: str
    clinical_group: str
    session_order: int
    run_label: str
    samples: int | None
    channels: int | None
    trials: int | None
    sampling_rate_hz: float | None
    label_counts: str
    labels_match_protocol: bool
    notes: str


@dataclass
class HEFMIRawSubjectRecord:
    subject_hash: str
    run_count: int
    sex: str
    clinical_group_hint: str
    hcx_files: str
    run_labels: str
    notes: str


@dataclass
class PostStrokeEventRecord:
    file_name: str
    event_file: str
    paretic_side: str
    subject_id: str
    session_id: str
    target_hand: str
    run_id: str
    event_count: int
    event_code_counts: str
    target_event_code: int
    target_event_name: str
    non_target_event_code: int
    non_target_event_name: str
    target_event_count: int
    non_target_event_count: int
    first_event_index_or_time: float | None
    last_event_index_or_time: float | None
    notes: str


def _mapping_text(mapping: dict[int, str]) -> str:
    return ";".join(f"{key}:{value}" for key, value in sorted(mapping.items()))


def _counts_text(values: Iterable[int]) -> str:
    counter = Counter(int(value) for value in values)
    return ";".join(f"{key}:{counter[key]}" for key in sorted(counter))


def _shape_text(value: Any) -> tuple[int | None, int | None, int | None]:
    shape = getattr(value, "shape", None)
    if not shape:
        return None, None, None
    samples = int(shape[0]) if len(shape) >= 1 else None
    channels = int(shape[1]) if len(shape) >= 2 else None
    trials = int(shape[2]) if len(shape) >= 3 else None
    return samples, channels, trials


def _safe_float(value: Any) -> float | None:
    try:
        arr = np.asarray(value).squeeze()
        if arr.size == 1:
            return float(arr)
    except Exception:
        return None
    return None


def _safe_text(value: Any) -> str:
    try:
        arr = np.asarray(value).squeeze()
        if arr.size == 0:
            return ""
        if arr.shape == ():
            return str(arr.item())
    except Exception:
        pass
    return str(value)


def _run_from_file_name(name: str) -> str | None:
    match = re.search(r"__(\d+)(?:_epo)?$", Path(name).stem)
    return match.group(1) if match else None


def _epoch_modality_from_figshare_file(file_info: dict[str, Any]) -> str | None:
    name = str(file_info.get("name", ""))
    if not name.endswith("_epo.mat"):
        return None
    size = int(file_info.get("size") or 0)
    return "eeg" if size > HEFMI_EPOCH_MODALITY_SIZE_THRESHOLD else "fnirs"


def _clinical_group_from_subject_id(subject_index: int) -> str:
    return "healthy" if subject_index <= 17 else "ich_patient"


def _load_epoch_shape_and_labels(local_file: Path, modality: str) -> tuple[int | None, int | None, int | None, float | None, str, bool, str]:
    if loadmat is None:
        raise RuntimeError("scipy is required to inspect HEFMI epoch files")
    mat = loadmat(local_file, squeeze_me=True, struct_as_record=False)
    epo = mat.get("epo")
    if epo is None:
        raise ValueError("missing epo struct")
    if modality == "fnirs":
        oxy = getattr(epo, "oxy", None)
        if oxy is None:
            raise ValueError("missing epo.oxy struct")
        x = getattr(oxy, "X", None)
        y = np.asarray(getattr(oxy, "y", []), dtype=int).reshape(-1)
        fs = _safe_float(getattr(oxy, "fs", None))
    else:
        x = getattr(epo, "X", None)
        y = np.asarray(getattr(epo, "y", []), dtype=int).reshape(-1)
        fs = _safe_float(getattr(epo, "fs", None))
    samples, channels, trials = _shape_text(x)
    label_counts = _counts_text(y)
    labels_match = bool(y.size and set(np.unique(y).astype(int)).issubset(set(HEFMI_EPOCH_LABEL_PROTOCOL)))
    return samples, channels, trials, fs, label_counts, labels_match, ""


def build_hefmi_epoch_subject_manifest(figshare_article_json: Path, files_dir: Path) -> tuple[list[HEFMIEpochSubjectRecord], list[dict[str, str]]]:
    """Build a HEFMI epoch subject manifest from Figshare ids.

    MOABB's HEFMI-ICH loader uses Figshare file-id order and starts a new
    subject when an epoch file is named ``1_epo.mat``. We reproduce that rule
    for the epoch files and keep the result as an auditable manifest.
    """

    article = json.loads(figshare_article_json.read_text(encoding="utf-8"))
    file_infos = article.get("files", [])
    records: list[HEFMIEpochSubjectRecord] = []
    failures: list[dict[str, str]] = []

    for modality in ("eeg", "fnirs"):
        rows = sorted(
            (info for info in file_infos if _epoch_modality_from_figshare_file(info) == modality),
            key=lambda info: int(info.get("id") or 0),
        )
        subject_index = 0
        session_order = 0
        for info in rows:
            figshare_name = str(info.get("name", ""))
            file_id = int(info.get("id"))
            if figshare_name == "1_epo.mat":
                subject_index += 1
                session_order = 1
            else:
                session_order += 1
            local_file_name = f"{file_id}__{figshare_name}"
            local_file = files_dir / local_file_name
            samples = channels = trials = None
            fs = None
            label_counts = ""
            labels_match = False
            notes = (
                "subject_id/group follows Figshare file-id order and MOABB HEFMI-ICH boundary rule; "
                "fNIRS epoch use applies the same-article ordering rule"
            )
            if subject_index == 0:
                notes += "; no leading 1_epo.mat before this file"
            if local_file.exists():
                try:
                    samples, channels, trials, fs, label_counts, labels_match, _ = _load_epoch_shape_and_labels(local_file, modality)
                except Exception as exc:
                    failures.append({"file_name": local_file_name, "error": str(exc)})
                    notes += f"; load_error={exc}"
            else:
                failures.append({"file_name": local_file_name, "error": "local file missing"})
                notes += "; local file missing"
            records.append(
                HEFMIEpochSubjectRecord(
                    file_id=file_id,
                    figshare_name=figshare_name,
                    local_file_name=local_file_name,
                    modality=modality,
                    subject_id=f"sub-{subject_index:02d}" if subject_index else "sub-00",
                    clinical_group=_clinical_group_from_subject_id(subject_index) if subject_index else "unknown",
                    session_order=session_order,
                    run_label=Path(figshare_name).stem.replace("_epo", ""),
                    samples=samples,
                    channels=channels,
                    trials=trials,
                    sampling_rate_hz=fs,
                    label_counts=label_counts,
                    labels_match_protocol=labels_match,
                    notes=notes,
                )
            )
    return records, failures


def _hcx_subject_hash(pinfo: Any) -> str:
    raw = "|".join(_safe_text(getattr(pinfo, field, "")) for field in ("name", "dob", "sex"))
    return hashlib.sha1(raw.encode("utf-8", errors="ignore")).hexdigest()[:12]


def _hcx_group_hint(remarks: Iterable[str]) -> str:
    text = " ".join(remarks)
    if any(term in text for term in HEFMI_PATIENT_TERMS):
        return "ich_patient_hint"
    return "healthy_or_unknown_hint"


def audit_hefmi_hcx_subjects(files_dir: Path) -> tuple[list[HEFMIRawSubjectRecord], list[dict[str, str]]]:
    """Audit anonymized raw HEFMI .hcx subject hashes without storing PII."""

    if loadmat is None:
        raise RuntimeError("scipy is required to audit HEFMI HCX files")

    grouped: dict[str, dict[str, Any]] = {}
    failures: list[dict[str, str]] = []
    for path in sorted(files_dir.glob("*.hcx")):
        try:
            mat = loadmat(path, squeeze_me=True, struct_as_record=False)
            pinfo = mat.get("pInfo")
            if pinfo is None:
                raise ValueError("missing pInfo struct")
            subject_hash = _hcx_subject_hash(pinfo)
            bucket = grouped.setdefault(subject_hash, {"files": [], "runs": [], "remarks": [], "sex": ""})
            bucket["files"].append(path.name)
            bucket["runs"].append(_run_from_file_name(path.name) or Path(path.name).stem)
            bucket["remarks"].append(_safe_text(getattr(pinfo, "remark", "")))
            sex = _safe_text(getattr(pinfo, "sex", ""))
            if sex and not bucket["sex"]:
                bucket["sex"] = sex
        except Exception as exc:
            failures.append({"file_name": path.name, "error": str(exc)})

    records: list[HEFMIRawSubjectRecord] = []
    for subject_hash, payload in sorted(grouped.items()):
        group_hint = _hcx_group_hint(payload["remarks"])
        records.append(
            HEFMIRawSubjectRecord(
                subject_hash=subject_hash,
                run_count=len(payload["files"]),
                sex=payload["sex"],
                clinical_group_hint=group_hint,
                hcx_files=";".join(payload["files"]),
                run_labels=";".join(payload["runs"]),
                notes=(
                    "raw pInfo name/dob are not exported; subject_hash is sha1(name|dob|sex) prefix; "
                    "clinical_group_hint is conservative and incomplete, not a formal healthy/patient label"
                ),
            )
        )
    return records, failures


def read_hefmi_code_manifest(code_zip: Path) -> dict[str, Any]:
    """Extract protocol anchors from the HEFMI code archive."""

    manifest: dict[str, Any] = {
        "code_zip": str(code_zip),
        "marker_protocol": _mapping_text(HEFMI_MARKER_PROTOCOL),
        "epoch_label_protocol": _mapping_text(HEFMI_EPOCH_LABEL_PROTOCOL),
        "evidence_files": [],
        "evidence_snippets": [],
    }
    if not code_zip.exists():
        manifest["notes"] = "code archive missing"
        return manifest

    evidence_members = [
        "EpoDataMaking/MakeDatasetFromRaw.m",
        "EpoDataMaking/MakeDatasetFromRaw_P.m",
        "DLClassification/mne_analysis.py",
    ]
    with zipfile.ZipFile(code_zip) as archive:
        for member in evidence_members:
            if member not in archive.namelist():
                continue
            text = archive.read(member).decode("utf-8", errors="replace")
            manifest["evidence_files"].append(member)
            for line in text.splitlines():
                stripped = line.strip()
                if any(token in stripped for token in ("left_mark", "right_mark", "left_rest", "right_rest", "event_id", "className")):
                    manifest["evidence_snippets"].append(f"{member}: {stripped}")
    manifest["evidence_snippets"] = manifest["evidence_snippets"][:40]
    return manifest


def audit_hefmi_stimulus_files(files_dir: Path) -> tuple[list[HEFMIStimulusRecord], list[dict[str, str]]]:
    """Audit HEFMI raw .nirs stimulus matrices."""

    if loadmat is None:
        raise RuntimeError("scipy is required to audit HEFMI .nirs files")

    records: list[HEFMIStimulusRecord] = []
    failures: list[dict[str, str]] = []
    for path in sorted(files_dir.glob("*.nirs")):
        try:
            mat = loadmat(path, squeeze_me=True, struct_as_record=False)
            data = np.asarray(mat["d"], dtype=float)
            time = np.asarray(mat["t"], dtype=float).squeeze()
            stimulus = np.asarray(mat["s"], dtype=float)
            if stimulus.ndim != 2:
                raise ValueError(f"expected 2D stimulus matrix, got shape {stimulus.shape}")
            active_columns = []
            counts: dict[int, int] = {}
            for column in np.flatnonzero(np.nansum(stimulus != 0, axis=0) > 0):
                marker = int(column + 1)
                count = int(np.count_nonzero(stimulus[:, column] != 0))
                active_columns.append(marker)
                counts[marker] = count
            duration = float(time[-1] - time[0]) if time.size else None
            sampling_rate = None
            if time.size > 1:
                dt = float(np.nanmedian(np.diff(time)))
                sampling_rate = 1.0 / dt if dt > 0 else None
            protocol_ready = counts.get(9, 0) > 0 and counts.get(11, 0) > 0
            notes = "subject/group metadata not recoverable from downloaded file_id name"
            if active_columns and not {9, 10, 11, 12}.issubset(set(active_columns)):
                notes += ";unexpected_or_sparse_marker_columns_present"
            records.append(
                HEFMIStimulusRecord(
                    file_name=path.name,
                    samples=int(data.shape[0]) if data.ndim >= 1 else None,
                    channels=int(data.shape[1]) if data.ndim >= 2 else None,
                    duration_sec=duration,
                    sampling_rate_hz=sampling_rate,
                    run_id=_run_from_file_name(path.name),
                    stimulus_counts=";".join(f"{key}:{counts[key]}" for key in sorted(counts)),
                    mi_onsets_left=counts.get(9, 0),
                    mi_onsets_right=counts.get(11, 0),
                    rest_or_offset_left=counts.get(10, 0),
                    rest_or_offset_right=counts.get(12, 0),
                    eyes_closed=counts.get(30, 0),
                    eyes_open=counts.get(31, 0),
                    protocol_ready=protocol_ready,
                    notes=notes,
                )
            )
        except Exception as exc:
            failures.append({"file_name": path.name, "error": str(exc)})
    return records, failures


def audit_hefmi_epoch_files(files_dir: Path) -> tuple[list[HEFMIEpochRecord], list[dict[str, str]]]:
    """Audit HEFMI *_epo.mat labels without assuming subject identities."""

    if loadmat is None:
        raise RuntimeError("scipy is required to audit HEFMI epoch files")

    records: list[HEFMIEpochRecord] = []
    failures: list[dict[str, str]] = []
    for path in sorted(files_dir.glob("*_epo.mat")):
        try:
            mat = loadmat(path, squeeze_me=True, struct_as_record=False)
            epo = mat.get("epo")
            if epo is None:
                raise ValueError("missing epo struct")
            oxy = getattr(epo, "oxy", None)
            if oxy is not None:
                x = getattr(oxy, "X", None)
                y = np.asarray(getattr(oxy, "y", []), dtype=int).reshape(-1)
                fs = _safe_float(getattr(oxy, "fs", None))
                modality = "fnirs"
            else:
                x = getattr(epo, "X", None)
                y = np.asarray(getattr(epo, "y", []), dtype=int).reshape(-1)
                fs = _safe_float(getattr(epo, "fs", None))
                modality = "eeg"
            samples, channels, trials = _shape_text(x)
            labels_match = bool(y.size and set(np.unique(y).astype(int)).issubset(set(HEFMI_EPOCH_LABEL_PROTOCOL)))
            records.append(
                HEFMIEpochRecord(
                    file_name=path.name,
                    modality=modality,
                    samples=samples,
                    channels=channels,
                    trials=trials,
                    sampling_rate_hz=fs,
                    label_counts=_counts_text(y),
                    labels_match_protocol=labels_match,
                    notes="epoch label 0=left_mi and 1=right_mi per HEFMI code; subject/group metadata still unresolved",
                )
            )
        except Exception as exc:
            failures.append({"file_name": path.name, "error": str(exc)})
    return records, failures


def parse_poststroke_member(member: str) -> dict[str, str] | None:
    match = POSTSTROKE_STEM_RE.search(Path(member).stem)
    if not match:
        return None
    groups = match.groupdict()
    return {
        "paretic_side": groups["paretic_side"].upper(),
        "subject_id": f"sub-{int(groups['subject']):02d}",
        "session_id": f"session{int(groups['session'])}",
        "target_hand": groups["target_hand"].lower(),
        "run_id": groups["run"],
    }


def event_member_for_snirf(member: str) -> str:
    return f"events/{Path(member).stem}_evt.txt"


def load_poststroke_event_table(archive: zipfile.ZipFile, event_member: str) -> np.ndarray:
    text = archive.read(event_member).decode("utf-8", errors="replace").strip()
    if not text:
        return np.empty((0, 3), dtype=float)
    table = np.loadtxt(io.StringIO(text), dtype=float)
    return np.atleast_2d(table)


def audit_poststroke_events(zip_path: Path) -> tuple[list[PostStrokeEventRecord], list[dict[str, str]]]:
    """Audit post-stroke event tables and derive target/non-target labels."""

    records: list[PostStrokeEventRecord] = []
    failures: list[dict[str, str]] = []
    with zipfile.ZipFile(zip_path) as archive:
        members = sorted(member for member in archive.namelist() if member.lower().endswith(".snirf"))
        names = set(archive.namelist())
        for member in members:
            parsed = parse_poststroke_member(member)
            if parsed is None:
                failures.append({"file_name": member, "error": "could not parse member name"})
                continue
            event_member = event_member_for_snirf(member)
            if event_member not in names:
                failures.append({"file_name": member, "error": f"missing event member {event_member}"})
                continue
            try:
                events = load_poststroke_event_table(archive, event_member)
                codes = events[:, 2].astype(int) if events.size and events.shape[1] >= 3 else np.asarray([], dtype=int)
                target_hand = parsed["target_hand"]
                target_code = 1 if target_hand == "left" else 2
                non_target_code = 2 if target_code == 1 else 1
                target_name = POSTSTROKE_EVENT_PROTOCOL[target_code]
                non_target_name = POSTSTROKE_EVENT_PROTOCOL[non_target_code]
                event_positions = events[:, 0] if events.size else np.asarray([], dtype=float)
                records.append(
                    PostStrokeEventRecord(
                        file_name=member,
                        event_file=event_member,
                        paretic_side=parsed["paretic_side"],
                        subject_id=parsed["subject_id"],
                        session_id=parsed["session_id"],
                        target_hand=target_hand,
                        run_id=parsed["run_id"],
                        event_count=int(codes.size),
                        event_code_counts=_counts_text(codes),
                        target_event_code=target_code,
                        target_event_name=target_name,
                        non_target_event_code=non_target_code,
                        non_target_event_name=non_target_name,
                        target_event_count=int(np.count_nonzero(codes == target_code)),
                        non_target_event_count=int(np.count_nonzero(codes == non_target_code)),
                        first_event_index_or_time=float(np.nanmin(event_positions)) if event_positions.size else None,
                        last_event_index_or_time=float(np.nanmax(event_positions)) if event_positions.size else None,
                        notes=(
                            "real movement/recovery task, not motor imagery; target/non-target derived from README "
                            "filename rule; first event column is kept as raw MNE index/time coordinate and must be "
                            "converted against SNIRF/FIF sampling before windowing"
                        ),
                    )
                )
            except Exception as exc:
                failures.append({"file_name": member, "error": str(exc)})
    return records, failures


def summarize_external_protocols(
    hefmi_stimulus: list[HEFMIStimulusRecord],
    hefmi_epochs: list[HEFMIEpochRecord],
    hefmi_epoch_manifest: list[HEFMIEpochSubjectRecord],
    hefmi_hcx_subjects: list[HEFMIRawSubjectRecord],
    poststroke_events: list[PostStrokeEventRecord],
    failures: dict[str, list[dict[str, str]]],
    sources: dict[str, Any],
) -> dict[str, Any]:
    hefmi_marker_totals: Counter[int] = Counter()
    for record in hefmi_stimulus:
        for item in record.stimulus_counts.split(";"):
            if not item:
                continue
            key, value = item.split(":")
            hefmi_marker_totals[int(key)] += int(value)

    hefmi_epoch_labels: Counter[int] = Counter()
    hefmi_epoch_modalities: Counter[str] = Counter()
    for record in hefmi_epochs:
        hefmi_epoch_modalities[record.modality] += 1
        for item in record.label_counts.split(";"):
            if not item:
                continue
            key, value = item.split(":")
            hefmi_epoch_labels[int(key)] += int(value)

    hefmi_manifest_files: Counter[str] = Counter()
    hefmi_manifest_subjects: dict[str, set[str]] = {"eeg": set(), "fnirs": set()}
    hefmi_manifest_groups: dict[str, Counter[str]] = {"eeg": Counter(), "fnirs": Counter()}
    for record in hefmi_epoch_manifest:
        hefmi_manifest_files[record.modality] += 1
        if record.subject_id != "sub-00":
            hefmi_manifest_subjects.setdefault(record.modality, set()).add(record.subject_id)
    for modality, subjects in hefmi_manifest_subjects.items():
        for subject_id in subjects:
            index = int(subject_id.split("-")[1])
            hefmi_manifest_groups[modality][_clinical_group_from_subject_id(index)] += 1

    hcx_group_hints = Counter(record.clinical_group_hint for record in hefmi_hcx_subjects)
    hcx_run_counts = Counter(record.run_count for record in hefmi_hcx_subjects)

    poststroke_subjects = sorted({record.subject_id for record in poststroke_events})
    poststroke_sessions = sorted({(record.subject_id, record.session_id) for record in poststroke_events})
    poststroke_event_codes: Counter[int] = Counter()
    poststroke_target_counts: Counter[str] = Counter()
    for record in poststroke_events:
        poststroke_target_counts[record.target_hand] += record.target_event_count
        for item in record.event_code_counts.split(";"):
            if not item:
                continue
            key, value = item.split(":")
            poststroke_event_codes[int(key)] += int(value)

    return {
        "sources": sources,
        "hefmi_ich": {
            "raw_nirs_files": len(hefmi_stimulus),
            "epoch_files": len(hefmi_epochs),
            "epoch_modalities": dict(sorted(hefmi_epoch_modalities.items())),
            "epoch_subject_manifest": {
                "source_rule": (
                    "Figshare file-id order; start a new subject at 1_epo.mat; "
                    "subjects 1-17 are healthy and 18-37 are ICH patients per MOABB HEFMI-ICH loader"
                ),
                "files_by_modality": dict(sorted(hefmi_manifest_files.items())),
                "subjects_by_modality": {
                    modality: len(subjects) for modality, subjects in sorted(hefmi_manifest_subjects.items())
                },
                "groups_by_modality": {
                    modality: dict(sorted(counter.items())) for modality, counter in sorted(hefmi_manifest_groups.items())
                },
            },
            "raw_hcx_subject_manifest": {
                "readable_anonymized_subjects": len(hefmi_hcx_subjects),
                "group_hint_counts": dict(sorted(hcx_group_hints.items())),
                "run_count_distribution": dict(sorted(hcx_run_counts.items())),
                "privacy_note": "raw pInfo name/dob are not exported; only sha1(name|dob|sex) prefixes are written",
            },
            "marker_protocol": _mapping_text(HEFMI_MARKER_PROTOCOL),
            "epoch_label_protocol": _mapping_text(HEFMI_EPOCH_LABEL_PROTOCOL),
            "marker_totals": dict(sorted(hefmi_marker_totals.items())),
            "epoch_label_totals": dict(sorted(hefmi_epoch_labels.items())),
            "modeling_status": "event semantics confirmed from bundled code; subject/group mapping remains unresolved, so formal external validation is not yet model-ready",
            "failures": failures.get("hefmi", []),
        },
        "poststroke_motor_recovery": {
            "snirf_event_files": len(poststroke_events),
            "subjects": len(poststroke_subjects),
            "subject_ids": poststroke_subjects,
            "subject_sessions": len(poststroke_sessions),
            "event_protocol": _mapping_text(POSTSTROKE_EVENT_PROTOCOL),
            "event_code_totals": dict(sorted(poststroke_event_codes.items())),
            "target_event_totals_by_hand": dict(sorted(poststroke_target_counts.items())),
            "modeling_status": "events are interpretable as target/non-target real movement; this is a related motor recovery task, not a NITRC motor-imagery external validation",
            "failures": failures.get("poststroke", []),
        },
    }


def write_records_csv(path: Path, records: Iterable[Any]) -> None:
    records = list(records)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not records:
        path.write_text("", encoding="utf-8")
        return
    rows = [asdict(record) for record in records]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
