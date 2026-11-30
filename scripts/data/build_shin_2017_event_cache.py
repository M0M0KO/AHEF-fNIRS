#!/usr/bin/env python3
"""Build the Shin 2017 HbO/HbR event cache and 29-fold LOSO manifest."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.hemodynamic_events import (  # noqa: E402
    concatenate_event_matrices,
    load_hemodynamic_event_cache,
    save_hemodynamic_event_cache,
)
from src.data.shin_2017 import (  # noqa: E402
    SHIN_SUBJECTS,
    ShinHemodynamicConfig,
    extract_shin_session_events,
    load_shin_subject_sessions,
)
from src.evaluation.loso import load_loso_split  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw" / "shin_2017_experiment_a" / "original_nirs",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "hrf_event_cache" / "shin_2017_hrf_events.npz",
    )
    parser.add_argument(
        "--split-output",
        type=Path,
        default=PROJECT_ROOT / "data" / "splits" / "shin_2017_nirs_subject_loso_folds.json",
    )
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def relative_record_prefix(subject_dir: Path) -> str:
    return (
        Path("data")
        / "raw"
        / "shin_2017_experiment_a"
        / "original_nirs"
        / subject_dir.name
    ).as_posix()


def split_payload(records_by_subject: dict[str, list[str]]) -> dict[str, object]:
    subjects = list(SHIN_SUBJECTS)
    if set(records_by_subject) != set(subjects):
        raise ValueError("Shin split records do not cover all 29 subjects")
    folds = []
    for test_subject in subjects:
        train_subjects = [subject for subject in subjects if subject != test_subject]
        folds.append(
            {
                "fold_id": f"test_{test_subject}",
                "test_subject": test_subject,
                "train_subjects": train_subjects,
                "train_records": [
                    record for subject in train_subjects for record in records_by_subject[subject]
                ],
                "test_records": records_by_subject[test_subject],
            }
        )
    return {
        "dataset": "shin_2017_nirs_mi",
        "split_type": "subject_level_loso",
        "source": {
            "study_doi": "10.1109/TNSRE.2016.2628057",
            "nemar_doi": "10.82901/nemar.nm000267",
        },
        "subjects": subjects,
        "n_subjects": len(subjects),
        "n_folds": len(folds),
        "records_per_subject": 3,
        "events_per_subject": 60,
        "folds": folds,
    }


def validate_existing(output: Path, split_output: Path, config: ShinHemodynamicConfig) -> dict[str, object]:
    cache = load_hemodynamic_event_cache(output)
    split = load_loso_split(split_output)
    if cache.protocol.get("preprocessing") != config.to_dict():
        raise RuntimeError("existing Shin cache uses a different preprocessing protocol")
    if split.n_folds != 29 or cache.matrix.events_loaded != 1740:
        raise RuntimeError("existing Shin cache/split does not have the expected cohort size")
    counts = dict(zip(*np.unique(cache.matrix.y, return_counts=True)))
    if counts != {0: 870, 1: 870}:
        raise RuntimeError(f"existing Shin cache class counts are {counts}")
    for fold in split.folds:
        selected = cache.select_records(fold.test_records)
        if selected.events_loaded != 60 or set(selected.y.tolist()) != {0, 1}:
            raise RuntimeError(f"existing Shin fold {fold.fold_id} is incomplete")
    return {"skipped": True, "compatibility_validated": True, **cache.matrix.summary()}


def main() -> int:
    args = parse_args()
    config = ShinHemodynamicConfig()
    if args.output.is_file() and args.output.with_suffix(".json").is_file() and args.split_output.is_file() and not args.force:
        report = validate_existing(args.output, args.split_output, config)
        print(json.dumps(report, indent=2))
        return 0
    if args.force:
        args.output.unlink(missing_ok=True)
        args.output.with_suffix(".json").unlink(missing_ok=True)

    subject_dirs = sorted(
        (path for path in args.raw_dir.glob("subject *") if path.is_dir()),
        key=lambda path: int(path.name.split()[-1]),
    )
    if len(subject_dirs) != 29:
        raise RuntimeError(f"Shin raw directory contains {len(subject_dirs)} subjects; expected 29")
    matrices = []
    records = []
    record_indices = []
    records_by_subject: dict[str, list[str]] = {}
    qc_sessions = []
    for subject_number, subject_dir in enumerate(subject_dirs, start=1):
        sessions = load_shin_subject_sessions(
            subject_dir,
            config=config,
            record_prefix=relative_record_prefix(subject_dir),
        )
        subject_id = f"sub-{subject_number:02d}"
        records_by_subject[subject_id] = []
        for session in sessions:
            matrix = extract_shin_session_events(session, config=config)
            if matrix.events_loaded != 20 or dict(zip(*np.unique(matrix.y, return_counts=True))) != {0: 10, 1: 10}:
                raise RuntimeError(f"{session.record_id} is not a balanced 20-trial MI session")
            record_index = len(records)
            matrices.append(matrix)
            records.append(session.record_id)
            records_by_subject[subject_id].append(session.record_id)
            record_indices.append(np.full(matrix.events_loaded, record_index, dtype=np.int32))
            qc_sessions.append(
                {
                    "record": session.record_id,
                    "subject": subject_id,
                    "session_index": session.session_index,
                    **session.qc,
                }
            )
        print(f"Shin subjects {subject_number}/29: {subject_id}", flush=True)

    combined = concatenate_event_matrices(matrices)
    if combined.events_loaded != 1740:
        raise RuntimeError(f"Shin event cache contains {combined.events_loaded} events; expected 1740")
    counts = dict(zip(*np.unique(combined.y, return_counts=True)))
    if counts != {0: 870, 1: 870}:
        raise RuntimeError(f"Shin event cache class counts are {counts}")
    save_hemodynamic_event_cache(
        args.output,
        matrix=combined,
        records=records,
        record_index=np.concatenate(record_indices),
        dataset="shin_2017_nirs_mi_hrf_event",
        protocol={
            "preprocessing": config.to_dict(),
            "comparison_unit": "identical_event_aligned_samples",
            "encoder_fit_scope": "fixed_basis_then_outer_train_only_stabilization",
            "analysis_role": "healthy_sensitivity",
        },
    )
    args.split_output.parent.mkdir(parents=True, exist_ok=True)
    args.split_output.write_text(
        json.dumps(split_payload(records_by_subject), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    split = load_loso_split(args.split_output)
    saved_cache = load_hemodynamic_event_cache(args.output)
    for fold in split.folds:
        selected = saved_cache.select_records(fold.test_records)
        if selected.events_loaded != 60 or dict(zip(*np.unique(selected.y, return_counts=True))) != {0: 30, 1: 30}:
            raise RuntimeError(f"Shin fold {fold.fold_id} does not contain balanced 60-trial test data")
    audit = {
        "dataset": "shin_2017_nirs_mi_hrf_event",
        "subjects": 29,
        "sessions": 87,
        "events": combined.events_loaded,
        "class_counts": {str(key): int(value) for key, value in counts.items()},
        "statistics_shape": list(combined.X_statistics.shape),
        "hrf_shape": list(combined.X_hrf.shape),
        "finite": bool(np.isfinite(combined.X_statistics).all() and np.isfinite(combined.X_hrf).all()),
        "sessions_with_repair": int(
            sum(item["nonpositive_repair"]["repaired_samples"] > 0 for item in qc_sessions)
        ),
        "repaired_samples": int(
            sum(item["nonpositive_repair"]["repaired_samples"] for item in qc_sessions)
        ),
        "maximum_repaired_fraction": float(
            max(item["nonpositive_repair"]["maximum_repaired_fraction"] for item in qc_sessions)
        ),
        "split_folds": split.n_folds,
        "output": args.output.resolve().as_posix(),
        "split_output": args.split_output.resolve().as_posix(),
    }
    audit_path = args.output.with_suffix(".audit.json")
    audit_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2))
    print(f"Wrote: {args.output}")
    print(f"Wrote: {args.split_output}")
    print(f"Wrote: {audit_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
