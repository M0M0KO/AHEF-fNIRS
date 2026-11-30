#!/usr/bin/env python3
"""Build an identity-corrected HEFMI AHEF cache for one clinical group."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.hemobasis_dataset import (  # noqa: E402
    concatenate_hemobasis_matrices,
    extract_hefmi_hemobasis_record,
    save_hemobasis_event_cache,
)


COHORTS = {
    "healthy": {"dataset": "hefmi_ich_healthy", "participants": 17, "sessions": 50},
    "ich_patient": {"dataset": "hefmi_ich_patient", "participants": 20, "sessions": 49},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--identity-csv", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cohort", choices=COHORTS, required=True)
    parser.add_argument(
        "--chromophore-mode",
        choices=("reconstructed_hbr", "released_doxy_as_hbr"),
        default="reconstructed_hbr",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    specification = COHORTS[args.cohort]
    rows = load_rows(args.identity_csv, cohort=args.cohort)
    participants = {row["patient_id"] for row in rows}
    if len(rows) != specification["sessions"]:
        raise ValueError(
            f"expected {specification['sessions']} {args.cohort} sessions, found {len(rows)}"
        )
    if len(participants) != specification["participants"]:
        raise ValueError(
            f"expected {specification['participants']} {args.cohort} participants, "
            f"found {len(participants)}"
        )

    matrices = []
    records = []
    record_indices = []
    for record_index, row in enumerate(rows):
        record = row["epoch_file"]
        matrix = extract_hefmi_hemobasis_record(
            args.raw_root / "hefmi_ich" / "files" / record,
            patient_id=row["patient_id"],
            session_order=int(row["session_order"]),
            session_id=f"session{int(row['session_order'])}",
            dataset=specification["dataset"],
            chromophore_mode=args.chromophore_mode,
        )
        matrices.append(matrix)
        records.append(record)
        record_indices.append(np.full(matrix.events_loaded, record_index, dtype=np.int32))

    combined = concatenate_hemobasis_matrices(matrices)
    indices = np.concatenate(record_indices).astype(np.int32)
    protocol = {
        "cohort": args.cohort,
        "identity_source": str(args.identity_csv.resolve()),
        "identity_rule": "embedded acquisition metadata plus bijective signal-subspace match",
        "chromophore_mode": args.chromophore_mode,
        "participants": len(participants),
        "sessions": len(rows),
    }
    save_hemobasis_event_cache(
        args.output,
        matrix=combined,
        records=records,
        record_index=indices,
        dataset=specification["dataset"],
        protocol=protocol,
    )
    print(
        json.dumps(
            {
                "dataset": specification["dataset"],
                "chromophore_mode": args.chromophore_mode,
                "participants": len(participants),
                "sessions": len(rows),
                "events": combined.events_loaded,
                "class_counts": combined.summary()["class_counts"],
                "output": str(args.output.resolve()),
            },
            indent=2,
        )
    )
    return 0


def load_rows(path: Path, *, cohort: str) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["clinical_group"] == cohort]
    if any(row.get("confidence_pass", "").lower() != "true" for row in rows):
        raise ValueError(f"at least one {cohort} identity failed the protocol match rule")
    return sorted(rows, key=lambda row: (row["patient_id"], int(row["session_order"])))


if __name__ == "__main__":
    raise SystemExit(main())
