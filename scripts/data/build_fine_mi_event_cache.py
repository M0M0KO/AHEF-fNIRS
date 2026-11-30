#!/usr/bin/env python3
"""Build the FineMI event-statistics and hemodynamic-feature cache."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.fine_mi import (  # noqa: E402
    FineMISequenceMatrix,
    build_fine_mi_protocol,
    load_fine_mi_block_sequences,
)
from src.data.hemodynamic_events import (  # noqa: E402
    HemodynamicEventConfig,
    HemodynamicEventMatrix,
    concatenate_event_matrices,
    event_statistic_features,
    fixed_hrf_features,
    load_hemodynamic_event_cache,
    save_hemodynamic_event_cache,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw" / "fine_mi_fjmi",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "hrf_event_cache" / "fine_mi_hrf_events.npz",
    )
    parser.add_argument(
        "--block-cache-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "fine_mi_block_event_cache",
    )
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def sequence_to_event_matrix(sequence: FineMISequenceMatrix) -> HemodynamicEventMatrix:
    """Convert already preprocessed FineMI event sequences to paired fixed views."""

    statistics_rows = []
    hrf_rows = []
    statistic_names: list[str] = []
    hrf_names: list[str] = []
    config = HemodynamicEventConfig()
    for response in sequence.X:
        statistics, statistic_names = event_statistic_features(
            response,
            feature_names=sequence.feature_names,
        )
        hrf, hrf_names = fixed_hrf_features(
            response,
            sampling_rate_hz=sequence.sampling_rate_hz,
            feature_names=sequence.feature_names,
            config=config,
        )
        statistics_rows.append(statistics)
        hrf_rows.append(hrf)
    return HemodynamicEventMatrix(
        X_statistics=np.asarray(statistics_rows, dtype=np.float32),
        X_hrf=np.asarray(hrf_rows, dtype=np.float32),
        y=sequence.y.astype(np.int64),
        metadata=list(sequence.metadata),
        statistic_feature_names=statistic_names,
        hrf_feature_names=hrf_names,
        records_loaded=1,
    )


def block_cache_path(root: Path, events: list[object]) -> Path:
    first = events[0]
    physical = str(first.physical_block).replace("/", "_")
    return root / f"subject{int(first.subject):02d}_{physical}.npz"


def validate_reused_block_cache(
    matrix: HemodynamicEventMatrix,
    *,
    protocol: dict[str, object],
    events: list[object],
    cache_path: Path,
) -> None:
    expected_labels = np.asarray([int(event.label) for event in events], dtype=np.int64)
    if protocol.get("event_config") != HemodynamicEventConfig().to_dict():
        raise RuntimeError(f"{cache_path} uses a different event configuration")
    if not np.array_equal(matrix.y, expected_labels):
        raise RuntimeError(f"{cache_path} labels differ from the current audited FineMI protocol")
    if matrix.X_statistics.shape != (len(events), 6 * 2 * 24):
        raise RuntimeError(f"{cache_path} has unexpected statistic shape {matrix.X_statistics.shape}")
    if matrix.X_hrf.shape != (len(events), 8 * 2 * 24):
        raise RuntimeError(f"{cache_path} has unexpected HRF shape {matrix.X_hrf.shape}")
    if not np.isfinite(matrix.X_statistics).all() or not np.isfinite(matrix.X_hrf).all():
        raise RuntimeError(f"{cache_path} contains non-finite features")


def main() -> int:
    args = parse_args()
    labels = args.raw_dir / "_source" / "official_labels.json"
    protocol = build_fine_mi_protocol(args.raw_dir, labels)
    grouped: dict[str, list[object]] = {}
    for event in protocol.events:
        grouped.setdefault(event.event_file, []).append(event)
    if len(grouped) != 141:
        raise RuntimeError(f"FineMI protocol yielded {len(grouped)} physical blocks; expected 141")

    args.block_cache_dir.mkdir(parents=True, exist_ok=True)
    matrices = []
    records = []
    record_index_parts = []
    for block_index, (event_file, events) in enumerate(grouped.items()):
        cache_path = block_cache_path(args.block_cache_dir, events)
        if cache_path.exists() and not args.force:
            block_cache = load_hemodynamic_event_cache(cache_path)
            matrix = block_cache.matrix
            validate_reused_block_cache(
                matrix,
                protocol=block_cache.protocol,
                events=events,
                cache_path=cache_path,
            )
        else:
            block_dir = Path(event_file).parent
            sequence = load_fine_mi_block_sequences(block_dir, events)
            matrix = sequence_to_event_matrix(sequence)
            save_hemodynamic_event_cache(
                cache_path,
                matrix=matrix,
                records=[block_dir.resolve().as_posix()],
                record_index=np.zeros(matrix.events_loaded, dtype=np.int32),
                dataset="fine_mi_fjmi_block_hrf_event",
                protocol={
                    "event_config": HemodynamicEventConfig().to_dict(),
                    "preprocessing": "FineMIHemodynamicConfig in src.data.fine_mi",
                    "comparison_unit": "identical_event_aligned_samples",
                },
            )
        if matrix.events_loaded != len(events):
            raise RuntimeError(
                f"{event_file} cache has {matrix.events_loaded} events; expected {len(events)}"
            )
        matrices.append(matrix)
        records.append(Path(event_file).parent.resolve().as_posix())
        record_index_parts.append(np.full(matrix.events_loaded, block_index, dtype=np.int32))
        print(f"FineMI blocks {block_index + 1}/141: {records[-1]}", flush=True)

    combined = concatenate_event_matrices(matrices)
    record_index = np.concatenate(record_index_parts)
    if combined.events_loaded != 5760:
        raise RuntimeError(f"FineMI event cache has {combined.events_loaded} events; expected 5760")
    labels_found, counts = np.unique(combined.y, return_counts=True)
    if dict(zip(labels_found.tolist(), counts.tolist())) != {label: 720 for label in range(1, 9)}:
        raise RuntimeError("FineMI event cache class counts are not 720 per class")
    save_hemodynamic_event_cache(
        args.output,
        matrix=combined,
        records=records,
        record_index=record_index,
        dataset="fine_mi_fjmi_hrf_event",
        protocol={
            "event_config": HemodynamicEventConfig().to_dict(),
            "preprocessing": "FineMIHemodynamicConfig in src.data.fine_mi",
            "comparison_unit": "identical_event_aligned_samples",
            "encoder_fit_scope": "fixed_basis_then_outer_train_only_stabilization",
            "confirmation_only": True,
        },
    )
    report = {
        "dataset": "fine_mi_fjmi_hrf_event",
        "physical_blocks": len(records),
        "subjects": len({str(item["subject"]) for item in combined.metadata}),
        "events": combined.events_loaded,
        "statistics_shape": list(combined.X_statistics.shape),
        "hrf_shape": list(combined.X_hrf.shape),
        "class_counts": {str(int(label)): int(count) for label, count in zip(labels_found, counts)},
        "finite": bool(np.isfinite(combined.X_statistics).all() and np.isfinite(combined.X_hrf).all()),
        "output": args.output.resolve().as_posix(),
    }
    report_path = args.output.with_suffix(".audit.json")
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Wrote: {args.output}")
    print(f"Wrote: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
