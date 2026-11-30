#!/usr/bin/env python3
"""Build the patient event caches used by AHEF and the multiscale TCN."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.hemobasis_dataset import (  # noqa: E402
    SessionForwardSplit,
    build_hemobasis_cache_matrix,
    load_hemobasis_event_cache,
    save_hemobasis_event_cache,
    verify_embedded_payload_hash,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=("nitrc_stroke_nirs", "hefmi_ich_patient"),
        default=["nitrc_stroke_nirs", "hefmi_ich_patient"],
    )
    parser.add_argument("--raw-root", type=Path, default=PROJECT_ROOT / "data/raw")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / "data/processed/ahef_event_cache",
    )
    parser.add_argument(
        "--protocol-manifest",
        type=Path,
        default=PROJECT_ROOT / "configs/ahef_event_cache_protocol.json",
    )
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    protocol = json.loads(args.protocol_manifest.resolve().read_text(encoding="utf-8"))
    protocol_sha256 = verify_embedded_payload_hash(protocol, field="protocol_sha256")
    reports = []
    for dataset in args.datasets:
        spec = protocol["datasets"][dataset]
        reports.append(
            build_dataset_cache(
                dataset,
                split_path=PROJECT_ROOT / spec["split"],
                raw_root=args.raw_root,
                output_root=args.output_root,
                protocol_sha256=protocol_sha256,
                force=args.force,
            )
        )
    output = args.output_root.resolve() / "cache_build_summary.json"
    write_json(
        output,
        {
            "protocol": "ahef_event_cache_1",
            "protocol_sha256": protocol_sha256,
            "datasets": reports,
        },
    )
    print(f"AHEF event caches written to {args.output_root.resolve()}")
    return 0


def build_dataset_cache(
    dataset: str,
    *,
    split_path: Path,
    raw_root: Path,
    output_root: Path,
    protocol_sha256: str,
    force: bool,
) -> dict[str, Any]:
    split = SessionForwardSplit.load(split_path)
    if split.dataset != dataset:
        raise ValueError(f"split dataset mismatch: expected={dataset} observed={split.dataset}")
    cache_path = output_root.resolve() / f"{dataset}.npz"
    sidecar_path = cache_path.with_suffix(".json")
    if force:
        cache_path.unlink(missing_ok=True)
        sidecar_path.unlink(missing_ok=True)
    if cache_path.exists() or sidecar_path.exists():
        if not cache_path.exists() or not sidecar_path.exists():
            raise FileNotFoundError(f"incomplete cache pair at {cache_path}")
        cache = load_hemobasis_event_cache(cache_path, verify_hashes=True)
        if cache.protocol.get("protocol_sha256") != protocol_sha256:
            raise ValueError("existing cache uses another event protocol")
        if cache.protocol.get("split_sha256") != split.split_sha256:
            raise ValueError("existing cache uses another patient event manifest")
        seconds = 0.0
        reused = True
    else:
        started = time.perf_counter()
        matrix, records, record_index = build_hemobasis_cache_matrix(
            split,
            raw_root=raw_root,
        )
        save_hemobasis_event_cache(
            cache_path,
            matrix=matrix,
            records=records,
            record_index=record_index,
            dataset=dataset,
            protocol={
                "protocol_id": "ahef_event_cache_1",
                "protocol_sha256": protocol_sha256,
                "split_sha256": split.split_sha256,
            },
        )
        seconds = time.perf_counter() - started
        reused = False
        cache = load_hemobasis_event_cache(cache_path, verify_hashes=True)
    report = {
        "dataset": dataset,
        "cache": cache_path.relative_to(PROJECT_ROOT).as_posix(),
        "cache_sha256": file_sha256(cache_path),
        "sidecar_sha256": file_sha256(sidecar_path),
        "split_sha256": split.split_sha256,
        "reused": reused,
        "build_seconds": seconds,
        "summary": cache.matrix.summary(),
    }
    print(
        f"{dataset}: records={len(cache.records)} events={cache.matrix.events_loaded} "
        f"reused={reused}"
    )
    return report


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


if __name__ == "__main__":
    raise SystemExit(main())
