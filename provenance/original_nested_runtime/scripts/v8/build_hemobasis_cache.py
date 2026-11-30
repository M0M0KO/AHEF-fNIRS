#!/usr/bin/env python3
"""Build hash-bound full V8 HemoBasis caches before parallel development jobs."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.hemobasis_dataset import (  # noqa: E402
    FrozenSessionForwardSplit,
    build_hemobasis_cache_matrix,
    load_hemobasis_event_cache,
    save_hemobasis_event_cache,
    verify_embedded_payload_hash,
)


DATASETS = {
    "nitrc_stroke_nirs": PROJECT_ROOT
    / "data"
    / "splits"
    / "v8_nitrc_session_forward_patients.json",
    "hefmi_ich_patient": PROJECT_ROOT
    / "data"
    / "splits"
    / "v8_hefmi_patient_session_forward_patients.json",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=tuple(DATASETS), default=list(DATASETS))
    parser.add_argument("--raw-root", type=Path, default=PROJECT_ROOT / "data" / "raw")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "v8_hemobasis",
    )
    parser.add_argument(
        "--protocol-manifest",
        type=Path,
        default=PROJECT_ROOT / "docs" / "experiments" / "v8_hemobasis_protocol_manifest.json",
    )
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    protocol = json.loads(args.protocol_manifest.resolve().read_text(encoding="utf-8"))
    protocol_sha256 = verify_embedded_payload_hash(protocol, field="protocol_sha256")
    reports = []
    for dataset in args.datasets:
        reports.append(
            build_dataset_cache(
                dataset,
                split_path=DATASETS[dataset],
                raw_root=args.raw_root,
                output_root=args.output_root,
                protocol_sha256=protocol_sha256,
                force=args.force,
            )
        )
    summary = {
        "audit": "v8_hemobasis_full_cache_build",
        "status": "PASS",
        "protocol_sha256": protocol_sha256,
        "datasets": reports,
    }
    output = args.output_root.resolve() / "cache_build_summary.json"
    _write_json(output, summary)
    print(f"V8 cache build: PASS -> {output}")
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
    split = FrozenSessionForwardSplit.load(split_path)
    if split.dataset != dataset:
        raise ValueError(f"split dataset mismatch: expected={dataset} observed={split.dataset}")
    cache_path = output_root.resolve() / f"{dataset}.npz"
    sidecar_path = cache_path.with_suffix(".json")
    manifest_path = cache_path.with_suffix(".manifest.json")
    if force:
        for path in (cache_path, sidecar_path, manifest_path):
            path.unlink(missing_ok=True)
    if cache_path.exists() or sidecar_path.exists():
        if not cache_path.exists() or not sidecar_path.exists():
            raise FileNotFoundError(f"incomplete cache pair at {cache_path}")
        cache = load_hemobasis_event_cache(cache_path, verify_hashes=True)
        if cache.protocol.get("protocol_sha256") != protocol_sha256:
            raise ValueError("existing cache protocol hash differs from the frozen V8 manifest")
        if cache.protocol.get("split_sha256") != split.split_sha256:
            raise ValueError("existing cache split hash differs from the frozen V8 split")
        build_seconds = 0.0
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
                "protocol_id": "v8_patient_calibrated_session_forward",
                "protocol_sha256": protocol_sha256,
                "split_sha256": split.split_sha256,
                "scope": "full_corrected_cohort",
            },
        )
        build_seconds = time.perf_counter() - started
        reused = False
        cache = load_hemobasis_event_cache(cache_path, verify_hashes=True)
    manifest = {
        "dataset": dataset,
        "cache_path": cache_path.as_posix(),
        "cache_npz_sha256": _file_sha256(cache_path),
        "cache_sidecar_sha256": _file_sha256(sidecar_path),
        "protocol_sha256": protocol_sha256,
        "split_sha256": split.split_sha256,
        "reused": reused,
        "build_seconds": build_seconds,
        "summary": cache.matrix.summary(),
    }
    _write_json(manifest_path, manifest)
    print(
        f"{dataset}: records={len(cache.records)} events={cache.matrix.events_loaded} "
        f"reused={reused} -> {cache_path}"
    )
    return manifest


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


if __name__ == "__main__":
    raise SystemExit(main())
