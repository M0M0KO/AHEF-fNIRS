#!/usr/bin/env python3
"""Run one outer-patient fold with training-only nested AHEF weight selection."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
import traceback
from pathlib import Path
from typing import Any

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from threadpoolctl import threadpool_limits


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.manuscript.run_corrected_ahef_loso import (  # noqa: E402
    file_sha256,
    metric_record,
    validate_cache,
    verify_file,
    write_json,
)
from src.data.hemobasis_dataset import (  # noqa: E402
    load_hemobasis_event_cache,
    verify_embedded_payload_hash,
)
from src.evaluation.nested_fusion import (  # noqa: E402
    fuse_probability_views,
    select_subject_equal_fusion_weight,
)
from src.models.fixed_fusion_anchor import fit_fixed_fusion_anchor  # noqa: E402
from src.models.hemobasis_anchor import hemobasis_anchor_features  # noqa: E402


DATASETS = ("nitrc_stroke_nirs", "hefmi_ich_patient")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--target-patient", required=True)
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--mode", choices=("formal", "smoke"), default="formal")
    parser.add_argument(
        "--cache-root", type=Path, default=PROJECT_ROOT / "data/processed/v8_hemobasis"
    )
    parser.add_argument(
        "--protocol-manifest",
        type=Path,
        default=PROJECT_ROOT / "docs/experiments/nested_weight_ahef_protocol_manifest.json",
    )
    parser.add_argument(
        "--output-root", type=Path, default=PROJECT_ROOT / "outputs/nested_weight_ahef"
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest = json.loads(args.protocol_manifest.resolve().read_text(encoding="utf-8"))
    protocol_sha256 = verify_embedded_payload_hash(manifest, field="protocol_sha256")
    if args.mode == "formal" and args.seed != int(manifest["training"]["seed"]):
        raise ValueError("formal nested-weight AHEF accepts only the frozen seed")
    spec = manifest["source_contract"]["datasets"][args.dataset]
    cache_path = args.cache_root.resolve() / str(spec["cache"])
    verify_file(cache_path, str(spec["cache_sha256"]))
    verify_file(cache_path.with_suffix(".json"), str(spec["sidecar_sha256"]))
    cache = load_hemobasis_event_cache(cache_path, verify_hashes=True)
    validate_cache(cache, dataset=args.dataset, spec=spec, manifest=manifest)
    with threadpool_limits(limits=1):
        result = run_fold(
            args,
            cache=cache,
            manifest=manifest,
            protocol_sha256=protocol_sha256,
            cache_path=cache_path,
        )
    print(
        f"Nested-weight AHEF {args.dataset} {args.target_patient}: "
        f"weight={result['weight_selection']['selected_hemodynamic_weight']:.2f} "
        f"fixed={result['models']['fixed_hemodynamic_fusion']['balanced_accuracy']:.4f} "
        f"nested={result['models']['nested_weight_ahef']['balanced_accuracy']:.4f}"
    )
    return 0


def build_inner_splits(
    patient_ids: np.ndarray,
    *,
    outer_target: str,
    max_inner_patients: int | None = None,
) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Build inner LOSO folds that exclude the untouched outer patient."""

    values = np.asarray(patient_ids).astype(str)
    available = sorted(
        set(values.tolist()) - {str(outer_target)},
        key=_patient_sort_key,
    )
    if max_inner_patients is not None:
        if max_inner_patients < 1:
            raise ValueError("max_inner_patients must be positive")
        available = available[: int(max_inner_patients)]
    splits = []
    for inner_target in available:
        inner_train = np.flatnonzero(
            (values != str(outer_target)) & (values != inner_target)
        )
        inner_valid = np.flatnonzero(values == inner_target)
        if not inner_train.size or not inner_valid.size:
            raise RuntimeError("nested LOSO produced an empty train or validation split")
        if str(outer_target) in set(values[inner_train]) or inner_target in set(values[inner_train]):
            raise RuntimeError("nested LOSO training split contains an excluded patient")
        splits.append((inner_target, inner_train, inner_valid))
    return splits


def run_fold(
    args: argparse.Namespace,
    *,
    cache: Any,
    manifest: dict[str, Any],
    protocol_sha256: str,
    cache_path: Path,
) -> dict[str, Any]:
    target = str(args.target_patient)
    run_dir = args.output_root.resolve() / args.dataset / f"test_{target}"
    if args.force and run_dir.exists():
        shutil.rmtree(run_dir)
    if args.resume and (run_dir / "COMPLETED").is_file():
        return json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    if run_dir.exists() and any(run_dir.iterdir()) and not args.resume:
        raise FileExistsError(f"run directory exists: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "FAILED").unlink(missing_ok=True)
    try:
        result = _run_fold_impl(
            args,
            cache=cache,
            manifest=manifest,
            protocol_sha256=protocol_sha256,
            cache_path=cache_path,
            run_dir=run_dir,
        )
    except Exception:
        (run_dir / "FAILED").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    write_json(run_dir / "metrics.json", result)
    (run_dir / "COMPLETED").write_text("ok\n", encoding="ascii")
    return result


def _run_fold_impl(
    args: argparse.Namespace,
    *,
    cache: Any,
    manifest: dict[str, Any],
    protocol_sha256: str,
    cache_path: Path,
    run_dir: Path,
) -> dict[str, Any]:
    started = time.perf_counter()
    matrix = cache.matrix
    features = hemobasis_anchor_features(matrix)
    patient_ids = np.asarray([str(row["patient_id"]) for row in matrix.metadata])
    event_ids = np.asarray([str(row["event_key"]) for row in matrix.metadata])
    target = str(args.target_patient)
    outer_test = np.flatnonzero(patient_ids == target)
    outer_train = np.flatnonzero(patient_ids != target)
    if not outer_test.size or not outer_train.size:
        raise KeyError(f"unknown or empty target patient {target}")
    if set(patient_ids[outer_test]) & set(patient_ids[outer_train]):
        raise RuntimeError("invalid outer patient split")
    labels = tuple(int(value) for value in sorted(np.unique(matrix.y).tolist()))

    outer_anchor = fit_fixed_fusion_anchor(
        features.X_statistics[outer_train],
        features.X_hrf[outer_train],
        matrix.y[outer_train],
        labels=labels,
        seed=args.seed,
    )
    outer_predictions = outer_anchor.predict(
        features.X_statistics[outer_test], features.X_hrf[outer_test]
    )

    smoke_limit = int(manifest["selection"]["smoke_inner_patients"]) if args.mode == "smoke" else None
    inner_splits = build_inner_splits(
        patient_ids,
        outer_target=target,
        max_inner_patients=smoke_limit,
    )
    inner_predictions = []
    inner_audit = []
    for inner_target, inner_train, inner_valid in inner_splits:
        inner_anchor = fit_fixed_fusion_anchor(
            features.X_statistics[inner_train],
            features.X_hrf[inner_train],
            matrix.y[inner_train],
            labels=labels,
            seed=args.seed,
        )
        prediction = inner_anchor.predict(
            features.X_statistics[inner_valid], features.X_hrf[inner_valid]
        )
        inner_predictions.append(
            {
                "patient_id": inner_target,
                "y_true": matrix.y[inner_valid].astype(np.int64),
                "classes": labels,
                "event_probabilities": prediction["event_lr"],
                "hemodynamic_probabilities": prediction["classical_hemodynamic"],
            }
        )
        inner_audit.append(
            {
                "inner_target": inner_target,
                "fit_patient_count": int(np.unique(patient_ids[inner_train]).size),
                "fit_event_count": int(inner_train.size),
                "validation_event_count": int(inner_valid.size),
                "outer_target_absent_from_fit": target not in set(patient_ids[inner_train]),
                "inner_target_absent_from_fit": inner_target not in set(patient_ids[inner_train]),
            }
        )

    selection = select_subject_equal_fusion_weight(
        inner_predictions,
        weight_grid=manifest["selection"]["weight_grid"],
        ece_bins=int(manifest["analysis"]["ece_bins"]),
    )
    selection["mode"] = args.mode
    selection["outer_target"] = target
    selection["inner_split_audit"] = inner_audit
    selection["leakage_audit_passed"] = bool(
        len({row["inner_target"] for row in inner_audit}) == len(inner_audit)
        and all(row["outer_target_absent_from_fit"] for row in inner_audit)
        and all(row["inner_target_absent_from_fit"] for row in inner_audit)
    )
    if not selection["leakage_audit_passed"]:
        raise RuntimeError("nested weight-selection leakage audit failed")

    event = outer_predictions["event_lr"]
    hemodynamic = outer_predictions["classical_hemodynamic"]
    fixed = outer_predictions["fixed_fusion"]
    nested = fuse_probability_views(
        event,
        hemodynamic,
        hemodynamic_weight=selection["selected_hemodynamic_weight"],
    )
    models = {
        "event_lr": event,
        "hemodynamic_branch": hemodynamic,
        "fixed_hemodynamic_fusion": fixed,
        "nested_weight_ahef": nested,
    }
    if list(models) != list(manifest["models"]):
        raise RuntimeError("nested-weight model order differs from frozen protocol")
    y_true = matrix.y[outer_test].astype(np.int64)
    metrics = {
        model: metric_record(y_true, probabilities, labels=labels)
        for model, probabilities in models.items()
    }

    selection_path = run_dir / "weight_selection.json"
    write_json(selection_path, selection)
    prediction_path = run_dir / "probabilities.npz"
    np.savez_compressed(
        prediction_path,
        y_true=y_true,
        classes=np.asarray(labels, dtype=np.int64),
        event_ids=event_ids[outer_test],
        patient_ids=patient_ids[outer_test],
        selected_hemodynamic_weight=np.asarray(
            [selection["selected_hemodynamic_weight"]], dtype=np.float32
        ),
        **{f"{model}__probabilities": value.astype(np.float32) for model, value in models.items()},
    )
    return {
        "protocol": manifest["protocol_id"],
        "protocol_sha256": protocol_sha256,
        "dataset": args.dataset,
        "target_patient": target,
        "seed": int(args.seed),
        "mode": args.mode,
        "train_patient_count": int(np.unique(patient_ids[outer_train]).size),
        "test_event_count": int(outer_test.size),
        "classes": list(labels),
        "models": metrics,
        "weight_selection": {
            "selected_hemodynamic_weight": selection["selected_hemodynamic_weight"],
            "inner_patient_count": selection["inner_patient_count"],
            "leakage_audit_passed": selection["leakage_audit_passed"],
        },
        "training_reports": {"outer_anchor": outer_anchor.report()},
        "artifacts": {
            "cache": cache_path.as_posix(),
            "cache_sha256": file_sha256(cache_path),
            "cache_sidecar_sha256": file_sha256(cache_path.with_suffix(".json")),
            "probabilities": prediction_path.as_posix(),
            "probabilities_sha256": file_sha256(prediction_path),
            "weight_selection": selection_path.as_posix(),
            "weight_selection_sha256": file_sha256(selection_path),
        },
        "wall_seconds": time.perf_counter() - started,
    }


def _patient_sort_key(value: str) -> tuple[str, int, str]:
    match = re.search(r"(\d+)$", value)
    if match is None:
        return value, 0, value
    return value[: match.start()], int(match.group(1)), value


if __name__ == "__main__":
    raise SystemExit(main())
