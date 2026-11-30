#!/usr/bin/env python3
"""Run one or all multiscale TCN event-level patient LOSO folds."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.hemobasis_dataset import (  # noqa: E402
    HemoBasisEventCache,
    load_hemobasis_event_cache,
    verify_embedded_payload_hash,
)
from src.evaluation.factorized_laterality import conditional_laterality_metrics  # noqa: E402
from src.evaluation.probability_metrics import metrics_from_probabilities  # noqa: E402
from src.models.factorized_laterality_tcn import (  # noqa: E402
    FACTORIZED_LATERALITY_MODELS,
    FactorizedLateralityTCN,
    FactorizedLateralityTCNConfig,
)
from src.training.factorized_laterality import RawEventStandardizer  # noqa: E402
from src.training.factorized_laterality_trainer import (  # noqa: E402
    FactorizedArrays,
    FactorizedTrainingConfig,
    predict_factorized_tcn,
    refit_for_selected_epochs,
    resolve_torch_device,
    stable_json_sha256,
    train_with_patient_validation,
)
from src.training.trainer import make_validation_split  # noqa: E402


DATASETS = ("nitrc_stroke_nirs", "hefmi_ich_patient")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--model-key", choices=FACTORIZED_LATERALITY_MODELS, required=True)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--target-patient")
    target.add_argument("--all-folds", action="store_true")
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--mode", choices=("formal", "smoke"), default="formal")
    parser.add_argument(
        "--cache-root",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "ahef_event_cache",
    )
    parser.add_argument(
        "--protocol-manifest",
        type=Path,
        default=PROJECT_ROOT / "configs/multiscale_tcn_protocol.json",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "multiscale_tcn",
    )
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--min-epochs", type=int)
    parser.add_argument("--patience", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--gradient-clip-norm", type=float)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--amp-dtype", choices=("bfloat16", "float16"))
    parser.add_argument("--tf32", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-events-per-patient", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest_path = args.protocol_manifest.resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    protocol_sha256 = verify_embedded_payload_hash(manifest, field="protocol_sha256")
    validate_identity_reference(manifest)
    cache_name = str(manifest["datasets"]["cache_files"][args.dataset])
    cache = load_hemobasis_event_cache(args.cache_root.resolve() / cache_name, verify_hashes=True)
    patients = validate_cache(cache, dataset=args.dataset, manifest=manifest)
    targets = patients if args.all_folds else [str(args.target_patient)]
    missing = sorted(set(targets) - set(patients))
    if missing:
        raise ValueError(f"unknown target patients: {missing}")
    resolved = resolve_training_settings(args, manifest)
    results = [
        run_fold(
            args,
            cache=cache,
            manifest=manifest,
            protocol_sha256=protocol_sha256,
            target_patient=patient,
            resolved=resolved,
        )
        for patient in targets
    ]
    summary_root = args.output_root.resolve() / args.dataset / args.model_key / f"seed_{args.seed}"
    summary_path = (
        summary_root / "loso_summary.json"
        if args.all_folds
        else summary_root / f"test_{targets[0]}" / "runner_summary.json"
    )
    _write_json(
        summary_path,
        {
            "protocol_sha256": protocol_sha256,
            "dataset": args.dataset,
            "model_key": args.model_key,
            "seed": args.seed,
            "mode": args.mode,
            "folds": results,
        },
    )
    print(f"Wrote multiscale TCN LOSO summary: {summary_path}")
    return 0


def validate_identity_reference(manifest: dict[str, Any]) -> None:
    reference = manifest["datasets"]["identity_reference"]
    path = (PROJECT_ROOT / str(reference["path"])).resolve()
    observed = _file_sha256(path)
    if observed != str(reference["sha256"]):
        raise ValueError(
            f"identity reference hash mismatch: expected={reference['sha256']} observed={observed}"
        )


def validate_cache(
    cache: HemoBasisEventCache,
    *,
    dataset: str,
    manifest: dict[str, Any],
) -> list[str]:
    if cache.dataset != dataset:
        raise ValueError(f"cache dataset mismatch: expected={dataset} observed={cache.dataset}")
    identity_path = PROJECT_ROOT / manifest["datasets"]["identity_reference"]["path"]
    identity_manifest = json.loads(identity_path.read_text(encoding="utf-8"))
    identity = identity_manifest["datasets"]["identity_sources"][dataset]
    expected_patients = sorted(
        [str(value) for value in identity["patient_ids"]], key=_patient_sort_key
    )
    observed_patients = sorted(
        {str(row["patient_id"]) for row in cache.matrix.metadata}, key=_patient_sort_key
    )
    if observed_patients != expected_patients:
        raise ValueError("cache patient identities differ from the protocol identity reference")
    expected_count = int(manifest["datasets"]["expected_patient_counts"][dataset])
    if len(observed_patients) != expected_count:
        raise ValueError(f"expected {expected_count} patients, observed {len(observed_patients)}")
    if cache.protocol.get("split_sha256") != identity["embedded_split_sha256"]:
        raise ValueError("cache corrected-identity split hash differs from identity reference")
    event_ids = [str(row["event_key"]) for row in cache.matrix.metadata]
    if len(event_ids) != len(set(event_ids)):
        raise ValueError("cache contains duplicate event identities")
    expected_shape = (2, cache.matrix.channels, int(manifest["signals"]["time_samples"]))
    if cache.matrix.X_raw.shape[1:] != expected_shape:
        raise ValueError(
            f"cache raw tensor differs from the multiscale TCN signal contract: {cache.matrix.X_raw.shape[1:]}"
        )
    expected_labels = tuple(manifest["labels"][dataset]["ordered_original_labels"])
    observed_labels = tuple(sorted(np.unique(cache.matrix.y).astype(int).tolist()))
    if observed_labels != expected_labels:
        raise ValueError(f"cache labels differ: expected={expected_labels} observed={observed_labels}")
    return observed_patients


def resolve_training_settings(args: argparse.Namespace, manifest: dict[str, Any]) -> dict[str, Any]:
    training_protocol = manifest["training"]
    mapping = {
        "epochs": "epochs_max",
        "min_epochs": "min_epochs",
        "patience": "patience",
        "batch_size": "batch_size",
        "learning_rate": "learning_rate",
        "weight_decay": "weight_decay",
        "gradient_clip_norm": "gradient_clip_norm",
    }
    values: dict[str, Any] = {}
    for argument, field in mapping.items():
        requested = getattr(args, argument)
        protocol_value = training_protocol[field]
        if args.mode == "formal" and requested is not None and requested != protocol_value:
            raise ValueError(
                f"formal run cannot override protocol {argument}: {requested} != {protocol_value}"
            )
        values[argument] = protocol_value if requested is None else requested
    if args.mode == "smoke":
        values["min_epochs"] = min(int(values["min_epochs"]), int(values["epochs"]))
        values["patience"] = min(int(values["patience"]), int(values["epochs"]))
    if args.mode == "formal" and args.max_events_per_patient is not None:
        raise ValueError("formal runs cannot limit events per patient")
    if args.max_events_per_patient is not None and args.max_events_per_patient < 6:
        raise ValueError("max-events-per-patient must be at least six")
    device = resolve_torch_device(args.device)
    amp = bool(device.type == "cuda") if args.amp is None else bool(args.amp)
    amp_dtype = args.amp_dtype or str(training_protocol["amp_dtype_h100"])
    tf32 = bool(training_protocol["tf32"]) if args.tf32 is None else bool(args.tf32)
    allowed_seeds = [int(training_protocol["screening_seed"])] + [
        int(value) for value in training_protocol["confirmation_seeds"]
    ]
    if args.mode == "formal":
        if not amp or amp_dtype != training_protocol["amp_dtype_h100"] or tf32 != bool(training_protocol["tf32"]):
            raise ValueError("formal run AMP/TF32 settings differ from the analysis protocol")
        if args.seed not in allowed_seeds:
            raise ValueError("formal run seed is not in the protocol seed set")
    values.update(
        {
            "device": str(device),
            "amp": amp,
            "amp_dtype": amp_dtype,
            "tf32": tf32,
            "num_workers": int(args.num_workers),
            "inner_validation_fraction": float(training_protocol["inner_validation_fraction"]),
        }
    )
    return values


def run_fold(
    args: argparse.Namespace,
    *,
    cache: HemoBasisEventCache,
    manifest: dict[str, Any],
    protocol_sha256: str,
    target_patient: str,
    resolved: dict[str, Any],
) -> dict[str, Any]:
    run_dir = (
        args.output_root.resolve()
        / args.dataset
        / args.model_key
        / f"seed_{args.seed}"
        / f"test_{target_patient}"
    )
    if args.force and run_dir.exists():
        shutil.rmtree(run_dir)
    if (run_dir / "COMPLETED").is_file() and args.resume:
        result = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
        print(f"SKIP completed multiscale TCN fold: {run_dir}")
        return result
    if run_dir.exists() and any(run_dir.iterdir()) and not args.resume:
        raise FileExistsError(f"run directory exists; use --resume or --force: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "FAILED").unlink(missing_ok=True)
    started = time.perf_counter()
    try:
        result = _run_fold_impl(
            args,
            cache=cache,
            manifest=manifest,
            protocol_sha256=protocol_sha256,
            target_patient=target_patient,
            resolved=resolved,
            run_dir=run_dir,
        )
    except Exception:
        (run_dir / "FAILED").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    result["wall_seconds"] = time.perf_counter() - started
    _write_json(run_dir / "metrics.json", result)
    (run_dir / "COMPLETED").write_text("ok\n", encoding="ascii")
    conditional = result["metrics"].get("conditional_laterality")
    conditional_text = (
        f" conditional_bacc={conditional['balanced_accuracy']:.4f}"
        if conditional is not None
        else ""
    )
    print(
        f"multiscale TCN {args.dataset} {target_patient} {args.model_key} seed={args.seed}: "
        f"bacc={result['metrics']['balanced_accuracy']:.4f} "
        f"f1={result['metrics']['macro_f1']:.4f}{conditional_text}",
        flush=True,
    )
    return result


def _run_fold_impl(
    args: argparse.Namespace,
    *,
    cache: HemoBasisEventCache,
    manifest: dict[str, Any],
    protocol_sha256: str,
    target_patient: str,
    resolved: dict[str, Any],
    run_dir: Path,
) -> dict[str, Any]:
    matrix = cache.matrix
    patient_ids = np.asarray([str(row["patient_id"]) for row in matrix.metadata])
    event_ids = np.asarray([str(row["event_key"]) for row in matrix.metadata])
    selected_indices = np.arange(matrix.events_loaded, dtype=np.int64)
    if args.max_events_per_patient is not None:
        selected_indices = limit_events_per_patient(
            matrix.y,
            patient_ids,
            max_events=int(args.max_events_per_patient),
            seed=args.seed,
        )
    selected_patients = patient_ids[selected_indices]
    test_indices = selected_indices[selected_patients == target_patient]
    outer_train_indices = selected_indices[selected_patients != target_patient]
    if not test_indices.size or not outer_train_indices.size:
        raise ValueError("outer fold has an empty train or test partition")
    if target_patient in set(patient_ids[outer_train_indices].tolist()):
        raise RuntimeError("target patient leaked into outer training")

    classes = tuple(int(value) for value in sorted(np.unique(matrix.y[selected_indices]).tolist()))
    expected_classes = tuple(manifest["labels"][args.dataset]["ordered_original_labels"])
    if classes != expected_classes:
        raise ValueError(f"selected labels differ from protocol: {classes} != {expected_classes}")
    label_to_index = {label: index for index, label in enumerate(classes)}
    encoded_all = np.asarray([label_to_index[int(value)] for value in matrix.y], dtype=np.int64)
    split = make_validation_split(
        encoded_all[outer_train_indices],
        val_fraction=float(resolved["inner_validation_fraction"]),
        random_state=args.seed,
        groups=patient_ids[outer_train_indices],
    )
    if not split.validation_used:
        raise ValueError("multiscale TCN requires grouped source-patient inner validation")
    inner_train_indices = outer_train_indices[split.train_indices]
    inner_validation_indices = outer_train_indices[split.validation_indices]
    inner_train_patients = sorted(
        set(patient_ids[inner_train_indices].tolist()), key=_patient_sort_key
    )
    inner_validation_patients = sorted(
        set(patient_ids[inner_validation_indices].tolist()), key=_patient_sort_key
    )
    if set(inner_train_patients) & set(inner_validation_patients):
        raise RuntimeError("inner train and validation patients overlap")

    model_config = _model_config(
        manifest,
        dataset=args.dataset,
        n_channels=matrix.channels,
        n_classes=len(classes),
        model_key=args.model_key,
    )
    run_config = {
        "protocol_sha256": protocol_sha256,
        "cache_path": cache.path.as_posix(),
        "cache_npz_sha256": _file_sha256(cache.path),
        "cache_sidecar_sha256": _file_sha256(cache.path.with_suffix(".json")),
        "dataset": args.dataset,
        "target_patient": target_patient,
        "model_key": args.model_key,
        "seed": args.seed,
        "mode": args.mode,
        "classes": list(classes),
        "model_config": model_config.to_dict(),
        "training": resolved,
        "event_limit_per_patient": args.max_events_per_patient,
        "outer_train_patients": sorted(
            set(patient_ids[outer_train_indices].tolist()), key=_patient_sort_key
        ),
        "inner_train_patients": inner_train_patients,
        "inner_validation_patients": inner_validation_patients,
        "test_patient": target_patient,
        "event_counts": {
            "inner_train": int(inner_train_indices.size),
            "inner_validation": int(inner_validation_indices.size),
            "outer_train": int(outer_train_indices.size),
            "outer_test": int(test_indices.size),
        },
        "event_hashes": {
            "inner_train": _event_ids_sha256(event_ids[inner_train_indices]),
            "inner_validation": _event_ids_sha256(event_ids[inner_validation_indices]),
            "outer_train": _event_ids_sha256(event_ids[outer_train_indices]),
            "outer_test": _event_ids_sha256(event_ids[test_indices]),
        },
    }
    _write_json(run_dir / "run_config.json", run_config)

    inner_standardizer = RawEventStandardizer.fit(matrix.X_raw[inner_train_indices])
    inner_train = prepare_arrays(
        cache,
        inner_train_indices,
        encoded_labels=encoded_all,
        standardizer=inner_standardizer,
    )
    inner_validation = prepare_arrays(
        cache,
        inner_validation_indices,
        encoded_labels=encoded_all,
        standardizer=inner_standardizer,
    )
    _save_standardizer(run_dir / "inner_standardizer.npz", inner_standardizer)
    inner_contract = stable_json_sha256(
        {
            "phase": "inner_selection",
            "run_config": run_config,
            "train_event_hash": run_config["event_hashes"]["inner_train"],
            "validation_event_hash": run_config["event_hashes"]["inner_validation"],
        }
    )
    _seed_before_initialization(args.seed)
    inner_model = FactorizedLateralityTCN(model_config)
    inner_result = train_with_patient_validation(
        inner_model,
        inner_train,
        inner_validation,
        config=_training_config(
            resolved,
            seed=args.seed,
            checkpoint_dir=run_dir / "inner_checkpoints",
            resume=args.resume,
        ),
        run_contract_sha256=inner_contract,
    )
    selected_epochs = int(inner_result["best_epoch"])

    outer_standardizer = RawEventStandardizer.fit(matrix.X_raw[outer_train_indices])
    outer_train = prepare_arrays(
        cache,
        outer_train_indices,
        encoded_labels=encoded_all,
        standardizer=outer_standardizer,
    )
    outer_test = prepare_arrays(
        cache,
        test_indices,
        encoded_labels=encoded_all,
        standardizer=outer_standardizer,
    )
    _save_standardizer(run_dir / "outer_standardizer.npz", outer_standardizer)
    refit_contract = stable_json_sha256(
        {
            "phase": "outer_refit",
            "run_config": run_config,
            "selected_epochs": selected_epochs,
            "outer_train_event_hash": run_config["event_hashes"]["outer_train"],
        }
    )
    _seed_before_initialization(args.seed)
    final_model = FactorizedLateralityTCN(model_config)
    refit_result = refit_for_selected_epochs(
        final_model,
        outer_train,
        selected_epochs=selected_epochs,
        config=_training_config(
            resolved,
            seed=args.seed,
            checkpoint_dir=run_dir / "outer_refit_checkpoints",
            resume=args.resume,
        ),
        run_contract_sha256=refit_contract,
    )
    prediction = predict_factorized_tcn(
        final_model,
        outer_test,
        batch_size=int(resolved["batch_size"]),
        device=resolved["device"],
        amp=bool(resolved["amp"]),
        amp_dtype=str(resolved["amp_dtype"]),
    )
    probabilities = np.asarray(prediction["probabilities"], dtype=np.float32)
    actual_targets = matrix.y[test_indices].astype(np.int64)
    metrics = metrics_from_probabilities(actual_targets, probabilities, classes=classes)
    if args.dataset == "nitrc_stroke_nirs":
        roles = manifest["labels"][args.dataset]["roles"]
        metrics["conditional_laterality"] = conditional_laterality_metrics(
            actual_targets,
            probabilities,
            classes=classes,
            left_label=int(roles["left"]),
            right_label=int(roles["right"]),
        )
    else:
        metrics["conditional_laterality"] = None
    metrics["selected_epoch"] = selected_epochs
    prediction_path = run_dir / "predictions.npz"
    np.savez_compressed(
        prediction_path,
        y_true=actual_targets,
        y_encoded=outer_test.labels,
        classes=np.asarray(classes, dtype=np.int64),
        probabilities=probabilities,
        event_embeddings=np.asarray(prediction["event_embeddings"], dtype=np.float32),
        event_ids=event_ids[test_indices],
        patient_ids=patient_ids[test_indices],
    )
    _write_json(
        run_dir / "training_summary.json",
        {
            "inner": inner_result,
            "outer_refit": refit_result,
            "inner_contract_sha256": inner_contract,
            "refit_contract_sha256": refit_contract,
            "model_audit": final_model.audit(),
            "inner_standardizer": inner_standardizer.to_dict(),
            "outer_standardizer": outer_standardizer.to_dict(),
        },
    )
    return {
        "protocol_sha256": protocol_sha256,
        "dataset": args.dataset,
        "target_patient": target_patient,
        "fold_id": f"test_{target_patient}",
        "model_key": args.model_key,
        "seed": args.seed,
        "mode": args.mode,
        "screening_eligible": args.mode == "formal" and args.seed == 2024,
        "classes": list(classes),
        "n_test_events": int(test_indices.size),
        "metrics": metrics,
        "selected_epoch": selected_epochs,
        "inner_validation_patients": inner_validation_patients,
        "predictions_path": prediction_path.as_posix(),
        "predictions_sha256": _file_sha256(prediction_path),
        "run_config_sha256": stable_json_sha256(run_config),
        "inner_contract_sha256": inner_contract,
        "refit_contract_sha256": refit_contract,
    }


def prepare_arrays(
    cache: HemoBasisEventCache,
    indices: np.ndarray,
    *,
    encoded_labels: np.ndarray,
    standardizer: RawEventStandardizer,
) -> FactorizedArrays:
    rows = np.asarray(indices, dtype=np.int64)
    metadata = [cache.matrix.metadata[int(index)] for index in rows]
    return FactorizedArrays(
        raw=standardizer.transform(cache.matrix.X_raw[rows]),
        labels=encoded_labels[rows].astype(np.int64),
        patient_ids=np.asarray([str(item["patient_id"]) for item in metadata]),
        event_ids=np.asarray([str(item["event_key"]) for item in metadata]),
    )


def limit_events_per_patient(
    labels: np.ndarray,
    patient_ids: np.ndarray,
    *,
    max_events: int,
    seed: int,
) -> np.ndarray:
    """Deterministically retain class-stratified events for smoke only."""

    targets = np.asarray(labels)
    groups = np.asarray(patient_ids).astype(str)
    classes = sorted(np.unique(targets).tolist())
    if max_events < len(classes):
        raise ValueError("event limit is smaller than the class count")
    selected: list[int] = []
    for patient in sorted(np.unique(groups), key=_patient_sort_key):
        patient_rows: list[int] = []
        base = max_events // len(classes)
        remainder = max_events % len(classes)
        for class_position, label in enumerate(classes):
            rows = np.flatnonzero((groups == patient) & (targets == label))
            if not rows.size:
                raise ValueError(f"smoke patient {patient} is missing class {label}")
            budget = base + (1 if class_position < remainder else 0)
            payload = f"tcn|{seed}|{patient}|{label}".encode("utf-8")
            derived = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")
            generator = np.random.default_rng(derived)
            patient_rows.extend(generator.choice(rows, size=min(budget, rows.size), replace=False))
        selected.extend(sorted(int(value) for value in patient_rows))
    return np.asarray(sorted(selected), dtype=np.int64)


def _model_config(
    manifest: dict[str, Any],
    *,
    dataset: str,
    n_channels: int,
    n_classes: int,
    model_key: str,
) -> FactorizedLateralityTCNConfig:
    raw = manifest["models"]["shared_encoder"]
    labels = manifest["labels"][dataset]
    return FactorizedLateralityTCNConfig(
        n_channels=n_channels,
        n_classes=n_classes,
        task_mode=str(labels["task_mode"]),
        time_steps=int(manifest["signals"]["time_samples"]),
        stem_dim=int(raw["stem_dim"]),
        hidden_dim=int(raw["hidden_dim"]),
        temporal_blocks=int(raw["temporal_blocks"]),
        kernel_sizes=tuple(int(value) for value in raw["kernel_sizes"]),
        dilations=tuple(int(value) for value in raw["dilations"]),
        projection_dim=int(manifest["models"]["projection_dim"]),
        dropout=float(raw["dropout"]),
        model_key=model_key,
        lambda_contrastive=float(manifest["loss"]["lambda_contrastive"]),
        contrastive_temperature=float(manifest["loss"]["temperature"]),
        maximum_total_parameters=int(manifest["models"]["maximum_total_parameters"]),
    )


def _training_config(
    resolved: dict[str, Any],
    *,
    seed: int,
    checkpoint_dir: Path,
    resume: bool,
) -> FactorizedTrainingConfig:
    return FactorizedTrainingConfig(
        epochs=int(resolved["epochs"]),
        min_epochs=int(resolved["min_epochs"]),
        patience=int(resolved["patience"]),
        batch_size=int(resolved["batch_size"]),
        learning_rate=float(resolved["learning_rate"]),
        weight_decay=float(resolved["weight_decay"]),
        gradient_clip_norm=float(resolved["gradient_clip_norm"]),
        seed=seed,
        device=str(resolved["device"]),
        amp=bool(resolved["amp"]),
        amp_dtype=str(resolved["amp_dtype"]),
        tf32=bool(resolved["tf32"]),
        num_workers=int(resolved["num_workers"]),
        pin_memory=str(resolved["device"]).startswith("cuda"),
        checkpoint_dir=checkpoint_dir,
        resume=resume,
    )


def _seed_before_initialization(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _save_standardizer(path: Path, standardizer: RawEventStandardizer) -> None:
    np.savez(path, mean=standardizer.mean, scale=standardizer.scale)


def _event_ids_sha256(values: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(sorted(str(value) for value in values)).encode()).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _patient_sort_key(value: str) -> tuple[str, int]:
    prefix = value.rstrip("0123456789")
    suffix = value[len(prefix) :]
    return prefix, int(suffix) if suffix else 0


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


if __name__ == "__main__":
    raise SystemExit(main())
