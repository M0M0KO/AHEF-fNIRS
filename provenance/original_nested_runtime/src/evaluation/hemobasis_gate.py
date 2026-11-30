"""Independent probability metrics and frozen V8 HemoBasis development gate."""

from __future__ import annotations

from collections import Counter
from typing import Any, Mapping, Sequence

import numpy as np

from src.evaluation.metrics import classification_metrics


FULL_MODEL = "full_hemobasis"
ANCHOR_MODEL = "fixed_fusion_anchor"
REQUIRED_DEVELOPMENT_MODELS = (
    FULL_MODEL,
    ANCHOR_MODEL,
    "ordinary_multiscale_tcn",
    "ordinary_full_finetuning",
    "unconditioned_adapter",
    "no_basis_supervision",
    "time_permuted_basis_conditioning",
)


def metrics_from_probabilities(
    y_true: Sequence[int],
    probabilities: np.ndarray,
    *,
    classes: Sequence[int],
    ece_bins: int = 10,
    collapse_threshold: float = 0.90,
) -> dict[str, Any]:
    """Recompute all V8 fold metrics directly from saved class probabilities."""

    targets = np.asarray(y_true, dtype=np.int64).reshape(-1)
    scores = np.asarray(probabilities, dtype=np.float64)
    labels = tuple(int(value) for value in classes)
    if not labels or len(labels) != len(set(labels)):
        raise ValueError("classes must be a non-empty unique sequence")
    if scores.ndim != 2 or scores.shape != (targets.shape[0], len(labels)):
        raise ValueError("probability matrix does not match targets and configured classes")
    if targets.size == 0:
        raise ValueError("cannot compute metrics for an empty target array")
    if set(int(value) for value in np.unique(targets)) - set(labels):
        raise ValueError("targets contain labels outside configured classes")
    if not np.isfinite(scores).all():
        raise ValueError("probabilities contain non-finite values")
    if np.any(scores < -1e-8) or np.any(scores > 1.0 + 1e-8):
        raise ValueError("probabilities must lie in [0, 1]")
    if not np.allclose(scores.sum(axis=1), 1.0, atol=1e-6, rtol=0.0):
        raise ValueError("probability rows must sum to one")
    if ece_bins < 1:
        raise ValueError("ece_bins must be positive")
    if not 0.0 < collapse_threshold <= 1.0:
        raise ValueError("collapse_threshold must lie in (0, 1]")

    encoded = np.asarray([labels.index(int(value)) for value in targets], dtype=np.int64)
    predicted_indices = scores.argmax(axis=1)
    predictions = np.asarray([labels[index] for index in predicted_indices], dtype=np.int64)
    base = classification_metrics(
        targets,
        predictions,
        y_score=scores,
        labels=labels,
    )
    clipped = np.clip(scores[np.arange(targets.size), encoded], np.finfo(float).eps, 1.0)
    negative_log_likelihood = float(-np.log(clipped).mean())
    one_hot = np.eye(len(labels), dtype=np.float64)[encoded]
    brier = float(np.square(scores - one_hot).sum(axis=1).mean())
    confidence = scores.max(axis=1)
    correct = predictions == targets
    bin_index = np.minimum((confidence * ece_bins).astype(np.int64), ece_bins - 1)
    ece = 0.0
    reliability_bins: list[dict[str, Any]] = []
    for index in range(ece_bins):
        selected = bin_index == index
        count = int(selected.sum())
        if count:
            mean_confidence = float(confidence[selected].mean())
            accuracy = float(correct[selected].mean())
            ece += (count / targets.size) * abs(accuracy - mean_confidence)
        else:
            mean_confidence = None
            accuracy = None
        reliability_bins.append(
            {
                "bin": index,
                "lower": index / ece_bins,
                "upper": (index + 1) / ece_bins,
                "count": count,
                "mean_confidence": mean_confidence,
                "accuracy": accuracy,
            }
        )

    counts = Counter(int(value) for value in predictions.tolist())
    predicted_counts = {str(label): int(counts.get(label, 0)) for label in labels}
    predicted_class_count = int(sum(value > 0 for value in predicted_counts.values()))
    top_fraction = float(max(predicted_counts.values()) / targets.size)
    collapsed = bool(
        predicted_class_count < len(labels) or top_fraction >= collapse_threshold
    )
    return {
        **base,
        "negative_log_likelihood": negative_log_likelihood,
        "brier": brier,
        "ece": float(ece),
        "ece_bins": int(ece_bins),
        "reliability_bins": reliability_bins,
        "predicted_counts": predicted_counts,
        "predicted_class_count": predicted_class_count,
        "top_predicted_fraction": top_fraction,
        "collapse_threshold": float(collapse_threshold),
        "collapsed": collapsed,
    }


def select_safe_fusion_weight(
    patient_predictions: Sequence[Mapping[str, Any]],
    *,
    weight_grid: Sequence[float],
    ece_bins: int = 10,
) -> dict[str, Any]:
    """Select a fold-safe fusion constant using source-inner patients only."""

    if not patient_predictions:
        raise ValueError("safe fusion requires at least one source-inner patient")
    weights = tuple(sorted(set(float(value) for value in weight_grid)))
    if not weights or any(value < 0.0 or value > 1.0 for value in weights):
        raise ValueError("fusion weights must be unique values in [0, 1]")
    if 0.0 not in weights:
        raise ValueError("fusion grid must retain the zero-weight anchor fallback")

    candidates: list[dict[str, Any]] = []
    for weight in weights:
        patient_rows = []
        for item in patient_predictions:
            anchor = np.asarray(item["anchor_probabilities"], dtype=np.float64)
            deep = np.asarray(item["deep_probabilities"], dtype=np.float64)
            if anchor.shape != deep.shape:
                raise ValueError("anchor and deep probability matrices differ in shape")
            fused = (1.0 - weight) * anchor + weight * deep
            metrics = metrics_from_probabilities(
                item["y_true"],
                fused,
                classes=item["classes"],
                ece_bins=ece_bins,
            )
            patient_rows.append(
                {
                    "patient_id": str(item["patient_id"]),
                    "balanced_accuracy": float(metrics["balanced_accuracy"]),
                    "negative_log_likelihood": float(metrics["negative_log_likelihood"]),
                }
            )
        candidates.append(
            {
                "weight": weight,
                "patient_equal_balanced_accuracy": float(
                    np.mean([row["balanced_accuracy"] for row in patient_rows])
                ),
                "patient_equal_negative_log_likelihood": float(
                    np.mean([row["negative_log_likelihood"] for row in patient_rows])
                ),
                "patients": patient_rows,
            }
        )

    best = candidates[0]
    tolerance = 1e-12
    for candidate in candidates[1:]:
        better_bacc = (
            candidate["patient_equal_balanced_accuracy"]
            > best["patient_equal_balanced_accuracy"] + tolerance
        )
        tied_bacc = abs(
            candidate["patient_equal_balanced_accuracy"]
            - best["patient_equal_balanced_accuracy"]
        ) <= tolerance
        better_nll = (
            candidate["patient_equal_negative_log_likelihood"]
            < best["patient_equal_negative_log_likelihood"] - tolerance
        )
        tied_nll = abs(
            candidate["patient_equal_negative_log_likelihood"]
            - best["patient_equal_negative_log_likelihood"]
        ) <= tolerance
        if better_bacc or (tied_bacc and better_nll) or (
            tied_bacc and tied_nll and candidate["weight"] < best["weight"]
        ):
            best = candidate
    return {
        "selection_scope": "source_inner_session_forward_patients_only",
        "selection_order": "patient_equal_bacc_then_lower_nll_then_smaller_weight",
        "selected_weight": float(best["weight"]),
        "candidates": candidates,
    }


def evaluate_development_gate(
    rows: Sequence[Mapping[str, Any]],
    *,
    protocol_manifest: Mapping[str, Any],
) -> dict[str, Any]:
    """Evaluate the immutable 3+3-patient V8 Development Gate."""

    expected = {
        "nitrc_stroke_nirs": tuple(
            str(value) for value in protocol_manifest["patient_roles"]["nitrc_development_targets"]
        ),
        "hefmi_ich_patient": tuple(
            str(value) for value in protocol_manifest["patient_roles"]["hefmi_development_targets"]
        ),
    }
    confirmation = {
        str(value)
        for key in ("nitrc_confirmation_targets", "hefmi_confirmation_targets")
        for value in protocol_manifest["patient_roles"][key]
    }
    development_seed = int(protocol_manifest["training"]["development_seed"])
    gate_spec = protocol_manifest["development_gate"]
    normalized = [dict(row) for row in rows]
    keys = [
        (str(row.get("dataset")), str(row.get("target_patient")), str(row.get("model_key")))
        for row in normalized
    ]
    duplicates = sorted(key for key, count in Counter(keys).items() if count > 1)
    observed_targets = {
        dataset: {
            str(row.get("target_patient"))
            for row in normalized
            if str(row.get("dataset")) == dataset
        }
        for dataset in expected
    }
    missing_rows = [
        (dataset, patient, model)
        for dataset, patients in expected.items()
        for patient in patients
        for model in REQUIRED_DEVELOPMENT_MODELS
        if (dataset, patient, model) not in set(keys)
    ]
    unexpected_targets = sorted(
        (dataset, patient)
        for dataset, patients in observed_targets.items()
        for patient in patients - set(expected[dataset])
    )
    confirmation_rows = sorted(
        (str(row.get("dataset")), str(row.get("target_patient")), str(row.get("model_key")))
        for row in normalized
        if str(row.get("target_patient")) in confirmation
    )
    wrong_seeds = sorted(
        {
            int(row["seed"])
            for row in normalized
            if row.get("seed") is not None and int(row["seed"]) != development_seed
        }
    )
    completeness = {
        "passed": not duplicates
        and not missing_rows
        and not unexpected_targets
        and not confirmation_rows
        and not wrong_seeds,
        "expected_rows": sum(len(patients) for patients in expected.values())
        * len(REQUIRED_DEVELOPMENT_MODELS),
        "observed_rows": len(normalized),
        "duplicates": [list(value) for value in duplicates],
        "missing_rows": [list(value) for value in missing_rows],
        "unexpected_targets": [list(value) for value in unexpected_targets],
        "confirmation_rows": [list(value) for value in confirmation_rows],
        "wrong_seeds": wrong_seeds,
    }
    checks = [
        _gate_check("development_result_completeness", completeness["passed"], completeness)
    ]
    if not completeness["passed"]:
        return {
            "gate": "v8_hemobasis_development",
            "passed": False,
            "completeness": completeness,
            "aggregates": {},
            "checks": checks,
            "failure_action": gate_spec["failure_action"],
        }

    by_key = {
        (str(row["dataset"]), str(row["target_patient"]), str(row["model_key"])): row
        for row in normalized
    }
    aggregates: dict[str, Any] = {"datasets": {}, "pooled": {}}
    all_full_rows = []
    for dataset, patients in expected.items():
        deltas = []
        nll_deltas = []
        for patient in patients:
            full = by_key[(dataset, patient, FULL_MODEL)]
            anchor = by_key[(dataset, patient, ANCHOR_MODEL)]
            deltas.append(float(full["balanced_accuracy"]) - float(anchor["balanced_accuracy"]))
            nll_deltas.append(
                float(full["negative_log_likelihood"])
                - float(anchor["negative_log_likelihood"])
            )
            all_full_rows.append(full)
        dataset_summary = {
            "mean_bacc_delta_vs_anchor": float(np.mean(deltas)),
            "nonnegative_patient_deltas": int(sum(value >= 0.0 for value in deltas)),
            "patient_bacc_deltas": {
                patient: float(value) for patient, value in zip(patients, deltas, strict=True)
            },
            "mean_nll_worsening_vs_anchor": float(np.mean(nll_deltas)),
        }
        aggregates["datasets"][dataset] = dataset_summary
        checks.extend(
            [
                _gate_check(
                    f"{dataset}:mean_bacc_delta_vs_anchor",
                    dataset_summary["mean_bacc_delta_vs_anchor"]
                    >= float(gate_spec["mean_bacc_delta_vs_anchor_each_dataset_min"]),
                    dataset_summary,
                ),
                _gate_check(
                    f"{dataset}:nonnegative_patient_deltas",
                    dataset_summary["nonnegative_patient_deltas"]
                    >= int(gate_spec["nonnegative_patient_deltas_each_dataset_min_count"]),
                    dataset_summary,
                ),
                _gate_check(
                    f"{dataset}:nll_worsening_vs_anchor",
                    dataset_summary["mean_nll_worsening_vs_anchor"]
                    <= float(gate_spec["mean_nll_worsening_vs_anchor_each_dataset_max"]),
                    dataset_summary,
                ),
            ]
        )

    comparator_thresholds = {
        "unconditioned_adapter": "pooled_delta_vs_unconditioned_adapter_min_exclusive",
        "no_basis_supervision": "pooled_delta_vs_no_basis_supervision_min_exclusive",
        "time_permuted_basis_conditioning": (
            "pooled_delta_vs_time_permuted_conditioning_min_exclusive"
        ),
    }
    for comparator, threshold_key in comparator_thresholds.items():
        deltas = [
            float(by_key[(dataset, patient, FULL_MODEL)]["balanced_accuracy"])
            - float(by_key[(dataset, patient, comparator)]["balanced_accuracy"])
            for dataset, patients in expected.items()
            for patient in patients
        ]
        mean_delta = float(np.mean(deltas))
        aggregates["pooled"][f"mean_bacc_delta_vs_{comparator}"] = mean_delta
        checks.append(
            _gate_check(
                f"pooled:full_vs_{comparator}",
                mean_delta > float(gate_spec[threshold_key]),
                {"mean_bacc_delta": mean_delta, "threshold_key": threshold_key},
            )
        )

    collapsed = int(sum(bool(row["collapsed"]) for row in all_full_rows))
    gate_values = np.asarray([float(row["gate_mean"]) for row in all_full_rows], dtype=float)
    nonfinite_count = int(
        sum(
            int(row.get("gate_nonfinite_count", 0))
            + int(row.get("adapter_nonfinite_count", 0))
            for row in all_full_rows
        )
    )
    lower, upper = (float(value) for value in gate_spec["gate_patient_mean_allowed_interval"])
    aggregates["pooled"].update(
        {
            "full_collapsed_target_folds": collapsed,
            "full_gate_patient_mean_min": float(gate_values.min()),
            "full_gate_patient_mean_max": float(gate_values.max()),
            "full_gate_or_adapter_nonfinite": nonfinite_count,
        }
    )
    checks.extend(
        [
            _gate_check(
                "full:collapsed_target_folds",
                collapsed <= int(gate_spec["collapsed_target_folds_max"]),
                {"collapsed": collapsed},
            ),
            _gate_check(
                "full:gate_patient_mean_interval",
                bool(np.isfinite(gate_values).all())
                and bool(np.all(gate_values >= lower))
                and bool(np.all(gate_values <= upper)),
                {"minimum": float(gate_values.min()), "maximum": float(gate_values.max())},
            ),
            _gate_check(
                "full:gate_or_adapter_nonfinite",
                nonfinite_count <= int(gate_spec["gate_or_adapter_nonfinite_allowed"]),
                {"count": nonfinite_count},
            ),
        ]
    )
    return {
        "gate": "v8_hemobasis_development",
        "passed": all(bool(item["passed"]) for item in checks),
        "completeness": completeness,
        "aggregates": aggregates,
        "checks": checks,
        "failure_action": gate_spec["failure_action"],
    }


def _gate_check(name: str, passed: bool, detail: Any) -> dict[str, Any]:
    return {"name": name, "passed": bool(passed), "detail": detail}
