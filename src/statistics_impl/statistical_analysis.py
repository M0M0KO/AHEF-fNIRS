#!/usr/bin/env python3
"""Build manuscript calibration, statistics, and figures from AHEF probabilities."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import warnings
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import balanced_accuracy_score, log_loss, roc_auc_score


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


DATASET_ORDER = ("nitrc", "hefmi_patient", "hefmi_healthy", "fine_mi", "shin_2017")
PATIENT_DATASETS = ("nitrc", "hefmi_patient")
DISPLAY_NAMES = {
    "nitrc": "NITRC stroke",
    "hefmi_patient": "HEFMI patient",
    "hefmi_healthy": "HEFMI healthy",
    "fine_mi": "FineMI",
    "shin_2017": "Shin 2017A",
}
MODEL_ORDER = ("baseline", "fixed_fusion", "training_selected_fusion")
MODEL_NAMES = {
    "baseline": "Event LR",
    "fixed_fusion": "Fixed 0.5 fusion",
    "training_selected_fusion": "Training-selected fusion",
}
MODEL_COLORS = {
    "baseline": "#333333",
    "fixed_fusion": "#D97706",
    "training_selected_fusion": "#2563A6",
}
DATASET_COLORS = {
    "nitrc": "#2A6F97",
    "hefmi_patient": "#C4475D",
    "hefmi_healthy": "#588157",
    "fine_mi": "#7A5195",
    "shin_2017": "#D08C32",
}
METRIC_DIRECTION = {
    "balanced_accuracy": "higher",
    "macro_auc": "higher",
    "nll": "lower",
    "brier": "lower",
    "ece": "lower",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "reports" / "ahef_subject_scores",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "reports" / "ahef_statistics",
    )
    parser.add_argument(
        "--figure-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "figures" / "ahef_statistics",
    )
    parser.add_argument("--ece-bins", type=int, default=10)
    parser.add_argument("--bootstrap-samples", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=2024)
    return parser.parse_args()


def multiclass_brier(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    labels: np.ndarray,
) -> float:
    """Return the unscaled multiclass Brier score, averaged over events."""

    y = np.asarray(y_true)
    scores = probability_matrix(probabilities)
    classes = np.asarray(labels)
    if scores.shape[1] != classes.size or y.shape != (scores.shape[0],):
        raise ValueError("Brier inputs have inconsistent shapes")
    class_to_index = {int(label): index for index, label in enumerate(classes.tolist())}
    try:
        indices = np.asarray([class_to_index[int(label)] for label in y], dtype=int)
    except KeyError as exc:
        raise ValueError(f"unknown target label: {exc.args[0]}") from exc
    one_hot = np.zeros_like(scores, dtype=np.float64)
    one_hot[np.arange(y.size), indices] = 1.0
    return float(np.mean(np.sum(np.square(scores - one_hot), axis=1)))


def top_label_ece(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    labels: np.ndarray,
    *,
    bins: int = 10,
) -> float:
    """Return equal-width top-label ECE for one subject."""

    calibration = calibration_observations(y_true, probabilities, labels)
    frame = reliability_bins(
        calibration["confidence"],
        calibration["correct"],
        np.full(calibration["confidence"].size, 1.0 / calibration["confidence"].size),
        bins=bins,
    )
    return float(np.nansum(frame["weight"] * np.abs(frame["accuracy"] - frame["confidence"])))


def calibration_observations(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    labels: np.ndarray,
) -> dict[str, np.ndarray]:
    scores = probability_matrix(probabilities)
    classes = np.asarray(labels)
    predictions = classes[np.argmax(scores, axis=1)]
    return {
        "confidence": np.max(scores, axis=1).astype(np.float64),
        "correct": (predictions == np.asarray(y_true)).astype(np.float64),
    }


def reliability_bins(
    confidence: np.ndarray,
    correct: np.ndarray,
    weights: np.ndarray,
    *,
    bins: int,
) -> pd.DataFrame:
    """Aggregate weighted confidence and accuracy into equal-width bins."""

    if bins < 2:
        raise ValueError("bins must be at least two")
    conf = np.asarray(confidence, dtype=np.float64)
    outcome = np.asarray(correct, dtype=np.float64)
    weight = np.asarray(weights, dtype=np.float64)
    if conf.shape != outcome.shape or conf.shape != weight.shape or conf.ndim != 1:
        raise ValueError("calibration arrays must be aligned one-dimensional arrays")
    if not np.all(np.isfinite(conf)) or not np.all(np.isfinite(outcome)):
        raise ValueError("calibration arrays must be finite")
    if np.any(weight < 0.0) or not np.isclose(weight.sum(), 1.0):
        raise ValueError("calibration weights must be non-negative and sum to one")
    edges = np.linspace(0.0, 1.0, bins + 1)
    indices = np.minimum(np.searchsorted(edges, conf, side="right") - 1, bins - 1)
    indices = np.maximum(indices, 0)
    rows = []
    for index in range(bins):
        selected = indices == index
        bin_weight = float(weight[selected].sum())
        if bin_weight > 0.0:
            normalized = weight[selected] / bin_weight
            mean_confidence = float(np.sum(normalized * conf[selected]))
            mean_accuracy = float(np.sum(normalized * outcome[selected]))
        else:
            mean_confidence = float("nan")
            mean_accuracy = float("nan")
        rows.append(
            {
                "bin": index,
                "lower": float(edges[index]),
                "upper": float(edges[index + 1]),
                "weight": bin_weight,
                "confidence": mean_confidence,
                "accuracy": mean_accuracy,
                "event_count": int(selected.sum()),
            }
        )
    return pd.DataFrame(rows)


def subject_balanced_reliability(
    subjects: list[dict[str, np.ndarray]],
    *,
    bins: int,
) -> pd.DataFrame:
    """Build a reliability curve where every subject has total weight 1/N."""

    if not subjects:
        raise ValueError("at least one subject is required")
    confidence = []
    correct = []
    weights = []
    subject_total = float(len(subjects))
    for item in subjects:
        count = int(item["confidence"].size)
        if count < 1:
            raise ValueError("subject calibration observations cannot be empty")
        confidence.append(item["confidence"])
        correct.append(item["correct"])
        weights.append(np.full(count, 1.0 / (subject_total * count), dtype=np.float64))
    return reliability_bins(
        np.concatenate(confidence),
        np.concatenate(correct),
        np.concatenate(weights),
        bins=bins,
    )


def probability_matrix(value: np.ndarray) -> np.ndarray:
    matrix = np.asarray(value, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] < 1 or matrix.shape[1] < 2:
        raise ValueError("probabilities must be a non-empty events x classes matrix")
    if not np.all(np.isfinite(matrix)) or np.any(matrix < 0.0) or np.any(matrix > 1.0):
        raise ValueError("probabilities must be finite and lie in [0, 1]")
    if not np.allclose(matrix.sum(axis=1), 1.0, atol=1e-5):
        raise ValueError("probability rows must sum to one")
    return matrix


def macro_auc(y_true: np.ndarray, probabilities: np.ndarray, labels: np.ndarray) -> float:
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="The y_prob values do not sum to one.*",
                category=UserWarning,
            )
            if labels.size == 2:
                return float(roc_auc_score((y_true == labels[1]).astype(int), probabilities[:, 1]))
            return float(
                roc_auc_score(
                    y_true,
                    probabilities,
                    labels=labels.tolist(),
                    multi_class="ovr",
                    average="macro",
                )
            )
    except ValueError:
        return float("nan")


def multiclass_nll(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    labels: np.ndarray,
) -> float:
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="The y_prob values do not sum to one.*",
            category=UserWarning,
        )
        return float(log_loss(y_true, probabilities, labels=labels.tolist()))


def bootstrap_mean_ci(
    values: np.ndarray,
    *,
    samples: int,
    seed: int,
) -> tuple[float, float]:
    data = np.asarray(values, dtype=np.float64)
    if data.ndim != 1 or data.size < 2 or not np.all(np.isfinite(data)):
        raise ValueError("bootstrap values must contain at least two finite values")
    rng = np.random.default_rng(seed)
    means = np.empty(samples, dtype=np.float64)
    chunk = max(1, min(samples, 2_000))
    completed = 0
    while completed < samples:
        current = min(chunk, samples - completed)
        draws = rng.choice(data, size=(current, data.size), replace=True)
        means[completed : completed + current] = draws.mean(axis=1)
        completed += current
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def holm_adjust(p_values: np.ndarray | list[float]) -> np.ndarray:
    """Return Holm family-wise adjusted p-values."""

    values = np.asarray(p_values, dtype=np.float64)
    if values.ndim != 1 or np.any(~np.isfinite(values)) or np.any((values < 0.0) | (values > 1.0)):
        raise ValueError("p-values must be a finite one-dimensional array in [0, 1]")
    order = np.argsort(values)
    adjusted_sorted = np.empty(values.size, dtype=np.float64)
    running = 0.0
    for rank, original_index in enumerate(order):
        candidate = (values.size - rank) * values[original_index]
        running = max(running, candidate)
        adjusted_sorted[rank] = min(1.0, running)
    adjusted = np.empty_like(values)
    adjusted[order] = adjusted_sorted
    return adjusted


def paired_statistics(
    gains: np.ndarray,
    *,
    bootstrap_samples: int,
    seed: int,
) -> dict[str, float | int]:
    values = np.round(np.asarray(gains, dtype=np.float64), decimals=12)
    values[np.abs(values) <= 1e-12] = 0.0
    low, high = bootstrap_mean_ci(values, samples=bootstrap_samples, seed=seed)
    wins = int(np.sum(values > 1e-12))
    losses = int(np.sum(values < -1e-12))
    ties = int(values.size - wins - losses)
    try:
        p_value = float(
            wilcoxon(
                values,
                zero_method="pratt",
                alternative="two-sided",
                method="auto",
            ).pvalue
        )
    except ValueError:
        p_value = 1.0
    return {
        "n_subjects": int(values.size),
        "mean_gain": float(values.mean()),
        "median_gain": float(np.median(values)),
        "ci_low": low,
        "ci_high": high,
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "p_value": p_value,
    }


def load_reported_results(
    report_dir: Path,
    *,
    ece_bins: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    score_rows = []
    calibration_rows = []
    bin_rows = []
    for dataset in DATASET_ORDER:
        score_path = report_dir / f"{dataset}_subject_risk_outer_scores.csv"
        if not score_path.is_file():
            raise FileNotFoundError(f"missing reported score table: {score_path}")
        scores = pd.read_csv(score_path)
        if scores.empty:
            raise ValueError(f"empty reported score table: {score_path}")
        observations = {model: [] for model in MODEL_ORDER}
        for row in scores.itertuples(index=False):
            artifact_name = Path(str(row.probability_artifact)).name
            artifact = report_dir / "outer_probabilities" / dataset / artifact_name
            if not artifact.is_file():
                raise FileNotFoundError(f"missing probability artifact: {artifact}")
            with np.load(artifact, allow_pickle=False) as arrays:
                y_true = arrays["y_true"].astype(np.int64)
                labels = arrays["labels"].astype(np.int64)
                baseline = arrays["baseline_probabilities"].astype(np.float64)
                hemodynamic = arrays["hemodynamic_probabilities"].astype(np.float64)
                fixed = arrays["fixed_fusion_probabilities"].astype(np.float64)
            weight = float(row.fusion_weight)
            selected_fusion = baseline.copy() if weight == 0.0 else (1.0 - weight) * baseline + weight * hemodynamic
            models = {
                "baseline": baseline,
                "fixed_fusion": fixed,
                "training_selected_fusion": selected_fusion,
            }
            subject_key = str(row.test_subject)
            score_rows.append(
                {
                    "dataset": dataset,
                    "test_subject": subject_key,
                    "event_count": int(y_true.size),
                    "class_count": int(labels.size),
                    "fusion_weight": weight,
                    "baseline_balanced_accuracy": float(row.baseline_bacc),
                    "fixed_fusion_balanced_accuracy": float(row.fixed_fusion_bacc),
                    "training_selected_fusion_balanced_accuracy": float(row.final_bacc),
                    "baseline_macro_auc": float(row.baseline_auc),
                    "fixed_fusion_macro_auc": float(row.fixed_fusion_auc),
                    "training_selected_fusion_macro_auc": float(row.final_auc),
                    "baseline_nll": float(row.baseline_log_loss),
                    "fixed_fusion_nll": float(row.fixed_fusion_log_loss),
                    "training_selected_fusion_nll": float(row.final_log_loss),
                }
            )
            for model, probabilities in models.items():
                predictions = labels[np.argmax(probabilities, axis=1)]
                measured_bacc = float(balanced_accuracy_score(y_true, predictions))
                expected_bacc = score_rows[-1][f"{model}_balanced_accuracy"]
                if not np.isclose(measured_bacc, expected_bacc, atol=1e-12):
                    raise RuntimeError(
                        f"{dataset}:{subject_key}:{model} BAcc mismatch "
                        f"{measured_bacc} != {expected_bacc}"
                    )
                measured_nll = multiclass_nll(y_true, probabilities, labels)
                expected_nll = score_rows[-1][f"{model}_nll"]
                if not np.isclose(measured_nll, expected_nll, atol=2e-6):
                    raise RuntimeError(
                        f"{dataset}:{subject_key}:{model} NLL mismatch "
                        f"{measured_nll} != {expected_nll}"
                    )
                measured_auc = macro_auc(y_true, probabilities, labels)
                expected_auc = score_rows[-1][f"{model}_macro_auc"]
                if np.isfinite(expected_auc) and not np.isclose(measured_auc, expected_auc, atol=2e-6):
                    raise RuntimeError(
                        f"{dataset}:{subject_key}:{model} AUC mismatch "
                        f"{measured_auc} != {expected_auc}"
                    )
                calibration = calibration_observations(y_true, probabilities, labels)
                observations[model].append(calibration)
                calibration_rows.append(
                    {
                        "dataset": dataset,
                        "test_subject": subject_key,
                        "model": model,
                        "event_count": int(y_true.size),
                        "class_count": int(labels.size),
                        "balanced_accuracy": measured_bacc,
                        "macro_auc": measured_auc,
                        "nll": measured_nll,
                        "brier": multiclass_brier(y_true, probabilities, labels),
                        "ece": top_label_ece(y_true, probabilities, labels, bins=ece_bins),
                    }
                )
        for model in MODEL_ORDER:
            curve = subject_balanced_reliability(observations[model], bins=ece_bins)
            curve.insert(0, "model", model)
            curve.insert(0, "dataset", dataset)
            curve["subject_count"] = int(len(observations[model]))
            bin_rows.extend(curve.to_dict(orient="records"))
    score_frame = pd.DataFrame(score_rows)
    calibration_frame = pd.DataFrame(calibration_rows)
    bin_frame = pd.DataFrame(bin_rows)
    if score_frame.shape[0] != 99 or calibration_frame.shape[0] != 99 * len(MODEL_ORDER):
        raise RuntimeError("reported result count is incomplete")
    return score_frame, calibration_frame, bin_frame


def build_paired_statistics(
    calibration: pd.DataFrame,
    *,
    bootstrap_samples: int,
    seed: int,
) -> pd.DataFrame:
    wide = calibration.pivot(
        index=["dataset", "test_subject"],
        columns="model",
        values=list(METRIC_DIRECTION),
    )
    rows = []
    for model in ("fixed_fusion", "training_selected_fusion"):
        for metric, direction in METRIC_DIRECTION.items():
            for dataset_index, dataset in enumerate(DATASET_ORDER):
                subset = wide.loc[dataset]
                if direction == "higher":
                    gains = subset[(metric, model)] - subset[(metric, "baseline")]
                else:
                    gains = subset[(metric, "baseline")] - subset[(metric, model)]
                stats = paired_statistics(
                    gains.to_numpy(dtype=np.float64),
                    bootstrap_samples=bootstrap_samples,
                    seed=seed + 100 * dataset_index + sum(map(ord, metric + model)),
                )
                rows.append(
                    {
                        "dataset": dataset,
                        "model": model,
                        "metric": metric,
                        "gain_definition": (
                            "model_minus_baseline" if direction == "higher" else "baseline_minus_model"
                        ),
                        **stats,
                    }
                )
    frame = pd.DataFrame(rows)
    frame["p_holm_five_cohorts"] = np.nan
    for (_, _), indices in frame.groupby(["model", "metric"]).groups.items():
        positions = list(indices)
        frame.loc[positions, "p_holm_five_cohorts"] = holm_adjust(
            frame.loc[positions, "p_value"].to_numpy(dtype=np.float64)
        )
    return frame.sort_values(["metric", "model", "dataset"]).reset_index(drop=True)


def build_patient_primary_statistics(paired: pd.DataFrame) -> pd.DataFrame:
    selected = paired[
        paired["dataset"].isin(PATIENT_DATASETS)
        & (paired["model"] == "fixed_fusion")
    ].copy()
    selected["p_holm_two_patient_cohorts"] = np.nan
    for _, indices in selected.groupby("metric").groups.items():
        positions = list(indices)
        selected.loc[positions, "p_holm_two_patient_cohorts"] = holm_adjust(
            selected.loc[positions, "p_value"].to_numpy(dtype=np.float64)
        )
    return selected.sort_values(["metric", "dataset"]).reset_index(drop=True)


def build_cohort_summary(calibration: pd.DataFrame) -> pd.DataFrame:
    return (
        calibration.groupby(["dataset", "model"], sort=False)
        .agg(
            subjects=("test_subject", "nunique"),
            balanced_accuracy_mean=("balanced_accuracy", "mean"),
            macro_auc_mean=("macro_auc", "mean"),
            nll_mean=("nll", "mean"),
            brier_mean=("brier", "mean"),
            ece_mean=("ece", "mean"),
        )
        .reset_index()
    )


def plot_fixed_fusion_forest(paired: pd.DataFrame, path: Path) -> None:
    subset = paired[
        (paired["model"] == "fixed_fusion")
        & (paired["metric"] == "balanced_accuracy")
    ].copy()
    subset["order"] = subset["dataset"].map({name: index for index, name in enumerate(DATASET_ORDER)})
    subset = subset.sort_values("order", ascending=False)
    figure, axis = plt.subplots(figsize=(8.2, 4.8), constrained_layout=True)
    for y, row in enumerate(subset.itertuples(index=False)):
        color = DATASET_COLORS[row.dataset]
        axis.errorbar(
            row.mean_gain,
            y,
            xerr=[[row.mean_gain - row.ci_low], [row.ci_high - row.mean_gain]],
            fmt="o",
            color=color,
            ecolor=color,
            capsize=4,
            markersize=7,
            linewidth=2,
        )
        axis.text(
            max(row.ci_high, row.mean_gain) + 0.004,
            y,
            f"{row.mean_gain:+.3f}",
            va="center",
            fontsize=9,
        )
    axis.axvline(0.0, color="#555555", linestyle="--", linewidth=1)
    axis.set_yticks(range(subset.shape[0]))
    axis.set_yticklabels([DISPLAY_NAMES[name] for name in subset["dataset"]])
    axis.set_xlabel("Balanced accuracy gain: fixed fusion minus Event LR")
    axis.set_title("Fixed hemodynamic fusion across cohorts")
    axis.grid(axis="x", alpha=0.2)
    axis.spines[["top", "right"]].set_visible(False)
    figure.savefig(path, dpi=220)
    plt.close(figure)


def plot_patient_paired(calibration: pd.DataFrame, path: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(9.6, 4.6), sharey=True, constrained_layout=True)
    for axis, dataset in zip(axes, PATIENT_DATASETS):
        subset = calibration[
            (calibration["dataset"] == dataset)
            & calibration["model"].isin(["baseline", "fixed_fusion"])
        ].pivot(index="test_subject", columns="model", values="balanced_accuracy")
        for _, row in subset.iterrows():
            axis.plot(
                [0, 1],
                [row["baseline"], row["fixed_fusion"]],
                color="#A8A8A8",
                linewidth=0.8,
                alpha=0.75,
                zorder=1,
            )
            axis.scatter(
                [0, 1],
                [row["baseline"], row["fixed_fusion"]],
                color=[MODEL_COLORS["baseline"], MODEL_COLORS["fixed_fusion"]],
                s=22,
                zorder=2,
            )
        means = subset[["baseline", "fixed_fusion"]].mean()
        axis.plot([0, 1], means, color="#111111", linewidth=2.6, zorder=3)
        axis.scatter([0, 1], means, color="#111111", s=65, marker="D", zorder=4)
        axis.set_xticks([0, 1])
        axis.set_xticklabels(["Event\nLR", "Fixed\nfusion"])
        axis.set_title(f"{DISPLAY_NAMES[dataset]} (N={subset.shape[0]})")
        axis.grid(axis="y", alpha=0.2)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Subject-level balanced accuracy")
    figure.suptitle("Patient-cohort paired performance")
    figure.savefig(path, dpi=220)
    plt.close(figure)


def plot_reliability_curves(bin_frame: pd.DataFrame, path: Path) -> None:
    figure, axes = plt.subplots(2, 3, figsize=(11.4, 7.2), constrained_layout=True)
    flat = axes.ravel()
    for axis, dataset in zip(flat, DATASET_ORDER):
        axis.plot([0, 1], [0, 1], color="#777777", linestyle="--", linewidth=1, label="Ideal")
        for model in MODEL_ORDER:
            subset = bin_frame[
                (bin_frame["dataset"] == dataset)
                & (bin_frame["model"] == model)
                & (bin_frame["weight"] > 0.0)
            ]
            axis.plot(
                subset["confidence"],
                subset["accuracy"],
                marker="o",
                markersize=4,
                linewidth=1.6,
                color=MODEL_COLORS[model],
                label=MODEL_NAMES[model],
            )
        axis.set_xlim(0.0, 1.0)
        axis.set_ylim(0.0, 1.0)
        axis.set_aspect("equal", adjustable="box")
        axis.set_title(DISPLAY_NAMES[dataset])
        axis.grid(alpha=0.18)
        axis.spines[["top", "right"]].set_visible(False)
    flat[0].set_ylabel("Subject-balanced accuracy")
    flat[3].set_ylabel("Subject-balanced accuracy")
    for axis in flat[3:5]:
        axis.set_xlabel("Mean confidence")
    flat[-1].axis("off")
    handles, labels = flat[0].get_legend_handles_labels()
    flat[-1].legend(handles, labels, loc="center", frameon=False)
    figure.suptitle("Top-label reliability by cohort")
    figure.savefig(path, dpi=220)
    plt.close(figure)


def plot_calibration_gain_heatmap(paired: pd.DataFrame, path: Path) -> None:
    metrics = ("nll", "brier", "ece")
    figure, axes = plt.subplots(1, 2, figsize=(10.4, 4.8), constrained_layout=True)
    for axis, model in zip(axes, ("fixed_fusion", "training_selected_fusion")):
        matrix = np.asarray(
            [
                [
                    float(
                        paired[
                            (paired["dataset"] == dataset)
                            & (paired["model"] == model)
                            & (paired["metric"] == metric)
                        ]["mean_gain"].iloc[0]
                    )
                    for metric in metrics
                ]
                for dataset in DATASET_ORDER
            ]
        )
        limit = max(float(np.max(np.abs(matrix))), 1e-6)
        image = axis.imshow(matrix, cmap="RdBu", vmin=-limit, vmax=limit, aspect="auto")
        axis.set_xticks(range(len(metrics)))
        axis.set_xticklabels(["NLL gain", "Brier gain", "ECE gain"])
        axis.set_yticks(range(len(DATASET_ORDER)))
        axis.set_yticklabels([DISPLAY_NAMES[name] for name in DATASET_ORDER])
        axis.set_title(MODEL_NAMES[model])
        for row in range(matrix.shape[0]):
            for column in range(matrix.shape[1]):
                value = matrix[row, column]
                axis.text(
                    column,
                    row,
                    f"{value:+.3f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if abs(value) > 0.55 * limit else "#222222",
                )
        figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.suptitle("Calibration gain relative to Event LR (positive is better)")
    figure.savefig(path, dpi=220)
    plt.close(figure)


def write_report(
    path: Path,
    cohort: pd.DataFrame,
    paired: pd.DataFrame,
    patient: pd.DataFrame,
) -> None:
    lines = [
        "# Fixed Hemodynamic Fusion Manuscript Analysis",
        "",
        "All metrics are recomputed from saved outer-test probabilities. Dataset means are participant-equal.",
        "Brier is the unscaled multiclass score; ECE is equal-width top-label ECE.",
        "",
        "## Cohort Calibration",
        "",
        "| Dataset | Model | BAcc | AUC | NLL | Brier | ECE |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for dataset in DATASET_ORDER:
        for model in MODEL_ORDER:
            row = cohort[(cohort["dataset"] == dataset) & (cohort["model"] == model)].iloc[0]
            lines.append(
                f"| {DISPLAY_NAMES[dataset]} | {MODEL_NAMES[model]} | "
                f"{row['balanced_accuracy_mean']:.4f} | {row['macro_auc_mean']:.4f} | "
                f"{row['nll_mean']:.4f} | {row['brier_mean']:.4f} | {row['ece_mean']:.4f} |"
            )
    lines.extend(
        [
            "",
            "## Fixed Fusion BAcc",
            "",
            "| Dataset | Mean gain | 95% CI | W/T/L | p | Holm (5 cohorts) |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    subset = paired[
        (paired["model"] == "fixed_fusion")
        & (paired["metric"] == "balanced_accuracy")
    ]
    for dataset in DATASET_ORDER:
        row = subset[subset["dataset"] == dataset].iloc[0]
        lines.append(
            f"| {DISPLAY_NAMES[dataset]} | {row['mean_gain']:+.4f} | "
            f"[{row['ci_low']:+.4f}, {row['ci_high']:+.4f}] | "
            f"{int(row['wins'])}/{int(row['ties'])}/{int(row['losses'])} | "
            f"{row['p_value']:.4g} | {row['p_holm_five_cohorts']:.4g} |"
        )
    lines.extend(
        [
            "",
            "## Patient Primary Holm Family",
            "",
            "| Dataset | Metric | Mean gain | p | Holm (2 patient cohorts) |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
    )
    for row in patient.itertuples(index=False):
        lines.append(
            f"| {DISPLAY_NAMES[row.dataset]} | {row.metric} | {row.mean_gain:+.4f} | "
            f"{row.p_value:.4g} | {row.p_holm_two_patient_cohorts:.4g} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- Fixed fusion is the manuscript method; training-selected fusion is reported as a sensitivity analysis.",
            "- Positive BAcc with negative NLL gain indicates threshold improvement with worse calibration.",
            "- Reliability curves are subject-balanced and must not be interpreted as pooled-event clinical calibration.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_ready(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, float):
        return None if not np.isfinite(value) else value
    return value


def main() -> int:
    args = parse_args()
    if args.ece_bins < 2:
        raise SystemExit("--ece-bins must be at least two")
    if args.bootstrap_samples < 1_000:
        raise SystemExit("--bootstrap-samples must be at least 1000")
    report_dir = args.report_dir.resolve()
    output_dir = args.output_dir.resolve()
    figure_dir = args.figure_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    scores, calibration, bins = load_reported_results(report_dir, ece_bins=args.ece_bins)
    paired = build_paired_statistics(
        calibration,
        bootstrap_samples=args.bootstrap_samples,
        seed=args.seed,
    )
    patient = build_patient_primary_statistics(paired)
    cohort = build_cohort_summary(calibration)

    scores.to_csv(output_dir / "outer_subject_metrics.csv", index=False)
    calibration.to_csv(output_dir / "per_subject_calibration.csv", index=False)
    bins.to_csv(output_dir / "subject_balanced_reliability_bins.csv", index=False)
    paired.to_csv(output_dir / "paired_statistics.csv", index=False)
    patient.to_csv(output_dir / "patient_primary_statistics.csv", index=False)
    cohort.to_csv(output_dir / "cohort_summary.csv", index=False)

    plot_fixed_fusion_forest(paired, figure_dir / "fixed_fusion_bacc_forest.png")
    plot_patient_paired(calibration, figure_dir / "patient_bacc_paired.png")
    plot_reliability_curves(bins, figure_dir / "subject_balanced_reliability.png")
    plot_calibration_gain_heatmap(paired, figure_dir / "calibration_gain_heatmap.png")
    write_report(output_dir / "report.md", cohort, paired, patient)

    source_files = sorted(report_dir.glob("*_subject_risk_outer_scores.csv"))
    source_files.extend(sorted((report_dir / "outer_probabilities").glob("*/*.npz")))
    manifest = {
        "analysis": "ahef_hemodynamic_fusion_statistics_1",
        "report_dir": report_dir.as_posix(),
        "ece_bins": args.ece_bins,
        "bootstrap_samples": args.bootstrap_samples,
        "seed": args.seed,
        "subjects": int(scores.shape[0]),
        "datasets": list(DATASET_ORDER),
        "probability_artifacts": int(
            len(list((report_dir / "outer_probabilities").glob("*/*.npz")))
        ),
        "source_files": [
            {
                "path": path.as_posix(),
                "size_bytes": path.stat().st_size,
                "sha256": file_sha256(path),
            }
            for path in source_files
        ],
        "outputs": {
            "report_dir": output_dir.as_posix(),
            "figure_dir": figure_dir.as_posix(),
        },
    }
    (output_dir / "analysis_manifest.json").write_text(
        json.dumps(json_ready(manifest), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote paper analysis: {output_dir}")
    print(f"Wrote figures: {figure_dir}")
    print(f"Subjects={scores.shape[0]} probability_artifacts={manifest['probability_artifacts']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
