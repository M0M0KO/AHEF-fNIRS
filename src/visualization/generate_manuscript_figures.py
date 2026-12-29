#!/usr/bin/env python3
"""Generate manuscript figures from participant-level analysis tables."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.ticker import MaxNLocator


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ANALYSIS = ROOT / "results" / "analysis_outputs"
DEFAULT_OUTPUT = ROOT / "temp" / "manuscript_figures"

COHORTS = ["nitrc", "hefmi_patient", "hefmi_healthy", "fine_mi", "shin_2017"]
MECHANISM_COHORTS = ["nitrc", "hefmi_patient", "fine_mi", "shin_2017"]
COHORT_LABELS = {
    "nitrc": "NITRC stroke",
    "hefmi_patient": "HEFMI-ICH",
    "hefmi_healthy": "HEFMI healthy",
    "fine_mi": "FineMI",
    "shin_2017": "Shin 2017A",
}
PATIENT_COHORTS = {"nitrc", "hefmi_patient"}

INK = "#20262E"
MUTED = "#5C6670"
GRID = "#D9DEE3"
PAPER = "#FFFFFF"
LIGHT = "#F3F6F7"
EVENT = "#4D5662"
FUSION = "#176B78"
HEMO = "#745C97"
PERMUTED = "#D97706"
MATCHED = "#8A7E91"
POSITIVE = "#176B78"
NEGATIVE = "#B64A4A"
HBO = "#C47721"
HBR = "#3F86B5"

MODEL_ORDER = [
    "fixed_hemodynamic_fusion",
    "event_lr",
    "hemodynamic_branch",
    "temporal_permutation_fusion",
    "statistic_sgd_fusion",
    "joint_linear_svm",
    "joint_random_forest",
    "joint_feature_mlp",
    "multiscale_tcn",
]
MODEL_LABELS = {
    "fixed_hemodynamic_fusion": "AHEF",
    "event_lr": "Event LR",
    "hemodynamic_branch": "Hemodynamic branch",
    "temporal_permutation_fusion": "Timing-permuted fusion",
    "statistic_sgd_fusion": "Statistic-matched fusion",
    "joint_linear_svm": "Linear SVM",
    "joint_random_forest": "Random forest",
    "joint_feature_mlp": "Feature MLP",
    "multiscale_tcn": "Multiscale TCN",
}
MODEL_COLORS = {
    "fixed_hemodynamic_fusion": FUSION,
    "event_lr": EVENT,
    "hemodynamic_branch": HEMO,
    "temporal_permutation_fusion": PERMUTED,
    "statistic_sgd_fusion": MATCHED,
    "joint_linear_svm": "#7B858E",
    "joint_random_forest": "#98A0A7",
    "joint_feature_mlp": "#B0B6BC",
    "multiscale_tcn": "#B64A4A",
}


def configure() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
            "font.size": 8.0,
            "axes.titlesize": 9.0,
            "axes.labelsize": 8.2,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "legend.fontsize": 7.2,
            "axes.linewidth": 0.7,
            "axes.edgecolor": INK,
            "axes.facecolor": PAPER,
            "figure.facecolor": PAPER,
            "savefig.facecolor": PAPER,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def read_tables(
    analysis: Path,
) -> tuple[dict[str, pd.DataFrame], dict[str, Path]]:
    paths = {
        "inventory": analysis / "cohort_inventory.csv",
        "subjects": analysis / "all_model_metrics.csv",
        "paired": analysis / "paired_model_comparisons.csv",
        "reliability": analysis / "reliability_curve_data.csv",
        "bootstrap": analysis / "model_bootstrap_intervals.csv",
        "primary": analysis / "primary_patient_comparisons.csv",
        "tcn": analysis / "patient_tcn_comparisons.csv",
        "classwise": analysis / "classwise_nitrc_decomposition.csv",
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing reported figure inputs: {missing}")
    tables = {key: pd.read_csv(path) for key, path in paths.items()}
    if set(tables["inventory"]["dataset"]) != set(COHORTS):
        raise ValueError("cohort inventory does not match the five-cohort manuscript")
    return tables, paths


def panel(ax: plt.Axes, label: str, *, x: float = -0.10, y: float = 1.06) -> None:
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=10.0,
        fontweight="bold",
        color=INK,
    )


def clean(ax: plt.Axes, grid: str | None = None) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.55, alpha=0.85)
        ax.set_axisbelow(True)


def rounded_box(
    ax: plt.Axes,
    x: float,
    y: float,
    width: float,
    height: float,
    title: str,
    body: str,
    color: str,
    fill: str,
    *,
    title_size: float = 8.0,
    body_size: float = 6.8,
) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle="round,pad=0.012,rounding_size=0.018",
            facecolor=fill,
            edgecolor=color,
            linewidth=1.0,
        )
    )
    ax.text(x + 0.025, y + height - 0.055, title, ha="left", va="top", fontsize=title_size, fontweight="bold", color=INK)
    ax.text(x + 0.025, y + height - 0.145, body, ha="left", va="top", fontsize=body_size, color=MUTED, linespacing=1.32)


def arrow(ax: plt.Axes, start: tuple[float, float], end: tuple[float, float], color: str = MUTED) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=9,
            linewidth=0.9,
            color=color,
        )
    )


def schematic_box(
    ax: plt.Axes,
    x: float,
    y: float,
    width: float,
    height: float,
    *,
    edge: str,
    fill: str = PAPER,
    corner_radius_pt: float = 4.0,
    padding_pt: float = 1.5,
    linewidth: float = 0.9,
) -> FancyBboxPatch:
    bbox = ax.get_window_extent()
    x_span = abs(float(np.diff(ax.get_xlim())[0]))
    y_span = abs(float(np.diff(ax.get_ylim())[0]))
    x_scale = bbox.width / x_span
    y_scale = bbox.height / y_span
    points_to_pixels = ax.figure.dpi / 72.0
    radius = corner_radius_pt * points_to_pixels / x_scale
    padding = padding_pt * points_to_pixels / x_scale
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle=f"round,pad={padding},rounding_size={radius}",
        mutation_aspect=x_scale / y_scale,
        facecolor=fill,
        edgecolor=edge,
        linewidth=linewidth,
    )
    ax.add_patch(patch)
    return patch


def cohort_badge(
    ax: plt.Axes,
    x: float,
    y: float,
    width: float,
    *,
    name: str,
    subjects: int,
    events: int,
    color: str,
    fill: str,
) -> None:
    schematic_box(ax, x, y, width, 0.25, edge=color, fill=fill, linewidth=0.9)
    ax.text(x + 0.020, y + 0.185, name, fontsize=6.1, fontweight="bold", color=INK, va="center")
    ax.text(x + 0.020, y + 0.108, f"n = {subjects}", fontsize=5.8, color=color, fontweight="bold", va="center")
    ax.text(x + 0.020, y + 0.042, f"{events:,} events", fontsize=5.5, color=MUTED, va="center")


def save(fig: plt.Figure, output: Path, stem: str, *, dpi: int = 600, tight: bool = True) -> list[Path]:
    output.mkdir(parents=True, exist_ok=True)
    bbox = "tight" if tight else None
    paths = [
        output / f"{stem}.svg",
        output / f"{stem}.pdf",
        output / f"{stem}.tiff",
        output / f"{stem}.png",
    ]
    fig.savefig(paths[0], bbox_inches=bbox)
    fig.savefig(paths[1], bbox_inches=bbox)
    fig.savefig(paths[2], dpi=600, bbox_inches=bbox, pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(paths[3], dpi=600, bbox_inches=bbox)
    plt.close(fig)
    return paths




def paired_axis(ax: plt.Axes, frame: pd.DataFrame, dataset: str) -> None:
    subset = frame[(frame["dataset"] == dataset) & frame["model"].isin(["event_lr", "fixed_hemodynamic_fusion"])]
    pivot = subset.pivot(index="subject_id", columns="model", values="balanced_accuracy")
    if pivot.isna().any().any():
        raise ValueError(f"Incomplete paired subject rows for {dataset}")
    for _, row in pivot.iterrows():
        delta = float(row["fixed_hemodynamic_fusion"] - row["event_lr"])
        color = POSITIVE if delta > 1e-12 else NEGATIVE if delta < -1e-12 else MUTED
        ax.plot([0, 1], [row["event_lr"], row["fixed_hemodynamic_fusion"]], color=color, alpha=0.44, linewidth=0.75)
        ax.scatter([0], [row["event_lr"]], color=EVENT, s=9, zorder=3)
        ax.scatter([1], [row["fixed_hemodynamic_fusion"]], color=FUSION, s=10, zorder=3)
    means = pivot[["event_lr", "fixed_hemodynamic_fusion"]].mean()
    ax.plot([0, 1], means, color=INK, linewidth=2.0, zorder=4)
    ax.scatter([0, 1], means, color=[EVENT, FUSION], edgecolor="white", linewidth=0.8, s=42, zorder=5)
    ax.set_xticks([0, 1], ["Event LR", "AHEF"])
    ax.set_xlim(-0.25, 1.25)
    ax.set_ylim(0.28, 0.72)
    ax.set_ylabel("Balanced accuracy")
    ax.set_title(COHORT_LABELS[dataset], fontweight="bold")
    clean(ax, "y")


def figure_3(tables: dict[str, pd.DataFrame], output: Path, dpi: int) -> list[Path]:
    fig = plt.figure(figsize=(7.35, 5.0), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.92])
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    ax_c = fig.add_subplot(grid[1, :])
    paired_axis(ax_a, tables["subjects"], "nitrc")
    paired_axis(ax_b, tables["subjects"], "hefmi_patient")
    panel(ax_a, "a")
    panel(ax_b, "b")

    subset = tables["paired"][(tables["paired"]["comparison"] == "fixed_vs_event_lr") & (tables["paired"]["metric"] == "balanced_accuracy")].set_index("dataset").loc[COHORTS]
    y = np.arange(len(COHORTS))[::-1]
    ax_c.axvline(0, color=MUTED, linewidth=0.8, linestyle="--")
    for position, dataset in zip(y, COHORTS):
        row = subset.loc[dataset]
        clinical = dataset in PATIENT_COHORTS
        ax_c.errorbar(
            float(row["mean_gain"]), position,
            xerr=np.array([[float(row["mean_gain"] - row["ci_low"])], [float(row["ci_high"] - row["mean_gain"])]]),
            fmt="o" if clinical else "s", markersize=5.6,
            markerfacecolor=FUSION if clinical else "white", markeredgecolor=FUSION,
            color=FUSION, ecolor=FUSION, elinewidth=1.2, capsize=2.2,
        )
        ax_c.text(float(row["ci_high"]) + 0.003, position, f"{row['mean_gain']:+.3f}", va="center", fontsize=7.0, color=INK)
    ax_c.set_yticks(y, [COHORT_LABELS[item] for item in COHORTS])
    ax_c.set_xlim(-0.075, 0.085)
    ax_c.set_xlabel("Paired BAcc gain (AHEF - event LR)")
    ax_c.set_title("Participant-equal effects with 95% bootstrap confidence intervals", fontweight="bold")
    clean(ax_c, "x")
    panel(ax_c, "c")
    return save(fig, output, "Figure_3_patient_effects", dpi=dpi)


def forest_panel(
    ax: plt.Axes,
    frame: pd.DataFrame,
    comparison: str,
    title: str,
    label: str,
    cohorts: list[str],
) -> None:
    subset = frame[frame["comparison"] == comparison].set_index("dataset")
    y = np.arange(len(cohorts))[::-1]
    ax.axvline(0, color=MUTED, linewidth=0.8, linestyle="--")
    for position, dataset in zip(y, cohorts):
        row = subset.loc[dataset]
        clinical = dataset in PATIENT_COHORTS
        ax.errorbar(
            float(row["mean_gain"]), position,
            xerr=np.array([[float(row["mean_gain"] - row["ci_low"])], [float(row["ci_high"] - row["mean_gain"])]]),
            fmt="o" if clinical else "s", color=FUSION, ecolor=FUSION,
            markerfacecolor=FUSION if clinical else "white", markeredgecolor=FUSION,
            markersize=5.0, elinewidth=1.0, capsize=2.0,
        )
        if float(row["holm_p"]) < 0.05:
            ax.text(0.079, position, "*", ha="right", va="center", fontsize=10, fontweight="bold", color=FUSION)
    ax.set_xlim(-0.085, 0.085)
    ax.set_xticks([-0.08, -0.04, 0, 0.04, 0.08])
    ax.set_yticks(y, [COHORT_LABELS[item] for item in cohorts])
    ax.set_title(title, loc="left", fontweight="bold")
    ax.set_xlabel("Paired BAcc gain")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    clean(ax, "x")
    panel(ax, label)


def figure_s3(tables: dict[str, pd.DataFrame], output: Path, dpi: int) -> list[Path]:
    specs = [
        ("hemodynamic_branch_vs_event_lr", "Hemodynamic branch - Event LR"),
        ("fixed_vs_event_lr", "AHEF - Event LR"),
        ("fixed_vs_temporal_permutation_fusion", "AHEF - timing-permuted fusion"),
        ("fixed_vs_statistic_sgd_fusion", "AHEF - statistic-matched fusion"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(7.35, 6.25), sharex=True, sharey=True)
    for label, ax, (comparison, title) in zip("abcd", axes.flat, specs):
        forest_panel(
            ax,
            tables["paired"][(tables["paired"]["family"] == "mechanism") & (tables["paired"]["metric"] == "balanced_accuracy")],
            comparison,
            title,
            label,
            MECHANISM_COHORTS,
        )
    for ax in axes[:, 1]:
        ax.tick_params(labelleft=False)
    legend = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=FUSION, markeredgecolor=FUSION, label="Patient cohort", markersize=5.2),
        Line2D([0], [0], marker="s", color="none", markerfacecolor="white", markeredgecolor=FUSION, label="Healthy cohort", markersize=5.2),
        Line2D([0], [0], marker="*", color="none", markerfacecolor=FUSION, markeredgecolor=FUSION, label="Within-cohort Holm p < 0.05", markersize=7),
    ]
    fig.legend(handles=legend, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.015))
    fig.tight_layout(rect=(0, 0.09, 1, 1), h_pad=1.25, w_pad=1.0)
    return save(fig, output, "Figure_S3_matched_control_overview", dpi=dpi)


def reliability_axis(ax: plt.Axes, frame: pd.DataFrame, dataset: str) -> None:
    ax.plot([0, 1], [0, 1], color="#9AA1A7", linewidth=0.8, linestyle=":")
    for model, color, style, label in [("event_lr", EVENT, "--", "Event LR"), ("fixed_hemodynamic_fusion", FUSION, "-", "AHEF")]:
        subset = frame[(frame["dataset"] == dataset) & (frame["model"] == model) & (frame["subject_equal_weight"] > 0)]
        if subset[["confidence", "accuracy"]].isna().any().any():
            raise ValueError(f"Incomplete reliability bins for {dataset}/{model}")
        ax.plot(subset["confidence"], subset["accuracy"], color=color, linestyle=style, marker="o", markersize=3.0, linewidth=1.3, label=label)
    ax.set_xlim(0.25, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Mean confidence")
    ax.set_ylabel("Observed accuracy")
    ax.set_title(COHORT_LABELS[dataset], fontweight="bold")
    ax.legend(frameon=False, loc="upper left")
    clean(ax, "both")


def figure_4(tables: dict[str, pd.DataFrame], output: Path, dpi: int) -> list[Path]:
    fig = plt.figure(figsize=(7.35, 5.15), constrained_layout=True)
    grid = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.12])
    metric_grid = grid[0].subgridspec(1, 5, wspace=0.12)
    metric_axes = [fig.add_subplot(metric_grid[0, index]) for index in range(5)]
    reliability_grid = grid[1].subgridspec(1, 2, wspace=0.24)
    ax_b = fig.add_subplot(reliability_grid[0, 0])
    ax_c = fig.add_subplot(reliability_grid[0, 1])
    metrics = ["balanced_accuracy", "macro_auc", "nll", "brier", "ece"]
    labels = ["BAcc", "AUC", "NLL", "Brier", "ECE"]
    paired = tables["paired"]
    y = np.arange(len(COHORTS))
    for index, (ax, metric, label) in enumerate(zip(metric_axes, metrics, labels)):
        values = []
        for dataset in COHORTS:
            match = paired[
                (paired["dataset"] == dataset)
                & (paired["comparison"] == "fixed_vs_event_lr")
                & (paired["metric"] == metric)
            ]
            values.append(float(match.iloc[0]["mean_gain"]))
        values_array = np.asarray(values, dtype=float)
        bound = max(float(np.nanmax(np.abs(values_array))) * 1.42, 0.01)
        colors = [POSITIVE if value >= 0.0 else NEGATIVE for value in values_array]
        ax.axvline(0.0, color=GRID, linewidth=0.8, zorder=0)
        ax.scatter(values_array, y, c=colors, s=22, zorder=2, edgecolors="white", linewidths=0.35)
        for row, value in enumerate(values_array):
            place_left = value > bound * 0.62
            offset = -4 if place_left else 4
            ax.annotate(
                f"{value:+.3f}",
                (value, row),
                xytext=(offset, 0),
                textcoords="offset points",
                ha="right" if place_left else "left",
                va="center",
                fontsize=5.6,
                color=INK,
            )
        ax.set_xlim(-bound, bound)
        ax.set_ylim(len(COHORTS) - 0.5, -0.5)
        ax.set_title(label, fontweight="bold", pad=4)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
        ax.tick_params(axis="y", length=0)
        if index == 0:
            ax.set_yticks(y, [COHORT_LABELS[item] for item in COHORTS])
            panel(ax, "a", x=-0.52, y=1.24)
        else:
            ax.set_yticks(y, [])
        clean(ax, "x")
    fig.text(
        0.5,
        0.985,
        "Mean change after AHEF (metric-specific scales; positive values favor AHEF)",
        ha="center",
        va="top",
        fontsize=9.0,
        fontweight="bold",
        color=INK,
    )
    reliability_axis(ax_b, tables["reliability"], "nitrc")
    reliability_axis(ax_c, tables["reliability"], "fine_mi")
    panel(ax_b, "b", x=-0.16, y=1.10)
    panel(ax_c, "c", x=-0.16, y=1.10)
    return save(fig, output, "Figure_4_calibration_heterogeneity", dpi=dpi)


def figure_5(tables: dict[str, pd.DataFrame], output: Path, dpi: int) -> list[Path]:
    fig = plt.figure(figsize=(7.35, 5.35), constrained_layout=True)
    grid = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.0])
    ax_a = fig.add_subplot(grid[0, :])
    ax_b = fig.add_subplot(grid[1, 0])
    ax_c = fig.add_subplot(grid[1, 1])
    ax_d = fig.add_subplot(grid[1, 2])
    blocks = ["HRF 0 s", "HRF 2 s", "HRF 4 s", "FIR 0-3 s", "FIR 3-6 s", "FIR 6-9 s", "FIR 9-12 s", "FIR 12-15 s"]
    aggregate = tables["hemo_aggregate"]
    x = np.arange(len(blocks))
    for dataset, color, marker in [("nitrc", FUSION, "o"), ("hefmi_patient", HEMO, "s")]:
        subset = aggregate[(aggregate["dataset"] == dataset) & (aggregate["group_type"] == "block")].set_index("group")
        y = [float(subset.loc[item, "importance_mean"]) for item in blocks]
        ax_a.plot(x, y, color=color, marker=marker, markersize=3.8, linewidth=1.5, label=COHORT_LABELS[dataset])
    ax_a.axvspan(6.5, 7.5, color="#E8F1F2", zorder=0)
    ax_a.set_xticks(x, ["H0", "H2", "H4", "F0-3", "F3-6", "F6-9", "F9-12", "F12-15"])
    ax_a.set_ylabel("Normalized coefficient mass")
    ax_a.set_title("Patient models concentrated dependence in late FIR evidence", fontweight="bold")
    ax_a.legend(frameon=False, ncol=2, loc="upper left")
    clean(ax_a, "y")
    panel(ax_a, "a")

    folds = tables["hemo_folds"]
    for axis, dataset, label in [(ax_b, "nitrc", "b"), (ax_c, "hefmi_patient", "c")]:
        subset = folds[(folds["dataset"] == dataset) & (folds["group_type"] == "block")]
        pivot = subset.pivot(index="outer_subject", columns="group", values="normalized_importance").reindex(columns=blocks)
        image = axis.imshow(pivot.to_numpy(), aspect="auto", cmap="viridis", vmin=0.06, vmax=0.23)
        axis.set_xticks(x, ["H0", "H2", "H4", "F0-3", "F3-6", "F6-9", "F9-12", "F12-15"], rotation=42, ha="right", rotation_mode="anchor")
        axis.set_yticks([])
        axis.set_title(f"{label}  {COHORT_LABELS[dataset]} ({len(pivot)} folds)", loc="left", fontweight="bold")
        cbar = fig.colorbar(image, ax=axis, fraction=0.047, pad=0.03)
        cbar.ax.tick_params(labelsize=6.4)

    modality = aggregate[aggregate["group_type"] == "modality"].pivot(index="dataset", columns="group", values="importance_mean").reindex(COHORTS)
    y = np.arange(len(COHORTS))
    ax_d.barh(y, modality["HbO"], color=HBO, edgecolor="white", linewidth=0.4, label="HbO")
    ax_d.barh(y, modality["HbR"], left=modality["HbO"], color=HBR, edgecolor="white", linewidth=0.4, label="HbR")
    ax_d.axvline(0.5, color=MUTED, linewidth=0.7, linestyle=":")
    ax_d.set_yticks(y, [COHORT_LABELS[item] for item in COHORTS])
    ax_d.invert_yaxis()
    ax_d.set_xlim(0, 1)
    ax_d.set_xlabel("Coefficient mass")
    ax_d.set_title("d  HbO/HbR dependence", loc="left", fontweight="bold", pad=18)
    ax_d.text(0.25, 1.01, "HbO", transform=ax_d.transAxes, ha="center", va="bottom", color=HBO, fontsize=7.0, fontweight="bold")
    ax_d.text(0.75, 1.01, "HbR", transform=ax_d.transAxes, ha="center", va="bottom", color=HBR, fontsize=7.0, fontweight="bold")
    clean(ax_d, "x")
    modality.to_csv(output / "Figure_5_chromophore_values.csv")
    return save(fig, output, "Figure_5_hemodynamic_dependence", dpi=dpi) + [output / "Figure_5_chromophore_values.csv"]


def figure_s1(tables: dict[str, pd.DataFrame], output: Path, dpi: int) -> list[Path]:
    fig, axes = plt.subplots(2, 2, figsize=(7.35, 5.85), constrained_layout=True, sharex=True)
    chance = {"nitrc": 1 / 3, "hefmi_patient": 0.5, "fine_mi": 1 / 8, "shin_2017": 0.5}
    bootstrap = tables["bootstrap"]
    for index, dataset in enumerate(MECHANISM_COHORTS):
        ax = axes.flat[index]
        subset = bootstrap[bootstrap["dataset"] == dataset].set_index("model")
        models = [model for model in MODEL_ORDER if model in subset.index]
        y = np.arange(len(models))[::-1]
        ax.axvline(chance[dataset], color="#8C949B", linewidth=0.9, linestyle=":")
        for position, model in zip(y, models):
            row = subset.loc[model]
            ax.errorbar(float(row["mean"]), position, xerr=np.array([[float(row["mean"] - row["ci_low"])], [float(row["ci_high"] - row["mean"])]]), fmt="o", color=MODEL_COLORS[model], markerfacecolor=MODEL_COLORS[model], markersize=4.4, elinewidth=1.0, capsize=1.8)
        ax.set_yticks(y, [MODEL_LABELS[item] for item in models])
        ax.set_xlim(0.09, 0.65)
        ax.set_xticks([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
        ax.tick_params(axis="x", labelbottom=True)
        ax.set_title(f"{chr(97 + index)}  {COHORT_LABELS[dataset]}", loc="left", fontweight="bold")
        ax.set_xlabel("Participant-equal balanced accuracy")
        ax.tick_params(axis="y", length=0, labelsize=6.8)
        ax.spines["left"].set_visible(False)
        clean(ax, "x")
    return save(fig, output, "Figure_S2_same_protocol_benchmarks", dpi=dpi)


def figure_s2(tables: dict[str, pd.DataFrame], output: Path, dpi: int) -> list[Path]:
    comparisons = [("fixed_vs_temporal_permutation_fusion", "vs timing-permuted", PERMUTED, "o"), ("fixed_vs_statistic_sgd_fusion", "vs statistic-matched", MATCHED, "s")]
    metrics = [("nll", "NLL"), ("brier", "Brier score"), ("ece", "ECE")]
    fig, axes = plt.subplots(1, 3, figsize=(7.35, 3.75), sharey=True)
    y = np.arange(len(MECHANISM_COHORTS))[::-1]
    for label, ax, (metric, title) in zip("abc", axes, metrics):
        ax.axvline(0, color=MUTED, linewidth=0.8, linestyle="--")
        for offset, (comparison, _, color, marker) in zip([-0.11, 0.11], comparisons):
            subset = tables["paired"][(tables["paired"]["family"] == "mechanism") & (tables["paired"]["metric"] == metric) & (tables["paired"]["comparison"] == comparison)].set_index("dataset")
            for position, dataset in zip(y, MECHANISM_COHORTS):
                row = subset.loc[dataset]
                ax.errorbar(float(row["mean_gain"]), position + offset, xerr=np.array([[float(row["mean_gain"] - row["ci_low"])], [float(row["ci_high"] - row["mean_gain"])]]), fmt=marker, color=color, markerfacecolor=color, markersize=4.0, elinewidth=0.9, capsize=1.7)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xlabel("Gain (positive favors AHEF)")
        ax.set_yticks(y, [COHORT_LABELS[item] for item in MECHANISM_COHORTS])
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        clean(ax, "x")
        panel(ax, label)
    axes[1].tick_params(labelleft=False)
    axes[2].tick_params(labelleft=False)
    legend = [Line2D([0], [0], marker=marker, color=color, label=legend_label, markersize=4.5) for _, legend_label, color, marker in comparisons]
    fig.legend(handles=legend, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.015))
    fig.tight_layout(rect=(0, 0.16, 1, 1), w_pad=1.0)
    return save(fig, output, "Figure_S1_probability_quality_controls", dpi=dpi)


def graphical_abstract(tables: dict[str, pd.DataFrame], output: Path, dpi: int) -> list[Path]:
    fig, axes = plt.subplots(1, 3, figsize=(13.28, 5.31), gridspec_kw={"width_ratios": [1.0, 1.35, 1.0]})
    for ax in axes:
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
    fig.suptitle("AHEF for subject-independent fNIRS motor-imagery decoding", fontsize=24, fontweight="bold", color=INK, y=0.96)

    ax = axes[0]
    t = np.linspace(-2, 18, 220)
    response = np.where(t > 0, (t / 4.7) ** 3 * np.exp(-t / 1.8), 0.0)
    response /= response.max()
    ax.axvspan(0.12, 0.86, color="#E8F1F2")
    x = (t + 2) / 20
    ax.plot(x, 0.57 + 0.23 * response, color=HBO, linewidth=3.0)
    ax.plot(x, 0.49 - 0.12 * response, color=HBR, linewidth=3.0)
    ax.text(0.5, 0.88, "HbO/HbR response", ha="center", fontsize=18, fontweight="bold", color=INK)
    ax.text(0.5, 0.25, "5 cohorts | 99 participants\n35 patients | participant-level LOSO", ha="center", va="top", fontsize=15, color=MUTED, linespacing=1.45)
    ax.text(
        0.5,
        0.08,
        "Patient 2 Hz | healthy native rate",
        ha="center",
        fontsize=13,
        fontweight="bold",
        color=FUSION,
    )

    ax = axes[1]
    rounded_box(ax, 0.03, 0.56, 0.45, 0.28, "Event view", "Summary\nstatistics", EVENT, "#F2F3F5", title_size=16, body_size=12)
    rounded_box(ax, 0.52, 0.56, 0.45, 0.28, "Timing view", "HRF/FIR\nHbO and HbR", HEMO, "#F6F2FA", title_size=16, body_size=12)
    arrow(ax, (0.26, 0.54), (0.42, 0.40), EVENT)
    arrow(ax, (0.74, 0.54), (0.58, 0.40), HEMO)
    rounded_box(ax, 0.18, 0.17, 0.64, 0.23, "Fixed 0.5 / 0.5 fusion", "No held-out fitting", FUSION, "#EDF6F7", title_size=17, body_size=14)
    ax.text(0.5, 0.06, "Matched controls isolate timing", ha="center", fontsize=14, fontweight="bold", color=INK)

    ax = axes[2]
    gains = tables["primary"].set_index("dataset")["mean_gain"]
    ax.text(0.5, 0.88, "Cross-cohort evidence", ha="center", fontsize=18, fontweight="bold", color=INK)
    ax.text(0.08, 0.72, "NITRC stroke", fontsize=15, fontweight="bold", color=INK)
    ax.text(0.08, 0.63, f"{gains['nitrc']:+.3f} BAcc", fontsize=19, fontweight="bold", color=FUSION)
    ax.text(0.08, 0.55, "11 of 15 patients improved", fontsize=13, color=MUTED)
    ax.plot([0.08, 0.92], [0.49, 0.49], color=GRID, linewidth=1.0)
    ax.text(0.08, 0.40, "HEFMI-ICH", fontsize=15, fontweight="bold", color=INK)
    ax.text(0.08, 0.31, f"{gains['hefmi_patient']:+.3f} BAcc", fontsize=19, fontweight="bold", color=NEGATIVE)
    ax.text(0.08, 0.23, "No BAcc gain in this cohort", fontsize=13, color=NEGATIVE, fontweight="bold")
    ax.text(0.5, 0.08, "NITRC: AHEF > timing-permuted fusion\nand three-seed TCN", ha="center", fontsize=13, color=MUTED, linespacing=1.35)
    return save(fig, output, "Graphical_Abstract", dpi=dpi, tight=False)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-dir", type=Path, default=DEFAULT_ANALYSIS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--dpi", type=int, default=600)
    args = parser.parse_args()
    configure()
    tables, sources = read_tables(args.analysis_dir)
    produced: list[Path] = []
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for script, stem, extra in (
        ('plot_study_design.py', 'Figure_1_study_design', []),
        ('plot_task_decomposition.py', 'Figure_2_task_decomposition',
         ['--source', str(sources['classwise'])]),
    ):
        subprocess.run([sys.executable, str(Path(__file__).with_name(script)),
                        '--output-dir', str(args.output_dir), '--dpi', str(args.dpi), *extra],
                       check=True)
        produced += [args.output_dir/(stem+'.'+suffix) for suffix in ('pdf','svg','png','tiff')]
    produced += figure_3(tables, args.output_dir, args.dpi)
    produced += figure_s3(tables, args.output_dir, args.dpi)
    produced += figure_4(tables, args.output_dir, args.dpi)
    produced += figure_s1(tables, args.output_dir, args.dpi)
    produced += figure_s2(tables, args.output_dir, args.dpi)
    produced += graphical_abstract(tables, args.output_dir, args.dpi)
    manifest = {
        "version": "manuscript-figure-set-2",
        "policy": "Reported tables only; plotting performs no model fitting or statistical recomputation.",
        "sources": {
            key: {"path": portable_manifest_path(path)}
            for key, path in sources.items()
        },
        "outputs": [portable_manifest_path(path) for path in produced],
        "palette": {"event_lr": EVENT, "fixed_fusion": FUSION, "hemodynamic_branch": HEMO, "time_permuted": PERMUTED, "statistic_matched": MATCHED},
    }
    manifest_path = args.output_dir / "figure_source_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {len(produced)} figure artifacts to {args.output_dir}")
    print(f"Wrote source manifest: {manifest_path}")
    return 0


def portable_manifest_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(ROOT).as_posix()
    except ValueError:
        return resolved.as_posix()


if __name__ == "__main__":
    raise SystemExit(main())
