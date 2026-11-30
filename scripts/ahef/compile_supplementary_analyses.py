#!/usr/bin/env python3
"""Compile the sensitivity analyses reported with the manuscript."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


METRICS = ("balanced_accuracy", "macro_auc", "nll", "brier", "ece")
LOWER_IS_BETTER = {"nll", "brier", "ece"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patient-results", type=Path, required=True)
    parser.add_argument("--healthy-results", type=Path, required=True)
    parser.add_argument("--released-doxy-results", type=Path, required=True)
    parser.add_argument(
        "--analysis-dir",
        dest="analysis_dir",
        type=Path,
        default=Path("results/analysis_outputs"),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-repeats", type=int, default=20_000)
    parser.add_argument("--bootstrap-seed", type=int, default=2024)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    payloads = load_payloads(args.patient_results) + load_payloads(args.healthy_results)
    released_doxy_payloads = load_payloads(args.released_doxy_results)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)

    seed_rows = flatten(payloads, "seed_robustness")
    ablation_rows = flatten(payloads, "representation_ablations")
    balance_rows = flatten(payloads, "class_balance_sensitivity")
    permutation_rows = flatten(payloads, "permutation_robustness")

    write_csv(seed_rows, output / "seed_robustness_participant.csv")
    write_csv(ablation_rows, output / "representation_ablations_participant.csv")
    write_csv(balance_rows, output / "class_balance_sensitivity_participant.csv")
    write_csv(permutation_rows, output / "permutation_robustness_participant.csv")

    seed_summary = summarize_models(seed_rows, ["dataset", "seed", "model"])
    ablation_summary = summarize_models(ablation_rows, ["dataset", "variant", "model"])
    balance_summary = summarize_models(balance_rows, ["dataset", "model"])
    permutation_summary = summarize_permutations(permutation_rows)
    ahef_effects = paired_ahef_effects(
        seed_rows,
        repeats=args.bootstrap_repeats,
        seed=args.bootstrap_seed,
    )
    ahef_effects = apply_reported_ahef_effects(
        ahef_effects,
        args.analysis_dir / "paired_model_comparisons.csv",
    )
    released_doxy_rows = flatten(released_doxy_payloads, "seed_robustness")
    chromophore_sensitivity = summarize_chromophore_sensitivity(
        seed_rows,
        released_doxy_rows,
    )

    seed_summary.to_csv(output / "seed_stability_summary.csv", index=False)
    ablation_summary.to_csv(output / "representation_ablation_summary.csv", index=False)
    balance_summary.to_csv(output / "class_balance_summary.csv", index=False)
    permutation_summary.to_csv(output / "permutation_distribution_summary.csv", index=False)
    ahef_effects.to_csv(output / "ahef_vs_event_lr_effects.csv", index=False)
    chromophore_sensitivity.to_csv(
        output / "hefmi_chromophore_sensitivity.csv",
        index=False,
    )

    lines = [
        "# Supplementary sensitivity analyses",
        "",
        "All means and paired effects use the held-out participant as the unit.",
        "",
        "## AHEF versus event LR",
        "",
        markdown_table(ahef_effects),
        "",
        "## Repeated event-wise temporal permutation",
        "",
        markdown_table(permutation_summary),
        "",
        "## Three-seed stability",
        "",
        markdown_table(seed_summary),
        "",
        "## Representation ablations",
        "",
        markdown_table(ablation_summary),
        "",
        "## Class weighting and prior correction",
        "",
        markdown_table(balance_summary),
        "",
        "## HEFMI chromophore-definition sensitivity",
        "",
        markdown_table(chromophore_sensitivity),
        "",
    ]
    (output / "supplementary_analysis_summary.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    print(f"Wrote supplementary analyses: {output}")
    return 0


def load_payloads(root: Path) -> list[dict[str, Any]]:
    paths = sorted((root / "folds").glob("*/*/result.json"))
    if not paths:
        raise FileNotFoundError(f"no result.json files under {root}")
    payloads = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    keys = [(str(item["dataset"]), str(item["test_subject"])) for item in payloads]
    if len(keys) != len(set(keys)):
        raise ValueError(f"duplicate dataset/participant results under {root}")
    return payloads


def flatten(payloads: list[dict[str, Any]], section: str) -> pd.DataFrame:
    rows = []
    for payload in payloads:
        for row in payload[section]:
            rows.append(
                {
                    "dataset": payload["dataset"],
                    "test_subject": payload["test_subject"],
                    **row,
                }
            )
    return pd.DataFrame(rows)


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    frame.to_csv(path, index=False)


def summarize_models(frame: pd.DataFrame, groups: list[str]) -> pd.DataFrame:
    if frame.empty:
        return frame.copy()
    return frame.groupby(groups, as_index=False)[list(METRICS)].mean()


def summarize_permutations(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame.copy()
    by_seed = frame.groupby(["dataset", "permutation_seed"], as_index=False)[
        "aligned_minus_permuted_bacc"
    ].mean()
    rows = []
    for dataset, group in by_seed.groupby("dataset", sort=True):
        values = group["aligned_minus_permuted_bacc"].to_numpy(float)
        rows.append(
            {
                "dataset": dataset,
                "permutations": len(values),
                "mean_gain": float(values.mean()),
                "q025": float(np.quantile(values, 0.025)),
                "q975": float(np.quantile(values, 0.975)),
                "positive_permutations": int(np.sum(values > 0)),
            }
        )
    return pd.DataFrame(rows)


def paired_ahef_effects(frame: pd.DataFrame, *, repeats: int, seed: int) -> pd.DataFrame:
    seed_2024 = frame[frame["seed"] == 2024]
    rows = []
    for dataset, group in seed_2024.groupby("dataset", sort=True):
        for metric in METRICS:
            pivot = group.pivot(index="test_subject", columns="model", values=metric)
            if metric in LOWER_IS_BETTER:
                differences = (pivot["event_lr"] - pivot["ahef"]).to_numpy(float)
            else:
                differences = (pivot["ahef"] - pivot["event_lr"]).to_numpy(float)
            ci_low, ci_high = bootstrap_mean(differences, repeats=repeats, seed=seed)
            if np.allclose(differences, 0.0):
                p_value = 1.0
            else:
                p_value = float(
                    wilcoxon(
                        differences,
                        zero_method="pratt",
                        alternative="two-sided",
                        method="auto",
                    ).pvalue
                )
            rows.append(
                {
                    "dataset": dataset,
                    "metric": metric,
                    "participants": len(differences),
                    "mean_gain": float(differences.mean()),
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                    "unadjusted_wilcoxon_pratt_p": p_value,
                    "participants_positive": int(np.sum(differences > 1e-12)),
                    "participants_zero": int(np.sum(np.abs(differences) <= 1e-12)),
                    "participants_negative": int(np.sum(differences < -1e-12)),
                }
            )
    return pd.DataFrame(rows)


def summarize_chromophore_sensitivity(
    corrected_rows: pd.DataFrame,
    released_doxy_rows: pd.DataFrame,
) -> pd.DataFrame:
    selected = []
    for signal_definition, frame in [
        ("HbR = HbT - HbO", corrected_rows),
        ("released doxy treated as HbR", released_doxy_rows),
    ]:
        subset = frame[
            (frame["dataset"] == "hefmi_ich_patient")
            & (frame["seed"] == 2024)
            & frame["model"].isin(["event_lr", "hemodynamic_branch", "ahef"])
        ]
        summary = subset.groupby("model", as_index=False)[list(METRICS)].mean()
        summary.insert(0, "signal_definition", signal_definition)
        selected.append(summary)
    return pd.concat(selected, ignore_index=True)


def apply_reported_ahef_effects(
    effects: pd.DataFrame,
    paired_path: Path,
) -> pd.DataFrame:
    """Use the manuscript comparison table for every shared AHEF effect."""
    paired = pd.read_csv(paired_path)
    reported = paired[paired["comparison"] == "fixed_vs_event_lr"]
    dataset_names = {
        "nitrc": "nitrc_stroke_nirs",
        "hefmi_patient": "hefmi_ich_patient",
        "hefmi_healthy": "hefmi_ich_healthy",
    }
    result = effects.copy()
    for row in reported.itertuples(index=False):
        dataset = dataset_names.get(str(row.dataset))
        if dataset is None:
            continue
        mask = (result["dataset"] == dataset) & (result["metric"] == str(row.metric))
        if int(mask.sum()) != 1:
            raise ValueError(f"missing reported effect row for {dataset}:{row.metric}")
        result.loc[mask, "mean_gain"] = float(row.mean_gain)
        result.loc[mask, "ci_low"] = float(row.ci_low)
        result.loc[mask, "ci_high"] = float(row.ci_high)
        result.loc[mask, "unadjusted_wilcoxon_pratt_p"] = float(row.p_value)
        result.loc[mask, "participants_positive"] = int(row.wins)
        result.loc[mask, "participants_zero"] = int(row.ties)
        result.loc[mask, "participants_negative"] = int(row.losses)
    return result


def bootstrap_mean(values: np.ndarray, *, repeats: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(repeats, len(values)))
    means = values[indices].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "No rows."
    copy = frame.copy()
    for column in copy.select_dtypes(include=["float"]).columns:
        copy[column] = copy[column].map(lambda value: f"{value:.4f}")
    headers = list(copy.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend(
        "| " + " | ".join(str(value) for value in row) + " |"
        for row in copy.itertuples(index=False, name=None)
    )
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
