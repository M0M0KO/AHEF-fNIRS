#!/usr/bin/env python3
"""Aggregate AHEF sensitivity analyses by held-out participant."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


SECTIONS = (
    "seed_robustness",
    "representation_ablations",
    "class_balance_sensitivity",
    "permutation_robustness",
)
METRICS = ("balanced_accuracy", "macro_auc", "nll", "brier", "ece")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    paths = sorted((args.input_dir / "folds").glob("*/*/result.json"))
    if not paths:
        raise FileNotFoundError(f"no sensitivity-analysis results under {args.input_dir}")
    frames: dict[str, list[dict[str, Any]]] = {section: [] for section in SECTIONS}
    fold_keys: set[tuple[str, str]] = set()
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("protocol") != "ahef_sensitivity_analysis_1":
            raise ValueError(f"unexpected protocol in {path}")
        key = (str(payload["dataset"]), str(payload["test_subject"]))
        if key in fold_keys:
            raise ValueError(f"duplicate fold: {key}")
        fold_keys.add(key)
        for section in SECTIONS:
            for row in payload[section]:
                frames[section].append({"dataset": key[0], "test_subject": key[1], **row})

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    tables = {section: pd.DataFrame(rows) for section, rows in frames.items()}
    for section, frame in tables.items():
        frame.to_csv(output / f"{section}.csv", index=False)

    seed_summary = aggregate(tables["seed_robustness"], ["dataset", "seed", "model"])
    ablation_summary = aggregate(tables["representation_ablations"], ["dataset", "variant", "model"])
    balance_summary = aggregate(tables["class_balance_sensitivity"], ["dataset", "model"])
    permutation_by_seed = aggregate(
        tables["permutation_robustness"], ["dataset", "permutation_seed"]
    )
    seed_summary.to_csv(output / "seed_summary.csv", index=False)
    ablation_summary.to_csv(output / "ablation_summary.csv", index=False)
    balance_summary.to_csv(output / "class_balance_summary.csv", index=False)
    permutation_by_seed.to_csv(output / "permutation_seed_summary.csv", index=False)

    permutation_summary = []
    if not permutation_by_seed.empty:
        for dataset, group in permutation_by_seed.groupby("dataset", sort=True):
            values = group["aligned_minus_permuted_bacc_mean"].to_numpy(dtype=float)
            permutation_summary.append(
                {
                    "dataset": dataset,
                    "permutation_repeats": int(values.size),
                    "mean_aligned_minus_permuted_bacc": float(np.mean(values)),
                    "median_aligned_minus_permuted_bacc": float(np.median(values)),
                    "q025": float(np.quantile(values, 0.025)),
                    "q975": float(np.quantile(values, 0.975)),
                    "fraction_positive": float(np.mean(values > 0.0)),
                }
            )
    permutation_frame = pd.DataFrame(permutation_summary)
    permutation_frame.to_csv(output / "permutation_summary.csv", index=False)

    lines = [
        "# AHEF sensitivity analyses",
        "",
        f"- Completed outer folds: {len(fold_keys)}",
        f"- Datasets: {', '.join(sorted({item[0] for item in fold_keys}))}",
        "- The held-out participant is the aggregation unit.",
        "",
        "## Repeated event-wise temporal permutation",
        "",
        markdown_table(permutation_frame),
        "",
        "## Three-seed model stability",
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
    ]
    (output / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote sensitivity-analysis summary: {output / 'summary.md'}")
    return 0


def aggregate(frame: pd.DataFrame, groups: list[str]) -> pd.DataFrame:
    if frame.empty:
        return frame.copy()
    numeric = [metric for metric in (*METRICS, "aligned_bacc", "aligned_minus_permuted_bacc") if metric in frame]
    result = frame.groupby(groups, as_index=False)[numeric].agg(["mean", "std"]).reset_index()
    result.columns = [
        "_".join(str(part) for part in column if str(part))
        if isinstance(column, tuple)
        else str(column)
        for column in result.columns
    ]
    return result


def markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "No rows."
    copy = frame.copy()
    copy.columns = ["_".join(str(part) for part in col if str(part)) if isinstance(col, tuple) else str(col) for col in copy.columns]
    for column in copy.select_dtypes(include=["float"]).columns:
        copy[column] = copy[column].map(lambda value: f"{value:.4f}")
    headers = [str(column) for column in copy.columns]
    rows = [[str(value) for value in row] for row in copy.itertuples(index=False, name=None)]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
