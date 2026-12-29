# Nested-weight implementation

[Original commands run in the prepared directory · 原工程命令在还原目录执行](../../docs/layout.md)

[English](../../README.md) · [中文](../../README.zh-CN.md) · [Methods](../../docs/methods.md) · [Figures and analyses](../../docs/results-map.md) · [Reproduction guide](../../docs/reproduction.md) · [Data sources](../../docs/data-availability.md) · [Downloads](../../DOWNLOADS.md)

[original_nested_runtime](original_nested_runtime) contains the isolated code and scientific manifests used for nested fusion-weight selection. It fits both branches and their transforms within each inner training fold, selects one hemodynamic fusion weight, and refits on all outer-training participants.

The runtime is separate from the current [src](../../src) package. Its two plan generators use portable shell defaults. Protocol descriptions and plot paths were edited for portability. Model settings and frozen cache requirements remain unchanged. Saved predictions and selection records are in [results/reported_results/nested_weight_runs](../../data/reference/reported_results/nested_weight_runs).

Run `python scripts/verify_nested_recovery.py` from the repository root to check the saved selections, exclusions and scores. Commands for running the isolated implementation from recordings are in [reproduction.md](../../docs/reproduction.md).

The [reproduction guide](../../docs/reproduction.md#nested-fusion-weights) describes the saved selections and the inputs required for a new fit.
