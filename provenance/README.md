# Nested-weight implementation

[English](../README.md) · [中文](../README.zh-CN.md) · [Reproduction](../docs/reproduction.md) · [Results](../docs/results-map.md) · [Data](../docs/data-availability.md)

`original_nested_runtime/` contains the isolated code and scientific manifests used for nested fusion-weight selection. It fits both branches and their transforms within each inner training fold, selects one hemodynamic fusion weight, and refits on all outer-training participants.

The runtime is separate from the current `src/` package. Its two plan generators use portable shell defaults; the model-fitting functions and scientific protocol files are retained. Saved predictions and selection records are in `results/reported_results/nested_weight_runs/`.

Run `python scripts/verify_nested_recovery.py` from the repository root to check the saved selections, exclusions and scores. Commands for running the isolated implementation from recordings are in [reproduction.md](../docs/reproduction.md).
