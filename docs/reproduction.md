# Reproduction guide

[Original commands run in the prepared directory · 原工程命令在还原目录执行](layout.md)

[English](../README.md) · [中文](../README.zh-CN.md) · [Methods](methods.md) · [Figures and analyses](results-map.md) · **Reproduction guide** · [Data sources](data-availability.md) · [Downloads](../DOWNLOADS.md)

Use a Git checkout for the release check. To reproduce the tables and figures, start with the [saved predictions](../data/reference/README.md). See [training from recordings](FULL_REPRODUCTION.md) for the full workflow.

Run commands from the repository root. Use a separate output directory so the supplied results remain available for comparison.

## Installation

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

For tests and the nested runtime, install `torch` and `pytest`. GPU training requirements are in [environment/README.md](../configs/environment/README.md).

## Tables and figures from saved outputs

```bash
python scripts/check_release.py
python scripts/reproduce.py tables --output-root outputs/reproduction
python scripts/reproduce.py figures --output-root outputs/reproduction
```

The table stage recomputes participant metrics and cohort inference from the included probabilities and original TCN metric tables. It writes `analysis_outputs/` and `supplementary_analyses/` below the output root. Compare these files with the [archived tables](../data/aggregates) and [supplementary analyses](../data/reference/supplementary_analyses). The figure stage writes numerical plots and the design schematic to `figures/`.

The comparison families are fixed in [scripts/manuscript/generate_manuscript_tables.py](../src/statistics_impl/generate_manuscript_tables.py). Bootstrap intervals are unadjusted percentile intervals. Holm correction is applied separately to the specified families. The participant is the independent unit; repeated mappings and seeds are aggregated within participant.

The tables stage also runs [scripts/manuscript/classwise_nitrc_decomposition.py](../scripts/manuscript/classwise_nitrc_decomposition.py)
on all 15 saved NITRC patient predictions. Its 55-row
[analysis_outputs/classwise_nitrc_decomposition.csv](../data/aggregates/classwise_nitrc_decomposition.csv) reproduces Supplementary
Tables S14/S15, including the descriptive two-decision bootstrap intervals.
This analysis retains its original seed-2024 resampling stream, distinct from
the deterministic comparison offsets in the main statistical families.

The figures stage follows the final manuscript: Figure 1 study design,
Figure 2 task decomposition, Figure 3 participant effects, Figure 4 calibration;
Supplementary Figures S1 probability quality, S2 benchmarks and S3 matched
controls. Plotting reads existing estimates without recalculating statistics.
Figure 1/2 source geometry is retained from the manuscript scripts; an optional
`audit_panel_alignment` module on `PYTHONPATH` enables development alignment
reports without requiring personal tools for normal reproduction.

## Nested fusion weights

```bash
python scripts/verify_nested_recovery.py --output outputs/reproduction/nested_check.json
python scripts/reproduce.py nested --output-root outputs/reproduction
```

These commands score 35 saved outer predictions, check 590 recorded inner exclusions and candidate scores, and rebuild 140 participant–model rows. Inner event probabilities were not retained. The saved candidate scores document the selection; regenerating them requires the inner training folds.

The nested implementation is isolated under [provenance/original_nested_runtime](../configs/provenance/original_nested_runtime). The portable manifests use relative paths for six quality-control plots and neutral descriptions. Their checksums and parent links reflect those edits. Model calls, seeds, participant splits and the checksums required for frozen cache inputs are unchanged. Historical results retain the protocol identifiers from [v0.1.0](https://github.com/M0M0KO/AHEF-fNIRS/tree/v0.1.0).

For a fresh cache use a separate directory. For selection against the frozen inputs, supply the exact archived cache and sidecar files. A new build carries a different protocol digest and cannot substitute for them. For the original build metadata, use the tagged version above.

```bash
cd provenance/original_nested_runtime
python scripts/v8/build_hemobasis_cache.py --raw-root /path/to/data/raw \
  --output-root /path/to/new_v8_cache
python scripts/manuscript/run_nested_weight_ahef_loso.py \
  --dataset nitrc_stroke_nirs --target-patient Subject1 \
  --cache-root /path/to/original_v8_cache --output-root /path/to/new_nested_runs
```

Repeat for all 15 NITRC and 20 HEFMI patients. The original runner checks cache and protocol hashes. Cache-container identity and numerical array equality are separate checks when rebuilding in a different environment.

## Anti-alias sensitivity

```bash
python scripts/reproduce.py antialias --output-root outputs/reproduction
```

This scores the released filtered core, SVM/RF/MLP and three-seed TCN predictions, checks event/participant correspondence, and rebuilds the full eight-comparison benchmark family. Its outputs are separate from the original analysis.

The filter, training commands and result locations are described in [nitrc-antialias-sensitivity.md](nitrc-antialias-sensitivity.md).

## Training from recordings

Follow [FULL_REPRODUCTION.md](FULL_REPRODUCTION.md). Provider recordings are downloaded separately. The supplied configurations define event construction, held-out participants, classifiers, seeds and statistical families.

Original TCN participant and seed metrics are included, while original TCN per-event probability arrays are not. Filtered TCN probability arrays are included for all 45 fits. Full training requires the source recordings and the CPU/GPU environment; the quick-start route scores saved outputs.

## Software checks

```bash
python -m pytest tests -q
cd provenance/original_nested_runtime
python -m pytest tests -q
```

Tests cover feature dimensions, fold-local transforms, temporal mappings, model settings, filter response and statistical families. The prediction and numerical table checks exercise the saved study outputs.

## File checks

The public checks use the inventory to locate required files. Archived digests describe the original snapshot. They are not compared with the working copy.
