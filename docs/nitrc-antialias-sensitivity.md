# NITRC anti-alias sensitivity

[Original commands run in the prepared directory · 原工程命令在还原目录执行](layout.md)

[English](../README.md) · [中文](../README.zh-CN.md) · [Methods](methods.md) · [Figures and analyses](results-map.md) · [Reproduction guide](reproduction.md) · [Data sources](data-availability.md) · [Downloads](../DOWNLOADS.md)

Compare the [filtered outputs](../data/reference/antialias_sensitivity_20261129) with the [original results](../data/aggregates). The two analyses use separate output directories.

## Filter

Each of the 237 continuous NITRC concentration recordings is filtered before event extraction, baseline correction and interpolation to 2 Hz. The Butterworth design has a 0.5 Hz passband edge and 1.0 Hz stopband edge, with forward-backward zero-phase application and 30 s odd-reflection padding. No high-pass is added.

The single-pass order is nine. Measured forward-backward passband loss is 0.09987 dB and stopband attenuation is at least 71.2534 dB. SOS coefficients, padding and numerical response are in [results/antialias_sensitivity_20261129/cache_acceptance.json](../data/reference/antialias_sensitivity_20261129/cache_acceptance.json); implementation is in [src/data/antialias.py](../src/data/antialias.py).

Event identifiers, order, labels, participant splits and the 30-point response grid are retained. The filtered set contains 15 patients and 10,592 events.

## Training from source recordings

```bash
python scripts/ahef/run_antialias_sensitivity.py --stage build \
  --raw-root data/raw \
  --original-cache data/processed/ahef_event_cache/nitrc_stroke_nirs.npz \
  --cache-root data/processed/antialias --output-root outputs/antialias
python scripts/ahef/run_antialias_sensitivity.py --stage core \
  --cache-root data/processed/antialias --output-root outputs/antialias --workers 8
python scripts/ahef/run_antialias_sensitivity.py --stage sensitivity \
  --cache-root data/processed/antialias --output-root outputs/antialias --workers 8
```

The existing TCN runner uses the generated `outputs/antialias/tcn_protocol.json`, 15 patient folds and three seeds. SVM, random forest and feature MLP are fitted by [scripts/ahef/run_antialias_benchmarks.py](../scripts/ahef/run_antialias_benchmarks.py) on the same filtered cache. Original model settings, fitting budgets and statistical families are retained.

## Saved outputs

The repository includes 15 core folds, 50 additional mappings per patient, 45 filtered TCN fits and 45 SVM/RF/MLP fits. Use:

```bash
python scripts/reproduce.py antialias --output-root outputs/reproduction
```

This rescoring route uses released probabilities and participant metrics, and writes a fresh result directory. Core and benchmark comparison source tables remain under [comparison](../data/reference/antialias_sensitivity_20261129/comparison) and [benchmark_comparison](../data/reference/antialias_sensitivity_20261129/benchmark_comparison) in the filtered result tree.

| NITRC BAcc comparison | Original effect | Filtered effect | Original Holm p | Filtered Holm p |
| --- | ---: | ---: | ---: | ---: |
| AHEF − timing-permuted fusion | +0.0196 | +0.0217 | 0.0095 | 0.0046 |
| AHEF − event LR, primary family | +0.0125 | +0.0119 | 0.0711 | 0.1107 |
| AHEF − TCN, eight-comparison benchmark family | +0.0293 | +0.0353 | 0.0403 | 0.0903 |

The full eight-comparison family is used for benchmark conclusions. The earlier auxiliary four-comparison TCN calculations are recorded separately in the comparison source tables; they do not replace the full-family p values.
