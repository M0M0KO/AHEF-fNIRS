# AHEF: temporal information in cross-participant fNIRS decoding

[![Python](https://img.shields.io/badge/training%20Python-3.13.13-3776AB?style=flat)](environment/README.md)
[![License](https://img.shields.io/badge/license-MIT-22863a?style=flat)](LICENSE.md)
[![Repository size](https://img.shields.io/github/repo-size/M0M0KO/AHEF-fNIRS?style=flat)](https://github.com/M0M0KO/AHEF-fNIRS)
[![Stars](https://img.shields.io/github/stars/M0M0KO/AHEF-fNIRS?style=flat)](https://github.com/M0M0KO/AHEF-fNIRS/stargazers)
[![Forks](https://img.shields.io/github/forks/M0M0KO/AHEF-fNIRS?style=flat)](https://github.com/M0M0KO/AHEF-fNIRS/forks)

[中文](README.zh-CN.md) · [Reproduction](docs/reproduction.md) · [Methods](docs/methods.md) · [Results](docs/results-map.md) · [Data](docs/data-availability.md)

This repository contains code and supporting materials for the following manuscript.

**Matched-control evaluation of within-event temporal feature assignment in cross-participant fNIRS motor-imagery decoding**

[Jiatao Yan, Xinyu Gao, Yulin Li, Qikai Hu, Yueyue Guo, Keying Zhu](CITATION.cff)

## Overview

We tested whether the timing of hemodynamic features helps decode motor imagery in people excluded from model fitting. On NITRC, preserving the timing improved balanced accuracy relative to permuting it.

We evaluate aligned hemodynamic evidence fusion (AHEF) against timing-permuted and statistic-matched controls, then score saved three-class predictions for rest-versus-imagery detection and left-versus-right hand discrimination separately.

Four public resources provide five cohorts. Models are fitted and evaluated separately within each cohort.

| Cohort | Participants | Task events |
| --- | ---: | ---: |
| NITRC stroke | 15 patients | 10,592 |
| HEFMI-ICH patient | 20 patients | 1,470 |
| HEFMI-ICH healthy | 17 healthy participants | 1,500 |
| FineMI | 18 healthy participants | 5,760 |
| Shin 2017A | 29 healthy participants | 1,740 |
| Total | 99 participants | 21,062 |

## Main findings

- In NITRC, AHEF exceeded timing-permuted fusion by **+0.0196 BAcc** (Holm-adjusted *p* = 0.0095). After anti-alias filtering, the difference was **+0.0217** (*p* = 0.0046).
- Post-hoc AUC differences for that contrast were **+0.0271** for task detection and **+0.0095** for hand discrimination. These are decision-specific point estimates, without a formal between-decision test.
- Primary patient comparisons did not establish an overall BAcc advantage over event-statistics logistic regression (event LR): **+0.0125** in NITRC (*p* = 0.0711), **−0.0200** in HEFMI-ICH (*p* = 0.3031). Filtered NITRC gave **+0.0119** (*p* = 0.1107).
- In FineMI, higher BAcc with AHEF coincided with worse negative log-likelihood, Brier score and expected calibration error.
- NITRC AHEF–TCN BAcc differences were **+0.0293** before and **+0.0353** after filtering. Under the same eight-comparison benchmark family, Holm-adjusted *p* values were **0.0403** and **0.0903**.

Participants receive equal weight in cohort summaries. Original and filtered results are stored separately.

## Getting started

### Environment and commands

Run from the repository root in a Python environment:

```bash
python -m pip install -r requirements.txt
python scripts/check_release.py
python scripts/reproduce.py tables --output-root outputs/reproduction
python scripts/reproduce.py figures --output-root outputs/reproduction
```

### Expected outputs

Tables are written to `outputs/reproduction/analysis_outputs/` and `outputs/reproduction/supplementary_analyses/`. PDF and PNG figures are written to `outputs/reproduction/figures/`.

For software tests and the original nested-weight runtime, also install PyTorch and pytest:

```bash
python -m pip install torch pytest
python -m pytest tests -q
python scripts/verify_nested_recovery.py
python scripts/reproduce.py nested --output-root outputs/reproduction
```

GPU requirements are in [environment/README.md](environment/README.md). Quick-start commands use saved outputs; training from recordings is described in [FULL_REPRODUCTION.md](docs/FULL_REPRODUCTION.md).

## Figures and analyses

[Analysis guide](docs/results-map.md) · The quick start uses saved predictions.

| Figure or analysis | Figure, code or method | Source |
| --- | --- | --- |
| AHEF | [generate_manuscript_figures.py](scripts/manuscript/generate_manuscript_figures.py) | [README.md](results/README.md) |
| S14–S15 | [classwise_nitrc_decomposition.py](scripts/manuscript/classwise_nitrc_decomposition.py) | [classwise_nitrc_decomposition.csv](results/analysis_outputs/classwise_nitrc_decomposition.csv) |

## Reproduction scope

| Route | Inputs | Outputs |
| --- | --- | --- |
| Saved predictions | Deidentified labels, probabilities and participant metrics | Metrics, paired comparisons, tables and figures |
| Data to model | Provider recordings, fixed settings and participant splits | Event caches, LOSO predictions, matched controls and benchmarks |
| Nested weights | Isolated nested runtime and saved outer predictions | 35 outer-fold checks, 590 recorded inner splits and 140 participant–model metric rows |
| Anti-alias sensitivity | Separate filtered NITRC outputs | Core, mapping, TCN and full benchmark comparisons |

Nested inner-fold event probabilities were not retained; reconstructing them requires the inner fits. Original TCN participant/seed metrics are supplied, but its original per-event probabilities are not included. Filtered TCN predictions cover all 45 fits.

## Repository structure

| Path | Contents |
| --- | --- |
| `src/` | Event construction, feature transforms, models and evaluation |
| `scripts/` | Training, scoring, table and figure entry points |
| `configs/`, `data/splits/` | Fixed settings and deidentified participant/event splits |
| `results/` | Predictions, participant metrics and numerical source tables |
| `provenance/original_nested_runtime/` | Isolated nested-weight implementation |
| `docs/` | Methods, data access and reproduction instructions |
| `tests/` | Software tests |
| `environment/` | Reference training environment |

## Data availability

Download recordings from [DATA_SOURCES.md](docs/DATA_SOURCES.md). Raw recordings, checkpoints and manuscript files are not distributed here. Result files retain deidentified source identifiers needed to match events and folds. Acquisition timestamps are omitted from the HEFMI mapping.

Prediction schemas and result directories are described in [results/README.md](results/README.md).

## Citation

Jiatao Yan, Xinyu Gao, Yulin Li, Qikai Hu, Yueyue Guo and Keying Zhu. *Matched-control evaluation of within-event temporal feature assignment in cross-participant fNIRS motor-imagery decoding*. Associated manuscript.

Repository: <https://github.com/M0M0KO/AHEF-fNIRS>. Software metadata: [CITATION.cff](CITATION.cff).

## License

Code is released under the [MIT License](LICENSE.md). Third-party recordings and source materials retain their providers' terms; the software license does not grant rights to those datasets.

## Contact

For questions about the code or results, [open an issue](https://github.com/M0M0KO/AHEF-fNIRS/issues). Include the version and the command you ran.
