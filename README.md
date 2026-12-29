# AHEF-fNIRS

[![Python](https://img.shields.io/badge/training%20Python-3.13.13-3776AB?style=flat)](configs/environment/README.md)
[![Release](https://img.shields.io/badge/release-v0.1.0-286090?style=flat)](https://github.com/M0M0KO/AHEF-fNIRS/releases/tag/v0.1.0)
[![Code license](https://img.shields.io/badge/code-MIT-22863a?style=flat)](LICENSE.md)
[![Data license](https://img.shields.io/badge/data-source%20terms-007973?style=flat)](data/LICENSE.md)
[![Repository size](https://img.shields.io/github/repo-size/M0M0KO/AHEF-fNIRS?style=flat)](https://github.com/M0M0KO/AHEF-fNIRS)
[![Stars](https://img.shields.io/github/stars/M0M0KO/AHEF-fNIRS?style=flat)](https://github.com/M0M0KO/AHEF-fNIRS/stargazers)
[![Forks](https://img.shields.io/github/forks/M0M0KO/AHEF-fNIRS?style=flat)](https://github.com/M0M0KO/AHEF-fNIRS/forks)

[中文](README.zh-CN.md) · [Main findings](#main-findings) · [Getting started](#getting-started) · [Figures and analyses](#figures-and-analyses) · [Reproduction scope](#reproduction-scope) · [Data availability](#data-availability)

**Manuscript** · *Matched-control evaluation of within-event temporal feature assignment in cross-participant fNIRS motor-imagery decoding*

## Overview

Does the timing of a haemodynamic response help identify imagined movements in a person whose data the model has never seen?

In the NITRC stroke cohort, preserving the timing of features within each event **improved balanced accuracy (BAcc)** compared with shuffling their timing. Across the two patient cohorts, the evidence for an advantage over logistic regression was less clear.

We compared aligned haemodynamic evidence fusion (AHEF) with timing-permuted and statistic-matched controls. Using the saved predictions for three classes, we separated detection of motor imagery versus rest from discrimination of left versus right hand imagery.

Four public resources provide five cohorts. Models are fitted and evaluated separately within each cohort.

## Main findings

**Reading Figure 3** · Compare each model with its own control within the same cohort. The patient analysis gives each participant equal weight.

![Reading Figure 3](figures/manuscript/Figure_3.png)

**Source data** · [Patient comparisons](data/aggregates/primary_patient_comparisons.csv) · [Task components](data/aggregates/classwise_nitrc_decomposition.csv) · [Sensitivity analysis](docs/nitrc-antialias-sensitivity.md)

| Question | Comparison | Findings and scope |
| --- | --- | --- |
| Does the timing of the features matter? | We compared aligned and permuted timing in NITRC before and after filtering. | In NITRC, AHEF exceeded timing-permuted fusion by **+0.0196 BAcc** (Holm-adjusted *P* = 0.0095). After anti-alias filtering, the difference was **+0.0217** (*P* = 0.0046). |
| How large was the difference for each decision? | We scored task detection and hand discrimination separately. | The post hoc AUC difference was **+0.0271** for task detection and **+0.0095** for hand discrimination. We did not formally compare the two differences. |
| Did fusion outperform logistic regression? | We used event statistics to fit a reference model in each patient cohort. | The balanced accuracy differences from event LR were **+0.0125** in NITRC (*P* = 0.0711), **−0.0200** in HEFMI-ICH (*P* = 0.3031) and **+0.0119** in filtered NITRC (*P* = 0.1107). The primary comparisons did not establish an overall advantage. |
| Did higher accuracy imply better probabilities? | We compared accuracy with probability scores and calibration on FineMI. | In FineMI, higher BAcc with AHEF coincided with worse negative log-likelihood, Brier score and expected calibration error. |
| How did filtering affect the benchmark? | We compared AHEF with a temporal convolutional network (TCN) on NITRC. | NITRC AHEF–TCN BAcc differences were **+0.0293** before and **+0.0353** after filtering. Under the same eight-comparison benchmark family, Holm-adjusted *P* values were **0.0403** and **0.0903**. |

[Study details and supplementary results](docs/analysis-guide.md)

## Getting started

### Environment and commands

From the repository root, install the dependencies in a clean Python environment. Check the files and recalculate the public statistics.

```bash
python -m pip install -r configs/requirements-replay.txt
python -B run.py verify
python -B run.py statistics
```

### Expected output

Rescore 820 prediction rows and rebuild 13 tables. For 86 rows the starting point is a saved metric. The statistics and figure commands print their output directories. The [seven additional checks](docs/analysis-guide.md#descriptive-prediction-checks) regenerate 578 descriptive rows locally.

### Redraw the manuscript figures

Figures 1–4 and S1–S3 link to the authors’ original artwork. The scripts redraw all seven figures. In Figure 1, the study design and cohort totals agree with the original, but typography and spacing can differ.

```bash
python -B run.py figures
```

To run all three steps together, use `python -B run.py reproduce`. See the [command guide](docs/native-commands.md) for the original workflows.

## Figures and analyses

| Figure | Analysis | Source data | Code |
| --- | --- | --- | --- |
| [Figure 1](figures/manuscript/Figure_1.png) | Study design | [Panel data](docs/panel-guide.md#figure-1) | [Plot script](src/visualization/plot_study_design.py) |
| [Figure 2](figures/manuscript/Figure_2.png) | Task decomposition | [Panel data](docs/panel-guide.md#figure-2) | [Plot script](src/visualization/plot_task_decomposition.py) |
| [Figure 3](figures/manuscript/Figure_3.png) | Patient effects | [Panel data](docs/panel-guide.md#figure-3) | [Plot script](src/visualization/generate_manuscript_figures.py) |
| [Figure 4](figures/manuscript/Figure_4.png) | Calibration and heterogeneity | [Panel data](docs/panel-guide.md#figure-4) | [Plot script](src/visualization/generate_manuscript_figures.py) |
| [Figure S1](figures/manuscript/Figure_S1.png) | Probability quality | [Panel data](docs/panel-guide.md#figure-s1) | [Plot script](src/visualization/generate_manuscript_figures.py) |
| [Figure S2](figures/manuscript/Figure_S2.png) | Benchmark comparisons | [Panel data](docs/panel-guide.md#figure-s2) | [Plot script](src/visualization/generate_manuscript_figures.py) |
| [Figure S3](figures/manuscript/Figure_S3.png) | Matched controls | [Panel data](docs/panel-guide.md#figure-s3) | [Plot script](src/visualization/generate_manuscript_figures.py) |

## Reproduction scope

| Reproduction task | Included materials | Additional requirements |
| --- | --- | --- |
| L1 · Redraw figures | [Panel tables](data/aggregates) · [Plotting code](src/visualization) | Plot dependencies |
| L2 · Check statistics | [820 probability rows and 13 tables](docs/analysis-guide.md) | 86 rows start at saved metrics |
| L3 · Rerun experiments | [Methods and input requirements](docs/reproduction.md) | Provider recordings and original splits |

[Detailed methods, results and limitations](docs/analysis-guide.md)

[Statistical replay and input requirements](docs/replay.md)

## Repository structure

| Path | Contents |
| --- | --- |
| [run.py](run.py) | Check, compute, draw or restore the original layout |
| [configs](configs) | Settings, environment and path map |
| [src](src) | Methods, statistics and plotting code |
| [scripts](scripts) | Workflow tools and original entry points |
| [data](data) | Released inputs and reference values |
| [figures/manuscript](figures/manuscript) | Manuscript artwork |
| [figures](figures) | Available figures or independent previews |
| [tests](tests) | Layout checks and original test suite |
| [docs](docs) | Panel guide, methods and access conditions |

[Path map](configs/paths.csv) · [Running original commands](docs/layout.md)

## Data availability

Download recordings from [DATA_SOURCES.md](docs/DATA_SOURCES.md). Raw recordings, checkpoints and manuscript files are not distributed here. Result files retain deidentified source identifiers needed to match events and folds. Acquisition timestamps are omitted from the HEFMI mapping.

[Latest release · v0.1.0](https://github.com/M0M0KO/AHEF-fNIRS/releases/tag/v0.1.0) · [Data sources and terms](data/LICENSE.md) · [All downloads](DOWNLOADS.md)

## Citation

For the software, cite Jiatao Yan et al., [v0.1.0](https://github.com/M0M0KO/AHEF-fNIRS/releases/tag/v0.1.0), using [CITATION.cff](CITATION.cff). If you use a different [tag or commit](docs/replay.md#version-history), cite that revision.

First release · 2026-12-28 UTC

## License

The authors’ code is available under the [MIT License](LICENSE.md). See the [terms for data and figures](data/LICENSE.md). Third-party materials retain their original terms.

## Contact

For questions about reproduction, please open an [issue](https://github.com/M0M0KO/AHEF-fNIRS/issues) with the software version, command, relevant figure or analysis and observed output. Please omit personal data and restricted materials.
