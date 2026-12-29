# Study details and supplementary results

[README](../README.md) · [Panel data](panel-guide.md) · [Commands](native-commands.md)

Figures 1–4 and S1–S3 link to the authors’ original artwork. The scripts redraw all seven figures. In Figure 1, the study design and cohort totals agree with the original, but typography and spacing can differ.

| Cohort | Participants | Task events |
| --- | ---: | ---: |
| NITRC stroke | 15 patients | 10,592 |
| HEFMI-ICH patient | 20 patients | 1,470 |
| HEFMI-ICH healthy | 17 healthy participants | 1,500 |
| FineMI | 18 healthy participants | 5,760 |
| Shin 2017A | 29 healthy participants | 1,740 |
| Total | 99 participants | 21,062 |

The [original](../data/aggregates) and [filtered](../data/reference/antialias_sensitivity_20261129) results are stored separately.

## Analysis details

The design schematic illustrates the procedure. The remaining plots use saved analysis tables.

| Figure or analysis | Comparison | Code and sources |
| --- | --- | --- |
| Figures 1–4 and S1–S3 | Trace the study design and quantitative panels | [generate_manuscript_figures.py](../src/visualization/generate_manuscript_figures.py) · [results/README.md](../data/reference/README.md) |
| Patient cohorts | Compare AHEF with the matched controls | [generate_manuscript_tables.py](../src/statistics_impl/generate_manuscript_tables.py) · [primary_patient_comparisons.csv](../data/aggregates/primary_patient_comparisons.csv) |
| Tables S14–S15 | Separate task detection from hand discrimination | [classwise_nitrc_decomposition.py](../scripts/manuscript/classwise_nitrc_decomposition.py) · [classwise_nitrc_decomposition.csv](../data/aggregates/classwise_nitrc_decomposition.csv) |
| Sensitivity | Check the effect of filtering | [nitrc-antialias-sensitivity.md](../docs/nitrc-antialias-sensitivity.md) · [antialias_sensitivity_20261129](../data/reference/antialias_sensitivity_20261129) |

## Evidence and limits

| Analysis | Inputs | Outputs |
| --- | --- | --- |
| Saved predictions | Deidentified labels, probabilities and participant metrics | Metrics, paired comparisons, tables and figures |
| Data to model | Provider recordings, fixed settings and participant splits | Event caches, LOSO predictions, matched controls and benchmarks |
| Nested weights | Isolated nested runtime and saved outer predictions | 35 outer-fold checks, 590 recorded inner splits and 140 participant–model metric rows |
| Anti-alias sensitivity | Separate filtered NITRC outputs | Core, mapping, TCN and full benchmark comparisons |

Nested inner-fold event probabilities were not retained. Reconstructing them requires the inner fits. Original TCN participant/seed metrics are supplied, but its original per-event probabilities are not included. Filtered TCN predictions cover all 45 fits.

[Methods](../docs/methods.md) · [Figures and analyses](../docs/results-map.md) · [Reproduction guide](../docs/reproduction.md) · [Data sources](../docs/data-availability.md) · [Downloads](../DOWNLOADS.md)

## Sources, citation and terms

See the [results guide](../data/reference/README.md) for file locations and prediction formats. The [file inventory](https://github.com/M0M0KO/AHEF-fNIRS/blob/f8a055bafcb6349176d274b367b6310ff2c36d0e/docs/release-manifest.json) describes the [initial snapshot](https://github.com/M0M0KO/AHEF-fNIRS/tree/f8a055bafcb6349176d274b367b6310ff2c36d0e).

Jiatao Yan, Xinyu Gao, Yulin Li, Qikai Hu, Yueyue Guo and Keying Zhu. *Matched-control evaluation of within-event temporal feature assignment in cross-participant fNIRS motor-imagery decoding*.

[Terms for derived data and third-party materials](../data/LICENSE.md)

Code is released under the [MIT License](../LICENSE.md). Third-party recordings and source materials retain their providers' terms. The software license does not grant rights to those datasets.

## Descriptive prediction checks

From the repository root, run the [portable analysis](../scripts/descriptive_checks.py) on the released arrays and scores. This optional step extends the 13 core tables. Use a checkout that includes the script. The v0.1.0 archive predates it.

~~~bash
python -B scripts/descriptive_checks.py --out outputs/descriptive
~~~

Choose a new directory. The seven CSVs contain 578 rows in total. Six tables retain source pseudonyms or participant-level measurements. Keep the generated files local and follow the [source terms](data-availability.md).

| Input and comparison | Output | Rows |
| --- | --- | ---: |
| [NITRC predictions](../data/reference/reported_results/patient_ahef_loso_runs/nitrc_stroke_nirs). Four paired contrasts in 15 people | Detection and hand AUC differences | 60 |
| [TCN scores](../data/reference/antialias_sensitivity_20261129/tcn_comparison), original and filtered | Individual signed ranks and rank summaries | 30 + 2 |
| [FineMI predictions](../data/reference/reported_results/all_cohort_loso_runs/fine_mi). Two models in 18 people | Probability metrics and matched correctness groups | 36 + 72 |
| Same FineMI predictions | Paired contributions and ten confidence bins per model and person | 18 + 360 |

The calculation follows the original prediction audit and table selection. For task detection we use the rest label and its probability. For hand discrimination we condition on imagery trials and normalise the right-hand probability over both hands. Each TCN comparison uses the mean of three seeds per participant. For each preprocessing variant the portable script recalculates all eight two-sided Pratt signed-rank tests and the Holm adjustment from [original](../data/aggregates/all_model_metrics.csv) and [filtered](../data/reference/antialias_sensitivity_20261129/benchmark_comparison/participant_metrics.csv) scores. It compares the results with the saved family and exports only the two AHEF versus TCN contrasts.

For FineMI, group contributions use all 320 events per person as the denominator. Empty bins have undefined means and contribute zero to the calibration error. Participant contributions to the cohort mean divide paired differences by 18. These checks describe saved predictions. They do not fit new models or establish a difference between the two AUC effects.
