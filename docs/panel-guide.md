# Figures and analyses

[README](../README.md)

Figures 1–4 and S1–S3 link to the authors’ original artwork. The scripts redraw all seven figures. In Figure 1, the study design and cohort totals agree with the original, but typography and spacing can differ.

## Figure 1

[Figure 1](../figures/manuscript/Figure_1.png) · [Redraw](../figures/main/Figure_1_study_design.png) · [Plot script](../src/visualization/plot_study_design.py)

**Study design**

Study schematic drawn by plot_study_design.py without score inputs.

[plot_study_design.py](../src/visualization/plot_study_design.py)

| Panel | Measure and selection | Inputs | Plot or check |
| --- | --- | --- | --- |
| 1a | Event-aligned HbO/HbR | — | [plot_study_design.py](../src/visualization/plot_study_design.py) |
| 1b | Event statistics and haemodynamic branch | — | [plot_study_design.py](../src/visualization/plot_study_design.py) |
| 1c | Equal-weight fusion and controls | — | [plot_study_design.py](../src/visualization/plot_study_design.py) |
| 1d | Within-cohort leave-one-subject-out | — | [plot_study_design.py](../src/visualization/plot_study_design.py) |

## Figure 2

[Figure 2](../figures/manuscript/Figure_2.png) · [Redraw](../figures/main/Figure_2_task_decomposition.png) · [Plot script](../src/visualization/plot_task_decomposition.py)

**Task decomposition**

Rest versus imagery and left versus right AUC. Select paired differences for fusion and branch versus their timing controls.

[classwise_nitrc_decomposition.csv](../data/aggregates/classwise_nitrc_decomposition.csv)

[plot_task_decomposition.py](../src/visualization/plot_task_decomposition.py)

| Panel | Measure and selection | Inputs | Plot or check |
| --- | --- | --- | --- |
| 2a | AHEF − timing-permuted fusion, NITRC | [classwise_nitrc_decomposition.csv](../data/aggregates/classwise_nitrc_decomposition.csv) | [plot_task_decomposition.py](../src/visualization/plot_task_decomposition.py) |
| 2b | Haemodynamic branch − timing-permuted branch, NITRC | [classwise_nitrc_decomposition.csv](../data/aggregates/classwise_nitrc_decomposition.csv) | [plot_task_decomposition.py](../src/visualization/plot_task_decomposition.py) |

## Figure 3

[Figure 3](../figures/manuscript/Figure_3.png) · [Redraw](../figures/main/Figure_3_patient_effects.png) · [Plot script](../src/visualization/generate_manuscript_figures.py)

**Patient effects**

figure_3() · A/B pair balanced accuracy by subject within NITRC and HEFMI. C uses fixed_vs_event_lr across cohorts.

[all_model_metrics.csv](../data/aggregates/all_model_metrics.csv) · [paired_model_comparisons.csv](../data/aggregates/paired_model_comparisons.csv)

[generate_manuscript_figures.py](../src/visualization/generate_manuscript_figures.py)

| Panel | Measure and selection | Inputs | Plot or check |
| --- | --- | --- | --- |
| 3a | NITRC paired balanced accuracy | [all_model_metrics.csv](../data/aggregates/all_model_metrics.csv) | [figure_3()](../src/visualization/generate_manuscript_figures.py#L288) |
| 3b | HEFMI patient paired balanced accuracy | [all_model_metrics.csv](../data/aggregates/all_model_metrics.csv) | [figure_3()](../src/visualization/generate_manuscript_figures.py#L288) |
| 3c | fixed_vs_event_lr × balanced_accuracy | [paired_model_comparisons.csv](../data/aggregates/paired_model_comparisons.csv) | [figure_3()](../src/visualization/generate_manuscript_figures.py#L288) |

## Figure 4

[Figure 4](../figures/manuscript/Figure_4.png) · [Redraw](../figures/main/Figure_4_calibration_heterogeneity.png) · [Plot script](../src/visualization/generate_manuscript_figures.py)

**Calibration and heterogeneity**

figure_4() · A uses paired contrasts. B/C use reliability bins for NITRC and FineMI.

[paired_model_comparisons.csv](../data/aggregates/paired_model_comparisons.csv) · [reliability_curve_data.csv](../data/aggregates/reliability_curve_data.csv)

[generate_manuscript_figures.py](../src/visualization/generate_manuscript_figures.py)

| Panel | Measure and selection | Inputs | Plot or check |
| --- | --- | --- | --- |
| 4a | BAcc, macro AUC, NLL, Brier, ECE | [paired_model_comparisons.csv](../data/aggregates/paired_model_comparisons.csv) | [figure_4()](../src/visualization/generate_manuscript_figures.py#L401) |
| 4b | NITRC reliability bins | [reliability_curve_data.csv](../data/aggregates/reliability_curve_data.csv) | [figure_4()](../src/visualization/generate_manuscript_figures.py#L401) |
| 4c | FineMI reliability bins | [reliability_curve_data.csv](../data/aggregates/reliability_curve_data.csv) | [figure_4()](../src/visualization/generate_manuscript_figures.py#L401) |

## Figure S1

[Figure S1](../figures/manuscript/Figure_S1.png) · [Redraw](../figures/supplementary/Figure_S1_probability_quality_controls.png) · [Plot script](../src/visualization/generate_manuscript_figures.py)

**Probability quality**

figure_s2() · NLL, Brier and ECE versus timing and statistic controls.

[paired_model_comparisons.csv](../data/aggregates/paired_model_comparisons.csv)

[generate_manuscript_figures.py](../src/visualization/generate_manuscript_figures.py)

| Panel | Measure and selection | Inputs | Plot or check |
| --- | --- | --- | --- |
| S1a | NLL × timing/statistic controls | [paired_model_comparisons.csv](../data/aggregates/paired_model_comparisons.csv) | [figure_s2()](../src/visualization/generate_manuscript_figures.py#L543) |
| S1b | Brier × timing/statistic controls | [paired_model_comparisons.csv](../data/aggregates/paired_model_comparisons.csv) | [figure_s2()](../src/visualization/generate_manuscript_figures.py#L543) |
| S1c | ECE × timing/statistic controls | [paired_model_comparisons.csv](../data/aggregates/paired_model_comparisons.csv) | [figure_s2()](../src/visualization/generate_manuscript_figures.py#L543) |

## Figure S2

[Figure S2](../figures/manuscript/Figure_S2.png) · [Redraw](../figures/supplementary/Figure_S2_same_protocol_benchmarks.png) · [Plot script](../src/visualization/generate_manuscript_figures.py)

**Benchmark comparisons**

figure_s1() · Cohort-specific estimates and controls from the same protocol.

[model_bootstrap_intervals.csv](../data/aggregates/model_bootstrap_intervals.csv)

[generate_manuscript_figures.py](../src/visualization/generate_manuscript_figures.py)

| Panel | Measure and selection | Inputs | Plot or check |
| --- | --- | --- | --- |
| S2a | nitrc | [model_bootstrap_intervals.csv](../data/aggregates/model_bootstrap_intervals.csv) | [figure_s1()](../src/visualization/generate_manuscript_figures.py#L518) |
| S2b | hefmi_patient | [model_bootstrap_intervals.csv](../data/aggregates/model_bootstrap_intervals.csv) | [figure_s1()](../src/visualization/generate_manuscript_figures.py#L518) |
| S2c | fine_mi | [model_bootstrap_intervals.csv](../data/aggregates/model_bootstrap_intervals.csv) | [figure_s1()](../src/visualization/generate_manuscript_figures.py#L518) |
| S2d | shin_2017 | [model_bootstrap_intervals.csv](../data/aggregates/model_bootstrap_intervals.csv) | [figure_s1()](../src/visualization/generate_manuscript_figures.py#L518) |

## Figure S3

[Figure S3](../figures/manuscript/Figure_S3.png) · [Redraw](../figures/supplementary/Figure_S3_matched_control_overview.png) · [Plot script](../src/visualization/generate_manuscript_figures.py)

**Matched controls**

figure_s3() · Select mechanism contrasts for balanced accuracy.

[paired_model_comparisons.csv](../data/aggregates/paired_model_comparisons.csv)

[generate_manuscript_figures.py](../src/visualization/generate_manuscript_figures.py)

| Panel | Measure and selection | Inputs | Plot or check |
| --- | --- | --- | --- |
| S3a | Branch − event LR | [paired_model_comparisons.csv](../data/aggregates/paired_model_comparisons.csv) | [figure_s3()](../src/visualization/generate_manuscript_figures.py#L356) |
| S3b | AHEF − event LR | [paired_model_comparisons.csv](../data/aggregates/paired_model_comparisons.csv) | [figure_s3()](../src/visualization/generate_manuscript_figures.py#L356) |
| S3c | AHEF − timing control | [paired_model_comparisons.csv](../data/aggregates/paired_model_comparisons.csv) | [figure_s3()](../src/visualization/generate_manuscript_figures.py#L356) |
| S3d | AHEF − statistic control | [paired_model_comparisons.csv](../data/aggregates/paired_model_comparisons.csv) | [figure_s3()](../src/visualization/generate_manuscript_figures.py#L356) |
