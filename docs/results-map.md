# Figures and analyses

[English](../README.md) · [中文](../README.zh-CN.md) · [Reproduction](../docs/reproduction.md) · [Data](../docs/data-availability.md)

| Analysis | Included results | Entry point |
| --- | --- | --- |
| Cohorts and primary comparisons | `results/analysis_outputs/` | `scripts/manuscript/generate_manuscript_tables.py` |
| Patient AHEF and controls | `results/reported_results/patient_ahef_loso_runs/` | `scripts/manuscript/run_ahef_loso.py` |
| FineMI and Shin healthy cohorts | `results/reported_results/all_cohort_loso_runs/` | `scripts/ahef/run_mechanism_controls.py` |
| HEFMI healthy sensitivity cohort | `results/healthy_cohort_sensitivity/` | `scripts/ahef/run_sensitivity_analyses.py` |
| Original three-seed TCN metrics | `results/reported_results/multiscale_tcn_patient_loso/` | `scripts/tcn/run_multiscale_tcn_loso.py` |
| Mapping, seed, representation and class weights | `results/patient_sensitivity/`, `results/supplementary_analyses/` | `scripts/ahef/run_sensitivity_analyses.py` |
| Task detection and hand discrimination (Tables S14/S15) | `results/analysis_outputs/classwise_nitrc_decomposition.csv`, saved NITRC probabilities | `scripts/manuscript/classwise_nitrc_decomposition.py` |
| Nested fusion weights | `results/reported_results/nested_weight_runs/`, `results/nested_weight_sensitivity/` | `scripts/verify_nested_recovery.py`, isolated nested runtime |
| No-feature prior | `results/analysis_outputs/outer_training_prior_*.csv` | `scripts/manuscript/summarize_outer_training_prior.py` |
| Main Figures 1-4 and Supplementary Figures S1-S3 | Rebuilt analysis tables | `scripts/manuscript/generate_manuscript_figures.py`, `plot_study_design.py`, `plot_task_decomposition.py` |
| NITRC anti-alias comparisons | `results/antialias_sensitivity_20261129/` | `scripts/reproduce.py antialias` |

The design schematic is illustrative. Numerical figures use the retained result tables. Reproduction commands and expected outputs are in [reproduction.md](reproduction.md).
