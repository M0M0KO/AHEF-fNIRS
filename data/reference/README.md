# Derived results

[Original commands run in the prepared directory · 原工程命令在还原目录执行](../../docs/layout.md)

[English](../../README.md) · [中文](../../README.zh-CN.md) · [Methods](../../docs/methods.md) · [Figures and analyses](../../docs/results-map.md) · [Reproduction guide](../../docs/reproduction.md) · [Data sources](../../docs/data-availability.md) · [Downloads](../../DOWNLOADS.md)

These files contain deidentified predictions, evaluation metrics and analysis tables. The independent unit for cohort inference is the participant.

| Directory | Contents |
| --- | --- |
| [reported_results](reported_results) | Original patient and healthy-cohort predictions, nested outer predictions and original TCN metric tables |
| [analysis_outputs](../aggregates) | Original participant metrics, paired comparisons, cohort means and calibration tables |
| [patient_sensitivity](patient_sensitivity), [healthy_cohort_sensitivity](healthy_cohort_sensitivity) | Seed, mapping, representation and class-weight sensitivity outputs |
| [signal_definition_sensitivity](signal_definition_sensitivity) | HEFMI chromophore-definition sensitivity |
| [supplementary_analyses](supplementary_analyses) | Sensitivity summary tables |
| [nested_weight_sensitivity](nested_weight_sensitivity) | Selected weights and participant-level nested metrics |
| [hefmi_identity_validation](hefmi_identity_validation) | Epoch-to-participant mapping without acquisition timestamps |
| [antialias_sensitivity_20261129](antialias_sensitivity_20261129) | Filtered NITRC core, sensitivity, benchmark and TCN results |

## Prediction files

Prediction files named `probabilities.npz` or `predictions.npz` contain true labels, class order, deidentified participant/event identifiers and model probability arrays. Files use either `probabilities` or `<model>__probabilities` keys. Rows are events and columns follow the saved class order. The 222 prediction files do not contain raw fNIRS recordings.

The 90 `inner_standardizer.npz` and `outer_standardizer.npz` files store fold-specific normalization states for the filtered TCN. They are separate from the prediction files.

The original TCN is represented by participant/seed metric tables. All 45 filtered TCN probability files are included. Nested selection includes 35 outer probability files and their candidate-score/inner-split records; inner event probabilities were not saved.

## Rebuild

Run `python scripts/reproduce.py tables`, `figures`, `nested` or `antialias` with `--output-root outputs/reproduction`. See [reproduction.md](../../docs/reproduction.md) for complete commands.

Machine-specific locations in JSON and CSV metadata use relative paths. Prediction arrays, numerical scores, patient/event splits and model parameters are preserved. Output-file integrity references correspond to the exported metadata files.

Use the [figure and analysis index](../../docs/results-map.md) to locate each analysis and its script.
