# Public data sources

[English](../README.md) · [中文](../README.zh-CN.md) · [Methods](methods.md) · [Figures and analyses](results-map.md) · [Reproduction guide](reproduction.md) · [Data sources](data-availability.md) · [Downloads](../DOWNLOADS.md)

For the cohort definitions and reuse terms, see [data access](data-availability.md). For data placement, see the [full workflow](FULL_REPRODUCTION.md).

The repository does not redistribute raw recordings.

| Cohort | Persistent source | Expected local location |
| --- | --- | --- |
| NITRC stroke | <https://doi.org/10.25790/bml0cm.167> | `data/raw/nitrc_stroke_nirs/` |
| HEFMI-ICH | <https://doi.org/10.6084/m9.figshare.28955456.v4> | `data/raw/hefmi_ich/` |
| FineMI | <https://doi.org/10.6084/m9.figshare.24123303> | `data/raw/fine_mi_fjmi/` |
| Shin 2017A | <https://doi.org/10.82901/nemar.nm000267> | `data/raw/shin_2017_experiment_a/` |

The Shin 2017A NIRS files used in the study were obtained from the original
release at <https://doc.ml.tu-berlin.de/hBCI/NIRS/NIRS_01-29.zip>.

Keep the participant and session file names supplied by each repository. The
event manifests use those identifiers to recover cohort membership and to
separate each held-out participant from the training fold.
