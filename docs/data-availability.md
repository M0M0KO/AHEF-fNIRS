# Data sources and access

[English](../README.md) · [中文](../README.zh-CN.md) · [Methods](methods.md) · [Figures and analyses](results-map.md) · [Reproduction guide](reproduction.md) · **Data sources** · [Downloads](../DOWNLOADS.md)

We use four public resources to construct five cohorts. Raw recordings are obtained from their providers and are not redistributed in this repository.

| Cohort | Source | Participants | Events |
| --- | --- | ---: | ---: |
| NITRC stroke | <https://doi.org/10.25790/bml0cm.167> | 15 | 10,592 |
| HEFMI-ICH patient | <https://doi.org/10.6084/m9.figshare.28955456.v4> | 20 | 1,470 |
| HEFMI-ICH healthy | Same HEFMI resource | 17 | 1,500 |
| FineMI | <https://doi.org/10.6084/m9.figshare.24123303> | 18 | 5,760 |
| Shin 2017A | <https://doi.org/10.82901/nemar.nm000267> | 29 | 1,740 |

The original Shin NIRS archive and expected local directories are listed in [DATA_SOURCES.md](DATA_SOURCES.md).

## Released derived files

[results](../data) contains deidentified event labels and model probabilities, participant metrics, comparison tables and the HEFMI epoch-to-participant mapping. Identifiers such as `Subject1` and `HEFMI-P01` refer to source-data pseudonyms, not names or hospital identifiers. HEFMI acquisition timestamps are omitted; source file names, participant grouping and session order support event reconstruction.

Prediction arrays and numerical results are preserved. Machine-specific cache, output and checkpoint locations in exported metadata use relative paths. Metadata integrity references follow the exported files.

## Local data

Place provider recordings in `data/raw/` and generated event caches in `data/processed/`; both directories are ignored by Git. New run outputs belong in `outputs/`. Source recordings, checkpoints, credentials and manuscript files are excluded from the released tree.

## Terms

The MIT license applies to the software. Access to and reuse of third-party recordings and source materials follow each provider's terms. Dataset citations remain separate from the software citation.
