# Methods

[English](../README.md) · [中文](../README.zh-CN.md) · **Methods** · [Figures and analyses](results-map.md) · [Reproduction guide](reproduction.md) · [Data sources](data-availability.md) · [Downloads](../DOWNLOADS.md)

The [results map](results-map.md) connects the comparisons below to the saved estimates and analysis scripts.

## Event construction

NITRC uses contiguous task-label onsets. Each event has a preceding baseline from label-0 frames in [-2, 0) s, requiring at least 0.75 s, and a [0, 15) s response. HEFMI uses the epoch onset convention of 12 s; its preceding two-second median baseline includes the directional cue. HbR is reconstructed as HbT minus HbO because both exported `doxy` and `toxy` contain HbT.

FineMI and Shin use their cohort-specific triggers and rejection rules. Intensity is converted to HbO/HbR and filtered with the study's 0.01–0.1 Hz Butterworth band-pass. Shin is sampled at 10 Hz. NITRC and HEFMI responses are interpolated to 30 samples at 2 Hz; FineMI and Shin retain their native grids. Event construction is implemented in [src/data](../src/data) and the cache builders in [scripts/data](../scripts/data).

## Two feature views

With C channels, the event-statistics branch has 12C features: six summaries for each channel and chromophore. Endpoint slope is `(last - first) / (T - 1)`, a change per sample.

The hemodynamic branch independently computes HRF projections at delays 0, 2 and 4 s and means in five intervals, 0–3, 3–6, 6–9, 9–12 and 12–15 s. The three HRF and five FIR blocks are computed from the same baseline-corrected response; neither depends on the other. Spatial stabilization retains channel contrasts, a spatial mean and log scale for each block/chromophore, yielding 16(C+2) features.

Spatial stabilization medians, clipping percentiles and standardization parameters are fitted to outer-training events. Held-out events use those fitted transforms. Event LR and the hemodynamic SGD classifier are fitted separately; SGD uses parameter averaging and balanced class weights. Their probabilities are fused at fixed weights 0.5/0.5.

## Controls and benchmarks

The timing control permutes HRF and FIR blocks separately within each event, sharing each mapping across channels and chromophores, before stabilization and scaling. Different events can receive the same mapping. Raw response samples are unchanged.

Statistic-matched fusion averages event LR and an SGD classifier fitted to event statistics. SVM, random forest and feature MLP use concatenated transformed views with 28C+32 features. TCN uses event sequences with seeds 2024, 2025 and 2026. All records from the held-out participant are excluded from fitting.

## Evaluation

Metrics are computed within participant and then averaged with equal participant weight. TCN seed metrics are averaged within participant before inference. BAcc evaluates classification; NLL and Brier evaluate probability prediction quality, and ECE evaluates calibration.

Four comparison families cover primary patient effects, within-cohort method comparisons, benchmarks and nested weights. Patient benchmark families contain eight comparisons per cohort and metric. The AHEF–event LR primary conclusion uses the two-patient-cohort family. Full definitions are in [generate_manuscript_tables.py](../src/statistics_impl/generate_manuscript_tables.py) and [statistical_analysis.py](../src/statistics_impl/statistical_analysis.py).

NITRC post-hoc scores use `p(rest)` for rest-versus-imagery and `p(right) / (p(left) + p(right))` for hand discrimination. The hand score is 0.5 when its denominator is at most 1e-12. No binary model is fitted.

## Signal provenance and sensitivity

The 237 NITRC concentration recordings match pointwise conversion of the corresponding released intensities, with a maximum relative residual of 5.46253588753616e-12. The source's plotting and online-classification filters serve different processing paths; acquisition-device filtering is unreported. HEFMI's source export applies a 0.01–0.1 Hz band-pass.

The NITRC anti-alias sensitivity adds a continuous-record zero-phase low-pass before event extraction. Its specifications and comparisons are in [nitrc-antialias-sensitivity.md](nitrc-antialias-sensitivity.md).
