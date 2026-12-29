# 图表与分析

[README](../README.zh-CN.md)

图 1–4 和补图 S1–S3 链接到作者原图。脚本可重绘七幅图。图 1 的研究设计和队列总数与原图一致，字体和间距可能不同。

<a id="figure-1"></a>

## 图 1

[图 1](../figures/manuscript/Figure_1.png) · [重绘预览](../figures/main/Figure_1_study_design.png) · [绘图脚本](../src/visualization/plot_study_design.py)

**研究设计**

研究设计由 plot_study_design.py 绘制，不读取评分。

[plot_study_design.py](../src/visualization/plot_study_design.py)

| 面板 | 指标与筛选 | 输入 | 绘图或核验入口 |
| --- | --- | --- | --- |
| 1a | 事件对齐 · Event-aligned HbO/HbR | — | [plot_study_design.py](../src/visualization/plot_study_design.py) |
| 1b | 事件统计与血流动力学分支 · Event statistics and haemodynamic branch | — | [plot_study_design.py](../src/visualization/plot_study_design.py) |
| 1c | 等权融合与对照 · Equal-weight fusion and controls | — | [plot_study_design.py](../src/visualization/plot_study_design.py) |
| 1d | 队列内留一被试 · Within-cohort leave-one-subject-out | — | [plot_study_design.py](../src/visualization/plot_study_design.py) |

<a id="figure-2"></a>

## 图 2

[图 2](../figures/manuscript/Figure_2.png) · [重绘预览](../figures/main/Figure_2_task_decomposition.png) · [绘图脚本](../src/visualization/plot_task_decomposition.py)

**任务分解**

静息与想象、左右手区分的 AUC。取融合及单分支相对时序对照的配对差。

[classwise_nitrc_decomposition.csv](../data/aggregates/classwise_nitrc_decomposition.csv)

[plot_task_decomposition.py](../src/visualization/plot_task_decomposition.py)

| 面板 | 指标与筛选 | 输入 | 绘图或核验入口 |
| --- | --- | --- | --- |
| 2a | 融合与时序打乱对照 · AHEF − timing-permuted fusion, NITRC | [classwise_nitrc_decomposition.csv](../data/aggregates/classwise_nitrc_decomposition.csv) | [plot_task_decomposition.py](../src/visualization/plot_task_decomposition.py) |
| 2b | 分支与时序打乱对照 · Haemodynamic branch − timing-permuted branch, NITRC | [classwise_nitrc_decomposition.csv](../data/aggregates/classwise_nitrc_decomposition.csv) | [plot_task_decomposition.py](../src/visualization/plot_task_decomposition.py) |

<a id="figure-3"></a>

## 图 3

[图 3](../figures/manuscript/Figure_3.png) · [重绘预览](../figures/main/Figure_3_patient_effects.png) · [绘图脚本](../src/visualization/generate_manuscript_figures.py)

**患者队列效应**

figure_3() · A/B 在 NITRC 和 HEFMI 内按参与者配对平衡准确率。C 按队列取 fixed_vs_event_lr。

[all_model_metrics.csv](../data/aggregates/all_model_metrics.csv) · [paired_model_comparisons.csv](../data/aggregates/paired_model_comparisons.csv)

[generate_manuscript_figures.py](../src/visualization/generate_manuscript_figures.py)

| 面板 | 指标与筛选 | 输入 | 绘图或核验入口 |
| --- | --- | --- | --- |
| 3a | 按被试配对平衡准确率 · NITRC paired balanced accuracy | [all_model_metrics.csv](../data/aggregates/all_model_metrics.csv) | [figure_3()](../src/visualization/generate_manuscript_figures.py#L288) |
| 3b | 患者配对平衡准确率 · HEFMI patient paired balanced accuracy | [all_model_metrics.csv](../data/aggregates/all_model_metrics.csv) | [figure_3()](../src/visualization/generate_manuscript_figures.py#L288) |
| 3c | 队列内配对差 · fixed_vs_event_lr × balanced_accuracy | [paired_model_comparisons.csv](../data/aggregates/paired_model_comparisons.csv) | [figure_3()](../src/visualization/generate_manuscript_figures.py#L288) |

<a id="figure-4"></a>

## 图 4

[图 4](../figures/manuscript/Figure_4.png) · [重绘预览](../figures/main/Figure_4_calibration_heterogeneity.png) · [绘图脚本](../src/visualization/generate_manuscript_figures.py)

**校准与异质性**

figure_4() · A 取配对对照。B/C 取 NITRC 和 FineMI 校准分箱。

[paired_model_comparisons.csv](../data/aggregates/paired_model_comparisons.csv) · [reliability_curve_data.csv](../data/aggregates/reliability_curve_data.csv)

[generate_manuscript_figures.py](../src/visualization/generate_manuscript_figures.py)

| 面板 | 指标与筛选 | 输入 | 绘图或核验入口 |
| --- | --- | --- | --- |
| 4a | 五项配对指标 · BAcc, macro AUC, NLL, Brier, ECE | [paired_model_comparisons.csv](../data/aggregates/paired_model_comparisons.csv) | [figure_4()](../src/visualization/generate_manuscript_figures.py#L401) |
| 4b | 可靠性分箱 · NITRC reliability bins | [reliability_curve_data.csv](../data/aggregates/reliability_curve_data.csv) | [figure_4()](../src/visualization/generate_manuscript_figures.py#L401) |
| 4c | 可靠性分箱 · FineMI reliability bins | [reliability_curve_data.csv](../data/aggregates/reliability_curve_data.csv) | [figure_4()](../src/visualization/generate_manuscript_figures.py#L401) |

<a id="figure-s1"></a>

## 图 S1

[图 S1](../figures/manuscript/Figure_S1.png) · [重绘预览](../figures/supplementary/Figure_S1_probability_quality_controls.png) · [绘图脚本](../src/visualization/generate_manuscript_figures.py)

**概率质量**

figure_s2() · 时序及统计对照下的 NLL、Brier 和 ECE。

[paired_model_comparisons.csv](../data/aggregates/paired_model_comparisons.csv)

[generate_manuscript_figures.py](../src/visualization/generate_manuscript_figures.py)

| 面板 | 指标与筛选 | 输入 | 绘图或核验入口 |
| --- | --- | --- | --- |
| S1a | 时序与统计对照 · NLL × timing/statistic controls | [paired_model_comparisons.csv](../data/aggregates/paired_model_comparisons.csv) | [figure_s2()](../src/visualization/generate_manuscript_figures.py#L543) |
| S1b | 时序与统计对照 · Brier × timing/statistic controls | [paired_model_comparisons.csv](../data/aggregates/paired_model_comparisons.csv) | [figure_s2()](../src/visualization/generate_manuscript_figures.py#L543) |
| S1c | 时序与统计对照 · ECE × timing/statistic controls | [paired_model_comparisons.csv](../data/aggregates/paired_model_comparisons.csv) | [figure_s2()](../src/visualization/generate_manuscript_figures.py#L543) |

<a id="figure-s2"></a>

## 图 S2

[图 S2](../figures/manuscript/Figure_S2.png) · [重绘预览](../figures/supplementary/Figure_S2_same_protocol_benchmarks.png) · [绘图脚本](../src/visualization/generate_manuscript_figures.py)

**基准比较**

figure_s1() · 按队列筛选同一协议的估计与对照。

[model_bootstrap_intervals.csv](../data/aggregates/model_bootstrap_intervals.csv)

[generate_manuscript_figures.py](../src/visualization/generate_manuscript_figures.py)

| 面板 | 指标与筛选 | 输入 | 绘图或核验入口 |
| --- | --- | --- | --- |
| S2a | 模型区间 · nitrc | [model_bootstrap_intervals.csv](../data/aggregates/model_bootstrap_intervals.csv) | [figure_s1()](../src/visualization/generate_manuscript_figures.py#L518) |
| S2b | 模型区间 · hefmi_patient | [model_bootstrap_intervals.csv](../data/aggregates/model_bootstrap_intervals.csv) | [figure_s1()](../src/visualization/generate_manuscript_figures.py#L518) |
| S2c | 模型区间 · fine_mi | [model_bootstrap_intervals.csv](../data/aggregates/model_bootstrap_intervals.csv) | [figure_s1()](../src/visualization/generate_manuscript_figures.py#L518) |
| S2d | 模型区间 · shin_2017 | [model_bootstrap_intervals.csv](../data/aggregates/model_bootstrap_intervals.csv) | [figure_s1()](../src/visualization/generate_manuscript_figures.py#L518) |

<a id="figure-s3"></a>

## 图 S3

[图 S3](../figures/manuscript/Figure_S3.png) · [重绘预览](../figures/supplementary/Figure_S3_matched_control_overview.png) · [绘图脚本](../src/visualization/generate_manuscript_figures.py)

**匹配对照**

figure_s3() · 筛选机制对照的平衡准确率。

[paired_model_comparisons.csv](../data/aggregates/paired_model_comparisons.csv)

[generate_manuscript_figures.py](../src/visualization/generate_manuscript_figures.py)

| 面板 | 指标与筛选 | 输入 | 绘图或核验入口 |
| --- | --- | --- | --- |
| S3a | 分支对事件回归 · Branch − event LR | [paired_model_comparisons.csv](../data/aggregates/paired_model_comparisons.csv) | [figure_s3()](../src/visualization/generate_manuscript_figures.py#L356) |
| S3b | 融合对事件回归 · AHEF − event LR | [paired_model_comparisons.csv](../data/aggregates/paired_model_comparisons.csv) | [figure_s3()](../src/visualization/generate_manuscript_figures.py#L356) |
| S3c | 时序对照 · AHEF − timing control | [paired_model_comparisons.csv](../data/aggregates/paired_model_comparisons.csv) | [figure_s3()](../src/visualization/generate_manuscript_figures.py#L356) |
| S3d | 统计匹配对照 · AHEF − statistic control | [paired_model_comparisons.csv](../data/aggregates/paired_model_comparisons.csv) | [figure_s3()](../src/visualization/generate_manuscript_figures.py#L356) |
