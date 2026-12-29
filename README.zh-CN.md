# AHEF-fNIRS｜跨参与者 fNIRS 解码中的时间信息

[![Python](https://img.shields.io/badge/training%20Python-3.13.13-3776AB?style=flat)](configs/environment/README.md)
[![Release](https://img.shields.io/badge/release-v0.1.0-286090?style=flat)](https://github.com/M0M0KO/AHEF-fNIRS/releases/tag/v0.1.0)
[![Code license](https://img.shields.io/badge/code-MIT-22863a?style=flat)](LICENSE.md)
[![Data license](https://img.shields.io/badge/data-source%20terms-007973?style=flat)](data/LICENSE.md)
[![Repository size](https://img.shields.io/github/repo-size/M0M0KO/AHEF-fNIRS?style=flat)](https://github.com/M0M0KO/AHEF-fNIRS)
[![Stars](https://img.shields.io/github/stars/M0M0KO/AHEF-fNIRS?style=flat)](https://github.com/M0M0KO/AHEF-fNIRS/stargazers)
[![Forks](https://img.shields.io/github/forks/M0M0KO/AHEF-fNIRS?style=flat)](https://github.com/M0M0KO/AHEF-fNIRS/forks)

[English](README.md) · [主要发现](#主要发现) · [快速上手](#快速上手) · [图表与分析](#图表与分析) · [复现范围](#复现范围) · [数据获取](#数据获取)

**论文** · *Matched-control evaluation of within-event temporal feature assignment in cross-participant fNIRS motor-imagery decoding*

## 研究概述

只用其他人的数据训练模型，血流动力学响应的时间信息能帮助模型识别一个人想象的动作吗？

在 NITRC 卒中队列中，与打乱时序相比，保留每个事件内的特征时序**提高了平衡准确率（BAcc）**。在两个患者队列中，融合模型相对逻辑回归的优势仍不明确。

我们将对齐血流动力学证据融合（AHEF）与时序置换、统计量匹配两种对照比较。利用保存的三分类预测，我们分开检验模型能否区分静息和运动想象，以及能否判断想象的是左手还是右手。

四个公开资源构成五个队列，模型在各队列内分别拟合和评价。

## 主要发现

**怎样读图 3** · 在同一队列内比较各模型与相应的对照。患者分析中，每名参与者的权重相同。

![怎样读图 3](figures/manuscript/Figure_3.png)

**源数据** · [患者比较](data/aggregates/primary_patient_comparisons.csv) · [任务分解](data/aggregates/classwise_nitrc_decomposition.csv) · [敏感性分析](docs/nitrc-antialias-sensitivity.md)

| 研究问题 | 比较方法 | 主要发现与适用范围 |
| --- | --- | --- |
| 特征时序对解码有帮助吗？ | 在 NITRC 中，分别于滤波前后比较对齐和打乱时序的结果。 | NITRC 中，AHEF 比时序置换融合高 **+0.0196 BAcc**（Holm 校正 *P* = 0.0095）。抗混叠滤波后的差值为 **+0.0217**（*P* = 0.0046）。 |
| 不同判断任务中的差值有多大？ | 分开评价静息与运动想象检测、左右手识别。 | 事后分析中，任务检测的 AUC 差为 **+0.0271**，左右手识别为 **+0.0095**。研究未直接检验这两个差值是否不同。 |
| 融合模型是否优于逻辑回归？ | 在各患者队列内，用事件统计量拟合参照模型。 | 相对事件统计逻辑回归，NITRC 的平衡准确率差为 **+0.0125**（*P* = 0.0711），HEFMI-ICH 为 **−0.0200**（*P* = 0.3031），滤波后 NITRC 为 **+0.0119**（*P* = 0.1107）。主要比较未能确立总体优势。 |
| 准确率提高时，概率估计也更好吗？ | 在 FineMI 中，将准确率与概率评分及校准表现对照。 | FineMI 中，AHEF 的 BAcc 较高，但负对数似然、Brier 评分和期望校准误差较差。 |
| 滤波如何影响基准比较？ | 在 NITRC 中比较 AHEF 与时间卷积网络（TCN）。 | NITRC 中，AHEF 与 TCN 的 BAcc 差值在滤波前后分别为 **+0.0293**、**+0.0353**。同一组八项基准比较中，Holm 校正 *P* 分别为 **0.0403**、**0.0903**。 |

[研究详情与补充结果](docs/analysis-guide.zh-CN.md)

## 快速上手

### 环境与命令

在仓库根目录使用独立的 Python 环境安装依赖，校验文件并复算公开统计结果。

```bash
python -m pip install -r configs/requirements-replay.txt
python -B run.py verify
python -B run.py statistics
```

### 预期输出

重新评分 820 行预测，重建 13 张表。另有 86 行从已保存指标开始。统计和绘图命令会显示输出目录。 可另行[复算七张描述性表](docs/analysis-guide.zh-CN.md#预测分解复算)，在本地生成 578 行。

### 重绘论文图表

图 1–4 和补图 S1–S3 链接到作者原图。脚本可重绘七幅图。图 1 的研究设计和队列总数与原图一致，字体和间距可能不同。

```bash
python -B run.py figures
```

运行 `python -B run.py reproduce` 可依次完成以上三步。原始工作流程见[命令指南](docs/native-commands.zh-CN.md)。

## 图表与分析

| 图号 | 分析 | 源数据 | 代码 |
| --- | --- | --- | --- |
| [图 1](figures/manuscript/Figure_1.png) | 研究设计 | [面板数据](docs/panel-guide.zh-CN.md#figure-1) | [绘图脚本](src/visualization/plot_study_design.py) |
| [图 2](figures/manuscript/Figure_2.png) | 任务分解 | [面板数据](docs/panel-guide.zh-CN.md#figure-2) | [绘图脚本](src/visualization/plot_task_decomposition.py) |
| [图 3](figures/manuscript/Figure_3.png) | 患者队列效应 | [面板数据](docs/panel-guide.zh-CN.md#figure-3) | [绘图脚本](src/visualization/generate_manuscript_figures.py) |
| [图 4](figures/manuscript/Figure_4.png) | 校准与异质性 | [面板数据](docs/panel-guide.zh-CN.md#figure-4) | [绘图脚本](src/visualization/generate_manuscript_figures.py) |
| [图 S1](figures/manuscript/Figure_S1.png) | 概率质量 | [面板数据](docs/panel-guide.zh-CN.md#figure-s1) | [绘图脚本](src/visualization/generate_manuscript_figures.py) |
| [图 S2](figures/manuscript/Figure_S2.png) | 基准比较 | [面板数据](docs/panel-guide.zh-CN.md#figure-s2) | [绘图脚本](src/visualization/generate_manuscript_figures.py) |
| [图 S3](figures/manuscript/Figure_S3.png) | 匹配对照 | [面板数据](docs/panel-guide.zh-CN.md#figure-s3) | [绘图脚本](src/visualization/generate_manuscript_figures.py) |

## 复现范围

| 复现任务 | 已提供材料 | 额外条件 |
| --- | --- | --- |
| L1 · 重绘图表 | [面板表](data/aggregates) · [绘图代码](src/visualization) | 绘图环境 |
| L2 · 核对统计 | [820 行概率复算与 13 张表](docs/analysis-guide.zh-CN.md) | 86 行从已存指标开始 |
| L3 · 重跑实验 | [方法与输入要求](docs/reproduction.md) | 来源记录与原始划分 |

[详细方法、结果与局限](docs/analysis-guide.zh-CN.md)

[统计复算与输入要求](docs/replay.md)

## 仓库结构

| 路径 | 内容 |
| --- | --- |
| [run.py](run.py) | 校验、复算、绘图和还原原目录 |
| [configs](configs) | 配置、环境和路径对照 |
| [src](src) | 研究方法、统计与绘图实现 |
| [scripts](scripts) | 辅助工具与原生入口 |
| [data](data) | 已有公开输入与参考值 |
| [figures/manuscript](figures/manuscript) | 论文原图 |
| [figures](figures) | 已提供的图件或独立重绘预览 |
| [tests](tests) | 目录校验和原始测试 |
| [docs](docs) | 面板索引、方法与获取条件 |

[路径对照](configs/paths.csv) · [原命令运行说明](docs/layout.md)

## 数据获取

原始记录从 [DATA_SOURCES.md](docs/DATA_SOURCES.md) 列出的供方获取。本仓库不分发原始记录、检查点或论文文件。结果文件保留匹配事件和划分所需的去识别来源编号，HEFMI 映射中省略采集时间。

[最新发布版 · v0.1.0](https://github.com/M0M0KO/AHEF-fNIRS/releases/tag/v0.1.0) · [数据来源与条款](data/LICENSE.md) · [全部下载](DOWNLOADS.md)

## 引用

引用软件时，请按 [CITATION.cff](CITATION.cff) 注明作者（Jiatao Yan 等）和版本 [v0.1.0](https://github.com/M0M0KO/AHEF-fNIRS/releases/tag/v0.1.0)。如使用其他版本，请注明实际使用的[标签或提交号](docs/replay.md#version-history)。

首次发布 · 2026-12-28 UTC

## 许可

作者代码采用 [MIT 许可证](LICENSE.md)。数据和图表详见[使用条款](data/LICENSE.md)。第三方材料保留原许可。

## 联系与反馈

如有复现问题，请在 [Issue](https://github.com/M0M0KO/AHEF-fNIRS/issues) 中注明软件版本、运行命令、相关图号或分析及实际输出。请勿附上个人数据或受限材料。
