# AHEF：跨参与者 fNIRS 解码中的时间信息

[![Python](https://img.shields.io/badge/training%20Python-3.13.13-3776AB?style=flat)](environment/README.md)
[![License](https://img.shields.io/badge/license-MIT-22863a?style=flat)](LICENSE.md)
[![Repository size](https://img.shields.io/github/repo-size/M0M0KO/AHEF-fNIRS?style=flat)](https://github.com/M0M0KO/AHEF-fNIRS)
[![Stars](https://img.shields.io/github/stars/M0M0KO/AHEF-fNIRS?style=flat)](https://github.com/M0M0KO/AHEF-fNIRS/stargazers)
[![Forks](https://img.shields.io/github/forks/M0M0KO/AHEF-fNIRS?style=flat)](https://github.com/M0M0KO/AHEF-fNIRS/forks)

[English](README.md) · [复现](docs/reproduction.md) · [方法](docs/methods.md) · [结果](docs/results-map.md) · [数据](docs/data-availability.md)

本仓库提供以下文稿的配套代码和材料。

**Matched-control evaluation of within-event temporal feature assignment in cross-participant fNIRS motor-imagery decoding**

[Jiatao Yan, Xinyu Gao, Yulin Li, Qikai Hu, Yueyue Guo, Keying Zhu](CITATION.cff)

## 研究概述

我们在未参与模型拟合的受试者上检验血流动力学特征的时间安排对运动想象解码的作用。在 NITRC 数据中，保留时序比打乱时序获得了更高的平衡准确率。

我们将对齐血流动力学证据融合（AHEF）与时序置换、统计匹配两种对照比较，再用保存的三分类预测分别评价静息与想象检测、左右手识别。

四个公开资源构成五个队列，模型在各队列内分别拟合和评价。

| 队列 | 参与者 | 任务事件 |
| --- | ---: | ---: |
| NITRC 卒中 | 15 名患者 | 10,592 |
| HEFMI-ICH 患者 | 20 名患者 | 1,470 |
| HEFMI-ICH 健康 | 17 名健康参与者 | 1,500 |
| FineMI | 18 名健康参与者 | 5,760 |
| Shin 2017A | 29 名健康参与者 | 1,740 |
| 合计 | 99 名参与者 | 21,062 |

## 主要发现

- NITRC 中，AHEF 比时序置换融合高 **+0.0196 BAcc**（Holm 校正 *p* = 0.0095）；抗混叠滤波后的差值为 **+0.0217**（*p* = 0.0046）。
- 同一比较的事后 AUC 差值为：任务检测 **+0.0271**，左右手识别 **+0.0095**。两者是各自的点估计，未进行跨决策差异检验。
- 主要患者比较没有确立 AHEF 相对事件统计逻辑回归（event LR）的总体 BAcc 优势：NITRC 为 **+0.0125**（*p* = 0.0711），HEFMI-ICH 为 **−0.0200**（*p* = 0.3031）；滤波后 NITRC 为 **+0.0119**（*p* = 0.1107）。
- FineMI 中，AHEF 的 BAcc 较高，但负对数似然、Brier 评分和期望校准误差较差。
- NITRC 中，AHEF 与 TCN 的 BAcc 差值在滤波前后分别为 **+0.0293**、**+0.0353**；采用相同的八项 benchmark 比较家族，Holm 校正 *p* 分别为 **0.0403**、**0.0903**。

队列汇总中每名参与者权重相同，原流程与滤波后的结果分别保存。

## 快速上手

### 环境与命令

在 Python 环境中，从仓库根目录运行：

```bash
python -m pip install -r requirements.txt
python scripts/check_release.py
python scripts/reproduce.py tables --output-root outputs/reproduction
python scripts/reproduce.py figures --output-root outputs/reproduction
```

### 预期输出

表格写入 `outputs/reproduction/analysis_outputs/` 和 `outputs/reproduction/supplementary_analyses/`，PDF 与 PNG 图件写入 `outputs/reproduction/figures/`。

运行软件测试及原始嵌套权重实现时，另装 PyTorch 和 pytest：

```bash
python -m pip install torch pytest
python -m pytest tests -q
python scripts/verify_nested_recovery.py
python scripts/reproduce.py nested --output-root outputs/reproduction
```

GPU 环境见 [environment/README.md](environment/README.md)。快速命令使用保存的结果；从原始记录开始训练的流程见 [FULL_REPRODUCTION.md](docs/FULL_REPRODUCTION.md)。

## 图表与分析

[分析指南](docs/results-map.md) · 快速上手使用已有预测。

| 图号或分析 | 图件、代码或方法 | 来源 |
| --- | --- | --- |
| AHEF | [generate_manuscript_figures.py](scripts/manuscript/generate_manuscript_figures.py) | [README.md](results/README.md) |
| S14–S15 | [classwise_nitrc_decomposition.py](scripts/manuscript/classwise_nitrc_decomposition.py) | [classwise_nitrc_decomposition.csv](results/analysis_outputs/classwise_nitrc_decomposition.csv) |

## 复现范围

| 路径 | 输入 | 输出 |
| --- | --- | --- |
| 保存的预测 | 去识别的标签、概率和参与者指标 | 指标、配对比较、表格及图件 |
| 原始数据到模型 | 供方记录、固定设置和参与者划分 | 事件缓存、LOSO 预测、匹配对照及 benchmark |
| 嵌套权重 | 独立保存的嵌套实现与外层预测 | 35 个外层折、590 条内层划分及 140 行参与者–模型指标的核对 |
| 抗混叠敏感性 | 独立保存的 NITRC 滤波结果 | 核心、映射、TCN 及完整 benchmark 比较 |

嵌套分析未保留内层逐事件概率，重建这些概率需要运行内层拟合。原始 TCN 提供参与者级和 seed 级指标，未包含原始逐事件概率；滤波后的 TCN 提供全部 45 次拟合的预测。

## 仓库结构

| 路径 | 内容 |
| --- | --- |
| `src/` | 事件构建、特征变换、模型和评价 |
| `scripts/` | 训练、评分、表格及绘图入口 |
| `configs/`、`data/splits/` | 固定设置及去识别的参与者、事件划分 |
| `results/` | 预测、参与者指标及数值源表 |
| `provenance/original_nested_runtime/` | 独立的嵌套权重实现 |
| `docs/` | 方法、数据获取及复现说明 |
| `tests/` | 软件测试 |
| `environment/` | 参考训练环境 |

## 数据获取

原始记录从 [DATA_SOURCES.md](docs/DATA_SOURCES.md) 列出的供方获取。本仓库不分发原始记录、检查点或论文文件。结果文件保留匹配事件和划分所需的去识别来源编号，HEFMI 映射中省略采集时间。

预测文件结构及结果目录见 [results/README.md](results/README.md)。

## 引用

Jiatao Yan、Xinyu Gao、Yulin Li、Qikai Hu、Yueyue Guo、Keying Zhu。*Matched-control evaluation of within-event temporal feature assignment in cross-participant fNIRS motor-imagery decoding*。配套论文。

仓库：<https://github.com/M0M0KO/AHEF-fNIRS>。软件信息：[CITATION.cff](CITATION.cff)。

## 许可

代码采用 [MIT 许可证](LICENSE.md)。第三方记录及来源材料遵循各供方条款；软件许可证不授予对这些数据集的权利。

## 联系与反馈

如有代码或复现问题，请在 [Issues](https://github.com/M0M0KO/AHEF-fNIRS/issues) 中附上所用版本和运行命令。
