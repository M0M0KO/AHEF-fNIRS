# 研究详情与补充结果

[README](../README.zh-CN.md) · [面板数据](panel-guide.zh-CN.md) · [运行命令](native-commands.zh-CN.md)

图 1–4 和补图 S1–S3 链接到作者原图。脚本可重绘七幅图。图 1 的研究设计和队列总数与原图一致，字体和间距可能不同。

| 队列 | 参与者 | 任务事件 |
| --- | ---: | ---: |
| NITRC 卒中 | 15 名患者 | 10,592 |
| HEFMI-ICH 患者 | 20 名患者 | 1,470 |
| HEFMI-ICH 健康 | 17 名健康参与者 | 1,500 |
| FineMI | 18 名健康参与者 | 5,760 |
| Shin 2017A | 29 名健康参与者 | 1,740 |
| 合计 | 99 名参与者 | 21,062 |

[原流程](../data/aggregates)和[滤波后](../data/reference/antialias_sensitivity_20261129)的结果分别保存。

## 分析细节

设计示意图说明研究流程，定量图表使用保存的分析表。

| 图表或分析 | 怎样比较 | 代码与依据 |
| --- | --- | --- |
| 图 1–4 和图 S1–S3 | 查阅研究设计和定量图表 | [generate_manuscript_figures.py](../src/visualization/generate_manuscript_figures.py) · [results/README.md](../data/reference/README.md) |
| 患者队列 | 比较 AHEF 与匹配对照 | [generate_manuscript_tables.py](../src/statistics_impl/generate_manuscript_tables.py) · [primary_patient_comparisons.csv](../data/aggregates/primary_patient_comparisons.csv) |
| 表 S14–S15 | 区分任务检测和左右手识别 | [classwise_nitrc_decomposition.py](../scripts/manuscript/classwise_nitrc_decomposition.py) · [classwise_nitrc_decomposition.csv](../data/aggregates/classwise_nitrc_decomposition.csv) |
| 敏感性分析 | 核对滤波的影响 | [nitrc-antialias-sensitivity.md](../docs/nitrc-antialias-sensitivity.md) · [antialias_sensitivity_20261129](../data/reference/antialias_sensitivity_20261129) |

## 依据与限制

| 分析 | 输入 | 输出 |
| --- | --- | --- |
| 保存的预测 | 去识别的标签、概率和参与者指标 | 指标、配对比较、表格及图件 |
| 原始数据到模型 | 供方记录、固定设置和参与者划分 | 事件缓存、LOSO 预测、匹配对照及 benchmark |
| 嵌套权重 | 独立保存的嵌套实现与外层预测 | 35 个外层折、590 条内层划分及 140 行参与者–模型指标的核对 |
| 抗混叠敏感性 | 独立保存的 NITRC 滤波结果 | 核心、映射、TCN 及完整 benchmark 比较 |

嵌套分析未保留内层逐事件概率，重建这些概率需要运行内层拟合。原始 TCN 提供参与者级和 seed 级指标，未包含原始逐事件概率。滤波后的 TCN 提供全部 45 次拟合的预测。

[研究方法](../docs/methods.md) · [图表与分析](../docs/results-map.md) · [复现说明](../docs/reproduction.md) · [数据来源](../docs/data-availability.md) · [下载](../DOWNLOADS.md)

## 来源、引用与许可

预测格式见[结果说明](../data/reference/README.md)。[文件清单](https://github.com/M0M0KO/AHEF-fNIRS/blob/f8a055bafcb6349176d274b367b6310ff2c36d0e/docs/release-manifest.json)记录了[初始快照](https://github.com/M0M0KO/AHEF-fNIRS/tree/f8a055bafcb6349176d274b367b6310ff2c36d0e)。

Jiatao Yan、Xinyu Gao、Yulin Li、Qikai Hu、Yueyue Guo、Keying Zhu。*Matched-control evaluation of within-event temporal feature assignment in cross-participant fNIRS motor-imagery decoding*。

[衍生数据与第三方材料的适用条款](../data/LICENSE.md)

代码采用 [MIT 许可证](../LICENSE.md)。第三方记录及来源材料遵循各供方条款。软件许可证不授予对这些数据集的权利。

## 预测分解复算

在仓库根目录运行[复算脚本](../scripts/descriptive_checks.py)。脚本读取现有公开预测和评分，独立于 13 张主分析表。请使用包含该脚本的版本，v0.1.0 压缩包尚未包含此入口。

~~~bash
python -B scripts/descriptive_checks.py --out outputs/descriptive
~~~

请使用新目录。七张 CSV 共 578 行，其中六张含来源化名或个体测量值。请将生成的文件留在本地，遵守[各来源条款](data-availability.md)。

| 输入与比较 | 输出 | 行数 |
| --- | --- | ---: |
| [NITRC 预测](../data/reference/reported_results/patient_ahef_loso_runs/nitrc_stroke_nirs)，15 人、四组配对比较 | 任务检测与手别判别的 AUC 差 | 60 |
| [TCN 评分](../data/reference/antialias_sensitivity_20261129/tcn_comparison)，原始与滤波两种处理 | 个体符号秩及汇总 | 30 + 2 |
| [FineMI 预测](../data/reference/reported_results/all_cohort_loso_runs/fine_mi)，18 人、两个模型 | 概率指标、按同一事件的预测对错分组 | 36 + 72 |
| 同一批 FineMI 预测 | 配对贡献、按人和模型计算的十个置信度分箱 | 18 + 360 |

复算沿用原预测检查及筛选方法。任务检测采用静息标签和静息概率，手别判别限定在运动想象事件中，以双手概率之和归一化右手概率。TCN 先在每人内平均三个种子。脚本从[原始评分](../data/aggregates/all_model_metrics.csv)和[滤波评分](../data/reference/antialias_sensitivity_20261129/benchmark_comparison/participant_metrics.csv)分别重算每组八项 Pratt 双侧符号秩检验及 Holm 校正，与原表核对后仅导出两项 AHEF 与 TCN 的比较。

FineMI 分组贡献以每人全部 320 个事件为分母。空箱均值为空，对校准误差的贡献为零。每人对总体均值差的贡献为配对差除以 18。这些检查只描述已保存的预测，没有重新训练模型，也没有检验两项 AUC 效应之间的差异。
