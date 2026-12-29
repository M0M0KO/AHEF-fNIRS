# 原工程命令

[README](../README.zh-CN.md)

先在仓库根目录运行 `python -B run.py prepare --out ../native`，然后进入 `../native`。下文旧命令中的根目录均指还原目录。需要外部输入或训练的命令不属于默认复算。

### 环境与命令

发布检查需要 Git 工作副本。请在 Python 环境中进入仓库根目录，运行以下命令。

```bash
python -m pip install -r requirements.txt
python scripts/check_release.py
python scripts/reproduce.py tables --output-root outputs/reproduction
python scripts/reproduce.py figures --output-root outputs/reproduction
```

### 预期输出

表格写入 `outputs/reproduction/analysis_outputs/` 和 `outputs/reproduction/supplementary_analyses/`，PDF 与 PNG 图件写入 `outputs/reproduction/figures/`。

运行软件测试及原始嵌套权重实现时，另装 PyTorch 和 pytest。

```bash
python -m pip install torch pytest
python -m pytest tests -q
python scripts/verify_nested_recovery.py
python scripts/reproduce.py nested --output-root outputs/reproduction
```

GPU 环境见 [environment/README.md](../configs/environment/README.md)。快速命令使用保存的结果。从原始记录开始训练的流程见 [FULL_REPRODUCTION.md](../docs/FULL_REPRODUCTION.md)。

### 重绘论文图表

图号链接独立重绘预览。命令核对清单，从可用预测重算指标，比对重建表并在新目录绘图，不启动训练。

```bash
python run.py reproduce
```

