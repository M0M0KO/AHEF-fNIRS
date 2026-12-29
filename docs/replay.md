# AHEF-fNIRS

[English](../README.md) · [中文](../README.zh-CN.md) · [Panel guide](panel-guide.md) · [面板索引](panel-guide.zh-CN.md)

## Offline reproduction

Use Python 3.12 in a separate environment at the repository root. Choose a fresh output directory.

```bash
python -m pip install -r configs/requirements-replay.txt
python -B run.py verify
python -B run.py statistics
python -B run.py figures
```

[run.py](../run.py) prints the output directory. Use `python -B run.py reproduce --out outputs/check` for the combined check and `python -B run.py prepare` to restore the portable native layout in a separate directory. See the [path guide](layout.md). The [manifest](../MANIFEST.csv) records byte counts and SHA-256 for tracked files except itself. Use the original bytes from the commit ZIP. Verification covers listed files. Each standalone analysis checks its own dependencies.

在仓库根目录使用独立环境。verify 校验清单，statistics 核查统计，figures 绘图，reproduce 合并执行，prepare 还原完整原生目录。输出目录须为新目录。单独复算与绘图不要求说明文件保持原样。

## Evidence

Rescore 820 prediction rows on seven metrics. Another 86 have summaries only. Rebuild 13 tables (absolute tolerance 1e−9) and render Figures 1–4 and S1–S3 at preview resolution.

从预测概率重算 820 行的七项指标，另 86 行仅有汇总。复算 13 张分析表，绝对容差 1e−9，生成图 1–4 和 S1–S3 的预览。

## Data reuse

Check [each provider](data-availability.md) for the terms governing recordings and reuse. No blanket data licence is asserted for predictions or participant summaries.

各来源分别适用各自条款。预测与被试汇总未另行统一授权。

## Version history

[v0.1.0](https://github.com/M0M0KO/AHEF-fNIRS/releases/tag/v0.1.0) · [Downloads](../DOWNLOADS.md)

The release numbers were consolidated. For earlier downloads, identify the exact commit and SHA-256 in the release notes.

版本号已整理。核对早期下载包时，请按发布说明中的提交号和 SHA-256 区分。
