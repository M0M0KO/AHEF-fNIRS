# Downloads

[English](README.md) · [中文](README.zh-CN.md) · [Methods](docs/methods.md) · [Figures and analyses](docs/results-map.md) · [Reproduction guide](docs/reproduction.md) · [Data sources](docs/data-availability.md) · **Downloads**

## Releases · 发布版本

| Version · 版本 | Download · 下载 |
| --- | --- |
| [Latest release · 最新发布版 · v0.1.0](https://github.com/M0M0KO/AHEF-fNIRS/releases/tag/v0.1.0) | [Complete ZIP · 完整包](https://github.com/M0M0KO/AHEF-fNIRS/releases/download/v0.1.0/AHEF-fNIRS-v0.1.0.zip) · [SHA-256](https://github.com/M0M0KO/AHEF-fNIRS/releases/download/v0.1.0/SHA256SUMS.txt) |

For the latest updates, download [main](https://github.com/M0M0KO/AHEF-fNIRS/archive/refs/heads/main.zip). Follow the README in your download. To verify the v0.1.0 package, extract it and run `python -B run.py verify` from the repository root.

最新改动见 [main](https://github.com/M0M0KO/AHEF-fNIRS/archive/refs/heads/main.zip)。请按下载包内的 README 操作。校验 v0.1.0 完整包时，解压后在仓库根目录运行 `python -B run.py verify`。

[Data terms · 数据条款](data/LICENSE.md) · [Release history · 发布历史](https://github.com/M0M0KO/AHEF-fNIRS/releases)

## Resources · 相关材料

| Resource · 资料 | Contents · 内容 |
| --- | --- |
| [Data providers](docs/DATA_SOURCES.md) | 数据提供方 · [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md) |
| [Training workflow](docs/FULL_REPRODUCTION.md) | 训练流程 · [docs/FULL_REPRODUCTION.md](docs/FULL_REPRODUCTION.md) |
| [Environment](configs/environment/README.md) | 环境 · [environment/README.md](configs/environment/README.md) |
| [Derived results](data/reference/README.md) | 派生结果 · [results/README.md](data/reference/README.md) |
| [Nested weights](configs/provenance/README.md) | 嵌套权重 · [provenance/README.md](configs/provenance/README.md) |
| [Filter sensitivity](docs/nitrc-antialias-sensitivity.md) | 滤波敏感性 · [docs/nitrc-antialias-sensitivity.md](docs/nitrc-antialias-sensitivity.md) |

The [release check](scripts/check_release.py) uses Git to check tracked paths and exclusions. Use a Git checkout for that check. The ZIP contains the [saved results](data/reference/README.md) but no Git history or raw recordings.

[Fixed snapshots and offline commands](docs/replay.md#version-history) · [File inventory](MANIFEST.csv)
