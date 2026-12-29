# AHEF-fNIRS

[English](../README.md) · [中文](../README.zh-CN.md) · [Frozen release](https://github.com/M0M0KO/AHEF-fNIRS/tree/v0.1.0) · [Path map](../configs/paths.csv)

The path map binds the prepared layout to the current files and checksums. The public copy uses relative quality-control paths and neutral descriptions of the nested analysis. The protocol digests identify this portable copy. Frozen results retain their historical identifiers and cache requirements. For the exact earlier file set, run the preparation command from the frozen release. The additional descriptive analysis runs directly from the current checkout.

```bash
python -m pip install -r configs/requirements-replay.txt
python -B run.py verify
python -B run.py statistics
python -B run.py figures
python -B run.py reproduce --out ../results-check
python -B run.py prepare --out ../native
cd ../native
python -B run.py verify
```

Choose new folders for each run. Run historical scripts, package-specific tests and examples from the prepared directory using their original paths and environments. Its README records the original commands. The five actions at the organised root restore dependencies automatically. The native checkout contains tracked files only, without Git metadata, private inputs or downloaded model weights.

在当前版本运行 prepare，可在新目录中恢复原生布局并校验文件。公开副本采用相对质控路径和中性说明，协议摘要随之更新。历史结果沿用原标识和缓存要求。如需旧版逐字节文件，请从上方冻结版本运行 prepare。新增的描述性复算直接在当前版本根目录运行。
