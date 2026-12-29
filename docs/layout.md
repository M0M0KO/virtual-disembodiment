# virtual-disembodiment

[English](../README.md) · [中文](../README.zh-CN.md) · [Original commit](https://github.com/M0M0KO/virtual-disembodiment/tree/779ed4ac716284e31db61207ec712a049e342aba) · [Path map](../configs/paths.csv)

The organised layout keeps the original analysis code and data intact. The map binds each original path to its current file and expected original SHA-256. Small reverse edits restore the original documentation and packaging metadata. The reference commit identifies the layout before migration. Use any specific version cited in the manuscript for that version of the study.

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

整理版根目录提供五个统一命令。prepare 在全新目录还原整理前提交的所有跟踪文件，逐文件校验 SHA-256。按原工程 README 运行旧命令和测试，原始路径以还原目录为准。此处提交用于定位迁移基线。论文另有指定版本时，请优先使用论文指定版本。公开数据及代码的许可不变。
