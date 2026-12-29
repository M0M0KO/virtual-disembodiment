# Downloads

[English](README.md) · [中文](README.zh-CN.md) · [Methods](docs/methods.md) · [Figures and analyses](README.md#figures-and-analyses) · [Reproduction guide](docs/reproduction.md) · [Data sources](docs/data-availability.md) · **Downloads**

## Releases · 发布版本

| Version · 版本 | Download · 下载 |
| --- | --- |
| [Earlier release · 早期版本 · v0.1.0](https://github.com/M0M0KO/virtual-disembodiment/releases/tag/v0.1.0) | [Source ZIP · 源码](https://github.com/M0M0KO/virtual-disembodiment/archive/refs/tags/v0.1.0.zip) |
| [Latest release · 最新发布版 · v0.1.1](https://github.com/M0M0KO/virtual-disembodiment/releases/tag/v0.1.1) | [Complete ZIP · 完整包](https://github.com/M0M0KO/virtual-disembodiment/releases/download/v0.1.1/virtual-disembodiment-v0.1.1.zip) · [SHA-256](https://github.com/M0M0KO/virtual-disembodiment/releases/download/v0.1.1/SHA256SUMS.txt) |

For the latest updates, download [main](https://github.com/M0M0KO/virtual-disembodiment/archive/refs/heads/main.zip). Follow the README in your download. To verify the v0.1.1 package, extract it and run `python -B run.py verify` from the repository root.

最新改动见 [main](https://github.com/M0M0KO/virtual-disembodiment/archive/refs/heads/main.zip)。请按下载包内的 README 操作。校验 v0.1.1 完整包时，解压后在仓库根目录运行 `python -B run.py verify`。

[Data terms · 数据条款](data/LICENSE.md) · [Release history · 发布历史](https://github.com/M0M0KO/virtual-disembodiment/releases)

Use the exact revision whose commands you are following. The original v0.1.0 archive lacks `examples.plot_contrasts`, `examples.check_forecast` and `virtual_disembodiment.development_summary`. In a newer checkout, confirm these modules exist before using this guide.

按对应版本的说明运行。原 v0.1.0 归档不含本次增加的重绘、预测示例和开发集统计模块。需要这些功能时，请使用包含相应文件的源码版本并记录具体提交。

## Resources · 相关材料

| Resource · 资料 | Contents · 内容 |
| --- | --- |
| [Source table](data/panels/eeg_subspace_effects.csv) | 源表 · [source_tables/eeg_subspace_effects.csv](data/panels/eeg_subspace_effects.csv) |
| [Examples](docs/layout.md) | 示例 · [examples](docs/layout.md) |
| [Methods](docs/methods.md) | 研究方法 · [docs/methods.md](docs/methods.md) |

The examples run on generated data. See [data access](docs/data-availability.md) for DOSE-I recordings and [reproduction](docs/reproduction.md) for the files needed to score trained models.

[Fixed snapshots and offline commands](docs/replay.md#version-history) · [File inventory](MANIFEST.csv)
