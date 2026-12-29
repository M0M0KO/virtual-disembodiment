# Virtual Disembodiment｜虚拟去具身化

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat)](#快速上手)
[![Release](https://img.shields.io/badge/release-v0.1.1-286090?style=flat)](https://github.com/M0M0KO/virtual-disembodiment/releases/tag/v0.1.1)
[![Code license](https://img.shields.io/badge/code-MIT-22863a?style=flat)](LICENSE)
[![Data license](https://img.shields.io/badge/data-source%20terms-007973?style=flat)](data/LICENSE.md)
[![Repository size](https://img.shields.io/github/repo-size/M0M0KO/virtual-disembodiment?style=flat)](https://github.com/M0M0KO/virtual-disembodiment)
[![Stars](https://img.shields.io/github/stars/M0M0KO/virtual-disembodiment?style=flat)](https://github.com/M0M0KO/virtual-disembodiment/stargazers)
[![Forks](https://img.shields.io/github/forks/M0M0KO/virtual-disembodiment?style=flat)](https://github.com/M0M0KO/virtual-disembodiment/forks)

[English](README.md) · [主要发现](#主要发现) · [快速上手](#快速上手) · [图表与分析](#图表与分析) · [复现范围](#复现范围) · [数据获取](#数据获取)

**论文** · *Decodable physiological information and predictive dependence in a brain–body model of propofol sedation*

## 研究概述

独立解码器能从模型的内部状态读出近期脑电活动。模型预测一秒后的脑电时，会用到这些信息吗？

我们分析了丙泊酚镇静期间的脑电和外周生理信号。削弱携带脑电信息的方向后，**近期脑电更难解码**，一秒后脑电预测误差的变化仍不确定。

我们考察了给定给药情景下，外周生理输入如何影响内部表征、脑电可读性和未来脑电预测。在一组参与者上拟合读出器，再用另一组参与者的数据评价。

## 主要发现

**怎样读图 2** · 读出误差衡量近期脑电能否从模型状态中还原，预测误差衡量模型对未来脑电的预测质量。两者都是越低越好。

![怎样读图 2](figures/main/Figure_2.png)

**源数据** · [脑电子空间干预](data/panels/eeg_subspace_effects.csv) · [身体输入 · 七项汇总对照与重绘](docs/reproduction.md#body-input-contrasts) · [干预代码](scripts/dev_eeg_subspace.py)

| 研究问题 | 比较方法 | 主要发现与适用范围 |
| --- | --- | --- |
| 身体输入是否改变内部表征？ | 分别评价慢变外周信号的可读性和预测表现。 | 真实身体输入提高了慢身体信号的线性可读性。原未来 EEG 预测比较未达到预设的 5% 改善门槛。 |
| 重新拟合读出器能恢复对近期脑电的读取吗？ | 改变历史输入通路后，比较固定读出器与重新拟合的同容量读出器。 | 重新拟合同容量读出器后，定向干预条件下当前 EEG 的诊断 MAE 相对固定读出器平均下降 **12.59%**，95% 区间为 **10.82%–14.42%**，主要评价范围为 **16 名参与者**。 |
| 预测是否依赖同一组方向？ | 让随机干预与定向干预的秩和位移范数相匹配。 | 减弱四个由校准数据确定的 EEG 可读方向后，相对秩和位移范数匹配的随机对照，当前 EEG 读出 MAE 增加 **0.07635**。对应的 1 秒预测 CRPS 差为 **+0.00000349**，95% 区间为 **−0.00001698 至 +0.00002374**。 |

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

复算 7 个组间条件差值、45 个预测对比和 4 个重拟合效应。Holm 使用已保存的 P 值，配对重采样需要逐人记录。统计和绘图命令会显示输出目录。

### 重绘论文图表

图 1–6 展示作者原图。独立脚本重绘汇总结果，个体轨迹需要授权输入。

```bash
python -B run.py figures
```

运行 `python -B run.py reproduce` 可依次完成以上三步。原始工作流程见[命令指南](docs/native-commands.zh-CN.md)。

## 图表与分析

| 图号 | 分析 | 源数据 | 代码 |
| --- | --- | --- | --- |
| [图 1](figures/main/Figure_1.png) | 计算框架 | [面板数据](docs/panel-guide.zh-CN.md#figure-1) | [绘图脚本](src/visualization/overview.py) |
| [图 2](figures/main/Figure_2.png) | 读出与预测误差 | [面板数据](docs/panel-guide.zh-CN.md#figure-2) | [绘图脚本](src/visualization/plot_body.py) |
| [图 3](figures/main/Figure_3.png) | 读出相对误差 | [面板数据](docs/panel-guide.zh-CN.md#figure-3) | 仅原图 |
| [图 4](figures/main/Figure_4.png) | 条件匹配重拟合 | [面板数据](docs/panel-guide.zh-CN.md#figure-4) | [绘图脚本](src/visualization/refits.py) |
| [图 5](figures/main/Figure_5.png) | 敏感性与校准 | [面板数据](docs/panel-guide.zh-CN.md#figure-5) | [绘图脚本](src/visualization/refits.py) |
| [图 6](figures/main/Figure_6.png) | 状态衰减 | [面板数据](docs/panel-guide.zh-CN.md#figure-6) | [绘图脚本](src/visualization/plot_contrasts.py) |

[代码来源和配对统计](docs/recovery.md) · 运行 python -B scripts/check_recovery.py 核对图 4 的平均交互效应。

## 复现范围

| 复现任务 | 已提供材料 | 额外条件 |
| --- | --- | --- |
| L1 · 重绘图表 | [面板表](data/panels) · [绘图代码](src/visualization) | 未提供个体分布 |
| L2 · 核对统计 | [组均值差与 Holm 校正](docs/analysis-guide.zh-CN.md) | 重采样需配对记录 |
| L3 · 重跑实验 | [方法与输入要求](docs/reproduction.md) | 获准窗口、角色和检查点 |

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
| [figures](figures) | 已提供的图件或独立重绘预览 |
| [examples](examples) | 运行示例 |
| [tests](tests) | 目录校验和原始测试 |
| [docs](docs) | 面板索引、方法与获取条件 |

[路径对照](configs/paths.csv) · [原命令运行说明](docs/layout.md)

## 数据获取

原始数据来自 [DOSE-I v1](https://doi.org/10.5281/zenodo.18483292)，获取和使用遵循数据提供方的条款。本仓库发布研究代码与汇总源表。参与者级记录、训练好的模型和完整研究的输入清单未随本版提供。具体范围见[数据可用性说明](docs/data-availability.md)。

[早期版本 · v0.1.0](https://github.com/M0M0KO/virtual-disembodiment/releases/tag/v0.1.0) · [最新发布版 · v0.1.1](https://github.com/M0M0KO/virtual-disembodiment/releases/tag/v0.1.1) · [数据来源与条款](data/LICENSE.md) · [全部下载](DOWNLOADS.md)

## 引用

引用软件时，请按 [CITATION.cff](CITATION.cff) 注明作者（Jiatao Yan）和版本 [v0.1.1](https://github.com/M0M0KO/virtual-disembodiment/releases/tag/v0.1.1)。如使用其他版本，请注明实际使用的[标签或提交号](docs/replay.md#version-history)。

首次发布 · 2026-11-26 UTC

## 许可

作者代码采用 [MIT 许可证](LICENSE)。数据和图表详见[使用条款](data/LICENSE.md)。第三方材料保留原许可。

## 联系与反馈

如有复现问题，请在 [Issue](https://github.com/M0M0KO/virtual-disembodiment/issues) 中注明软件版本、运行命令、相关图号或分析及实际输出。请勿附上个人数据或受限材料。
