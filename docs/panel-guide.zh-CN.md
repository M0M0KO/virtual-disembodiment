# 图表与分析

[README](../README.zh-CN.md)

图 1–6 展示作者原图。独立脚本重绘汇总结果，个体轨迹需要授权输入。


<a id="figure-1"></a>

## 图 1

[图 1](../figures/main/Figure_1.png) · [绘图脚本](../src/visualization/overview.py)

**计算框架**

仅提供方法概述。

[methods.md](methods.md)

| 面板 | 指标与筛选 | 输入 | 绘图或核验入口 |
| --- | --- | --- | --- |
| 1A | 输入条件 | — | [draw()](../src/visualization/overview.py#L10) |
| 1B | 状态表征 | — | [draw()](../src/visualization/overview.py#L10) |
| 1C | 历史扰动 | — | [draw()](../src/visualization/overview.py#L10) |
| 1D | 预测检验 | — | [draw()](../src/visualization/overview.py#L10) |

<a id="figure-2"></a>

## 图 2

[图 2](../figures/main/Figure_2.png) · [绘图脚本](../src/visualization/plot_body.py)

**读出与预测误差**

load() 对 16 名匹配参与者分列 MAE 和加权 CRPS。各预测时距的独立记录需另取。

[body_contrasts.csv](../data/panels/body_contrasts.csv)

[plot_body.py](../src/visualization/plot_body.py)

| 面板 | 指标与筛选 | 输入 | 绘图或核验入口 |
| --- | --- | --- | --- |
| 2A | 四个目标 · MAE, four targets vs EEG | [body_contrasts.csv](../data/panels/body_contrasts.csv) | [load()](../src/visualization/plot_body.py#L19) |
| 2B | 16 人，15 个时距，3 个参照 | [forecast_steps.csv](../data/panels/forecast_steps.csv) | [refits.py](../src/visualization/refits.py) |
| 2C | 加权预测误差 · Weighted CRPS, 1/5/15 s, three controls | [body_contrasts.csv](../data/panels/body_contrasts.csv) | [load()](../src/visualization/plot_body.py#L19) |
| 2D | 需表征 · CKA and RSA, 15 eligible participants. Refitting requires representations | [geometry_timecourse.csv](../data/panels/geometry_timecourse.csv) | [geometry()](../scripts/dev_representation_metrics.py#L39) |

<a id="figure-3"></a>

## 图 3

[图 3](../figures/main/Figure_3.png) · 仅原图

**读出相对误差**

需要个体内基准，群体均值无法恢复个体比值。

[dev_representation_metrics.py](../scripts/dev_representation_metrics.py)

| 面板 | 指标与筛选 | 输入 | 绘图或核验入口 |
| --- | --- | --- | --- |
| 3A | current_eeg · percent_delta, percent_lo, percent_hi | [information_profile.csv](../data/panels/information_profile.csv) | [compare()](../scripts/check_matched.py#L10) |
| 3B | history_eeg · percent_delta, percent_lo, percent_hi | [information_profile.csv](../data/panels/information_profile.csv) | [compare()](../scripts/check_matched.py#L10) |
| 3C | dosing_history · percent_delta, percent_lo, percent_hi | [information_profile.csv](../data/panels/information_profile.csv) | [compare()](../scripts/check_matched.py#L10) |
| 3D | body_slow · percent_delta, percent_lo, percent_hi | [information_profile.csv](../data/panels/information_profile.csv) | [compare()](../scripts/check_matched.py#L10) |

<a id="figure-4"></a>

## 图 4

[图 4](../figures/main/Figure_4.png) · [绘图脚本](../src/visualization/refits.py)

**条件匹配重拟合**

[独立预览](../figures/previews/refit4.svg)按条件对种子 3101–3105 的 16 人平均绝对误差取平均。图中各点仅取自 [refit_means.csv](../data/panels/refit_means.csv)。[绘图前核查](../src/visualization/refits.py#L15)用 [refit_tests.csv](../data/panels/refit_tests.csv) 核实四项对比并对既有 P 值做 Holm 校正。[独立配对核查](../scripts/check_matched.py#L10)另用获准记录核对 [readout_arms.csv](../data/panels/readout_arms.csv)。4C–D 需要逐人配对损失。

[development_summary.py](../src/virtual_disembodiment/development_summary.py)

| 面板 | 指标与筛选 | 输入 | 绘图或核验入口 |
| --- | --- | --- | --- |
| 4A | current_eeg · 固定与重拟合 | [refit_means.csv](../data/panels/refit_means.csv) | [render()](../src/visualization/refits.py#L69) |
| 4B | history_eeg · 固定与重拟合 | [refit_means.csv](../data/panels/refit_means.csv) | [render()](../src/visualization/refits.py#L69) |
| 4C | 逐人交互效应 | [输入格式](recovery.md) | [check_recovery.py](../scripts/check_recovery.py) |
| 4D | 配对区间与敏感性 | [输入格式](recovery.md) | [check_recovery.py](../scripts/check_recovery.py) |

<a id="figure-5"></a>

## 图 5

[图 5](../figures/main/Figure_5.png) · [绘图脚本](../src/visualization/refits.py)

**敏感性与校准**

[按种子重绘](../figures/previews/refit5.svg)从 refit_means.csv 计算随机与定向扰动下固定读出减去重拟合读出的平均绝对误差。定向扰动的结果另与 [seed_consistency.csv](../data/panels/seed_consistency.csv) 核对。个体分布和逐人留一估计需要逐人损失。

[development_summary.py](../src/virtual_disembodiment/development_summary.py)

| 面板 | 指标与筛选 | 输入 | 绘图或核验入口 |
| --- | --- | --- | --- |
| 5A | 不公开个体变化 | — | — |
| 5B | 种子 3101–3105 的定向恢复量 | [refit_means.csv](../data/panels/refit_means.csv) | [render()](../src/visualization/refits.py#L69) · [check()](../src/visualization/refits.py#L15) |
| 5C | 总体改善及五种子一致改善人数 | [recovery_counts.csv](../data/panels/recovery_counts.csv) | [compare()](../scripts/check_matched.py#L10) |
| 5D | 留一敏感性分析需要个体损失 | — | — |

<a id="figure-6"></a>

## 图 6

[图 6](../figures/main/Figure_6.png) · [绘图脚本](../src/visualization/plot_contrasts.py)

**状态衰减**

render() 对 MAE 和 CRPS 比较定向衰减与匹配随机编辑及无编辑条件。

[eeg_subspace_effects.csv](../data/panels/eeg_subspace_effects.csv)

[plot_contrasts.py](../src/visualization/plot_contrasts.py)

| 面板 | 指标与筛选 | 输入 | 绘图或核验入口 |
| --- | --- | --- | --- |
| 6A | 两个对照 · Current EEG MAE vs random and no edit | [eeg_subspace_effects.csv](../data/panels/eeg_subspace_effects.csv) | [render()](../src/visualization/plot_contrasts.py#L34) |
| 6B | 两个对照 · One-second CRPS vs random and no edit | [eeg_subspace_effects.csv](../data/panels/eeg_subspace_effects.csv) | [render()](../src/visualization/plot_contrasts.py#L34) |
| 6C | 缺个体变化 · Individual changes unavailable | — | — |
| 6D | 缺个体变化 · Individual changes unavailable | — | — |

[代码来源与独立重绘](recovery.md)
