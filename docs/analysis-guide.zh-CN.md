# 研究详情与补充结果

[README](../README.zh-CN.md) · [面板数据](panel-guide.zh-CN.md) · [运行命令](native-commands.zh-CN.md)

图 1–6 展示作者原图。独立脚本重绘汇总结果，个体轨迹需要授权输入。

[回顾性训练流程与五张开发图](../docs/archived-workflow.md)

平均绝对误差（MAE）衡量读出误差，连续秩概率评分（CRPS）衡量概率预测误差。12.59% 的降幅对应读出恢复。CRPS 差值的区间包含零，研究未进行正式等效性检验。

直接状态干预的[汇总源表](../data/panels/eeg_subspace_effects.csv)覆盖 16 人、1,437 个匹配窗口和 5 个冻结模型种子。统计先在人内汇总种子，再计算参与者级配对效应与区间。

![定向衰减与匹配随机、未干预两组对照的四项效应及原报告的 95% 区间](../figures/main/Figure_6.png)

这张[汇总核对图](../src/visualization/plot_contrasts.py)用公开源表重绘。1 秒预测误差与匹配随机干预相比，差值区间包含零。与未干预相比，差值区间排除零。两个对照回答不同的问题。这张衍生图没有重建个体结果或原稿图版。

## 分析细节

脑电对比汇总了 16 名参与者的 1,437 个匹配窗口和五个模型种子。读出与子空间示例使用生成的数组测试计算过程，不能据此估计参与者效应。

| 图表或分析 | 怎样比较 | 代码与依据 |
| --- | --- | --- |
| 脑电读出 | 比较固定和重新拟合的读出器 | [dev_representation_metrics.py](../scripts/dev_representation_metrics.py) · [check_readout.py](../examples/check_readout.py) |
| 状态干预 | 逐项比较定向衰减与匹配随机干预、未干预 | [dev_eeg_subspace.py](../scripts/dev_eeg_subspace.py) · [eeg_subspace_effects.csv](../data/panels/eeg_subspace_effects.csv) |
| 开发集配对统计 | 在受控环境使用获准的逐人、逐种子误差核算读出恢复或直接干预 | [development_summary.py](../src/virtual_disembodiment/development_summary.py) |
| 未来 EEG 验证 | 在相同的合格窗口比较两种模型 | [prediction_scores.py](../src/virtual_disembodiment/prediction_scores.py) · [fidelity_gate.py](../src/virtual_disembodiment/fidelity_gate.py) |
| 干预检查 | 检查秩和位移是否匹配 | [methods.md](../docs/methods.md) · [check_subspace.py](../examples/check_subspace.py) |

已有获准输入时，读出恢复可用 `--replay-readout` 按原报告的抽样顺序核对区间。使用 `python -m examples.check_forecast --summary /secure/validation.json` 可从既有的三个时间点汇总分数核对 5% 门槛。两项都不启动训练或保护测试。输入留在仓库外，格式和适用范围见[复现说明](../docs/reproduction.md)。

## 依据与限制

| 分析 | 仓库提供 | 另需输入 |
| --- | --- | --- |
| 未来 EEG 预测 | 因果特征、窗口、原生动力学和概率评分代码 | 原始信号、冻结参与者角色、给药情景、检查点及评价数组 |
| 表征几何与读出恢复 | 几何和 ridge 读出工具、生成数据示例 | 各条件表征、匹配窗口及逐人结果 |
| EEG 可读子空间干预 | 子空间拟合、状态编辑、生成数据示例和四项汇总效应 | 五个冻结模型、评价数组及逐窗干预记录 |

原研究评价未来 1、5、15 秒 EEG，CRPS 权重分别为 0.2、0.3、0.5。开发读出与模型内干预属于探索性分析。原验证结论和 5% 门槛保持不变。完整方法与输入要求见[复现指南](../docs/reproduction.md)。

[研究方法](../docs/methods.md) · [复现说明](../docs/reproduction.md) · [数据来源](../docs/data-availability.md) · [下载](../DOWNLOADS.md)

## 来源、引用与许可

[衍生数据与第三方材料的适用条款](../data/LICENSE.md)

代码与软件文档采用 [MIT 许可证](../LICENSE)。原始数据遵循提供方条款，数据许可与软件许可分别适用。

引用研究时，请使用[首页](../README.zh-CN.md)的英文论文题目。

[代码来源与独立重绘](recovery.md)
