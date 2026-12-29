# Virtual Disembodiment

[English](../README.md) · [中文](../README.zh-CN.md) · [Panel guide](panel-guide.md) · [面板索引](panel-guide.zh-CN.md)

## Offline reproduction

Use Python 3.12 in a separate environment at the repository root. Choose a fresh output directory.

```bash
python -m pip install -r configs/requirements-replay.txt
python -B run.py verify
python -B run.py statistics
python -B run.py figures
```

[run.py](../run.py) prints the output directory. Use `python -B run.py reproduce --out outputs/check` for the combined check and `python -B run.py prepare` to restore the complete original checkout in a separate directory. See the [path guide](layout.md). The [manifest](../MANIFEST.csv) records byte counts and SHA-256 for tracked files except itself. Use the original bytes from the commit ZIP. Verification covers listed files. Each standalone analysis checks its own dependencies.

在仓库根目录使用独立环境。verify 校验清单，statistics 核查统计，figures 绘图，reproduce 合并执行，prepare 还原完整原生目录。输出目录须为新目录。单独复算与绘图不要求说明文件保持原样。

## Evidence

Recalculate seven body-minus-reference differences from group means (absolute tolerance 1e−12). Check the reported intervals for four edit effects. Draw four group charts, including two previews from the per-seed means. Participant bootstraps and protected evaluations require separate inputs.

从组均值重算七项身体输入减参照的差，绝对容差 1e−12。核对四项干预的已报区间，重绘四张汇总图。个体自助抽样和保护评估需额外输入。

## Data reuse

[DOSE-I v1](https://doi.org/10.5281/zenodo.18483292) lists CC BY 4.0. Follow provider terms and credit the dataset. Participant assignments, individual losses and checkpoints remain outside the package.

DOSE-I v1 标注 CC BY 4.0，使用时遵守原条款并注明来源。个体分组、损失及检查点留在库外。

## Version history

[v0.1.1](https://github.com/M0M0KO/virtual-disembodiment/releases/tag/v0.1.1) · [Downloads](../DOWNLOADS.md)

[Original v0.1.0](https://github.com/M0M0KO/virtual-disembodiment/releases/tag/v0.1.0)

The release numbers were consolidated. For earlier downloads, identify the exact commit and SHA-256 in the release notes.

版本号已整理。核对早期下载包时，请按发布说明中的提交号和 SHA-256 区分。


## Aggregate inputs

[Forecast steps](../data/panels/forecast_steps.csv) contain 15 horizons for each of three controls in the matched group. Subtract reference CRPS from body CRPS. [Refit means](../data/panels/refit_means.csv) average standardised MAE across the same 16 people for each seed, target, perturbation and readout. All five seeds contribute equally. [Four diagnostic tests](../data/panels/refit_tests.csv) retain the original two-sided probabilities and intervals. The [check](../src/visualization/refits.py) recomputes the four left-minus-right contrasts and Holm adjustments at absolute tolerance 1e−12. A reduction in error has a negative sign for refit minus fixed. The recovery plot reverses this subtraction to show a positive gain. No participant records are included.

在匹配样本中，预测部分按 3 个对照和 15 个时距计算身体条件减参照条件的 CRPS。每个种子、目标、干预与读出条件的 MAE 均值来自相同的 16 人，5 个种子等权。4 项诊断检验重算左减右的效应及 Holm 校正，沿用原 P 值和区间，绝对容差为 1e−12。重拟合减固定读出的负值表示误差下降，恢复图反向相减，用正值表示改善。

## Re-estimation with authorised records

The standard run checks 15 seed effects and 16 absolute profile differences from released means. Percent changes are averaged within person and cannot be recovered by dividing group means.

The [matched-sample check](../scripts/check_matched.py) also rebuilds four tables with NumPy and pandas. Under the original data-use authorisation, supply a directory with the three matched extracts in their frozen row order. Use the same 16 participant keys across files. The extracts contain no test split. The public archive does not contain these records.

| File | Required columns |
| --- | --- |
| readout_seeds.csv | person, subset, target, condition, readout, seed, loss |
| readout_people.csv | person, subset, target, condition, readout, loss |
| probe_people.csv | person, subset, target, arm, mae |

~~~bash
python scripts/check_matched.py /path/to/authorised/extracts
~~~

Set subset to the original matched group only. The check verifies five seeds per participant, averages them within participant and bootstraps 16 participants with replacement 10,000 times per estimate. A single NumPy default generator (seed 20261126) advances in table order. The 2.5th and 97.5th percentiles and all point estimates must match within 1e−12. Saved diagnostic probabilities use a separate analysis.

公开入口从汇总均值核对 15 项种子效应和 16 项绝对差。百分比先逐人计算再平均。受控入口要求原授权的三份匹配样本提取表，保持冻结行序。每人五个种子，16 人配对抽样，每个估计量抽 10,000 次，使用同一随机数流（种子 20261126），逐项核对点估计及区间。原始记录和保护测试均不随包提供。
