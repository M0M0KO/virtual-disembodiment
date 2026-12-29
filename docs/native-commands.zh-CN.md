# 原工程命令

[README](../README.zh-CN.md)

先在仓库根目录运行 `python -B run.py prepare --out ../native`，然后进入 `../native`。下文旧命令中的根目录均指还原目录。需要外部输入或训练的命令不属于默认复算。

### 环境与命令

需要 Python 3.10 或更高版本。下载源码、进入仓库根目录，创建并激活虚拟环境，再运行示例。

```bash
python -m pip install -e ".[dynamics]"
python -m unittest discover -s tests -v
python -m examples.check_readout
python -m examples.check_subspace
python -m examples.check_forecast
```

### 预期输出

| 示例 | 内容 | 输出 |
| --- | --- | --- |
| [examples.check_readout](../examples/check_readout.py) | 在生成数据上比较固定读出和条件匹配读出，校准与评价参与者分离 | 两种读出器的 MAE |
| [examples.check_subspace](../examples/check_subspace.py) | 检查子空间的秩、正交性和逐状态位移范数匹配 | 最大位移范数差 |
| [examples.check_forecast](../examples/check_forecast.py) | 核对窗口配对和 1、5、15 秒 CRPS 的参与者等权计分 | 两组示例分数，拒绝错位窗口 |

三个软件示例都使用生成数据。实际核查 12.59% 降幅需要获准的逐人、逐种子误差。读出恢复先在每人内分别平均固定和重新拟合读出的 MAE，再计算各人的相对下降百分比，最后对 16 人等权平均。直接干预独立比较定向衰减与两种对照。5% 门槛另需原验证数据和指定的神经历史对照，三个示例均无法验证该门槛。详见[图表对应与输入说明](../docs/reproduction.md)。

### 重绘论文图表

链接指向独立群体重绘。缺失输入与分析入口另列。身体输入图需安装 Matplotlib。

```bash
python -m examples.plot_body body.svg
python -m examples.plot_contrasts comparison.svg
```

