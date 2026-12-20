# DDIM 与流匹配少步采样中的方差收缩与逐步校正

本项目在双月与棋盘格上比较确定性 DDIM、流匹配欧拉法和显式中点法。数据由程序在线生成，无需外部数据集、GPU 或 API 密钥。

## 快速复现

在解压后的项目目录使用 Python 3.12。实验采用 PyTorch 2.7.0 CPU 版本。若已有匹配的运行环境，可直接执行脚本。

```sh
python -m pip install -r requirements.txt
python oracle.py
python figures.py
```

`oracle.py` 以独立数值积分得到的测试向量校验棋盘格解析速度。`figures.py` 从随包权重和结果表重绘论文中的 5 幅图，输出到 `fig/`。绘图需要微软雅黑、思源黑体、Noto Sans CJK SC、Noto Sans SC、黑体或苹方中的一种。散点图采用 500 dpi 栅格点层，文字与轨迹保留为矢量。

## 重新测量与训练

```sh
python evaluate.py
python summarize.py
```

评测载入 30 份权重，执行 DDIM 公式等价性、标准高斯校正和实际网络调用次数自检，再改写 `results/quality.csv`、`field.csv`、`timing.csv`。计时随设备和负载变化。`summarize.py` 可直接从原始结果表汇总两张正文表的指标。

完整重训时在评测前运行 `python train.py`。重训会覆盖 `weights/` 中的权重和 `results/training.csv`。默认三个 CPU 进程各用一个 PyTorch 计算线程。配对实验为各训练分支重置相同种子，训练中不使用评测数据。绘图放在评测完成后执行。

## 文件与指标

- `train.py` 生成两种标准化数据并训练模型。eps、fm、weighted 分别对应噪声回归、速度回归和按 3t² 加权的速度回归。每个分支记录八个连续千步区间的平均训练损失。
- `evaluate.py` 将扩散输入写为 y/q，按式 (4) 等价计算 DDIM 更新。方法名后缀 _c 表示在每一步除以夹角余弦。ddim_late 从 1/8 起步，fm_zero 从零起步，其他从 1/32 起步。mid 为显式中点法，end 为在 FM 终点一次性应用所有乘数。exact 为棋盘格解析场。real 是两组独立目标样本间的参考误差。
- `quality.csv` 记录未缩放的 MMD²、切片距离、方差均值，以及棋盘外和白格内的比例。双月的两项棋盘指标留空。每档生成 4,096 点，MMD² 取前 1,536 点。解析场的 nfe 指速度场求值次数，real 行记 0。
- `field.csv` 按种子、时刻和训练分支记录真实棋盘格边缘上的速度分量 RMSE。每个时刻使用相同的 16,384 对端点。
- `timing.csv` 每条记录对应单线程 CPU 生成 1,024 个点的毫秒数。预热三轮，随机交错测量十五轮，表 1 取两个数据集合计三十次测量的中位数。

图形核查参考 Kassis 等人的 [Scientific Agent Skills](https://arxiv.org/abs/2609.00065)。方法来源及推导见配套报告。

## 致谢

OpenAICodex辅助绘图和报告排版。
