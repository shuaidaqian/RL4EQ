# 当前候选接收机单独回放

2026-12-15。以 10 ksymbol/s 为主要研究场景，20 与 40 ksymbol/s 用于压力测试。数据来自 Telkamp、Van Muijlwijk、Dijkema 与 CAMRAS 提供的 [Zenodo 5918529](https://doi.org/10.5281/zenodo.5918529)，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 使用。沿用同一观测夜的虚拟导频掩码。三段均属开发材料，见[数据与方法](../../eme_measured_route.md)。

## 结果

单独运行[在线接收机](../../../measured_eme/online.py)，使用投影消旁瓣的定时规则、实测联合统计及保留 2% 重置概率的更新。软输出以 0 为判决门限。测量输入检查、导频证据、模型平均、均衡和输出诊断的总时间。包含每条录音的首个 step。未计数据下载、初始化、同步、匹配滤波和整帧等待。CPU 为 i5-9300H，单进程，BLAS 线程数设为 1。归档[全部 166 帧](result.json)。

| ksymbol/s | 数据错误 / 位数 | BER | 每帧中位 ms | 95 分位 ms | 最大 ms | 帧时长 ms | 超时帧数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 10 | 444 / 17664 | 2.514% | 52.58 | 59.54 | 63.54 | 102.4 | 0 / 23 |
| 20 | 1702 / 36096 | 4.715% | 87.52 | 98.61 | 114.05 | 51.2 | 47 / 47 |
| 40 | 8582 / 73728 | 11.640% | 175.93 | 197.67 | 214.31 | 25.6 | 96 / 96 |

三条录音的提前量仍为 1、0、9 个符号。每帧错误数和频率估计与[多方法实验](../eme_drift_dev02/README.md)对应分支一致。历史评分与分解复用会影响不同实验的时间，独立测量仅代表本机本次运行。10 ksymbol/s 具有继续测试实时吞吐的条件。20 和 40 ksymbol/s 需降低单帧代价。

## 最小调用

录音先按[捕获与同步](../../../measured_eme/onset.py)处理。每个独立会话新建一次接收机。rate 的单位为 ksymbol/s，noise 为归一化后复噪声方差估计。每帧的当前接收波形 rx 为 1024 个复数，pilot 为按时间排列的 224 个正负 1 符号。

```python
from measured_eme.online import OnlineReceiver

receiver = OnlineReceiver(rate=10, noise=noise)
for rx, pilot in synchronized_frames:
    soft, stats = receiver.step(rx, pilot)
    bits = soft > 0
```

已知位置为从零起的 0–55、256–311、512–567、768–823。每簇后 8 个位置保持未知且不评分。输出按其余 768 个数据位置的自然顺序排列，soft 是实值线性估计，不保证校准为概率。stats 含频率估计、两类先验总权重、最大模型权重和数值残差。仅跨帧因果，需缓存当前整帧。

## 复现

从研究点二根目录运行。可去掉 --rates 参数以重放所有三档。首次下载后本地缓存会按清单校验，输出目录可更换。不可覆盖已有存档。

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
.venv-gpu/Scripts/python.exe -m measured_eme.observations zenodo --download
.venv-gpu/Scripts/python.exe -m measured_eme.online --rates 10 --output artifacts/online_check.json
```
