# 离线模型和逐帧接收接口

离线按[台站几何与历史散射观测](../data/eme/horizons/README.md)拟合导频相关矩阵、时间基和逐时延协方差。模型只存数值参数和元数据。接收端每次独立发射用已知捕获段估噪，在线保存慢变量后验、前帧软尾符号和端点统计。学习方式为经验贝叶斯估计，在线阶段不修改神经网络权重。

从研究点二仓库根目录运行。默认 Python 版本依赖 NumPy 和 SciPy。复现 2021 年 10 千符号/秒配置可用

```powershell
python -m lunar_eq --rate 10 --observation zenodo --output artifacts/receiver_10.npz
```

其他时刻可用 `--span-hz` 替换 `--observation`，取已知台站与目标时刻的月盘两侧几何频率跨度。该参数采用全宽，不能代入信号中心频偏、均方根展宽或接收带宽。单位为 Hz。符号率参数 10、20、40、50 的单位是千符号/秒。

```python
from lunar_eq import Fitted, Receiver

def equalize(model_path, noise, stream):
    fitted = Fitted.load(model_path)
    receiver = Receiver(fitted, noise)
    for rx, pilot in stream:
        z, diagnostic = receiver.step(rx, pilot)
        yield z > 0, diagnostic
```

- `noise` 为同步及幅度归一化后、与接收样本同尺度的复噪声方差。示例从已完成捕获的符号率样本开始。输入不接受未经同步的射频 IQ。
- `rx` 为按时间排列的一整帧 1024 个同步复样本。`pilot` 为四个 256 符号段各自前 56 个已知双极性符号，共 224 个。每段随后 8 个位置保持未知，最后 192 个位置共 768 个按时间返回。软值为实数估计，未经逐位对数似然校准。
- 同一发射的帧严格按顺序调用 step，一帧接收完后才给出结果。不同发射新建接收机，共享同一只读离线模型。配置和噪声估计相同的情况下也可调用 `receiver.reset()`。
- 使用 `native=True` 需要[配置双精度 FFTW3 运行库](../docs/results/eme_native_dev01/README.md)并运行 `python -m lunar_eq.build`。该命令编译缺失的本机库，六维实例不替换原二、四维归档。仅二、四、六维支持原生加速。调用时若缺少本地库会明确报错，默认 Python 路径不依赖这些动态库。
- [离线与在线边界测试](../tests/test_lunar_eq.py)会在接收机创建前禁用训练文件读取，检查不同会话互不污染，并对比两种实现。全帧复核用 `python scripts/verify_lunar_eq.py --output artifacts/export_check`，需要原六段开发录音。
