# 单线程双系数均衡器

[完整实现与帧格式](../lunar_transition/README.md) · [离线包](../docs/results/eme_transition_train01/receiver.npz) · [六段原始录波的误码](../docs/results/eme_cpu_dev01/README.md) · [单线程计时](../docs/results/eme_cpu_time01/README.md)

在研究点二根目录，先按完整实现准备 Python 3.12、NumPy、SciPy 和双精度 FFTW3 兼容库。Windows 此次用 MSVC x64 和 AVX2。在 x64 开发者终端运行以下命令，环境变量 EME_FFTW 设为本机库绝对路径。二进制位于本地 artifacts，各自独立编译。

```powershell
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
python -m lunar_eq.build
python -m lunar_cpu.build
```

对同一会话只创建一次接收器。外层提供粗同步后的数据和导频，捕获噪声与信号必须按相同标度归一。每帧调用一次，接收器在内部保留跨帧状态。

```python
from lunar_transition import Offline
from lunar_cpu.receiver import CPU

trained = Offline.load("docs/results/eme_transition_train01/receiver.npz")

def receive(span_hz, noise, frames, compact=True):
    model = trained.project(span_hz)
    if compact:
        device = CPU(model, noise, steps=2, rounds=2, tol=.01, spectral=True)
    else:
        device = CPU(model, noise)
    for samples, pilots in frames:
        soft, info = device.step(samples, pilots)
        yield soft > 0, info
```

- `span_hz` 为当前观测时刻月面多普勒**全宽**，单位 Hz。捕获噪声 `noise` 为正的线性方差。输入每帧 1,024 个同步复样本和按四簇顺序给出的 224 个 BPSK 导频。返回 768 个评分位置的判决。其余 32 个保留位置不给接收机标签。
- 完整合并版 `CPU(model, noise)` 在本次六段实录上与原参考逐位相同。上例的两步轻量版改变了求解容差和末级近似，适合评估计算预算。需要复现主研究检验时使用 [原参考](../lunar_transition/README.md)。
- 遇到新会话时使用新对象，在同一配置下模拟丢失历史可调用 `device.reset()`。处理过程中不读取数据标签和后续帧。
