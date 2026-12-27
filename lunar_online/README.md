# 月面反射 BPSK 持续均衡器

此源码包面向已完成粗同步的 50 千符号每秒单载波 BPSK。离线训练结果在 receiver.npz。接收器依次处理到齐的帧，在线保留频率后验、信道系数、协方差和软尾。不读发送数据标签，不更新神经网络权重。每次新会话提供一次几何展宽和捕获噪声。首次建模不计入逐帧时延。

## 安装和检查

在该目录、Python 3.12 的独立环境中安装 NumPy 2.1.3、SciPy 1.15.3。需要能提供双精度 FFTW3 接口的动态库和 C++17 编译器。Windows 实测用 x64 Visual Studio 2022 开发者终端、支持 AVX2 的 CPU 和提供兼容接口的 MKL。将下面第一行换成本机实际库路径。系统能直接发现 fftw3 时可省略。构建产物写入当前包的 artifacts 子目录。

```powershell
$env:EME_FFTW = "C:\path\to\fftw3.dll"
$env:OMP_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
python -m pip install numpy==2.1.3 scipy==1.15.3
python -m lunar_eq.build
python -m lunar_cpu.build
python -m lunar_online smoke
```

自测用确定性的复波形和导频，检查六种组合的连续判决和状态重置，输出判决摘要。它没有定义误码率，实际性能须用保留的真实数据位置或独立配对试验测量。不同编译器或平台的浮点实现可能有差异。

## 逐帧调用

```python
from lunar_online import Stream

def receive(span_hz, noise, frames):
    rx = Stream(span_hz, noise, tracking="joint", budget="reference")
    pilot_positions, data_positions = rx.positions()
    for samples, pilots in frames:
        soft, diagnostics = rx.step(samples, pilots)
        yield soft > 0, diagnostics["hz"]
```

- span_hz 是观测时刻的几何多普勒全宽，单位 Hz。noise 是归一化后复噪声功率的捕获估计，用线性值，与输入的标度一致。接收样本需要已做双路合并或等效前端处理、粗同步、粗频偏补偿、定时和幅度归一化。
- samples 为 1,024 个复数，pilots 为 224 个实数 +1 或 −1。每 256 个符号前 56 个为导频，随后 8 个保留，后 192 个用于数据。positions 返回的是每帧从零开始计数的导频与数据位置。输出 768 个按时间排序的软值，正值判作 +1。
- tracking 选 joint 用于复现双系数主方案。switching 保持导频更新不变，在公共频率重选的后验分量中允许两帧斜率不同。它是人工频偏快速变化场景的候选。
- budget 选 reference 使用研究参考，native 为合并的完整计算，two 为两步近似。完整计算可能有小量浮点差异。两步还会改变少量硬判决，不保证任意设备上的截止期。
- 正常接收不要逐帧新建对象。丢失历史时可调用 rx.reset()。新会话几何和归一化功率改变时重新创建。每个会话由单一调用方顺序使用。

## 文件模式

准备两个无对象数组的 .npy 文件，波形形状为 (帧数, 1024)，导频为 (帧数, 224)，不能把保留位置或数据位置拼入导频。下面的 8.0 和 0.3 仅示范单位，请替换为会话输入。输出须是不存在的新路径。

```powershell
python -m lunar_online run --samples samples.npy --pilots pilots.npy --span-hz 8.0 --noise 0.3 --tracking joint --budget two --dest decoded.npy
```

输出可用 `numpy.load("decoded.npy", mmap_mode="r", allow_pickle=False)` 逐帧访问。每行含 bits、soft、hz、reset_probability、residual、beta。bits 中 1 对应 +1，0 对应 −1。hz 是当前帧公共频率估计。reset_probability 是频率重选后验概率，不代表程序执行过状态重启。

## 证据与来源

参数来自 [CAMRAS 公开月面探测](https://data.camras.nl/lunar-radar/)的 2025 年 9 月 10 日训练组。感谢 Thomas Telkamp、Dwingeloo Radio Telescope、Astropeiler Stockert、CAMRAS 和 NASA/JPL。遵循[公共资料使用说明](https://www.camras.nl/en/use/public-camras-data/)，此包用于非商业研究。未随包分发录波、参考载荷、训练刺激、第三方运行库或编译产物。

在原仓库由 scripts/package_lunar.py 静态导出所需 Python 声明和本地 C++ 源码。历史接收父类未提供模型时的离线拟合路径被显式禁用，在线调用始终传入冻结参数。manifest.json 给出原文件与打包文件摘要。
