# 双系数持续均衡的调用与复现

[已训练参数](../docs/results/eme_transition_train01/receiver.npz)包含 9 月 10 日训练日的归一化时延条件频谱、四档估噪中心、软回归校准强度和双系数的共享折扣，共 293,425 字节。导出基于[统计谱](../docs/results/eme_tracks_train01/README.md)、[回归校准](../docs/results/eme_learned01/README.md)和[跨帧训练](../docs/results/eme_transition_train01/README.md)。接收机启动时按当前几何展宽重投影一次，每帧只更新当前隐状态。推导见[相邻帧条件回归](../docs/eme_transition_method.md)。

## 使用

在研究点二目录使用 Python 3.12、NumPy、SciPy 和[双精度 FFTW3 兼容库](../docs/results/eme_native_dev01/README.md)。运行 `python -m lunar_eq.build` 编译所需本机库。为保证可复现，建议在导入 NumPy 前将 OMP_NUM_THREADS、MKL_NUM_THREADS 与 OPENBLAS_NUM_THREADS 都设为 1，EME_FFTW 指向本机 FFTW3 兼容库。

```python
from lunar_transition import Offline

trained = Offline.load("docs/results/eme_transition_train01/receiver.npz")

def receive(span_hz, noise, frames):
    config = trained.project(span_hz)
    stream = config.receiver(noise)
    for rx, pilots in frames:
        z, diag = stream.step(rx, pilots)
        yield z > 0, diag
```

- 目前固定 50 千符号每秒、单载波 BPSK。需要前端先同步和归一化。span_hz 是由站点与时间求出的月盘几何多普勒**全宽**，单位 Hz。noise 是同一下变频和归一化尺度的捕获段复噪声功率。勿直接输入 dB。已知长录波例子取 7.894410843044621 Hz 与 0.26915832607001355。
- 接收器每次读入形状为 (1024,) 的同步复样本和 (224,) 的已知双极性导频。按时间顺序分成四组，每组 256 符号，前 56 个已知，接下来 8 个保留，末 192 个数据。每帧输出 768 个软值，大于零判正。软值未经译码置信度标定。
- 同一发射内持续调用同一实例，切勿在帧间初始化。独立发射可重新调用 config.receiver(noise)。估噪不变时也可以调用 stream.reset() 回到初始状态。台站几何变化后要重新投影。在线推理无需读取训练文件、发送数据或未来帧。本接口整帧到齐后才处理，未给出硬实时保证。

## 验证

[长录波导出检查](../docs/results/eme_transition_train01/portable.json)使用 1,459 连续帧、1,120,512 个数据位置。参数加载与原实验程序所有软输出、逐帧频率和末次双系数均值在本机逐元素一致。两个进程只接收相同波形与导频，检查不使用数据真值。工程复现不增加独立实验样本。

```powershell
python -m lunar_transition --output artifacts/transition_export.npz
python -m pytest -q tests/test_lunar_transition.py
python scripts/check_lunar_transition.py --output artifacts/transition_compare.json
```

导出与比对均写新文件。最终比对需本地[六段原始录音](../data/eme/camras/stockert.md)。仅使用已打包参数接收时可以跳过这些复核步骤。
