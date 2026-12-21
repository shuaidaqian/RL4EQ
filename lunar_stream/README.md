# 离线训练和逐帧持续均衡

接收机使用符号率复样本和合法导频。参数表存储每个时延的功率、导频间及导频到帧内的复相关、时间基、投影协方差和 33 个短时滞的复相关。训练和在线推断可分机运行。只需在目标站点、观测时刻和符号率确定后准备模型，单次发射期间保持离线参数固定。

## 准备模型

可从已有[历史散射图及星历](../data/eme/horizons/README.md)按目标盘缘全宽拟合。以下示例对应 2025 年 6 月 Stockert 的 BPSK 录波。符号率以千符号每秒给出，支持 10、20、40、50。展宽为外部星历估计的几何全宽，单位 Hz。接收机还会在线估计公共频偏。

```powershell
python -m lunar_stream --rate 50 --span-hz 7.894410843044621 --output artifacts/maps_50.npz
```

也可以从[9 月 10 日双站复探测](../docs/results/eme_tracks_train01/README.md)训练的参数表生成 50 千符号每秒模型。这里只是用目标星历投影先验，无需目标录波。

```python
from eme_tracks.train import fit

fit(7.894410843044621).save("artifacts/track_50.npz")
```

## 在线接口

```python
from lunar_stream import Model

def receive(path, noise, frames):
    model = Model.load(path)
    session = model.receiver(noise, method="combine")
    for rx, pilots in frames:
        soft, info = session.step(rx, pilots)
        yield soft > 0, info
```

- `noise` 是用已知捕获段估计、与归一化接收样本同尺度的复噪声方差。输入需已完成同步、前端合并与幅度归一化。
- `rx` 为本帧 1024 个复样本。`pilots` 为每 256 个符号开头的 56 个已知 ±1 符号，按时间拼成 224 个值。其余位置的发射符号不能传入。每段随后 8 个符号保留为未知，最后 192 个给出判决，一帧共 768 个。
- `soft` 为按时间排列的软估计，可按正负判决。尚未定标为译码器对数似然比。`info` 记录频率估计、迭代残差等。程序使用整帧观测，有一帧的采集等待时间。
- 保留同一会话的接收机，前一帧端点、软尾符号与频率后验才会延续。不同发射分别调用 `model.receiver`，相同配置与噪声下也可用 `session.reset()` 清空状态。
- 频率估计的四种模式如下。端点回归强度均为 0.5，所有模式都允许历史。逐帧清空才能构成无历史对照。

| method | 导频似然利用前帧复端点 | 均衡传播频率后验矩 |
|---|---|---|
| point | 否 | 否 |
| post | 否 | 是 |
| predict | 是 | 否 |
| combine | 是 | 是 |

默认采用 Python 路径。原生实现可参考[编译说明](../lunar_eq/README.md)，配置 FFTW 后传入 `native=True`。使用早期开发录波复核可运行 `python scripts/verify_lunar_stream.py --output artifacts/stream_check`。接收效果、导出一致性和实时性是三个单独的问题。
