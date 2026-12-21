# 带频率后验矩的 50 千符号每秒接收参数

[9bb6a4f 中的核对程序](../../../scripts/verify_lunar_stream.py)在 2025 年 6 月 21 日的三段 Stockert 开发录波上检查导出过程。感谢 Thomas Telkamp、Dwingeloo Radio Telescope、Astropeiler Stockert、CAMRAS 与 NASA/JPL。沿用[原始回波的署名和许可](../../../data/eme/camras/stockert.md)及[复探测资料限制](../../../data/eme/chirp/README.md)。按该次观测配置的盘缘全宽 7.894410843044621 Hz 拟合，时间秩为 2。文件只包含参数，不含原始波形、发送标签、噪声真值或在线状态。

| 参数文件 | 训练来源与处理 | 重载原生最大绝对差 | 重载 Python 最大绝对差 |
|---|---|---:|---:|
| [maps.npz](maps.npz) | 9 月 10 日历史散射图的两种强度解释 | 0 | 4.61×10⁻¹⁴ |
| [track.npz](track.npz) | [同日 11 段实测复轨迹](../eme_tracks_train01/README.md)的时延条件频谱 | 0 | 2.69×10⁻¹⁴ |
| [q2.npz](q2.npz) | 固定散射图的平方权重 | 0 | 7.69×10⁻¹⁴ |

每个模型用完全相同的三段输入，各检查 306 帧、235,008 个数据位置。三类模型各自的原生重载和 Python 重载与导出前原生判决均一致。模型间判决允许不同。这里不使用发送数据判定误码，也不比较实时性。以上为回溯迁移，训练日期晚于录波。

[接口与示例](../../../lunar_stream/README.md) · [输入摘要](run.json) · [逐段复核](summary.json) · [归档检查](../../../tests/test_eme_stream_exports.py)

```python
from lunar_stream import Model

model = Model.load("docs/results/eme_export_stream01/maps.npz")
session = model.receiver(noise_estimate, method="combine")
for rx, pilots in synchronized_frames:
    soft, info = session.step(rx, pilots)
    decisions = soft > 0
```

其中 `noise_estimate` 来自同尺度捕获段，`synchronized_frames` 依次提供 1024 个同步复样本与 224 个已知导频。不同发射重新建立会话。该入口不包含开发中的相邻抽头相关项。
