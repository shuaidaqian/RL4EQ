# 直接使用校准后的逐帧接收机

以下两种配置都使用已训练好的数值表和同一份噪声分档规则。示例对应 2025 年 6 月 21 日、50 千符号每秒、盘缘全宽约 7.8944 Hz 的 Stockert BPSK 录波。换观测条件时可用 `eme_tracks.train.fit(span_hz)` 按几何参数重新投影。该校准只在 50 千符号每秒评估过。

按[编译说明](../lunar_eq/README.md)准备双精度 FFTW3 兼容库，执行 `python -m lunar_eq.build`。测试和计时环境采用单线程。下面的函数以已同步、已归一化的符号率复数流为输入，在研究点二仓库根目录调用。

```python
import json
from pathlib import Path

from lunar_stream import Model
from eme_validation.receiver import online
from lunar_fast import Fast

def receive(noise, frames, fast=False):
    results = Path("docs/results")
    model = Model.load(results / "eme_export_stream01/track.npz")
    rule = json.loads((results / "eme_learned01/rule.json").read_text(encoding="utf8"))
    if fast:
        session = Fast(model, rule, noise, tol=.01, steps=1, rounds=2)
    else:
        session = online(model, rule, noise)
    for rx, pilots in frames:
        z, info = session.step(rx, pilots)
        yield z > 0, info
```

`noise` 是会话开始时用捕获段估计的同尺度复噪声方差。每次输入 1,024 个同步复样本和每段前 56 个共 224 个双极性导频，输出 768 个判决，详见[分帧约定](../lunar_stream/README.md)。会话内保留同一个接收机。独立发射重新建会话。判决用正负号，软输出量纲可能随迭代和提前停止改变，不可直接当校准后的对数似然比。

- 默认配置复现[预留回放主方案](../docs/results/eme_validation01/README.md)，每帧需整帧到齐。
- 快速配置复现[计时对照](../docs/results/eme_fast01/README.md)中的 one_two。只检验了同一开发录波。平均吞吐和最坏情况时延要分别评估。
- 模型和规则都能以文件形式搬到接收端。在线接口不需要训练录音、数据符号、真实频偏、复轨迹或信噪比标签。
