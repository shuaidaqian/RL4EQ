# 只用 9 月 10 日双站复探测训练先验

[来源清单](../../protocols/eme_tracks01.json)在 6ad8407 固定。[训练程序](../../../eme_tracks/train.py)在 d36b405 提交。使用 Thomas Telkamp、Dwingeloo Radio Telescope、Astropeiler Stockert 与 CAMRAS 的[公开探测](https://data.camras.nl/lunar-radar/2025-09-10/)，遵守[非商业研究限制](https://www.camras.nl/en/use/public-camras-data/)。星历来自 NASA/JPL [Horizons](https://ssd.jpl.nasa.gov/horizons/manual.html)，原始请求及返回摘要见[扩展星历](../../../data/eme/chirp/extra_geometry.json)。[既有处理与署名](../../../data/eme/chirp/README.md)继续适用。

## 统计学习

2025-09-10 全部 11 次符合参考条件的双站探测，每段使用中央 24 秒，共 264 秒。双通道合并、公共相位与伸缩校正、保护带降噪和复包络提取沿用既定流程。[逐段记录](summary.json)含原始数据摘要、同步量和留样检查。连续缺口预测相对零估计的误差降幅为 25.37% 至 49.56%，包含两次较低的观测，未按质量选样。两条重构路径最大相对均方根差为 1.23×10⁻⁸。只能验证数值闭合，真实信道仍含估计不确定性。

对每个时延抽头的复轨迹做 8 秒 Hann 窗频谱估计，步长 4 秒，每段 5 窗。逐段扣除全局功率加权频率质心，交给在线公共频偏估计处理。用该次几何全宽归一化有符号频率，线性分摊到全宽参考为 16 Hz、间距 0.5 Hz 的网格，格外能量占比均低于 5×10⁻¹³。每段功率归一后等权平均，保留时延条件频谱，目标时按其盘缘全宽换算。两份相同的表仅兼容原有两槽接口，混合权重不参与解释。时间基保持二阶。

[训练结果](training.json)中前 1 ms 能量占 78.6381%，时延均值 0.7721 ms，参考宽度下的频率标准差为 1.9871 Hz。归一化相邻时延互相关实部的 11 段均值为 0.2391，间隔二、三格为 −0.0033 和 −0.0005。当前逐时延对角近似忽略这一结构，后续可以独立检验。学到的是当前发射波形、同步与前端条件下的有效统计。

## 复现

```powershell
python -m eme_tracks.prepare training --download --output artifacts/train_reproduction
python -m eme_tracks.train --output artifacts/train_reproduction
```

仓库只留统计参数和审计数据。在线端可调用 `eme_tracks.train.fit(span_hz)`，保存后用 `lunar_stream.Model.load` 加载。训练集按日期隔离于此轮预留数据，但同一观测晚上的记录不能充当独立的天数。
