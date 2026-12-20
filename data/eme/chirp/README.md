# 公开双站调频探测的复轨迹资料

感谢 Thomas Telkamp、Dwingeloo Radio Telescope、CAMRAS 和 Astropeiler Stockert 提供 [2025 年 6 月 21 日](https://data.camras.nl/lunar-radar/2025-06-21/)与[9 月 16 日](https://data.camras.nl/lunar-radar/2025-09-16/)的双站月面回波。原始发射文件为 [50 千符号每秒的 Zadoff–Chu 序列](https://data.camras.nl/lunar-radar/tx_signals/zadoff-chu-fs250000-fzc50000-l1500007-q1201-30sec-1x.sigmf-meta)，接收端为 Stockert 两个同步通道。按 [CAMRAS 公开数据说明](https://www.camras.nl/en/use/public-camras-data/)用于非商业研究。不在仓库中再分发原始波形或可供重放的完整复轨迹。

## 资料边界

- [最初的可行性预检](../../../docs/results/eme_chirp_preflight01/README.md)使用 6 月 08:48:35 的第 0 通道。该时间段也是[完整算法的开发输入](../../../docs/results/eme_chirp_dev01/README.md)。
- [六段评测清单](../../../docs/protocols/eme_chirp_sources01.json)和[轨迹提取规则](../../../docs/protocols/eme_chirp01.json)于 db670c0 固定。双站 9 月观测有部分时间与以前的相关图重合。这里只增加未用于开发的原始复样本检验，未增加观测日期。
- 接收机[回放比较](../../../docs/protocols/eme_direct01.json)于 3a10f10 固定。接着才下载这六段验证数据。提取器可以读取已公开的探测序列、探测回波和星历。重放时接收端不拿到复轨迹、发送数据、模拟噪声强度或额外频移标签。以新 BPSK 调制实测轨迹得到的错误属于半实物回放，论文中宜写作“实测复轨迹约束的离线回放”，不要与原始 BPSK 的遮蔽评分合并。

## 外部星历

[geometry.json](geometry.json) 保存 NASA/JPL [Horizons](https://ssd.jpl.nasa.gov/horizons/manual.html) 的观测者输出。站点坐标沿用[台站配置](../../../docs/protocols/eme_geometry01.json)，月球为目标。table 的四列依次为月下点经纬度（度）、视距离（km）和距离变化率（km/s）。每站每分钟一行，保留原请求 URL、API 标识和返回摘要，可用 [geometry.py](../../../eme_chirp/geometry.py) 检查。第 14 项用于几何盘缘全宽，第 20 项用于传播时延和公共频移。站点距离变化率为正表示远离。两站传播频移近似为 −载频 × 两段距离变化率之和 / 光速。发射侧时间近似提前 2.5 秒。用记录开始后 3.4 秒和其后 30 秒插值估算线性变化。盘缘宽度以信号中段最近整分钟评估。月心距离和扣去两个月半径仅作粗捕获定位。以上近似用于接收测量校正，仍保留残余时间和频率误差。

## 复现

```powershell
python -m eme_chirp.extract development --download --output artifacts/chirp_redo_dev
python -m eme_chirp.extract evaluation --download --output artifacts/chirp_redo_eval
```

需要可联网下载约半 GB 数据、NumPy 和 SciPy。原始文件进入本地 `artifacts/stockert`。第二条命令对冻结的程序和输入核验后读取六段数据。对应的派生轨迹保存在输出目录中的 `local`，未指定 `--output` 的历史运行保存到 `artifacts/eme_chirp01`。结果目录须为新路径。复轨迹是观测的带限估计，包含信号通道、收发设备、噪声和处理的影响。不要把它称为真实 CIR 标签。
