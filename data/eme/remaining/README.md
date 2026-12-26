# 新时段确认的取样边界

[目录快照](../camras/bpsk_catalog.json)来自 CAMRAS 公开的 [2025-06-21](https://data.camras.nl/lunar-radar/2025-06-21/)、[2025-09-10 至次日上午](https://data.camras.nl/lunar-radar/2025-09-10/)和 [2025-09-16](https://data.camras.nl/lunar-radar/2025-09-16/)。感谢 Thomas Telkamp、CAMRAS、Dwingeloo Radio Telescope、Astropeiler Stockert 与提供几何信息的 NASA/JPL [Horizons](https://ssd.jpl.nasa.gov/horizons/manual.html)。沿用[站点使用说明](https://www.camras.nl/en/use/public-camras-data/)及此前关于非商业研究和不再分发原始数据的处理。

[固定清单](selection.json)与[程序](../../../eme_holdout/catalog.py)随 02dd924 在新接收波形下载前推送。只选用同一[发射参考](https://data.camras.nl/lunar-radar/tx_signals/zadoff-chu-fs250000-fzc50000-l1500007-q1201-30sec-1x.sigmf-meta)的 50 千符号每秒、30 秒、根 1201 的 Zadoff–Chu 探测。以记录内的 UTC 日期分组。9 月 11 日的数据位于 9 月 10 日目录内。

| 观测日期 | 同参考 | 已有提取清单 | 标称时长不足或缺双路 | 新清单 |
|---|---:|---:|---:|---:|
| 6 月 21 日 | 13 | 7 | 1 | 5 |
| 9 月 10 日 | 11 | 11 | 0 | 0 |
| 9 月 11 日 | 41 | 4 | 0 | 37 |
| 9 月 16 日 | 23 | 8 | 2 | 13 |
| 共计 | 88 | 30 | 3 | 55 |

6 月 21 日 08:47:23 与 9 月 16 日 13:20:15 的两路接收文件目录大小均为 5.7 MiB，约 6 秒，不满足原提取器 33 秒最低要求。9 月 16 日 14:33:48 没有匹配的一对 Stockert 接收文件。两批旧记录见[早期登记](../../../docs/protocols/eme_chirp_sources01.json)和[训练与验证划分](../../../docs/protocols/eme_tracks01.json)。新的 55 个时段覆盖三个已有观测日，台站、日期和相邻时段的传播特征可能相关。

## 四种补充对照

[预定方案](../../../docs/protocols/eme_holdout01.json)比较的主方法及原有七种对照沿用[五日开发实验](../../../docs/results/eme_transition_dev01/README.md)。[新增四种先验](../../../eme_holdout/controls.py)与主方法使用相同的双系数更新、帧间折扣、频率尺度、噪声估计和末级检测。这些对照只用于接收机设计。

1. 解析可分先验保留 1 ms 指数时延，令高斯多普勒标准差随站点几何全宽 $W$ 按 $W/8$ 变化。原固定手设先验仍保留为单独的对照。
2. 解析环带保留 1 ms 指数时延。参考 [Margot 等关于月面时延与频移坐标的说明，IEEE TGRS 2000，第 II.A 节](https://seti.ucla.edu/jlm/publications/Margot00.ieeegrs38.lunar_DEMs.pdf)，以近似球面和同一时延环内均匀方位作简化。若 $\tau=2R(1-\cos\theta)/c$，令 $u=c\tau/(2R)$，则归一化投影半径为 $\sqrt{u(2-u)}$，环内多普勒取 $(W/2)\sqrt{u(2-u)}\cos\varphi$。每个时延 512 个等距方位，按相邻频格线性分摊。同步前留一格，近镜面首两格取半符号时延，半径取 1737.4 km。
3. 实测功率配环带仅替换上述时延权重，采用训练日时延功率，检查在已知时延边缘的条件下引入实测条件频谱的作用。
4. 条件二阶矩保留训练日各时延功率和频率相对零点的二阶矩，按同一离散支持上的零均值高斯族重建，舍去不对称和更细的谱形。与边缘乘积对照结合，可分析是否需要整个联合谱。

几何环带的均匀方位仅是接收机参照，未对月面地形、散射材料或已发表的信道模型重新估计。
