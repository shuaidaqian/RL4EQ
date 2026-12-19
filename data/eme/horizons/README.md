# 用台站和观测时间配置接收端的频率尺度

本目录只计算一个用于选择接收先验的外部条件量。协议、观测时段和站点参数见 [eme_geometry01.json](../../../docs/protocols/eme_geometry01.json)。接收机继续使用原实测时延与多普勒统计及原有传播模型。训练图和接收记录的许可、处理与署名沿用 [CAMRAS 资料](../../../docs/eme_measured_route.md)。感谢 Dwingeloo Radio Telescope、CAMRAS、Astropeiler Stockert、Allen Telescope Array 与 NASA/JPL。

## 如何计算

依据 [Taylor 的月球天平动与频率展宽推导](https://wsjt.sourceforge.io/EME2010_K1JT.pdf)，单站月盘两侧的最大频差为 4fRω/c。对两个地面站分别求月固坐标中指向地面站的单位向量 u₁ 和 u₂。远场一阶近似下，散射点引起的附加路程与其位置向量在 u₁+u₂ 上的投影有关。对月盘两侧取差，采用几何尺度

    B = 2 f R ‖d(u₁+u₂)/dt‖ / c

同站时回到单站式。B 用 Hz 表示，是盘缘的几何跨度估计，实际能量主要集中在中心区域，不能把 B 当成均方根宽度。这里忽略两端光行时差造成的数秒时标差异、非球形和视场遮挡。用同一时刻的两站表值估算相对尺度，不能据此进行精密测距或确定接收机瞬时频偏。

- [JPL Horizons 手册](https://ssd.jpl.nasa.gov/horizons/manual.html)中的观测量 14 提供地面站在月面的星下点经纬度。[接口](https://ssd-api.jpl.nasa.gov/doc/horizons.html)采用 Moon 301、地面自定义观测点、1 分钟间隔。由经纬度还原三维单位向量再作中心差分，避免经度跨界。月球平均半径按 [JPL 数据](https://ssd.jpl.nasa.gov/sats/phys_par/sep.html)取 1737.4 km。
- 地理坐标来自 [Dwingeloo](https://airmass.org/observatories/dwingeloo)、[Stockert](https://www.kuladig.de/Objektansicht/KLD-306519) 和 [SETI 的 ATA 台站资料](https://www.seti.org/sites/default/files/2020-06/ATA%20Interface%20Document%20V1.0.pdf)。东经、北纬为正，高程用 km。时刻取资料中日期与相对时间，2021 年使用 SigMF captures 中的近似 UTC，[发布方](https://doi.org/10.5281/zenodo.5918529)说明该时钟未精确同步。
- [星历字段、请求与原始响应摘要](ephemerides.json)及[计算结果](summary.json)可离线复核。训练三图的 B 依次为 18.080、15.302、16.637 Hz。2021 年 12 月 16 日 21:21 UTC 为 31.115 Hz，后移一小时约 30.561 Hz。2025 年 6 月 21 日 11:32 UTC 为 7.894 Hz，前后五分钟约 8.298 至 7.489 Hz。两种中心差分半窗 1 和 5 分钟的结果在所列时刻相差不到 0.01 Hz。时标偏差和差分步长是两类不同的不确定性。
- [分图统计](separate.npz)为原训练观测的 20、40 千符号/秒分箱。原来的等权平均不能表达三张图各自的盘缘宽度，故用相同处理逐图导出，并核对等权平均复现原表。10 千符号/秒直接用原分图，50 千符号/秒只用 obs2，排除与 Stockert 目标 BPSK 同日的训练图。

重新获取星历可运行 `python -m eme_geometry.horizons --output artifacts/horizons_repro`。重建分图需本地已校验的原 FITS 和 Astropy，运行 `python -m eme_geometry.training --output artifacts/separate_check.npz`。仅读取已归档表时无需 Astropy 或联网。
