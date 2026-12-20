# 外部统计评测用 2025 年 9 月 11 日后段观测

[CAMRAS 相关图目录](https://data.camras.nl/lunar-radar/correlated/)发布了 [08:05:44 至 08:12:02 的 Stockert FITS](https://data.camras.nl/lunar-radar/correlated/combined_stockert_radar_2025_09_11_08_05_44-2025_09_11_08_12_02.fits)。感谢 Dwingeloo Radio Telescope、CAMRAS 与 Astropeiler Stockert。按 [CAMRAS 公开资料使用说明](https://www.camras.nl/en/use/public-camras-data/)用于非商业研究，原始文件不分发。这里保存按既有规则处理的权重及测量元数据。[观测摘要](summary.json)中的文件 SHA-256 为下载后记录的复核值。

原开发资料已用同日 05:50、06:25 开始的两段图。08:05 时段未纳入先前离线训练或仿真。在读取这张图的强度矩阵前，已于 f9b2bce 固定[方案](../../../docs/protocols/eme_external01.json)、代码、测试和[台站星历输入](../horizons_sep11/ephemerides.json)。头部时刻与预先指定相同，尺寸为 8192 × 2048，峰值行对应 −10.338 ms，峰与行均值中位数之比约 10.01，未移动行坐标。没有 BUNIT，继续分别使用 q1 和 q2 两种强度解释。

| 千符号/秒 | q1 的均方根频率 / Hz | q2 的均方根频率 / Hz | q1 的 90% 时延 / ms | q2 的 90% 时延 / ms |
|---:|---:|---:|---:|---:|
| 10 | 1.0577 | 0.6739 | 5.900 | 2.600 |
| 20 | 1.0633 | 0.6889 | 5.950 | 2.700 |
| 40 | 1.0727 | 0.7106 | 5.975 | 2.775 |
| 50 | 1.0743 | 0.7160 | 5.980 | 2.820 |

接收端允许使用事先计算的台站几何跨度 5.3873 Hz。上表的经验统计和 [profiles.npz](profiles.npz) 只供生成与审计。仿真不提供该时段真实 BPSK 解码证据。可用装有 Astropy 的 Python 运行 `python -m eme_external.source --output artifacts/external_reextract` 重新获取并分箱。
