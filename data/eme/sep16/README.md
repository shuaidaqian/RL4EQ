# 九月十六日双站外部统计

感谢 Dwingeloo Radio Telescope、CAMRAS、Astropeiler Stockert 与 Allen Telescope Array 提供[相关后的月面观测](https://data.camras.nl/lunar-radar/correlated/)。原始日期 2025-09-16，起始 13:57:38。[同一时刻的发射元数据](https://data.camras.nl/lunar-radar/2025-09-16/dwingeloo_radar_2025_09_16_13_57_38_1299.500MHz_0.25Msps_ci16_le.sigmf-meta)对应月面探测。使用时保留各方署名，遵照 [CAMRAS 公开数据说明](https://www.camras.nl/en/use/public-camras-data/)，未单独明确许可的材料按非商业研究用途处理。仓库保留衍生统计与校验值。

[提前登记的用途及处理规则](../../../docs/protocols/eme_sep16_sources01.json)于 9ce66af 推送。[三个源文件校验和](sources.json)和[分箱摘要](summary.json)独立于训练目录。Stockert 原始文件此前已在本地。这一天的三张图均未进入本分支的接收机训练表或开发仿真。不将三张同日观测视为三个独立观测日。

| 接收 | 原峰 / ms | 峰与中位行均值比 | 10 k 的 90% 时延 / ms | 50 k 的 90% 时延 / ms |
|---|---:|---:|---:|---:|
| Stockert | −10.327 | 4.68 | 5.5 / 2.9 | 5.64 / 3.24 |
| ATA 0 | −10.331 | 2.11 | 5.4 / 3.6 | 5.98 / 3.98 |
| ATA 1 | −10.331 | 1.82 | 5.5 / 3.7 | 6.66 / 4.46 |

每格依次为原值权重和平方权重的结果，缺少 BUNIT，不能称为标定功率。三张图都无需循环移位，同一速率下按原 [profile](../../../measured_eme/observations.py) 分箱。两种速率的首格宽度不同，频率参考和截断偏差也可能不同。ATA 信号较弱，应关注背景扣除后截断的作用。仅允许外部评测的信道生成器读取，不能把散射图生成的 BER 当成真实比特实测。

复核原始文件需 Astropy 和 NumPy。在根目录运行 `python -m eme_sep16.extract --download --output artifacts/sep16_repro`。已有文件先校验哈希。复核数值时比较解压后的矩阵，归档压缩字节可能因软件版本不同而改变。
