# 同谱双系数预测 · 六段原始 BPSK

**两种预测都用训练得到的历史折扣后，平稳点估计比后验积分少错 95 位。** 改为传递全部历史信息时，平稳点估计和后验积分分别多错 21,593 和 16,037 位。两个变化的量级明显不同。

[预测公式与论文](../../eme_linear_method.md) · [统一协议](../../protocols/eme_linear_eval01.json) · [训练日](../eme_linear_fit01/README.md) · [全部七组与分段计数](tables.md) · [逐段摘要](summary.json)

| 预测 | 历史信息权重 | 错误数 / 1,512,192 位 | BER |
|---|---|---:|---:|
| 后验积分 | 原主方案分档 | 84,997 | 5.62078% |
| 平稳点估计 | 原主方案分档 | 84,902 | 5.61450% |
| 后验积分 | 1 | 101,034 | 6.68129% |
| 平稳点估计 | 1 | 106,495 | 7.04243% |

平稳组依然逐帧估计公共频率，用估计均值解调，按固定的两系数转移和创新协方差做预测。两组共用同一实测谱与软判决检测。分开拟合折扣后，这六段的实际分档恰好与共享版本得到相同结果。不能由此推断两份折扣表相同，或精确频率积分可以在其他输入上省略。平稳共享版本四段少错、两段多错，绝对差仅 0.00628 个百分点。

来源为 [2025 年 6 月 21 日原始录波](../../../data/eme/camras/stockert.md)，感谢 Thomas Telkamp、Dwingeloo Radio Telescope、Astropeiler Stockert、CAMRAS 和 NASA/JPL。六段历史开发材料按原始波形、捕获和每帧 224 导频接收。发送参考中 768 个数据位置只用于所有接收判决结束后的事后评分。已逐帧核对[旧主方案](../eme_transition_real01/README.md)。这组只能支持同日回溯描述，未用来改动已冻结的主方法。

```powershell
python -m eme_linear.run real audit
python scripts/report_eme_linear.py real
python -m pytest -q -p no:cacheprovider tests/test_eme_linear_real_archive.py
```
