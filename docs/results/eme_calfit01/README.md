# 同一搜索预算下的离线校准

两种先验独立训练都选中了相同的参数表。**公共历史折扣 β 为 0.75，软反馈校正 α 随捕获估噪由低到高取 0、0、0.5、1。** 只允许 α 变化时得到同一张表。只允许 β 变化时退化为全局常数 (1, 0.75)。联合训练也选到了这张共用表。

[训练方法](../../eme_calibration_method.md) · [全部 24 组计数](tables.md) · [独立穷举](../../../tests/test_eme_calfit_archive.py) · [冻结评估协议](../../protocols/eme_caleval01.json)

## 数据和解释

采用 CAMRAS、Dwingeloo 与 Astropeiler Stockert 的 [2025 年 9 月 10 日探测轨迹](../eme_tracks_train01/)，每段另配独立合成 BPSK 和噪声，四档各 192 帧。只在前 8 段上用真实数据位离线计数，后 3 段也在训练日且参与过谱估计，仅用于诊断。两种先验每种都评估同样的 12 个组合。在线测量仅包括接收样本与合法已知符号。

| 先验 | 前 8 段最佳常数 | 前 8 段联合分档 | 后 3 段最佳常数 | 后 3 段联合分档 |
|---|---:|---:|---:|---:|
| 实测谱 | 5.16891% | 5.15448% | 5.00200% | 4.98301% |
| 均匀环 | 5.21520% | 5.20721% | 5.02692% | 5.01121% |

这一轮优化的是四档合并后的总误码数。分档只有一项自由度带来可见选择差异。不同名称选到同一参数时，它们的误码结果应完全相同，不能重复计作支持证据。已部署的接收器在低估噪两档的 β 为 0.5，保留原表进入外部回放。此处不根据训练日结果替换主方法。

```powershell
python -m eme_calibration.run fit audit
python -m pytest -q -p no:cacheprovider tests/test_eme_calfit_archive.py
python scripts/report_eme_calibration.py fit
```
