# 六段原始 BPSK 对离线校准表的回溯

[CAMRAS、Dwingeloo 与 Astropeiler Stockert 实录](../../../data/eme/camras/stockert.md) · [同预算训练](../eme_calfit01/README.md) · [全部 15 列及逐段差](tables.md) · [预定评估](../../protocols/eme_caleval01.json)

| 先验 | 训练常数 BER | 联合分档 BER | 少错位数 | 各段等权常数 BER | 各段等权分档 BER |
|---|---:|---:|---:|---:|---:|
| 实测联合谱 | 5.68836% | 5.62078% | 1,022 | 5.20015% | 5.14359% |
| 指数时延均匀环 | 5.78842% | 5.71945% | 1,043 | 5.32971% | 5.26136% |

**这些录波只覆盖估噪中心 0.34290 对应的一档。** 六段估计均在 0.269 到 0.451 附近。两种先验下，离线最佳公共常数均为 (α, β) = (1, 0.75)，联合分档在这批录波中均调用 (0.5, 0.75)。因此这里实际比较的是在 β 固定时改变 α 的效果。每段独立汇总均有改善，尚不能从这 6 段单独证明多档切换优于所有固定参数。

原接收器在本档也用 (0.5, 0.75)，逐帧误码、频率和迭代诊断均复现。实测联合谱和环先验也在同一档、同一参数下配对。结果只适用于这些已经回放过的录波。每段独立捕获，6 段共 1,512,192 个评分位，其中最长一段贡献约 74%。同一天、相邻时段不能当作多个独立日期。

```powershell
python -m eme_calibration.run real audit
python scripts/report_eme_calibration.py real
python -m pytest -q -p no:cacheprovider tests/test_eme_calreal_archive.py
```
