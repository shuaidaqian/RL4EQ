# 折扣的作用比频率积分的差异大多少

**在五日 21 条固定轨迹上，给历史信息适当折扣，两种预测器都在 21 条轨迹上少错。** 当折扣固定为同一训练表时，后验积分相对平稳预测平均少错 4,939 位，差 0.00766 个百分点。2026 年 10 月 11 日平均方向相反，没有达到预定的全部要求。

![六项差值及六段实录](paired.png)

[预测推导](../../eme_linear_method.md) · [训练](../eme_linear_fit01/README.md) · [六段原始 BPSK](../eme_linear_real01/README.md) · [预定检验](../../protocols/eme_linear_eval01.json) · [完整结果](tables.md)

| 历史权重 | 后验积分 BER | 平稳预测 BER |
|---|---:|---:|
| 共享训练表 | 5.14552% | 5.15318% |
| 全量传递 | 5.60234% | 5.80254% |
| 分开拟合 | 5.13915% | 5.14711% |

预定六项有三项通过，包括两组折扣增量和平稳全权相对原主方法的差。没有通过的三项都在至少一个日期未保持正向。单独拟合的两份表在这一次恰好相同。后验共享比后验全权少错 294,702 位，平稳共享比平稳全权少错 418,915 位。更复杂的预测计算尚未显示跨日一致优势，仍不能据此断言两者等效。

按同一实测谱构造对照，保持导频、软校准与末级检测一致。公共频率不会停止更新。平稳全权使用同一两系数模型的卡尔曼预测，沿用相同近似观测更新。没有比较全部卡尔曼滤波方法。这里也没有排除精心选择的固定折扣同样有效的可能。

来源为 [2025 年轨迹](../eme_tracks_eval01/)和[2026 年片头轨迹](../eme_october01/README.md)。感谢 CAMRAS 及参与的观测站。每种方法使用 64,512,000 个数据位，来自已研究的 21 条复轨迹、全新配对载荷与噪声。逐段等权，日期只作方向检查。标签在判决后单独计分。

```powershell
python -m eme_linear.run eval audit
python -m pytest -q -p no:cacheprovider tests/test_eme_linear_eval_archive.py
python scripts/report_eme_linear.py eval
python scripts/plot_eme_controls.py eme_linear_eval01
```
