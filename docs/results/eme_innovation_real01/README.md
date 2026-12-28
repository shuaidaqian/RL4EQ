# 原始录波上是否会误清历史

**在六段原始双站 BPSK 中，两种判别均未触发。** 原接收器的三个历史版本逐位一致，变频接收器的三个版本也逐位一致。两套父接收器的判决摘要和逐帧误码分别复现[此前的原始录波回溯](../eme_switch_real01/README.md)。

[导频证据与状态更新](../../eme_innovation_method.md) · [试验约定](../../protocols/eme_innovation01.json) · [逐段统计](summary.json) · [逐位复算](../../../tests/test_eme_innovation_real_archive.py)

| 频率处理 | 未加入清除规则 | 按重选清除 | 按信道证据清除 | 最大重选概率 | 最大对数证据差 |
|---|---:|---:|---:|---:|---:|
| 原同频联结 | 84,997 | 84,997 | 84,997 | 0.38125 | −30.5880 |
| 两侧变频联结 | 85,161 | 85,161 | 85,161 | 0.39468 | −30.6312 |

三列为 1,512,192 位中的误码数。除去每段无历史的首帧，共有 1,963 个可能触发的时刻。重选规则的阈值为 0.5，导频规则的对数证据阈值为 ln(49) 约 3.892。没有用这批记录设置阈值。两个父接收器在自然录波上的差异为 164 个误码，来源是跨帧频率处理。

[CAMRAS、Dwingeloo 与 Astropeiler Stockert 的观测与署名](../../../data/eme/camras/stockert.md)。保留原同步、捕获估噪、帧长和遮蔽位置，不添加噪声和人工事件。六段处于同一观测日，集中在同一估噪档。零次触发只说明本批录波的历史清除操作没有造成额外代价。没有真实事件标签，无法估计总体误警概率或真实变化的漏检率。

```powershell
python -m eme_innovation.run check-real
python -m pytest -q -p no:cacheprovider tests/test_eme_innovation_real_archive.py
```
