# 实测约束下的宽带 EME 离线学习与在线持续均衡

**当前入口**　[论文主线与证据边界](eme_phase5_review.md) · [离线与在线复现](eme_pr_reproduction.md) · [判据](eme_alignment_20261227.md) · [目录导航](eme_pause_20261227.md) · [校准百径万帧](results/eme_integrated_long01/README.md)

[第三阶段判断与结果索引](eme_phase3_review.md) · [双站统计约束评测](results/eme_sep16_confirm01/README.md) · [12 月 16 日历史交接](eme_pause_20261216.md)

2026-12-14，分支 eme-measured-continual-eq，从 7cb27c0 分出。研究点一沿用[已发表的月面反射模型](https://jeit.ac.cn/cn/article/doi/10.11999/JEIT251028?viewType=HTML)，本分支只处理接收端。旧实验、判据与确认结论保持原义。

## 当前入口

- [最新研究判断与论文边界](eme_phase2_review.md)和[当前接收机与最小调用](eme_receiver.md)
- [原在线接收机的冻结后留出实测](results/eme_stockert_transfer01/README.md)与[帧边界复抽头传递的开发回放](results/eme_bridge_dev01/README.md)分开报告。
- [第一阶段评审](eme_stage_review.md)中的部分已知卷积、四簇导频和慢变量重置保留为起点。
- 录音由 [CAMRAS](https://www.camras.nl/) 的公开数据站链接。其[公共数据使用说明](https://www.camras.nl/en/use/public-camras-data/)另列默认非商业许可。对于未单独标明许可的双站 FITS 衍生数据，保留来源及贡献方署名，按非商业研究用途处理。Zenodo 波形适用其记录中的 CC BY 4.0。

## 研究目标

第一研究点给出准镜面回波、漫散射拖尾和多普勒扩展。第二点研究在这一类长记忆时变信道中，离线从地月地观测学习时延和多普勒的联合先验，在线利用接收波形与有限已知符号跟踪当前状态，恢复未知数据。先假定已完成粗同步，公共频偏和各时延的差分频移分开处理。

- 首帧起报告数据误码率、达到稳态的速度、长时表现、变化后的恢复和计算代价。允许快速收敛。原有自身改善检验按原协议保留。
- 同波形比较有无离线先验、有无跨帧历史，以及保留相同边缘分布时联合结构的增量。须区分实测波形回放、实测统计约束仿真、理想可知信道参照。
- 历史 P5 支持相对老化初值加当前导频的优势扩大，不能单独说明离线训练贡献。P12 开发中神经分支的硬判决收益仍不稳定。当前导频更新只有 224−116=108 行完全已知卷积观测，对应 117 个复抽头，先验有明确的应用位置。
- [Kalman 跟踪与均衡](https://asl.epfl.ch/wp-content/uploads/publications/journal_articles/tsp_may_2002.pdf)、[估计误差统计学习](https://doi.org/10.1109/JSAC.2021.3087224)、[多动态神经跟踪](https://ieeexplore.ieee.org/document/9685798)已有先例。待验证的贡献是月面回波中随时延变化的频散结构对跨帧信息有效期及检测性能的作用。学习方式可为统计估计，神经权重在线更新可选。

## 观测来源与离线学习

感谢 [CAMRAS Dwingeloo Radio Telescope](https://data.camras.nl/) 及 Stockert 提供[双站月面回波](https://data.camras.nl/lunar-radar/correlated/)。来源站注明多数数据采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。本仓库提供来源、摘要和降采样变换结果，原文件留在本地。文件名、网址、校验和、用途见 [清单](../data/eme/camras/sources.json)。

选用 Dwingeloo 发、Stockert 收的五组联合相关 FITS。2025-06-21 两组与 09-10 一组等权训练，09-11 两组开发。两组同日观测不能当作两天的独立证据。按 FITS 轴坐标取 −11 至 −9 ms 范围内行均值最高点为相对时延零点，避免正延时处重复峰，首格峰频为相对频率零点。按 0.1 ms、0.5 Hz 就近分箱，保留 0 至 11.6 ms。对每列用原坐标 3 至 9 ms 估计背景，先按箱累计差值，再截断负值、归一化。此方法可能受旁瓣、噪底和截断偏差影响。实际分辨率由探测波形和处理决定。

FITS 缺 BUNIT。分别按原值 q1、平方值 q2 对像素加权，两者均为强度代理。三组训练观测的 90% 累积权重时延为 5.7–6.0 ms 与 2.6–2.7 ms。故两种解释分别报告，不能把其中一个直接称为已标定的功率。实数矩阵不含相位，基于它合成的波形只能给出仿真 BER。[统计表](../data/eme/camras/summary.json)中 rms_hz 相对选定零频计算。

另有 [Telkamp、Van Muijlwijk 与 Dijkema，Zenodo 5918529](https://doi.org/10.5281/zenodo.5918529)，CC BY 4.0。2021-12-16 的 1297 MHz 复数 BPSK 收发合录及发射参考已用于波形开发，配对、频移、时延及回波可检出性见下方回放记录。完整发送序列只可用于离线探测或事后评分，禁止将完整互相关得到的真值直接提供给在线算法。

## 复现

Python 3.12，NumPy 2.1.3、SciPy 1.15.3。读取原始 FITS 另需 Astropy，重绘图形需 Matplotlib。原始文件按清单下载至忽略目录 artifacts，已有文件重复校验。只有从 FITS 重新提取时需要 Astropy。

```powershell
python -m measured_eme.observations camras --download
python -m measured_eme.rate_maps
python -m measured_eme.observations zenodo --download
python -m pytest -q -p no:cacheprovider tests/test_measured_eme.py
```

## 已归档开发结果

- [六种接收方法的实测约束仿真](results/eme_measured_dev03/README.md)
- [真实 BPSK 回波回放与短窗预测](results/eme_zenodo_dev01/README.md)
- [相同数据位置的分簇导频、先验与历史消融](results/eme_blocks_dev01/README.md)
- [三档真实回波的离线先验与功率跟踪对照](results/eme_rates_dev01/README.md)
- [前游回波定时与历史门控的实测配对结果](results/eme_onset_dev01/README.md)
- [四档 SNR 受控突变与恢复开发实验](results/eme_switch_dev01/README.md)
- [残余频偏与先验联合校准，含实时性和逐帧曲线](results/eme_calibrate_dev01/README.md)
- [频偏切换下的历史滞后与恢复，以及同晚实测开发回放](results/eme_drift_dev02/README.md)
- [独立在线入口、计时和全帧一致性](results/eme_online_dev01/README.md)

## 第二阶段实测、接收机与外部统计

- [同源拟合与非参数先验强对照](results/eme_fair_dev01/README.md)
- [50 ksymbol/s 双站原始 IQ 的索引与获取](../data/eme/camras/stockert.md)及[双路合并、同步和估噪](results/eme_stockert_capture01/README.md)
- [仅按导频时刻估计时的迟径可见性](results/eme_tail_dev01/README.md)、[帧内软迭代](results/eme_soft_dev01/README.md)、[慢变量和符号尾的增量](results/eme_memory_dev01/README.md)
- [冻结后留出的一长两短三次发射](results/eme_stockert_transfer01/README.md)
- [帧边界复抽头传递](results/eme_bridge_dev01/README.md)、[预测创新与等折扣先验](results/eme_guard_dev01/README.md)
- [逐符号散射、连续频移和随机频率切换](results/eme_stress_dev01/README.md)
- [另一日双站散射观测](../data/eme/sep16/README.md)与[已冻结的独立随机场协议](protocols/eme_sep16_confirm01.json)
