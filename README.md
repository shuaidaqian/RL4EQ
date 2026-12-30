# 实测统计约束下的宽带地月地持续均衡

**分支 `eme-neural-prior-abc`**　[五轮 A、B、C 对照与结论](docs/eme_abc/README.md) · [离线交互页](docs/eme_abc/compare.html) · [可读总图](docs/eme_abc/summary.png) · [计数和 BER](docs/eme_abc/summary.csv) · [按帧调用与归档复核](docs/eme_abc/reproduce.md)

在原有 PR-J 持续跟踪上，按帧使用邻近复抽头做校正比单次修正捕获功率更值得研究。仿射校正可获得大部分收益。仿真预训练尚未稳定超过同样预算的实测直训。以上是本分支的实验结论，下面保留原分支的历史研究入口。

[论文创新点与章节方案（待对齐）](docs/eme_paper/README.md) · [研究点二结论与论文主线](docs/eme_phase5_review.md) · [离线复建与结果复算](docs/eme_pr_reproduction.md) · [独立接收包](releases/README.md) · [在线用法](lunar_pr/README.md) · [数据来源与路线](docs/eme_measured_route.md)

研究目标是**离线训练适应信道，在线持续均衡**。已有月面反射模型提供百径功率参考，公开实测统计用于接收端校准。在线按帧更新公共频率、复信道后验、均衡参数和软尾部。主场景为 50 千符号每秒单载波 BPSK。实时性单列。

- [离线归因](docs/results/eme_projection01/README.md)在同样的更新规则下，校准百径 PR 相对等矩指数 UR 在 76 个实测复轨迹时段均改善。轨迹回放的 BPSK 与噪声为合成。
- [六段原始发射](docs/results/eme_integrated_real01/README.md)的按位 BER 分别为持续 5.61972%、冻结 9.20075%、逐帧重估 9.09898%。六段来自同一天。
- [相同目标帧](docs/results/eme_integrated01/README.md)四档的相对冻结优势随历史增长。[七段连续万帧](docs/results/eme_integrated_long01/README.md)后半维持优势，绝对误码的自然早晚改善未获七段支持。
- [变化与恢复](docs/results/eme_integrated_change01/README.md)分开评价频率、相位、幅度与路径变化。[集中误码诊断](docs/results/eme_event_replay01/README.md)保留了导致日期反向的尾段。
- [按需幅度校正](docs/results/eme_gain_guard01/README.md)记录原始实发代价。[连续 32 次变化](docs/results/eme_gain_stream01/README.md)在七段不重启的接收中对照净误码差与恢复后的判决差异。

[目标与判据](docs/eme_alignment_20261227.md) · [阶段目录导航](docs/eme_pause_20261227.md) · [清理清单](docs/archive/retired_20261227.json)

<details>
<summary>较早阶段的研究记录、历史命令和原判据</summary>

- [完整实测谱七段连续万帧](docs/results/eme_long01/README.md)的后五千帧 BER，双系数 5.3585%，旧端点 5.6754%，逐帧重置 6.9749%。实测信道轨迹配合合成数据。
- [原始 BPSK 回溯](docs/results/eme_transition_real01/README.md)与[三日 55 段实测轨迹回放](docs/results/eme_holdout01/README.md)分开解读。
- [同谱预测对照](docs/results/eme_linear_fit01/README.md)已完成训练，[跨日对照](docs/protocols/eme_linear_eval01.json)与[频率重选](docs/protocols/eme_switching01.json)按原方案复核。

**2026-12-26 [双系数持续均衡](docs/eme_transition_method.md)** · [模型文件与调用](lunar_transition/README.md) · [同日六段原始 BPSK](docs/results/eme_transition_real01/README.md)从 6.1216% 降至 5.6208% · [五日复轨迹开发比较](docs/results/eme_transition_dev01/README.md)从 5.4593% 降至 5.1490%。

**2026-12-22 [跨年九段回放](docs/results/eme_october01/README.md)** · 同波形逐帧重置 6.7579%，持续均衡 5.5742%，同校准手设先验 5.6270%。实测复轨迹，合成载荷与噪声。

[第四阶段进度与结论](docs/eme_phase4_review.md) · [接收机调用](lunar_fast/README.md) · 早期材料 [最新判断与结果索引](docs/eme_phase3_review.md) · [新增实测回放](docs/results/eme_zenodo_holdout02/README.md) · [频率分辨率确认](docs/results/eme_grid_confirm01/README.md) · [原生实现计时](docs/results/eme_native_dev01/README.md)

当前分支 `eme-measured-continual-eq` 承接已发表的月面反射信道建模研究。接收机离线学习时延和多普勒统计，在线以有限导频、当前波形和历史状态恢复数据。按帧处理，实时性另测。

- [研究判断、论文定位与证据边界](docs/eme_phase2_review.md)
- [接收机原理和最小调用](docs/eme_receiver.md)与[数据来源、实验索引和复现](docs/eme_measured_route.md)
- [30 秒和两次短发射的冻结后实测回放](docs/results/eme_stockert_transfer01/README.md)对应[原在线接收机](eme_soft/online.py)
- [复抽头端点传递](eme_bridge/receiver.py)及[真实开发录音](docs/results/eme_bridge_dev01/README.md)、[等强度先验对照](docs/results/eme_guard_dev01/README.md)、[频率变化开发实验](docs/results/eme_stress_dev01/README.md)

下文为历史分支的基线记录。

# RL4EQ：离线学习与在线持续均衡

当前分支 `continual-equalization-v2` 按[第一性原理研究路线](docs/研究点二_第一性原理审视与研究路线_20261119.md)开展新研究，[执行记录](docs/continual_equalization_v2_progress_20261119.md)维护当前状态。`bayes-cir` 已在提交 `9516241` 保存并推送；以下确认结果属于该历史方法，不属于新方法。历史 PEFT/RL 实验在 `peft-experiments` 与 `route-v4-docs` 分支。

## 结论（独立确认 v1）

独立 seed 100001–100010，10 session × 128 帧；开发 seed 全部排除；配置/超参数/checkpoint 运行前冻结。

| SNR | Frozen BER | Bayes BER | ΔBER | 单侧 95% 下界 | Holm p |
|---:|---:|---:|---:|---:|---:|
| 0 dB | 0.2081 | 0.1713 | **+0.03680** | +0.03029 | 1e-5 |
| 5 dB | 0.0479 | 0.0399 | **+0.00803** | +0.00627 | 2e-5 |
| 10 dB | 0.00623 | 0.00426 | **+0.00197** | +0.00146 | 6e-5 |
| 15 dB | 0.000985 | 0.000724 | **+0.000260** | +0.000149 | 0.001 |

- **H1**：四 SNR 等权 `+0.011767`，单侧下界 `+0.010188`，p=`1.26e-7` → 通过。
- **H2**：四 SNR 下界均 >0，10/10 seed 无负向 → 通过。
- **H3**：5/10/15 dB 增长通过；0 dB 按早期收敛/后段饱和+晚窗为正判据（用户 2026-11-07 确认）。

## 方法

- **共享物理状态**：`dd_soft` tail、Pilot 条件 CIR/CFO/相位；Frozen 与 Bayes 一致。
- **贝叶斯递归 CIR**：acquisition 协方差先验 → Adapt Pilot 后验 → Data soft 判决后验；Data 行噪声含符号方差传播；后验协方差跨帧持久并加过程噪声。
- **信息边界**：在线不读 Data 标签/真实 CIR/相位/CFO；Data 标签只做事后评分；Reward Pilot 只做动作后验收。

## 文档

- [研究路线（物理版 v1）](docs/research_route_physical_v1_20261106.md)
- [独立确认归档](docs/results/bayesian_cir_confirmation_v1_20261106/README.md)
- [开发筛查归档](docs/results/bayesian_cir_diag_v1_20261106/README.md)
- [传统基线公平对照](docs/results/traditional_comparison_v1_20261107/README.md)
- [0 dB Data 后验变体](docs/results/diagnose_0db_data_posterior_v1_20261107/README.md)
- [成本 profile](docs/results/profile_bayes_cost_v1_20261107/README.md)
- [warm-start/AMP 扫描](docs/results/profile_bayes_cost_sweep_v1_20261107/README.md)
- [确认协议](docs/protocols/confirmation_physical_v1_20261106.md)
- [全仓文档索引](docs/document_index_20261106.md)

## 复现

```powershell
$env:PYTHONUTF8=1
python -m pytest -q -p no:cacheprovider

python scripts/diagnose_bayesian_cir.py --config configs/eme_long_memory_v2_online_dd_tail_v1.json --checkpoint D:/Research/02_研究点二_神经均衡/pretrained/eme_bce_all_32_20260905_pilot256/model_best.pt --seeds 100001 100002 100003 100004 100005 100006 100007 100008 100009 100010 --frames 128 --process-noise 1e-4 --ridge 1e-2 --device cuda --output docs/results/bayesian_cir_confirmation_v1_20261106/confirmation.json
```

## 边界

- 神经参数微调子主张未成立，不在本快照的确认范围。
- 0 dB 按早期收敛/后段饱和判据（用户 2026-11-07 确认）；5/10/15 dB 保留增长假设；2-seed 变体筛查支持该形状。
- 同帧 EM/block_phase 的 BER 使用同帧更新后的 CIR，与已确认的跨帧因果不同，需单独标注或改为跨帧。
- 成本 profile：模型前向 ≈400 ms、tail 独立前向 ≈400 ms、后验 ≈30 ms；tail 复用逐位一致，总耗时 ≈830→≈435 ms（4.2× 预算）；模型前向是剩余瓶颈，当前不实时。
- 传统基线公平比较为 3×16 开发；Frozen/Bayes 四 SNR 显著优于 CFO+DD-Phase LMMSE/DFE-RLS；`SC-FDE-MMSE` 无相位补偿，仅作弱对照。
- 确认集只运行一次；不得重测或换 seed。

</details>
