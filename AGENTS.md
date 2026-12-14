# AGENTS.md

我是中文语境开发者，所有对话和代码注释都用中文。

## 当前开发分支 eme-measured-continual-eq

2026-12-14 用户确认沿用已发表的第一研究点，仅修改研究点二。以公开月面回波支持离线学习和在线持续均衡。允许新增有依据的场景和统计学习算法，实时性单列。按[新分支目标](docs/eme_measured_route.md)报告快速适应、稳态、历史增量与变化后恢复。保留历史信道、判据和结论，禁止把历史证据改作新方法确认。当前分支实验按来源分组，模拟种子先登记，实测开发与独立确认分开。标签隔离规则继续有效。

## 历史开发分支 continual-equalization-v2

- 用户已授权先提交并推送 `bayes-cir`，再在本分支按[第一性原理研究路线](docs/研究点二_第一性原理审视与研究路线_20261119.md)推进研究。历史快照提交为 `9516241`。
- 当前开发状态、实验登记和未完成项见[执行记录](docs/continual_equalization_v2_progress_20261119.md)。新方法尚未独立确认，不得把历史结果归为新方法结果。
- 新目标为四 SNR 的 Online 自身期望 BER 改善与相对 Frozen 优势增长至饱和并保持；允许快速收敛、离线重训及当前 Adapt Pilot 先更新再解码。
- 现有信道/帧/Pilot/SNR 与标签边界保持。噪声主路径使用合法 acquisition 估计；精确噪声仅作隔离参照。所有新实验使用登记的未用 seed，先开发再冻结新确认。
- 可自主推进技术实现、资料核查与开发实验；只有无法据证据解决的研究方向选择才交由用户决定。尚未达到全部目标时如实记录并继续，不得缩小目标后宣称完成。

## bayes-cir 历史快照规范

本项目当前是**物理算法快照** `bayes-cir`；唯一事实源是[研究路线（物理版 v1）](docs/research_route_physical_v1_20261106.md)。

- 核心：离线神经均衡器 + 合法在线贝叶斯物理状态（CIR）适配；相对同源 acquisition-CIR Frozen 的 Data BER 增益。
- 独立确认 v1（seed 100001–100010，10 session × 128 帧）：H1/H2 通过；H3 在 5/10/15 dB 通过；0 dB 按早期收敛/后段饱和判据（用户 2026-11-07 确认）。
- 传统基线公平比较（3 seed × 16 帧，seed 130001–130003；2026-11-19 修正为传统 DD-Phase 以同一 acquisition CFO 初始化）：Frozen/Bayes 四 SNR 显著优于 CFO+DD-Phase LMMSE/DFE-RLS；成本约 422/460/279/791/1.3 ms/帧，当前不实时；见 `docs/results/traditional_comparison_v1_20261107/`。
- 0 dB Data 后验/相位变体（2 seed × 16 帧，seed 140001–140002；2026-11-19 修正 EM 最终 CIR 重解码）：0 dB 是早期收敛/后段饱和+晚窗为正，不是增长；5/10/15 dB 才支持增长；0 dB 按早期收敛/后段饱和判据（用户 2026-11-07 确认）。修正后 EM3 的 0 dB 增益两 seed 同向（`+0.0387/+0.0269`）、EM2 仍偏异质（`+0.0372/+0.0148`），均为 2-seed 开发筛查；block_phase 同向但仅比 soft 高约 0.0018；见 `docs/results/diagnose_0db_data_posterior_v1_20261107/`。
- block_phase 10×64 开发筛查（新 seed 145001–145010，`--timing causal/same_frame`）：block_phase 相对 soft 无可归因增量，causal 四 SNR 配对区间全跨零；0 dB 点估计 `+0.0039` 约需 40+ session，不升级为正式变体。block_phase 绝对 Bayes 增益在 0/5/10 dB 成立且不劣于 soft。same_frame（同帧重解码）绝对增益更高但不属已确认时序，两种时序分开报告。见 `docs/results/block_phase_dev10x64_v1_20261107/`。
- 成本：模型前向 ≈400 ms、tail 独立前向 ≈400 ms、后验 ≈30 ms；tail 复用逐位一致，总耗时 ≈830→≈435 ms（4.2× 预算）；模型前向是剩余瓶颈，当前不实时。warm-start/AMP 扫描（2026-11-19 修正为因果时序）显示 AMP 无加速、warm-start 4 只在 5 dB 略好（0/10/15 dB 退化）、warm-start 2 四 SNR 全退化，只有 8 满足四 SNR 不退化；见 `docs/results/profile_bayes_cost_v1_20261107/` 与 `docs/results/profile_bayes_cost_sweep_v1_20261107/`。
- **不宣称在线神经参数微调**；该子主张在开发中未成立，不在本快照的确认范围。
- 历史 PEFT/RL/子空间实验保留在 `peft-experiments` 与 `route-v4-docs` 分支；本快照不保留其脚本与文档。

## 不可放松的约束

- 在线只读：已接收波形、Adapt Pilot 已知符号、模型 soft 输出、Pilot 驱动的 CIR/CFO/相位/tail 估计。
- 禁止在线读取：Data 标签、真实 CIR/相位/CFO、Reward Pilot 回流内循环、未来帧标签。
- Adapt Pilot 用于更新；Reward Pilot 只做动作后验收；Data 标签只做事后评分。
- 不改信道配置：1024 符号帧、116 符号记忆、prefix Pilot=256（Adapt=224/Reward=32）、0/5/10/15 dB。
- Frozen 与 Bayes 同源 checkpoint、同 dd_soft tail 规则、同波形；神经权重两臂冻结。

## 复现与测试

```powershell
$env:PYTHONUTF8=1
python -m pytest -q -p no:cacheprovider
```

物理确认命令见[路线第 6 节](docs/research_route_physical_v1_20261106.md#6-复现)。

传统基线公平对照：

```powershell
python scripts/compare_traditional_baselines.py --config configs/eme_long_memory_v2_online_dd_tail_v1.json --checkpoint D:/Research/02_研究点二_神经均衡/pretrained/eme_bce_all_32_20260905_pilot256/model_best.pt --seeds 130001 130002 130003 --frames 16 --device cuda --output docs/results/traditional_comparison_v1_20261107/comparison.json
```

0 dB Data 后验变体：

```powershell
python scripts/diagnose_0db_data_posterior.py --config configs/eme_long_memory_v2_online_dd_tail_v1.json --checkpoint D:/Research/02_研究点二_神经均衡/pretrained/eme_bce_all_32_20260905_pilot256/model_best.pt --seeds 140001 140002 --frames 16 --device cuda --output docs/results/diagnose_0db_data_posterior_v1_20261107/variants_2x16.json
```

成本 profile：

```powershell
python scripts/profile_bayes_cost.py --config configs/eme_long_memory_v2_online_dd_tail_v1.json --checkpoint D:/Research/02_研究点二_神经均衡/pretrained/eme_bce_all_32_20260905_pilot256/model_best.pt --seeds 160001 --frames 8 --device cuda --output docs/results/profile_bayes_cost_v1_20261107/profile.json
```

## 证据边界

- 开发 seed 90001–99010、130001–130003、140001–140002、145001–145010 与确认 seed 100001–100010 已使用；不得重测或并入确认。
- 0 dB 按早期收敛/后段饱和判据（用户 2026-11-07 确认）；5/10/15 dB 保留增长假设；2-seed 变体筛查支持该形状。
- 同帧 EM/block_phase 的 BER 使用同帧更新后的 CIR，与已确认的跨帧因果不同，需单独标注或改为跨帧。
- 成本 profile：模型前向 ≈400 ms、tail 独立前向 ≈400 ms、后验 ≈30 ms；tail 复用逐位一致，总耗时 ≈830→≈435 ms（4.2× 预算）；模型前向是剩余瓶颈，当前不实时。
- 传统基线公平对照为 3×16 开发（seed 130001–130003）；传统方法使用代码默认实现，未加载 clean 分支未包含的 frozen calibration；`SC-FDE-MMSE` 无相位补偿。
- 开发筛查不等于确认；不得把开发结果写成确认。
