# v2 递归 Bayes 与传统均衡器的严格同条件对照（2026-11-29）

## 状态

开发对照，**不是确认**。6 个新开发 seed（252003–252008）× 4 SNR × 512 帧，共 49,152 行。所有方法共享同一 episode、逐帧接收波形、acquisition CIR/CFO、初始 tail 与合法 Adapt Pilot；传统方法不读神经网络、不读 Data/Reward 标签。递归 Pilot 使用冻结模型、AR(1)、process_noise=0、circular_all、因果时序。

- 脚本：[`scripts/compare_v2_traditional.py`](../../../scripts/compare_v2_traditional.py)
- 协议：[`v2_traditional_comparison_dev_20261129.json`](../../protocols/v2_traditional_comparison_dev_20261129.json)
- 结果：[`comparison_6x512.json`](comparison_6x512.json)、逐帧行 [`comparison_6x512.jsonl`](comparison_6x512.jsonl)
- 公平性自动检查通过：同一帧波形哈希一致；传统方法 `uses_neural_network=False`、`uses_reward_or_data_labels=False`。

## 结果（Data BER）

| SNR | 递归 Bayes Pilot | LMMSE-FIR | DFE-RLS | SC-FDE-MMSE |
|---:|---:|---:|---:|---:|
| 0 dB | **0.127906** | 0.445585 | 0.438886 | 0.500408 |
| 5 dB | **0.039608** | 0.180468 | 0.185783 | 0.500179 |
| 10 dB | **0.005478** | 0.046086 | 0.042971 | 0.500001 |
| 15 dB | **0.000989** | 0.023384 | 0.018071 | 0.499922 |

session 级配对差（传统 − 递归，正值表示传统更差；6 个 seed）：

| SNR | LMMSE | DFE-RLS | SC-FDE |
|---:|---:|---:|---:|
| 0 dB | +0.3177 (6/6 正) | +0.3110 (6/6) | +0.3725 (6/6) |
| 5 dB | +0.1409 (6/6) | +0.1462 (6/6) | +0.4606 (6/6) |
| 10 dB | +0.0406 (6/6) | +0.0375 (6/6) | +0.4945 (6/6) |
| 15 dB | +0.0224 (6/6) | +0.0171 (6/6) | +0.4989 (6/6) |

- 递归 Bayes 在四 SNR 均显著优于两种强传统基线；差距在低 SNR 约 3.4–3.5 倍，15 dB 约 18–24 倍。
- SC-FDE-MMSE 未做 CFO/相位补偿，BER 接近随机，仅按历史口径作弱对照。
- 逐帧成本：递归约 71–73 ms；LMMSE 约 303–311 ms；DFE-RLS 约 845–862 ms；SC-FDE 约 1 ms。

## 限制

- 512 帧只覆盖 early 窗口 `[64,256)`，不覆盖 plateau/late/hold；本对照只回答“同条件绝对 BER 排序”。
- 6 个开发 seed，不能替代独立确认；不作方法改进或新主张的确认。
- 传统方法使用同一 acquisition CIR 与估计噪声；DFE-RLS 内部判决反馈属于其算法本身。
