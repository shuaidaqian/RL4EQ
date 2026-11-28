# P5 四 SNR 独立确认（已完成）

状态：**completed**，2026-11-23 10:42 启动，2026-11-29 07:35 完成。协议与判据见 [`docs/protocols/p5_confirmation_20261123.json`](../../protocols/p5_confirmation_20261123.json) 和 [P5 框架草案](../../protocols/p5_confirmation_framework_draft_20261123.md)。

## 最终结果（2026-11-29）

- 审计：四组 `completed`，共 18,527,739 行，帧/臂/波形配对与有限值检查 0 问题（[audit.json](audit.json)）。
- **主族确认**：四 SNR 相对匹配当前 Pilot 的增量均为正，Holm p ≤ 1.3e-27。均值（0/5/10/15 dB）：
  +0.01213 / +0.01012 / +0.00494 / +0.00069。
- **次族未确认**：0/5 dB 自身改善（最小效应 0.005 绝对）未通过；观测自身变化为 +0.00152 / +0.00342（正值表示 BER 上升），Holm p = 1。
- **保持未确认**：TOST 在四个 SNR 均未达到等价，p = 0.263 / 0.347 / 0.982 / 0.992（Holm = 1）；区间宽度大于边界。
- **绝对 BER**（session 均值，early/plateau/late/hold）：
  - 递归 Pilot：0.1268/0.1284/0.1255/0.1277（0 dB），0.0360/0.0395/0.0401/0.0405（5 dB），0.00442/0.00507/0.00527/0.00577（10 dB），0.00071/0.00088/0.00091/0.00091（15 dB）；
  - 当前 Pilot 与 Frozen 在各 SNR 均显著更差，Frozen 晚段退化最大。
- 递归 Pilot 的绝对 BER 全 SNR 最低，但自身 early→plateau 略升；相对当前 Pilot 的优势扩大因此成立，而“四 SNR 自身改善/饱和保持”目标仍未达成。
- 相对 Frozen 的优势（描述）为 +0.0393/+0.0544/+0.0619/+0.0521，主要由 Frozen 退化放大，不替代自身改善。
- 分析脚本首次版本按数组顺序映射臂，发布前发现并修正为显式映射；错误结果未进入报告（[REPORT.md](REPORT.md) 已注明）。

完整报告：[REPORT.md](REPORT.md)；统计：[analysis.json](analysis.json)；协议：[p5_confirmation_20261123.json](../../protocols/p5_confirmation_20261123.json)。

## 设计

- 三臂：`frozen_acquisition`、`current_pilot_aged_ar1`、`recursive_pilot_ar1`；同一 checkpoint、同波形。
- 每 SNR 11,719 帧；四个 SNR 用互不重叠的新 seed（250001–250700 中选出 527 个）：
  - 0 dB：269，5 dB：69，10 dB：73，15 dB：116。
- seed 按保持窗 `[8192,11719)` 相对平台窗的真实 ESNR 漂移匹配零均值对称目标；只使用信道生成器，不读取 BER。
- 运行实现：三臂 batch 前向 + CUDA Graph（`--accel graph`）、`--minimal-diagnostics`（schema 4）、checkpoint 间隔 512 帧。
- 启动前证据：三臂 1,024 帧等价性（BER 逐帧一致、logits 差 ≤3.2e-6）、11,719 帧三臂预检（35,157 行完整、波形 0 错配）、1,024 帧中断续跑验证、全量 359 tests passed。

## 输出

| SNR | 实验名 | 主 JSON | 原始流（本地，不进入 Git） |
|---:|---|---|---|
| 0 | `p5_confirmation_snr0_20261123` | `snr0.json` | `snr0.jsonl` |
| 5 | `p5_confirmation_snr5_20261123` | `snr5.json` | `snr5.jsonl` |
| 10 | `p5_confirmation_snr10_20261123` | `snr10.json` | `snr10.jsonl` |
| 15 | `p5_confirmation_snr15_20261123` | `snr15.json` | `snr15.jsonl` |

启动与续跑：`scripts/run_p5_confirmation_20261123.ps1`；完成后四个实验的 registry 状态由 `scripts/finalize_registry.py` 置为 completed。

## 预登记分析

- 主族：四 SNR `adv_current = (B−O)_plateau − (B−O)_early`，Holm，双侧 α=0.05。
- 次族：0/5 dB `own_gain = O_plateau − O_early` 超过 0.005 绝对最小效应，单侧 Holm。
- 第三族：保持 `O_hold − O_plateau` 的 TOST（0/5 dB 0.002 绝对；10/15 dB 10% 相对），Holm。
- 描述性：`adv_frozen`、10/15 dB 自身改善、真实 ESNR 漂移；10/15 dB 自身改善仍受开发门槛限制，不宣称确认。
- 工具：`scripts/audit_p5_confirmation.py`（完整性）与 `scripts/analyze_p5_confirmation.py`（统计）。两者均流式读取，不在内存中保留全部逐帧数据。

## 无人值守运行（24 小时）

- **2026-11-26 10:17 起取消时段限制，改为全天连续运行**。当前由 [`scripts/run_p5_confirmation_detached.ps1`](../../../scripts/run_p5_confirmation_detached.ps1) 监督；状态文件 `detached_status.json`，日志 `run_detached.log`。
- 按时段运行的 `run_p5_confirmation_scheduled.ps1` 与 `scheduled_status.json` 保留为历史记录，不再使用。
- 重启/关机后重新运行 detached 监督脚本即可自动续跑；不换 seed、不覆盖结果。

### 历史：按时段运行（2026-11-24 00:06 至 2026-11-26 10:17）

- 由独立（detached）监督进程 [`scripts/run_p5_confirmation_scheduled.ps1`](../../../scripts/run_p5_confirmation_scheduled.ps1) 执行；关闭 Claude 会话不影响运行。
- **运行时段：每天 08:00–24:00；00:00–08:00 暂停**，不影响夜间休息。到 23:58 左右监督进程用 `timeout` 停止接收并在次日 08:00 自动 `--resume`。
- 当前状态文件：`scheduled_status.json`（`state` / `experiment` / `next_resume_local` / `updated_local`），日志 `run_scheduled.log`。
- 按 16 h/天计，约 5 GPU 日的确认需要约 **7–8 个日历日**。
- 监督进程会跳过已完成实验；对 `running`/`failed`/`interrupted` 的实验自动 `--resume` 重放已有前缀后继续；每个实验成功后调用 `finalize_registry.py`。
- 机器重启、休眠唤醒或进程被杀后：重新运行同一监督脚本即可继续，不会覆盖已有结果、不换 seed。
- 2026-11-24 00:05 在 0 dB 约 61.9 个 session 处按 24:00 时段暂停；主 JSON 与 JSONL 行数一致（2,176,833），次日 08:00 续跑。

## 中断与恢复

- 任一实验中断：保留主 JSON/JSONL 与 registry；使用相同参数加 `--resume` 续跑，不覆盖、不换 seed。
- 若主 JSON 的 `row_count` 小于 JSONL 行数（写入间隙被杀），将 JSONL 截断到 `row_count` 行后再续跑；丢失的帧会在重放前缀时重算。
- 不自动补 seed、不基于中途 BER 停止或延长。

## 报告

全部四个实验 `completed` 且审计通过后，运行审计与预登记分析，生成会话级结果、精确 p 值/区间与最终报告；在此之前不发布部分确认结论。
