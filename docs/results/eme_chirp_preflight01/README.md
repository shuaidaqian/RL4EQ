# 公开调频探测记录的可用性预检

感谢 Thomas Telkamp、Dwingeloo Radio Telescope、CAMRAS 与 Astropeiler Stockert。使用 [发射参考](https://data.camras.nl/lunar-radar/tx_signals/zadoff-chu-fs250000-fzc50000-l1500007-q1201-30sec-1x.sigmf-meta)与[双站接收记录](https://data.camras.nl/lunar-radar/2025-06-21/stockert_eme_2025_06_21_08_48_35_1299.500MHz_0.25Msps_ci16_le.chan0.sigmf-meta)。按 [CAMRAS 使用说明](https://www.camras.nl/en/use/public-camras-data/)用于非商业研究，不分发原始样本。首个同名 08:47:23 文件只有 6 秒，本次取下一次 08:48:35 的 36 秒记录中 30 秒发射段。仅开发用途，不改变研究点一。

250 kHz 发射参考每五点相同。取每个符号首样本并除以 32767，共 1,500,000 个复数。与根 1201、长度 1,500,007 的 Zadoff–Chu 序列前缀逐点差的最大模约 4.36×10⁻⁵。延迟一个符号使解调后频率增加 40.03315 Hz。对接收记录第 0 通道作五点平均并乘发射参考的共轭。以整段资料估算起始采样与峰频率，选择相对峰 −5 至 +575 个时延。峰 2426 Hz 含定时及频率偏移，不能直接作公共频偏。

仅从偶数序号的解调样本估计各时延附近的傅里叶系数，在奇数时刻预测。以 1 减残差能量与观测能量之比计分。每个时延保留 ±6 Hz 时为 0.4867，所有中心再偏移 20 Hz 为 −0.1050。[八档半宽及文件摘要](audit.json)。由于同步、频率中心及测试带宽的探索使用过本段信息，此结果仅说明可分辨的频率结构值得后续验证。抽头中仍含接收噪声和仪器响应。这里没有 BPSK 误码结果，也没有独立验证信道轨迹。

复核运行 `python scripts/audit_eme_chirp.py --download --output artifacts/chirp_audit.json`。后续在其他时段分离校准与检验，比较空白段、错频和复抽头重构，再考虑用同一复轨迹承载多种已登记的虚拟数据。
