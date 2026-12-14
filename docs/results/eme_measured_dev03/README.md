# CAMRAS 约束开发筛查 03

2026-12-14。实测联合强度加随机复相位与格内随机频移合成 BPSK 时变信道，无额外公共同步误差。采样率 10 kHz，帧长 1024，更新导频 224，保留 32 个未知验收位，只评分后 768 个符号。4 个模拟会话分别套用两张开发矩阵，配对复用到 q1/q2 和四个 SNR。32 帧，6144 行主键唯一。仅开发规模，无真实波形 BER、长期或独立确认结论。

离线先验来自训练日期。捕获帧前 512 个符号做 LS 残差估噪，末 224 个符号初始化。fixed 固定初态，reset 把初态按累计时间老化后结合当帧导频，history 用前帧后验预测。flat 用均匀时延和固定 2 Hz 标准差高斯谱，product 使用实测边缘分布乘积，joint 保留联合谱。每个抽头按条件频谱的傅里叶变换预测，近似一阶递推，帧内按 64 符号间隔预测后内插。已知导频移项，实 BPSK 线性均衡，误差迹近似附加噪声。

全窗口 BER 见 summary.json。两种权重下，相同边缘分布的 product_history 四档均优于 joint_history。joint_history 相对 joint_reset 的额外收益很小且方向不一致。当前开发证据不支持联合结构直接迁移有增量。下一步检查跨日频谱尺度失配、历史有效性及真实 BPSK 波形。系统 Python 两次启动异常保留失败登记，成功运行采用 .venv-gpu 中的 NumPy 2.1.3、SciPy 1.15.3，OPENBLAS_NUM_THREADS、MKL_NUM_THREADS、OMP_NUM_THREADS 均为 1。入口为 python -m measured_eme.screen 加 docs/protocols/eme_measured_dev03.json，已有登记禁止复用。
