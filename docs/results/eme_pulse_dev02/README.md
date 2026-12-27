# 相邻抽头相关和历史强度的负结果

[9 月 10 日的训练统计](../eme_tracks_train01/README.md)中一阶相关实部约 0.239。按[一阶因果分解](https://github.com/shuaidaqian/RL4EQ/blob/05ec916e5fed863aeff8a8fe51d0534215e4027b/eme_pulse/receiver.py)把它加入均衡回归后，六段实录和六段旧回放全部变差。保留原来的分时延近似。不能据此断言有效抽头没有相关性，或任何非对角估计都会失败。

沿用[同刺激开发数据、署名与非商业使用限制](../eme_tracks_dev01/README.md)。[初次中断](../eme_pulse_dev01/README.md)后只修复命名并增加原手设臂。重算的前 12 臂实录逐帧数据与初次相同。程序同时核对了旧回放的手设逐帧错误。没有重抽载荷，没有新增独立观测日。

| 方案 | 实录 BER（%） | 回放 BER（%） |
|---|---:|---:|
| track | 7.1466 | 6.4984 |
| pulse | 7.2961 | 6.6478 |
| fixed | 7.3166 | 6.6657 |
| q2 | 7.3063 | 6.6880 |
| product | 7.3377 | 6.6181 |
| hand_adj | 7.3733 | 6.4764 |
| pulse_full | 9.5568 | 8.2808 |
| q2_full | 9.6223 | 8.3313 |
| product_full | 9.8540 | 8.0167 |
| hand_full | 7.8889 | 7.8270 |
| track_full | 9.0166 | 7.9672 |
| pulse_low | 7.6538 | 6.4867 |
| hand | 7.3159 | 6.3668 |

track 不加相关，pulse 用实测相关，其余带相关的基线使用矩形脉冲分数延迟模型的 1/4。fixed 使用与 track 相同的联合谱和 1/4 相关。hand_adj 使用解析谱与 1/4 相关，hand 保留原解析谱。默认回归历史强度 0.5，full 为 1，low 为 0.25。导频预测强度固定 0.5。满强度损失明显，提示端点信息不能按理想独立证据全量传递。

[配对统计](paired.json) · [方案](../../protocols/eme_pulse_dev02.json) · [交叉核算](../../../scripts/summarize_eme_prior.py) · [推导与参考文献](../../eme_reliability_method.md)
