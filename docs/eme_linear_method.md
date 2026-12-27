# 与平稳时间基卡尔曼预测怎样公平比较

## 为什么还需要这个对照

[旧端点](eme_reliability_method.md)到[双系数](eme_transition_method.md)的变化回答了一个工程问题，即保留更多历史是否有用。另一个问题是，在两系数都传递时，是否还值得传播整个公共频率后验。这里给两个接收机完全相同的实测时延条件谱、时间基、噪声估计、导频端点预测、软回代和期望传播检测，仅改变回归预测所用的二阶矩。两者的公共频率均值都按帧更新。因为各自的判决会影响下一帧，实际估计到的频率数值可以不同。

## 和已有研究的关系

| 既有研究 | 可以直接借鉴的思想 | 本项目需要检验的部分 |
|---|---|---|
| [Komninakis 等，IEEE TSP，2002](https://asl.epfl.ch/wp-content/uploads/publications/journal_articles/tsp_may_2002.pdf) | 用状态预测组织时变信道跟踪和均衡 | 统一线性高斯预测与当前近似回归的接口 |
| [Zemen 与 Mecklenbräuker，IEEE TSP，2005](https://thomaszemen.org/papers/Zemen05-IEEETrSignalProcessing.pdf) | 用少量时间基表示帧内变化 | 用测得的时延条件频谱投影出系数相关性 |
| [Cannizzaro、Banelli 与 Leus，IEEE SPAWC，2006](https://sps.ewi.tudelft.nl/pubs/leus06spawc2.pdf) | 用时间基及相邻块相关性做卡尔曼或递归最小二乘估计，另有[出版记录](https://research.tudelft.nl/en/publications/adaptive-channel-estimation-for-ofdm-systems-with-doppler-spread/) | 在单载波长线性卷积和残余公共频率下区分点估计与后验积分 |
| [Santos 等，IEEE Transactions on Communications，2017](https://doi.org/10.1109/TCOMM.2016.2616141) | 在码间干扰下用期望传播近似符号后验 | 所有对照保持相同末级检测，避免将检测变化误归于预测 |
| [Blom 与 Bar-Shalom，IEEE TAC，1988](https://ieeexplore.ieee.org/document/1299/) | 合并切换动态假设 | 在[重选分支](eme_change_method.md)中检验公共频率和散射过程能否分开传递 |

这些文献已覆盖卡尔曼跟踪、时间基、跨块更新、期望传播和动态假设合并。本文给出的平稳对照是根据共同模型推导的单载波版本。它沿用本项目更长的观测记忆与帧格式，没有按原 OFDM 论文复现其全部系统。论文贡献应落在月面回波先验、解调坐标变化、折扣和实测证据的具体组合及适用边界。

## 由实测谱构造平稳系数转移

先按时间基 $U$ 投影每个时延的相关函数。为简洁省略时延下标。记 $k_i$ 为一帧内的结点，$N=1024$。将公共频率用每帧后验均值解调，假设点估计准确。记

$$
P=U^H [R(k_i-k_j)] U,\quad C=U^H [R(N+k_i-k_j)] U .
$$

$P$ 是同一块内两个复系数的协方差，$C$ 是相邻块的互协方差。考虑上一帧解调器的常相位，令

$$
B_t=\exp(\mathrm{i}2\pi\bar f_{t-1} N/F_s) C,\qquad
F_t=B_tP^{-1},\qquad Q_t=P-F_t P F_t^H .
$$

除已知坐标旋转外，该转移和创新协方差由同一先验确定。若旧后验为 $\mathcal{CN}(m,V)$，预测为

$$
m^-=F_t m,\qquad V^-=Q_t+F_t V F_t^H.
$$

这也是前述双系数条件回归在旧、新无条件协方差均为 $P$ 且 $\beta=1$ 时的结果。实现复用同一批量求解器，加微小对角量。对 4.1、8 和 20.5 Hz 的确定性测试，独立按上式直接计算，测试输入下均值最大绝对差小于 $10^{-7}$，协方差小于 $2\times10^{-9}$。该等价只指预测阶段，实际测量更新仍用分时延后验近似和非线性软判决。详见[实现](../eme_linear/receiver.py)和[核对测试](../tests/test_eme_linear.py)。

## 预先区分六种问题

1. 保持旧的共享历史折扣，比较是否将公共频率不确定性传播到回归。
2. 比较原主方法与平稳完整传递，这项同时含有折扣和二阶矩两项变化。
3. 两种方法都用 $\beta=1$，只比较二阶矩。
4. 给两种方法相同训练机会，分别从 0.25、0.5、0.75 和 1 中选择，检查差异在各自调参后是否仍存在。
5. 后验积分内部，比较共享折扣和完整传递。
6. 平稳点估计内部，比较共享折扣和完整传递。

取样和推断按[同日拟合](protocols/eme_linear_fit01.json)和[五日评测](protocols/eme_linear_eval01.json)执行。$\beta<1$ 是附加的信息折扣。即使某个折扣后的平稳对照表现好，也不能将它写作经典无折扣卡尔曼预测的结果。
