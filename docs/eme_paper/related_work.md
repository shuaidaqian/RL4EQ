# 研究点二｜与已发表工作的逐项比较

[回到章节方案](README.md) · [22 条 BibTeX 题录](references.bib) · [本项目证据](evidence.md)

**最接近的对照分属三类。** Hung 和 Lin 已用少量统计近似功率时延谱，Cannizzaro 等已用相邻块相关性递推时间基系数，Pedrosa 等及 Tong 等已将单载波均衡和动态跟踪放在同一接收机中。论文应说明这里怎样把特定的月面参考、实测校准和接收端的状态传递连接起来。单独给通用算法换用 EME 数据，难以支撑方法创新。

**检索范围**　截至 2026 年 12 月 30 日，围绕中文“地月地／月面反射／宽带 EME／信道均衡”以及英文 `moon relay`、`lunar echoes`、`PDP approximation`、`minimum relative entropy`、`BEM inter-block tracking`、`SC-FDE channel tracking`、`power prior`、`online meta-learned equalization` 定向检索。优先用期刊和会议页面、作者公开文本或机构条目，另核 DOI、卷期和页码。以下是写作前的定位核对，非系统综述。公开的仅有题录或摘要时仅据其明确内容归类。未把预印本、原始数据或软件重复计入已发表论文。

## 一　研究对象和已发表模型

| 文献与题录键 | 已有内容 | 对本研究表述的约束 |
|---|---|---|
| [李诚谦、钱骁伟、胡小玲，电子与信息学报，2026](https://jeit.ac.cn/cn/article/doi/10.11999/JEIT251028) · `Li2026EME` | 宽带 EME 信道的建模与特性分析。[正式卷期](https://jeit.ac.cn/article/2026/6)为 48(6)，2541–2550 | 研究点一提供百径传播功率参考。研究点二学习前端处理后适用于检测的统计量。传播模型、百径表和物理结论不改动 |
| [Weston，Proc. IEE，1968](https://doi.org/10.1049/PIEE.1968.0117) · `Weston1968Moon` | 题录已明确研究较高数字速率的微波月面反射通信 | 仅用作历史背景，不声称首次研究数字 EME 通信。没有据题录推断其均衡实现 |
| [Burns，JGR，1970](https://doi.org/10.1029/JB075i008p01467) · `Burns1970Echoes` | 高时延分辨率的月球雷达观测讨论波长、星下雷达点位置与回波特性的关系 | 支持报告观测条件和日期。历史雷达数据不能充当当前接收器 BER |
| [Taylor，QEX，2016](https://wsjt.sourceforge.io/LunarEchoes_QEX.pdf) · `Taylor2016Echo` | 144 和 432 MHz 月面回波多普勒频移与展宽的预测及测量。[刊期目录](https://www.arrl.org/files/file/QEX_Next_Issue/Nov-Dec2016/TOFC.pdf) | 技术刊物补充背景。几何展宽有先例，频段与本项目实录不同 |

**数据另列。** [CAMRAS 2025 目录](https://data.camras.nl/lunar-radar/)、[2026 目录](https://data.camras.nl/moon_radar_2026/)、[公开数据说明](https://www.camras.nl/en/use/public-camras-data/)和[本地配对清单](../../data/eme/camras/stockert.md)用于追溯录波、发射参考和署名。正文应按实际记录注明 Thomas Telkamp、CAMRAS、Dwingeloo、Astropeiler Stockert 等来源。探测回波重构与真实发射分别列出。

## 二　从传播参考到接收先验

| 文献与题录键 | 已有内容 | 本项目需要说明的差别 |
|---|---|---|
| [Csiszár，Annals of Probability，1975](https://doi.org/10.1214/aop/1176996454) · `Csiszar1975Projection` | I 散度最小化和概率分布的投影几何 | 引用数学工具。把研究点一的非均匀离散百径表作为参考测度，约束从接收端实测统计取得 |
| [Couillet、Debbah，SPAWC，2009](https://doi.org/10.1109/SPAWC.2009.5161769) · [作者稿](https://polaris.imag.fr/romain.couillet/docs/conf/chest_conf_final.pdf) · `Couillet2009Entropy` | 用最大熵原理处理 OFDM 信道估计中的已有信息与未知时延、时间相关条件 | 熵方法已用于信道估计。本项目投影的是百径相对功率质量，单独保留接收余尾，再映射到抽头与多普勒网格 |
| [Hung、Lin，IEEE TVT，2010](https://ieeexplore.ieee.org/abstract/document/5204227) · `Hung2010PDP` | 用平均时延和均方根时延扩展近似 PDP，生成 OFDM 导频 LMMSE 系数 | 本项目约束前百格的量化平均时延，另给出余尾功率占比。以同均值、同余尾的指数形状控制已有统计。UR 是本项目内部对照，未复刻该文算法 |
| [Ibrahim、Chen，Statistical Science，2000](https://doi.org/10.1214/ss/1009212673) · [原文](https://projecteuclid.org/journals/statistical-science/volume-15/issue-1/Power-prior-distributions-for-regression-models/10.1214/ss/1009212673.pdf) · `Ibrahim2000Power` | 以幂次调节历史数据似然的贡献 | 提供折扣的统计类比。本项目对旧近似后验与旧边缘先验之比取幂，再按跨帧协方差传播。该文没有验证本项目折扣或其最优性 |

**应做的区分。** 校准时参考取等权，得到约束均值的离散指数分布 UR。参考取百径，得到 PR。保持余尾、单元内分配、环带和检测器相同，使两者的差针对参考形状。再把 PR 与共用余尾但未匹配均值的 P0R 比较。两项比较分别检验物理结构和接收统计。[计算与公平对照](../results/eme_projection_fit01/README.md)

## 三　时间变化、跨帧信息与均衡

| 文献与题录键 | 已有内容 | 本项目需要说明的差别 |
|---|---|---|
| [Zemen、Mecklenbräuker，IEEE TSP，2005](https://doi.org/10.1109/TSP.2005.853104) · [作者稿](https://thomaszemen.org/papers/Zemen05-IEEETrSignalProcessing.pdf) · `Zemen2005Basis` | 离散扁长球序列用于时变信道的低维表示 | 采用少量时间基已有先例。说明这里如何连接相邻帧的两维系数，不把基函数本身列为贡献 |
| [Cannizzaro、Banelli、Leus，SPAWC，2006](https://doi.org/10.1109/SPAWC.2006.346485) · [作者稿](https://sps.ewi.tudelft.nl/pubs/leus06spawc2.pdf) · `Cannizzaro2006BEM` | OFDM 中利用相邻块相关性，以 Kalman 或递归最小二乘估计基展开系数 | 最直接的时间基近邻。应给出月面时延条件谱、公共频率后验和旧帧解调坐标如何共同确定相邻帧的协方差 |
| [Tsatsanis、Giannakis、Zhou，Signal Processing，1996](https://doi.org/10.1016/0165-1684(96)00087-4) · `Tsatsanis1996Tracking` | 多通道自回归、Kalman 跟踪与判决反馈均衡 | 不能把预测、反馈或 Kalman 跟踪单独申报为新方法。可据此设计共享信息预算的外部对照 |
| [Komninakis 等，IEEE TSP，2002](https://doi.org/10.1109/78.995063) · [作者稿](https://asl.epfl.ch/wp-content/uploads/publications/journal_articles/tsp_may_2002.pdf) · `Komninakis2002Kalman` | 时变 MIMO 信道跟踪和带判决延迟的均衡 | 写清本帧可见符号、跨帧软尾与延迟。按帧因果和逐符号因果要求不同 |
| [Stojanović 等，IEEE JOE，1994](https://doi.org/10.1109/48.289455) · [作者稿](https://web.mit.edu/~millitsa/www/resources/pdfs/joe.pdf) · `Stojanovic1994Phase` | 在长多径、多普勒起伏下处理相位同步与相干均衡 | 水声场景提供方法类比。应解释 EME 中公共频移与散射频展的分工，不能跨介质直接比 BER |
| [Liu、Schniter，IEEE TWC，2008](https://doi.org/10.1109/T-WC.2008.070371) · `Liu2008NoCP` | 无循环前缀单载波的迭代频域估计和均衡 | 长线性卷积和块间干扰是已有问题。报告约 580 个历史符号的软尾如何保留及分配给各个控制组 |
| [Santos 等，IEEE TCOM，2017](https://doi.org/10.1109/TCOMM.2016.2616141) · [卷期核对](https://gts.tsc.uc3m.es/publications/lista-publicaciones/?tgid=37) · `Santos2017EP` | 期望传播用于符号间干扰下的软均衡 | 本项目末级期望传播服务本帧判决，没有由此证明整机具有新的 EP 理论 |
| [Pedrosa 等，IEEE Access，2020](https://doi.org/10.1109/ACCESS.2020.2981717) · [机构记录](https://novaresearch.unl.pt/en/publications/efficient-joint-channel-equalization-and-tracking-for-v2x-communi/) · `Pedrosa2020Tracking` | V2X 单载波频域系统中用迭代块判决反馈和扩展 Kalman 跟踪 | 是单载波跟踪近邻。论文需给出相同允许观测下的比较，不能把本项目冻结组称为该文方法 |
| [Tong 等，Applied Acoustics，2023](https://doi.org/10.1016/j.apacoust.2023.109566) · `Tong2023Subblock` | 时变水声单载波系统做子块跟踪、干扰消除和湖海试验 | 相邻时间段的依赖已用于单载波接收。说明本文按时延构造先验、按帧写回状态及使用同一目标窗的具体价值 |

## 四　变化、在线适应和评价设计

| 文献与题录键 | 已有内容 | 本项目需要说明的差别 |
|---|---|---|
| [Ho、Chen，IEEE TWC，2007](https://doi.org/10.1109/TWC.2007.05001) · `Ho2007IMM` | 用自回归动态与交互多模型跟踪色散信道 | 多模型跟踪已有先例。这里频率重选与旧复信道是否可信分别处理，未维护完整并行模型轨迹 |
| [Murali Krishna 等，Vehicular Communications，2025](https://doi.org/10.1016/j.vehcom.2025.100916) · `Krishna2025CFO` | RIS 辅助 MIMO OFDMA 中联合估计频偏、双选择性信道并检测数据 | 频偏与信道的联合处理已有研究。本文应通过 J、S、SP 配对，检验相位连续与不连续事件中历史去留的差别 |
| [Shu 等，Electronics，2026](https://www.mdpi.com/2079-9292/15/18/4266) · `Shu2026Window` | 对同一目标符号的重叠窗口估计进行考虑相关性的合并 | 本项目把同一目标窗口固定以比较不同起点的接收决策，各组输出未融合。重叠窗口也不能当成独立样本 |
| [Park 等，IEEE TSP，2021](https://ieeexplore.ieee.org/document/9290055/) · `Park2021Meta` | 研究少量导频条件下离线和在线元学习解调 | “离线训练、在线适应”是研究范式。这里固定统计参数，部署时更新物理状态和均衡量 |
| [Raviv 等，ICC Workshops，2021](https://ieeexplore.ieee.org/document/9473693/) · `Raviv2021Meta` | Meta-ViterbiNet 通过元学习和导频、编码数据块支持在线训练 | 现方案未采用在线神经权重训练。两者标签、编码和可用判决信息不同，不直接引用对方 BER 作优劣比较 |

## 五　可承受的创新性结论

- **较强的可检验差异** 是特定的物理参考、校准约束和跨帧条件回归如何共同构成接收器。已有成对结果能把参考形状、均值校准和跨帧信息的增量分开。
- **需要收窄的说法** 包括首创熵校准、首创时间基递推、首创在线均衡、首次月面通信、神经网络持续训练、优于现有全部接收器。
- **下一项最能提高说服力的工作** 是固定最终 PR、帧结构与前端，增加端点传递、同折扣双系数和一个文献导出的跟踪器对照。以跟踪与判决反馈类方法为基础，明确改动和额外信息。只有实际复刻并核验时才以原作者方法命名。独立日期的真实 BPSK 可在方法锁定后检验泛化。两项均未纳入当前完成结果。

题录采用 UTF-8。期刊、会议和技术刊物分清用途。会议稿与期刊版不重复计数，同名版本取实际列出的卷期。Ibrahim 与 Chen 的作者次序按出版原文，Santos 等按正式卷期 2017 年，Taylor 按 [作者后续文献表](https://wsjt.sourceforge.io/Echo_Mode_in_WSJT-X_2.6.0.pdf#page=5)和 QEX 目录。
