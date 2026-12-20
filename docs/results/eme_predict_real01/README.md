# 在估计频偏前使用历史复抽头

[冻结方案](../../protocols/eme_predict_dev01.json) · [输入清单](../../protocols/eme_predict_dev01.lock.json) · [运行版本](run.json) · [按记录汇总](summary.json)。沿用[六段原开发录波](../eme_export_dev01/README.md)的数据来源、署名与使用范围。感谢 Thomas Telkamp、Jan van Muijlwijk、Tammo Jan Dijkema、Dwingeloo Radio Telescope、Astropeiler Stockert、CAMRAS 与 NASA/JPL。这六段数据此前已参与开发，本次主要检查实现和迁移代价，不用于显著性推断。

## 为什么考虑这一步

原模型用离线先验和导频估计公共频移，上一帧复抽头只影响后续回归。[原外部统计实验](../eme_external01/README.md)显示直接保留端点能降低全程 BER，但在跳变后的前 307.2 ms 出现额外错位。载波与信道联合估计有[单载波、有信道先验的训练设计](https://perso.telecom-paristech.fr/ciblat/docs_recherche/congres/spawc_bia_cib2007.pdf)和[频率选择时变信道的联合估计](https://doi.org/10.1109/ICC.2008.116)等先例。这里以 EME 的复抽头端点后验为条件，重新计算当前帧四簇导频的预测均值和协方差。

设上一帧在一个时延的端点均值、后验方差及原边缘方差为 m、v、p。信息量 λ = β(1/v − 1/p)，自然参数 η = βm/v。只有 0 < v < p、p 非微小时传递有效信息，数值上用下限保护分母。对每个观测解释 q，记离线表给出的该时延边缘能量为 P，四簇中心的协方差为 C，各中心相对本帧起点的互协方差列为 c。端点信息给出

$$
\mu = c\,\eta/(1+P\lambda), \qquad
C' = C-cc^H\lambda/(1+P\lambda).
$$

用已知的 224 个符号卷积得到导频位置上的均值和协方差。对可见时延中对应未知符号的能量，用该簇的条件二阶矩修正对角项，不可见时延继续用原边缘功率。忽略未知符号引起的跨样本协方差。逐候选频率旋转观测，对预测残差计算复高斯边缘似然。该项替换旧导频似然，慢变量仅更新一次。后续回归维持 β=½。若没有端点或将预测 β 设为 0，导频路径回到原实现。仅预测版可直接用既有[离线文件](../eme_export_dev01/README.md)，不额外读训练目录。

## 每段错误数

| 记录 | 评分位 | 原点估计 | 原估计加频率矩 | 条件预测 | 条件预测加频率矩 | 预测 β=⅛ | 不修正缺失项 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Zenodo 10 | 17664 | 74 | 74 | 74 | 74 | 74 | 74 |
| Zenodo 20 | 36096 | 442 | 443 | 440 | 442 | 442 | 440 |
| Zenodo 40 | 73728 | 3830 | 3831 | 3828 | 3837 | 3829 | 3828 |
| Stockert 11_32_25 | 78336 | 5172 | 5158 | 5159 | 5137 | 5152 | 5164 |
| Stockert 11_32_40 | 78336 | 5617 | 5614 | 5599 | 5602 | 5610 | 5598 |
| Stockert 11_32_56 | 78336 | 5597 | 5587 | 5577 | 5547 | 5579 | 5575 |

三段 50 千符号/秒回放中，条件预测单独少错 51 位，其中改对 592 位、改错 541 位。与后验频率矩合用共少错 100 位，但合用在 40 档反而多错 7 位。10 档单独预测总错误相同，仍各有一个位置相互翻转。未见实测频移真值，不能凭这些差额声明突变恢复变快。

## 复核与不确定性

条件预测的 Python 和原生路径在这六次连续回放中 362496 位判决全部一致，最大软值差小于 6.2×10⁻⁷。单元测试的确定性非通信波形上，曾观察到两种迭代解法的输出差随递推累积，三帧后约 1.2×10⁻⁴，硬判决相同。故分开检查同状态下的导频似然、两种独立递推的求解残差和逐位判决。未主张任意波形的软值完全一致。

```python
from lunar_eq import Fitted
from eme_predict.receiver import Receiver

fitted = Fitted.load("docs/results/eme_export_dev01/r50.npz")
receiver = Receiver(fitted, noise)
for rx, pilot in stream:
    soft, diagnostic = receiver.step(rx, pilot)
```

输入定义与[原调用](../../../lunar_eq/README.md)相同。`python -m pytest -q -p no:cacheprovider tests/test_eme_predict.py tests/test_eme_predict_real_archive.py` 核对公式及档案。
