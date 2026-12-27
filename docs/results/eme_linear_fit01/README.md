# 同谱双系数预测的离线折扣

[推导及已发表方法](../../eme_linear_method.md) · [预定训练方案](../../protocols/eme_linear_fit01.json) · [汇总与分档计数](summary.json) · [逐段输入记录](bank.json)

在同一实测谱、两系数时间基、导频更新和末级检测下，分别为频率后验积分与平稳点估计选择历史折扣。两者都从 0.25、0.5、0.75、1 中选择，按捕获估噪由小到大排列，**都选到 0.5、0.75、0.75、0.75**。此前冻结的主方法仍沿用[原共享折扣](../eme_transition_train01/README.md)，本次训练没有替换发布包的参数。

| 分组 | 每种方法计分位数 | 后验积分误码 | 平稳预测误码 | 后验积分 BER | 平稳预测 BER |
|---|---:|---:|---:|---:|---:|
| 前八段拟合 | 4,718,592 | 242,219 | 242,893 | 5.13329% | 5.14757% |
| 末三段同日检查 | 1,769,472 | 88,393 | 88,527 | 4.99544% | 5.00302% |

轨迹取自 [2025 年 9 月 10 日训练组](../eme_tracks_train01/README.md)的双站月面探测。感谢 Thomas Telkamp、CAMRAS、Dwingeloo Radio Telescope 和 Astropeiler Stockert。每段每档 192 帧，新登记的载荷与噪声由两种方案共用。每帧 224 个已知导频，768 个数据位只在接收完成后参与评分。

末三段没有参与这次折扣选择，曾用于同一研究的离线建模。两者相差 134 位，约 0.00757 个百分点。尚无该组的跨日和原始 BPSK 比较结论。按当前暂停安排止于训练，不启动后续试验。

在仓库根目录可复核归档。

```powershell
python -m eme_linear.run fit audit
python -m pytest -q -p no:cacheprovider tests/test_eme_linear_fit_archive.py
```
