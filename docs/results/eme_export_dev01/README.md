# 可直接加载的四档离线模型

[eaf332a 的导出和复核程序](../../../scripts/verify_lunar_eq.py)使用[几何适配开发实验](../eme_geometry_dev01/README.md)的相同六段实测波形。沿用 [Zenodo](../eme_zenodo_dev01/README.md) 和 [CAMRAS](../../../data/eme/camras/stockert.md) 的署名和许可。感谢 Thomas Telkamp、Jan van Muijlwijk、Tammo Jan Dijkema、Dwingeloo Radio Telescope、Astropeiler Stockert 和 NASA/JPL。模型由历史散射观测训练，按外部台站几何配置，不含原始波形、发送参考或数据标签。

| 模型 | 千符号/秒 | 观测配置 | 盘缘全宽 / Hz | 时间基维数 | 已核对位数 |
|---|---:|---|---:|---:|---:|
| [r10.npz](r10.npz) | 10 | 2021 年 Dwingeloo | 31.115 | 6 | 17664 |
| [r20.npz](r20.npz) | 20 | 2021 年 Dwingeloo | 31.115 | 4 | 36096 |
| [r40.npz](r40.npz) | 40 | 2021 年 Dwingeloo | 31.115 | 4 | 73728 |
| [r50.npz](r50.npz) | 50 | 2025 年 6 月 Stockert | 7.894 | 2 | 235008 |

使用 [Fitted.load 与 Receiver](../../../lunar_eq/README.md)。同一符号率更换观测条件时，需按对应的几何全宽重新拟合。原始开发路径、模型加载后的 Python 和原生接收机在 362496 个评分位上逐位判决均相同。相对原路径，软输出最大绝对差为 6.24×10⁻⁷。两种载入路径的端点均值最大绝对差小于 3.70×10⁻⁹。本次只核对数值，运行期间还有其他计算，不将耗时作为基准。

[分段汇总和模型摘要](summary.json)及同名 JSON 逐帧数据可通过 `python -m pytest -q -p no:cacheprovider tests/test_lunar_eq_exports.py` 检查。
