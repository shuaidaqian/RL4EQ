# 按发射参考复核 Zenodo 5918529 的全部收发记录

2026-12-19。感谢 Thomas Telkamp、Jan van Muijlwijk、Tammo Jan Dijkema 和 CAMRAS 公开的 [SDR moonbounce signals at 1297 MHz](https://doi.org/10.5281/zenodo.5918529)，遵循 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。本目录为原始 SigMF 元数据的字段摘录和用途分类。原文件保存在本地。

[目录脚本](../../../scripts/catalog_zenodo_eme.py)逐项读取记录 API 中全部 32 份收发元数据。按发布方提供的文件大小和 MD5 核验，并根据 camras:tx_file 匹配实际发射参考。三份不同速率的 BPSK 发射文件对应 17 次收发记录。其余 15 份收发记录使用其他探测信号。

| 速率 | 全部文件 | 原开发文件 | 新保留文件 |
|---|---:|---:|---:|
| 10 ksymbol/s | 12 | 1 | 11 |
| 20 ksymbol/s | 1 | 1 | 0 |
| 40 ksymbol/s | 4 | 1 | 3 |

[元数据索引](sessions.json)和[波形使用划分](../../protocols/eme_zenodo_split02.json)先于新增文件下载登记。新增录音 2,632,574,400 字节。文件长度不同，时长不能直接折算为有效评分时长。相同速率的发射参考重复，观测均来自同一晚，不能按新日期独立性解释。

在研究点二目录运行 `python scripts/catalog_zenodo_eme.py --output artifacts/zenodo_recheck.json` 复核索引。
