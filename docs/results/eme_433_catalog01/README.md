# 433.8 MHz 月面回波元数据核对

感谢 Thomas Telkamp、Frank Zeppenfeldt、Jan van Muijlwijk、Tammo Jan Dijkema、Dwingeloo Radio Telescope 和 CAMRAS 提供的 [SDR moonbounce signals at 433.8 MHz](https://doi.org/10.5281/zenodo.5832579)。按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 摘录公开元数据及其文件摘要。

[核对脚本](../../../scripts/catalog_eme_433.py)根据公开记录 API 读取 2021 年 10 月 5 日的全部 17 个 SigMF 元数据文件并核对文件长度与 MD5。[摘要](meta.json)中 12 份标为 LoRa，3 份为连续波，2 份为上下扫频。均无 camras:tx_file 字段，无标为 BPSK 的发射，故不计入本研究的 BPSK 判决样本。此处未解码 IQ。此结论仅涵盖该数据集。

复核命令为 `python scripts/catalog_eme_433.py --output artifacts/eme433_check.json`。
