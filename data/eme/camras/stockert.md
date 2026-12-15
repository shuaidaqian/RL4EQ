# 可配对的 50 ksymbol/s 月面 BPSK 记录

[CAMRAS 公开数据目录](https://data.camras.nl/lunar-radar/)列出三组观测目录。逐条读取 Dwingeloo 的 SigMF 发射站记录说明，共 204、61、39 条。检索的是每条记录中的 core:description，不能只看文件名。304 条中有六条 BPSK，均在 [2025 年 6 月 21 日](https://data.camras.nl/lunar-radar/2025-06-21/)。交叉核对两路 Stockert 接收元数据、监听记录和[发射参考](https://data.camras.nl/lunar-radar/tx_signals/)。此前采用的三张训练图中有两张同日，故按[预先登记的划分](../../../docs/protocols/eme_stockert_split01.json)从本轮先验中去掉，只留 9 月 10 日的一张。

- 11:30:02 记录标注 30 秒 BPSK，发射参考有 750 万个复样本。五次短记录共用长 2.2 秒的同一条发射参考。发射和接收采样率均为 250 ksample/s，中心频率为 1299.5 MHz。每符号五个复样本。台站监测和接收文件包含空白区，不能将文件时长直接计为有效通信长度。
- [目录摘要](bpsk_catalog.json)和[文件清单](stockert.json)留存 URL 路径、配对及 SHA256。两个源参考的 SHA512 另按元数据核对。40 个原始文件共 320235899 字节，留在本地忽略目录。元数据对应只提供候选关系，波形同步和有效性需另行评估。
- 短发射参考复用、同一日期、同一时刻双路接收限制了独立性。长记录和末两次短记录预留。冻结前不对其隐藏数据评分。原始发送样本不得提供给接收机，接收机仅使用已知捕获符号和每帧允许的导频。
- 署名按文件中的 Thomas Telkamp、Dwingeloo Radio Telescope（TT/TJD/CB）与 Astropeiler Stockert（WH/TT/TJD/CB），参见 [CAMRAS 数据说明](https://www.camras.nl/en/use/public-camras-data/)。未单独明确许可的记录按非商业研究使用，不在仓库分发原始波形。

在研究点二目录运行 python -m eme_stockert.archive --download 可下载并校验。已有清单无需重新索引。重建目录清单的脚本为 scripts/catalog_eme_bpsk.py，使用 requests，选择新输出文件。
