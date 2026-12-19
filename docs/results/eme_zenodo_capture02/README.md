# 14 份新增同晚记录的首段捕获预检

实际发射参考与各文件的对应关系见[全部 32 份收发元数据](../eme_zenodo_catalog01/README.md)，原始测量来自 [Telkamp、Van Muijlwijk、Dijkema 和 CAMRAS 的 Zenodo 5918529](https://doi.org/10.5281/zenodo.5918529)，遵循 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。仅保留变换后的接收统计与校验值。原文件不随仓库分发。

在 [ecdacc0 预先分组](../../protocols/eme_zenodo_split02.json)之后下载，14 份文件共 2,632,574,400 字节均通过发布方大小和 MD5 检查。[预检](preflight.json)使用 8b2a59d 的接收前端。按发射文件的前 1024 个已知符号定位和估噪，40 ksymbol/s 的粗搜索上边界预留额外 2 ms 余量，防止使用捕获后的样本。发射机直达头只核对时延。首段后的其余信号未用于选择发射时段。

* 10 ksymbol/s 为 10/11 份，40 ksymbol/s 为 3/3 份，合计 13/14 份通过。13 份的相对时延约 2.660 秒。只能将这些结果视为首段捕获的描述性统计。
* 21_36_54 的已知直达头峰值约 0.9996。原窗口内回波定位的归一化相关峰仅约 0.130，定位对应的相对时延约 2.519 秒，按此定位的搜索会超过已知前缀。该文件在产生数据判决前即拒绝。检查了预计时延附近的已知头，未得到足以修正时窗的依据。保留失败记录，不用其余可能的发射段替换。
* 仅读取了发射参考头部及文件完整性校验所需字节，未计算保留组隐藏数据 BER。后续评分只沿用已通过的同一套前端。合成刺激、切换时刻等均未加入这批实测。

复现时先运行 `python scripts/catalog_zenodo_eme.py --output artifacts/zenodo_recheck.json` 和 `python -m measured_eme.observations zenodo --download` 补齐元数据与参考，再用 `python -m eme_zenodo.archive` 获取新增 IQ。设置单线程 BLAS 后运行 `python -m eme_zenodo.front --output artifacts/preflight_check.json` 写入新文件。
