# 接收端源码包与独立复核

## 2026 年 12 月 29 日 · 百径参考与实测校准 PR

[下载 PR 源码包](lunar_pr_20261229.zip) · [接收端用法](../lunar_pr/README.md) · [每段输入及三组输出摘要](lunar_pr_20261229.json) · [离线复建](../docs/eme_pr_reproduction.md) · [自然代价和恢复](../docs/results/eme_integrated_change_real01/README.md)

压缩包 148,636 字节，内含 86,457 字节的 PR 参数。SHA-256 为 `0829aae35b0997b8d67211eb7d717d79899161732aa66521021d4ae8659689e9`。包含运行所需的 Python 声明和 C++ 源码，不含原始录波、未知位标签和第三方动态库。使用时需要 C++17 和双精度 FFTW3 兼容库。Windows 上已在独立临时目录从源码重编译，未验证跨平台逐位一致性。

解压后在独立进程中禁用 PYTHONPATH 和用户包目录，检查三个模式的重置与数值自测。7 帧确定性输入的软值、判决和诊断量均与研究代码一致。再用 CAMRAS、Dwingeloo 与 Astropeiler Stockert 的六段同步实录逐段复核。子进程只获得归一化复波形、更新导频、估噪和几何全宽。J、S、SP 每种模式均处理 1,969 帧，合计每种 1,512,192 个数据位。六段三种模式共 18 份硬判决摘要全部匹配[原归档](../docs/results/eme_integrated_change_real01/summary.json)所对应的逐位记录。J 另与[先验对照](../docs/results/eme_projection_real01/README.md)核对。此处验证实现一致性，各种方法的误码性能另见实验报告。

下面前两条使用仓库现有文件。第三条还需要已保存的双路原始录波与开发工具。重新打包时指定不存在的输出路径。

```powershell
python -m pytest -q -p no:cacheprovider tests/test_lunar_pr.py tests/test_lunar_pr_release.py
python -m scripts.verify_lunar_pr releases/lunar_pr_20261229.zip
python -m scripts.verify_lunar_pr releases/lunar_pr_20261229.zip --sessions 11_32_25 11_32_40 11_32_56 11_33_09 11_33_25 11_30_02
python -m scripts.package_lunar_pr artifacts/rebuilt/lunar_pr.zip
```

## 2026 年 12 月 27 日 · 完整实测谱 E

[下载接收包](lunar_online_20261227.zip) · [中文用法](../lunar_online/README.md) · [实录逐位判决摘要](lunar_online_20261227.json) · [自然回放及人工阶跃](../docs/results/eme_switch_real01/README.md)

接收包共 364,124 字节，SHA-256 为 `4870850e13df7cc7e7ffd57e6d7ce6089bec097fc05870900fdfec043662f643`。包含 293,425 字节的离线模型、接收用 Python 声明、本机 C++ 源码和依赖说明。使用者需自行提供 FFTW3 兼容库和编译环境。无外部原始录波、数据标签、第三方动态库或仓库外的绝对数据地址。

## 怎样核验

- 在独立临时目录解压，先核对包内文件与各自的摘要。使用单独进程忽略 PYTHONPATH 和用户目录，编译本地加速库。六组确定性自测的硬判决摘要与开发目录一致。两组 7 帧命令行回放的所有输出字段也完全一致。
- 再在另一个临时目录重新编译，只提供长实录的同步复样本、更新导频和会话参数。2025 年 6 月 21 日 11:30:02 UTC 的 1,459 帧共 1,120,512 个评分位置。两种状态传递方式各有参考、完整合并和两步三种预算，六组的输出位摘要分别与原研究存档一致。这里比较同一配置在两个环境中的计算，不意味着不同算法间判决相同。
- 复现环境为 Windows 10 x64、Python 3.12.7、NumPy 2.1.3、SciPy 1.15.3、MSVC 2022、AVX2。未做跨平台逐位保证。闭环软值受浮点舍入影响，确定性测试中频率重选版完整合并与参考的最大软值绝对差约为 7.03×10⁻⁷，硬判决相同。

以下命令在研究仓库根目录执行，假设已有 FFTW3 环境变量及本地构建。前两条不需要原始波形。第三条另需原始 Stockert 数据，来源与署名见[资料说明](../data/eme/camras/stockert.md)。输出路径对已有文件拒绝覆盖。

```powershell
python -m scripts.verify_lunar_package releases/lunar_online_20261227.zip
python -m scripts.verify_lunar_package artifacts/rebuilt_lunar.zip --create
python -m scripts.verify_lunar_real releases/lunar_online_20261227.zip artifacts/replayed_lunar.json
```
