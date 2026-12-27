# 接收端源码包与独立复核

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
