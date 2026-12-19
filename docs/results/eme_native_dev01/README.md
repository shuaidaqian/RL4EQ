# 四档速率的原生求解与时延

2026-12-19。按[方案](../../protocols/eme_native_dev01.json)重放[全帧初始化的六段开发录音](../eme_compact_dev01/README.md)。沿用 [Zenodo](../eme_zenodo_dev01/README.md) 和 [CAMRAS](../../../data/eme/camras/stockert.md) 的许可与署名。感谢 Thomas Telkamp、Jan van Muijlwijk、Tammo Jan Dijkema、Dwingeloo Radio Telescope、Astropeiler Stockert 和 CAMRAS。这里仅验证数值及代价，档位权重已经用这些录音选择，不能充当独立验证。

## 同容差校验

Python 和 C++ 都以相对残差 10⁻⁵ 停止。10、20、40 千符号/秒取 β=⅛，50 千符号/秒取 β=½。四档均三轮软迭代，时间基维数依次为 4、2、2、2。全程 472 帧 362496 位判决完全相同，软输出最大绝对差小于 3×10⁻⁹，公共频率后验均值最大差小于 3×10⁻¹³ Hz。检查覆盖状态递推，未在中间帧重新同步。各档错误数依次为 127、584、3936、16544。此结果只针对所列输入及运行环境。

每个接收机从空状态开始，计入首次 step，排除模型构造、初始化、同步、重采样、输入与评分。单进程，BLAS 和 FFT 线程数均为 1。Python 参照每段回放一次，原生每段回放三次，计时重复不增加统计样本。单位 ms。末两列为各次独立发射中最大积压和末帧积压的最大值。排队按 qₜ=max(0,qₜ₋₁+耗时ₜ−帧长) 从零推算，表示理想匀速到帧的虚拟单服务器。未经操作系统实时调度或前端联调。

| 千符号/秒 | 帧长 | Python 平均 | 原生平均 | 原生 P95 | 原生最大 | 超过帧长 | 最大积压 | 最大末帧积压 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 102.40 | 69.80 | 24.95 | 27.01 | 28.39 | 0/69 | 0 | 0 |
| 20 | 51.20 | 51.15 | 13.94 | 15.10 | 27.90 | 0/141 | 0 | 0 |
| 40 | 25.60 | 55.62 | 17.51 | 19.15 | 55.48 | 4/288 | 60.3 | 0 |
| 50 | 20.48 | 57.65 | 18.68 | 22.32 | 37.61 | 70/918 | 139.9 | 109.7 |

50 千符号/秒的九次短回放平均 18.68 ms，个别整段均值也超过 20.48 ms。单看总平均不足以保证持续处理。已接收满一帧才开始均衡，还应考虑采集等待。

## 降低线性求解精度

同一批输入上统计硬判决与同容差 Python 的差异，错误数和翻转数只计一次。仅以 BER 接近判断等价会掩盖不同位置的错误。完整的[逐帧数据](frames.jsonl)包括误差、最大软值差异、时延与积压。[运行环境和输入摘要](run.json)及[分段结果](summary.json)保留在本目录。

| 千符号/秒 | 10⁻³ 错误 / 判决翻转 | 10⁻³ 平均 / P95 | 10⁻² 错误 / 判决翻转 | 10⁻² 平均 / P95 |
|---:|---:|---:|---:|---:|
| 10 | 128 / 3 | 19.67 / 21.57 | 136 / 21 | 17.28 / 19.85 |
| 20 | 583 / 7 | 11.29 / 12.09 | 597 / 47 | 9.90 / 10.52 |
| 40 | 3932 / 22 | 14.20 / 16.18 | 3947 / 227 | 12.51 / 13.52 |
| 50 | 16537 / 109 | 15.36 / 17.84 | 16560 / 816 | 13.85 / 16.50 |

50 千符号/秒放宽到 10⁻³ 时仍有 18/918 次超过帧长，最大积压 39.1 ms。保留 10⁻⁵ 为研究对照默认设置，部署可另测缓冲和精度折衷。

## 算法等价关系和复现

- [原生实现](../../../eme_native/kernel.cpp)按 256a+s 的时延把每簇 56 个符号的交集逐块累加，保留下三角。以 Cholesky 白化后的紧凑数据 Y 和相位表右因子 V 计算 diag(VᴴYᴴYV)，避开逐频点恢复整个接收向量。
- 令 C 为条件协方差，X 为整帧回归算子，W 为观测精度，D 为 XᴴWX 的逐时延对角块。取 P=(I+CD)⁻¹C。白化根 B 满足 BBᴴ=P。原白化方程的算子为 I+Bᴴ(XᴴWX−D)B。令白化未知量为 Bᴴu，可在 P 加权内积中解 [I+(XᴴWX−D)P]u=XᴴW(y−Xh₀)，输出 h₀+Pu。奇异情况只在有效支撑上求解。代码显式复算加权相对残差，不对 C 求逆。
- 检测在去公共相位的坐标完成。卷积长度至少为 1024+L−1，前帧尾部放入负下标。时延和时间基间的卷积共用频谱。动态库调用 [FFTW3 原位接口](https://www.fftw.org/fftw3_doc/New_002darray-Execute-Functions.html)，本机使用 [oneMKL 的 FFTW3 接口](https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-c/2026-0/appendix-c-fftw-interface-to-intel-onemkl.html)。仓库不分发第三方二进制。

在 x64 Visual Studio 编译环境下运行以下命令。EME_FFTW 需指向实际的双精度 FFTW3 接口库。非 Windows 平台另有 C++17 编译入口，当前实测只覆盖 Windows。

```powershell
$env:MKL_NUM_THREADS = $env:OMP_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = '1'
$env:EME_FFTW = 'D:\Anaconda3\Library\bin\mkl_rt.2.dll'
python -m eme_native.build
python -m pytest -q -p no:cacheprovider tests/test_eme_native.py tests/test_eme_native_archive.py
python scripts/benchmark_eme_native.py --output artifacts/native_repro
```

无本地加速库时仍可用 [Python 版本](../../../eme_compact/receiver.py)复核和在线处理。
