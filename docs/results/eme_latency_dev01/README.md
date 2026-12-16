# 接收机单进程开发回放计时

2026-12-16 归档。对[六条开发录音](../eme_bridge_dev01/README.md)按接收机、会话独立计时，沿用原数据署名及许可。每个方法 472 帧，逐帧错误位数均与开发回放一致。计时包含首帧的 step 调用和诊断，不含数据获取、捕获、前端、对象初始化、等待整帧与评分。CPU 为 i5-9300H，两个 OpenBLAS 运行库均为单线程。

| 速率 | 方法 | 帧间隔 ms | 中位 ms | P95 ms | 最慢 ms | 超过帧间隔 |
|---|---|---:|---:|---:|---:|---:|
| 10 k | online | 102.40 | 72.80 | 80.65 | 81.01 | 0/23 |
| 10 k | half | 102.40 | 73.36 | 80.98 | 82.42 | 0/23 |
| 20 k | online | 51.20 | 74.19 | 80.17 | 81.62 | 47/47 |
| 20 k | half | 51.20 | 74.90 | 81.37 | 83.68 | 47/47 |
| 40 k | online | 25.60 | 96.54 | 109.10 | 151.52 | 96/96 |
| 40 k | half | 25.60 | 97.20 | 111.91 | 155.39 | 96/96 |
| 50 k | online | 20.48 | 118.35 | 131.64 | 187.49 | 306/306 |
| 50 k | half | 20.48 | 115.99 | 125.55 | 135.52 | 306/306 |

10 k 样本少，尚未证明长时端到端实时吞吐。其余速率当前实现无法跟上。不同进程竞争条件下的耗时分开报告。这里只做单次测量，不把微小的速度差视为显著加速。

[完整计时](measurement.json)与[计时工具](../../../scripts/time_eme_receivers.py)。本次使用 threadpoolctl 3.6.0 检查线程数，依赖安装在本地忽略目录 artifacts/latency_lib。

```powershell
$env:OPENBLAS_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
$env:OMP_NUM_THREADS="1"
$env:PYTHONPATH="artifacts/latency_lib"
python scripts/time_eme_receivers.py --output artifacts/latency_repro.json
```
