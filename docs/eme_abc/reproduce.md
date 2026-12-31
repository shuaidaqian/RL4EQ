# 按帧调用与九轮复核

[返回比较总览](README.md) · [按时段查看结果](compare.html) · [平铺汇总表](summary.csv)

## 查看已完成的对照

浏览器直接打开 `docs/eme_abc/compare.html`。数据已经嵌入页面，无需启动本地服务器或下载波形。图表正差值表示候选少错。交互页根据原始错误计数计算差值，Stockert 实发可单独去掉最长一段，Dwingeloo 按速率和原始文件选择。在 Stockert 原始实发或连续万帧范围下，新增的 P 前缀表示只把首帧观测写入跨帧信道与频率状态，专表按当前筛选显示两种历史的校正增量。长回放的全程胜段和全程、后半均胜的联合判据在页面上分开显示。

下列命令在本分支仓库根目录运行。归档核验使用 Python、NumPy 和 SciPy，读取代码、封存参数、每段错误掩码和摘要。不会生成评估载荷、调用原始测量缓存、训练模型或写入种子登记表。

```powershell
python -B -m scripts.verify_eme_abc
```

脚本依次核对九轮归档。第一、二轮含对原始 A 的参考核对，第三轮比较相同短流和万帧旧判决，第四轮核对八个已有实发读出及保护选择，第五轮核验新站记录与逐段计数，第六轮核验历史捕获、原始文件分组、首帧重置与逐位增减，第七轮核对同一刺激下的两种历史和六个末级读出，第八轮核对校准后的分歧位、交叉熵、站内配对和采用条件，第九轮核对成对初始化、逐日和两站判据。校验成功表示已有归档自洽，不能替代从原始 IQ 重新提取和接收一次。

重建对照页、UTF-8 汇总 CSV 和 PNG 还需 Matplotlib 及中文字体。可设置 `EME_PLOT_FONT` 指定已安装的字体家族。这一命令只重写汇总目录中的三个派生文件。

```powershell
python -B -m scripts.eme_abc_overview
```

## 接收一个连续会话

[Equalizer 接口](../../eme_calibrated_prior/receiver.py)复用原生卷积核和冻结的 PR-J 跟踪器。新检出时需先构建[原生库](../../eme_native/build.py)，Windows 使用 Visual Studio x64 开发者终端，其他平台使用支持 C++17 的编译器。设置 `EME_FFTW` 为提供双精度 FFTW3 接口的库，能由系统自动发现时可省略。

```powershell
python -m eme_native.build
$env:EME_FFTW = 'D:/Anaconda3/Library/bin/mkl_rt.2.dll'
```

以上是实验机使用的动态库路径。实际调用时为每个独立会话建立新实例，同一会话不要逐帧重建。以下代码接收已经完成粗同步、两路合并和尺度归一的复观测。捕获头的发送符号只含 2,560 个已知 BPSK 符号。常规载荷开始前还按实验约定跳过完整的 5 个捕获帧。

```python
import numpy as np
from eme_calibrated_prior.receiver import Equalizer
from eme_neural.data import acquisition_noise


def decode(span_hz, known_head, received_head, frames, method="C", protect=False):
    noise = float(acquisition_noise(known_head[:2560], received_head[:2560], 581))
    rx = Equalizer(span_hz, noise, method, protect=protect)
    for wave, pilots in frames:
        soft, info = rx.step(np.asarray(wave), np.asarray(pilots))
        yield soft > 0, info
```

- `span_hz` 是由台站和月面几何计算的盘缘多普勒全宽。不要以实测解调误码反选。每帧波形为一维 1,024 点复数数组，导频为按原有布局顺序给出的 224 个已知 ±1。输出 768 个数据判决及频率、估噪档位、使用的方法和数值残差。当前帧结束后才给出该帧判决。
- `method` 为 A、B、C、C0、CR、F、BM、CM 等[第四轮已冻结方法](../protocols/eme_abc04.json)。`protect=True` 时沿用捕获估噪分档，原有软判决校正强度为零的两档使用 A。此开关尚未在两站同时通过默认启用条件。首轮的会话功率法在[单独模块](../../eme_abc/replay.py)内。
- 所有逐帧方案都保留 PR-J 的物理递推。网络在线不更新权重，校正结果不进入下一帧。部署成本含原跟踪路径和校正后的末级检测。此接口是研究验证代码，不承诺实时吞吐。

## 复核实现和测试

实验机使用 Python 3.12.7、NumPy 2.1.3、SciPy 1.15.3、PyTorch 2.11.0+cu128、Matplotlib 3.10.3 和 pytest 8.4.1。训练按 GPU 设备及版本封存，在线推断使用保存的 NumPy 数组。以下测试包含训练代码检查和原生检测，需要 PyTorch、原生库及 FFTW3 接口。

```powershell
python -B -m pytest -q -p no:cacheprovider `
  tests/test_eme_abc.py tests/test_eme_abc_results.py tests/test_eme_abc_overview.py `
  tests/test_eme_neural.py tests/test_eme_neural_results.py `
  tests/test_eme_transfercheck.py tests/test_eme_transfercheck_fit.py tests/test_eme_transfercheck_results.py `
  tests/test_eme_calibrated_channel.py tests/test_eme_calibrated_receiver.py tests/test_eme_calibrated_results.py `
  tests/test_eme_sitecheck.py
```

## 训练、测量与新实验

原始 IQ、完整训练监督和发射参考只留在本地忽略目录。研究点二原项目中的缓存可用 `EME_ORIGINAL` 指向包含 `artifacts` 的目录。九轮实验分开保存，已用刺激编号不可重新登记。要开展新训练和新评分，应使用新的实验名、输出路径和未用编号，先封存计划和来源，再生成刺激。不要修改这些已登记的输入来覆盖旧结果。

| 轮次 | 训练与接收程序 | 核心输入 |
|---|---|---|
| 01 | [eme_abc](../../eme_abc/) | 捕获头、百径参考、单日训练轨迹 |
| 02 | [eme_neural](../../eme_neural/) | 32 组仿真、33 个实测校准窗、原 PR-J 后验和复均值监督 |
| 03 | [eme_transfercheck](../../eme_transfercheck/) | 二轮已有刺激、实测等步数训练、精确仿射解、原连续万帧输入 |
| 04 | [eme_calibrated_prior](../../eme_calibrated_prior/) | 32 对接收网格投影、全量或单窗标签、估噪保护 |
| 05 | [eme_sitecheck](../../eme_sitecheck/) | 公开 WSRT 双通道探测、JPL 星历、四轮冻结模型 |
| 06 | [eme_ratecheck](../../eme_ratecheck/) | [Zenodo 5918529](https://doi.org/10.5281/zenodo.5918529) 单夜三速率实录和已有捕获清单，无新仿真 |
| 07 | [eme_historycheck](../../eme_historycheck/) | 原有六段 Stockert 实发和七条万帧回放，补充只向后传播首帧观测证据的读出组 |
| 08 | [eme_scorecal](../../eme_scorecal/) | 训练日分离的 33 个窗口，非负软值组合，两站新刺激七档和同六段实发 |
| 09 | [eme_activation](../../eme_activation/) | 三个新初始化，恒等与 SiLU，六条路线，复用第八轮校准窗口，异日四档新刺激 |

第八轮的单路接口为 `eme_scorecal.receiver.Calibrated(span, noise, method="TC")`，按帧调用 `step(wave, pilots)`。返回的是经校准的实数软判决和诊断信息，仍按严格大于零判为正符号。该接口用于复现比较。TC 未达预设的默认采用条件。

第九轮的单路接口为 `eme_activation.receiver.Equalizer(span, noise, method)`，方法可选 `CR`、`CRI`、`TCR`、`TCRI` 等。每个会话只创建一个实例，按到达顺序调用 `step(wave, pilots)`。第九轮重新训练了同名方法，不可与前几轮同名权重互换。两站的全部对照表可用 `python -B -m scripts.report_eme_decisions 8` 和 `python -B -m scripts.report_eme_decisions 9` 分别重建。

更早的接收器和训练日来源参见[原项目复建说明](../eme_pr_reproduction.md)。WSRT 只读公开数据的来源步骤为 `positions`、`acquire`、`recover`，完整取数约 1 GB。详情见[跨站报告](../results/eme_abc05/README.md)。总览和逐位归档核验都不需要重新取数。
