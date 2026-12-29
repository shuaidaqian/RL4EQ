# 校准百径接收机的离线学习与在线复现

研究点一提供已经发表的传播参考。研究点二学习接收端的等效统计并做逐帧均衡。下面按“从哪学习、部署带什么、在线读什么、评分怎么做”分开列出。

## 1　离线训练产生哪些量

| 阶段 | 输入 | 得到的量 | 核对入口 |
|---|---|---|---|
| 探测处理 | 2025 年 9 月 10 日双站月面回波，11 段各取中央 24 秒 | 按几何重标的 581 × 65 归一化联合功率谱 E | [来源和估计方法](results/eme_tracks_train01/README.md) · [程序](../eme_tracks/train.py) |
| 接收校准 | 训练日回放、捕获估噪与已登记的离线评分 | 估噪分档、反馈校正强度及相邻帧回归折扣 | [双系数折扣](results/eme_transition_train01/README.md) · [参数包](results/eme_transition_train01/receiver.npz) |
| 引入百径传播参考 | 研究点二已有的[百径功率表](results/continual_v2_physical_mapping_20261119/audit.json)和上一步离线参数 | 保留百径相对形状，用训练日的量化平均时延与接收余尾占比校准，单元内均分并使用几何环带 | [推导与数值](results/eme_projection_fit01/README.md) · [计算](../eme_projection/prior.py) |
| 部署 | 校准联合质量、原估噪分档、反馈校正和历史折扣 | 一个 [PR.npz](results/eme_projection_fit01/PR.npz)，86,457 字节 | [离线复建](../scripts/fit_eme_pr.py) · [接收接口](../lunar_pr/README.md) |

平均时延与余尾占比是 **PR 时延单元校准**使用的两项统计。共同使用的噪声分档、校正与折扣也经过离线训练。传播参考、几何投影和接收器结构是另外的已知条件。不要把整个接收器描述成只训练了两个参数。训练日末三段也用于估计原始谱，不能当作独立盲测。

在仓库根目录用研究环境运行以下命令。第一条从已训练的 E 和研究点二已有百径表重新计算 PR，再与归档核对。第二条可选，生成一个新的部署文件，已有文件不会被覆盖。它们只复建最后一步，无需源回波。完整上游训练用上表的来源、训练代码和原协议。

```powershell
python -m scripts.fit_eme_pr
python -m scripts.fit_eme_pr --dest artifacts/rebuilt/PR.npz
python -m pytest -q -p no:cacheprovider tests/test_lunar_pr.py tests/test_eme_projection.py
```

## 2　每段连续接收的输入与输出

1. 前端在捕获段完成定时、粗频偏、合并和功率归一化。输入外部几何全宽与估计的复噪声线性功率。真实双路录波使用静默区和捕获段的功率差。复轨迹合成回放使用前 2560 个已知符号的卷积拟合残差。两条路径随各自协议固定。
2. 每段独立发射创建一个接收实例。每帧只提交 1024 个复样本和 224 个已知更新导频。数据为单载波 BPSK，符号率 50 ksym/s。导频实际位置由 `Stream.positions()` 给出，分成四簇。另 32 位保留，768 位用于输出和事后评分。
3. 当前帧到齐后用导频更新频率分布，在双系数近似下预测复信道和不确定度，再结合软判决做当帧回归与检测。成功后才向下一帧传递状态。见[条件回归](eme_transition_method.md)和[接收端调用示例](../lunar_pr/README.md)。
4. 主方法 J 采用相邻帧联合模型。S 允许前后两帧频率不同。SP 在 S 上增加预测证据判别。比较三种方法时保持 PR、输入和捕获估噪相同。文件接口按帧保存 768 位硬判决、软值和当前诊断，供外部评分。每帧信号时长 20.48 毫秒，算法的帧内观察延迟与实际处理耗时分开衡量。

### 可选的幅度校正对照

独立发布包提供 J、S、SP。复现[按需导频分支](results/eme_gain_guard01/README.md)需在完整研究仓库根目录运行。以下用 `span_hz` 表示几何全宽，`noise` 表示归一化后的复噪声线性功率，`frames` 依次给出本段每帧的复样本与 224 个实数正负一导频。

```python
from eme_gain.guard import Guarded
from eme_gain.guard_input import FIT, PARAM
from eme_gain.receiver import projection
from eme_integrated.run import PR
from eme_transition.train import read

rx = Guarded(projection(PR, span_hz), noise, read(PARAM)["log_rms"], read(FIT)["limits"])
for samples, pilots in frames:
    z, info = rx.step(samples, pilots)
    used_correction = info["active"]
```

同一段内只构造一次接收机。每帧都推进两路历史，开关只选择输出。`used_correction` 为真表示此帧使用了导频校正分支。更换独立发射时按新段的捕获参数重新构造。仅核验已有开关记录及[混合变化逐位结果](results/eme_gain_stream01/README.md)时可执行

```powershell
python -m pytest -q -p no:cacheprovider tests/test_eme_gain_guard_archive.py tests/test_eme_gain_stream_archive.py
```

## 3　从保存的判决复算已有证据

归档的 `wrong` 是按位异或后每 8 个数据位打包成一字节的记录，一帧 96 字节。测试先核对来源与摘要，再独立解包、按方案合并和核对方向。以下步骤不会重抽载荷或噪声。完整的 `audit` 和 `check-real` 还会核对版本或来源，需要保留相应研究工作区。轻量部署包可以单独接收，不能代替研究归档。

```powershell
python -m pytest -q -p no:cacheprovider tests/test_eme_projection_archive.py tests/test_eme_projection_real_archive.py tests/test_eme_integrated_archive.py
python -m eme_projection.run audit
python -m eme_projection.run check-real
python -m eme_integrated.run audit
python -m eme_integrated.run check-real
python scripts/plot_eme_pr.py
python scripts/plot_eme_controls.py eme_integrated01
```

- [先验归因](results/eme_projection01/README.md)每段两窗，取第 1–96 和 865–960 帧，各自独立启动。用于区分百径形状与训练日校准，两窗之间没有接收状态传递。
- [同刻帧龄](results/eme_integrated01/README.md)每段 15 个完整块，每块 64 帧。从三个起点分别接收 5、24、64 帧，在完全相同的末五帧比较。比较相对冻结优势的增长时只取末三帧，避免首两帧的构造性平局。
- [六段原始 BPSK](results/eme_integrated_real01/README.md)每段全程保持接收状态。同时给出分段和合并结果。实录没有人为设定的四档信噪比，不能与轨迹回放合并成一个显著性检验。

## 4　怎样追加真正的新验证

先区分新增观测日期、同日不同时段和已有轨迹的新随机刺激。已看过的测试波形即使重新抽取 BPSK 和噪声，仍属于已知轨迹的复核。新实验需在接触评分前登记用途、来源划分、输入版本、模型与判据。合成刺激先在 [种子登记程序](../evaluation/seed_registry.py)登记未用种子，生成后核验来源、载荷和噪声摘要。复查现有结果使用审计命令，避免对已登记的实验重新运行建库流程。

原始回波来源、文件用途和署名见[实测路线](eme_measured_route.md)。部署包只含接收所需参数和代码，不提供原始录波。
