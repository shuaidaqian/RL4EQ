# 对月反射 BPSK 持续均衡器 PR

这个接收器用于已完成捕获、粗同步、合并和符号采样的 50 千符号每秒单载波 BPSK。每帧 1024 个复样本，时长 20.48 毫秒。它需要几何多普勒全宽、捕获噪声功率和每帧 224 个更新导频。它不接收数据标签、真实信道或未来帧。32 个保留位置不参与反馈。软件按帧因果，处理时间另计。

PR.npz 含从已发表的百径功率参考和实测离线统计得到的接收先验，以及已训练的噪声分档和反馈、折扣曲线。它不含回波录音。每个会话开始时按几何全宽形成对应的时延和相关表。运行期间保留频率后验、信道信息与上一帧软尾部，离线文件保持只读。

## 安装与自测

建议在解压后的根目录用独立的 Python 3.12 环境。需要 C++17 编译器和支持双精度 FFTW3 接口的动态库。Windows 用 x64 Visual Studio 2022 开发者终端，测试机支持 AVX2，使用提供兼容接口的 MKL。第一行改为本机库路径，系统可直接发现 FFTW3 时可省略。下面的单线程设置只针对单个数值库，批量回放可以并行处理独立会话。

```powershell
$env:EME_FFTW = "C:\path\to\fftw3.dll"
$env:OMP_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
python -m pip install -r requirements.txt
python -m lunar_eq.build
python -m lunar_pr smoke
```

构建结果放在解压目录的 artifacts 下。自测对三种模式分别输入四帧确定性波形，检查数值、重置与首帧重现，打印判决摘要。自测不衡量 BER。

## 连续接收

```python
from lunar_pr import Stream, scale_from_quiet

# quiet 和 active 分别取自合并后的静默区与已知捕获区，均是一维复向量。
scale, noise = scale_from_quiet(quiet, active)
rx = Stream(span_hz=span_hz, noise=noise)
known_at, data_at = rx.positions()
for y, pilots in frames:
    soft, diag = rx.step(y / scale, pilots)
    bits = soft > 0
```

- `span_hz` 为外部几何给出的**全宽**，单位 Hz。不能填载波偏移或半宽。
- `noise` 为归一化后复噪声的线性功率。实录路径先用静默区和捕获区估计信号均方根，再对后续帧除以该值。若输入已归一化且配有完整已知前缀，轨迹回放可用 `noise_from_prefix(known, received)` 从开头 2560 个已知 BPSK 符号及对应复样本估计噪声。两种估计按采集条件选一种。
- `y` 是时间顺序排列的一帧 1024 个复样本。`pilots` 是按 `known_at` 排列的 224 个实数正负一。所有位置均为零起始。`soft` 对应 `data_at` 的 768 个有符号软输出，正值判为 +1，零或负值判为 −1。请勿将软值直接当作已校准的对数似然比。
- `rx.frames` 为已提交帧数。相同配置开始独立发射前调用 `rx.reset()`。接收有缺帧、几何或噪声配置改变时，请在重新捕获后新建实例。每帧都新建实例会丢失历史。
- `mode="joint"` 是主方法 J。可选 `"switch"` 为 S，允许相邻帧频率不同。`"evidence"` 为 SP，在 S 上用当前导频的预测证据决定是否舍弃历史信道信息。变化模式用于受控比较，使用时应同时检查自然输入的代价。

## 文件接口

下列命令中的两项数值仅作格式示例。波形已经归一化。两个 .npy 文件的形状分别为 (帧数, 1024) 和 (帧数, 224)，不含捕获段。程序按帧读入并写出，目标路径须不存在。

```powershell
python -m lunar_pr run --samples y.npy --pilots known.npy --span-hz 12.1 --noise 0.3 --mode joint --dest decisions.npy
```

用 `np.load("decisions.npy", allow_pickle=False)` 打开结构数组。每行含 bits、soft、hz、residual、strength、reset_probability、tested、renewed、renew_probability。最后三项表示是否测试、是否清除历史回归项和清除证据概率。未做判别时它们为假或零。频率重选概率与清除历史证据是两个不同量。
