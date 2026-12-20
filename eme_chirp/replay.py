"""在实测复轨迹上做逐符号线性时变卷积，用原探测信号校验重放。"""
import numpy as np
from scipy.fft import fft, ifft, next_fast_len

from .estimate import reconstruct
from .source import RATE, TAPS, ideal

DENSITY = 100
HOP = RATE // DENSITY
OFFSETS = np.arange(-4, 6)


def weights():
    """每个采样时刻共用相同的十节点插值权重。"""
    t = np.arange(HOP)/HOP
    cols = []
    for i in OFFSETS:
        others = OFFSETS[OFFSETS != i]
        cols.append(np.prod((t[:, None]-others)/(i-others), axis=1))
    return np.stack(cols)


def propagate(h, first, tx, batch=64):
    """tx 含开始评分前的 TAPS-1 个符号。first 是首个输出相对复轨迹的符号索引。"""
    n = len(tx)-TAPS+1
    if first % HOP or n <= 0 or first//HOP+OFFSETS[0] < 0 or batch < 1:
        raise ValueError("首个输出需要在节点上，且需保留完整左侧插值区和前置符号")
    blocks = (n+HOP-1)//HOP
    start = first//HOP
    if h.ndim != 2 or h.shape[1] != TAPS or start+blocks+OFFSETS[-1] > len(h):
        raise ValueError("轨迹长度或时延维数不符")
    size = next_fast_len(HOP+TAPS-1)
    kernel = fft(h, size, axis=1)
    samples = np.pad(tx, (0, blocks*HOP-n))
    windows = np.lib.stride_tricks.sliding_window_view(samples, HOP+TAPS-1)[::HOP]
    out = np.zeros((blocks, HOP), complex)
    for i in range(0, blocks, batch):
        j = min(blocks, i+batch)
        u = fft(windows[i:j], size, axis=1)
        for k, w in zip(OFFSETS, WEIGHTS, strict=True):
            y = ifft(u*kernel[start+i+k:start+j+k], axis=1)
            # 丢弃时域混叠的前 TAPS-1 点，余下各点等于逐点线性卷积。
            out[i:j] += y[:, TAPS-1:TAPS-1+HOP]*w
    return out.ravel()[:n]


WEIGHTS = weights()
WEIGHTS.flags.writeable = False


def closure(h, coef, bands, start_symbol):
    """重构原探测，用独立频域路径核对常相位、延迟方向和所有节点间插值。"""
    first = RATE
    end = bands.size-RATE
    x = ideal(np.arange(first-TAPS+1, end) + start_symbol)
    y = propagate(h, first, x)
    expected = reconstruct(coef, bands)[first:end]*x[TAPS-1:]
    residual = y-expected
    energy = np.sum(abs(expected)**2)
    if not energy > 0 or not np.isfinite(residual).all():
        raise ValueError("无效探测重构")
    return dict(count=len(y), relative_rms=float(np.sqrt(np.sum(abs(residual)**2)/energy)),
                max_abs=float(max(abs(residual))), knot_max=float(max(abs(residual[::HOP]))))
