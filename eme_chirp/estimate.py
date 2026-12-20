"""调频序列的时延分离、保护频带估噪和连续缺口检验。"""
from dataclasses import dataclass

import numpy as np
from scipy.fft import fft, ifft
from scipy.ndimage import uniform_filter

from .source import N, Q, RATE, STEP, TAPS


@dataclass(frozen=True)
class Bands:
    size: int
    stride: int
    width: float
    offset: float = 0.

    def __post_init__(self):
        if self.size % RATE or self.stride not in (1, 2) or not 0 < self.width < 14:
            raise ValueError("频带设计需要整秒、原速率或二抽一、保护频带内的半宽")
        if np.unique(self.index % (self.size//self.stride)).size != self.index.size:
            raise ValueError("时延单元之间存在频域混叠")

    @property
    def seconds(self):
        return self.size//RATE

    @property
    def centers(self):
        return np.rint(self.seconds*(self.offset + STEP*np.arange(TAPS))).astype(np.int64)

    @property
    def offsets(self):
        b = int(np.floor(self.width*self.seconds))
        return np.arange(-b, b+1)

    @property
    def index(self):
        return self.centers[:, None] + self.offsets[None, :]

    @property
    def guards(self):
        v = np.arange(14*self.seconds, 19*self.seconds)
        return self.centers[:, None] + np.r_[-v, v]


def coefficients(z, bands):
    if z.shape != (bands.size//bands.stride,) or not np.isfinite(z).all():
        raise ValueError("采样长度或数值错误")
    ft = fft(z)
    return ft[bands.index % len(z)] / len(z)


def gains(z, bands, *, shrink=True):
    """噪声由每个时延单元的保护频带合并估计。以邻域平均功率估计有效信号比例。"""
    ft = fft(z)
    sample_power = abs(ft[bands.index % len(z)])**2 / len(z)
    noise = float(np.median(abs(ft[bands.guards % len(z)])**2)/len(z)/np.log(2.))
    if not shrink:
        return np.ones_like(sample_power), noise
    width = max(1, 2*(bands.seconds//4)+1)
    smooth = uniform_filter(sample_power, size=(5, width), mode="reflect")
    return np.maximum(0., 1.-noise/np.maximum(1e-16, smooth)), noise


def reconstruct(coef, bands, *, shift=0):
    """在时刻 stride*i+shift 恢复解调样本。"""
    n = bands.size//bands.stride
    ft = np.zeros(n, complex)
    phase = np.exp(2j*np.pi*shift*bands.index/bands.size) if shift else 1.
    ft[bands.index % n] = n*coef*phase
    return ifft(ft)


def skill(actual, predicted):
    if len(actual) == 0 or not np.isfinite(predicted).all() or np.sum(abs(actual)**2) <= 0:
        raise ValueError("预测检查的参考或结果无效")
    return float(1. - np.sum(abs(predicted-actual)**2)/np.sum(abs(actual)**2))


def gaps(size):
    """每 100 ms 取 1 ms，起点在该段内按确定性互素步长移动。两端各多遮四个符号。"""
    blocks, rem = divmod(size, RATE//10)
    if rem:
        raise ValueError("窗口长度不符")
    i = np.arange(blocks)
    start = i*(RATE//10) + 500 + (1373*i) % 3803
    mask = np.zeros(size, bool)
    inner = np.zeros(size, bool)
    for a in start:
        mask[a-4:a+54] = True
        inner[a:a+50] = True
    return mask, inner


def interpolate(observed, missing, bands, iterations=8):
    """输入中缺口已清零。固定估噪和增益，在缺口处更新重构。"""
    if np.any(observed[missing]) or bands.stride != 1 or iterations < 1:
        raise ValueError("只允许传入已遮蔽的整速率样本")
    g, noise = gains(observed, bands)
    z = observed.copy()
    trace = []
    for _ in range(iterations):
        coef = coefficients(z, bands)*g
        gap = reconstruct(coef, bands)[missing]
        trace.append(float(np.sqrt(np.mean(abs(gap-z[missing])**2))))
        z[missing] = gap
    return z[missing], trace, noise


def validation(z, width):
    n = len(z)
    out = {}
    for label, shift in (("target", 0.), ("offset", .5*STEP)):
        b = Bands(n, 2, width, shift)
        a = coefficients(z[::2], b)
        g, floor = gains(z[::2], b)
        plain = skill(z[1::2], reconstruct(a, b, shift=1))
        shrink = skill(z[1::2], reconstruct(a*g, b, shift=1))
        out[label] = dict(even_to_odd=shrink, plain=plain, guard=floor)
    missing, inner = gaps(n)
    observed = np.where(missing, 0., z)
    pred, trace, floor = interpolate(observed, missing, Bands(n, 1, width))
    out["gaps"] = dict(skill=skill(z[inner], pred[inner[missing]]), withheld=int(missing.sum()),
                       scored=int(inner.sum()), guard=floor, increments=trace)
    return out


def extract(z, width, *, shrink=True):
    bands = Bands(len(z), 1, width)
    g, noise = gains(z, bands, shrink=shrink)
    return bands, coefficients(z, bands)*g, noise


def trajectory(coef, bands, start_symbol, output_rate=100):
    """从频域系数恢复完整延迟网格的慢变复包络，每秒 output_rate 个节点。"""
    if bands.offset or output_rate <= 2*bands.width or bands.stride != 1:
        raise ValueError("复轨迹需要未错位分带和足够的时间采样率")
    length = bands.seconds * output_rate
    spectrum = np.zeros((length, TAPS), complex)
    spectrum[bands.offsets] = coef.T
    h = ifft(spectrum, axis=0)*length
    # 先去除整数频格与真实调频音调的偏差，再补偿截取起点和延迟对应的常相位。
    ell = np.arange(TAPS, dtype=float)
    detune = bands.centers/bands.seconds - ell*STEP
    cycles = (Q/N)*ell*((ell-1)/2.-start_symbol)
    t = np.arange(length)/output_rate
    return h*np.exp(2j*np.pi*(t[:, None]*detune + np.remainder(cycles, 1.)))
