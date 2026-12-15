"""独立于接收机的逐符号时变卷积。该模块产生用于压力测试的合成观测。"""
from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from measured_eme.observations import DATA

N = 1024
RATE = 10000
L = 117


@dataclass(frozen=True)
class Path:
    kind: str
    first: float
    last: float
    events: tuple  # 相对第一帧数据首样本，允许发生在帧中间

    def frequency(self, n):
        t = np.arange(-N, n*N)
        if self.kind == "ramp":
            return self.first + np.clip(t/(N*n-1), 0, 1)*(self.last-self.first)
        count = np.searchsorted(self.events, t, side="right")
        return np.where(count%2, self.last, self.first)


def draw_path(rng, kind):
    sign = rng.choice([-1., 1.])
    first, last = (float(x) for x in rng.uniform(2.75, 4.25, 2)*[sign, -sign])
    spans = {"fixed": [], "ramp": [], "step": [(52, 76)],
             "repeat": [(24, 33), (56, 67), (91, 100)]}
    times = tuple(int(rng.integers(a*N, b*N)) for a, b in spans[kind])
    return Path(kind, first, last, times)


def phase(hz):
    # 在每个采样间隔内积分，频率跳变不重置累积相位。
    cycles = np.r_[0., np.cumsum(hz[:-1])]/RATE
    return np.exp(2j*np.pi*cycles)


def scatter(history, amplitude, freq, block=128):
    """每个时延和频率格一个复正弦。分块递推只节约内存，不进行时间插值。"""
    n = len(history)
    if n%block or history.shape[1] != len(amplitude) or amplitude.shape != freq.shape:
        raise ValueError("连续卷积尺寸不兼容")
    omega = 2j*np.pi*freq/RATE
    basis = np.exp(np.arange(block)[:, None, None]*omega)
    turn = np.exp(block*omega)
    a = amplitude.copy()
    y = np.empty(n, complex)
    for i in range(0, n, block):
        h = np.einsum("tlf,lf->tl", basis, a)
        y[i:i+block] = np.einsum("tl,tl->t", h, history[i:i+block])
        a *= turn
    return y


def synthesize(seed, scene, frames):
    profile, q, motion = scene
    rng = np.random.default_rng(seed)
    with np.load(DATA/"maps.npz") as maps:
        w = maps[f"obs{profile}_q{q}"]
    if w.shape != (L, 65) or not np.isclose(w.sum(), 1.) or w.min()<0:
        raise ValueError("散射图几何或归一化有误")
    path = draw_path(rng, motion)
    hz = path.frequency(frames)
    frequency = np.arange(-32, 33)*.5 + rng.uniform(-.25, .25, w.shape)
    def circular(shape):
        return (rng.standard_normal(shape)+1j*rng.standard_normal(shape))/np.sqrt(2.)
    a = circular(w.shape)*np.sqrt(w)
    # 包括捕获之前的 L−1 个符号，不让帧边界出现人为零填充。
    tx = rng.choice([-1., 1.], len(hz)+L-1)
    history = sliding_window_view(tx, L)[:, ::-1]
    clean = scatter(history, a, frequency)*phase(hz)
    noise = circular(len(hz))
    return (tx[L-1:].reshape(-1, N), clean.reshape(-1, N), noise.reshape(-1, N),
            hz.reshape(-1, N)[1:].mean(1), path)
