"""在最后一次信道估计之后对 BPSK 做标量方差的期望传播，不改跨帧状态。"""
import numpy as np
from scipy.fft import fft, ifft

from measured_eme.receiver import N
from .mean import Corrected, Reliable


class Capture(Corrected):
    """保留最后一次检测的局部量，不保留任何额外发送符号。"""

    def detect(self, basis, h, y, inv, known):
        z, info = super().detect(basis, h, y, inv, known)
        self.record = (basis, h, y, inv, known, z)
        return z, info


def chirp(data):
    """固定的实调频探针，仅估计数据子空间的平均线性响应。"""
    v = np.zeros(N)
    i = np.flatnonzero(data)
    k = np.arange(len(i))
    angle = (2*k*k) % (4*len(i))
    v[i] = np.where((angle <= len(i)) | (angle >= 3*len(i)), 1., -1.)
    return v


def posterior(logit, precision, natural, ext, damping):
    """先匹配 BPSK 一二阶矩，再减去传入高斯消息，按自然参数阻尼。"""
    soft = np.tanh(logit)
    var = max(.01, float(np.mean(1.-soft**2)))
    candidate = 1./var-ext
    if candidate <= 1.:
        return None
    new_precision = (1.-damping)*precision+damping*candidate
    new_natural = (1.-damping)*natural+damping*(soft/var-logit)
    mean = np.clip(new_natural/new_precision, -1., 1.)
    return new_precision, mean*new_precision


def refine(kernel, record, data, probe, rounds, damping):
    basis, h, y, inv, known, base = record
    transformed = fft(h, kernel.size, axis=0)

    def forward(x):
        a = fft(x, kernel.size)
        return (basis*ifft(transformed*a[:, None], axis=0)[:N]).sum(1)

    # 检测器先扣除已知波形。加回该项后即可复用同一求解器估计响应。
    q = known.copy()
    q[:N] += probe
    response = forward(q)
    z = base
    t, natural = 1., np.zeros_like(z[data])
    out = [z[data]]
    residual, gains = 0., []
    for iteration in range(rounds+1):
        u, stat = kernel.detect(basis, h, response, inv/t, known)
        residual = max(residual, stat["residual"])
        gain = np.clip(float(u @ probe/(probe @ probe)), 1e-6, 1.-1e-6)
        gains.append(float(gain))
        # 线性后验的每维平均方差为 (1-gain)/t。除去输入高斯项。
        logit = z[data]*(t/(1.-gain))-natural
        ext = t*gain/(1.-gain)
        if iteration:
            out.append(logit)
        if iteration == rounds:
            break
        update = posterior(logit, t, natural, ext, damping)
        if update is None:
            break
        t, natural = update
        prior = np.zeros(N)
        prior[data] = natural/t
        # 保留位置的先验均值始终为零。未知位置共用标量方差近似。
        correction, stat = kernel.detect(basis, h, y-forward(prior), inv/t, known)
        residual = max(residual, stat["residual"])
        z = prior+correction
    if residual > 1.05e-5 or not np.isfinite(out).all():
        raise ArithmeticError("期望传播求解未通过残差检查")
    out.extend([out[-1]]*(rounds+1-len(out)))
    return np.stack(out), dict(gains=gains, ep_residual=residual)


class Readout(Reliable):
    def __init__(self, *args, rounds=2, damping=.5, **kwargs):
        super().__init__(*args, **kwargs)
        if type(rounds) is not int or rounds < 1 or not 0. < damping <= 1.:
            raise ValueError("迭代轮数或阻尼无效")
        self.rounds, self.damping = rounds, damping
        self.kernel = Capture(self.kernel.inner, self.gram, self.layout.data, self.kernel.alpha)
        self.probe = chirp(self.layout.data)
        self.outputs = None

    def _estimate(self, rx, pilot):
        self.outputs = None
        z, info = super()._estimate(rx, pilot)
        try:
            self.outputs, stats = refine(self.kernel.inner, self.kernel.record, self.layout.data,
                                         self.probe, self.rounds, self.damping)
            info.update(stats)
            info["residual"] = max(stats["ep_residual"], info["residual"])
        finally:
            self.kernel.record = None
        # 回传原值以保持跨帧软尾和端点与无附加检测的接收机完全相同。
        return z, info

    def step(self, rx, pilot):
        base, info = super().step(rx, pilot)
        if not np.array_equal(base, self.outputs[0]):
            raise ArithmeticError("基础检测输出不一致")
        return self.outputs[-1], info
