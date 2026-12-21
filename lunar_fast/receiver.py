"""局部频率响应只用于估计期望传播增益。数据与信道求解保持线性卷积。"""
from dataclasses import replace

import numpy as np
from scipy.fft import fft, ifft

from eme_learned.calibrate import index
from eme_native.kernel import Kernel
from eme_reliability.mean import Reliable
from eme_reliability.readout import Capture, posterior
from measured_eme.receiver import N


def eigenvalues(basis, h, inv):
    """取四段中心的瞬时信道。实 BPSK 对应正负频率能量之和。"""
    power = abs(fft(basis[128::256] @ h.T, N, axis=1))**2
    mirrored = np.roll(power[:, ::-1], 1, axis=1)
    return (power+mirrored)*inv.reshape(4, 256).mean(1)[:, None]


def refine(kernel, record, data, rounds, damping):
    basis, h, y, inv, known, z = record
    spectrum = eigenvalues(basis, h, inv)
    t, eta = 1., np.zeros_like(z[data])
    residual = 0.
    gains = []
    for j in range(rounds+1):
        g = float(np.clip(np.mean(spectrum/(spectrum+t)), 1e-6, 1.-1e-6))
        gains.append(g)
        logit = z[data]*(t/(1.-g))-eta
        if j == rounds:
            break
        change = posterior(logit, t, eta, t*g/(1.-g), damping)
        if change is None:
            break
        if j == 0:
            transformed = fft(h, kernel.size, axis=0)
        t, eta = change
        m = np.zeros(N)
        m[data] = eta/t
        estimate = (basis*ifft(transformed*fft(m, kernel.size)[:, None], axis=0)[:N]).sum(1)
        v, info = kernel.detect(basis, h, y-estimate, inv/t, known)
        z = v+m
        residual = max(residual, info["residual"])
    return logit, gains, residual


class Fast(Reliable):
    """输入预先学习的模型及分档规则。保留校准曲线，单独设置求解精度与最大迭代次数。"""
    def __init__(self, model, rule, noise, *, tol, steps, rounds):
        if (type(steps) is not int or steps not in (1, 2, 3) or type(rounds) is not int
                or rounds not in (1, 2) or not 0 < tol <= .02 or model.fitted.rate != 50):
            raise ValueError("快速配置无效")
        alpha = rule["alpha"][index(noise, rule["centers"])]
        super().__init__(model.fitted, noise, model.moments, alpha=alpha)
        self.config = replace(self.config, steps=steps)
        inner = Kernel(self.model.length, self.config.rank, tol=tol)
        self.kernel = Capture(inner, self.gram, self.layout.data, alpha)
        self.rounds = rounds
        self.tol = tol
        self.damping = rule["damping"]
        self.output = None

    def reset(self):
        super().reset()
        self.output = None

    def _estimate(self, rx, pilot):
        self.output = None
        try:
            z, info = super()._estimate(rx, pilot)
            out, gains, err = refine(self.kernel.inner, self.kernel.record,
                                     self.layout.data, self.rounds, self.damping)
        finally:
            self.kernel.record = None
        info["residual"] = max(info["residual"], err)
        if info["residual"] > 1.05*self.tol or not np.isfinite(out).all():
            raise ArithmeticError("求解未达到该档容差")
        self.output = out
        info.update(gains=gains, tolerance=self.tol)
        return z, info

    def step(self, rx, pilot):
        _, info = super().step(rx, pilot)
        return self.output, info
