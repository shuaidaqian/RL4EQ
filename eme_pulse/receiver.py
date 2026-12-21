"""在隐变量中做相关抽头回归，折回实际接收时延后检测。"""
from functools import lru_cache

import numpy as np
from scipy.fft import fft, ifft
from scipy.signal import lfilter

from eme_bridge.receiver import Edge, condition, marginal
from eme_direct.receiver import manual
from eme_native.receiver import posterior_blocks
from eme_predict.receiver import Receiver
from eme_soft.state import symbols
from eme_tracks.train import EXPORT, fit, read
from measured_eme.receiver import GRID, N


@lru_cache(maxsize=1)
def learned_rho():
    entries = read(EXPORT.with_name("training.json"))["records"].values()
    return float(np.mean([r["tap_cross"][0][0] for r in entries]))


def ratio(rho):
    """取 |a| < 1 的实根，保证一次因果滤波稳定可逆。"""
    if not -.5 < rho < .5:
        raise ValueError("一阶实相关系数应在开区间 (−0.5, 0.5) 内")
    return 2.*rho/(1.+np.sqrt(1.-4.*rho**2))


def factor(power, a):
    """求解隐抽头功率使 (q_l+a²q_{l−1})/(1+a²)=p_l。"""
    if not np.isfinite(power).all() or np.min(power) < 0 or not abs(a) < 1:
        raise ValueError("时延功率或因子无效")
    if a == 0:
        return np.ones_like(power)
    q = lfilter([1.+a*a], [1., a*a], power)
    if np.any(q < 0):
        raise ValueError("该时延分布不能采用指定的一阶相关")
    # 消去最后一个隐抽头，保证前向和伴随均在 581 抽头内。丢失能量计入截断噪声。
    q[-1] = 0.
    return np.divide(q, power, out=np.zeros_like(q), where=power > 0)


def mix(x, a, *, variance=False):
    """隐变量到有效抽头的双对角映射。方差按分块独立近似传递。"""
    if a == 0:
        return x
    s = np.sqrt(1.+a*a)
    y = x.copy()
    y[1:] += (a*a if variance else a)*x[:-1]
    return y/(s*s if variance else s)


def design(mu, a):
    # 负时刻存在右侧尾部，需循环移一位。零填充区隔开有效观测与非因果环绕项。
    return (mu + a*np.roll(mu, 1))/np.sqrt(1.+a*a) if a else mu


class PulseReceiver(Receiver):
    """跨帧回归传递隐抽头。频率预测仍使用有效抽头的边缘，不重复计入证据。"""

    def __init__(self, fitted, noise, moments, *, rho, strength=.5, beta=.5):
        if fitted.rate != 50 or fitted.rank != 2:
            raise ValueError("当前相关抽头实现面向 50 千符号每秒二阶时间基")
        super().__init__(fitted, noise, native=True, strength=strength, beta=beta, moments=moments)
        self.a = ratio(rho)
        self.latent = None
        self.pending_latent = None

    def reset(self):
        super().reset()
        self.latent = self.pending_latent = None

    def step(self, rx, pilot):
        self.pending_latent = None
        try:
            z, stats = super().step(rx, pilot)
            self.latent = self.pending_latent
            return z, stats
        finally:
            self.pending_latent = None

    def _estimate(self, rx, pilot):
        p = self.frequency.update(rx, pilot)
        s, k, a = self.refiner, self.kernel, self.a
        prob = p.weight.sum(1)
        power = prob @ s.marginal
        cov = np.einsum("q,qlij->lij", prob, s.covs)
        # 保留每格的条件时间形状，按隐抽头功率重标度，避免对矩阵直接反卷积。
        cov = cov*factor(power, a)[:, None, None]
        center, conditional = condition(cov, s.basis[0], self.latent, s.strength)
        omega = 2j*np.pi*p.hz/50000.
        demod = rx*np.exp(omega*np.arange(N)).conj()
        omitted = max(0., float(1.-np.trace(cov, axis1=1, axis2=2).real.sum()/len(GRID)))
        known = np.zeros(k.size)
        known[:N] = p.known
        if self.previous is not None:
            known[1-k.length:] = self.previous
        var_tail = np.zeros(k.size)
        var_tail[1-k.length:] = 1.-known[1-k.length:]**2
        tail = fft(var_tail)
        mu = known.copy()
        stats = dict(hz=p.hz, q2=float(prob[-1]), residual=0., history=self.previous is not None,
                     iterations=[], pulse=a, omitted=omitted)
        for step in range(1+self.config.steps):
            if step:
                mu[:N] = symbols(p.known, self.layout.data, z, method=self.config.method)
            # 符号残差的功率用物理时延边缘，观测均值则使用滤过的回归设计。
            energy = np.convolve(np.concatenate((mu[1-k.length:], mu[:N]))**2, power, mode="valid")
            inv = 1./(self.model.noise + np.maximum(0., 1.-energy))
            u = design(mu, a)
            spec = fft(self.gram*inv[:, None, None], k.size, axis=0)
            diag = ifft(spec*fft(u*u).conj()[:, None, None], axis=0)[:k.length]
            post = posterior_blocks(conditional, diag)
            b, d = k.regress(s.basis, u, demod, inv, center, diag, post)
            physical = mix(b, a)
            # 最后一个隐抽头为零，滤波能量归一，检测需要的边缘方差之和保持。
            var = np.sum((s.basis @ post.sum(axis=0))*s.basis.conj(), axis=1).real
            h = physical[:, :, None]*physical[:, None, :].conj()
            c = ifft(fft(h, k.size, axis=0)*tail[:, None, None], axis=0)[:N]
            v = np.einsum("ng,ngh,nh->n", s.basis, c, s.basis.conj()).real
            inv = 1./(self.model.noise+omitted+var.clip(min=0)+v.clip(min=0))
            z, e = k.detect(s.basis, physical, demod, inv, known)
            stats["residual"] = max(stats["residual"], d["residual"], e["residual"])
            stats["iterations"].append((d["it"], e["it"]))
        edge = Edge(np.exp(omega*N)*(b @ s.end), marginal(post, s.end), marginal(cov, s.end))
        self.pending_latent = edge
        s.pending = Edge(mix(edge.mean, a), mix(edge.variance, a, variance=True),
                         mix(edge.reference, a, variance=True))
        stats["initial_iterations"] = stats["iterations"][0][1]
        return z, stats


def build(kind, span, noise, *, rho, strength=.5, beta=.5):
    if kind == "hand":
        fitted, moments = manual()
    else:
        model = fit(span, kind)
        fitted, moments = model.fitted, model.moments
    return PulseReceiver(fitted, noise, moments, rho=rho, strength=strength, beta=beta)
