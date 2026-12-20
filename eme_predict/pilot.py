"""用带非零均值的条件导频似然替换原频率评分，每帧只积累一次。"""
import numpy as np
from scipy.linalg import solve_triangular
from scipy.linalg.lapack import zpotrf

from eme_compact.receiver import Evidence
from measured_eme.calibrate import reset_update
from measured_eme.receiver import A, N


def condition(power, obs, cross, edge, visible, beta):
    """逐时延条件化。cross 是四簇中心到本帧起点的互协方差。"""
    ref, var = edge.reference[visible], edge.variance[visible]
    ok = (ref > 1e-14) & (var < ref)
    v = np.maximum(var, 1e-14)
    precision = np.where(ok, beta*(1./v - 1./np.maximum(ref, 1e-14)), 0.)
    eta = np.where(ok, beta*edge.mean[visible]/v, 0.)
    factor = 1. / (1. + power*precision)
    mu = cross * (factor * eta)[:, None, :]
    gain = cross[:, :, None, :] * cross[:, None, :, :].conj()
    posterior = obs - gain * (factor * precision)[:, None, None, :]
    return mu, posterior


def dense(rows, obs):
    """仅构造每个下三角簇对。每个时延保持对角，簇间相关。"""
    g, n = rows.shape[:2]
    out = np.empty((len(obs), g, n, g, n), complex)
    for i in range(g):
        for j in range(i+1):
            out[:, i, :, j, :] = (rows[i]*obs[:, i, j, None, :]) @ rows[j].T
    return out.reshape(len(obs), A, A)


def whitened_scores(channels, variance, rotated, spectrum, mean):
    """共享旋转表的紧凑分解。附加一列负预测均值，避免逐频点求解。"""
    x = np.empty((A, rotated.shape[1]+1), complex, order="F")
    x[:, :-1] = rotated
    out = []
    for a, v, mu in zip(channels, variance, mean, strict=True):
        a.flat[::A+1] += v
        # 原生内核以列主序写下三角，调用前统一转为行主序的矩阵视图。
        lower, info = zpotrf(np.asfortranarray(a), lower=1, clean=0, overwrite_a=1)
        if info:
            raise ArithmeticError("条件导频协方差分解失败")
        x[:, -1] = -mu
        z = solve_triangular(lower, x, lower=True, check_finite=False)
        gram = z.conj().T @ z
        energy = np.sum((gram @ spectrum)*spectrum.conj(), axis=0).real
        out.append(-energy - 2*np.log(lower.diagonal().real).sum())
    return np.stack(out)


class PredictivePilot:
    """条件独立近似只用于未知发射符号，使用 224 处当前导频，排除其他标签。"""

    def __init__(self, frequency, refiner, beta, *, adjust_missing=True):
        if not 0 <= beta <= 1:
            raise ValueError("预测信息比例越界")
        self.original, self.refiner = frequency, refiner
        self.beta, self.adjust_missing = beta, adjust_missing
        m = self.model = frequency.model
        self.obs = np.stack([o for o, _, _ in m.spectra])
        self.cross = np.stack([p[0].conj() for _, p, _ in m.spectra])
        self.power = m.w.sum(-1)[:, m.visible]
        self.variance = np.stack([v + m.noise for _, _, v in m.spectra])
        self.spectrum = np.vstack((frequency.spectrum, np.ones(len(m.freq))))
        self.missing = (~m.mask).reshape(m.groups, m.size, -1).astype(float)
        self.index = np.where(m.mask, m.index, N).reshape(m.groups, m.size, -1)
        self.fast = hasattr(frequency, "form")
        if self.fast:
            self.table = np.zeros((len(self.obs), m.groups, m.groups, m.length), complex)

    def channels(self, rows, obs, pilot):
        if not self.fast:
            return dense(rows, obs)
        self.table[:, :, :, self.model.visible] = obs
        out = np.empty((len(obs), A, A), complex)
        self.original.form(self.model.length, len(obs), pilot.ctypes.data,
                           self.table.ctypes.data, out.ctypes.data)
        return out.swapaxes(1, 2)

    def parameters(self, known, pilot, edge):
        m = self.model
        mu, obs = condition(self.power, self.obs, self.cross, edge, m.visible, self.beta)
        rows = known[self.index]
        mean = (rows @ mu[..., None]).reshape(len(obs), A)
        var = self.variance
        if self.adjust_missing:
            # 不可见时延保留历史边缘能量。可见但符号未知的部分用条件二阶矩。
            delta = (np.abs(mu)**2 + np.diagonal(obs, axis1=1, axis2=2).real.swapaxes(1, 2)
                     - self.power[:, None, :])
            var = var + (self.missing @ delta[..., None]).reshape(len(obs), A)
            var = np.maximum(m.noise, var)
        return self.channels(rows, obs, pilot), var, mean

    def update(self, rx, pilot):
        edge = self.refiner.edge
        if edge is None or self.beta == 0:
            return self.original.update(rx, pilot)
        if (rx.shape != (N,) or not np.isfinite(rx).all() or pilot.shape != (A,)
                or not np.isin(pilot, (-1, 1)).all()):
            raise ValueError("需要 1024 个复样本和 224 个已知双极性符号")
        m = self.model
        pilot = np.require(pilot.real, dtype=float, requirements=("C", "A"))
        known = np.zeros(N+1)
        known[m.positions] = pilot
        channels, variance, mean = self.parameters(known, pilot, edge)
        rotated = rx[m.positions, None]*self.original.time
        score = whitened_scores(channels, variance, rotated, self.spectrum, mean)
        weights = reset_update(m.weight, m.logprior, score, m.hazard)
        if not np.isfinite(weights).all():
            raise ArithmeticError("条件频率后验无效")
        m.weight = weights
        return Evidence(known[:N], weights, float(weights.sum(0) @ m.freq))
