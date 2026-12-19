"""保留原来的慢变量推断，首次时变回归只用导频和上帧尾部作为符号均值。"""
import numpy as np
from scipy.linalg import cholesky, solve_triangular

from eme_frequency.grid import GridReceiver
from eme_soft.online import Setting
from eme_soft.state import detect, symbols
from measured_eme.calibrate import reset_update
from measured_eme.receiver import A, N
from dataclasses import dataclass


@dataclass(frozen=True)
class Evidence:
    known: np.ndarray
    weight: np.ndarray
    hz: float


class Frequency:
    """不同频移共用导频协方差。预先分解与波形无关的相位表。"""

    def __init__(self, model):
        self.model = model
        u, s, v = np.linalg.svd(model.rotate, full_matrices=False)
        k = int(np.count_nonzero(s > s[0]*1e-13))
        self.time = np.ascontiguousarray(u[:, :k]*s[:k])
        self.spectrum = np.ascontiguousarray(v[:k])
        # 每一对簇只计算两侧同时可见的时延，导频符号变化不会改变可见性。
        g, n = model.groups, model.size
        visible = model.mask.reshape(g, n, -1).any(axis=1)
        self.blocks = []
        for i in range(g):
            for j in range(i+1):
                keep = np.flatnonzero(visible[i] & visible[j])
                index = (model.index.reshape(g, n, -1)[:, :, keep])
                valid = model.mask.reshape(g, n, -1)[:, :, keep]
                self.blocks.append((i, j, np.where(valid[i], index[i], N),
                                    np.where(valid[j], index[j], N),
                                    [obs[i, j, keep] for obs, _, _ in model.spectra]))

    def update(self, rx, pilot):
        m = self.model
        if rx.shape != (N,) or not np.isfinite(rx).all() or pilot.shape != (A,) or not np.isin(pilot, (-1, 1)).all():
            raise ValueError("需要 1024 个复样本和 224 个已知双极性符号")
        known = np.zeros(N+1)
        known[m.positions] = pilot
        g, n = m.groups, m.size
        c = np.zeros((len(m.w), g, n, g, n), complex)
        for i, j, left, right, covariance in self.blocks:
            x, xt = known[left], known[right].T
            for q, block in enumerate(covariance):
                c[q, i, :, j, :] = (x*block) @ xt
        rotated = rx[m.positions, None]*self.time
        scores = []
        for a, (_, _, missing) in zip(c.reshape(-1, A, A), m.spectra, strict=True):
            a.flat[::A+1] += m.noise + missing
            lower = cholesky(a, lower=True, check_finite=False)
            whitened = solve_triangular(lower, rotated, lower=True, check_finite=False)
            energy = np.sum(np.abs(whitened @ self.spectrum)**2, axis=0)
            scores.append(-energy-2*np.log(lower.diagonal().real).sum())
        weight = reset_update(m.weight, m.logprior, np.stack(scores), m.hazard)
        if not np.isfinite(weight).all():
            raise ArithmeticError("频率后验无效")
        m.weight = weight
        return Evidence(known[:N], weight, float(weight.sum(0) @ m.freq))


class CompactReceiver(GridReceiver):
    """首轮使用整帧接收波形。每轮从同一份前帧端点信息出发。"""

    def __init__(self, rate, noise, config=None, *, strength=.5, priors=None):
        if config is None:
            config = Setting(rank=4 if rate == 10 else 2)
        super().__init__(rate, noise, config, factor=rate//10, strength=strength, priors=priors)
        self.frequency = Frequency(self.model)
        self.detector = None

    def _estimate(self, rx, pilot):
        p = self.frequency.update(rx, pilot)
        stats = dict(hz=p.hz, q2=float(p.weight[-1].sum()), residual=0.,
                     history=self.previous is not None, iterations=[])
        mu = p.known
        for k in range(1+self.config.steps):
            if k:
                mu = symbols(p.known, self.layout.data, z, method=self.config.method)
            state = self.refiner.estimate(rx, mu, p, history=self.previous)
            z, d = detect(state, rx, p.known, self.model.noise, history=self.previous)
            stats["residual"] = max(stats["residual"], state.diagnostics["residual"], d["residual"])
            stats["iterations"].append((state.diagnostics["it"], d["it"]))
        stats["initial_iterations"] = stats["iterations"][0][1]
        return z, stats
