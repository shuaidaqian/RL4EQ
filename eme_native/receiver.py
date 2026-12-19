"""在原有跨帧递推下，使用块预条件与原生线性卷积。"""
import numpy as np
from scipy.fft import fft, ifft

from eme_bridge.receiver import Edge, condition, marginal
from eme_compact.receiver import CompactReceiver
from eme_soft.state import symbols
from measured_eme.receiver import GRID, N
from .frequency import ClusterFrequency
from .kernel import Kernel


def posterior_blocks(cov, diagonal):
    """(I + C D)^−1 C。允许半正定先验，无需对 C 求逆。"""
    a = cov @ diagonal
    r = a.shape[1]
    a[:, np.arange(r), np.arange(r)] += 1.
    if r != 2:
        return np.linalg.solve(a, cov)
    det = a[:, 0, 0]*a[:, 1, 1]-a[:, 0, 1]*a[:, 1, 0]
    inv = np.empty_like(a)
    inv[:, 0, 0], inv[:, 1, 1] = a[:, 1, 1], a[:, 0, 0]
    inv[:, 0, 1], inv[:, 1, 0] = -a[:, 0, 1], -a[:, 1, 0]
    return (inv @ cov) / det[:, None, None]


class NativeReceiver(CompactReceiver):
    def __init__(self, rate, noise, config=None, *, strength=.5, priors=None, tol=1e-5):
        super().__init__(rate, noise, config, strength=strength, priors=priors)
        self.frequency = ClusterFrequency(self.model)
        self.kernel = Kernel(self.model.length, self.config.rank, tol=tol)
        basis = self.refiner.basis
        self.gram = basis.conj()[:, :, None]*basis[:, None, :]

    def _estimate(self, rx, pilot):
        p = self.frequency.update(rx, pilot)
        s, k = self.refiner, self.kernel
        prob = p.weight.sum(1)
        marginal_power = prob @ s.marginal
        cov = np.einsum("q,qlij->lij", prob, s.covs)
        center, conditional = condition(cov, s.basis[0], s.edge, s.strength)
        omega = 2j*np.pi*p.hz/(1000*self.model.rate)
        phase = np.exp(omega*np.arange(N))
        demod = rx*phase.conj()
        omitted = max(0., float(1.-np.trace(cov, axis1=1, axis2=2).real.sum()/len(GRID)))
        # 检测也放在去公共频移坐标内。每轮使用同一份左边界。
        known = np.zeros(k.size)
        known[:N] = p.known
        power = np.zeros(k.size)
        if self.previous is not None:
            known[1-k.length:] = self.previous
        power[1-k.length:] = 1.-known[1-k.length:]**2
        tail = fft(power)
        mu = known.copy()
        stats = dict(hz=p.hz, q2=float(prob[-1]), residual=0.,
                     history=self.previous is not None, iterations=[])
        for step in range(1+self.config.steps):
            if step:
                mu[:N] = symbols(p.known, self.layout.data, z, method=self.config.method)
            energy = np.convolve(np.concatenate((mu[1-k.length:], mu[:N]))**2,
                                 marginal_power, mode="valid")
            inv = 1./(self.model.noise + np.maximum(0., 1.-energy))
            spec = fft(self.gram*inv[:, None, None], k.size, axis=0)
            diag = ifft(spec*fft(mu*mu).conj()[:, None, None], axis=0)[:k.length]
            post = posterior_blocks(conditional, diag)
            b, d = k.regress(s.basis, mu, demod, inv, center, diag, post)
            var = np.sum((s.basis @ post.sum(axis=0))*s.basis.conj(), axis=1).real
            # 末 L−1 个前帧符号通过零填充的负下标参与当前观测。
            h = b[:, :, None]*b[:, None, :].conj()
            c = ifft(fft(h, k.size, axis=0)*tail[:, None, None], axis=0)[:N]
            v = np.einsum("ng,ngh,nh->n", s.basis, c, s.basis.conj()).real
            inv = 1./(self.model.noise+omitted+var.clip(min=0)+v.clip(min=0))
            z, e = k.detect(s.basis, b, demod, inv, known)
            stats["residual"] = max(stats["residual"], d["residual"], e["residual"])
            stats["iterations"].append((d["it"], e["it"]))
        s.pending = Edge(np.exp(omega*N)*(b @ s.end), marginal(post, s.end), marginal(cov, s.end))
        stats["initial_iterations"] = stats["iterations"][0][1]
        return z, stats
