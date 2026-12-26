"""对不同物理帧时长的实录推广联合条件矩，模型文件仍由 50 千符号训练日给定。"""
from functools import lru_cache

import numpy as np
from scipy.fft import fft, ifft

from eme_bridge.receiver import Edge, marginal
from eme_geometry.law import Law
from eme_learned.calibrate import index
from eme_moments.experiment import DTYPE
from eme_native.receiver import posterior_blocks
from eme_predict.receiver import lag_table
from eme_reliability.readout import Readout
from eme_soft.state import symbols
from eme_transition.gaussian import Message, adjoint, sym
from eme_transition.receiver import Transition
from lunar_eq import Fitted
from lunar_stream import Model
from lunar_transition import Offline
from measured_eme.blocks import Layout, statistics
from measured_eme.receiver import GRID, HZ, N

RANK = {10: 6, 20: 4, 40: 4, 50: 2}


def resample(mass, rate):
    """按相同时延秒数在相邻格之间线性分摊功率质量，不先平均复数。"""
    if rate not in RANK or mass.shape != (581, len(HZ)):
        raise ValueError("输入速率或模型形状错误")
    out = np.zeros((int(11.6*rate)+1, len(HZ)))
    z = np.arange(len(mass))*rate/50.
    i = np.minimum(z.astype(int), len(out)-2)
    frac = (z-i)[:, None]
    np.add.at(out, i, (1.-frac)*mass)
    np.add.at(out, i+1, frac*mass)
    return out


@lru_cache(maxsize=18)
def project(file, kind, rate, span):
    trained = Offline.load(file)
    a = resample(trained.mass, rate)
    freq = HZ*(span/16.)
    if kind == "product":
        a = np.outer(a.sum(1), a.sum(0))
    elif kind == "hand":
        a = statistics(a, "exp")
        freq = HZ
    elif kind != "track":
        raise ValueError("未知先验")
    law = Law(rate, freq, np.stack([a, a]))
    t = Layout.clusters(4).pilots.reshape(4, -1).mean(1)
    mask = np.min(abs(np.arange(len(a))[:, None]-np.arange(4)*256), axis=1) <= 55
    basis, cov = law.projection(RANK[rate])

    def pilot(lags):
        return np.stack([x[:, :, mask] for x in law.correlation(lags)])

    obs = pilot(t[:, None]-t)
    pred = pilot(GRID[:, None]-t)
    model = Model(Fitted(rate, float(span), law.mass, obs, pred, basis, cov), lag_table(law))
    lag = np.arange(-N, 2*N+1, 64)
    adjacent = np.ascontiguousarray(a @ np.exp((2j*np.pi/(rate*1000))*freq[:, None]*lag))
    return trained, model, adjacent


def predict(current, previous, cross, state, discount):
    """与双系数条件化相同的高斯积分，用一般维数的线性求解。"""
    base, var = sym(state.base), sym(state.variance)
    ridge = np.maximum(base.trace(axis1=1, axis2=2).real, 1.e-12)*1.e-10
    tiny = ridge[:, None, None]*np.eye(base.shape[-1])
    delta = adjoint(np.linalg.solve(base+tiny, base-var))
    a = var+tiny+discount*(delta @ previous)
    gain = discount*adjoint(np.linalg.solve(adjoint(a), adjoint(cross)))
    m = (gain @ state.mean[..., None])[..., 0]
    c = sym(current-gain @ delta @ adjoint(cross))
    if not np.isfinite(m).all() or not np.isfinite(c).all():
        raise ArithmeticError("转移矩出现非有限值")
    return m, c


class Transfer(Transition):
    def __init__(self, model, table, rule, noise, discount):
        slot = index(noise, rule["centers"])
        Readout.__init__(self, model.fitted, noise, model.moments, alpha=rule["alpha"][slot],
                         strength=discount, beta=.5, rounds=2, damping=.5)
        self.table = table
        self.u = np.vstack((self.refiner.basis[::64], self.refiner.end))
        self.dt = (2j*np.pi/(model.fitted.rate*1000))*np.arange(-N, 2*N+1, 64)
        self.rotation = np.exp(self.model.freq[:, None]*self.dt)
        self.mask = (GRID[:, None]-GRID == np.arange(-N, N+1, 64)[:, None, None]).astype(complex)
        self.message = self.pending = None

    def pair(self, weight, hz, old_hz):
        r = self.u.shape[1]
        v = self.u*np.exp((2j*np.pi/(self.model.rate*1000))*
                          (old_hz*GRID-hz*(GRID-N)))[:, None]
        phi = (weight.sum(0) @ self.rotation)*np.exp(-hz*self.dt)
        p = self.mask @ v
        pred = phi[:33, None]*(adjoint(v) @ p).reshape(33, r*r)
        link = phi[16:, None]*(adjoint(self.u) @ p).reshape(33, r*r)
        previous = (self.table[:, :33] @ pred).reshape(-1, r, r)
        cross = (self.table[:, 16:] @ link).reshape(-1, r, r)
        return sym(previous), cross

    def _regression(self, rx, pilot):
        # 与 eme_native.receiver 的回归循环保持相同。仅替换进入回归的条件矩和成功后的消息。
        p = self.frequency.update(rx, pilot)
        s, k = self.refiner, self.kernel
        prob = p.weight.sum(1)
        marginal_power = prob @ s.marginal
        cov = np.einsum("q,qlij->lij", prob, s.covs)
        if self.message is None:
            center, conditional = np.zeros(cov.shape[:2], complex), cov
        else:
            prev, cross = self.pair(p.weight, p.hz, self.message.hz)
            center, conditional = predict(cov, prev, cross, self.message, s.strength)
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
        self.pending = Message(b, post, cov, p.hz)
        return z, stats


def build(file, kind, mode, rate, noise, span):
    trained, model, table = project(file, kind, rate, span)
    slot = index(noise, trained.centers)
    beta = trained.discount[slot]
    rule = dict(centers=trained.centers, alpha=trained.alpha)
    if mode in ("shared", "half"):
        return Transfer(model, table, rule, noise, beta if mode=="shared" else .5)
    if mode not in ("edge", "reset", "edge_shared"):
        raise ValueError("未知跨帧方式")
    return Readout(model.fitted, noise, model.moments, alpha=trained.alpha[slot],
                   strength=beta if mode == "edge_shared" else .5, beta=.5, rounds=2, damping=.5)


def decode(file, kind, mode, rate, noise, span, waves, pilots):
    if pilots.shape != (len(waves), 224) or waves.shape != (len(waves), N):
        raise ValueError("当前波形和导频维数异常")
    device = build(file, kind, mode, rate, noise, span)
    out = np.empty((len(waves), 96), np.uint8)
    stats = np.zeros(len(waves), DTYPE)
    for i, (rx, p) in enumerate(zip(waves, pilots, strict=True)):
        if mode == "reset":
            device.reset()
        z, d = device.step(rx, p)
        if z.shape != (768,) or not np.isfinite(z).all() or d["residual"] > 1.05e-5:
            raise ArithmeticError("解调异常")
        out[i] = np.packbits(z > 0)
        for field in ("hz", "q2", "residual"):
            stats[field][i] = d[field]
        stats["beta"][i], stats["reset"][i] = d["strength"], d["reset_probability"]
    return out, stats
