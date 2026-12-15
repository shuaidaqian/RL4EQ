"""在帧交界处传递复抽头信息。每次软迭代都从同一份前帧消息出发。"""
from dataclasses import dataclass

import numpy as np

from eme_soft.online import Setting, StreamingReceiver
from eme_soft.state import Channel, Regression, Smoother, htrans, solve
from measured_eme.receiver import GRID, N


@dataclass(frozen=True)
class Edge:
    # 末端在物理接收相位下的近似边缘后验，以及仅用离线先验得到的方差。
    mean: np.ndarray
    variance: np.ndarray
    reference: np.ndarray


def marginal(cov, row):
    return np.einsum("i,lij,j->l", row, cov, row.conj()).real.clip(min=0)


def condition(cov, row, edge, strength):
    """旧后验除以旧离线边缘得到似然。按强度缩放信息，再作用到本帧的新先验。"""
    if edge is None or strength == 0:
        return np.zeros(cov.shape[:2], complex), cov
    usable = (edge.reference > 1e-14) & (edge.variance < edge.reference)
    variance = np.maximum(edge.variance, 1e-14)
    precision = np.where(usable, strength*(1./variance-1./np.maximum(1e-14, edge.reference)), 0.)
    natural = np.where(usable, strength*edge.mean/variance, 0.)
    gain = cov @ row.conj()
    factor = 1. / (1. + marginal(cov, row)*precision)
    mean = gain * (factor*natural)[:, None]
    update = gain[:, :, None] * gain[:, None, :].conj() * (factor*precision)[:, None, None]
    return mean, cov-update


def regress(reg, y, inv, prior, cov):
    """按时延分块白化，解带非零均值的先验正则问题。返回块对角近似的后验协方差。"""
    eig, vec = np.linalg.eigh(cov)
    root = vec*np.sqrt(eig.clip(min=0))[:, None, :]
    eye = np.broadcast_to(np.eye(root.shape[-1]), root.shape)
    gram = htrans(root) @ reg.diagonal(inv) @ root + eye
    factor = np.linalg.cholesky(gram)
    transform = np.linalg.solve(htrans(factor), eye)
    coef = root @ transform
    penalty = htrans(transform) @ transform

    def project(z):
        return np.einsum("lmg,lm->lg", coef.conj(), reg.adjoint(z))

    def expand(b):
        return np.einsum("lmg,lg->lm", coef, b)

    def normal(u):
        b = u.reshape(prior.shape)
        out = project(inv*reg.forward(expand(b)))
        return (out+np.einsum("lmg,lg->lm", penalty, b)).ravel()

    rhs = project(inv*(y-reg.forward(prior))).ravel()
    u, diagnostics = solve(normal, rhs)
    return prior + expand(u.reshape(prior.shape)), coef @ htrans(coef), diagnostics


class BoundarySmoother(Smoother):
    def __init__(self, model, rank, strength):
        super().__init__(model, rank)
        self.strength = strength
        self.edge = self.pending = None
        # 最后一段为线性插值，恢复已有网格上的第 1024 号端点。
        self.end = 2*self.basis[-1]-self.basis[-2]

    def estimate(self, rx, mu, post, *, history=None):
        if mu.shape != (N,) or not np.isfinite(mu).all() or np.any(abs(mu)>1):
            raise ValueError("符号均值无效")
        prob = post.weight.sum(1)
        p = prob @ self.marginal
        cov = np.einsum("q,qlij->lij", prob, self.covs)
        center, conditional = condition(cov, self.basis[0], self.edge, self.strength)
        omega = 2j*np.pi*post.hz/(1000*self.model.rate)
        phase = np.exp(omega*np.arange(N))
        reg = Regression(self.basis, mu, self.model.length, history)
        energy = (np.convolve(mu**2, p)[:N] if history is None
                  else np.convolve(np.r_[history, mu]**2, p, mode="valid"))
        inv = 1./(self.model.noise + np.maximum(0., 1.-energy))
        b, blocks, stats = regress(reg, rx*phase.conj(), inv, center, conditional)
        var = np.sum((self.basis @ blocks.sum(axis=0))*self.basis.conj(), axis=1).real
        # 截断的时间模式仍为不确定量。仅把已投影的边界量传给下一帧。
        omitted = max(0., float(1.-np.trace(cov, axis1=1, axis2=2).real.sum()/len(GRID)))
        self.pending = Edge(np.exp(omega*N)*(b @ self.end), marginal(blocks, self.end),
                            marginal(cov, self.end))
        stats["omitted"] = omitted
        return Channel(self.basis*phase[:, None], b, var.clip(min=0)+omitted, stats)


class BoundaryReceiver(StreamingReceiver):
    """每次独立发射需重置。仅最后一次成功估计可以更新帧间状态。"""
    def __init__(self, rate, noise, config=Setting(), *, strength=1., layout=None, priors=None):
        if not 0 <= strength <= 1 or config.steps < 1:
            raise ValueError("传递强度应在 0 至 1 之间，且至少进行一轮迭代")
        super().__init__(rate, noise, config, layout=layout, priors=priors)
        self.refiner = BoundarySmoother(self.model, config.rank, strength)

    def reset(self):
        super().reset()
        self.refiner.edge = self.refiner.pending = None

    def step(self, rx, pilot):
        self.refiner.pending = None
        try:
            z, stats = super().step(rx, pilot)
            stats["propagated"] = self.refiner.edge is not None and self.refiner.strength > 0
            self.refiner.edge = self.refiner.pending
            return z, stats
        finally:
            self.refiner.pending = None


def build(rate, noise, options):
    """仅显示指定 strength 的分支使用跨帧复抽头消息。"""
    options = dict(options)
    strength = options.pop("strength", None)
    config = Setting(**options)
    if strength is None:
        return StreamingReceiver(rate, noise, config)
    return BoundaryReceiver(rate, noise, config, strength=strength)
