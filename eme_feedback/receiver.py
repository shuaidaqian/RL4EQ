"""各候选共用一个接收机和历史状态。当前帧的预测分数仅改变下帧端点强度。"""
from dataclasses import dataclass

import numpy as np
from scipy.special import softmax

from eme_native.receiver import NativeReceiver
from eme_soft.online import Setting
from measured_eme.receiver import HZ, N


@dataclass(frozen=True)
class Policy:
    effective: float = 32.
    memory_s: float = .8
    candidates: tuple = (0., .125, .5, 1.)

    def __post_init__(self):
        if not 0 < self.effective <= 224 or not 0 < self.memory_s < np.inf:
            raise ValueError("有效样本数和记忆时长须为正")
        if not self.candidates or not all(0 <= b <= 1 for b in self.candidates):
            raise ValueError("候选端点强度不合法")


def transport(power, edge, strengths):
    """把多档旧似然强度分别作用到当前的边缘先验。"""
    beta = np.asarray(strengths)[:, None]
    use = (edge.reference > 1e-14) & (edge.variance < edge.reference)
    v = np.maximum(edge.variance, 1e-14)
    precision = np.where(use, 1./v-1./np.maximum(1e-14, edge.reference), 0.)
    post = power/(1.+beta*precision*power)
    mean = post*beta*np.where(use, edge.mean/v, 0.)
    return mean, post


class Prediction:
    def __init__(self, model, policy):
        self.m, self.policy = model, policy
        self.t = model.positions/(1000.*model.rate)
        centers = self.t.reshape(model.groups,-1).mean(axis=1)
        self.cross = np.exp(2j*np.pi*centers[:,None]*HZ) @ model.w.transpose(0,2,1)
        self.power = model.w.sum(axis=-1)
        self.lag = model.positions[:,None]-np.arange(model.length)
        self.decay = np.exp(-N/(1000.*model.rate*policy.memory_s))

    def losses(self, edge, history, rx, pilot, prob, hz):
        # 负下标引用前帧尾部。没有估计时均值为零，方差仍保留。
        m = self.m
        x = np.zeros(N+m.length-1)
        x[m.positions] = pilot
        if history is not None:
            x[N:] = history
        rows = x[self.lag].reshape(m.groups,m.size,m.length)
        y = (rx[m.positions]*np.exp(-2j*np.pi*hz*self.t)).reshape(m.groups,m.size)
        p = prob @ self.power
        mean, var = transport(p, edge, self.policy.candidates)
        rho = np.einsum("q,qgl->gl", prob, self.cross)/np.maximum(1e-14, p)
        # 各簇内仅对差分多普勒取中心近似，公共频移仍按每个样本处理。
        tap = rho[:,:,None]*mean.T
        prediction = rows @ tap
        missing = (1.-rows**2) @ (abs(tap)**2)
        variance = m.noise+1.-(abs(rho)**2 @ (p-var).T)[:,None,:]+missing
        if not np.isfinite(variance).all() or np.any(variance <= 0):
            raise ArithmeticError("导频预测方差无效")
        cost = np.log(variance)+abs(y[:,:,None]-prediction)**2/variance
        return cost.mean(axis=(0,1))

    def next_scores(self, scores, losses):
        x = self.decay*scores-self.policy.effective*(losses-losses.min())
        if not np.isfinite(x).all():
            raise ArithmeticError("预测分数无效")
        return x-x.max()


class FeedbackReceiver(NativeReceiver):
    def __init__(self, rate, noise, config=None, *, policy=Policy(), priors=None, tol=1e-5):
        super().__init__(rate, noise, config, strength=float(np.mean(policy.candidates)),
                         priors=priors, tol=tol)
        self.prediction = Prediction(self.model, policy)
        self.scores = np.zeros(len(policy.candidates))

    def reset(self):
        super().reset()
        self.scores.fill(0.)
        self.refiner.strength = float(np.mean(self.prediction.policy.candidates))

    def _estimate(self, rx, pilot):
        p = self.prediction
        beta = float(softmax(self.scores) @ np.asarray(p.policy.candidates))
        self.refiner.strength = beta
        z, stats = super()._estimate(rx, pilot)
        stats["strength"] = beta
        if self.refiner.edge is not None:
            loss = p.losses(self.refiner.edge, self.previous, rx, pilot,
                            self.model.weight.sum(axis=1), stats["hz"])
            stats["losses"] = loss.tolist()
            self.scores = p.next_scores(self.scores, loss)
        return z, stats


def receiver(rate, noise, options):
    kw = dict(options)
    effective = kw.pop("effective", None)
    strength = kw.pop("strength", None)
    kw.setdefault("rank", 4 if rate == 10 else 2)
    config = Setting(**kw)
    if (effective is None) == (strength is None):
        raise ValueError("选择固定强度或预测分数之一")
    if effective is None:
        return NativeReceiver(rate, noise, config, strength=strength)
    return FeedbackReceiver(rate, noise, config, policy=Policy(effective=effective))
