"""按导频证据联合校准散射先验与残余公共频偏。跨帧只携带低维评分。"""
import numpy as np
from scipy.special import softmax

from .blocks import BlockReceiver, equalize, partial, predict
from .receiver import A, GRID, N, interpolate


class CalibratedReceiver:
    def __init__(self, layout, priors, mode, noise, rate, *, seconds=.5, frequency=True):
        if not priors or seconds < 0:
            raise ValueError("至少需要一个先验，记忆时长应非负")
        if mode == "exp":
            priors = priors[:1]
        base = [BlockReceiver(layout,p,mode,False,noise,rate=rate) for p in priors]
        self.kernels = [m.kernels[False] for m in base]
        self.positions = layout.pilots
        self.groups = base[0].groups
        self.length = base[0].length
        self.noise = noise
        fs = rate*1000
        # 搜索带宽与捕获时长成反比。四簇导频下相邻中心的相差在正负半周内。
        self.hz = (np.arange(-16,17)*fs/N/10 if frequency else np.zeros(1))
        self.rotation = np.exp((-2j*np.pi/fs)*self.positions[:,None]*self.hz)
        self.restore = np.exp((2j*np.pi/fs)*GRID[:,None]*self.hz)
        self.retention = np.exp(-N/(seconds*fs)) if seconds else 0.
        self.scores = np.zeros((len(base),len(self.hz)))
        self.logprior = -.5*(self.hz/(fs/1536))**2
        self.weights = None

    def evidence(self, rx, pilot):
        if rx.shape != (N,):
            raise ValueError("只允许当前帧波形")
        known, x = partial(pilot, self.positions, self.length)
        obs = list(zip(np.split(x,self.groups), np.split(rx[self.positions],self.groups)))
        estimates = [predict(obs, self.noise, cov, pred, score_rows=A, rotations=self.rotation)
                     for cov,pred in self.kernels]
        means, variances, scores = map(np.asarray,zip(*estimates))
        means *= self.restore[None,:,None,:]
        return known, means, variances, scores

    def decode(self, rx, evidence, *, hazard=None):
        known, means, variances, scores = evidence
        if hazard is None:
            self.scores = self.retention*self.scores + scores
            self.scores -= self.scores.max()
            self.weights = softmax(self.scores + self.logprior)
        else:
            if not 0 < hazard <= 1:
                raise ValueError("重置概率应在 (0,1] 内")
            self.weights = reset_update(self.weights, self.logprior, scores, hazard)
        mean = np.einsum("qf,qtlf->tl", self.weights, means)
        err = self.weights.sum(1) @ variances
        err += np.einsum("qf,qtlf->t",self.weights,abs(means-mean[None,:,:,None])**2)
        return equalize(rx,known,interpolate(mean),self.noise+np.interp(np.arange(N),GRID,err))

    def step(self, rx, pilot):
        return self.decode(rx, self.evidence(rx, pilot))

    def diagnostic(self):
        if self.weights is None:
            raise ValueError("尚未接收导频")
        return dict(q_mass=self.weights.sum(1).tolist(), hz=float(self.weights.sum(0) @ self.hz),
                    peak=float(self.weights.max()))


def reset_update(previous, logprior, scores, hazard):
    # 对所有候选保留重置概率，使失去支持的频率能在新证据下迅速重新参与。
    base = softmax(np.broadcast_to(logprior,scores.shape))
    prior = base if previous is None else (1-hazard)*previous + hazard*base
    return softmax(scores+np.log(prior))
