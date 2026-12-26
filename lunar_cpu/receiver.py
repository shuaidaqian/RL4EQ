"""逐帧计算。合并重复先验，复用实测时延谱与相邻帧条件化。"""
from dataclasses import replace

import numpy as np

from eme_bridge.receiver import Edge, marginal
from eme_compact.receiver import Evidence
from eme_predict.pilot import PredictivePilot, whitened_scores
from eme_reliability.readout import refine as exact_readout
from eme_transition.gaussian import Message
from eme_transition.receiver import Transition
from lunar_fast.receiver import refine as spectral_readout
from measured_eme.calibrate import reset_update
from measured_eme.receiver import GRID, N, A
from .core import Loop, native, predict as conditional


class Single(PredictivePilot):
    """仅当两个先验完全相同时，复用一次四簇导频似然的计算。"""
    def __init__(self, predictor):
        super().__init__(predictor.original, predictor.refiner, predictor.beta,
                         adjust_missing=predictor.adjust_missing)
        if len(self.obs) != 2:
            raise ValueError("需要两份相同的模型参数")
        for name in ("obs", "cross", "power", "variance"):
            x = getattr(self, name)
            if not np.array_equal(x[0], x[1]):
                raise ValueError("先验参数不相同")
            setattr(self, name, x[:1])
        self.table = self.table[:1]
        self.original.form = native().pair_pilot

    def update(self, rx, pilot):
        m = self.model
        if (rx.shape != (N,) or not np.isfinite(rx).all() or pilot.shape != (A,) or
                not np.isin(pilot, (-1, 1)).all()):
            raise ValueError("需要 1024 个复样本和 224 个已知双极性符号")
        pilot = np.require(pilot.real, dtype=float, requirements=("C", "A"))
        known = np.zeros(N+1)
        known[m.positions] = pilot
        edge = self.refiner.edge
        if edge is None:
            channels = self.channels(None, self.obs, pilot)
            var, mean = self.variance, np.zeros_like(self.variance)
        else:
            channels, var, mean = self.parameters(known, pilot, edge)
        rotated = rx[m.positions, None]*self.original.time
        score = whitened_scores(channels, var, rotated, self.spectrum, mean)
        weights = reset_update(m.weight, m.logprior, np.repeat(score, 2, axis=0), m.hazard)
        if not np.isfinite(weights).all():
            raise ArithmeticError("条件频率后验无效")
        m.weight = weights
        return Evidence(known[:N], weights, float(weights.sum(0) @ m.freq))


class CPU(Transition):
    """默认保留原容差和检测增益计算。快速配置单独计分。"""
    def __init__(self, projected, noise, *, steps=3, rounds=2, tol=1.e-5, spectral=False):
        if (type(steps) is not int or steps not in (1, 2, 3) or type(rounds) is not int
                or rounds not in (1, 2) or not 0 < tol <= .02 or type(spectral) is not bool
                or (not spectral and tol > 1.e-5)):
            raise ValueError("无效的迭代预算")
        rule, discount = projected.parameters(noise)
        super().__init__(projected.model, projected.adjacent, rule, noise, discount)
        self.prediction = self.frequency.pilot = Single(self.prediction)
        self.config = replace(self.config, steps=steps)
        self.loop = Loop(tol)
        self.rounds, self.spectral, self.tol = rounds, spectral, tol

    def _estimate(self, rx, pilot):
        self.outputs = None
        p = self.frequency.update(rx, pilot)
        s, k = self.refiner, self.loop
        prob = p.weight.sum(1)
        power = prob @ s.marginal
        cov = np.einsum("q,qlij->lij", prob, s.covs)
        if self.message is None:
            center, prior = np.zeros(cov.shape[:2], complex), cov
        else:
            prev, cross = self.joint.pair(p.weight, p.hz, self.message.hz)
            center, prior = conditional(cov, prev, cross, self.message, s.strength)
        omega = 2j*np.pi*p.hz/50000
        demod = rx*np.exp(-omega*np.arange(N))
        omitted = max(0., float(1.-np.trace(cov, axis1=1, axis2=2).real.sum()/len(GRID)))
        known = np.zeros(k.size)
        known[:N] = p.known
        if self.previous is not None:
            known[1-k.length:] = self.previous
        b, post, inv, z, counts, err = k.apply(s.basis, demod, known, power, center, prior,
                                               self.model.noise, omitted, self.kernel.alpha,
                                               self.config.steps)
        record = (s.basis, b, demod, inv, known, z)
        data = self.layout.data
        if self.spectral:
            out, gains, ep = spectral_readout(k, record, data, self.rounds, self.damping)
            self.outputs = np.stack((z[data], out))
            details = dict(gains=gains, ep_residual=ep)
        else:
            self.outputs, details = exact_readout(k, record, data, self.probe, self.rounds, self.damping)
        residual = max(err, details["ep_residual"])
        if residual > 1.05*self.tol or not np.isfinite(self.outputs).all():
            raise ArithmeticError("输出或收敛异常")
        s.pending = Edge(np.exp(omega*N)*(b @ s.end), marginal(post, s.end), marginal(cov, s.end))
        self.pending = Message(b, post, cov, p.hz)
        return z, dict(hz=p.hz, q2=float(prob[-1]), residual=residual, history=self.previous is not None,
                       iterations=counts.tolist(), initial_iterations=int(counts[0, 1]),
                       tolerance=self.tol, alpha=self.kernel.alpha, **details)
