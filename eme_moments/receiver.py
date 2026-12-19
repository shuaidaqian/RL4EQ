"""从频率离散后验到低秩时间协方差。各时延共享短时滞特征。"""
from copy import copy
from dataclasses import dataclass

import numpy as np
from scipy.special import softmax

from eme_bridge.receiver import BoundarySmoother
from eme_native.receiver import NativeReceiver
from eme_soft.online import Setting
from eme_tail.model import prior_bank
from measured_eme.receiver import GRID, HZ


@dataclass(frozen=True)
class Mode:
    pilot: str = "joint"
    channel: str = "joint"
    moment: str = "point"
    strength: float = .5
    gate: bool = False
    hazard: float = .02
    tail: bool = True

    def __post_init__(self):
        if self.moment not in ("point","posterior","instant"):
            raise ValueError("未知频率处理方式")
        if not 0 <= self.strength <= 1 or not 0 < self.hazard <= 1:
            raise ValueError("强度或重置参数不合法")


class Projection:
    """只需计算 33 个时差处的频率后验特征函数。"""

    def __init__(self, rate, freq, table, basis):
        n, self.rank = basis.shape
        if n != len(GRID) or not np.all(np.diff(GRID)==GRID[1]-GRID[0]):
            raise ValueError("需要等间隔时间结点")
        lag = np.arange(1-n,n)
        self.dt = 2j*np.pi*lag*(GRID[1]-GRID[0])/(1000.*rate)
        self.carrier = np.exp(freq[:,None]*self.dt)
        self.spectra = np.ascontiguousarray(table @ np.exp(HZ[:,None]*self.dt))
        index = np.arange(n)[:,None]-np.arange(n)
        proj = [basis.conj().T @ (index==k) @ basis for k in lag]
        self.kernel = np.ascontiguousarray(np.reshape(proj,(len(lag),-1)))

    def condition(self, weights, hz):
        # 条件于 q 计算频率矩。后续统一按 q 的概率混合，无需舍弃小概率的历史条目。
        mass = weights.sum(1,keepdims=True)
        conditional = np.divide(weights,mass,out=np.zeros_like(weights),where=mass>0)
        phi = (conditional @ self.carrier)*np.exp(-self.dt*hz)
        phi[mass[:,0]==0] = 1.
        out = self.spectra @ (phi[:,:,None]*self.kernel)
        shape = (*out.shape[:2],self.rank,self.rank)
        out = out.reshape(shape)
        return .5*(out+out.conj().swapaxes(-1,-2))


def reset_component(current, previous, base, hazard):
    """后验中来自重置分支的联合概率质量。和为重置概率。"""
    if previous is None or hazard == 1:
        return current.copy()
    fresh = hazard*base
    return current*(fresh/(fresh+(1.-hazard)*previous))


class MarginalFrequency:
    """慢变量只更新一次。回归时可使用当前频率后验的二阶矩。"""

    def __init__(self, pilot, refiner, mode):
        self.pilot, self.refiner, self.mode = pilot, refiner, mode
        m = pilot.model
        self.base = softmax(np.broadcast_to(m.logprior,(len(m.w),len(m.freq))))
        if mode.moment != "point":
            knots = np.vstack((refiner.basis[::GRID[1]-GRID[0]],refiner.end))
            self.projection = Projection(m.rate, m.freq, refiner.model.w, knots)
        self.reset_probability = 1.

    def update(self, rx, pilot):
        m = self.pilot.model
        previous = m.weight
        p = self.pilot.update(rx,pilot)
        fresh = reset_component(p.weight, previous, self.base, m.hazard)
        reset = float(np.clip(fresh.sum(),0.,1.))
        self.reset_probability = reset
        if self.mode.gate:
            self.refiner.strength = self.mode.strength*(1.-reset)
        if self.mode.moment != "point":
            weights = p.weight if self.mode.moment=="posterior" else fresh
            self.refiner.covs = self.projection.condition(weights,p.hz)
        return p


class MomentReceiver(NativeReceiver):
    """交叉导频与时变回归先验。当前回归只替换时间协方差，不改变频率估计。"""

    def __init__(self, rate, noise, mode=Mode()):
        self.mode = mode
        config = Setting(rank=4 if rate==10 else 2, prior=mode.pilot, hazard=mode.hazard, tail=mode.tail)
        super().__init__(rate,noise,config,strength=mode.strength)
        if mode.pilot != mode.channel:
            view = copy(self.model)
            view.w = prior_bank(rate, mode.channel)
            self.refiner = BoundarySmoother(view, config.rank, mode.strength)
            b = self.refiner.basis
            self.gram = b.conj()[:,:,None]*b[:,None,:]
        self.frequency = MarginalFrequency(self.frequency,self.refiner,mode)

    def _estimate(self, rx, pilot):
        cov, strength = self.refiner.covs, self.refiner.strength
        prev_reset = self.frequency.reset_probability
        try:
            z, stats = super()._estimate(rx,pilot)
            stats["strength"] = self.refiner.strength
            stats["reset_probability"] = self.frequency.reset_probability
            return z, stats
        finally:
            self.refiner.covs = cov
            self.refiner.strength = strength
            self.frequency.reset_probability = prev_reset

    def step(self, rx, pilot):
        z, info = super().step(rx,pilot)
        info["propagated"] = info["propagated"] and info["strength"]>0.
        return z, info
