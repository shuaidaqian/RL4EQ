"""区分信道预测失效和相位斜率重选。输入不包括真实状态或未知数据符号。"""
from functools import lru_cache

import numpy as np
from scipy.special import expit

from eme_change.receiver import Switching
from eme_compact.receiver import Evidence
from eme_moments.receiver import reset_component
from eme_transition.receiver import Transition
from lunar_transition import Offline
from .evidence import evidence


def decide(ratio,hazard):
    """似然差采用自然对数，平局保留历史。"""
    if not 0<hazard<1 or not np.isfinite(ratio):
        raise ValueError("先验或证据差非法")
    logit = ratio-(np.log1p(-hazard)-np.log(hazard))
    return bool(logit>0),float(expit(logit))


class Decision:
    def __init__(self,device,gate):
        self.pred = device.prediction
        self.model = device.model
        self.base = device.frequency.base
        if gate not in ("keep","test","frequency","readout"):
            raise ValueError("未知决策")
        self.gate = gate
        self.clear()

    def clear(self):
        self.tested = self.stop = False
        self.ratio = self.probability = 0.

    def update(self,rx,pilot):
        self.clear()
        m,s = self.model,self.pred.refiner
        previous = m.weight
        if s.edge is None or self.gate=="keep":
            return self.pred.update(rx,pilot)
        self.tested = True
        if self.gate=="frequency":
            # 只依据原来的重选概率清除回归历史，不修改频率的似然。
            p = self.pred.update(rx,pilot)
            self.probability = float(reset_component(p.weight,previous,self.base,m.hazard).sum())
            self.stop = self.probability>.5
        else:
            d = evidence(self.pred,rx,pilot)
            self.ratio = d.log_odds
            self.stop,self.probability = decide(self.ratio,m.hazard)
            # 消融组只清历史回归，频率仍取条件导频的结果。
            m.weight = d.redraw if self.stop and self.gate=="test" else d.stay
            p = Evidence(d.known,m.weight,float(m.weight.sum(0)@m.freq))
        if self.stop:
            s.strength = 0.
        return p


class Responsive(Transition):
    """条件信道与独立信道择一，允许两者各自对频率积分。"""
    def __init__(self,projection,noise,link="joint",gate="test"):
        rule,beta = projection.parameters(noise)
        super().__init__(projection.model,projection.adjacent,rule,noise,beta)
        if link=="switch":
            self.joint = Switching(self.refiner.basis,projection.adjacent,self.model.freq,
                                   self.frequency.base,self.model.hazard,"independent")
        elif link!="joint":
            raise ValueError("未知时间联结")
        self.switching = link=="switch"
        self.decision = Decision(self,gate)
        self.frequency.pilot = self.decision

    def reset(self):
        super().reset()
        self.decision.clear()

    def step(self,rx,pilot):
        strength = self.refiner.strength
        if self.switching:
            old = self.model.weight
            self.joint.prior = None if old is None else old.copy()
        try:
            z,stats = super().step(rx,pilot)
            d = self.decision
            stats.update(tested=d.tested,renewed=d.stop,log_ratio=d.ratio,
                         renew_probability=d.probability)
            return z,stats
        finally:
            self.refiner.strength = strength
            if self.switching:
                self.joint.prior = None


@lru_cache(maxsize=6)
def projection(path,span):
    return Offline.load(path).project(span)


def receive(path,span,noise,arm,waves,pilots):
    n = len(waves)
    if n<1 or waves.shape!=(n,1024) or pilots.shape!=(n,224):
        raise ValueError("应输入整帧波形和已知更新导频")
    receiver = Responsive(projection(path,span),noise,*arm)
    bits = np.empty((n,96),np.uint8)
    diag = np.empty(n,DTYPE)
    for i,(y,p) in enumerate(zip(waves,pilots,strict=True)):
        z,d = receiver.step(y,p)
        if (z.shape!=(768,) or not np.isfinite(z).all()
                or not 0<=d["residual"]<=1.05e-5
                or d["renewed"]!=(d["strength"]==0.)):
            raise ArithmeticError("更新诊断或数值解无效")
        bits[i] = np.packbits(z>0)
        diag[i] = tuple(d[k] for k in DTYPE.names)
    return bits,diag


DTYPE = np.dtype([(k,"<f8") for k in ("hz","strength","reset_probability","log_ratio",
                                     "renew_probability","residual")]+[("renewed","?"),("tested","?")])
