"""仅利用过去和当前导频的后验，在频率发生重选时区分两帧的相位斜率。"""
import numpy as np

from eme_moments.receiver import reset_component
from eme_transition.gaussian import Joint, moments, sym
from eme_transition.receiver import Transition, training, build


class Switching(Joint):
    def __init__(self, basis, table, freq, base, hazard, mode):
        super().__init__(basis,table,freq)
        if mode not in ("independent","boundary","erase"):
            raise ValueError("未知跨帧机制")
        if not 0<hazard<=1:
            raise ValueError("重选概率无效")
        self.base, self.hazard, self.mode = base,hazard,mode
        self.prior = None
        self.diagonal = self.project(self.u,self.u)

    def pair(self, weight, hz, old_hz):
        if self.prior is None:
            raise ValueError("缺少旧频率概率")
        fresh = reset_component(weight,self.prior,self.base,self.hazard)
        q = fresh.sum()
        # 原联结是线性的，保留分支用未归一化的后验质量。
        old,link = super().pair(weight-fresh,hz,old_hz)
        if q==0:
            return old,link
        t = self.dt[:33]
        phi = (self.prior.sum(0) @ self.rotation[:,:33])*np.exp(-old_hz*t)
        prev = (self.table[:,:33] @ (phi[:,None]*self.diagonal)).reshape(-1,2,2)
        old = sym(old+q*prev)
        if self.mode=="erase":
            return old,link
        # 旧频率在帧界以前作用，新频率仅在帧界之后作用。新频率中已含重选概率 q。
        left = (fresh.sum(0) @ self.rotation[:,16:33])*np.exp(-hz*t[16:])
        right = phi[16:][::-1]*np.exp(t[-1]*old_hz)
        if self.mode=="independent":
            kernel = self.project(self.u*left.conj()[:,None],self.u*right[:,None])
            correction = (self.table[:,16:] @ kernel).reshape(-1,2,2)
        else:
            # 以共同边界复抽头为条件，使两侧的剩余波动相互独立。
            a = ((self.table[:,16:33]*left) @ self.u.conj())
            b = ((self.table[:,16:33][:,::-1]*right) @ self.u)
            power = self.table[:,16].real[:,None,None]
            cross = a[:,:,None]*b[:,None,:]
            correction = np.divide(cross,power,out=np.zeros_like(cross),where=power>0)
        return old,link+correction


class Change(Transition):
    def __init__(self, model, table, rule, noise, discount, mode):
        super().__init__(model,table,rule,noise,discount)
        self.joint = Switching(self.refiner.basis,table,self.model.freq,self.frequency.base,
                               self.model.hazard,mode)

    def step(self, rx, pilot):
        prev = self.model.weight
        self.joint.prior = None if prev is None else prev.copy()
        try:
            return super().step(rx,pilot)
        finally:
            self.joint.prior = None


def create(mode, span, rule, noise, discount):
    if mode in ("joint","old"):
        return build("track",span,rule,noise,None if mode=="old" else discount)
    return Change(training("track",span),moments("track",span),rule,noise,discount,mode)
