"""冻结首帧的信道观测证据，后续只用物理转移预测跨帧状态。"""
from functools import lru_cache

import numpy as np

from eme_bridge.receiver import Edge, marginal
from eme_transition.gaussian import Message, conditional
from lunar_transition import Offline


def predict_without_observation(d):
    """从输入该帧前的状态出发，不读当前波形、导频或本帧解调结果。"""
    m = d.model
    last = d.message
    if last is None or m.weight is None or d.refiner.edge is None:
        raise ValueError("需要一份完整的历史状态")
    weights = (1.-m.hazard)*m.weight+m.hazard*d.frequency.base
    hz = float(weights.sum(0) @ m.freq)
    covs = d.frequency.projection.condition(weights,hz)
    current = np.einsum("q,qlij->lij",weights.sum(1),covs)
    old,cross = d.joint.pair(weights,hz,last.hz)
    # 在没有观测的间隔只传递已有分布。读出时仍由原接收机应用一次训练折扣。
    center,cov = conditional(current,old,cross,last,1.)
    end = d.refiner.end
    phase = np.exp(2j*np.pi*hz*1024/50000.)
    edge = Edge(phase*(center@end),marginal(cov,end),marginal(current,end))
    return weights,Message(center,cov,current,hz),edge


class History:
    """各自依照本路输出维护 580 个符号的软尾，禁止从另一组复制。"""

    def __init__(self,device,arm):
        if arm not in ("joint","anchor","fresh"):
            raise ValueError("未知的历史读写规则")
        self.d = device
        self.arm = arm
        self.reset()

    def reset(self):
        self.d.reset()
        self.age = 0

    def step(self,wave,pilots):
        d = self.d
        predicted = None
        if self.arm=="anchor" and self.age:
            predicted = predict_without_observation(d)
        out = d.step(wave,pilots)
        if predicted is not None:
            d.model.weight,d.message,d.refiner.edge = predicted
        if self.arm=="fresh":
            # 频率分布保留，但下次导频预测和均衡回归均不可读取旧复抽头。
            d.message = d.refiner.edge = None
        self.age += 1
        return out


@lru_cache(maxsize=6)
def load(path,span):
    return Offline.load(path).project(span)


def receive(path,span,noise,arm,waves,pilots):
    if waves.ndim!=2 or waves.shape[1]!=1024 or pilots.shape!=(len(waves),224):
        raise ValueError("仅允许同步波形和 224 个已知符号")
    rx = History(load(path,span).receiver(noise),arm)
    bits = np.empty((len(waves),96),np.uint8)
    hz = np.empty(len(waves),np.float64)
    max_residual = 0.
    for i,(y,p) in enumerate(zip(waves,pilots,strict=True)):
        z,info = rx.step(y,p)
        if (z.shape!=(768,) or not np.isfinite(z).all() or
                not 0<=info["residual"]<=1.05e-5 or not np.isfinite(info["hz"])):
            raise ArithmeticError("接收机输出异常或未收敛")
        bits[i] = np.packbits(z>0)
        hz[i] = info["hz"]
        max_residual = max(max_residual,info["residual"])
    return bits,hz,max_residual
