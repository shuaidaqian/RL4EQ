"""同一时延条件谱和时间基，固定系数动态，载波用逐帧点估计后解调。"""
import numpy as np

from eme_transition.gaussian import sym
from eme_transition.receiver import build, DTYPE
from eme_change.receiver import create
from eme_learned.calibrate import index
from measured_eme.receiver import N


class Stationary:
    """平稳系数的零时滞与相邻块协方差。跨块保留前一解调器的常相位。"""
    def __init__(self, joint):
        projection = joint.project(joint.u,joint.u)
        self.P = sym((joint.table[:,:33]@projection).reshape(-1,2,2))
        self.C = (joint.table[:,16:]@projection).reshape(-1,2,2)
        self.covs = np.stack([self.P,self.P])

    def condition(self, weights, hz):
        # 帧内仍按逐帧频率后验的均值解调，二阶矩忽略其误差。
        return self.covs

    def pair(self, weight, hz, old_hz):
        return self.P,self.C*np.exp((2j*np.pi*N/50000)*old_hz)


def device(method, span, rule, noise, beta):
    if method=="switching":
        return create("independent",span,rule,noise,beta)
    if method not in ("stationary","joint"):
        raise ValueError("没有登记的接收机结构")
    rx = build("track",span,rule,noise,beta)
    if method=="stationary":
        fixed = Stationary(rx.joint)
        rx.joint = rx.frequency.projection = fixed
    return rx


def work(kind, span, rule, noise, option, wave, pilots):
    method,discount = option
    if kind!=("fixed" if method=="stationary" else "posterior"):
        raise ValueError("首帧比较分组错误")
    if wave.shape!=(len(wave),1024) or pilots.shape!=(len(wave),224):
        raise ValueError("波形或导频维度不符")
    beta = discount if np.isscalar(discount) else discount[index(noise,rule["centers"])]
    rx = device(method,span,rule,noise,beta)
    data = np.empty((len(wave),96),np.uint8)
    stats = np.zeros(len(wave),DTYPE)
    for j,(y,p) in enumerate(zip(wave,pilots,strict=True)):
        z,r = rx.step(y,p)
        if (z.shape!=(768,) or not np.isfinite(z).all() or not 0<=r["residual"]<=1.05e-5
                or r["history"]!=(j>0) or r["strength"]!=beta or r["pilot_beta"]!=.5):
            raise ValueError("接收器未按预定设置完成求解")
        data[j] = np.packbits(z>0)
        stats["beta"][j],stats["reset"][j] = r["strength"],r["reset_probability"]
        for k in ("q2","hz","residual"):
            stats[k][j] = r[k]
    return data,stats
