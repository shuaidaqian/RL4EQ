"""在原始接收坐标比较多个电压尺度，选定尺度后只提交一份信道和频率状态。"""
import numpy as np
from scipy.special import logsumexp

from eme_innovation.receiver import Responsive,projection
from eme_predict.pilot import whitened_scores

from .scale import grid


def scores(c,v,mu,noise,rot,spectrum,levels):
    """在原始坐标计算高斯对数似然。信号协方差乘电压比平方，热噪声方差不变。"""
    if (not 0<noise<np.inf or np.any(v<noise-1.e-12) or np.any(levels<=0)
            or not np.isfinite(levels).all()):
        raise ValueError("方差或电压尺度非法")
    # 原生实现只保证下三角有效。不能把未初始化的上三角带入数值运算。
    lower = np.tril(c)
    return np.stack([whitened_scores(lower*(a*a),noise+(v-noise)*(a*a),rot,spectrum,mu*a)
                     for a in levels])


def posterior(retain,redraw,freq_prior,level_prior,hazard):
    """对公共频率和历史有效性边缘化，返回每个电压尺度的概率。"""
    if (retain.ndim!=3 or retain.shape!=redraw.shape or freq_prior.shape!=retain.shape[1:]
            or level_prior.shape!=(len(retain),) or not 0<hazard<1
            or any(not np.isfinite(x).all() for x in (retain,redraw,freq_prior,level_prior))
            or freq_prior.min()<=0 or level_prior.min()<=0):
        raise ValueError("候选尺度的似然或先验错误")
    a = np.logaddexp(retain+np.log1p(-hazard),redraw+np.log(hazard))
    evidence = logsumexp(a+np.log(freq_prior),axis=(1,2))+np.log(level_prior)
    return np.exp(evidence-logsumexp(evidence))


def estimate(device,rx,pilots,levels,prob):
    """本步骤只读取传入的 224 个已知符号、其对应样本以及上一帧状态。"""
    pred = device.prediction
    m = pred.model
    known = np.zeros(1025)
    known[m.positions] = pilots
    rotated = rx[m.positions,None]*pred.original.time
    c,v,mu = pred.parameters(known,pilots,pred.refiner.edge)
    flat = pred.channels(known[pred.index],pred.obs,pilots)
    prior = (1.-m.hazard)*m.weight+m.hazard*device.frequency.base
    # 对 PR 的两个相同谱只做一次分解，两套完全相同的似然对频率先验求和。
    if device.shared:
        c,v,mu,flat,mis = c[:1],v[:1],mu[:1],flat[:1],pred.variance[:1]
        prior = prior.sum(0,keepdims=True)
    else:
        mis = pred.variance
    keep = scores(c,v,mu,m.noise,rotated,pred.spectrum,levels)
    new = scores(flat,mis,np.zeros_like(mu),m.noise,rotated,pred.spectrum,levels)
    return posterior(keep,new,prior,prob,m.hazard)


class Gain(Responsive):
    """保留原有 SP 更新，在每帧接收前估计公共幅度，噪声约定跟随坐标一致变化。"""
    def __init__(self, projected, noise, scale, method):
        if method not in ("sp","power","pilot"):
            raise ValueError("未知幅度机制")
        super().__init__(projected,noise,"switch","test")
        self.levels,self.base_prob = grid(scale)
        self.method = method
        self.slot = len(self.levels)//2
        p = self.prediction
        self.shared = all(len(a)==2 and np.array_equal(a[0],a[1]) for a in
                          (p.obs,p.power,p.cross,p.variance))

    def reset(self):
        super().reset()
        self.slot = len(self.levels)//2

    def choose(self,rx,pilots):
        if self.method=="sp" or self.model.weight is None:
            return self.slot,1.,1.
        if self.method=="power":
            v = float(np.mean(abs(rx)**2))-self.model.noise
            a = np.sqrt(np.clip(v,self.levels[0]**2,self.levels[-1]**2))
            return self.slot,float(a),1.
        hazard = self.model.hazard
        mass = hazard*self.base_prob
        mass[self.slot] += 1.-hazard
        prob = estimate(self,rx,pilots,self.levels,mass)
        k = int(prob.argmax())
        return k,float(self.levels[k]),float(prob[k])

    def step(self,rx,pilots):
        rx,pilots = np.asarray(rx),np.asarray(pilots)
        if (rx.shape!=(1024,) or rx.dtype.kind!="c" or not np.isfinite(rx).all() or
                pilots.shape!=(224,) or pilots.dtype.kind not in "ifu" or
                not np.isin(pilots,[-1,1]).all()):
            raise ValueError("输入须为整帧接收信号和 224 个更新导频")
        rx = np.ascontiguousarray(rx,dtype=complex)
        pilots = np.ascontiguousarray(pilots,dtype=float)
        k,a,q = self.choose(rx,pilots)
        p,m = self.prediction,self.model
        n,v,u = m.noise,p.variance,p.original.var
        try:
            if a!=1.:
                m.noise = n/(a*a)
                p.variance = (v-n)+m.noise
                p.original.var = (u-n)+m.noise
                rx = rx/a
            z,d = super().step(rx,pilots)
        finally:
            m.noise,p.variance,p.original.var = n,v,u
        self.slot = k
        d.update(gain=a,confidence=q)
        return z,d


DTYPE = np.dtype([(k,"<f8") for k in ("gain","confidence","hz","strength","reset_probability",
                                     "log_ratio","renew_probability","residual")]+[("renewed","?")])


def receive(path,span,noise,config,waves,pilots):
    if len(waves)<1 or waves.shape!=(len(waves),1024) or pilots.shape!=(len(waves),224):
        raise ValueError("帧数或尺寸不符")
    device = Gain(projection(path,span),noise,*config)
    bits = np.empty((len(waves),96),np.uint8)
    diag = np.empty(len(waves),DTYPE)
    for i,(y,p) in enumerate(zip(waves,pilots,strict=True)):
        z,d = device.step(y,p)
        if z.shape!=(768,) or not np.isfinite(z).all() or not 0<=d["residual"]<=1.05e-5:
            raise ArithmeticError("检测或回归没有收敛")
        bits[i] = np.packbits(z>0)
        diag[i] = tuple(d[name] for name in DTYPE.names)
    return bits,diag
