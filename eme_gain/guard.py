"""根据已接收功率突降选择当前帧的输出。两个接收器各自保持完整历史。"""
import numpy as np

from eme_learned.calibrate import index
from .receiver import Gain


def threshold(noise,centers,limits):
    """训练表保存顺序为 0、5、10、15 dB。估噪分档按功率从低到高排列。"""
    v = np.asarray(limits,float)
    if v.shape!=(4,) or not np.isfinite(v).all() or v.min()<=0 or np.ndim(noise)!=0:
        raise ValueError("捕获噪声或训练阈值无效")
    return float(v[3-int(index(noise,centers))])


def log_power(samples):
    """按一帧 1024 个复样本求接收功率的自然对数。"""
    y = np.asarray(samples)
    if y.shape!=(1024,) or y.dtype.kind!="c" or not np.isfinite(y).all():
        raise ValueError("须提供当前整帧复样本")
    p = np.mean(np.abs(y.astype(np.complex128,copy=False))**2)
    if not 0<p<np.inf:
        raise ValueError("接收功率必须为正且有限")
    return float(np.log(p))


class PowerGate:
    def __init__(self,limit):
        if not np.ndim(limit)==0 or not 0<float(limit)<np.inf:
            raise ValueError("阈值应为正有限标量")
        self.limit = float(limit)
        self.reset()

    def reset(self):
        self.prev = self.ref = None

    def update(self,level):
        """输入为当前帧对数功率。无论是否启用都只前进一帧。"""
        if np.ndim(level)!=0 or not np.isfinite(level):
            raise ValueError("对数功率无效")
        if self.ref is None:
            if self.prev is not None and self.prev-level>self.limit:
                self.ref = self.prev
        elif self.ref-level<=.5*self.limit:
            self.ref = None
        self.prev = float(level)
        return self.ref is not None


def choose(waves,limit):
    if len(waves)<1 or waves.shape!=(len(waves),1024):
        raise ValueError("需要一段非空的逐帧波形")
    gate = PowerGate(limit)
    logp = np.empty(len(waves))
    flags = np.empty(len(waves),bool)
    for t,row in enumerate(waves):
        logp[t] = log_power(row)
        flags[t] = gate.update(logp[t])
    return logp,flags


class Guarded:
    """每步只读一帧复波形和更新导频。两个分支都提交自己的历史，开关只影响交付。"""
    def __init__(self,projected,noise,scale,limits):
        self.gate = PowerGate(threshold(noise,projected.centers,limits))
        self.default = Gain(projected,noise,scale,"sp")
        self.corrected = Gain(projected,noise,scale,"pilot")
        self.failed = False

    def reset(self):
        self.gate.reset()
        self.default.reset()
        self.corrected.reset()
        self.failed = False

    def step(self,samples,pilots):
        if self.failed:
            raise RuntimeError("此前有分支中断，请重置会话")
        level = log_power(samples)
        x = np.asarray(pilots)
        if x.shape!=(224,) or x.dtype.kind not in "ifu" or not np.isin(x,[-1.,1.]).all():
            raise ValueError("更新导频应有 224 个实数正负一")
        flag = self.gate.update(level)
        self.failed = True
        a,da = self.default.step(samples,x)
        b,db = self.corrected.step(samples,x)
        if not (np.isfinite(a).all() and np.isfinite(b).all() and
                0<=da["residual"]<=1.05e-5 and 0<=db["residual"]<=1.05e-5):
            raise ArithmeticError("某分支检测失败，请重置会话")
        self.failed = False
        z,d = (b,db) if flag else (a,da)
        return z,dict(d,active=flag,log_power=level)
