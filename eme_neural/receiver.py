"""共用冻结的跟踪器。离线学习项只作用于当帧最后一次检测，不反馈至下一帧。"""
from functools import lru_cache
import numpy as np

from eme_bridge.receiver import marginal
from eme_reliability.readout import Capture, refine
from lunar_transition import Offline
from .data import PR, OUT, check, read, digest
from .feature import apply, make, project


class Snapshot(Capture):
    def detect(self,*args):
        result = super().detect(*args)
        self.last = self.record
        return result


@lru_cache(maxsize=8)
def base(span):
    return Offline.load(PR).project(span)


@lru_cache(maxsize=2)
def models(arms):
    if arms==("A",):
        return {}
    files = read(OUT/"fit.json")["files"]
    params={}
    for arm in arms[1:]:
        f = OUT/(arm+".npz")
        check(digest(f)==files[arm], "权重文件有变")
        with np.load(f,allow_pickle=False) as data:
            params[arm]=dict(data)
    return params


def redetect(rx, record, channel):
    basis, _, y, inv, known, _ = record
    k = rx.kernel.inner
    z, diag = k.detect(basis,channel,y,inv,known)
    updated = (basis,channel,y,inv,known,z)
    out,d = refine(k,updated,rx.layout.data,rx.probe,rx.rounds,rx.damping)
    return out[-1], max(diag["residual"],d["ep_residual"])


class Stream:
    """只允许获取本帧及过去合法的接收信息，不读离线标签或数据位置真值。"""
    def __init__(self,span,noise,arms):
        check(arms[0]=="A" and len(set(arms))==len(arms), "比较顺序错误")
        self.params = models(tuple(arms))
        rx = base(span).receiver(noise)
        rx.kernel = Snapshot(rx.kernel.inner, rx.gram, rx.layout.data, rx.kernel.alpha)
        self.rx = rx
        self.noise = noise
        self.age = 0
        self.u = rx.refiner.basis.mean(0)

    def step(self,wave,pilot):
        check(wave.shape==(1024,) and pilot.shape==(224,) and np.isin(pilot,[-1,1]).all()
              and np.isfinite(wave).all(), "导频或波形不合法")
        rx = self.rx
        z, diag = rx.step(wave,pilot)
        record = rx.kernel.last
        rx.kernel.last = None
        b = rx.message.mean
        check(np.array_equal(record[1], b), "末级检测和写回使用不同信道")
        mu = b @ self.u
        var = marginal(rx.message.variance,self.u)
        prior = marginal(rx.message.base,self.u)
        self.age += 1
        x = make(mu,var,prior,self.noise,self.age)
        outputs, means = [z],[mu]
        worst = diag["residual"]
        for arm,w in self.params.items():
            adjusted = apply(x,arm,w)
            channel = project(b,self.u,adjusted)
            result, residual = redetect(rx,record,channel)
            outputs.append(result)
            means.append(adjusted)
            worst = max(worst,residual)
        check(np.isfinite(outputs).all() and np.isfinite(means).all()
              and 0<=worst<=1.05e-5, "均衡异常")
        return np.stack(outputs), np.stack(means), diag["hz"], worst


def receive(span,noise,arms,waves,pilots,return_channel):
    check(waves.shape==(len(waves),1024) and pilots.shape==(len(waves),224), "观测形状错误")
    rx=Stream(span,noise,arms)
    bits=np.empty((len(arms),len(waves),96), np.uint8)
    mean=np.empty((len(arms),len(waves),581), np.complex64) if return_channel else None
    hz=np.empty(len(waves))
    worst=0.
    for i,(wave,pilot) in enumerate(zip(waves,pilots,strict=True)):
        z, mu, hz[i], residual = rx.step(wave,pilot)
        bits[:,i]=np.packbits(z>0,axis=-1)
        if mean is not None:
            mean[:,i]=mu
        worst=max(worst,residual)
    return bits,mean,hz,worst
