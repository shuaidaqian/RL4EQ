"""按帧均衡器。冻结网络只调当前帧检测，不读取未知载荷、真信道、未来样本或真实噪声档。"""
from functools import lru_cache
import numpy as np

from eme_learned.calibrate import index
from eme_neural.receiver import Stream
from lunar_transition import Offline
from .common import OUT, PLAN, PR, SECOND, THIRD, check, digest, read


@lru_cache(maxsize=1)
def front():
    return Offline.load(PR)


def selection(noise):
    base=front()
    k=int(index(noise,base.centers))
    return k, bool(base.alpha[k]>0.)


@lru_cache(maxsize=24)
def param(name):
    check(name in read(PLAN)["arms"][1:],"未登记的均衡系数")
    where=THIRD if name in ("BR","CR","F") else (
        SECOND if name in ("B","C","B0","C0") else OUT)
    path=where/(name+".npz")
    check(digest(path)==read(where/"fit.json")["files"][name],"部署权重变化")
    with np.load(path,allow_pickle=False) as d:
        w=dict(d)
    for a in w.values():
        a.flags.writeable=False
    return w


class Equalizer:
    """一段连续接收建立一个实例。noise 仅允许使用捕获估计，protect 为固定分档保护。"""
    def __init__(self,span,noise,arm,*,protect=False):
        check(arm in read(PLAN)["arms"],"无此方法")
        check(isinstance(protect,bool),"保护标志必须为布尔值")
        self.slot,on=selection(noise)
        self.selected=arm if (not protect or on) else "A"
        self.stream=Stream(span,noise,("A",))
        if self.selected!="A":
            self.stream.params={self.selected:param(self.selected)}

    def step(self,wave,pilot):
        z,_,hz,residual=self.stream.step(wave,pilot)
        return z[-1],dict(method=self.selected,slot=self.slot,hz=hz,residual=residual)


def receive(span,est,arms,waves,known,output_means):
    """比较程序只接收当前到达的观测。所有读出共享一条物理历史。"""
    check(waves.shape==(len(waves),1024) and known.shape==(len(waves),224)
          and arms[0]=="A" and len(set(arms))==len(arms),"输入形状或顺序错误")
    s=Stream(span,est,("A",))
    s.params={name:param(name) for name in arms[1:]}
    bits=np.empty((len(arms),len(waves),96),np.uint8)
    mu=np.empty((len(arms),len(waves),581),np.complex64) if output_means else None
    hz=np.empty(len(waves))
    worst=0.
    for j,(w,k) in enumerate(zip(waves,known,strict=True)):
        z,m,hz[j],res=s.step(w,k)
        worst=max(worst,res)
        bits[:,j]=np.packbits(z>0,axis=-1)
        if mu is not None:
            mu[:,j]=m
    return bits,mu,hz,worst,selection(est)
