"""独立加载补充对照。在线仅共享已冻结的 PR-J 内部状态，检测方法和第二轮一致。"""
from functools import lru_cache
import numpy as np

from eme_neural.receiver import Stream
from .common import OUT, SECOND, check, digest, read


@lru_cache(maxsize=2)
def parameters(arms):
    check(arms[0]=="A" and len(set(arms))==len(arms),"方法顺序有误")
    ps={}
    for name in arms[1:]:
        src=OUT if name in ("BR","CR","F") else SECOND
        f=src/f"{name}.npz"
        check(digest(f)==read(src/"fit.json")["files"][name],"训练参数改变")
        with np.load(f,allow_pickle=False) as z:
            ps[name]=dict(z)
    return ps


def process(span,noise,arms,y,k):
    check(y.shape==(len(y),1024) and k.shape==(len(y),224),"输入形状错误")
    s=Stream(span,noise,("A",))
    s.params=parameters(tuple(arms))
    bits=np.empty((len(arms),len(y),96),np.uint8)
    hz=np.empty(len(y),float)
    residual=0.
    for i,(wave,pilot) in enumerate(zip(y,k,strict=True)):
        z,_,hz[i],r=s.step(wave,pilot)
        bits[:,i]=np.packbits(z>0,axis=-1)
        residual=max(residual,r)
    return bits,hz,residual
