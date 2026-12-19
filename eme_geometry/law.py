"""从历史散射权重训练接收先验，可按观测几何缩放多普勒坐标。"""
from dataclasses import dataclass
from functools import lru_cache
import json

import numpy as np

from measured_eme.observations import DATA
from measured_eme.receiver import GRID, HZ, interpolate


GEO = DATA.parent/"horizons"


def width(key):
    return json.loads((GEO/"summary.json").read_text(encoding="utf8"))[key]["width"]


def training(rate):
    if rate not in (10,20,40,50):
        raise ValueError("未知符号率")
    sources = ("obs2",) if rate==50 else ("obs0","obs1","obs2")
    if rate in (20,40):
        with np.load(GEO/"separate.npz") as bank:
            return {k:bank[f"{k}_{rate}"] for k in sources}
    with np.load(DATA/("maps.npz" if rate==10 else "september50.npz")) as bank:
        return {k:np.stack([bank[f"{k}_q{q}"] for q in (1,2)]) for k in sources}


@dataclass(frozen=True)
class Law:
    rate: int
    freq: np.ndarray
    mass: np.ndarray

    def correlation(self, lag):
        phase = np.exp((2j*np.pi/(self.rate*1000))*np.ravel(lag)[:,None]*self.freq)
        y = phase @ self.mass.transpose(0,2,1)
        return y.reshape((len(self.mass),*np.shape(lag),self.mass.shape[1]))

    def projection(self, rank):
        phase = np.exp((2j*np.pi/(self.rate*1000))*GRID[:,None]*self.freq)
        mean = self.mass.mean(0).sum(0)
        _,u = np.linalg.eigh((phase*mean) @ phase.conj().T)
        u = u[:,-rank:]
        phi = u.conj().T @ phase
        cov = np.einsum("gf,hf,qlf->qlgh",phi,phi.conj(),self.mass,optimize=True)
        return np.ascontiguousarray(interpolate(u)),cov


@lru_cache(maxsize=24)
def learn(rate, target_hz=None, product=False):
    # 不把超出原频率网格的权重裁掉。每张训练图分别变换坐标，再拼接经验分布。
    if target_hz is not None and not 0 < target_hz < np.inf:
        raise ValueError("盘缘宽度必须为有限正数")
    tables = training(rate)
    if target_hz is None:
        freq = HZ.copy()
        mass = np.mean(list(tables.values()),axis=0)
    else:
        freq = np.concatenate([HZ*(target_hz/width(k)) for k in tables])
        mass = np.concatenate(list(tables.values()),axis=-1)/len(tables)
    if product:
        mass = mass.sum(2,keepdims=True)*mass.sum(1,keepdims=True)
    freq.flags.writeable = mass.flags.writeable = False
    return Law(rate,freq,mass)


def rank_for(law, threshold=.999):
    for r in (2,4,6,8,10,12,14,16,17):
        _,c = law.projection(r)
        fraction = np.trace(c,axis1=2,axis2=3).real.sum(1)/len(GRID)
        if np.all(fraction>=threshold):
            return r
    raise ValueError("时间基无法达到保留比例")
