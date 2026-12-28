"""两项接收侧统计匹配，保留百径参考或使用等自由度的均匀参考。"""
from dataclasses import replace

import numpy as np
from scipy.special import softmax
from scipy.optimize import brentq

from eme_holdout.controls import weights,rings
from eme_modelcase.channel import distribution
from eme_transfer.run import BUNDLE
from lunar_transition import Offline

CELL = np.minimum((np.arange(581)+1)//5,100)
J = np.arange(100,dtype=float)
SIZES = np.bincount(CELL)


def totals(a):
    """将接收抽头归入最近的 0.1 毫秒单元，末单元后单列余尾。"""
    if a.ndim!=2 or a.shape[0]!=581 or not np.isfinite(a).all() or a.min()<0:
        raise ValueError("非接收机功率表")
    q = np.bincount(CELL,weights=a.sum(1))
    if np.any(q<=0) or not np.isclose(q.sum(),1.,rtol=0,atol=1.e-10):
        raise ValueError("各单元需有功率且合计为一")
    return q/q.sum()


def tilt(reference,mean):
    """在 100 个单元内匹配一阶矩。数值解仅用参考分布与目标均值。"""
    r = np.asarray(reference,dtype=float)
    if (r.shape!=(100,) or np.any(r<=0) or not np.isfinite(r).all()
            or not 0<mean<99):
        raise ValueError("功率或目标平均时延无效")
    def q(x):
        return softmax(np.log(r)+x*J)
    width = 1.
    while q(-width)@J>mean or q(width)@J<mean:
        width *= 2.
    t = brentq(lambda z:q(z)@J-mean,-width,width,xtol=1.e-14)
    return q(t),float(t)


def inflate(cell_mass,conditional=None):
    """一类均分采样位置并用几何环，另一类保留同单元内的实测时延频率条件分布。"""
    if (cell_mass.shape!=(101,) or not np.isfinite(cell_mass).all() or cell_mass.min()<=0
            or not np.isclose(cell_mass.sum(),1.,rtol=0,atol=1.e-12)):
        raise ValueError("单元功率不合格")
    if conditional is None:
        return (cell_mass[CELL]/SIZES[CELL])[:,None]*rings()
    return (cell_mass/totals(conditional))[CELL,None]*conditional


def calibrate(mean,tail):
    if not 0<tail<1:
        raise ValueError("余尾比例越界")
    ref = distribution()[2]
    pt,a = tilt(ref,mean)
    uniform,b = tilt(np.ones(100),mean)
    mass = {k:np.r_[(1-tail)*v,tail] for k,v in (("P0",ref),("P",pt),("U",uniform))}
    desc = dict(mean_cell=float(mean),mean_ms=float(.1*mean),tail=float(tail),
                theta_p=a,theta_u=b,reference_mean_ms=float(.1*(ref@J)))
    return mass,desc


def fit():
    base = Offline.load(BUNDLE)
    e = totals(base.mass)
    tables,desc = calibrate(e[:-1]@J/e[:-1].sum(),e[-1])
    priors = dict(E=base,A=replace(base,mass=weights("sphere")))
    for suffix,cond in (("R",None),("M",base.mass)):
        for name,cell in tables.items():
            priors[name+suffix] = replace(base,mass=inflate(cell,cond))
    return priors,desc
