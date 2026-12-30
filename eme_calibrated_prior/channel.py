"""只在接收仿真中建立细网格和相邻相关，原始百径时延与平均功率不变。"""
from functools import lru_cache
import numpy as np

from eme_chirp.replay import HOP, DENSITY, propagate
from eme_modelcase.channel import oscillators, distribution
from eme_projection.prior import calibrate, inflate, totals, CELL
from eme_neural.data import acquisition_noise
from lunar_transition import Offline
from .common import PROJECTED, PR, TRAIN_DAY, read, check


def factor(rho,n):
    """对角为 1，第一副对角为 rho 的相关矩阵的双对角 Cholesky 因子。"""
    check(n>=2 and abs(rho)<.5,"要求严格正定相关矩阵")
    d=np.ones(n)
    k=np.zeros(n)
    for j in range(1,n):
        k[j]=rho/d[j-1]
        d[j]=np.sqrt(1.-k[j]**2)
    return d,k


@lru_cache(maxsize=1)
def constants():
    calibrated=read(PROJECTED)
    table,desc=calibrate(calibrated["mean_cell"],calibrated["tail"])
    ref=distribution()[2]
    check(np.allclose(table["P0"][:-1]/(1.-calibrated["tail"]),ref,rtol=1.e-12,atol=0.),
          "百径参考不一致")
    joint=inflate(table["P"])
    check(np.allclose(joint,Offline.load(PR).mass,rtol=1.e-12,atol=1.e-16),
          "重新投影未复现 PR")
    power=joint.sum(1)
    rows=read(TRAIN_DAY)["records"]
    check(len(rows)==11 and all(k.startswith("2025-09-10") for k in rows),"相关估计混入其他日期")
    cross=float(np.mean([r["tap_cross"][0][0] for r in rows.values()]))
    # 训练日的定义为相邻内积除以总功率。这里匹配未逐条归一之前的期望内积。
    rho=cross/np.sqrt(power[1:]*power[:-1]).sum()
    d,k=factor(rho,len(power))
    details=dict(cross=cross,rho=float(rho),first4=float(totals(joint)[:4].sum()),**desc)
    return power,d,k,details


def channels(span,n,rays,rng):
    """提供一对仅邻接统计不同的有效信道，共用底层独立散射波。"""
    power,d,k,_=constants()
    # 沿用几何环带半符号起始规则。各时延的振子为底层过程，混合后时间谱可轻微改变。
    delay=np.maximum(.5,np.arange(len(power))-1.)/50000.
    shape=(len(power),rays)
    angles=(2*np.pi/rays)*(np.arange(rays)+rng.random(shape))
    phase=np.exp(2j*np.pi*rng.random(shape))
    step=np.exp((2j*np.pi/DENSITY)*oscillators(delay,span,angles))
    v=np.empty((n,len(power)),np.complex128)
    for i in range(n):
        v[i]=phase.sum(1)/np.sqrt(rays)
        phase*=step
    mixed=v*d
    mixed[:,1:]+=v[:,:-1]*k[1:]
    return v*np.sqrt(power),mixed*np.sqrt(power)


def statistics(h):
    pp=np.sum(abs(h)**2,axis=0)
    energy=float(pp.sum())
    cross=np.vdot(h[:,:-1],h[:,1:])/energy
    return dict(center=float(pp[1:497:5].sum()/energy),first4=float(pp[CELL<4].sum()/energy),
                tail=float(pp[CELL>=100].sum()/energy),cross=[float(cross.real),float(cross.imag)])


def payload(seed,n):
    a,b,c=[np.random.default_rng(k) for k in np.random.SeedSequence(seed).spawn(3)]
    x=b.choice([-1.,1.],size=n+580)
    unit=(c.standard_normal(n)+1j*c.standard_normal(n))/np.sqrt(2.)
    return a,x,unit


def transmit(h,first,tx,unit,acq,snr):
    h=h/np.sqrt(np.mean(np.sum(abs(h)**2,axis=1)))
    s=propagate(h,first,tx)
    x=tx[580:]
    check(len(s)==len(unit)==len(x),"符号数不一致")
    ys=np.stack([s+unit*10**(-db/20.) for db in snr])
    noises=np.array([acquisition_noise(x[:2560],v[:2560],581) for v in ys])
    return h,x.reshape(-1,1024)[acq:],ys.reshape(len(snr),-1,1024)[:,acq:].copy(),noises
