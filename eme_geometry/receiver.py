"""将离线学习的几何条件表接入原有导频估计与软回归。"""
import numpy as np

from eme_compact.receiver import CompactReceiver, Frequency
from eme_native.frequency import ClusterFrequency
from eme_native.receiver import NativeReceiver
from eme_soft.online import Setting
from measured_eme.receiver import GRID

from .law import learn, rank_for


def build(rate, noise, *, target_hz=None, product=False, strength=.5, rank=None, native=True,
          hazard=.02, tail=True, adjust_pilot=True, adjust_channel=True):
    """显式传入观测配置。在线 step 仍只收复波形和已知更新导频。"""
    pilot = learn(rate,target_hz if adjust_pilot else None,product)
    state = learn(rate,target_hz if adjust_channel else None,product)
    if rank is None:
        rank = rank_for(state)
    fast = native and rank in (2,4)
    cls = NativeReceiver if fast else CompactReceiver
    cfg = Setting(rank=rank, hazard=hazard, tail=tail, prior="product" if product else "joint")
    obj = cls(rate,noise,cfg,strength=strength)
    m = obj.model
    power = pilot.mass.sum(2)
    np.testing.assert_allclose(m.w.sum(2),power,atol=1e-13)
    t = m.positions.reshape(m.groups,-1).mean(1)
    obs = pilot.correlation(t[:,None]-t)
    pred = pilot.correlation(GRID[:,None]-t)
    m.spectra = []
    for q in range(len(power)):
        miss = np.maximum(0.,1.-m.mask @ power[q,m.visible])
        m.spectra.append((obs[q][:,:,m.visible],pred[q][:,:,m.visible],miss))
    obj.frequency = ClusterFrequency(m) if fast else Frequency(m)
    s = obj.refiner
    s.basis,s.covs = state.projection(rank)
    s.end = 2*s.basis[-1]-s.basis[-2]
    s.marginal = state.mass.sum(-1)
    if fast:
        obj.gram = s.basis.conj()[:,:,None]*s.basis[:,None,:]
    return obj
