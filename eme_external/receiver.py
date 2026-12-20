"""仅接收外部可知的时间、台站对应宽度，禁止使用待评测图。"""
import numpy as np

from eme_geometry.receiver import build
from eme_geometry.law import learn
from eme_moments.receiver import MarginalFrequency, Mode
from eme_native.receiver import NativeReceiver
from eme_soft.online import Setting
from measured_eme.receiver import GRID


class Integrated:
    """用实际变换后的频率支撑计算短时滞，不改变公共频率后验路径。"""

    def __init__(self, device, law):
        self.device = device
        self.layout = device.layout
        self.refiner = device.refiner
        self.model = device.model
        f = MarginalFrequency(device.frequency,device.refiner,Mode(moment="posterior"))
        lag = (GRID[1]-GRID[0])*np.arange(1-len(GRID),len(GRID))
        f.projection.spectra = np.ascontiguousarray(law.correlation(lag).transpose(0,2,1))
        device.frequency = f

    def step(self, rx, pilot):
        original = self.refiner.covs
        try:
            return self.device.step(rx,pilot)
        finally:
            self.refiner.covs = original

    def reset(self):
        self.device.reset()


def receiver(rate, noise, width, rank, options):
    kw = dict(options)
    old = kw.pop("old_rank",False)
    rank = (4 if rate==10 else 2) if old else rank
    if "prior" in kw:
        return NativeReceiver(rate,noise,Setting(prior=kw["prior"],rank=rank))
    target = width if kw.pop("scale",True) else None
    moment = kw.pop("moment",False)
    dev = build(rate,noise,rank=rank,target_hz=target,**kw)
    return Integrated(dev,learn(rate,target,kw.get("product",False))) if moment else dev
