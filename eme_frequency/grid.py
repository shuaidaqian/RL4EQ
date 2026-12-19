"""只改变离散频率的取样密度，保留搜索范围和以 Hz 表示的先验尺度。"""
import numpy as np

from eme_bridge.receiver import BoundaryReceiver
from eme_soft.online import Setting
from measured_eme.receiver import GRID, N


class GridReceiver(BoundaryReceiver):
    def __init__(self, rate, noise, config=Setting(), *, factor=5, strength=.5, priors=None):
        if type(factor) is not int or factor<1:
            raise ValueError("加密倍数应为正整数")
        super().__init__(rate, noise, config, priors=priors, strength=strength)
        m = self.model
        n = (len(m.freq)-1)*factor+1
        if factor!=1:
            m.freq = np.linspace(m.freq[0], m.freq[-1], n)
            slope = 2j*np.pi*m.freq/(1000*rate)
            m.rotate = np.exp(-m.positions[:, None]*slope)
            m.restore = np.exp(GRID[:, None]*slope)
            m.logprior = -.5*(m.freq/(1000*rate/1536))**2
        self.step_hz = float(m.freq[1]-m.freq[0])

    def step(self, rx, pilot):
        z, diag = super().step(rx, pilot)
        p = self.model.weight.sum(0)
        diag["std_hz"] = float(np.sqrt(p @ ((self.model.freq-diag["hz"])**2)))
        diag["map_hz"] = float(self.model.freq[p.argmax()])
        return z, diag
