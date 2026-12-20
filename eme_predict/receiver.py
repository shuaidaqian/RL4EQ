"""复用已导出的模型。预测式频率更新无需重新读取历史散射图。"""
import numpy as np

from eme_moments.receiver import MarginalFrequency, Mode
from lunar_eq import Receiver as Base
from measured_eme.receiver import GRID
from .pilot import PredictivePilot


def lag_table(law):
    lag = (GRID[1] - GRID[0]) * np.arange(1-len(GRID), len(GRID))
    return np.ascontiguousarray(law.correlation(lag).transpose(0, 2, 1))


class Receiver(Base):
    """beta 控制频率预测，strength 控制均衡回归。可选的完整短时滞表用于频率矩。"""

    def __init__(self, fitted, noise, *, native=False, strength=.5, beta=.5, adjust_missing=True,
                 moments=None):
        super().__init__(fitted, noise, native=native, strength=strength)
        self.prediction = PredictivePilot(self.frequency, self.refiner, beta, adjust_missing=adjust_missing)
        self.frequency = self.prediction
        if moments is not None:
            shape = (len(self.model.w), self.model.length, 2*len(GRID)-1)
            if moments.shape != shape or not np.isfinite(moments).all():
                raise ValueError("短时滞表无效")
            if not np.allclose(moments[:, :, len(GRID)-1], self.refiner.marginal, atol=1e-12):
                raise ValueError("短时滞表与时延边缘不匹配")
            self.frequency = MarginalFrequency(self.frequency, self.refiner, Mode(moment="posterior"))
            self.frequency.projection.spectra = moments

    def step(self, rx, pilot):
        reference = self.refiner.covs
        try:
            z, d = super().step(rx, pilot)
            d["pilot_beta"] = self.prediction.beta
            if self.frequency is not self.prediction:
                d["reset_probability"] = self.frequency.reset_probability
            return z, d
        finally:
            self.refiner.covs = reference
