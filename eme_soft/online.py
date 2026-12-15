"""按真实处理顺序保存慢变量分布和当前帧末尾的符号不确定度。"""
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from eme_tail.model import PilotModel, prior_bank, N
from eme_tail.detect import Detector
from .state import Smoother, detect, symbols


@dataclass(frozen=True)
class Setting:
    prior: str = "joint"
    hazard: float = .02
    tail: bool = True
    steps: int = 3
    method: str = "soft"
    rank: int = 4


class StreamingReceiver:
    """每个独立会话建立一次。输入为一整帧已同步复波形和按时序排列的更新导频。"""
    def __init__(self, rate, noise, config=Setting(), *, layout=None, priors=None):
        self.config = config
        if config.steps<0 or config.method not in ("soft","hard") or not 1<=config.rank<=17:
            raise ValueError("录入的迭代参数越界")
        if priors is None:
            priors = prior_bank(rate,config.prior)
        self.model = PilotModel(rate,noise,priors,hazard=config.hazard,layout=layout)
        self.detector = Detector(self.model)
        self.refiner = Smoother(self.model,config.rank)
        self.layout = self.model.layout
        self.previous = None

    def reset(self):
        self.previous = None
        self.model.weight = None

    def step(self, rx, pilot):
        start = perf_counter()
        weight = self.model.weight
        try:
            z,stats = self._estimate(np.asarray(rx),np.asarray(pilot))
        except Exception:
            # 不让失败的输入或求解污染下一帧状态。
            self.model.weight = weight
            raise
        data = self.layout.data
        if self.config.tail:
            known = np.zeros(N)
            known[self.layout.pilots] = pilot
            last = symbols(known,data,z,method=self.config.method)
            self.previous = last[1-self.model.length:].copy()
        stats["ms"] = (perf_counter()-start)*1000
        return z[data],stats

    def _estimate(self, rx, pilot):
        p = self.model.update(rx,pilot)
        z,res,it = self.detector.solve(self.detector.form(rx,p),p)
        stats = dict(hz=p.hz,q2=float(p.weight[-1].sum()),residual=res,
                     initial_iterations=it,history=self.previous is not None)
        for _ in range(self.config.steps):
            mu = symbols(p.known,self.layout.data,z,method=self.config.method)
            state = self.refiner.estimate(rx,mu,p,history=self.previous)
            z,diag = detect(state,rx,p.known,self.model.noise,history=self.previous)
            stats["residual"] = max(stats["residual"],state.diagnostics["residual"],diag["residual"])
        return z,stats
