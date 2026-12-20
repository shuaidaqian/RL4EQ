"""将相同几何下的历史开关和边缘乘积应用到同一个在线接口。"""
from dataclasses import replace
from functools import lru_cache

import numpy as np

from eme_geometry.law import learn
from eme_predict.experiment import offline, device, lag_table, decode
from measured_eme.blocks import Layout
from measured_eme.receiver import GRID


@lru_cache(maxsize=8)
def parameters(span, product=False):
    fitted, lag = offline(50, span)
    if not product:
        return fitted, lag
    law = learn(50, span, product=True)
    visible = np.arange(fitted.prior.shape[1])
    visible = visible[np.min(abs(visible[:, None] - np.arange(4)*256), axis=1) <= 55]
    t = Layout.clusters(4).pilots.reshape(4, -1).mean(1)
    basis, cov = law.projection(fitted.rank)
    pred = law.correlation(GRID[:, None] - t)[..., visible]
    obs = law.correlation(t[:, None] - t)[..., visible]
    prior = fitted.prior.sum(-1, keepdims=True) * fitted.prior.sum(1, keepdims=True)
    return replace(fitted, prior=prior, obs=obs, pred=pred, basis=basis, cov=cov), lag_table(law)


class Reset:
    def __init__(self, model):
        self.model = model

    def step(self, rx, pilot):
        self.model.reset()
        return self.model.step(rx, pilot)


def create(span, noise, opts, *, native=True):
    opts = dict(opts)
    reset = opts.pop("reset", False)
    args = parameters(span, opts.pop("product", False))
    obj = device(*args, noise, opts, native=native)
    return Reset(obj) if reset else obj


def decisions(span, noise, arms, y, pilots):
    return [decode(create(span, noise, opts), y, pilots) for opts in arms.values()]
