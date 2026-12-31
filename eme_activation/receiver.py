"""两种激活的已训练读出共享因果前端。I 后缀用合并后的单层仿射系数部署。"""
from functools import lru_cache
import numpy as np

from eme_age.receiver import receive as baseline
from eme_calibrated_prior.receiver import param
from eme_neural.receiver import Stream
from eme_scorecal.receiver import adjust, coefficients, combine
from .common import FIT, MODEL, OUT, PLAN, PR, check, digest, earlier, read
from .weights import deploy


@lru_cache(maxsize=16)
def parameters(key):
    check(key in read(PLAN)["base"][1:], "未登记的读出")
    if key == "F":
        return param(key)
    f = OUT/(key+".npz")
    check(digest(f) == read(MODEL)["files"][key], "读出权重改变")
    with np.load(f, allow_pickle=False) as z:
        w = deploy(key, dict(z))
    for v in w.values():
        v.flags.writeable = False
    return w


def shared(span, noise, arms):
    s = Stream(span, noise, ("A",))
    s.params = {k: parameters(k) for k in arms[1:]}
    return s


class Equalizer:
    """仅加载选定读出。持续状态始终由物理前端独立维护。"""
    def __init__(self, span, noise, method):
        p = read(PLAN)
        check(method in earlier.methods(p), "未登记的校准组合")
        self.name = method
        self.mixed = method in p["mix"]
        self.key = method[1:] if self.mixed else method
        self.single, self.pair = coefficients(read(FIT), noise)
        self.device = shared(span, noise, ["A"] if self.key == "A" else ["A", self.key])

    def step(self, wave, pilots):
        z, _, f, d = self.device.step(wave, pilots)
        q = (combine(z[0], z[-1], self.pair[self.key]) if self.mixed
             else self.single[self.key]*z[-1])
        return q, dict(method=self.name, hz=f, residual=d)


def receive(span, noise, y, pilot, p, fit):
    check(y.shape == (len(y), 1024) and pilot.shape == (len(y), 224), "每帧须有 224 个更新导频")
    s = shared(span, noise, p["base"])
    soft = np.empty((len(p["base"]), len(y), 768), float)
    hz, worst = np.empty(len(y)), 0.
    for i, (w, k) in enumerate(zip(y, pilot, strict=True)):
        soft[:, i], _, hz[i], r = s.step(w, k)
        worst = max(worst, r)
    check(np.isfinite(soft).all() and 0 <= worst <= 1.05e-5, "软判决或残差异常")
    a, f, _ = baseline(PR, span, noise, "joint", y, pilot)
    check(np.array_equal(a, np.packbits(soft[0] > 0, axis=-1)) and
          np.array_equal(f, hz), "与原版 PR-J 基线不一致")
    if fit is None:
        return soft, hz, worst
    scores = adjust(soft, fit, noise, p)
    check(np.isfinite(scores).all(), "校准软值非有限")
    return np.packbits(scores > 0, axis=-1), hz, worst
