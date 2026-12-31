"""不同符号率下的因果接收。原有网络与仿射系数冻结，所有方法共用同一跟踪器。"""
import numpy as np

from eme_abc.common import PR, check
from eme_bridge.receiver import marginal
from eme_calibrated_prior.receiver import param
from eme_neural.feature import make, apply, project
from eme_neural.receiver import Snapshot, redetect
from eme_transfer.receiver import RANK, build


def features(mu, var, prior, noise, age, rate, *, physical=True):
    """保持原有标准化和邻域。只对位置和等宽功率的两个上下文特征换算。"""
    check(rate in RANK and age >= 1 and 0 < noise < np.inf, "速率、帧号或噪声异常")
    n = round(11.6 * rate) + 1
    check(mu.shape == var.shape == prior.shape == (n,), "物理网格长度错误")
    if rate == 50:
        return make(mu, var, prior, noise, age)
    # 在有效区外补零均值，保证末抽头的右邻及首抽头的左邻均为零。
    pad = (0, 581-n)
    x, z, scale, gate = make(np.pad(mu, pad), np.pad(var, pad),
                             np.pad(prior, pad, constant_values=1.), noise, age)
    x = x[:n].copy()
    if physical:
        x[:, 3] = ((np.log(np.maximum(prior * (rate/50.), 1.e-15)) + 9)/4).clip(-5., 5.)
        x[:, 4] = (np.log1p(np.arange(n) * (50./rate))/3-1).clip(-5., 5.)
    return x, z[:n], scale[:n], gate[:n]


class RateStream:
    """只在步进时接收一帧。可单独复核清空历史后当帧重新估计的对照。"""
    def __init__(self, rate, span, noise, arms, *, reset=False):
        check(rate in RANK and arms and arms[0] == "A" and len(arms) == len(set(arms)),
              "方法顺序错误")
        self.rate, self.noise, self.clear, self.age = rate, noise, reset, 0
        self.models = [(name.removesuffix("N"), not name.endswith("N"),
                        param(name.removesuffix("N"))) for name in arms[1:]]
        self.rx = rx = build(PR, "track", "shared", rate, noise, span)
        rx.kernel = Snapshot(rx.kernel.inner, rx.gram, rx.layout.data, rx.kernel.alpha)
        self.row = rx.refiner.basis.mean(0)
        check(len(self.row) == RANK[rate], "时间基维数错误")

    def step(self, wave, pilots):
        check(wave.shape == (1024,) and pilots.shape == (224,) and np.isfinite(wave).all()
              and np.isin(pilots, [-1., 1.]).all(), "接收样本或导频非法")
        rx = self.rx
        if self.clear:
            rx.reset()
        z, stats = rx.step(wave, pilots)
        record, rx.kernel.last = rx.kernel.last, None
        b = rx.message.mean
        check(np.array_equal(record[1], b), "末级检测和历史消息不匹配")
        inputs = (b @ self.row, marginal(rx.message.variance, self.row),
                  marginal(rx.message.base, self.row), self.noise, self.age + 1, self.rate)
        self.age += 1
        form = {}
        values, worst = [z], stats["residual"]
        for name, physical, weights in self.models:
            if physical not in form:
                form[physical] = features(*inputs, physical=physical)
            target = apply(form[physical], name, weights)
            check(np.isfinite(target).all(), "复数估计非法")
            result, residual = redetect(rx, record, project(b, self.row, target))
            values.append(result)
            worst = max(worst, residual)
        check(np.isfinite(values).all() and 0 <= worst <= 1.05e-5, "迁移接收未收敛")
        return np.stack(values), stats["hz"], worst


def receive(rate, span, noise, arms, waves, pilots, reset=False):
    check(waves.shape == (len(waves), 1024) and pilots.shape == (len(waves), 224)
          and len(waves) > 0, "输入维数异常")
    stream = RateStream(rate, span, noise, arms, reset=reset)
    bits = np.empty((len(arms), len(waves), 96), np.uint8)
    hz = np.empty(len(waves))
    worst = 0.
    for i, (w, k) in enumerate(zip(waves, pilots, strict=True)):
        z, hz[i], r = stream.step(w, k)
        bits[:, i] = np.packbits(z > 0, axis=-1)
        worst = max(worst, r)
    return bits, hz, worst
